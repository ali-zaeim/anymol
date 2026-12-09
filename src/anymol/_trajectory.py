"""Shared trajectory topology packing, atom remapping, and coordinate streaming."""

from __future__ import annotations

import json
import struct
from typing import Any, Optional

import numpy as np

from ._scene import positive_number, strict_bool, strict_index
from ._sources import InlineFile

TOPOLOGY_FORMAT = "anymol-topology"
COORDINATE_GRID = 0.01

_MAGIC = b"AMTP"
_HEADER = struct.Struct("<4sII")
_VERSION = 1
_MAX_SAFE_ORIGIN = 2**53 - 65536
_VIRTUAL_ELEMENTS = frozenset({"DUMMY", "VS"})

_NP_DTYPES = {
    "u1": np.dtype("<u1"),
    "u2": np.dtype("<u2"),
    "u4": np.dtype("<u4"),
    "i2": np.dtype("<i2"),
    "i4": np.dtype("<i4"),
    "f4": np.dtype("<f4"),
}


# ---------------------------------------------------------------------------
# Trajectory slice validation
# ---------------------------------------------------------------------------


def validate_trajectory_slice(
    *,
    start: Any,
    stop: Any,
    step: Any,
    preload: bool,
    precision: Any,
) -> tuple[Optional[int], Optional[int], Optional[int], Any]:
    strict_bool(preload, "preload")
    checked_precision = validate_precision(precision)
    if preload and isinstance(checked_precision, float):
        raise ValueError(
            "`precision` applies only to streamed frames; "
            "preloaded coordinates are always float32."
        )
    s_start = (
        None
        if start is None
        else strict_index(start, "`start` must be an integer or None.")
    )
    s_stop = (
        None
        if stop is None
        else strict_index(stop, "`stop` must be an integer or None.")
    )
    s_step = (
        None
        if step is None
        else strict_index(step, "`step` must be a non-zero integer or None.")
    )
    if s_step == 0:
        raise ValueError("`step` cannot be zero.")
    return s_start, s_stop, s_step, checked_precision


def resolve_frame_range(
    frame_count: int, start: Optional[int], stop: Optional[int], step: Optional[int]
) -> range:
    first, last, stride = slice(start, stop, step).indices(frame_count)
    indices = range(first, last, stride)
    if not indices:
        raise ValueError("Selected frame range is empty.")
    return indices


# ---------------------------------------------------------------------------
# String cleaning, bond encoding, B-factor validation, and atom remapping
# ---------------------------------------------------------------------------


def object_safe_str_array(values: Any) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind == "O":
        return np.array(
            [
                ""
                if v is None
                else (
                    v.decode("utf-8", errors="replace")
                    if isinstance(v, (bytes, bytearray))
                    else str(v)
                )
                for v in arr.tolist()
            ],
            dtype=str,
        )
    if arr.dtype.kind == "S":
        return np.char.decode(arr, "utf-8", errors="replace")
    return np.asarray(arr, dtype=str)


def clean_string_array(values: Any) -> np.ndarray:
    raw_unique, inverse = np.unique(object_safe_str_array(values), return_inverse=True)
    cleaned = np.array([s.strip() for s in raw_unique.tolist()], dtype=str)
    return cleaned[inverse]


def normalize_element_symbol(symbol: str) -> str:
    cleaned = symbol.strip().upper()
    return "X" if cleaned in _VIRTUAL_ELEMENTS else cleaned


def validate_b_factors(values: Any, atom_count: int) -> np.ndarray:
    type_msg = "`b_factors` must be a 1D sequence or array of finite numbers."
    if isinstance(values, (str, bytes, dict, bool)):
        raise TypeError(type_msg)
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(
            f"`b_factors` must be 1D with length {atom_count}, got shape {arr.shape}."
        )
    if arr.dtype == np.bool_ or (
        arr.dtype == object and any(isinstance(v, bool) for v in arr.tolist())
    ):
        raise TypeError(type_msg)
    try:
        floats = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(type_msg) from error
    if len(floats) != atom_count:
        raise ValueError(
            f"`b_factors` length ({len(floats)}) must match the shown atom count ({atom_count})."
        )
    if not np.all(np.isfinite(floats)):
        raise ValueError("`b_factors` must contain only finite numbers.")
    return floats.astype(np.float32)


def _parse_bond_order_value(value: Any) -> int:
    if value is None:
        return 1
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv == 15:
            return 15
        return iv if 1 <= iv <= 4 else 1
    if isinstance(value, (float, np.floating)):
        num = float(value)
    else:
        if isinstance(value, (bytes, np.bytes_)):
            value = value.decode("utf-8", errors="replace")
        text = str(value).strip().lower()
        if not text or text in ("1", "single", "am", "amide", "du", "un", "nc"):
            return 1
        if text in ("2", "double"):
            return 2
        if text in ("3", "triple"):
            return 3
        if text in ("ar", "aromatic"):
            return 15
        try:
            num = float(text)
        except ValueError:
            return 1
    if not np.isfinite(num):
        return 1
    if abs(num - 1.5) < 1e-3:
        return 15
    rv = int(round(num))
    return rv if 1 <= rv <= 4 else 1


def encode_bond_orders(orders: Any) -> Optional[np.ndarray]:
    if orders is None or len(orders) == 0:
        return None
    arr = np.asarray(orders)
    if arr.dtype.kind == "O":
        items = arr.tolist()
        if all(v is None for v in items):
            return None
        encoded = np.fromiter(
            (_parse_bond_order_value(v) for v in items),
            dtype=np.uint8,
            count=len(items),
        )
        return encoded if np.any(encoded != 1) else None
    if arr.dtype.kind in ("U", "S"):
        encoded = np.fromiter(
            (_parse_bond_order_value(v) for v in arr.tolist()),
            dtype=np.uint8,
            count=len(arr),
        )
        return encoded if np.any(encoded != 1) else None
    numeric = np.asarray(arr, dtype=np.float64)
    if not np.any((numeric != 1.0) & np.isfinite(numeric)):
        return None
    encoded = np.ones(len(numeric), dtype=np.uint8)
    encoded[numeric == 15] = 15
    aromatic = np.isclose(numeric, 1.5, atol=1e-3)
    encoded[aromatic] = 15
    rounded = np.rint(numeric)
    valid = (~aromatic) & np.isfinite(numeric) & (rounded >= 1) & (rounded <= 4)
    encoded[valid] = rounded[valid].astype(np.uint8)
    return encoded if np.any(encoded != 1) else None


class AtomIndexMap:
    """Map source-topology atom indices and bonds onto a viewer's atom subset."""

    def __init__(self, shown_indices: Any, total_atoms: int) -> None:
        raw = np.asarray(shown_indices, dtype=np.intp)
        self.atom_count = len(raw)
        self.total_atoms = int(total_atoms)
        self.is_full = self.atom_count == self.total_atoms and np.array_equal(
            raw, np.arange(self.atom_count, dtype=np.intp)
        )
        self.indices: Optional[np.ndarray] = None if self.is_full else raw
        order = np.argsort(raw, kind="stable")
        sorted_shown = raw[order]
        self._sorted = sorted_shown
        self._order = order
        self._has_duplicates = self.atom_count > 1 and bool(
            np.any(sorted_shown[1:] == sorted_shown[:-1])
        )

    def remap_atoms(self, query_indices: Any) -> list[int]:
        query = np.asarray(query_indices, dtype=np.intp)
        if len(query) == 0:
            return []
        if np.any((query < 0) | (query >= self.total_atoms)):
            raise ValueError("Selected atom indices are out of range.")
        if self.is_full:
            return query.tolist()
        if self.atom_count == 0:
            raise ValueError(f"{len(query)} selected atoms are not shown in this view.")
        if not self._has_duplicates:
            pos = np.searchsorted(self._sorted, query).clip(max=self.atom_count - 1)
            missing = int(np.count_nonzero(self._sorted[pos] != query))
            if missing:
                raise ValueError(
                    f"{missing} selected atoms are not shown in this view."
                )
            return self._order[pos].tolist()
        left = np.searchsorted(self._sorted, query, side="left")
        right = np.searchsorted(self._sorted, query, side="right")
        missing = int(np.count_nonzero(left == right))
        if missing:
            raise ValueError(f"{missing} selected atoms are not shown in this view.")
        result: list[int] = []
        for lo, hi in zip(left.tolist(), right.tolist()):
            result.extend(self._order[lo:hi].tolist())
        return result

    def remap_bonds(
        self, pairs: Any, raw_orders: Any = None, *, mask: Optional[np.ndarray] = None
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        pair_arr = np.asarray(pairs, dtype=np.int64)
        if len(pair_arr) == 0 or self.atom_count == 0:
            return None, None
        keep = (
            np.ones(len(pair_arr), dtype=bool)
            if mask is None
            else np.asarray(mask, dtype=bool).copy()
        )
        orders_arr = np.asarray(raw_orders) if raw_orders is not None else None

        if self.is_full:
            if not np.any(keep):
                return None, None
            mapped_a = pair_arr[keep, 0]
            mapped_b = pair_arr[keep, 1]
            kept_orders = orders_arr[keep] if orders_arr is not None else None
        elif not self._has_duplicates:
            pos_a = np.searchsorted(self._sorted, pair_arr[:, 0]).clip(
                max=self.atom_count - 1
            )
            pos_b = np.searchsorted(self._sorted, pair_arr[:, 1]).clip(
                max=self.atom_count - 1
            )
            keep &= (self._sorted[pos_a] == pair_arr[:, 0]) & (
                self._sorted[pos_b] == pair_arr[:, 1]
            )
            if not np.any(keep):
                return None, None
            mapped_a = self._order[pos_a[keep]]
            mapped_b = self._order[pos_b[keep]]
            kept_orders = orders_arr[keep] if orders_arr is not None else None
        else:
            lo_a = np.searchsorted(self._sorted, pair_arr[:, 0], side="left")
            hi_a = np.searchsorted(self._sorted, pair_arr[:, 0], side="right")
            lo_b = np.searchsorted(self._sorted, pair_arr[:, 1], side="left")
            hi_b = np.searchsorted(self._sorted, pair_arr[:, 1], side="right")
            keep &= (lo_a < hi_a) & (lo_b < hi_b)
            if not np.any(keep):
                return None, None
            exp_a: list[int] = []
            exp_b: list[int] = []
            exp_idx: list[int] = []
            for src_i in np.flatnonzero(keep).tolist():
                va = self._order[lo_a[src_i] : hi_a[src_i]].tolist()
                vb = self._order[lo_b[src_i] : hi_b[src_i]].tolist()
                na, nb = len(va), len(vb)
                for k in range(max(na, nb)):
                    exp_a.append(va[k % na])
                    exp_b.append(vb[k % nb])
                    exp_idx.append(src_i)
            mapped_a = np.asarray(exp_a, dtype=np.int64)
            mapped_b = np.asarray(exp_b, dtype=np.int64)
            kept_orders = (
                orders_arr[np.asarray(exp_idx, dtype=np.intp)]
                if orders_arr is not None
                else None
            )

        non_self = mapped_a != mapped_b
        if not np.any(non_self):
            return None, None
        mapped_a = mapped_a[non_self]
        mapped_b = mapped_b[non_self]
        if kept_orders is not None:
            kept_orders = kept_orders[non_self]

        low = np.minimum(mapped_a, mapped_b)
        high = np.maximum(mapped_a, mapped_b)
        undirected = np.column_stack([low, high])
        unique_pairs, unique_idx = np.unique(undirected, axis=0, return_index=True)
        order_sort = np.argsort(unique_idx)
        final_pairs = unique_pairs[order_sort]
        final_orders = (
            encode_bond_orders(kept_orders[unique_idx[order_sort]])
            if kept_orders is not None
            else None
        )
        return final_pairs, final_orders


# ---------------------------------------------------------------------------
# Binary AMTP topology packer
# ---------------------------------------------------------------------------


def _uint_code_dtype(cardinality: int) -> str:
    if cardinality <= 256:
        return "u1"
    if cardinality <= 65536:
        return "u2"
    return "u4"


def _signed_int_dtype(minimum: int, maximum: int) -> str:
    if -32768 <= minimum and maximum <= 32767:
        return "i2"
    if -(2**31) <= minimum and maximum <= 2**31 - 1:
        return "i4"
    raise ValueError(
        f"Topology integer column out of int32 range: [{minimum}, {maximum}]."
    )


def _encode_string_column(
    values: Any,
    atom_count: int,
    *,
    default: str,
    uppercase: bool = False,
    normalize_elements: bool = False,
) -> tuple[list[str], Optional[tuple[str, np.ndarray]]]:
    if values is None:
        return [default], None
    arr = object_safe_str_array(values)
    if arr.shape != (atom_count,):
        raise ValueError(
            f"Expected string column of length {atom_count}, got {arr.shape}."
        )
    raw_unique, inverse = np.unique(arr, return_inverse=True)
    cleaned = []
    for item in raw_unique.tolist():
        s = item.replace("\x00", "").strip()
        if normalize_elements:
            s = normalize_element_symbol(s)
        elif uppercase:
            s = s.upper()
        cleaned.append(s or default)
    if len(cleaned) == 1:
        return cleaned, None
    if len(set(cleaned)) == len(cleaned) and cleaned == sorted(cleaned):
        table = cleaned
    else:
        table_arr, remap = np.unique(
            np.asarray(cleaned, dtype=str), return_inverse=True
        )
        table = [str(item) for item in table_arr.tolist()]
        if len(table) == 1:
            return table, None
        inverse = remap[inverse]
    dtype = _uint_code_dtype(len(table))
    return table, (dtype, np.asarray(inverse, dtype=_NP_DTYPES[dtype]))


def pack_topology(
    *,
    atom_count: int,
    atom_names: Any = None,
    comp_ids: Any = None,
    elements: Any = None,
    seq_ids: Any = None,
    residue_indices: Any = None,
    chain_ids: Any = None,
    alt_ids: Any = None,
    ins_codes: Any = None,
    record_types: Any = None,
    occupancies: Any = None,
    b_factors: Any = None,
    formal_charges: Any = None,
    bonds: Any = None,
    bond_orders: Any = None,
    bonds_complete: Optional[bool] = None,
) -> InlineFile:
    """Pack topology columns into an aligned AMTP v1 binary payload."""
    if atom_count <= 0:
        raise ValueError("`atom_count` must be positive.")

    strings: dict[str, list[str]] = {}
    scalars: dict[str, int] = {}
    buffers: list[bytes] = []
    columns: dict[str, dict[str, Any]] = {}
    offset = 0

    def add_column(name: str, dtype_code: str, array: np.ndarray) -> None:
        nonlocal offset
        raw = np.ascontiguousarray(array, dtype=_NP_DTYPES[dtype_code]).tobytes()
        byte_length = len(raw)
        columns[name] = {
            "dtype": dtype_code,
            "offset": offset,
            "byte_length": byte_length,
        }
        buffers.append(raw)
        pad = (-byte_length) & 3
        if pad:
            buffers.append(b"\x00" * pad)
        offset += byte_length + pad

    def add_strings(
        table_key: str,
        column_key: str,
        values: Any,
        *,
        default: str,
        omit_when_constant: Optional[str] = None,
        uppercase: bool = False,
        normalize_elements: bool = False,
        allowed: Optional[set[str]] = None,
    ) -> None:
        table, encoded = _encode_string_column(
            values,
            atom_count,
            default=default,
            uppercase=uppercase,
            normalize_elements=normalize_elements,
        )
        if allowed is not None and not set(table).issubset(allowed):
            invalid = sorted(set(table) - allowed)
            raise ValueError(
                f"Invalid `{table_key}` values {invalid!r}; expected one of "
                f"{sorted(allowed)!r}."
            )
        if (
            omit_when_constant is not None
            and encoded is None
            and table == [omit_when_constant]
        ):
            return
        strings[table_key] = table
        if encoded is not None:
            add_column(column_key, *encoded)

    add_strings("atom_names", "atom_name", atom_names, default="X")
    add_strings("comp_ids", "comp_id", comp_ids, default="UNK")
    add_strings("elements", "element", elements, default="", normalize_elements=True)
    add_strings("chain_ids", "chain_id", chain_ids, default="", omit_when_constant="")
    add_strings("alt_ids", "alt_id", alt_ids, default="", omit_when_constant="")
    add_strings("ins_codes", "ins_code", ins_codes, default="", omit_when_constant="")
    add_strings(
        "record_types",
        "record_type",
        record_types,
        default="ATOM",
        omit_when_constant="ATOM",
        uppercase=True,
        allowed={"ATOM", "HETATM"},
    )

    if seq_ids is None:
        scalars["seq_id"] = 1
    else:
        seq_arr = np.asarray(seq_ids, dtype=np.int64)
        if seq_arr.shape != (atom_count,):
            raise ValueError(
                f"Expected `seq_ids` of length {atom_count}, got {seq_arr.shape}."
            )
        seq_min, seq_max = int(seq_arr.min()), int(seq_arr.max())
        dtype = _signed_int_dtype(seq_min, seq_max)
        if seq_min == seq_max:
            scalars["seq_id"] = seq_min
        else:
            add_column("seq_id", dtype, seq_arr)

    if residue_indices is None:
        if atom_count == 1:
            scalars["residue_index"] = 0
        else:
            dtype = _uint_code_dtype(atom_count)
            add_column("residue_index", dtype, np.arange(atom_count))
    else:
        res_arr = np.asarray(residue_indices)
        if res_arr.shape != (atom_count,):
            raise ValueError(
                f"Expected `residue_indices` of length {atom_count}, got {res_arr.shape}."
            )
        unique_res, res_inv = np.unique(res_arr, return_inverse=True)
        if len(unique_res) == 1:
            scalars["residue_index"] = 0
        else:
            dtype = _uint_code_dtype(len(unique_res))
            add_column("residue_index", dtype, res_inv)

    if occupancies is not None:
        occ_raw = np.asarray(occupancies, dtype=np.float64)
        if occ_raw.shape != (atom_count,):
            raise ValueError(
                f"Expected `occupancies` of length {atom_count}, got {occ_raw.shape}."
            )
        occ_arr = np.where(np.isfinite(occ_raw), occ_raw, 1.0).astype("<f4")
        if np.any(occ_arr != 1.0):
            add_column("occupancy", "f4", occ_arr)

    if b_factors is not None:
        bfac_raw = np.asarray(b_factors, dtype=np.float64)
        if bfac_raw.shape != (atom_count,):
            raise ValueError(
                f"Expected `b_factors` of length {atom_count}, got {bfac_raw.shape}."
            )
        bfac_arr = np.where(np.isfinite(bfac_raw), bfac_raw, 0.0).astype("<f4")
        if np.any(bfac_arr != 0.0):
            add_column("b_factor", "f4", bfac_arr)

    if formal_charges is not None:
        chg_raw = np.asarray(formal_charges, dtype=np.float64)
        if chg_raw.shape != (atom_count,):
            raise ValueError(
                f"Expected `formal_charges` of length {atom_count}, got {chg_raw.shape}."
            )
        chg_clean = np.where(np.isfinite(chg_raw), np.rint(chg_raw), 0.0)
        if np.any(chg_clean != 0.0):
            dtype = _signed_int_dtype(int(chg_clean.min()), int(chg_clean.max()))
            add_column("formal_charge", dtype, chg_clean.astype(np.int64))

    bond_count = 0
    if bonds is not None:
        bond_arr = np.asarray(bonds, dtype=np.int64)
        if bond_arr.size == 0 and bond_arr.ndim == 1:
            bond_arr = bond_arr.reshape(0, 2)
        if bond_arr.ndim != 2 or bond_arr.shape[1] != 2:
            raise ValueError(
                f"Expected `bonds` with shape (N, 2), got {bond_arr.shape}."
            )
        bond_count = len(bond_arr)
        ord_arr = None
        if bond_orders is not None:
            raw_ord = np.asarray(bond_orders)
            if (
                raw_ord.dtype == np.bool_
                or raw_ord.ndim != 1
                or len(raw_ord) != bond_count
            ):
                raise ValueError(
                    f"Expected `bond_orders` of length {bond_count}, got {raw_ord.shape}."
                )
            try:
                ord_int = np.asarray(raw_ord, dtype=np.int64)
            except (TypeError, ValueError) as error:
                raise ValueError("`bond_orders` must contain integers.") from error
            if not np.array_equal(ord_int, raw_ord):
                raise ValueError("`bond_orders` must contain integers.")
            if bond_count > 0 and not np.all(np.isin(ord_int, (1, 2, 3, 4, 15))):
                raise ValueError("`bond_orders` values must be 1, 2, 3, 4, or 15.")
            ord_arr = ord_int.astype("<u1")
        if bond_count > 0:
            if bond_arr.min() < 0 or bond_arr.max() >= atom_count:
                raise ValueError("Bond atom indices out of range.")
            non_self = bond_arr[:, 0] != bond_arr[:, 1]
            bond_arr = bond_arr[non_self]
            if ord_arr is not None:
                ord_arr = ord_arr[non_self]
            if len(bond_arr) > 1:
                low = np.minimum(bond_arr[:, 0], bond_arr[:, 1])
                high = np.maximum(bond_arr[:, 0], bond_arr[:, 1])
                _, unique_idx = np.unique(
                    np.column_stack([low, high]), axis=0, return_index=True
                )
                keep = np.sort(unique_idx)
                bond_arr = bond_arr[keep]
                if ord_arr is not None:
                    ord_arr = ord_arr[keep]
            bond_count = len(bond_arr)
        if bond_count > 0:
            bond_dtype = _uint_code_dtype(atom_count)
            add_column("bond_atom_a", bond_dtype, bond_arr[:, 0])
            add_column("bond_atom_b", bond_dtype, bond_arr[:, 1])
            if ord_arr is not None and np.any(ord_arr != 1):
                add_column("bond_order", "u1", ord_arr)

    header_dict: dict[str, Any] = {
        "atom_count": atom_count,
        "bond_count": bond_count,
        "strings": strings,
        "scalars": scalars,
        "columns": columns,
    }
    if bonds_complete is not None:
        header_dict["bonds_complete"] = bool(bonds_complete)
    header_bytes = json.dumps(header_dict, separators=(",", ":")).encode("utf-8")
    header_pad = (-len(header_bytes)) & 3
    if header_pad:
        header_bytes += b" " * header_pad
    prefix = _HEADER.pack(_MAGIC, _VERSION, len(header_bytes))
    return {
        "data": b"".join([prefix, header_bytes, *buffers]),
        "format": TOPOLOGY_FORMAT,
        "binary": True,
    }


# ---------------------------------------------------------------------------
# Coordinate quantization, in-memory 3D array frames, and streaming
# ---------------------------------------------------------------------------


def validate_precision(value: Any) -> Any:
    if value is None or (isinstance(value, str) and value == "auto"):
        return value
    return positive_number(
        value,
        '`precision` must be "auto", None, or a positive number of angstroms.',
    )


def quantize_frame(
    coordinates: np.ndarray, precision: float, *, exact: bool
) -> Optional[tuple[list[int], np.ndarray]]:
    if coordinates.shape[1] == 0:
        return None
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scaled = np.divide(coordinates, precision, dtype=np.float64)
        if not np.isfinite(scaled).all():
            return None
        origin = np.rint(scaled.min(axis=1))
        if not float(np.abs(origin).max()) <= _MAX_SAFE_ORIGIN:
            return None
        scaled -= origin[:, None]
        steps = np.rint(scaled)
    largest = float(steps.max())
    if not largest <= 65535:
        return None
    if exact:
        magnitude = (float(np.abs(origin).max()) + largest) * precision
        tolerance = max(1e-4, 4 * float(np.spacing(np.float32(magnitude))))
        if float(np.abs(scaled - steps).max()) * precision > tolerance:
            return None
    return origin.astype(np.int64).tolist(), steps.astype("<u2")


def checked_positions(positions: Any, atom_count: int) -> np.ndarray:
    arr = np.asarray(positions, dtype=np.float32)
    expected = (atom_count, 3)
    if arr.shape != expected:
        raise ValueError(f"Expected positions with shape {expected}, got {arr.shape}.")
    return arr


def coordinate_block(frames: Any, *, frame_count: int, atom_count: int) -> bytes:
    if isinstance(frames, np.ndarray):
        block = np.moveaxis(np.asarray(frames, dtype=np.float32), 2, 1)
    else:
        block = np.empty((frame_count, 3, atom_count), dtype=np.float32)
        read = 0
        for offset, positions in enumerate(frames):
            block[offset] = checked_positions(positions, atom_count).T
            read = offset + 1
        if read != frame_count:
            raise ValueError(
                f"Expected {frame_count} trajectory frames, iterated {read}."
            )
    expected = (frame_count, 3, atom_count)
    if block.shape != expected:
        raise ValueError(
            f"Expected coordinate block with shape {expected}, got {block.shape}."
        )
    return block.tobytes(order="C")


class ArrayFrames:
    """Lock-free coordinate backing for in-memory 3D NumPy arrays (`(frames, atoms, 3)`)."""

    thread_isolated = True

    def __init__(
        self,
        xyz: Any,
        *,
        atom_indices: Optional[np.ndarray] = None,
        scale: float = 1.0,
    ) -> None:
        arr = np.asarray(xyz)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"Expected 3D coordinate array with shape (frames, atoms, 3), got {arr.shape}."
            )
        self._xyz: Optional[np.ndarray] = arr
        self._atom_indices = atom_indices
        self._scale = np.float32(scale)
        self.frame_count = int(arr.shape[0])
        self.atom_count = (
            int(arr.shape[1]) if atom_indices is None else len(atom_indices)
        )

    def read_positions(self, frame: int) -> np.ndarray:
        xyz = self._xyz
        if xyz is None:
            raise RuntimeError("Trajectory source is closed.")
        raw = (
            xyz[frame] if self._atom_indices is None else xyz[frame, self._atom_indices]
        )
        arr = np.asarray(raw, dtype=np.float32)
        return arr * self._scale if self._scale != 1.0 else arr

    def read_isolated_positions(self, frame: int) -> Optional[np.ndarray]:
        if self._xyz is None:
            return None
        return self.read_positions(frame)

    def read_frames(self, frames: range) -> np.ndarray:
        xyz = self._xyz
        if xyz is None:
            raise RuntimeError("Trajectory source is closed.")
        stop = None if frames.step < 0 and frames.stop < 0 else frames.stop
        sliced = xyz[frames.start : stop : frames.step]
        if self._atom_indices is not None:
            sliced = sliced[:, self._atom_indices, :]
        arr = np.asarray(sliced, dtype=np.float32)
        return arr * self._scale if self._scale != 1.0 else arr

    def close(self) -> None:
        self._xyz = None


class CoordinateStream:
    """Serve streamed frames as planar float32 over HTTP or uint16/float32 over WebSockets."""

    def __init__(self, frames_source: Any, *, precision: Any) -> None:
        self._source = frames_source
        self.precision = precision

    @property
    def thread_isolated(self) -> bool:
        return bool(self._source.thread_isolated)

    def close(self) -> None:
        self._source.close()

    def planar_frame(self, source_frame: int) -> np.ndarray:
        positions = checked_positions(
            self._source.read_positions(source_frame), self._source.atom_count
        )
        return positions.T.copy(order="C")

    def read(self, source_frame: int) -> tuple[dict[str, Any], np.ndarray]:
        coordinates = self.planar_frame(source_frame)
        precision = self.precision
        if precision is None:
            return {}, coordinates
        grid = COORDINATE_GRID if precision == "auto" else precision
        quantized = quantize_frame(coordinates, grid, exact=precision == "auto")
        if quantized is None:
            if precision == "auto":
                self.precision = None
            return {}, coordinates
        origin, steps = quantized
        return {"encoding": "uint16", "origin": origin, "scale": grid}, steps

    def served_frame(self, source_frame: int) -> Optional[np.ndarray]:
        raw = self._source.read_isolated_positions(source_frame)
        if raw is None:
            return None
        coordinates = checked_positions(raw, self._source.atom_count).T.copy(order="C")
        if not isinstance(self.precision, float):
            return coordinates
        quantized = quantize_frame(coordinates, self.precision, exact=False)
        if quantized is None:
            return coordinates
        origin, steps = quantized
        base = np.asarray(origin, dtype=np.float64)[:, None]
        return ((base + steps) * self.precision).astype(np.float32)
