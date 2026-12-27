"""Shared trajectory topology packing, atom remapping, and coordinate streaming."""

from __future__ import annotations

import json
import math
import struct
from typing import Any, NamedTuple, Optional, Union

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
_SAFE_STR_TYPES = (str, bytes, type(None))

_VALID_BOND_ORDER_LUT = np.zeros(256, dtype=bool)
_VALID_BOND_ORDER_LUT[[1, 2, 3, 4, 15]] = True

_NP_DTYPES = {
    "u1": np.dtype("<u1"),
    "u2": np.dtype("<u2"),
    "u4": np.dtype("<u4"),
    "i2": np.dtype("<i2"),
    "i4": np.dtype("<i4"),
    "f4": np.dtype("<f4"),
}


class PreEncodedStringColumn(NamedTuple):
    """Internal pre-encoded string table and optional packed code column."""

    table: list[str]
    encoded: Optional[tuple[str, Union[np.ndarray, bytes, bytearray]]]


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
    if arr.dtype == np.float32:
        if len(arr) != atom_count:
            raise ValueError(
                f"`b_factors` length ({len(arr)}) must match the shown atom count ({atom_count})."
            )
        if not bool(np.isfinite(arr).all()):
            raise ValueError("`b_factors` must contain only finite numbers.")
        return arr
    try:
        floats = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(type_msg) from error
    if len(floats) != atom_count:
        raise ValueError(
            f"`b_factors` length ({len(floats)}) must match the shown atom count ({atom_count})."
        )
    if not bool(np.isfinite(floats).all()):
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


def _encode_object_bond_orders_fast(
    items: list[Any],
) -> tuple[bool, Optional[np.ndarray]]:
    """Attempt O(N + U) encoding via unique set; returns (handled, encoded)."""
    n = len(items)
    if items.count(None) == n:
        return True, None
    try:
        raw_unique = set(items)
    except TypeError:
        return False, None
    if (
        15 not in raw_unique
        and len(raw_unique) <= max(64, n // 4)
        and all(type(v) in (str, bytes, type(None), int, float) for v in raw_unique)
    ):
        omap = {v: _parse_bond_order_value(v) for v in raw_unique}
        if set(omap.values()) <= {1}:
            return True, None
        return True, np.frombuffer(
            bytearray(map(omap.__getitem__, items)), dtype=np.uint8
        )
    return False, None


def encode_bond_orders(orders: Any) -> Optional[np.ndarray]:
    if orders is None or len(orders) == 0:
        return None
    if isinstance(orders, list):
        handled, fast_result = _encode_object_bond_orders_fast(orders)
        if handled:
            return fast_result
    arr = np.asarray(orders)
    n = len(arr)
    if arr.dtype.kind in ("i", "u"):
        if not bool(np.any(arr != 1)):
            return None
        if arr.dtype == np.uint8 and bool(_VALID_BOND_ORDER_LUT[arr].all()):
            return arr
        encoded = np.ones(n, dtype=np.uint8)
        valid = ((arr >= 1) & (arr <= 4)) | (arr == 15)
        encoded[valid] = arr[valid].astype(np.uint8)
        return encoded if bool(np.any(encoded != 1)) else None
    if arr.dtype.kind == "O":
        items = arr.tolist()
        handled, fast_result = _encode_object_bond_orders_fast(items)
        if handled:
            return fast_result
        encoded = np.fromiter(
            (_parse_bond_order_value(v) for v in items),
            dtype=np.uint8,
            count=n,
        )
        return encoded if bool(np.any(encoded != 1)) else None
    if arr.dtype.kind in ("U", "S"):
        raw_unique_arr, inv = np.unique(arr, return_inverse=True)
        mapped = np.fromiter(
            (_parse_bond_order_value(v) for v in raw_unique_arr.tolist()),
            dtype=np.uint8,
            count=len(raw_unique_arr),
        )
        if not bool(np.any(mapped != 1)):
            return None
        return mapped[inv]
    numeric = np.asarray(arr, dtype=np.float64)
    if not bool(np.any((numeric != 1.0) & np.isfinite(numeric))):
        return None
    encoded = np.ones(n, dtype=np.uint8)
    encoded[numeric == 15] = 15
    aromatic = np.isclose(numeric, 1.5, atol=1e-3)
    encoded[aromatic] = 15
    rounded = np.rint(numeric)
    valid = (~aromatic) & np.isfinite(numeric) & (rounded >= 1) & (rounded <= 4)
    encoded[valid] = rounded[valid].astype(np.uint8)
    return encoded if bool(np.any(encoded != 1)) else None


def _dedup_undirected_bonds(
    low: np.ndarray,
    high: np.ndarray,
    orders: Any = None,
    *,
    encode_raw_orders: bool = False,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Deduplicate undirected bond edges in first-occurrence order, merging duplicate orders.

    When duplicate edges exist and orders are present, prefers aromatic (`15`), else max order
    (`1..4`) — which matches `max` over encoded values `{1, 2, 3, 4, 15}`.
    Returns `(keep_indices_or_None, final_encoded_orders_or_None)`.
    """
    n = len(low)
    if n <= 1:
        final_orders: Optional[np.ndarray] = (
            encode_bond_orders(orders)
            if (encode_raw_orders and orders is not None)
            else orders
        )
        return None, final_orders

    if int(low.min()) >= 0 and int(high.max()) < (1 << 32):
        low_u64 = (
            low.view(np.uint64)
            if (low.dtype == np.int64 and low.flags.c_contiguous)
            else low.astype(np.uint64)
        )
        high_u64 = (
            high.view(np.uint64)
            if (high.dtype == np.int64 and high.flags.c_contiguous)
            else high.astype(np.uint64)
        )
        keys = (low_u64 << np.uint64(32)) | high_u64
        # Fast path 1: already strictly increasing -> zero duplicates.
        if bool(np.all(keys[1:] > keys[:-1])):
            final_orders = (
                encode_bond_orders(orders)
                if (encode_raw_orders and orders is not None)
                else orders
            )
            return None, final_orders
        # Fast path 2: unsorted but zero duplicates (np.sort avoids slow NumPy 2.5 np.unique).
        sorted_keys_only = np.sort(keys)
        if not bool(np.any(sorted_keys_only[1:] == sorted_keys_only[:-1])):
            final_orders = (
                encode_bond_orders(orders)
                if (encode_raw_orders and orders is not None)
                else orders
            )
            return None, final_orders

        # Duplicates exist: preserve exact first-occurrence order and merge duplicate orders.
        sort_idx = np.argsort(keys, kind="stable")
        sorted_keys = keys[sort_idx]
        is_first = np.empty(n, dtype=bool)
        is_first[0] = True
        is_first[1:] = sorted_keys[1:] != sorted_keys[:-1]
        group_starts = np.flatnonzero(is_first)
        first_occ = sort_idx[group_starts]
        order_by_first = np.argsort(first_occ)
        keep = first_occ[order_by_first]

        encoded_orders: Optional[np.ndarray] = (
            encode_bond_orders(orders)
            if (encode_raw_orders and orders is not None)
            else orders
        )
        if encoded_orders is None:
            return keep, None
        merged = np.maximum.reduceat(encoded_orders[sort_idx], group_starts)[
            order_by_first
        ]
        return keep, (merged if bool(np.any(merged != 1)) else None)

    undirected = np.column_stack([low, high])
    unique_pairs, unique_idx, inv = np.unique(
        undirected, axis=0, return_index=True, return_inverse=True
    )
    order_sort = np.argsort(unique_idx)
    keep = unique_idx[order_sort]
    encoded_orders = (
        encode_bond_orders(orders)
        if (encode_raw_orders and orders is not None)
        else orders
    )
    if encoded_orders is None:
        return keep, None
    merged = np.zeros(len(unique_pairs), dtype=np.uint8)
    np.maximum.at(merged, inv, encoded_orders)
    merged = merged[order_sort]
    return keep, (merged if bool(np.any(merged != 1)) else None)


def _contiguous_atom_slice(raw: np.ndarray) -> Optional[slice]:
    """Return a positive-stride slice representing `raw` if exact, else `None`."""
    n = len(raw)
    if n == 0:
        return None
    start = int(raw[0])
    if start < 0:
        return None
    if n == 1:
        return slice(start, start + 1, 1)
    step = int(raw[1] - raw[0])
    if step <= 0:
        return None
    last = int(raw[-1])
    if last - start != step * (n - 1):
        return None
    if bool(np.all(raw[1:] - raw[:-1] == step)):
        return slice(start, last + 1, step)
    return None


class AtomIndexMap:
    """Map source-topology atom indices and bonds onto a viewer's atom subset."""

    def __init__(self, shown_indices: Any, total_atoms: int) -> None:
        raw = np.asarray(shown_indices, dtype=np.intp)
        self.atom_count = len(raw)
        self.total_atoms = int(total_atoms)
        is_strict_inc = self.atom_count <= 1 or bool(np.all(raw[1:] > raw[:-1]))
        if is_strict_inc:
            self.is_full = self.atom_count == self.total_atoms and (
                self.atom_count == 0
                or (int(raw[0]) == 0 and int(raw[-1]) == self.total_atoms - 1)
            )
            self.indices: Optional[np.ndarray] = None if self.is_full else raw
            self.slice: Optional[slice] = (
                None if self.is_full else _contiguous_atom_slice(raw)
            )
            self._sorted: Optional[np.ndarray] = None if self.is_full else raw
            self._order: Optional[np.ndarray] = None
            self._has_duplicates = False
        else:
            self.is_full = False
            self.indices = raw
            self.slice = None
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
        assert self._sorted is not None
        if not self._has_duplicates:
            pos = np.searchsorted(self._sorted, query).clip(max=self.atom_count - 1)
            missing = int(np.count_nonzero(self._sorted[pos] != query))
            if missing:
                raise ValueError(
                    f"{missing} selected atoms are not shown in this view."
                )
            return pos.tolist() if self._order is None else self._order[pos].tolist()
        assert self._order is not None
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
        self,
        pairs: Any,
        raw_orders: Any = None,
        *,
        mask: Optional[np.ndarray] = None,
        pairs_a: Optional[np.ndarray] = None,
        pairs_b: Optional[np.ndarray] = None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if pairs_a is not None and pairs_b is not None:
            pa, pb = pairs_a, pairs_b
            n_pairs = len(pa)
        else:
            pair_arr = np.asarray(pairs, dtype=np.int64)
            n_pairs = len(pair_arr)
            pa = pair_arr[:, 0] if n_pairs > 0 else np.empty(0, dtype=np.int64)
            pb = pair_arr[:, 1] if n_pairs > 0 else np.empty(0, dtype=np.int64)

        if n_pairs == 0 or self.atom_count == 0:
            return None, None

        if isinstance(raw_orders, list) and raw_orders.count(None) == len(raw_orders):
            raw_orders = None

        orders_arr: Any = None
        if raw_orders is not None:
            orders_arr = (
                raw_orders if isinstance(raw_orders, list) else np.asarray(raw_orders)
            )

        mask_arr = None if mask is None else np.asarray(mask, dtype=bool)
        if mask_arr is not None and not bool(np.any(mask_arr)):
            return None, None

        if self.is_full:
            if mask_arr is None or bool(np.all(mask_arr)):
                mapped_a = pa
                mapped_b = pb
                kept_orders: Any = orders_arr
            else:
                mapped_a = pa[mask_arr]
                mapped_b = pb[mask_arr]
                if isinstance(orders_arr, list):
                    kept_orders = [
                        orders_arr[i] for i in np.flatnonzero(mask_arr).tolist()
                    ]
                elif orders_arr is not None:
                    kept_orders = orders_arr[mask_arr]
                else:
                    kept_orders = None
        elif not self._has_duplicates:
            assert self.indices is not None
            use_lut = (
                self.total_atoms <= 10_000_000
                and self.total_atoms <= max(65536, n_pairs * 8)
                and int(pa.min()) >= 0
                and int(pb.min()) >= 0
                and int(pa.max()) < self.total_atoms
                and int(pb.max()) < self.total_atoms
            )
            if use_lut:
                lut = np.full(self.total_atoms, -1, dtype=np.int32)
                lut[self.indices] = np.arange(self.atom_count, dtype=np.int32)
                ma = lut[pa]
                mb = lut[pb]
                keep = (ma >= 0) & (mb >= 0)
                if mask_arr is not None:
                    keep &= mask_arr
                if not bool(np.any(keep)):
                    return None, None
                mapped_a = ma[keep].astype(np.int64, copy=False)
                mapped_b = mb[keep].astype(np.int64, copy=False)
            else:
                assert self._sorted is not None
                pos_a = np.searchsorted(self._sorted, pa).clip(max=self.atom_count - 1)
                pos_b = np.searchsorted(self._sorted, pb).clip(max=self.atom_count - 1)
                keep = (self._sorted[pos_a] == pa) & (self._sorted[pos_b] == pb)
                if mask_arr is not None:
                    keep &= mask_arr
                if not bool(np.any(keep)):
                    return None, None
                if self._order is None:
                    mapped_a = pos_a[keep].astype(np.int64, copy=False)
                    mapped_b = pos_b[keep].astype(np.int64, copy=False)
                else:
                    mapped_a = self._order[pos_a[keep]]
                    mapped_b = self._order[pos_b[keep]]
            if isinstance(orders_arr, list):
                kept_orders = [orders_arr[i] for i in np.flatnonzero(keep).tolist()]
            elif orders_arr is not None:
                kept_orders = orders_arr[keep]
            else:
                kept_orders = None
        else:
            assert self._sorted is not None and self._order is not None
            lo_a = np.searchsorted(self._sorted, pa, side="left")
            hi_a = np.searchsorted(self._sorted, pa, side="right")
            lo_b = np.searchsorted(self._sorted, pb, side="left")
            hi_b = np.searchsorted(self._sorted, pb, side="right")
            keep = (lo_a < hi_a) & (lo_b < hi_b)
            if mask_arr is not None:
                keep &= mask_arr
            if not bool(np.any(keep)):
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
            if isinstance(orders_arr, list):
                kept_orders = [orders_arr[i] for i in exp_idx]
            elif orders_arr is not None:
                kept_orders = orders_arr[np.asarray(exp_idx, dtype=np.intp)]
            else:
                kept_orders = None

        non_self = mapped_a != mapped_b
        if not bool(np.all(non_self)):
            if not bool(np.any(non_self)):
                return None, None
            mapped_a = mapped_a[non_self]
            mapped_b = mapped_b[non_self]
            if isinstance(kept_orders, list):
                kept_orders = [
                    kept_orders[i] for i in np.flatnonzero(non_self).tolist()
                ]
            elif kept_orders is not None:
                kept_orders = kept_orders[non_self]

        low = np.minimum(mapped_a, mapped_b)
        high = np.maximum(mapped_a, mapped_b)
        keep_idx, final_orders = _dedup_undirected_bonds(
            low, high, kept_orders, encode_raw_orders=True
        )
        if keep_idx is not None:
            low = low[keep_idx]
            high = high[keep_idx]
        return np.column_stack([low, high]), final_orders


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


def _raw_to_clean_str(
    value: Any,
    *,
    default: str,
    uppercase: bool = False,
    normalize_elements: bool = False,
) -> str:
    if value is None:
        s = ""
    elif type(value) is bytes:
        s = value.decode("utf-8", errors="replace")
    else:
        s = value
    s = s.replace("\x00", "").strip()
    if normalize_elements:
        s = normalize_element_symbol(s)
    elif uppercase:
        s = s.upper()
    return s or default


def _encode_string_column(
    values: Any,
    atom_count: int,
    *,
    default: str,
    uppercase: bool = False,
    normalize_elements: bool = False,
) -> tuple[list[str], Optional[tuple[str, Union[np.ndarray, bytes, bytearray]]]]:
    if values is None:
        return [default], None
    if isinstance(values, PreEncodedStringColumn):
        return values.table, values.encoded

    items: Optional[list[Any]] = None
    if isinstance(values, list):
        if len(values) != atom_count:
            raise ValueError(
                f"Expected string column of length {atom_count}, got {(len(values),)}."
            )
        items = values
    elif isinstance(values, tuple):
        if len(values) != atom_count:
            raise ValueError(
                f"Expected string column of length {atom_count}, got {(len(values),)}."
            )
        items = list(values)
    elif isinstance(values, np.ndarray) and values.dtype.kind == "O":
        if values.shape != (atom_count,):
            raise ValueError(
                f"Expected string column of length {atom_count}, got {values.shape}."
            )
        items = values.tolist()

    if items is not None:
        if atom_count == 0:
            return [default], None
        try:
            raw_unique: Optional[set[Any]] = set(items)
        except TypeError:
            raw_unique = None
        if raw_unique is not None and all(
            type(v) in _SAFE_STR_TYPES for v in raw_unique
        ):
            cleaned_map = {
                v: _raw_to_clean_str(
                    v,
                    default=default,
                    uppercase=uppercase,
                    normalize_elements=normalize_elements,
                )
                for v in raw_unique
            }
            table = sorted(set(cleaned_map.values()))
            if len(table) == 1:
                return table, None
            table_idx = {s: i for i, s in enumerate(table)}
            code_map = {raw: table_idx[clean] for raw, clean in cleaned_map.items()}
            dtype = _uint_code_dtype(len(table))
            if dtype == "u1":
                return table, ("u1", bytearray(map(code_map.__getitem__, items)))
            codes = np.fromiter(
                map(code_map.__getitem__, items),
                dtype=_NP_DTYPES[dtype],
                count=atom_count,
            )
            return table, (dtype, codes)

    arr = np.asarray(values)
    if arr.shape != (atom_count,):
        raise ValueError(
            f"Expected string column of length {atom_count}, got {arr.shape}."
        )
    if atom_count == 0:
        return [default], None
    if arr.dtype.kind == "S":
        raw_unique_arr, inverse = np.unique(arr, return_inverse=True)
        raw_list = [
            b.decode("utf-8", errors="replace") for b in raw_unique_arr.tolist()
        ]
    elif arr.dtype.kind == "U":
        raw_unique_arr, inverse = np.unique(arr, return_inverse=True)
        raw_list = raw_unique_arr.tolist()
    else:
        raw_unique_arr, inverse = np.unique(
            object_safe_str_array(arr), return_inverse=True
        )
        raw_list = raw_unique_arr.tolist()

    cleaned = []
    for item in raw_list:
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


def _encoded_codes_array(
    encoded: Optional[tuple[str, Union[np.ndarray, bytes, bytearray]]],
    atom_count: int,
) -> np.ndarray:
    if encoded is None:
        return np.zeros(atom_count, dtype=np.uint8)
    dtype_code, buf = encoded
    if isinstance(buf, (bytes, bytearray)):
        return np.frombuffer(buf, dtype=_NP_DTYPES[dtype_code])
    return buf


def _remap_present_codes(table: list[str], codes: np.ndarray) -> PreEncodedStringColumn:
    """Drop unused string table entries after gathering residue/segment codes."""
    n_table = len(table)
    if n_table == 1:
        return PreEncodedStringColumn(table, None)
    counts = np.bincount(codes, minlength=n_table)
    if bool(np.all(counts > 0)):
        dtype = _uint_code_dtype(n_table)
        return PreEncodedStringColumn(table, (dtype, codes))
    present = np.flatnonzero(counts)
    new_table = [table[i] for i in present.tolist()]
    if len(new_table) == 1:
        return PreEncodedStringColumn(new_table, None)
    new_dtype = _uint_code_dtype(len(new_table))
    remap = np.zeros(n_table, dtype=_NP_DTYPES[new_dtype])
    remap[present] = np.arange(len(new_table), dtype=_NP_DTYPES[new_dtype])
    return PreEncodedStringColumn(new_table, (new_dtype, remap[codes]))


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
    _bonds_validated: bool = False,
) -> InlineFile:
    """Pack topology columns into an aligned AMTP v1 binary payload."""
    if atom_count <= 0:
        raise ValueError("`atom_count` must be positive.")

    strings: dict[str, list[str]] = {}
    scalars: dict[str, int] = {}
    buffers: list[Union[bytes, bytearray]] = []
    columns: dict[str, dict[str, Any]] = {}
    offset = 0

    def add_column(
        name: str, dtype_code: str, array: Union[np.ndarray, bytes, bytearray]
    ) -> None:
        nonlocal offset
        if isinstance(array, (bytes, bytearray)):
            raw: Union[bytes, bytearray] = array
        else:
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
    add_strings("comp_ids", "comp_id", comp_ids, default="UNL")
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

    if residue_indices is not None:
        res_arr = np.asarray(residue_indices)
        if res_arr.shape != (atom_count,):
            raise ValueError(
                f"Expected `residue_indices` of length {atom_count}, got {res_arr.shape}."
            )
        if atom_count == 1:
            scalars["residue_index"] = 0
        elif res_arr.dtype.kind in ("i", "u") and bool(
            np.all(res_arr[1:] >= res_arr[:-1])
        ):
            if int(res_arr[0]) == 0 and bool(np.all((res_arr[1:] - res_arr[:-1]) <= 1)):
                n_unique = int(res_arr[-1]) + 1
                if n_unique == 1:
                    scalars["residue_index"] = 0
                else:
                    dtype = _uint_code_dtype(n_unique)
                    add_column("residue_index", dtype, res_arr)
            else:
                changed = res_arr[1:] > res_arr[:-1]
                n_unique = int(np.count_nonzero(changed)) + 1
                if n_unique == 1:
                    scalars["residue_index"] = 0
                else:
                    dtype = _uint_code_dtype(n_unique)
                    res_inv = np.empty(atom_count, dtype=_NP_DTYPES[dtype])
                    res_inv[0] = 0
                    np.cumsum(changed, dtype=_NP_DTYPES[dtype], out=res_inv[1:])
                    add_column("residue_index", dtype, res_inv)
        else:
            unique_res, res_inv = np.unique(res_arr, return_inverse=True)
            if len(unique_res) == 1:
                scalars["residue_index"] = 0
            else:
                dtype = _uint_code_dtype(len(unique_res))
                add_column("residue_index", dtype, res_inv)

    if occupancies is not None:
        occ_in = np.asarray(occupancies)
        if occ_in.shape != (atom_count,):
            raise ValueError(
                f"Expected `occupancies` of length {atom_count}, got {occ_in.shape}."
            )
        if not (occ_in.dtype.kind == "f" and bool(np.all(occ_in == 1.0))):
            if occ_in.dtype == np.float32:
                occ_arr = (
                    occ_in
                    if bool(np.isfinite(occ_in).all())
                    else np.where(np.isfinite(occ_in), occ_in, np.float32(1.0))
                )
            else:
                occ_raw = np.asarray(occ_in, dtype=np.float64)
                occ_arr = (
                    occ_raw.astype("<f4")
                    if bool(np.isfinite(occ_raw).all())
                    else np.where(np.isfinite(occ_raw), occ_raw, 1.0).astype("<f4")
                )
            if bool(np.any(occ_arr != 1.0)):
                add_column("occupancy", "f4", occ_arr)

    if b_factors is not None:
        bfac_in = np.asarray(b_factors)
        if bfac_in.shape != (atom_count,):
            raise ValueError(
                f"Expected `b_factors` of length {atom_count}, got {bfac_in.shape}."
            )
        if not (bfac_in.dtype.kind == "f" and bool(np.all(bfac_in == 0.0))):
            if bfac_in.dtype == np.float32:
                bfac_arr = (
                    bfac_in
                    if bool(np.isfinite(bfac_in).all())
                    else np.where(np.isfinite(bfac_in), bfac_in, np.float32(0.0))
                )
            else:
                bfac_raw = np.asarray(bfac_in, dtype=np.float64)
                bfac_arr = (
                    bfac_raw.astype("<f4")
                    if bool(np.isfinite(bfac_raw).all())
                    else np.where(np.isfinite(bfac_raw), bfac_raw, 0.0).astype("<f4")
                )
            if bool(np.any(bfac_arr != 0.0)):
                add_column("b_factor", "f4", bfac_arr)

    if formal_charges is not None:
        chg_in = np.asarray(formal_charges)
        if chg_in.shape != (atom_count,):
            raise ValueError(
                f"Expected `formal_charges` of length {atom_count}, got {chg_in.shape}."
            )
        if chg_in.dtype.kind in ("i", "u"):
            c_min, c_max = int(chg_in.min()), int(chg_in.max())
            if c_min != 0 or c_max != 0:
                dtype = _signed_int_dtype(c_min, c_max)
                if c_min == c_max:
                    scalars["formal_charge"] = c_min
                else:
                    add_column("formal_charge", dtype, chg_in)
        else:
            chg_raw = np.asarray(chg_in, dtype=np.float64)
            chg_clean = np.where(np.isfinite(chg_raw), np.rint(chg_raw), 0.0)
            c_min, c_max = int(chg_clean.min()), int(chg_clean.max())
            if c_min != 0 or c_max != 0:
                dtype = _signed_int_dtype(c_min, c_max)
                if c_min == c_max:
                    scalars["formal_charge"] = c_min
                else:
                    add_column("formal_charge", dtype, chg_clean.astype(np.int64))

    bond_count = 0
    if bonds is not None:
        if _bonds_validated:
            bond_arr = np.asarray(bonds)
            bond_count = len(bond_arr)
            if bond_count > 0:
                bond_dtype = _uint_code_dtype(atom_count)
                add_column("bond_atom_a", bond_dtype, bond_arr[:, 0])
                add_column("bond_atom_b", bond_dtype, bond_arr[:, 1])
                if bond_orders is not None:
                    add_column("bond_order", "u1", bond_orders)
        else:
            bond_arr = np.asarray(bonds, dtype=np.int64)
            if bond_arr.size == 0 and bond_arr.ndim == 1:
                bond_arr = bond_arr.reshape(0, 2)
            if bond_arr.ndim != 2 or bond_arr.shape[1] != 2:
                raise ValueError(
                    f"Expected `bonds` with shape (N, 2), got {bond_arr.shape}."
                )
            bond_count = len(bond_arr)
            ord_arr: Optional[np.ndarray] = None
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
                if raw_ord.dtype == np.uint8:
                    if bond_count > 0 and not bool(
                        _VALID_BOND_ORDER_LUT[raw_ord].all()
                    ):
                        raise ValueError(
                            "`bond_orders` values must be 1, 2, 3, 4, or 15."
                        )
                    ord_arr = raw_ord
                else:
                    try:
                        ord_int = np.asarray(raw_ord, dtype=np.int64)
                    except (TypeError, ValueError) as error:
                        raise ValueError(
                            "`bond_orders` must contain integers."
                        ) from error
                    if not np.array_equal(ord_int, raw_ord):
                        raise ValueError("`bond_orders` must contain integers.")
                    if bond_count > 0 and not bool(
                        np.all(((ord_int >= 1) & (ord_int <= 4)) | (ord_int == 15))
                    ):
                        raise ValueError(
                            "`bond_orders` values must be 1, 2, 3, 4, or 15."
                        )
                    ord_arr = ord_int.astype("<u1")
            if bond_count > 0:
                if int(bond_arr.min()) < 0 or int(bond_arr.max()) >= atom_count:
                    raise ValueError("Bond atom indices out of range.")
                non_self = bond_arr[:, 0] != bond_arr[:, 1]
                if not bool(np.all(non_self)):
                    bond_arr = bond_arr[non_self]
                    if ord_arr is not None:
                        ord_arr = ord_arr[non_self]
                if len(bond_arr) > 1:
                    low = np.minimum(bond_arr[:, 0], bond_arr[:, 1])
                    high = np.maximum(bond_arr[:, 0], bond_arr[:, 1])
                    keep, ord_arr = _dedup_undirected_bonds(low, high, ord_arr)
                    if keep is not None:
                        bond_arr = bond_arr[keep]
                bond_count = len(bond_arr)
            if bond_count > 0:
                bond_dtype = _uint_code_dtype(atom_count)
                add_column("bond_atom_a", bond_dtype, bond_arr[:, 0])
                add_column("bond_atom_b", bond_dtype, bond_arr[:, 1])
                if ord_arr is not None and bool(np.any(ord_arr != 1)):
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
    n = coordinates.shape[1]
    if n == 0:
        return None
    p64 = np.float64(precision)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        inv_p = 1.0 / precision
        use_mul = (
            math.isfinite(inv_p) and inv_p.is_integer() and precision == 1.0 / inv_p
        )
        inv_p64 = np.float64(inv_p) if use_mul else np.float64(0.0)
        c_min = coordinates.min(axis=1)
        c_max = coordinates.max(axis=1)
        if not (bool(np.isfinite(c_min).all()) and bool(np.isfinite(c_max).all())):
            return None
        if use_mul:
            min_s = c_min.astype(np.float64) * inv_p64
            max_s = c_max.astype(np.float64) * inv_p64
        else:
            min_s = c_min.astype(np.float64) / p64
            max_s = c_max.astype(np.float64) / p64
        if not (bool(np.isfinite(min_s).all()) and bool(np.isfinite(max_s).all())):
            return None
        origin = np.rint(min_s)
        abs_origin_max = float(np.abs(origin).max())
        if not abs_origin_max <= _MAX_SAFE_ORIGIN:
            return None
        largest = float(np.rint(max_s - origin).max())
        if not largest <= 65535.0:
            return None

        tolerance = 0.0
        if exact:
            magnitude = (abs_origin_max + largest) * precision
            tolerance = max(1e-4, 4 * float(np.spacing(np.float32(magnitude))))
            if n > 256:
                probe = coordinates[:, :256]
                p_buf = (
                    np.multiply(probe, inv_p64, dtype=np.float64)
                    if use_mul
                    else np.divide(probe, p64, dtype=np.float64)
                )
                p_buf -= origin[:, None]
                p_steps = np.rint(p_buf)
                p_buf -= p_steps
                np.abs(p_buf, out=p_buf)
                if float(p_buf.max()) * precision > tolerance:
                    return None

        if n < 8192:
            scaled = (
                np.multiply(coordinates, inv_p64, dtype=np.float64)
                if use_mul
                else np.divide(coordinates, p64, dtype=np.float64)
            )
            scaled -= origin[:, None]
            if exact:
                steps = np.rint(scaled)
                scaled -= steps
                np.abs(scaled, out=scaled)
                if float(scaled.max()) * precision > tolerance:
                    return None
                return origin.astype(np.int64).tolist(), steps.astype("<u2")
            np.rint(scaled, out=scaled)
            return origin.astype(np.int64).tolist(), scaled.astype("<u2")

        chunk = 32768
        out = np.empty((3, n), dtype="<u2")
        c_size = min(n, chunk)
        buf = np.empty(c_size, dtype=np.float64)
        rbuf = np.empty(c_size, dtype=np.float64) if exact else None
        for axis in range(3):
            row = coordinates[axis]
            out_row = out[axis]
            o = float(origin[axis])
            for lo in range(0, n, c_size):
                hi = min(lo + c_size, n)
                b = buf[: hi - lo]
                if use_mul:
                    np.multiply(row[lo:hi], inv_p64, out=b, dtype=np.float64)
                else:
                    np.divide(row[lo:hi], p64, out=b, dtype=np.float64)
                b -= o
                if exact:
                    assert rbuf is not None
                    rb = rbuf[: hi - lo]
                    np.rint(b, out=rb)
                    b -= rb
                    np.abs(b, out=b)
                    if float(b.max()) * precision > tolerance:
                        return None
                    out_row[lo:hi] = rb
                else:
                    np.rint(b, out=b)
                    out_row[lo:hi] = b
    return origin.astype(np.int64).tolist(), out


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
    lock_free = True

    def __init__(
        self,
        xyz: Any,
        *,
        atom_indices: Optional[np.ndarray] = None,
        atom_slice: Optional[slice] = None,
        scale: float = 1.0,
    ) -> None:
        arr = np.asarray(xyz)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(
                f"Expected 3D coordinate array with shape (frames, atoms, 3), got {arr.shape}."
            )
        self._xyz: Optional[np.ndarray] = arr
        self._atom_indices = atom_indices
        if atom_indices is None:
            resolved_slice: Optional[slice] = None
        else:
            resolved_slice = (
                atom_slice
                if atom_slice is not None
                else _contiguous_atom_slice(np.asarray(atom_indices, dtype=np.intp))
            )
            if resolved_slice is not None:
                start = resolved_slice.start
                stop = resolved_slice.stop
                step = 1 if resolved_slice.step is None else resolved_slice.step
                if (
                    isinstance(start, bool)
                    or isinstance(stop, bool)
                    or isinstance(step, bool)
                    or not isinstance(start, (int, np.integer))
                    or not isinstance(stop, (int, np.integer))
                    or not isinstance(step, (int, np.integer))
                    or int(step) <= 0
                    or int(start) < 0
                    or int(stop) < 0
                    or int(stop) > arr.shape[1]
                    or len(range(int(start), int(stop), int(step))) != len(atom_indices)
                ):
                    resolved_slice = None
        self._atom_slice = resolved_slice
        self._scale = np.float32(scale)
        self._has_scale = bool(self._scale != np.float32(1.0))
        self.frame_count = int(arr.shape[0])
        self.atom_count = (
            int(arr.shape[1]) if atom_indices is None else len(atom_indices)
        )

    def _raw_frame_from(self, xyz: np.ndarray, frame: int) -> np.ndarray:
        if self._atom_slice is not None:
            return xyz[frame, self._atom_slice]
        return (
            xyz[frame] if self._atom_indices is None else xyz[frame, self._atom_indices]
        )

    def _positions_from(self, xyz: np.ndarray, frame: int) -> np.ndarray:
        arr = np.asarray(self._raw_frame_from(xyz, frame), dtype=np.float32)
        return arr * self._scale if self._has_scale else arr

    def _planar_positions_from(self, xyz: np.ndarray, frame: int) -> np.ndarray:
        raw = np.asarray(self._raw_frame_from(xyz, frame), dtype=np.float32)
        if self._has_scale:
            out = np.empty((3, self.atom_count), dtype=np.float32)
            np.multiply(raw.T, self._scale, out=out)
            return out
        return raw.T.copy(order="C")

    def _raw_frame(self, frame: int) -> np.ndarray:
        xyz = self._xyz
        if xyz is None:
            raise RuntimeError("Trajectory source is closed.")
        return self._raw_frame_from(xyz, frame)

    def read_positions(self, frame: int) -> np.ndarray:
        xyz = self._xyz
        if xyz is None:
            raise RuntimeError("Trajectory source is closed.")
        return self._positions_from(xyz, frame)

    def read_planar_positions(self, frame: int) -> np.ndarray:
        xyz = self._xyz
        if xyz is None:
            raise RuntimeError("Trajectory source is closed.")
        return self._planar_positions_from(xyz, frame)

    def read_isolated_positions(self, frame: int) -> Optional[np.ndarray]:
        xyz = self._xyz
        if xyz is None:
            return None
        return self._positions_from(xyz, frame)

    def read_isolated_planar_positions(self, frame: int) -> Optional[np.ndarray]:
        xyz = self._xyz
        if xyz is None:
            return None
        return self._planar_positions_from(xyz, frame)

    def read_frames(self, frames: range) -> np.ndarray:
        xyz = self._xyz
        if xyz is None:
            raise RuntimeError("Trajectory source is closed.")
        stop = None if frames.step < 0 and frames.stop < 0 else frames.stop
        sliced = xyz[frames.start : stop : frames.step]
        if self._atom_slice is not None:
            sliced = sliced[:, self._atom_slice, :]
        elif self._atom_indices is not None:
            sliced = sliced[:, self._atom_indices, :]
        arr = np.asarray(sliced, dtype=np.float32)
        return arr * self._scale if self._has_scale else arr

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

    @property
    def lock_free(self) -> bool:
        return bool(getattr(self._source, "lock_free", False))

    def close(self) -> None:
        self._source.close()

    def planar_frame(self, source_frame: int) -> np.ndarray:
        read_planar = getattr(self._source, "read_planar_positions", None)
        if read_planar is not None:
            return read_planar(source_frame)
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
        read_iso_planar = getattr(self._source, "read_isolated_planar_positions", None)
        if read_iso_planar is not None:
            coordinates = read_iso_planar(source_frame)
            if coordinates is None:
                return None
        else:
            raw = self._source.read_isolated_positions(source_frame)
            if raw is None:
                return None
            coordinates = checked_positions(raw, self._source.atom_count).T.copy(
                order="C"
            )
        if not isinstance(self.precision, float):
            return coordinates
        quantized = quantize_frame(coordinates, self.precision, exact=False)
        if quantized is None:
            return coordinates
        origin, steps = quantized
        base = np.asarray(origin, dtype=np.float64)[:, None]
        return ((base + steps) * self.precision).astype(np.float32)
