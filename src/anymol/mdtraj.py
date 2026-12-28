"""MDTraj integration for `MolView.from_mdtraj`."""

from __future__ import annotations

import itertools
import numbers
import operator
import weakref
from typing import TYPE_CHECKING, Any, Optional, TypeVar, cast

import numpy as np

from ._scene import _is_int_ndarray
from ._trajectory import (
    _NP_DTYPES,
    ArrayFrames,
    AtomIndexMap,
    CoordinateStream,
    PreEncodedStringColumn,
    _dedup_undirected_bonds,
    _encode_string_column,
    _encoded_codes_array,
    _remap_present_codes,
    _uint_code_dtype,
    coordinate_block,
    normalize_element_symbol,
    pack_topology,
    resolve_frame_range,
    validate_b_factors,
    validate_trajectory_slice,
)
from .molview import MolView, validate_view_options

if TYPE_CHECKING:
    from ._sources import InlineFile

_ViewT = TypeVar("_ViewT", bound=MolView)
_NM_TO_ANGSTROM = 10.0

_BOND_TYPE_ORDERS = {
    "Single": 1,
    "Amide": 1,
    "Double": 2,
    "Triple": 3,
    "Aromatic": 15,
}
_NUCLEIC_RESNAMES = frozenset(
    {
        "A",
        "C",
        "G",
        "U",
        "I",
        "DA",
        "DC",
        "DG",
        "DT",
        "DU",
        "DI",
        "A5",
        "C5",
        "G5",
        "U5",
        "A3",
        "C3",
        "G3",
        "U3",
        "DA5",
        "DC5",
        "DG5",
        "DT5",
        "DA3",
        "DC3",
        "DG3",
        "DT3",
        "RA",
        "RC",
        "RG",
        "RU",
        "RA5",
        "RC5",
        "RG5",
        "RU5",
        "RA3",
        "RC3",
        "RG3",
        "RU3",
        "ADE",
        "CYT",
        "GUA",
        "URA",
        "THY",
        "DADE",
        "DCYT",
        "DGUA",
        "DTHY",
    }
)
_NUCLEIC_O3_NAMES = frozenset({"O3'", "O3*"})
_CA_ION_RESNAMES = frozenset({"CA", "CA2", "CA2+", "CAL"})
_FF_ION_RESNAME_ELEMENTS: dict[str, str] = {
    "POT": "K",
    "K+": "K",
    "SOD": "NA",
    "NA+": "NA",
    "CLA": "CL",
    "CL-": "CL",
    "CAL": "CA",
    "CA2": "CA",
    "CA2+": "CA",
    "CES": "CS",
    "LIT": "LI",
    "RUB": "RB",
    "MG2+": "MG",
    "ZN2+": "ZN",
}

# Exact 27 residue names in MDTraj's residues.xml that declare <Bond from="-C" to="N"/>.
_MDTRAJ_STD_PEPTIDE_NEXT = frozenset(
    {
        "AIB",
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "FOR",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "NH2",
        "NME",
        "ORN",
        "PCA",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "UNK",
        "VAL",
    }
)
# Exact 8 residue names in MDTraj's residues.xml that declare <Bond from="-OP3" to="P"/>.
_MDTRAJ_STD_NUCLEIC_NEXT = frozenset({"A", "C", "G", "U", "DA", "DC", "DG", "DT"})
_MDTRAJ_NTERM_CAPS = frozenset({"ACE", "FOR"})
_MDTRAJ_CTERM_CAPS = frozenset({"NH2", "NME"})

_WATER_RESNAMES = frozenset(
    {
        "HOH",
        "WAT",
        "SOL",
        "DOD",
        "H2O",
        "OH2",
        "TIP",
        "TIP3",
        "TIP3P",
        "TIP4",
        "TIP4P",
        "TIP4PEW",
        "TIP5",
        "TIP5P",
        "SPC",
        "SPCE",
        "OPC",
        "OPC3",
        "SWM4",
    }
)
_NON_COVALENT_RESNAMES = frozenset(
    {
        "SO4",
        "PO4",
        "EOH",
        "EDO",
        "GOL",
        "DMS",
        "PEG",
        "MPD",
        "ACT",
        "FMT",
        "POPC",
        "POPE",
        "DPPC",
        "DOPC",
        "DMPC",
        "POPI",
        "POPS",
        "CHL1",
        "CHOL",
    }
)
_STD_POLYMER_RESNAMES = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "CYX",
        "GLN",
        "GLU",
        "GLY",
        "HID",
        "HIE",
        "HIP",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
        "A",
        "C",
        "G",
        "U",
        "DA",
        "DC",
        "DG",
        "DT",
    }
)
_METALS = frozenset(
    {
        "LI",
        "BE",
        "NA",
        "MG",
        "AL",
        "K",
        "CA",
        "SC",
        "TI",
        "V",
        "CR",
        "MN",
        "FE",
        "CO",
        "NI",
        "CU",
        "ZN",
        "GA",
        "RB",
        "SR",
        "Y",
        "ZR",
        "NB",
        "MO",
        "TC",
        "RU",
        "RH",
        "PD",
        "AG",
        "CD",
        "IN",
        "SN",
        "CS",
        "BA",
        "LA",
        "CE",
        "PR",
        "ND",
        "PM",
        "SM",
        "EU",
        "GD",
        "TB",
        "DY",
        "HO",
        "ER",
        "TM",
        "YB",
        "LU",
        "HF",
        "TA",
        "W",
        "RE",
        "OS",
        "IR",
        "PT",
        "AU",
        "HG",
        "TL",
        "PB",
        "BI",
        "PO",
        "FR",
        "RA",
        "AC",
        "TH",
        "PA",
        "U",
        "NP",
        "PU",
        "AM",
        "CM",
        "BK",
        "CF",
        "ES",
        "FM",
        "MD",
        "NO",
        "LR",
    }
)
_NON_HEAVY_COVALENT_ELEMENTS = _METALS | frozenset({"", "H", "D", "X"})
_COVALENT_RADII_NM: dict[str, float] = {
    "C": 0.076,
    "N": 0.071,
    "O": 0.066,
    "S": 0.105,
    "P": 0.107,
    "SE": 0.120,
    "F": 0.057,
    "CL": 0.102,
    "BR": 0.120,
    "I": 0.139,
    "B": 0.084,
    "SI": 0.111,
}
_DEFAULT_COVALENT_RADIUS_NM = 0.076
_COVALENT_TOL_NM = 0.020

_MIC_SHIFTS = np.array(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=np.float64,
)
_BOGUS_INTER_DIST_NM = 0.25
_BOGUS_INTER_DIST2_NM = _BOGUS_INTER_DIST_NM * _BOGUS_INTER_DIST_NM
_MIN_COVALENT_DIST_NM = 0.01
_MIN_COVALENT_DIST2_NM = _MIN_COVALENT_DIST_NM * _MIN_COVALENT_DIST_NM
_DISULFIDE_MAX_DIST_NM = 0.25
_DISULFIDE_MAX_DIST2_NM = _DISULFIDE_MAX_DIST_NM * _DISULFIDE_MAX_DIST_NM
_ADJ_COVALENT_MAX_DIST_NM = 0.185
_ADJ_COVALENT_MAX_DIST2_NM = _ADJ_COVALENT_MAX_DIST_NM * _ADJ_COVALENT_MAX_DIST_NM
_ISO_BBOX_PAD_NM = 0.30

_AG_INDEX = operator.attrgetter("index")
_AG_NAME = operator.attrgetter("name")
_AG_ELEMENT = operator.attrgetter("element")
_AG_RESSEQ = operator.attrgetter("resSeq")
_AG_RES_INDEX = operator.attrgetter("residue.index")
_AG_RES_SEGID = operator.attrgetter("segment_id")
_AG_RES_CHAIN_IDX = operator.attrgetter("chain.index")
_AG_FORMAL_CHARGE = operator.attrgetter("formal_charge")
_AG_BOND_TYPE = operator.attrgetter("type")
_AG_BOND_ORDER = operator.attrgetter("order")


def _require_mdtraj() -> Any:
    try:
        import mdtraj as md
    except ImportError as error:
        raise ImportError(
            "Install anymol[mdtraj] to use MolView.from_mdtraj."
        ) from error
    return md


def _chain_label(index: int) -> str:
    label = []
    value = index
    while True:
        value, rem = divmod(value, 26)
        label.append(chr(ord("A") + rem))
        if value == 0:
            break
        value -= 1
    return "".join(reversed(label))


def _validate_atom_indices(values: Any, total_atoms: int) -> np.ndarray:
    message = "`atom_indices` must be a 1D sequence or array of integer atom indices."
    if isinstance(values, (str, bytes, bytearray, dict, bool)):
        raise TypeError(message)
    if isinstance(values, np.ndarray) and not isinstance(values, np.ma.MaskedArray):
        if values.ndim == 1 and values.dtype.kind in ("i", "u"):
            if len(values) == 0:
                return np.empty(0, dtype=np.intp)
            if int(values.min()) >= 0 and int(values.max()) < total_atoms:
                return np.asarray(values, dtype=np.intp)
            bad = int(values[np.flatnonzero((values < 0) | (values >= total_atoms))[0]])
            raise ValueError(
                f"Atom index {bad} out of range for trajectory with {total_atoms} atoms."
            )
    elif type(values) is list:
        if not values:
            return np.empty(0, dtype=np.intp)
        if set(map(type, values)) == {int}:
            int_values = cast(list[int], values)
            if min(int_values) >= 0 and max(int_values) < total_atoms:
                return np.asarray(int_values, dtype=np.intp)
    try:
        items = list(values)
    except TypeError:
        raise TypeError(message) from None
    checked = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise TypeError(message)
        iv = int(item)
        if not 0 <= iv < total_atoms:
            raise ValueError(
                f"Atom index {iv} out of range for trajectory with {total_atoms} atoms."
            )
        checked.append(iv)
    return np.asarray(checked, dtype=np.intp)


def _bond_order(bond: Any) -> int:
    type_name = getattr(bond.type, "name", None) or (
        str(bond.type) if bond.type is not None else ""
    )
    if type_name == "Aromatic":
        return 15
    if bond.order in (1, 2, 3, 4):
        return int(bond.order)
    return _BOND_TYPE_ORDERS.get(type_name, 1)


def _extract_mdtraj_orders(raw_bonds: Any) -> Optional[np.ndarray]:
    """Extract encoded bond orders from an MDTraj bond sequence using unique-value maps."""
    if not raw_bonds:
        return None
    t_list = list(map(_AG_BOND_TYPE, raw_bonds))
    o_list = list(map(_AG_BOND_ORDER, raw_bonds))
    t_set = set(t_list)
    o_set = set(o_list)

    t_map: dict[Any, int] = {}
    t_all_one = True
    for t in t_set:
        if t is None:
            t_map[t] = 1
        else:
            tn = getattr(t, "name", None) or str(t)
            v = 15 if tn == "Aromatic" else _BOND_TYPE_ORDERS.get(tn, 1)
            t_map[t] = v
            if v != 1:
                t_all_one = False

    o_map: dict[Any, int] = {}
    o_has_non1 = False
    for o in o_set:
        if o in (1, 2, 3, 4):
            iv = int(o)
            o_map[o] = iv
            if iv != 1:
                o_has_non1 = True
        else:
            o_map[o] = 0

    if t_all_one and not o_has_non1:
        return None
    if t_all_one:
        o_direct = {o: (v if v != 0 else 1) for o, v in o_map.items()}
        return np.frombuffer(
            bytearray(map(o_direct.__getitem__, o_list)), dtype=np.uint8
        )
    if o_set == {None}:
        return np.frombuffer(bytearray(map(t_map.__getitem__, t_list)), dtype=np.uint8)

    tc = np.frombuffer(bytearray(map(t_map.__getitem__, t_list)), dtype=np.uint8)
    oc = np.frombuffer(bytearray(map(o_map.__getitem__, o_list)), dtype=np.uint8)
    res = np.where(tc == 15, np.uint8(15), np.where(oc != 0, oc, tc))
    return res if bool(np.any(res != 1)) else None


def _fill_chain_fallbacks(chain_explicit: list[str], extra_used: set[str]) -> list[str]:
    """Fill empty chain IDs with distinct unused `_chain_label` values."""
    used = {cid for cid in chain_explicit if cid} | extra_used
    auto_idx = 0
    resolved: list[str] = []
    for cid in chain_explicit:
        if cid:
            resolved.append(cid)
        else:
            cand = _chain_label(auto_idx)
            auto_idx += 1
            while cand in used:
                cand = _chain_label(auto_idx)
                auto_idx += 1
            used.add(cand)
            resolved.append(cand)
    return resolved


def _prepare_mic_box(
    box0_nm: Optional[np.ndarray],
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    if box0_nm is None:
        return None
    box = np.asarray(box0_nm, dtype=np.float64)
    if box.shape != (3, 3) or not bool(np.all(np.isfinite(box))):
        return None
    if abs(float(np.linalg.det(box))) < 1e-6:
        return None
    return box, np.linalg.inv(box), _MIC_SHIFTS @ box


def _min_image_dist_nm(
    dr: np.ndarray,
    box0_nm: Optional[np.ndarray],
    *,
    _prepared_box: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> float:
    """Compute exact Euclidean or 27-image triclinic minimum-image distance in nm."""
    dr64 = np.asarray(dr, dtype=np.float64)
    raw_d2 = float(np.dot(dr64, dr64))
    if not np.isfinite(raw_d2):
        return float("nan")
    prepared = _prepared_box if _prepared_box is not None else _prepare_mic_box(box0_nm)
    if prepared is None:
        return float(np.sqrt(raw_d2))
    box, inv_box, shift_vecs = prepared
    frac = dr64 @ inv_box
    base = (frac - np.round(frac)) @ box
    cand = base[None, :] - shift_vecs
    cand_d2 = np.einsum("ij,ij->i", cand, cand)
    return float(np.sqrt(min(raw_d2, float(cand_d2.min()))))


def _filter_mdtraj_standard_bonds(
    raw_bonds: Any,
    pa: np.ndarray,
    pb: np.ndarray,
    res_idx: np.ndarray,
    xyz0_nm: np.ndarray,
    box0_nm: Optional[np.ndarray],
) -> Optional[list[int]]:
    """Return ascending indices of bogus MDTraj create_standard_bonds() links to drop, or None."""
    n_atoms = len(res_idx)
    if (
        len(pa) == 0
        or xyz0_nm.ndim != 2
        or xyz0_nm.shape[1] != 3
        or xyz0_nm.shape[0] < n_atoms
        or int(pa.min()) < 0
        or int(pb.min()) < 0
        or int(pa.max()) >= n_atoms
        or int(pb.max()) >= n_atoms
    ):
        return None

    inter_idx = np.flatnonzero(res_idx[pa] != res_idx[pb])
    if len(inter_idx) == 0:
        return None

    diff = xyz0_nm[pb[inter_idx]] - xyz0_nm[pa[inter_idx]]
    d2 = np.einsum("ij,ij->i", diff, diff)
    long_rel = np.flatnonzero(d2 > _BOGUS_INTER_DIST2_NM)
    if len(long_rel) == 0:
        return None

    drop: list[int] = []
    chain_pos_cache: dict[int, dict[int, int]] = {}
    box_ready = False
    prepared_box: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None

    for bi in inter_idx[long_rel].tolist():
        bond = raw_bonds[bi]
        if bond.type is not None or bond.order is not None:
            continue
        a1, a2 = bond[0], bond[1]
        n1, n2 = a1.name, a2.name
        if not (
            (n1 == "C" and n2 == "N")
            or (n1 == "N" and n2 == "C")
            or (n1 == "OP3" and n2 == "P")
            or (n1 == "P" and n2 == "OP3")
        ):
            continue

        r1, r2 = a1.residue, a2.residue
        ch = r1.chain
        if ch.index != r2.chain.index:
            continue

        ch_res = getattr(ch, "_residues", None)
        if not isinstance(ch_res, list):
            ch_res = list(ch.residues)
        if len(ch_res) < 2:
            continue

        base_idx = ch_res[0].index
        p1 = r1.index - base_idx
        p2 = r2.index - base_idx
        if not (
            0 <= p1 < len(ch_res)
            and 0 <= p2 < len(ch_res)
            and ch_res[p1] is r1
            and ch_res[p2] is r2
        ):
            pos_map = chain_pos_cache.get(id(ch))
            if pos_map is None:
                pos_map = {id(r): idx for idx, r in enumerate(ch_res)}
                chain_pos_cache[id(ch)] = pos_map
            p1 = pos_map.get(id(r1), -9)
            p2 = pos_map.get(id(r2), -9)

        idx1 = int(pa[bi])
        idx2 = int(pb[bi])
        if p2 == p1 + 1:
            a_prev, a_next, r_prev, r_next, idx_prev, idx_next = (
                a1,
                a2,
                r1,
                r2,
                idx1,
                idx2,
            )
        elif p1 == p2 + 1:
            a_prev, a_next, r_prev, r_next, idx_prev, idx_next = (
                a2,
                a1,
                r2,
                r1,
                idx2,
                idx1,
            )
        else:
            continue

        is_bogus_cn = (
            a_prev.name == "C"
            and a_next.name == "N"
            and r_next.name in _MDTRAJ_STD_PEPTIDE_NEXT
            and (
                int(r_next.resSeq) - int(r_prev.resSeq) != 1
                or (
                    r_prev.name in _MDTRAJ_NTERM_CAPS
                    and r_next.name in _MDTRAJ_CTERM_CAPS
                )
            )
        )
        is_bogus_op3 = (
            not is_bogus_cn
            and a_prev.name == "OP3"
            and a_next.name == "P"
            and r_next.name in _MDTRAJ_STD_NUCLEIC_NEXT
        )
        if not (is_bogus_cn or is_bogus_op3):
            continue

        if not box_ready:
            prepared_box = _prepare_mic_box(box0_nm)
            box_ready = True
        dist_nm = _min_image_dist_nm(
            xyz0_nm[idx_next] - xyz0_nm[idx_prev],
            None,
            _prepared_box=prepared_box,
        )
        if dist_nm > _BOGUS_INTER_DIST_NM:
            drop.append(bi)

    return drop if drop else None


def _key_in_sorted(key: int, sorted_keys: np.ndarray) -> bool:
    if len(sorted_keys) == 0:
        return False
    pos = int(np.searchsorted(sorted_keys, key))
    return pos < len(sorted_keys) and int(sorted_keys[pos]) == key


def _keys_in_sorted(keys: np.ndarray, sorted_keys: np.ndarray) -> np.ndarray:
    if len(sorted_keys) == 0 or len(keys) == 0:
        return np.zeros(len(keys), dtype=bool)
    pos = np.searchsorted(sorted_keys, keys)
    valid = pos < len(sorted_keys)
    out = np.zeros(len(keys), dtype=bool)
    out[valid] = sorted_keys[pos[valid]] == keys[valid]
    return out


def _has_valid_coords(shown_xyz: np.ndarray) -> bool:
    if shown_xyz.ndim != 2 or shown_xyz.shape[1] != 3 or shown_xyz.shape[0] < 2:
        return False
    n = shown_xyz.shape[0]
    step = max(1, n // 256)
    sample = shown_xyz[::step]
    sample_finite = sample[np.all(np.isfinite(sample), axis=1)]
    if sample_finite.shape[0] >= 2 and bool(
        np.any(
            sample_finite.max(axis=0).astype(np.float64)
            - sample_finite.min(axis=0).astype(np.float64)
            > 1e-4
        )
    ):
        return True
    if step == 1:
        return False
    finite = shown_xyz[np.all(np.isfinite(shown_xyz), axis=1)]
    if finite.shape[0] < 2:
        return False
    return bool(
        np.any(
            finite.max(axis=0).astype(np.float64)
            - finite.min(axis=0).astype(np.float64)
            > 1e-4
        )
    )


def _has_missing_covalent_bonds(
    *,
    atom_count: int,
    atom_names: list[str],
    elements_col: PreEncodedStringColumn,
    comp_col: Any,
    comp_table_for_check: Optional[list[str]],
    dense_res: np.ndarray,
    counts: np.ndarray,
    dense_chain: np.ndarray,
    inter_a: np.ndarray,
    inter_b: np.ndarray,
    shown_xyz: np.ndarray,
) -> bool:
    """Detect missing inter-residue covalent/disulfide bonds (e.g. MDTraj load_pdbx)."""
    if not _has_valid_coords(shown_xyz):
        return False

    n_dense = len(counts)
    stride = np.int64(n_dense + 1)
    stride_int = int(stride)
    if len(inter_a) > 0:
        inter_keys_sorted = np.unique(
            np.minimum(inter_a, inter_b).astype(np.int64) * stride
            + np.maximum(inter_a, inter_b).astype(np.int64)
        )
    else:
        inter_keys_sorted = np.empty(0, dtype=np.int64)

    comp_codes: Optional[np.ndarray] = None
    if isinstance(comp_col, PreEncodedStringColumn) and comp_col.encoded is not None:
        comp_codes = _encoded_codes_array(comp_col.encoded, atom_count)

    # 1. Missing CYS.SG-CYS.SG disulfide (no HG/HG1, 0.01 < d < 0.25 nm, unbonded).
    has_cys = bool(comp_table_for_check) and any(
        c.strip().upper() == "CYS" for c in comp_table_for_check
    )
    if has_cys:
        if isinstance(comp_col, PreEncodedStringColumn):
            cys_lut = np.array(
                [s.strip().upper() == "CYS" for s in comp_col.table], dtype=bool
            )
            if comp_codes is None:
                cys_atom_idx = (
                    np.arange(atom_count, dtype=np.intp)
                    if bool(cys_lut[0])
                    else np.empty(0, dtype=np.intp)
                )
            else:
                cys_atom_idx = np.flatnonzero(cys_lut[comp_codes])
        else:
            cys_atom_idx = np.fromiter(
                (i for i, s in enumerate(comp_col) if s.strip().upper() == "CYS"),
                dtype=np.intp,
            )

        if len(cys_atom_idx) >= 2:
            sg_by_res: dict[int, list[int]] = {}
            hg_res: set[int] = set()
            for ai in cys_atom_idx.tolist():
                aname = atom_names[ai].strip().upper()
                if aname == "SG":
                    sg_by_res.setdefault(int(dense_res[ai]), []).append(ai)
                elif aname in ("HG", "HG1"):
                    hg_res.add(int(dense_res[ai]))
            sg_atoms_list: list[int] = []
            sg_res_list: list[int] = []
            for res_id, sgs in sg_by_res.items():
                if res_id not in hg_res:
                    for ai in sgs:
                        sg_atoms_list.append(ai)
                        sg_res_list.append(res_id)
            if len(sg_atoms_list) >= 2:
                sg_atoms = np.array(sg_atoms_list, dtype=np.intp)
                sg_res = np.array(sg_res_list, dtype=np.int64)
                sg_pts = shown_xyz[sg_atoms].astype(np.float64)
                sg_finite = np.all(np.isfinite(sg_pts), axis=1)
                if not bool(np.all(sg_finite)):
                    sg_pts = sg_pts[sg_finite]
                    sg_res = sg_res[sg_finite]
                n_sg = len(sg_pts)
                if n_sg >= 2:
                    for i0 in range(0, n_sg, 256):
                        i1 = min(i0 + 256, n_sg)
                        diff = sg_pts[i0:i1, None, :] - sg_pts[None, i0:, :]
                        d2 = np.einsum("ijk,ijk->ij", diff, diff)
                        rows = np.arange(i0, i1)[:, None]
                        cols = np.arange(i0, n_sg)[None, :]
                        mask = (
                            (cols > rows)
                            & (sg_res[i0:i1, None] != sg_res[None, i0:])
                            & (d2 > _MIN_COVALENT_DIST2_NM)
                            & (d2 < _DISULFIDE_MAX_DIST2_NM)
                        )
                        hi_r, hi_c = np.where(mask)
                        for lr, lc in zip(hi_r.tolist(), hi_c.tolist()):
                            r1 = int(sg_res[i0 + lr])
                            r2 = int(sg_res[i0 + lc])
                            key = (r1 if r1 < r2 else r2) * stride_int + (
                                r2 if r1 < r2 else r1
                            )
                            if not _key_in_sorted(key, inter_keys_sorted):
                                return True

    # Vectorized shown residue water / standard-polymer / non-covalent flags.
    has_nucleic_comp = bool(comp_table_for_check) and any(
        c.strip().upper() in _NUCLEIC_RESNAMES for c in comp_table_for_check
    )
    res_is_nucleic: Optional[np.ndarray] = None
    if isinstance(comp_col, PreEncodedStringColumn):
        water_lut = np.array(
            [s.strip().upper() in _WATER_RESNAMES for s in comp_col.table], dtype=bool
        )
        std_lut = np.array(
            [s.strip().upper() in _STD_POLYMER_RESNAMES for s in comp_col.table],
            dtype=bool,
        )
        noncov_lut = np.array(
            [s.strip().upper() in _NON_COVALENT_RESNAMES for s in comp_col.table],
            dtype=bool,
        )
        if comp_codes is None:
            atom_is_water = np.full(atom_count, bool(water_lut[0]), dtype=bool)
            atom_is_std = np.full(atom_count, bool(std_lut[0]), dtype=bool)
            atom_is_noncov = np.full(atom_count, bool(noncov_lut[0]), dtype=bool)
        else:
            atom_is_water = water_lut[comp_codes]
            atom_is_std = std_lut[comp_codes]
            atom_is_noncov = noncov_lut[comp_codes]
        if has_nucleic_comp:
            nuc_lut = np.array(
                [s.strip().upper() in _NUCLEIC_RESNAMES for s in comp_col.table],
                dtype=bool,
            )
            atom_is_nuc = (
                np.full(atom_count, bool(nuc_lut[0]), dtype=bool)
                if comp_codes is None
                else nuc_lut[comp_codes]
            )
            res_is_nucleic = np.zeros(n_dense, dtype=bool)
            res_is_nucleic[dense_res] = atom_is_nuc
    else:
        atom_is_water = np.fromiter(
            (s.strip().upper() in _WATER_RESNAMES for s in comp_col),
            dtype=bool,
            count=atom_count,
        )
        atom_is_std = np.fromiter(
            (s.strip().upper() in _STD_POLYMER_RESNAMES for s in comp_col),
            dtype=bool,
            count=atom_count,
        )
        atom_is_noncov = np.fromiter(
            (s.strip().upper() in _NON_COVALENT_RESNAMES for s in comp_col),
            dtype=bool,
            count=atom_count,
        )
        if has_nucleic_comp:
            atom_is_nuc = np.fromiter(
                (s.strip().upper() in _NUCLEIC_RESNAMES for s in comp_col),
                dtype=bool,
                count=atom_count,
            )
            res_is_nucleic = np.zeros(n_dense, dtype=bool)
            res_is_nucleic[dense_res] = atom_is_nuc

    res_is_water = np.zeros(n_dense, dtype=bool)
    res_is_water[dense_res] = atom_is_water
    res_is_std = np.zeros(n_dense, dtype=bool)
    res_is_std[dense_res] = atom_is_std
    res_is_noncov = np.zeros(n_dense, dtype=bool)
    res_is_noncov[dense_res] = atom_is_noncov

    has_inter = np.zeros(n_dense, dtype=bool)
    has_inter[inter_a] = True
    has_inter[inter_b] = True
    is_iso_res = (
        (counts >= 2) & ~has_inter & ~res_is_water & ~res_is_std & ~res_is_noncov
    )

    elem_codes_arr: Optional[np.ndarray] = None
    atom_is_heavy: Optional[np.ndarray] = None
    atom_is_on: Optional[tuple[np.ndarray, np.ndarray]] = None

    def _get_elem_codes() -> Optional[np.ndarray]:
        nonlocal elem_codes_arr
        if elem_codes_arr is None and elements_col.encoded is not None:
            elem_codes_arr = _encoded_codes_array(elements_col.encoded, atom_count)
        return elem_codes_arr

    def _get_atom_is_heavy() -> np.ndarray:
        nonlocal atom_is_heavy
        if atom_is_heavy is None:
            heavy_lut = np.array(
                [s not in _NON_HEAVY_COVALENT_ELEMENTS for s in elements_col.table],
                dtype=bool,
            )
            ec = _get_elem_codes()
            atom_is_heavy = (
                np.full(atom_count, bool(heavy_lut[0]), dtype=bool)
                if ec is None
                else heavy_lut[ec]
            )
        return atom_is_heavy

    def _get_atom_is_on() -> tuple[np.ndarray, np.ndarray]:
        nonlocal atom_is_on
        if atom_is_on is None:
            o_lut = np.array([s == "O" for s in elements_col.table], dtype=bool)
            n_lut = np.array([s == "N" for s in elements_col.table], dtype=bool)
            ec = _get_elem_codes()
            if ec is None:
                atom_is_on = (
                    np.full(atom_count, bool(o_lut[0]), dtype=bool),
                    np.full(atom_count, bool(n_lut[0]), dtype=bool),
                )
            else:
                atom_is_on = (o_lut[ec], n_lut[ec])
        return atom_is_on

    res_lookup_ready = False
    res_is_sorted = False
    res_order: Optional[np.ndarray] = None
    res_sorted: Optional[np.ndarray] = None

    def _res_atoms(res_id: int) -> np.ndarray:
        nonlocal res_lookup_ready, res_is_sorted, res_order, res_sorted
        if not res_lookup_ready:
            res_is_sorted = atom_count <= 1 or bool(
                np.all(dense_res[1:] >= dense_res[:-1])
            )
            if not res_is_sorted:
                res_order = np.argsort(dense_res, kind="stable")
                res_sorted = dense_res[res_order]
            res_lookup_ready = True
        if res_is_sorted:
            lo = int(np.searchsorted(dense_res, res_id, side="left"))
            hi = int(np.searchsorted(dense_res, res_id, side="right"))
            return np.arange(lo, hi, dtype=np.intp)
        assert res_sorted is not None and res_order is not None
        lo = int(np.searchsorted(res_sorted, res_id, side="left"))
        hi = int(np.searchsorted(res_sorted, res_id, side="right"))
        return res_order[lo:hi]

    # 2. Missing consecutive same-chain non-water covalent link + cyclic termini.
    shown_res = np.flatnonzero(counts > 0)
    if len(shown_res) >= 2:
        chain_of_shown = dense_chain[shown_res]
        if not bool(np.all(chain_of_shown[1:] >= chain_of_shown[:-1])):
            ch_order = np.argsort(chain_of_shown, kind="stable")
            shown_res = shown_res[ch_order]
            chain_of_shown = chain_of_shown[ch_order]

        r_prev = shown_res[:-1]
        r_next = shown_res[1:]
        is_polymer_side = has_inter | res_is_std
        adj_mask = (
            (chain_of_shown[:-1] == chain_of_shown[1:])
            & (counts[r_prev] >= 2)
            & (counts[r_next] >= 2)
            & ~res_is_water[r_prev]
            & ~res_is_water[r_next]
            & ~res_is_noncov[r_prev]
            & ~res_is_noncov[r_next]
            & (is_polymer_side[r_prev] | is_polymer_side[r_next])
        )
        adj_r1 = r_prev[adj_mask]
        adj_r2 = r_next[adj_mask]
        if len(adj_r1) > 0:
            adj_keys = np.minimum(adj_r1, adj_r2).astype(
                np.int64
            ) * stride + np.maximum(adj_r1, adj_r2).astype(np.int64)
            unbonded = ~_keys_in_sorted(adj_keys, inter_keys_sorted)
            adj_r1 = adj_r1[unbonded]
            adj_r2 = adj_r2[unbonded]

        if len(adj_r1) > 0:
            heavy = _get_atom_is_heavy()
            atom_is_o, atom_is_n = _get_atom_is_on()
            for ri1, ri2 in zip(adj_r1.tolist(), adj_r2.tolist()):
                a1_idx = _res_atoms(ri1)
                a1_idx = a1_idx[heavy[a1_idx]]
                if len(a1_idx) == 0:
                    continue
                p1 = shown_xyz[a1_idx].astype(np.float64)
                f1 = np.all(np.isfinite(p1), axis=1)
                if not bool(np.all(f1)):
                    a1_idx = a1_idx[f1]
                    p1 = p1[f1]
                if len(p1) == 0:
                    continue
                a2_idx = _res_atoms(ri2)
                a2_idx = a2_idx[heavy[a2_idx]]
                if len(a2_idx) == 0:
                    continue
                p2 = shown_xyz[a2_idx].astype(np.float64)
                f2 = np.all(np.isfinite(p2), axis=1)
                if not bool(np.all(f2)):
                    a2_idx = a2_idx[f2]
                    p2 = p2[f2]
                if len(p2) == 0:
                    continue
                if bool(
                    np.any(p1.max(axis=0) + _ADJ_COVALENT_MAX_DIST_NM < p2.min(axis=0))
                    or np.any(
                        p2.max(axis=0) + _ADJ_COVALENT_MAX_DIST_NM < p1.min(axis=0)
                    )
                ):
                    continue
                o2 = atom_is_o[a2_idx]
                n2 = atom_is_n[a2_idx]
                for i0 in range(0, len(p1), 128):
                    qp = p1[i0 : i0 + 128]
                    d2 = np.sum((qp[:, None, :] - p2[None, :, :]) ** 2, axis=-1)
                    hit = (d2 > _MIN_COVALENT_DIST2_NM) & (
                        d2 <= _ADJ_COVALENT_MAX_DIST2_NM
                    )
                    if bool(np.any(hit)):
                        a1_chunk = a1_idx[i0 : i0 + 128]
                        bad = (atom_is_o[a1_chunk, None] & o2[None, :]) | (
                            atom_is_n[a1_chunk, None] & n2[None, :]
                        )
                        if bool(np.any(hit & ~bad)):
                            return True

        cyclic_cand_mask = (
            (counts[shown_res] >= 2)
            & ~res_is_water[shown_res]
            & ~res_is_noncov[shown_res]
            & (has_inter[shown_res] | res_is_std[shown_res])
        )
        if res_is_nucleic is not None:
            cyclic_cand_mask &= ~res_is_nucleic[shown_res]

        ch_breaks = np.flatnonzero(chain_of_shown[1:] != chain_of_shown[:-1]) + 1
        ch_starts = np.concatenate(([0], ch_breaks))
        ch_ends = np.concatenate((ch_breaks, [len(shown_res)]))
        for s_i, e_i in zip(ch_starts.tolist(), ch_ends.tolist()):
            if e_i - s_i < 2:
                continue
            chain_cands = shown_res[s_i:e_i][cyclic_cand_mask[s_i:e_i]]
            if len(chain_cands) < 2:
                continue
            heavy = _get_atom_is_heavy()
            rf = -1
            rf_pos = -1
            p_n: Optional[np.ndarray] = None
            for pos, cand_r in enumerate(chain_cands.tolist()):
                n_idx = [
                    ai
                    for ai in _res_atoms(cand_r).tolist()
                    if heavy[ai] and atom_names[ai].strip().upper() == "N"
                ]
                if not n_idx:
                    continue
                pts = shown_xyz[n_idx].astype(np.float64)
                pts = pts[np.all(np.isfinite(pts), axis=1)]
                if len(pts) > 0:
                    rf = cand_r
                    rf_pos = pos
                    p_n = pts
                    break
            if p_n is None:
                continue
            rl = -1
            p_c: Optional[np.ndarray] = None
            for pos in range(len(chain_cands) - 1, rf_pos, -1):
                cand_r = int(chain_cands[pos])
                c_idx = [
                    ai
                    for ai in _res_atoms(cand_r).tolist()
                    if heavy[ai] and atom_names[ai].strip().upper() == "C"
                ]
                if not c_idx:
                    continue
                pts = shown_xyz[c_idx].astype(np.float64)
                pts = pts[np.all(np.isfinite(pts), axis=1)]
                if len(pts) > 0:
                    rl = cand_r
                    p_c = pts
                    break
            if p_c is None or rf == rl:
                continue
            key = (rf if rf < rl else rl) * stride_int + (rl if rf < rl else rf)
            if _key_in_sorted(key, inter_keys_sorted):
                continue
            d2 = np.sum((p_n[:, None, :] - p_c[None, :, :]) ** 2, axis=-1)
            if bool(
                np.any(
                    (d2 > _MIN_COVALENT_DIST2_NM) & (d2 <= _ADJ_COVALENT_MAX_DIST2_NM)
                )
            ):
                return True

    # 3. Isolated non-standard multi-atom residue covalently touching another residue.
    if bool(np.any(is_iso_res)):
        heavy = _get_atom_is_heavy()
        target_idx = np.flatnonzero((~atom_is_water) & (~atom_is_noncov) & heavy)
        if len(target_idx) > 0:
            target_xyz = shown_xyz[target_idx]
            target_finite = np.all(np.isfinite(target_xyz), axis=1)
            if not bool(np.all(target_finite)):
                target_idx = target_idx[target_finite]
                target_xyz = target_xyz[target_finite]
            if len(target_xyz) > 0:
                target_res = dense_res[target_idx]
                if len(target_res) > 1 and not bool(
                    np.all(target_res[1:] >= target_res[:-1])
                ):
                    g_ord = np.argsort(target_res, kind="mergesort")
                    target_idx = target_idx[g_ord]
                    target_res = target_res[g_ord]
                    target_xyz = target_xyz[g_ord]
                cov_r_lut = np.array(
                    [
                        _COVALENT_RADII_NM.get(s, _DEFAULT_COVALENT_RADIUS_NM)
                        for s in elements_col.table
                    ],
                    dtype=np.float64,
                )
                ec = _get_elem_codes()
                target_cov_r = (
                    np.full(len(target_idx), float(cov_r_lut[0]), dtype=np.float64)
                    if ec is None
                    else cov_r_lut[ec[target_idx]]
                )
                atom_is_o, atom_is_n = _get_atom_is_on()
                target_is_o = atom_is_o[target_idx]
                target_is_n = atom_is_n[target_idx]

                res_change = np.empty(len(target_res), dtype=bool)
                res_change[0] = True
                res_change[1:] = target_res[1:] != target_res[:-1]
                r_starts = np.flatnonzero(res_change)
                r_ends = np.empty_like(r_starts)
                r_ends[:-1] = r_starts[1:]
                r_ends[-1] = len(target_res)
                r_ids = target_res[r_starts]
                r_min = np.minimum.reduceat(target_xyz, r_starts, axis=0).astype(
                    np.float64
                )
                r_max = np.maximum.reduceat(target_xyz, r_starts, axis=0).astype(
                    np.float64
                )

                mean_span = (r_max - r_min).mean(axis=0) + 0.40
                spread = r_max.max(axis=0) - r_min.min(axis=0)
                axis0 = int(np.argmax(spread / mean_span))
                axis1 = (axis0 + 1) % 3
                axis2 = (axis0 + 2) % 3

                order = np.argsort(r_min[:, axis0])
                sr_min = r_min[order]
                sr_max = r_max[order]
                sr_starts = r_starts[order]
                sr_ends = r_ends[order]
                sr_ids = r_ids[order]
                s0_min = np.ascontiguousarray(sr_min[:, axis0])
                max_w0 = float((sr_max[:, axis0] - sr_min[:, axis0]).max()) + 1e-6

                is_iso_sorted = is_iso_res[sr_ids]
                iso_pos = np.flatnonzero(is_iso_sorted)
                if len(iso_pos) > 0:
                    q_min = sr_min[iso_pos] - _ISO_BBOX_PAD_NM
                    q_max = sr_max[iso_pos] + _ISO_BBOX_PAD_NM
                    n_iso = len(iso_pos)
                    for b0 in range(0, n_iso, 64):
                        b1 = min(b0 + 64, n_iso)
                        lo = int(
                            np.searchsorted(
                                s0_min,
                                float(q_min[b0:b1, axis0].min()) - max_w0,
                                side="left",
                            )
                        )
                        hi = int(
                            np.searchsorted(
                                s0_min,
                                float(q_max[b0:b1, axis0].max()),
                                side="right",
                            )
                        )
                        if lo >= hi:
                            continue
                        t_min = sr_min[lo:hi]
                        t_max = sr_max[lo:hi]
                        t_idx = np.arange(lo, hi, dtype=np.intp)[None, :]
                        q_pos_col = iso_pos[b0:b1, None]
                        ov = (
                            (q_min[b0:b1, axis0 : axis0 + 1] <= t_max[None, :, axis0])
                            & (q_max[b0:b1, axis0 : axis0 + 1] >= t_min[None, :, axis0])
                            & (q_min[b0:b1, axis1 : axis1 + 1] <= t_max[None, :, axis1])
                            & (q_max[b0:b1, axis1 : axis1 + 1] >= t_min[None, :, axis1])
                            & (q_min[b0:b1, axis2 : axis2 + 1] <= t_max[None, :, axis2])
                            & (q_max[b0:b1, axis2 : axis2 + 1] >= t_min[None, :, axis2])
                            & (q_pos_col != t_idx)
                            & ~(is_iso_sorted[lo:hi][None, :] & (t_idx < q_pos_col))
                        )
                        if not bool(np.any(ov)):
                            continue
                        qi_rel, ti_rel = np.where(ov)
                        for qr, tr in zip(qi_rel.tolist(), ti_rel.tolist()):
                            q_i = b0 + qr
                            qi = int(iso_pos[q_i])
                            ti = lo + tr
                            q_sl = slice(sr_starts[qi], sr_ends[qi])
                            t_sl = slice(sr_starts[ti], sr_ends[ti])
                            q_pts = target_xyz[q_sl]
                            q_r = target_cov_r[q_sl]
                            q_o = target_is_o[q_sl]
                            q_n = target_is_n[q_sl]
                            t_pts = target_xyz[t_sl]
                            t_r = target_cov_r[t_sl]
                            t_o = target_is_o[t_sl]
                            t_n = target_is_n[t_sl]
                            if len(t_pts) > 32:
                                t_mask = (
                                    (t_pts[:, 0] >= q_min[q_i, 0])
                                    & (t_pts[:, 0] <= q_max[q_i, 0])
                                    & (t_pts[:, 1] >= q_min[q_i, 1])
                                    & (t_pts[:, 1] <= q_max[q_i, 1])
                                    & (t_pts[:, 2] >= q_min[q_i, 2])
                                    & (t_pts[:, 2] <= q_max[q_i, 2])
                                )
                                if not bool(np.any(t_mask)):
                                    continue
                                t_pts = t_pts[t_mask]
                                t_r = t_r[t_mask]
                                t_o = t_o[t_mask]
                                t_n = t_n[t_mask]
                            if len(q_pts) > 32:
                                t_lo = sr_min[ti] - _ISO_BBOX_PAD_NM
                                t_hi = sr_max[ti] + _ISO_BBOX_PAD_NM
                                q_mask = (
                                    (q_pts[:, 0] >= t_lo[0])
                                    & (q_pts[:, 0] <= t_hi[0])
                                    & (q_pts[:, 1] >= t_lo[1])
                                    & (q_pts[:, 1] <= t_hi[1])
                                    & (q_pts[:, 2] >= t_lo[2])
                                    & (q_pts[:, 2] <= t_hi[2])
                                )
                                if not bool(np.any(q_mask)):
                                    continue
                                q_pts = q_pts[q_mask]
                                q_r = q_r[q_mask]
                                q_o = q_o[q_mask]
                                q_n = q_n[q_mask]
                            q64 = q_pts.astype(np.float64)
                            t64 = t_pts.astype(np.float64)
                            for i0 in range(0, len(q64), 128):
                                qp = q64[i0 : i0 + 128]
                                d2 = np.sum(
                                    (qp[:, None, :] - t64[None, :, :]) ** 2, axis=-1
                                )
                                max_r = (
                                    q_r[i0 : i0 + 128, None]
                                    + t_r[None, :]
                                    + _COVALENT_TOL_NM
                                )
                                hit = (d2 > _MIN_COVALENT_DIST2_NM) & (
                                    d2 <= max_r * max_r
                                )
                                if bool(np.any(hit)):
                                    bad = (q_o[i0 : i0 + 128, None] & t_o[None, :]) | (
                                        q_n[i0 : i0 + 128, None] & t_n[None, :]
                                    )
                                    if bool(np.any(hit & ~bad)):
                                        return True

    return False


def _fix_mdtraj_ion_elements(
    atoms: list[Any],
    elements_col: PreEncodedStringColumn,
    comp_col: Any,
    atom_count: int,
) -> PreEncodedStringColumn:
    """Override misguessed MDTraj elements on 1-atom force-field ion residues."""
    if isinstance(comp_col, PreEncodedStringColumn):
        ion_lut = np.array(
            [s.strip().upper() in _FF_ION_RESNAME_ELEMENTS for s in comp_col.table],
            dtype=bool,
        )
        if comp_col.encoded is None:
            cand_idx: Any = range(atom_count) if bool(ion_lut[0]) else ()
        else:
            cand_idx = np.flatnonzero(
                ion_lut[_encoded_codes_array(comp_col.encoded, atom_count)]
            ).tolist()
    else:
        cand_idx = [
            i
            for i, s in enumerate(comp_col)
            if s.strip().upper() in _FF_ION_RESNAME_ELEMENTS
        ]

    overrides: list[tuple[int, str]] = []
    for ai in cand_idx:
        res = atoms[ai].residue
        if res.n_atoms == 1:
            target = _FF_ION_RESNAME_ELEMENTS.get(res.name.strip().upper())
            if target is not None:
                overrides.append((ai, target))
    if not overrides:
        return elements_col

    out_table = sorted(set(elements_col.table) | {sym for _, sym in overrides})
    sym_idx = {s: i for i, s in enumerate(out_table)}
    dt = _uint_code_dtype(len(out_table))
    lut = np.array([sym_idx[s] for s in elements_col.table], dtype=_NP_DTYPES[dt])
    codes = _encoded_codes_array(elements_col.encoded, atom_count)
    out_codes = lut[codes]
    for ai, sym in overrides:
        out_codes[ai] = sym_idx[sym]
    return _remap_present_codes(out_table, out_codes)


def _pack_mdtraj_topology(
    topology: Any,
    atom_map: AtomIndexMap,
    *,
    b_factors: Optional[np.ndarray],
    xyz0_nm: Optional[np.ndarray] = None,
    box0_nm: Optional[np.ndarray] = None,
) -> InlineFile:
    xyz0_arr: Optional[np.ndarray] = None
    if xyz0_nm is not None:
        arr = np.asarray(xyz0_nm)
        if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] > 0:
            xyz0_arr = arr

    raw_atoms = getattr(topology, "_atoms", None)
    all_atoms = (
        raw_atoms
        if isinstance(raw_atoms, list) and len(raw_atoms) == topology.n_atoms
        else list(topology.atoms)
    )
    atoms = (
        all_atoms
        if atom_map.indices is None
        else [all_atoms[i] for i in atom_map.indices.tolist()]
    )
    atom_count = len(atoms)

    atom_names = list(map(_AG_NAME, atoms))

    elem_objs = list(map(_AG_ELEMENT, atoms))
    elem_uniq = set(elem_objs)
    elem_clean_map = {
        e: (
            ""
            if e is None
            else (
                "X"
                if e.atomic_number == 0
                else normalize_element_symbol(e.symbol.replace("\x00", ""))
            )
        )
        for e in elem_uniq
    }
    elem_table = sorted(set(elem_clean_map.values()))
    if len(elem_table) == 1:
        elements_col = PreEncodedStringColumn(elem_table, None)
    else:
        et_idx = {s: i for i, s in enumerate(elem_table)}
        e_code_map = {e: et_idx[s] for e, s in elem_clean_map.items()}
        e_dt = _uint_code_dtype(len(elem_table))
        if e_dt == "u1":
            elements_col = PreEncodedStringColumn(
                elem_table, ("u1", bytearray(map(e_code_map.__getitem__, elem_objs)))
            )
        else:
            elements_col = PreEncodedStringColumn(
                elem_table,
                (
                    e_dt,
                    np.fromiter(
                        map(e_code_map.__getitem__, elem_objs),
                        dtype=_NP_DTYPES[e_dt],
                        count=atom_count,
                    ),
                ),
            )

    try:
        raw_charges = list(map(_AG_FORMAL_CHARGE, atoms))
    except AttributeError:
        raw_charges = [getattr(a, "formal_charge", None) for a in atoms]
    if set(raw_charges) <= {None, 0}:
        formal_charges = None
    else:
        formal_charges = np.fromiter(
            (0 if c is None else int(c) for c in raw_charges),
            dtype=np.int64,
            count=atom_count,
        )

    residues = getattr(topology, "_residues", None)
    chains = getattr(topology, "_chains", None)
    use_res_level = (
        isinstance(residues, list)
        and isinstance(chains, list)
        and len(residues) == topology.n_residues
        and len(chains) == topology.n_chains
        and len(residues) > 0
        and len(chains) > 0
    )

    comp_col: Any = None
    chain_col: Any = None
    comp_table_for_check: Optional[list[str]] = None
    res_chain_idx_for_check: Optional[np.ndarray] = None

    if use_res_level:
        assert residues is not None and chains is not None
        n_res = len(residues)
        n_chains = len(chains)
        try:
            res_own_idx = np.fromiter(
                map(_AG_INDEX, residues), dtype=np.intp, count=n_res
            )
            chain_own_idx = np.fromiter(
                map(_AG_INDEX, chains), dtype=np.intp, count=n_chains
            )
            res_chain_idx = np.fromiter(
                map(_AG_RES_CHAIN_IDX, residues), dtype=np.intp, count=n_res
            )
            residue_indices = np.fromiter(
                map(_AG_RES_INDEX, atoms), dtype=np.int64, count=atom_count
            )
        except (TypeError, ValueError):
            use_res_level = False
        else:
            res_aligned = int(res_own_idx[0]) == 0 and (
                n_res == 1 or bool(np.all(res_own_idx[1:] - res_own_idx[:-1] == 1))
            )
            chains_aligned = int(chain_own_idx[0]) == 0 and (
                n_chains == 1
                or bool(np.all(chain_own_idx[1:] - chain_own_idx[:-1] == 1))
            )
            if not (
                res_aligned
                and chains_aligned
                and int(res_chain_idx.min()) >= 0
                and int(res_chain_idx.max()) < n_chains
                and atom_count > 0
                and int(residue_indices.min()) >= 0
                and int(residue_indices.max()) < n_res
                and residues[int(residue_indices[0])] is atoms[0].residue
                and residues[int(residue_indices[-1])] is atoms[-1].residue
            ):
                use_res_level = False

        if use_res_level:
            res_seqs = np.fromiter(
                map(_AG_RESSEQ, residues), dtype=np.int64, count=n_res
            )
            res_comp_table, res_comp_enc = _encode_string_column(
                list(map(_AG_NAME, residues)), n_res, default="UNL"
            )

            chain_explicit = [
                (getattr(c, "chain_id", None) or "").replace("\x00", "").strip()
                for c in chains
            ]
            res_segids = [
                (seg or "").replace("\x00", "").strip()
                for seg in map(_AG_RES_SEGID, residues)
            ]
            used_segids = {s for s in res_segids if s}
            has_any_segid = bool(used_segids)

            if all(chain_explicit):
                if len(chain_explicit) == 1:
                    res_ch_table: Optional[list[str]] = [chain_explicit[0]]
                    res_ch_enc: Any = None
                else:
                    ch_u = sorted(set(chain_explicit))
                    if len(ch_u) == 1:
                        res_ch_table, res_ch_enc = ch_u, None
                    else:
                        cu_idx = {s: i for i, s in enumerate(ch_u)}
                        ch_dt = _uint_code_dtype(len(ch_u))
                        c_lut = np.array(
                            [cu_idx[s] for s in chain_explicit], dtype=_NP_DTYPES[ch_dt]
                        )
                        res_ch_table, res_ch_enc = ch_u, (ch_dt, c_lut[res_chain_idx])
            elif any(chain_explicit) or has_any_segid:
                chain_fallback = _fill_chain_fallbacks(chain_explicit, used_segids)
                if has_any_segid:
                    res_ch_strs = [
                        chain_explicit[ci] or seg or chain_fallback[ci]
                        for ci, seg in zip(res_chain_idx.tolist(), res_segids)
                    ]
                    res_ch_table, res_ch_enc = _encode_string_column(
                        res_ch_strs, n_res, default=""
                    )
                else:
                    ch_u = sorted(set(chain_fallback))
                    if len(ch_u) == 1:
                        res_ch_table, res_ch_enc = ch_u, None
                    else:
                        cu_idx = {s: i for i, s in enumerate(ch_u)}
                        ch_dt = _uint_code_dtype(len(ch_u))
                        c_lut = np.array(
                            [cu_idx[s] for s in chain_fallback], dtype=_NP_DTYPES[ch_dt]
                        )
                        res_ch_table, res_ch_enc = ch_u, (ch_dt, c_lut[res_chain_idx])
                if res_ch_table == [""]:
                    res_ch_table, res_ch_enc = None, None
            elif len(chains) > 1:
                gen_labels = [_chain_label(i) for i in range(len(chains))]
                ch_u = sorted(set(gen_labels))
                cu_idx = {s: i for i, s in enumerate(ch_u)}
                ch_dt = _uint_code_dtype(len(ch_u))
                c_lut = np.array(
                    [cu_idx[s] for s in gen_labels], dtype=_NP_DTYPES[ch_dt]
                )
                res_ch_table, res_ch_enc = ch_u, (ch_dt, c_lut[res_chain_idx])
            else:
                res_ch_table, res_ch_enc = None, None

            res_chain_idx_for_check = res_chain_idx
            seq_ids = res_seqs[residue_indices]
            if res_comp_enc is None:
                comp_col = PreEncodedStringColumn(res_comp_table, None)
            else:
                rc = _encoded_codes_array(res_comp_enc, n_res)
                comp_col = _remap_present_codes(res_comp_table, rc[residue_indices])
            comp_table_for_check = comp_col.table
            if res_ch_table is None:
                chain_col = None
            elif res_ch_enc is None:
                chain_col = PreEncodedStringColumn(res_ch_table, None)
            else:
                rc_ch = _encoded_codes_array(res_ch_enc, n_res)
                chain_col = _remap_present_codes(res_ch_table, rc_ch[residue_indices])
                if chain_col.table == [""]:
                    chain_col = None

    if not use_res_level:
        comp_names = [a.residue.name for a in atoms]
        comp_col = comp_names
        comp_table_for_check = list(set(comp_names))
        seq_ids = np.fromiter(
            (int(a.residue.resSeq) for a in atoms), dtype=np.int64, count=atom_count
        )
        residue_indices = np.fromiter(
            (int(a.residue.index) for a in atoms), dtype=np.int64, count=atom_count
        )
        all_chains = list(topology.chains)
        chain_pos_by_id = {id(c): idx for idx, c in enumerate(all_chains)}
        raw_chain_explicit = [
            (getattr(c, "chain_id", None) or "").replace("\x00", "").strip()
            for c in all_chains
        ]

        def _chain_pos(chain_obj: Any) -> int:
            pos = chain_pos_by_id.get(id(chain_obj))
            if pos is not None:
                return pos
            idx = int(getattr(chain_obj, "index", 0))
            if 0 <= idx < len(all_chains):
                return idx
            raise ValueError(
                f"Chain index {idx} out of range for topology with {len(all_chains)} chains."
            )

        atom_segs = [
            (
                getattr(a, "segment_id", None)
                or getattr(a.residue, "segment_id", None)
                or ""
            )
            .replace("\x00", "")
            .strip()
            for a in atoms
        ]
        used_seg = {s for s in atom_segs if s}
        if any(raw_chain_explicit) or used_seg:
            fallbacks = _fill_chain_fallbacks(raw_chain_explicit, used_seg)
            chain_col = [
                raw_chain_explicit[_chain_pos(a.residue.chain)]
                or seg
                or fallbacks[_chain_pos(a.residue.chain)]
                for a, seg in zip(atoms, atom_segs)
            ]
        elif len(all_chains) > 1:
            chain_col = [_chain_label(_chain_pos(a.residue.chain)) for a in atoms]
        else:
            chain_col = None

    if comp_table_for_check and any(
        c.strip().upper() in _FF_ION_RESNAME_ELEMENTS for c in comp_table_for_check
    ):
        elements_col = _fix_mdtraj_ion_elements(
            atoms, elements_col, comp_col, atom_count
        )

    bonds = None
    bond_orders = None
    bonds_complete: Optional[bool] = None
    raw_bonds = getattr(topology, "_bonds", ())
    if raw_bonds:
        nb = len(raw_bonds)
        n_total_atoms = min(len(all_atoms), atom_map.total_atoms)
        try:
            pa = np.fromiter((b[0].index for b in raw_bonds), dtype=np.int64, count=nb)
            pb = np.fromiter((b[1].index for b in raw_bonds), dtype=np.int64, count=nb)
            bonds_aligned = (
                n_total_atoms > 0
                and int(pa.min()) >= 0
                and int(pb.min()) >= 0
                and int(pa.max()) < n_total_atoms
                and int(pb.max()) < n_total_atoms
                and all_atoms[int(pa[0])] is raw_bonds[0][0]
                and all_atoms[int(pb[0])] is raw_bonds[0][1]
                and all_atoms[int(pa[-1])] is raw_bonds[-1][0]
                and all_atoms[int(pb[-1])] is raw_bonds[-1][1]
            )
        except (TypeError, ValueError):
            bonds_aligned = False
        if not bonds_aligned:
            atom_pos_by_id = {
                id(a): idx for idx, a in enumerate(all_atoms[:n_total_atoms])
            }
            remapped_a: list[int] = []
            remapped_b: list[int] = []
            for b in raw_bonds:
                ia = atom_pos_by_id.get(id(b[0]))
                ib = atom_pos_by_id.get(id(b[1]))
                if ia is None or ib is None:
                    raise ValueError(
                        f"Topology bond references an atom outside the trajectory's {n_total_atoms} atoms."
                    )
                remapped_a.append(ia)
                remapped_b.append(ib)
            pa = np.asarray(remapped_a, dtype=np.int64)
            pb = np.asarray(remapped_b, dtype=np.int64)

        if xyz0_arr is not None and len(all_atoms) > 0:
            all_res_idx = (
                residue_indices
                if atom_map.is_full
                else np.fromiter(
                    map(_AG_RES_INDEX, all_atoms), dtype=np.int64, count=len(all_atoms)
                )
            )
            drop_indices = _filter_mdtraj_standard_bonds(
                raw_bonds, pa, pb, all_res_idx, xyz0_arr, box0_nm
            )
            if drop_indices is not None:
                if len(drop_indices) == nb:
                    raw_bonds = ()
                elif len(drop_indices) <= 64:
                    pa = np.delete(pa, drop_indices)
                    pb = np.delete(pb, drop_indices)
                    filtered_bonds = list(raw_bonds)
                    for idx in reversed(drop_indices):
                        del filtered_bonds[idx]
                    raw_bonds = filtered_bonds
                    nb = len(raw_bonds)
                else:
                    keep_mask = np.ones(nb, dtype=bool)
                    keep_mask[drop_indices] = False
                    pa = pa[keep_mask]
                    pb = pb[keep_mask]
                    raw_bonds = list(itertools.compress(raw_bonds, keep_mask.tolist()))
                    nb = len(raw_bonds)

    if raw_bonds:
        if atom_map.is_full:
            orders = _extract_mdtraj_orders(raw_bonds)
            bonds, bond_orders = atom_map.remap_bonds(
                None, orders, pairs_a=pa, pairs_b=pb
            )
        elif (
            not atom_map._has_duplicates
            and atom_map.indices is not None
            and atom_map.total_atoms <= 10_000_000
            and atom_map.total_atoms <= max(65536, nb * 8)
            and int(pa.min()) >= 0
            and int(pb.min()) >= 0
            and int(pa.max()) < atom_map.total_atoms
            and int(pb.max()) < atom_map.total_atoms
        ):
            lut = np.full(atom_map.total_atoms, -1, dtype=np.int32)
            lut[atom_map.indices] = np.arange(atom_map.atom_count, dtype=np.int32)
            ma = lut[pa]
            mb = lut[pb]
            keep = (ma >= 0) & (mb >= 0) & (ma != mb)
            if bool(np.any(keep)):
                keep_indices = np.flatnonzero(keep)
                kept_raw_bonds = [raw_bonds[i] for i in keep_indices.tolist()]
                orders = _extract_mdtraj_orders(kept_raw_bonds)
                low = np.minimum(ma[keep], mb[keep]).astype(np.int64, copy=False)
                high = np.maximum(ma[keep], mb[keep]).astype(np.int64, copy=False)
                dedup_idx, merged_orders = _dedup_undirected_bonds(low, high, orders)
                if dedup_idx is not None:
                    low = low[dedup_idx]
                    high = high[dedup_idx]
                bonds = np.column_stack([low, high])
                bond_orders = (
                    merged_orders
                    if merged_orders is not None and bool(np.any(merged_orders != 1))
                    else None
                )
        else:
            orders = _extract_mdtraj_orders(raw_bonds)
            bonds, bond_orders = atom_map.remap_bonds(
                None, orders, pairs_a=pa, pairs_b=pb
            )

        if bonds is not None and len(bonds) > 0:
            res_min = int(residue_indices.min())
            res_max = int(residue_indices.max())
            if (
                res_min >= 0
                and res_max < max(atom_count, int(topology.n_residues)) + 4096
            ):
                dense_res = residue_indices
            else:
                _, dense_res = np.unique(residue_indices, return_inverse=True)
            counts = np.bincount(dense_res)
            ra = dense_res[bonds[:, 0]]
            rb = dense_res[bonds[:, 1]]
            same_res = ra == rb
            has_intra = np.zeros(len(counts), dtype=bool)
            has_intra[ra[same_res]] = True

            # 1. Any multi-atom residue with zero intra-residue bonds.
            if bool(np.any((counts >= 2) & ~has_intra)):
                bonds_complete = False

            # 2. Single-atom CA/P polymer residues with zero bonds alongside bonded multi-atom residues.
            if bonds_complete is None and bool(np.any((counts >= 2) & has_intra)):
                has_any_bond = np.zeros(len(counts), dtype=bool)
                has_any_bond[ra] = True
                has_any_bond[rb] = True
                unbonded_single = (counts == 1) & ~has_any_bond
                if bool(np.any(unbonded_single)):
                    for ai in np.flatnonzero(unbonded_single[dense_res]).tolist():
                        aname = atom_names[ai].strip().upper()
                        if aname == "CA":
                            if (
                                atoms[ai].residue.name.strip().upper()
                                not in _CA_ION_RESNAMES
                            ):
                                bonds_complete = False
                                break
                        elif aname == "P":
                            if atoms[ai].residue.name.strip().upper() != "P":
                                bonds_complete = False
                                break

            inter_a: Optional[np.ndarray] = None
            inter_b: Optional[np.ndarray] = None

            # 3. Missing inter-residue nucleic O3'-P bonds in same chain.
            if bonds_complete is None:
                has_nucleic = bool(comp_table_for_check) and any(
                    c.strip().upper() in _NUCLEIC_RESNAMES for c in comp_table_for_check
                )
                if has_nucleic:
                    inter_mask = ~same_res
                    inter_a = ra[inter_mask]
                    inter_b = rb[inter_mask]
                    inter_set = set(
                        zip(
                            np.minimum(inter_a, inter_b).tolist(),
                            np.maximum(inter_a, inter_b).tolist(),
                        )
                    )
                    res_change = np.empty(atom_count, dtype=bool)
                    res_change[0] = True
                    res_change[1:] = dense_res[1:] != dense_res[:-1]
                    first_atoms = np.flatnonzero(res_change).tolist()
                    n_runs = len(first_atoms)
                    for k in range(n_runs - 1):
                        a_prev = first_atoms[k]
                        a_curr = first_atoms[k + 1]
                        dseq = int(seq_ids[a_curr]) - int(seq_ids[a_prev])
                        if dseq != 1 and dseq != -1:
                            continue
                        r_p = int(dense_res[a_prev])
                        r_c = int(dense_res[a_curr])
                        if counts[r_p] < 2 or counts[r_c] < 2:
                            continue
                        res_prev = atoms[a_prev].residue
                        res_curr = atoms[a_curr].residue
                        if res_prev.chain.index != res_curr.chain.index:
                            continue
                        comp_prev = res_prev.name.strip().upper()
                        comp_curr = res_curr.name.strip().upper()
                        if (
                            comp_prev not in _NUCLEIC_RESNAMES
                            or comp_curr not in _NUCLEIC_RESNAMES
                        ):
                            continue
                        if dseq == 1:
                            comp_5p, comp_3p = comp_prev, comp_curr
                            r_5p, r_3p = r_p, r_c
                            s_5p, e_5p = a_prev, a_curr
                            s_3p, e_3p = (
                                a_curr,
                                first_atoms[k + 2] if k + 2 < n_runs else atom_count,
                            )
                        else:
                            comp_5p, comp_3p = comp_curr, comp_prev
                            r_5p, r_3p = r_c, r_p
                            s_5p, e_5p = (
                                a_curr,
                                first_atoms[k + 2] if k + 2 < n_runs else atom_count,
                            )
                            s_3p, e_3p = a_prev, a_curr
                        if comp_5p.endswith("3") and comp_3p.endswith("5"):
                            continue
                        pair = (r_p, r_c) if r_p < r_c else (r_c, r_p)
                        if pair in inter_set:
                            continue
                        atoms_5p = (
                            range(s_5p, e_5p)
                            if e_5p - s_5p == int(counts[r_5p])
                            else np.flatnonzero(dense_res == r_5p).tolist()
                        )
                        atoms_3p = (
                            range(s_3p, e_3p)
                            if e_3p - s_3p == int(counts[r_3p])
                            else np.flatnonzero(dense_res == r_3p).tolist()
                        )
                        has_o3 = any(
                            atom_names[ai].strip().upper() in _NUCLEIC_O3_NAMES
                            for ai in atoms_5p
                        )
                        has_p = any(
                            atom_names[ai].strip().upper() == "P" for ai in atoms_3p
                        )
                        if has_o3 and has_p:
                            bonds_complete = False
                            break

            # 4. Missing covalent/disulfide inter-residue bonds (e.g. MDTraj load_pdbx).
            if bonds_complete is None and xyz0_arr is not None:
                if atom_map.indices is None:
                    shown_xyz = (
                        xyz0_arr
                        if xyz0_arr.shape[0] == atom_count
                        else xyz0_arr[:atom_count]
                    )
                elif int(atom_map.indices.max()) < xyz0_arr.shape[0]:
                    shown_xyz = xyz0_arr[atom_map.indices]
                else:
                    shown_xyz = np.empty((0, 3), dtype=xyz0_arr.dtype)

                if len(shown_xyz) == atom_count:
                    if inter_a is None or inter_b is None:
                        inter_mask = ~same_res
                        inter_a = ra[inter_mask]
                        inter_b = rb[inter_mask]
                    if (
                        dense_res is residue_indices
                        and res_chain_idx_for_check is not None
                    ):
                        dense_chain = res_chain_idx_for_check[: len(counts)]
                    else:
                        dense_chain = np.full(len(counts), -1, dtype=np.intp)
                        dense_chain[dense_res] = np.fromiter(
                            (a.residue.chain.index for a in atoms),
                            dtype=np.intp,
                            count=atom_count,
                        )
                    if _has_missing_covalent_bonds(
                        atom_count=atom_count,
                        atom_names=atom_names,
                        elements_col=elements_col,
                        comp_col=comp_col,
                        comp_table_for_check=comp_table_for_check,
                        dense_res=dense_res,
                        counts=counts,
                        dense_chain=dense_chain,
                        inter_a=inter_a,
                        inter_b=inter_b,
                        shown_xyz=shown_xyz,
                    ):
                        bonds_complete = False

    return pack_topology(
        atom_count=atom_count,
        atom_names=atom_names,
        comp_ids=comp_col,
        elements=elements_col,
        seq_ids=seq_ids,
        residue_indices=residue_indices,
        chain_ids=chain_col,
        b_factors=b_factors,
        formal_charges=formal_charges,
        bonds=bonds,
        bond_orders=bond_orders,
        bonds_complete=bonds_complete,
        _bonds_validated=True,
    )


def _make_library_atoms(
    topology_ref: weakref.ReferenceType[Any], atom_map: AtomIndexMap
) -> Any:
    md = _require_mdtraj()
    from mdtraj.core.topology import Atom, Chain, Residue, Topology

    def _check_topology(owner: Any, label: str) -> None:
        top = topology_ref()
        if top is None or owner is not top:
            raise ValueError(
                f"The {label} belongs to another MDTraj Topology than the view."
            )

    def resolve(value: Any) -> Optional[list[int]]:
        if _is_int_ndarray(value):
            return atom_map.remap_atoms(value)
        if isinstance(value, Atom):
            _check_topology(value.residue.chain.topology, "Atom")
            return atom_map.remap_atoms([value.index])
        if isinstance(value, Residue):
            _check_topology(value.chain.topology, "Residue")
            return atom_map.remap_atoms([a.index for a in value.atoms])
        if isinstance(value, Chain):
            _check_topology(value.topology, "Chain")
            return atom_map.remap_atoms([a.index for a in value.atoms])
        if isinstance(value, Topology):
            _check_topology(value, "Topology")
            return atom_map.remap_atoms([a.index for a in value.atoms])
        if isinstance(value, md.Trajectory):
            _check_topology(value.topology, "Trajectory")
            return atom_map.remap_atoms([a.index for a in value.topology.atoms])
        return None

    return resolve


def from_mdtraj(
    view_cls: type[_ViewT],
    trajectory: Any,
    *,
    atom_indices: Any = None,
    start: Any = None,
    stop: Any = None,
    step: Any = None,
    preload: bool = False,
    precision: Any = "auto",
    b_factors: Any = None,
    **view_options: Any,
) -> _ViewT:
    md = _require_mdtraj()
    s_start, s_stop, s_step, checked_precision = validate_trajectory_slice(
        start=start,
        stop=stop,
        step=step,
        preload=preload,
        precision=precision,
    )
    validate_view_options(view_options)

    if not isinstance(trajectory, md.Trajectory):
        raise TypeError(
            f"Expected an mdtraj.Trajectory, got {type(trajectory).__name__}."
        )
    if trajectory.topology is None or trajectory.xyz is None:
        raise ValueError("The Trajectory is missing topology or coordinates.")

    total_atoms = int(trajectory.n_atoms)
    shown_idx = (
        np.arange(total_atoms, dtype=np.intp)
        if atom_indices is None
        else _validate_atom_indices(atom_indices, total_atoms)
    )
    atom_count = len(shown_idx)
    if atom_count <= 0:
        raise ValueError("The selection contains no atoms.")

    checked_bfac = (
        None if b_factors is None else validate_b_factors(b_factors, atom_count)
    )
    frame_indices = resolve_frame_range(
        int(trajectory.n_frames), s_start, s_stop, s_step
    )
    atom_map = AtomIndexMap(shown_idx, total_atoms)
    xyz0_nm = (
        trajectory.xyz[frame_indices[0]]
        if len(frame_indices) > 0 and trajectory.xyz is not None
        else None
    )
    box0_nm = (
        trajectory.unitcell_vectors[frame_indices[0]]
        if len(frame_indices) > 0 and trajectory.unitcell_vectors is not None
        else None
    )
    model = _pack_mdtraj_topology(
        trajectory.topology,
        atom_map,
        b_factors=checked_bfac,
        xyz0_nm=xyz0_nm,
        box0_nm=box0_nm,
    )
    frames_source = ArrayFrames(
        trajectory.xyz,
        atom_indices=atom_map.indices,
        atom_slice=atom_map.slice,
        scale=_NM_TO_ANGSTROM,
    )

    provider = None
    try:
        frames_data = b""
        if preload:
            try:
                frames_data = coordinate_block(
                    frames_source.read_frames(frame_indices),
                    frame_count=len(frame_indices),
                    atom_count=atom_count,
                )
            finally:
                frames_source.close()
        else:
            provider = CoordinateStream(frames_source, precision=checked_precision)
        return view_cls._from_coordinates(
            model,
            frame_indices=frame_indices,
            atom_count=atom_count,
            frames_data=frames_data,
            provider=provider,
            library_atoms=_make_library_atoms(
                weakref.ref(trajectory.topology), atom_map
            ),
            **view_options,
        )
    except BaseException:
        if provider is not None:
            provider.close()
        else:
            frames_source.close()
        raise
