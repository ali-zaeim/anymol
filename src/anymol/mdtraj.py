"""MDTraj integration for `MolView.from_mdtraj`."""

from __future__ import annotations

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
_CA_ION_RESNAMES = frozenset({"CA", "CA2", "CA2+", "CAL"})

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


def _pack_mdtraj_topology(
    topology: Any, atom_map: AtomIndexMap, *, b_factors: Optional[np.ndarray]
) -> InlineFile:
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

    if use_res_level:
        assert residues is not None and chains is not None
        n_res = len(residues)
        res_seqs = np.fromiter(map(_AG_RESSEQ, residues), dtype=np.int64, count=n_res)
        res_comp_table, res_comp_enc = _encode_string_column(
            list(map(_AG_NAME, residues)), n_res, default="UNL"
        )

        chain_explicit = [
            (getattr(c, "chain_id", None) or "").replace("\x00", "").strip()
            for c in chains
        ]
        res_chain_idx = np.fromiter(
            map(_AG_RES_CHAIN_IDX, residues), dtype=np.intp, count=n_res
        )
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
            c_lut = np.array([cu_idx[s] for s in gen_labels], dtype=_NP_DTYPES[ch_dt])
            res_ch_table, res_ch_enc = ch_u, (ch_dt, c_lut[res_chain_idx])
        else:
            res_ch_table, res_ch_enc = None, None

        residue_indices = np.fromiter(
            map(_AG_RES_INDEX, atoms), dtype=np.int64, count=atom_count
        )
        if (
            atom_count > 0
            and int(residue_indices.min()) >= 0
            and int(residue_indices.max()) < n_res
        ):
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
        else:
            use_res_level = False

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
        raw_chain_explicit = [
            (getattr(c, "chain_id", None) or "").replace("\x00", "").strip()
            for c in topology.chains
        ]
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
                raw_chain_explicit[int(a.residue.chain.index)]
                or seg
                or fallbacks[int(a.residue.chain.index)]
                for a, seg in zip(atoms, atom_segs)
            ]
        elif topology.n_chains > 1:
            chain_col = [_chain_label(int(a.residue.chain.index)) for a in atoms]
        else:
            chain_col = None

    bonds = None
    bond_orders = None
    bonds_complete: Optional[bool] = None
    raw_bonds = getattr(topology, "_bonds", ())
    if raw_bonds:
        nb = len(raw_bonds)
        pa = np.fromiter((b[0].index for b in raw_bonds), dtype=np.int64, count=nb)
        pb = np.fromiter((b[1].index for b in raw_bonds), dtype=np.int64, count=nb)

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
                    for a_prev, a_curr in zip(first_atoms, first_atoms[1:]):
                        res_prev = atoms[a_prev].residue
                        res_curr = atoms[a_curr].residue
                        if (
                            res_prev.chain.index == res_curr.chain.index
                            and res_prev.name.strip().upper() in _NUCLEIC_RESNAMES
                            and res_curr.name.strip().upper() in _NUCLEIC_RESNAMES
                            and abs(int(seq_ids[a_curr]) - int(seq_ids[a_prev])) == 1
                        ):
                            r_p = int(dense_res[a_prev])
                            r_c = int(dense_res[a_curr])
                            pair = (r_p, r_c) if r_p < r_c else (r_c, r_p)
                            if pair not in inter_set:
                                bonds_complete = False
                                break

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
    model = _pack_mdtraj_topology(trajectory.topology, atom_map, b_factors=checked_bfac)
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
