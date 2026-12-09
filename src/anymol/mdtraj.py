"""MDTraj integration for `MolView.from_mdtraj`."""

from __future__ import annotations

import numbers
import weakref
from typing import TYPE_CHECKING, Any, Optional, TypeVar

import numpy as np

from ._scene import _is_int_ndarray
from ._trajectory import (
    ArrayFrames,
    AtomIndexMap,
    CoordinateStream,
    coordinate_block,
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


def _pack_mdtraj_topology(
    topology: Any, atom_map: AtomIndexMap, *, b_factors: Optional[np.ndarray]
) -> InlineFile:
    all_atoms = list(topology.atoms)
    atoms = (
        all_atoms
        if atom_map.indices is None
        else [all_atoms[int(i)] for i in atom_map.indices.tolist()]
    )

    atom_names = [a.name for a in atoms]
    comp_ids = [a.residue.name for a in atoms]
    elements = [
        ""
        if a.element is None
        else ("X" if a.element.atomic_number == 0 else a.element.symbol)
        for a in atoms
    ]
    seq_ids = np.fromiter(
        (int(a.residue.resSeq) for a in atoms), dtype=np.int64, count=len(atoms)
    )
    residue_indices = np.fromiter(
        (int(a.residue.index) for a in atoms), dtype=np.int64, count=len(atoms)
    )

    explicit_chains = [
        (getattr(a.residue.chain, "chain_id", None) or "").strip()
        or (
            getattr(a, "segment_id", None)
            or getattr(a.residue, "segment_id", None)
            or ""
        ).strip()
        for a in atoms
    ]
    if any(explicit_chains):
        chain_ids: Optional[list[str]] = explicit_chains
    elif topology.n_chains > 1:
        chain_ids = [_chain_label(int(a.residue.chain.index)) for a in atoms]
    else:
        chain_ids = None

    raw_charges = [getattr(a, "formal_charge", None) for a in atoms]
    formal_charges = (
        np.fromiter(
            (0 if c is None else int(c) for c in raw_charges),
            dtype=np.int64,
            count=len(atoms),
        )
        if any(c not in (None, 0) for c in raw_charges)
        else None
    )

    bonds = None
    bond_orders = None
    bonds_complete: Optional[bool] = None
    raw_bonds = getattr(topology, "_bonds", ())
    if raw_bonds:
        pairs = np.fromiter(
            (idx for b in raw_bonds for idx in (b.atom1.index, b.atom2.index)),
            dtype=np.int64,
            count=len(raw_bonds) * 2,
        ).reshape(-1, 2)
        orders = np.fromiter(
            (_bond_order(b) for b in raw_bonds),
            dtype=np.uint8,
            count=len(raw_bonds),
        )
        bonds, bond_orders = atom_map.remap_bonds(pairs, orders)
        if bonds is not None and len(bonds) > 0:
            res_atom_counts: dict[int, int] = {}
            for r in residue_indices.tolist():
                res_atom_counts[r] = res_atom_counts.get(r, 0) + 1
            bonded_res: set[int] = set()
            for a_idx, b_idx in bonds.tolist():
                ra = int(residue_indices[a_idx])
                rb = int(residue_indices[b_idx])
                if ra == rb:
                    bonded_res.add(ra)
            if any(
                count >= 2 and r not in bonded_res
                for r, count in res_atom_counts.items()
            ):
                bonds_complete = False

    return pack_topology(
        atom_count=len(atoms),
        atom_names=atom_names,
        comp_ids=comp_ids,
        elements=elements,
        seq_ids=seq_ids,
        residue_indices=residue_indices,
        chain_ids=chain_ids,
        b_factors=b_factors,
        formal_charges=formal_charges,
        bonds=bonds,
        bond_orders=bond_orders,
        bonds_complete=bonds_complete,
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
        trajectory.xyz, atom_indices=atom_map.indices, scale=_NM_TO_ANGSTROM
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
