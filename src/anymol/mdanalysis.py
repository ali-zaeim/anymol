"""MDAnalysis integration for `MolView.from_mdanalysis`."""

from __future__ import annotations

import atexit
import threading
import weakref
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Optional, TypeVar

import numpy as np

from ._scene import _is_int_ndarray, strict_bool
from ._trajectory import (
    ArrayFrames,
    AtomIndexMap,
    CoordinateStream,
    clean_string_array,
    coordinate_block,
    normalize_element_symbol,
    object_safe_str_array,
    pack_topology,
    resolve_frame_range,
    validate_b_factors,
    validate_trajectory_slice,
)
from .molview import MolView, validate_view_options

if TYPE_CHECKING:
    from ._sources import InlineFile

_ViewT = TypeVar("_ViewT", bound=MolView)

_locks_guard = threading.Lock()
_universe_locks: weakref.WeakKeyDictionary[Any, threading.RLock] = (
    weakref.WeakKeyDictionary()
)
_open_readers: weakref.WeakSet[_ReaderFrames] = weakref.WeakSet()


@atexit.register
def _close_open_readers() -> None:
    for source in list(_open_readers):
        source._release_reader()


def _universe_lock(universe: Any) -> threading.RLock:
    with _locks_guard:
        try:
            lock = _universe_locks.get(universe)
            if lock is None:
                lock = threading.RLock()
                _universe_locks[universe] = lock
            return lock
        except TypeError:
            return threading.RLock()


def _require_mdanalysis() -> Any:
    try:
        import MDAnalysis as mda
    except ImportError as error:
        raise ImportError(
            "Install anymol[mdanalysis] to use MolView.from_mdanalysis."
        ) from error
    return mda


def _coerce_atomgroup(value: Any, *, role: str) -> Any:
    mda = _require_mdanalysis()
    from MDAnalysis.core.groups import UpdatingAtomGroup

    if isinstance(value, UpdatingAtomGroup):
        raise ValueError(
            f"UpdatingAtomGroup cannot be used as a {role}; "
            "use a static Universe or AtomGroup with `within` or selection "
            "scripts for per-frame selections."
        )
    ag = (
        mda.AtomGroup([value])
        if isinstance(value, mda.core.groups.Atom)
        else getattr(value, "atoms", None)
    )
    return ag if isinstance(ag, mda.AtomGroup) else None


def _atom_values(atoms: Any, name: str) -> Any:
    try:
        values = getattr(atoms, name)
        return values if len(values) == len(atoms) else None
    except (AttributeError, TypeError, ValueError):
        return None


def _atom_elements(atoms: Any, names: Any) -> np.ndarray:
    from MDAnalysis.guesser.default_guesser import DefaultGuesser

    raw_elements = _atom_values(atoms, "elements")
    if raw_elements is not None:
        raw_u, inv_e = np.unique(
            object_safe_str_array(raw_elements), return_inverse=True
        )
        clean_e = np.array(
            [normalize_element_symbol(s) for s in raw_u.tolist()], dtype=str
        )
        if np.all(clean_e != ""):
            return clean_e[inv_e]
        resolved: Optional[np.ndarray] = clean_e[inv_e]
    else:
        resolved = None

    if names is None:
        guessed = np.full(len(atoms), "X", dtype=str)
    else:
        guesser = DefaultGuesser(None)
        unique_names, inverse = np.unique(
            object_safe_str_array(names), return_inverse=True
        )
        guessed_table = np.array(
            [
                normalize_element_symbol(
                    str(guesser.guess_atom_element(name.strip() or "X"))
                )
                for name in unique_names.tolist()
            ],
            dtype=str,
        )
        guessed = guessed_table[inverse]
    return guessed if resolved is None else np.where(resolved == "", guessed, resolved)


def _atom_chains(atoms: Any) -> Optional[np.ndarray]:
    raw_chains = _atom_values(atoms, "chainIDs")
    chains = clean_string_array(raw_chains) if raw_chains is not None else None
    if chains is not None and np.all(chains != ""):
        return chains
    raw_segids = _atom_values(atoms, "segids")
    segids = clean_string_array(raw_segids) if raw_segids is not None else None
    if segids is not None:
        segids = np.where(segids == "SYSTEM", "", segids)
    merged = (
        np.where(chains != "", chains, segids)
        if chains is not None and segids is not None
        else (chains if chains is not None else segids)
    )
    return merged if merged is not None and np.any(merged != "") else None


def _pack_atomgroup_topology(
    ag: Any,
    atom_map: AtomIndexMap,
    *,
    include_guessed_bonds: bool,
    b_factors: Optional[np.ndarray],
) -> InlineFile:
    atoms = ag.atoms
    names = _atom_values(atoms, "names")
    elements = _atom_elements(atoms, names)
    bonds = None
    bond_orders = None
    try:
        top_bonds = atoms.bonds
    except AttributeError:
        top_bonds = ()
    if len(top_bonds):
        pairs = np.asarray(top_bonds.to_indices(), dtype=np.int64)
        mask = None
        if not include_guessed_bonds:
            guessed = getattr(top_bonds, "_guessed", None)
            mask = (
                ~np.asarray(guessed, dtype=bool)
                if guessed is not None
                else ~np.array([b.is_guessed for b in top_bonds], dtype=bool)
            )
        bonds, bond_orders = atom_map.remap_bonds(
            pairs, getattr(top_bonds, "_order", None), mask=mask
        )

    return pack_topology(
        atom_count=len(atoms),
        atom_names=names,
        comp_ids=_atom_values(atoms, "resnames"),
        elements=elements,
        seq_ids=_atom_values(atoms, "resids"),
        residue_indices=_atom_values(atoms, "resindices"),
        chain_ids=_atom_chains(atoms),
        alt_ids=_atom_values(atoms, "altLocs"),
        ins_codes=_atom_values(atoms, "icodes"),
        record_types=_atom_values(atoms, "record_types"),
        occupancies=_atom_values(atoms, "occupancies"),
        b_factors=(
            b_factors if b_factors is not None else _atom_values(atoms, "tempfactors")
        ),
        formal_charges=_atom_values(atoms, "formalcharges"),
        bonds=bonds,
        bond_orders=bond_orders,
    )


def _has_transformations(trajectory: Any) -> bool:
    return bool(getattr(trajectory, "transformations", ()))


def _memory_reader_xyz(trajectory: Any) -> Optional[np.ndarray]:
    if _has_transformations(trajectory):
        return None
    if not callable(getattr(trajectory, "get_array", None)):
        return None
    order = getattr(trajectory, "stored_order", None)
    if not (isinstance(order, str) and sorted(order) == ["a", "c", "f"]):
        return None
    arr = np.asarray(trajectory.get_array())
    if arr.ndim != 3:
        return None
    perm = tuple(order.index(axis) for axis in "fac")
    return arr if perm == (0, 1, 2) else np.transpose(arr, perm)


def _open_isolated_reader(
    trajectory: Any, lock: Optional[threading.RLock] = None
) -> Any:
    if _has_transformations(trajectory):
        return None
    copy_reader = getattr(trajectory, "copy", None)
    if not callable(copy_reader):
        return None
    try:
        with lock if lock is not None else nullcontext():
            kwargs = getattr(trajectory, "_kwargs", None)
            had_refresh = isinstance(kwargs, dict) and bool(
                kwargs.get("refresh_offsets")
            )
            if had_refresh:
                saved_refresh = kwargs["refresh_offsets"]
                kwargs["refresh_offsets"] = False
            try:
                reader = copy_reader()
            finally:
                if had_refresh:
                    kwargs["refresh_offsets"] = saved_refresh
        if reader is not None and reader is not trajectory:
            return reader
    except Exception:
        return None
    return None


def _step_or_seek(reader: Any, frame: int, previous: Optional[int]) -> Any:
    if previous is not None and frame == previous + 1:
        try:
            return next(reader)
        except (EOFError, OSError, StopIteration, TypeError):
            pass
    return reader[frame]


def _restore_frame(trajectory: Any, previous_frame: Any, frame_count: int) -> None:
    if (
        isinstance(previous_frame, (int, np.integer))
        and 0 <= int(previous_frame) < frame_count
        and getattr(trajectory, "frame", None) != int(previous_frame)
    ):
        try:
            trajectory[int(previous_frame)]
        except (EOFError, OSError, NotImplementedError, TypeError, ValueError):
            pass


class _ReaderFrames:
    """Out-of-core MDAnalysis coordinate reader (isolated copy or locked shared cursor)."""

    def __init__(self, ag: Any, trajectory: Any, atom_map: AtomIndexMap) -> None:
        self._ag: Any = ag
        self._trajectory: Any = trajectory
        self._atom_map = atom_map
        self.frame_count = len(trajectory)
        self.atom_count = atom_map.atom_count
        self._lock = _universe_lock(ag.universe)
        self._reader: Any = None
        self._reader_checked = False
        self._closed = False
        _open_readers.add(self)

    def _ensure_reader(self) -> Any:
        if self._closed:
            return None
        if _has_transformations(self._trajectory):
            self._release_reader()
            self._reader_checked = True
            return None
        if not self._reader_checked:
            self._reader_checked = True
            self._reader = _open_isolated_reader(self._trajectory, lock=self._lock)
        return self._reader

    @property
    def thread_isolated(self) -> bool:
        return self._ensure_reader() is not None

    def _release_reader(self) -> None:
        reader, self._reader = getattr(self, "_reader", None), None
        if reader is not None and callable(getattr(reader, "close", None)):
            try:
                reader.close()
            except Exception:
                pass

    def close(self) -> None:
        self._closed = True
        _open_readers.discard(self)
        self._release_reader()
        self._ag = None
        self._trajectory = None

    def __del__(self) -> None:
        self._release_reader()

    def read_isolated_positions(self, frame: int) -> Optional[np.ndarray]:
        reader = self._ensure_reader()
        if reader is None:
            return None
        ts = reader[frame]
        idx = self._atom_map.indices
        return ts.positions if idx is None else ts.positions[idx]

    def _read_shared(self, frame: int, *, previous: Optional[int] = None) -> np.ndarray:
        has_transforms = _has_transformations(self._trajectory)
        if has_transforms and self._ag.universe.trajectory is not self._trajectory:
            raise RuntimeError(
                "The Universe's trajectory was replaced after the view was created."
            )
        ts = _step_or_seek(self._trajectory, frame, previous)
        if has_transforms:
            return np.asarray(self._ag.atoms.positions, dtype=np.float32).copy()
        idx = self._atom_map.indices
        selected = ts.positions if idx is None else ts.positions[idx]
        return np.array(selected, dtype=np.float32, copy=True)

    def read_positions(self, frame: int) -> np.ndarray:
        if self._closed:
            raise RuntimeError("Trajectory source is closed.")
        isolated = self.read_isolated_positions(frame)
        if isolated is not None:
            return isolated
        with self._lock:
            return self._read_shared(frame)

    def read_frames(self, frames: range) -> Any:
        if self._closed:
            raise RuntimeError("Trajectory source is closed.")
        reader = self._ensure_reader()
        if reader is not None:
            if (
                not _has_transformations(self._trajectory)
                and frames.step > 0
                and type(reader).__name__ == "DCDReader"
            ):
                try:
                    return np.asarray(
                        reader.timeseries(
                            atomgroup=self._ag.atoms,
                            start=frames.start,
                            stop=frames.stop,
                            step=frames.step,
                            order="fac",
                        ),
                        dtype=np.float32,
                    )
                except (AttributeError, NotImplementedError, TypeError, ValueError):
                    pass
            return self._iter_isolated(reader, frames)
        return self._iter_shared(frames)

    def _iter_isolated(self, reader: Any, frames: range) -> Any:
        idx = self._atom_map.indices
        previous = None
        for frame in frames:
            ts = _step_or_seek(reader, frame, previous)
            yield ts.positions if idx is None else ts.positions[idx]
            previous = frame

    def _iter_shared(self, frames: range) -> Any:
        with self._lock:
            saved_frame = getattr(self._trajectory, "frame", None)
            frame_count = len(self._trajectory)
        previous = None
        try:
            for frame in frames:
                with self._lock:
                    positions = self._read_shared(frame, previous=previous)
                yield positions
                previous = frame
        finally:
            with self._lock:
                if (
                    not _has_transformations(self._trajectory)
                    or self._ag.universe.trajectory is self._trajectory
                ):
                    _restore_frame(self._trajectory, saved_frame, frame_count)


def _make_library_atoms(
    universe_ref: weakref.ReferenceType[Any], atom_map: AtomIndexMap
) -> Any:
    def resolve(value: Any) -> Optional[list[int]]:
        if _is_int_ndarray(value):
            return atom_map.remap_atoms(value)
        atoms = _coerce_atomgroup(value, role="selection")
        if atoms is None:
            return None
        universe = universe_ref()
        if universe is None or atoms.universe is not universe:
            raise ValueError("The AtomGroup belongs to another Universe than the view.")
        return atom_map.remap_atoms(atoms.indices)

    return resolve


def from_mdanalysis(
    view_cls: type[_ViewT],
    universe_or_atomgroup: Any,
    *,
    start: Any = None,
    stop: Any = None,
    step: Any = None,
    preload: bool = False,
    precision: Any = "auto",
    include_guessed_bonds: bool = False,
    b_factors: Any = None,
    **view_options: Any,
) -> _ViewT:
    strict_bool(include_guessed_bonds, "include_guessed_bonds")
    s_start, s_stop, s_step, checked_precision = validate_trajectory_slice(
        start=start,
        stop=stop,
        step=step,
        preload=preload,
        precision=precision,
    )
    validate_view_options(view_options)

    ag = _coerce_atomgroup(universe_or_atomgroup, role="trajectory source")
    if ag is None:
        raise TypeError(
            "Expected an MDAnalysis Universe, AtomGroup, ResidueGroup, "
            "SegmentGroup, Residue, Segment, or Atom, got "
            f"{type(universe_or_atomgroup).__name__}."
        )
    try:
        trajectory = ag.universe.trajectory
    except Exception as error:
        raise ValueError("The Universe has no trajectory coordinates.") from error

    atom_count = len(ag.atoms)
    if atom_count <= 0:
        raise ValueError("The selection contains no atoms.")
    checked_bfac = (
        None if b_factors is None else validate_b_factors(b_factors, atom_count)
    )
    frame_indices = resolve_frame_range(len(trajectory), s_start, s_stop, s_step)
    atom_map = AtomIndexMap(ag.atoms.indices, int(trajectory.n_atoms))
    model = _pack_atomgroup_topology(
        ag,
        atom_map,
        include_guessed_bonds=include_guessed_bonds,
        b_factors=checked_bfac,
    )

    mem_xyz = _memory_reader_xyz(trajectory)
    frames_source: Any = (
        ArrayFrames(mem_xyz, atom_indices=atom_map.indices)
        if mem_xyz is not None
        else _ReaderFrames(ag, trajectory, atom_map)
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
            library_atoms=_make_library_atoms(weakref.ref(ag.universe), atom_map),
            **view_options,
        )
    except BaseException:
        if provider is not None:
            provider.close()
        else:
            frames_source.close()
        raise
