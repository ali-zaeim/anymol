"""MDAnalysis integration for `MolView.from_mdanalysis`."""

from __future__ import annotations

import atexit
import bisect
import itertools
import re
import threading
import weakref
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Optional, TypeVar

import numpy as np

from ._scene import _is_int_ndarray, strict_bool
from ._trajectory import (
    _NP_DTYPES,
    ArrayFrames,
    AtomIndexMap,
    CoordinateStream,
    PreEncodedStringColumn,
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

_locks_guard = threading.Lock()
_universe_locks: weakref.WeakKeyDictionary[Any, threading.RLock] = (
    weakref.WeakKeyDictionary()
)
_open_readers: weakref.WeakSet[_ReaderFrames] = weakref.WeakSet()

_CHARGE_SUFFIX_RE = re.compile(r"\d*[+-]\d*$")
_TRAILING_DIGIT_CHARGE_RE = re.compile(r"(?:\d*[+-]\d*|\d+)$")

_VIRTUAL_SITE_RE = re.compile(
    r"^(?:MW|EP\d*|EPW|LP\d*|VS\d*|DUM\d*|DM[1-6]|DRUD|DUMMY)$"
)
_WATER_VIRTUAL_SITE_NAMES = frozenset({"OM", "M"})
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
        "T4P",
        "T4E",
        "TIP5",
        "TIP5P",
        "SPC",
        "SPCE",
        "OPC",
        "OPC3",
        "SWM4",
        "SWM4NDP",
        "SWM6",
    }
)
_SINGLE_ATOM_ION_COMPS: dict[str, str] = {"CA2": "CA", "RUB": "RB"}
_UNITED_ATOM_CARBON_NAMES = frozenset({"CS1", "CS2"})
_TWO_LETTER_ION_ELEMENTS = frozenset(
    {
        "CA",
        "CD",
        "MG",
        "MN",
        "ZN",
        "FE",
        "CU",
        "CO",
        "NI",
        "PT",
        "HG",
        "SR",
        "NA",
        "CL",
        "BR",
        "SE",
        "BA",
        "CS",
        "RB",
        "PB",
        "AU",
        "AG",
        "AL",
        "TL",
        "LI",
        "KR",
        "XE",
    }
)
_SPECIAL_ELEMENT_COMPS = frozenset(
    {"CPT", "COB", "B12", "CNC", "MSE", "SEC", "CSE", "ZNM"}
)
_COFACTOR_NITROGEN_COMPS = frozenset(
    {
        "HEM",
        "HEC",
        "HEA",
        "HEB",
        "CLA",
        "CHL",
        "BCL",
        "BPH",
        "NAD",
        "NAP",
        "NDP",
        "NAI",
        "NDO",
        "FAD",
        "FMN",
        "COA",
        "ACO",
        "ATP",
        "GTP",
        "ADP",
        "AMP",
        "ANP",
        "GNP",
        "GDP",
        "GMP",
        "UTP",
        "CTP",
        "SAM",
        "SAH",
        "NEC",
        "NEA",
        "C2E",
    }
)
_COFACTOR_NITROGEN_NAMES = frozenset(
    {"N1A", "N3A", "N6A", "N7A", "N9A", "NA", "NB", "NC", "ND"}
)
_VALID_ELEMENTS = frozenset(
    {
        "H",
        "HE",
        "LI",
        "BE",
        "B",
        "C",
        "N",
        "O",
        "F",
        "NE",
        "NA",
        "MG",
        "AL",
        "SI",
        "P",
        "S",
        "CL",
        "AR",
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
        "GE",
        "AS",
        "SE",
        "BR",
        "KR",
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
        "SB",
        "TE",
        "I",
        "XE",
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
        "AT",
        "RN",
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
        "RF",
        "DB",
        "SG",
        "BH",
        "HS",
        "MT",
        "DS",
        "RG",
        "CN",
        "NH",
        "FL",
        "MC",
        "LV",
        "TS",
        "OG",
    }
)
_SYBYL_SUFFIXES = frozenset(
    {
        "1",
        "2",
        "3",
        "4",
        "AR",
        "AM",
        "PL3",
        "CAT",
        "CO2",
        "O",
        "O2",
        "OH",
        "SPC",
        "T3P",
        "TH",
    }
)
_SYBYL_VIRTUAL_TYPES = frozenset({"DU", "LP", "DUMMY", "VS"})
_AMBIGUOUS_BARE_TYPES = frozenset(
    {
        "CA",
        "CD",
        "CE",
        "CG",
        "CM",
        "CN",
        "CO",
        "CR",
        "CS",
        "CU",
        "HE",
        "HG",
        "HO",
        "HS",
        "NA",
        "NB",
        "ND",
        "NE",
        "NH",
        "NO",
        "OS",
        "PB",
        "PD",
    }
)
_STANDARD_POLYMER_COMPS = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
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
        "HID",
        "HIE",
        "HIP",
        "HSD",
        "HSE",
        "HSP",
        "CYX",
        "CYM",
        "ASH",
        "GLH",
        "LYN",
        "ARN",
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
_MOL2_NONBOND_ORDERS = frozenset({"nc", "du"})

_MASS_ELEMENTS: tuple[tuple[float, str], ...] = (
    (1.008, "H"),
    (4.0026, "HE"),
    (6.94, "LI"),
    (9.0122, "BE"),
    (10.81, "B"),
    (12.011, "C"),
    (14.007, "N"),
    (15.999, "O"),
    (18.998, "F"),
    (20.180, "NE"),
    (22.990, "NA"),
    (24.305, "MG"),
    (26.982, "AL"),
    (28.085, "SI"),
    (30.974, "P"),
    (32.06, "S"),
    (35.45, "CL"),
    (39.098, "K"),
    (39.948, "AR"),
    (40.078, "CA"),
    (44.956, "SC"),
    (47.867, "TI"),
    (50.942, "V"),
    (51.996, "CR"),
    (54.938, "MN"),
    (55.845, "FE"),
    (58.693, "NI"),
    (58.933, "CO"),
    (63.546, "CU"),
    (65.38, "ZN"),
    (69.723, "GA"),
    (72.630, "GE"),
    (74.922, "AS"),
    (78.971, "SE"),
    (79.904, "BR"),
    (83.798, "KR"),
    (85.468, "RB"),
    (87.62, "SR"),
    (88.906, "Y"),
    (91.224, "ZR"),
    (92.906, "NB"),
    (95.95, "MO"),
    (101.07, "RU"),
    (102.91, "RH"),
    (106.42, "PD"),
    (107.87, "AG"),
    (112.41, "CD"),
    (114.82, "IN"),
    (118.71, "SN"),
    (121.76, "SB"),
    (126.90, "I"),
    (127.60, "TE"),
    (131.29, "XE"),
    (132.91, "CS"),
    (137.33, "BA"),
    (138.91, "LA"),
    (140.12, "CE"),
    (157.25, "GD"),
    (183.84, "W"),
    (190.23, "OS"),
    (192.22, "IR"),
    (195.08, "PT"),
    (196.97, "AU"),
    (200.59, "HG"),
    (204.38, "TL"),
    (207.2, "PB"),
    (208.98, "BI"),
    (238.03, "U"),
)
_MASS_VALUES = [m for m, _ in _MASS_ELEMENTS]
_MASS_SYMBOLS = [s for _, s in _MASS_ELEMENTS]
_MASS_TOLERANCE = 0.35
_SYBYL_MASS_TOLERANCE = 2.5
_ELEMENT_MASSES: dict[str, float] = {
    **{sym: mass for mass, sym in _MASS_ELEMENTS},
    "TC": 98.0,
    "PR": 140.91,
    "ND": 144.24,
    "PM": 145.0,
    "SM": 150.36,
    "EU": 151.96,
    "TB": 158.93,
    "DY": 162.50,
    "HO": 164.93,
    "ER": 167.26,
    "TM": 168.93,
    "YB": 173.05,
    "LU": 174.97,
    "HF": 178.49,
    "TA": 180.95,
    "RE": 186.21,
    "PO": 209.0,
    "AT": 210.0,
    "RN": 222.0,
    "FR": 223.0,
    "RA": 226.0,
    "AC": 227.0,
    "TH": 232.04,
    "PA": 231.04,
    "NP": 237.0,
    "PU": 244.0,
    "AM": 243.0,
    "CM": 247.0,
    "BK": 247.0,
    "CF": 251.0,
    "ES": 252.0,
    "FM": 257.0,
    "MD": 258.0,
    "NO": 259.0,
    "LR": 266.0,
    "RF": 267.0,
    "DB": 268.0,
    "SG": 269.0,
    "BH": 270.0,
    "HS": 277.0,
    "MT": 278.0,
    "DS": 281.0,
    "RG": 282.0,
    "CN": 285.0,
    "NH": 286.0,
    "FL": 289.0,
    "MC": 290.0,
    "LV": 293.0,
    "TS": 294.0,
    "OG": 294.0,
}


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


def _fast_mda_attr(atoms: Any, top: Any, name: str, is_full: bool) -> Any:
    if is_full and top is not None:
        from MDAnalysis.core.topologyattrs import AtomAttr, ResidueAttr, SegmentAttr

        top_attr = getattr(top, name, None)
        if isinstance(top_attr, AtomAttr) and not isinstance(
            top_attr, (ResidueAttr, SegmentAttr)
        ):
            vals = getattr(top_attr, "values", None)
            if vals is not None and len(vals) == len(atoms):
                return vals
    return _atom_values(atoms, name)


def _fast_mda_residue_str_col(
    atoms: Any,
    top: Any,
    name: str,
    resindices: Optional[np.ndarray],
    *,
    default: str,
) -> Any:
    atom_count = len(atoms)
    if top is not None and resindices is not None:
        from MDAnalysis.core.topologyattrs import ResidueAttr

        top_attr = getattr(top, name, None)
        if isinstance(top_attr, ResidueAttr):
            vals = getattr(top_attr, "values", None)
            if vals is not None and 0 < len(vals) < atom_count:
                table, encoded = _encode_string_column(vals, len(vals), default=default)
                if encoded is None:
                    return PreEncodedStringColumn(table, None)
                res_codes = _encoded_codes_array(encoded, len(vals))
                return _remap_present_codes(table, res_codes[resindices])
    return _atom_values(atoms, name)


def _element_from_mass(mass: float) -> str:
    if not np.isfinite(mass) or mass <= 0.0:
        return "X"
    pos = bisect.bisect_left(_MASS_VALUES, mass)
    best_sym = "X"
    best_diff = _MASS_TOLERANCE
    for idx in (pos - 1, pos):
        if 0 <= idx < len(_MASS_VALUES):
            diff = abs(mass - _MASS_VALUES[idx])
            if diff <= best_diff:
                best_diff = diff
                best_sym = _MASS_SYMBOLS[idx]
    return best_sym


def _elements_from_masses(masses: np.ndarray) -> PreEncodedStringColumn:
    uniq_masses, inv = np.unique(masses, return_inverse=True)
    raw_syms = [_element_from_mass(float(m)) for m in uniq_masses.tolist()]
    table = sorted(set(raw_syms))
    if len(table) == 1:
        return PreEncodedStringColumn(table, None)
    t_idx = {s: i for i, s in enumerate(table)}
    dt = _uint_code_dtype(len(table))
    lut = np.array([t_idx[s] for s in raw_syms], dtype=_NP_DTYPES[dt])
    return PreEncodedStringColumn(table, (dt, lut[inv]))


def _try_sybyl_types(
    raw_types: Any,
    atom_count: int,
    comp_table: Optional[list[str]],
    masses_arr: Optional[np.ndarray] = None,
    has_positive_masses: bool = False,
) -> Optional[PreEncodedStringColumn]:
    """Decode SYBYL / element `atoms.types` if all non-empty entries are valid elements."""
    t_table, t_enc = _encode_string_column(raw_types, atom_count, default="")
    if t_table == [""]:
        return None
    has_dot = False
    has_ambiguous_bare = False
    has_lower_two_letter = False
    mapped: dict[str, str] = {}
    for entry in t_table:
        if not entry:
            mapped[entry] = ""
            continue
        base, dot, suffix = entry.partition(".")
        bu = base.upper()
        if dot:
            has_dot = True
            su = suffix.upper()
            if bu in _VALID_ELEMENTS and su in _SYBYL_SUFFIXES:
                mapped[entry] = bu
            elif bu in _SYBYL_VIRTUAL_TYPES:
                mapped[entry] = "X"
            else:
                return None
        else:
            if bu in _SYBYL_VIRTUAL_TYPES:
                mapped[entry] = "X"
            elif bu in _VALID_ELEMENTS:
                if bu in _AMBIGUOUS_BARE_TYPES:
                    has_ambiguous_bare = True
                if len(entry) == 2 and entry.islower():
                    has_lower_two_letter = True
                mapped[entry] = bu
            else:
                return None
    t_codes: Optional[np.ndarray] = None
    if not has_dot:
        has_real_masses = has_positive_masses and masses_arr is not None
        if has_ambiguous_bare:
            if not has_real_masses or (
                comp_table is not None
                and any(
                    c.strip().upper() in _STANDARD_POLYMER_COMPS for c in comp_table
                )
            ):
                return None
        if has_lower_two_letter and not has_real_masses:
            return None
        if has_real_masses:
            assert masses_arr is not None
            pos_mass = np.isfinite(masses_arr) & (masses_arr > 0.0)
            if t_enc is None:
                entry = t_table[0]
                exp = _ELEMENT_MASSES.get(mapped[entry], -1.0)
                if exp > 0.0:
                    if has_lower_two_letter:
                        if not bool(
                            np.all(
                                pos_mass
                                & (np.abs(masses_arr - exp) <= _SYBYL_MASS_TOLERANCE)
                            )
                        ):
                            return None
                    elif bool(
                        np.any(
                            pos_mass
                            & (np.abs(masses_arr - exp) > _SYBYL_MASS_TOLERANCE)
                        )
                    ):
                        return None
            else:
                t_codes = _encoded_codes_array(t_enc, atom_count)
                expected_lut = np.array(
                    [_ELEMENT_MASSES.get(mapped[t], -1.0) for t in t_table],
                    dtype=np.float64,
                )
                expected_masses = expected_lut[t_codes]
                check_mask = expected_masses > 0.0
                if bool(
                    np.any(
                        check_mask
                        & pos_mass
                        & (np.abs(masses_arr - expected_masses) > _SYBYL_MASS_TOLERANCE)
                    )
                ):
                    return None
                if has_lower_two_letter:
                    lower_lut = np.array(
                        [
                            len(t) == 2 and t.islower() and mapped[t] in _ELEMENT_MASSES
                            for t in t_table
                        ],
                        dtype=bool,
                    )
                    lower_mask = lower_lut[t_codes]
                    if bool(
                        np.any(
                            lower_mask
                            & (
                                ~pos_mass
                                | (
                                    np.abs(masses_arr - expected_masses)
                                    > _SYBYL_MASS_TOLERANCE
                                )
                            )
                        )
                    ):
                        return None
    out_syms = [mapped[t] for t in t_table]
    if "" in out_syms and len(set(out_syms)) == 1:
        return None
    out_table = sorted(set(out_syms))
    if len(out_table) == 1 or t_enc is None:
        return PreEncodedStringColumn(
            [out_syms[0]] if t_enc is None else out_table, None
        )
    ot_idx = {s: i for i, s in enumerate(out_table)}
    dt = _uint_code_dtype(len(out_table))
    lut = np.array([ot_idx[s] for s in out_syms], dtype=_NP_DTYPES[dt])
    if t_codes is None:
        t_codes = _encoded_codes_array(t_enc, atom_count)
    return _remap_present_codes(out_table, lut[t_codes])


def _comp_needs_element_context(comp_id: str) -> bool:
    cu = comp_id.strip().upper()
    if cu in _SPECIAL_ELEMENT_COMPS or cu in _COFACTOR_NITROGEN_COMPS:
        return True
    base = _CHARGE_SUFFIX_RE.sub("", cu)
    return base in _TWO_LETTER_ION_ELEMENTS


def _single_atom_res_mask(
    atoms: Any, resindices: Optional[np.ndarray], is_full: bool
) -> Optional[np.ndarray]:
    if resindices is None:
        return None
    res_arr = np.asarray(resindices)
    if res_arr.dtype.kind not in ("i", "u") or len(res_arr) == 0:
        return None
    if is_full:
        all_res = res_arr
    else:
        universe = getattr(atoms, "universe", None)
        u_atoms = getattr(universe, "atoms", None) if universe is not None else None
        raw_all = _atom_values(u_atoms, "resindices") if u_atoms is not None else None
        all_res = np.asarray(raw_all) if raw_all is not None else res_arr
    if all_res.dtype.kind not in ("i", "u") or len(all_res) == 0:
        return None
    if int(all_res.min()) < 0:
        return None
    counts = np.bincount(all_res)
    if int(res_arr.max()) >= len(counts):
        return None
    return counts[res_arr] == 1


def _guess_element_from_name(
    name: str, comp_id: str, guesser: Any, *, is_single_atom: bool = False
) -> str:
    nu = name.strip().upper()
    if not nu:
        return "X"
    if _VIRTUAL_SITE_RE.match(nu):
        return "X"
    cu = comp_id.strip().upper()
    if cu:
        if nu in _WATER_VIRTUAL_SITE_NAMES and cu in _WATER_RESNAMES:
            return "X"
        if is_single_atom and cu in _SINGLE_ATOM_ION_COMPS:
            return _SINGLE_ATOM_ION_COMPS[cu]
        if cu == "CPT" and nu.startswith("PT"):
            return "PT"
        if cu in {"COB", "B12", "CNC"} and nu.startswith("CO"):
            return "CO"
        if cu in {"MSE", "SEC", "CSE"} and nu.startswith("SE"):
            return "SE"
        if cu == "ZNM" and nu.startswith("ZN"):
            return "ZN"
        if cu in _COFACTOR_NITROGEN_COMPS and nu in _COFACTOR_NITROGEN_NAMES:
            return "N"
        comp_base = _CHARGE_SUFFIX_RE.sub("", cu)
        if comp_base in _TWO_LETTER_ION_ELEMENTS:
            name_base = _TRAILING_DIGIT_CHARGE_RE.sub("", nu)
            if name_base == comp_base:
                return comp_base
    if nu in _UNITED_ATOM_CARBON_NAMES:
        return "C"
    if len(nu) >= 3 and nu[0] == "N" and nu[-1] == "A" and nu[1:-1].isdigit():
        return "N"
    return normalize_element_symbol(str(guesser.guess_atom_element(nu)))


def _apply_zero_mass_virtual_sites(
    col: PreEncodedStringColumn,
    zero_mass: np.ndarray,
    atom_count: int,
) -> PreEncodedStringColumn:
    table = col.table
    codes = _encoded_codes_array(col.encoded, atom_count)
    if "X" in table:
        x_idx = table.index("X")
        out_table = table
        out_codes = np.where(zero_mass, x_idx, codes)
    else:
        out_table = sorted([*table, "X"])
        t_idx = {s: i for i, s in enumerate(out_table)}
        dt = _uint_code_dtype(len(out_table))
        lut = np.array([t_idx[s] for s in table], dtype=_NP_DTYPES[dt])
        out_codes = np.where(zero_mass, t_idx["X"], lut[codes])
    return _remap_present_codes(out_table, out_codes)


def _merge_explicit_and_inferred_elements(
    elem_table: list[str],
    elem_codes: np.ndarray,
    empty_code: int,
    inferred: PreEncodedStringColumn,
    atom_count: int,
) -> PreEncodedStringColumn:
    inf_table = inferred.table
    inf_codes = _encoded_codes_array(inferred.encoded, atom_count)
    all_syms = sorted((set(elem_table) - {""}) | set(inf_table))
    sym_idx = {s: i for i, s in enumerate(all_syms)}
    dt = _uint_code_dtype(len(all_syms))
    el_lut = np.array(
        [0 if s == "" else sym_idx[s] for s in elem_table], dtype=_NP_DTYPES[dt]
    )
    inf_lut = np.array([sym_idx[s] for s in inf_table], dtype=_NP_DTYPES[dt])
    merged_codes = np.where(
        elem_codes == empty_code, inf_lut[inf_codes], el_lut[elem_codes]
    )
    return _remap_present_codes(all_syms, merged_codes)


def _mda_names_and_elements(
    atoms: Any,
    top: Any,
    is_full: bool,
    comp_col: Any,
    resindices: Optional[np.ndarray] = None,
) -> tuple[Any, PreEncodedStringColumn]:
    """Resolve atom names and element symbols once without double-encoding."""
    from MDAnalysis.guesser.default_guesser import DefaultGuesser

    atom_count = len(atoms)
    raw_names = _fast_mda_attr(atoms, top, "names", is_full)
    raw_elements = _fast_mda_attr(atoms, top, "elements", is_full)

    if raw_elements is not None:
        elem_table, elem_enc = _encode_string_column(
            raw_elements, atom_count, default="", normalize_elements=True
        )
        if "" not in elem_table:
            return raw_names, PreEncodedStringColumn(elem_table, elem_enc)
        elem_codes: Optional[np.ndarray] = _encoded_codes_array(elem_enc, atom_count)
        empty_code = elem_table.index("")
        missing_mask: Optional[np.ndarray] = elem_codes == empty_code
    else:
        elem_table = None
        elem_codes = None
        empty_code = -1
        missing_mask = None

    top_masses = getattr(top, "masses", None) if top is not None else None
    raw_masses = (
        None
        if getattr(top_masses, "is_guessed", False)
        else _fast_mda_attr(atoms, top, "masses", is_full)
    )
    masses_arr: Optional[np.ndarray] = None
    has_positive_masses = False
    if raw_masses is not None:
        m_arr = np.asarray(raw_masses)
        if m_arr.dtype.kind in ("f", "i", "u") and len(m_arr) == atom_count:
            masses_arr = m_arr
            has_positive_masses = bool(np.any(m_arr > 0))

    # Fast shortcut when every blank element is a zero-mass virtual site (e.g. TPR MW, OPC EPW).
    if (
        elem_table is not None
        and elem_codes is not None
        and missing_mask is not None
        and has_positive_masses
        and masses_arr is not None
        and bool(np.all(masses_arr[missing_mask] == 0.0))
    ):
        new_t = ["X" if s == "" else s for s in elem_table]
        merged_table = sorted(set(new_t))
        if len(merged_table) == 1:
            return raw_names, PreEncodedStringColumn(merged_table, None)
        t_idx = {s: i for i, s in enumerate(merged_table)}
        dt = _uint_code_dtype(len(merged_table))
        lut = np.array([t_idx[s] for s in new_t], dtype=_NP_DTYPES[dt])
        return raw_names, PreEncodedStringColumn(merged_table, (dt, lut[elem_codes]))

    # Resolve comp_ids table for context-aware element inference when needed.
    if isinstance(comp_col, PreEncodedStringColumn):
        comp_table, comp_enc = comp_col.table, comp_col.encoded
    elif comp_col is not None:
        comp_table, comp_enc = _encode_string_column(
            comp_col, atom_count, default="UNL"
        )
    else:
        comp_table, comp_enc = ["UNL"], None

    zero_mass: Optional[np.ndarray] = None
    if has_positive_masses and masses_arr is not None:
        zm = masses_arr == 0.0
        if bool(np.any(zm)):
            zero_mass = zm

    # Try SYBYL / element `atoms.types` (e.g. MOL2 files with Fe, Co, N.ar, C.3).
    top_types = getattr(top, "types", None) if top is not None else None
    if not getattr(top_types, "is_guessed", False):
        raw_types = _fast_mda_attr(atoms, top, "types", is_full)
        if raw_types is not None:
            sybyl_col = _try_sybyl_types(
                raw_types,
                atom_count,
                comp_table,
                masses_arr=masses_arr,
                has_positive_masses=has_positive_masses,
            )
            if sybyl_col is not None and "" not in sybyl_col.table:
                if zero_mass is not None:
                    sybyl_col = _apply_zero_mass_virtual_sites(
                        sybyl_col, zero_mass, atom_count
                    )
                if elem_table is None or elem_codes is None:
                    return raw_names, sybyl_col
                return raw_names, _merge_explicit_and_inferred_elements(
                    elem_table, elem_codes, empty_code, sybyl_col, atom_count
                )

    # Encode raw_names once and reuse for both atom_names and element inference.
    if raw_names is None:
        names_col: Any = None
        if has_positive_masses and masses_arr is not None:
            inferred_col = _elements_from_masses(masses_arr)
        else:
            inferred_col = PreEncodedStringColumn(["X"], None)
    else:
        name_table, name_enc = _encode_string_column(raw_names, atom_count, default="X")
        names_col = PreEncodedStringColumn(name_table, name_enc)
        if (
            has_positive_masses
            and masses_arr is not None
            and all(n.isdigit() for n in name_table)
        ):
            inferred_col = _elements_from_masses(masses_arr)
        else:
            guesser = DefaultGuesser(None)
            has_single_ion = any(
                c.strip().upper() in _SINGLE_ATOM_ION_COMPS for c in comp_table
            )
            has_water_vs = any(
                n.strip().upper() in _WATER_VIRTUAL_SITE_NAMES for n in name_table
            ) and any(c.strip().upper() in _WATER_RESNAMES for c in comp_table)
            needs_context = (
                has_single_ion
                or has_water_vs
                or any(_comp_needs_element_context(c) for c in comp_table)
            )
            single_mask: Optional[np.ndarray] = (
                _single_atom_res_mask(atoms, resindices, is_full)
                if has_single_ion
                else None
            )
            uniform_single = single_mask is None or (
                bool(np.all(single_mask)) or not bool(np.any(single_mask))
            )
            if not needs_context or (comp_enc is None and uniform_single):
                ctx_comp = comp_table[0] if needs_context else ""
                is_single = (
                    bool(single_mask[0])
                    if (needs_context and single_mask is not None)
                    else False
                )
                guessed_per_name = [
                    _guess_element_from_name(
                        n, ctx_comp, guesser, is_single_atom=is_single
                    )
                    for n in name_table
                ]
                g_table = sorted(set(guessed_per_name))
                if len(g_table) == 1 or name_enc is None:
                    inferred_col = PreEncodedStringColumn(
                        [guessed_per_name[0]] if name_enc is None else g_table, None
                    )
                else:
                    gt_idx = {s: i for i, s in enumerate(g_table)}
                    g_dt = _uint_code_dtype(len(g_table))
                    lut = np.array(
                        [gt_idx[s] for s in guessed_per_name], dtype=_NP_DTYPES[g_dt]
                    )
                    name_codes = _encoded_codes_array(name_enc, atom_count)
                    inferred_col = PreEncodedStringColumn(
                        g_table, (g_dt, lut[name_codes])
                    )
            else:
                name_codes = _encoded_codes_array(name_enc, atom_count)
                comp_codes = _encoded_codes_array(comp_enc, atom_count)
                n_comp = len(comp_table)
                pair_keys = name_codes.astype(np.int64) * n_comp + comp_codes.astype(
                    np.int64
                )
                if single_mask is None:
                    uniq_pairs, pair_inv = np.unique(pair_keys, return_inverse=True)
                    guessed_pairs = [
                        _guess_element_from_name(
                            name_table[p // n_comp], comp_table[p % n_comp], guesser
                        )
                        for p in uniq_pairs.tolist()
                    ]
                else:
                    pair_keys = pair_keys * 2 + single_mask.astype(np.int64)
                    uniq_pairs, pair_inv = np.unique(pair_keys, return_inverse=True)
                    guessed_pairs = [
                        _guess_element_from_name(
                            name_table[(p // 2) // n_comp],
                            comp_table[(p // 2) % n_comp],
                            guesser,
                            is_single_atom=bool(p & 1),
                        )
                        for p in uniq_pairs.tolist()
                    ]
                g_table = sorted(set(guessed_pairs))
                if len(g_table) == 1:
                    inferred_col = PreEncodedStringColumn(g_table, None)
                else:
                    gt_idx = {s: i for i, s in enumerate(g_table)}
                    g_dt = _uint_code_dtype(len(g_table))
                    lut = np.array(
                        [gt_idx[s] for s in guessed_pairs], dtype=_NP_DTYPES[g_dt]
                    )
                    inferred_col = PreEncodedStringColumn(
                        g_table, (g_dt, lut[pair_inv])
                    )
        if zero_mass is not None:
            inferred_col = _apply_zero_mass_virtual_sites(
                inferred_col, zero_mass, atom_count
            )

    if elem_table is None or elem_codes is None:
        return names_col, inferred_col
    return names_col, _merge_explicit_and_inferred_elements(
        elem_table, elem_codes, empty_code, inferred_col, atom_count
    )


def _mda_chains(atoms: Any, top: Any, is_full: bool) -> Any:
    """Resolve chain IDs with segment-level fast encoding when possible."""
    from MDAnalysis.core.topologyattrs import SegmentAttr

    atom_count = len(atoms)
    raw_chains = _fast_mda_attr(atoms, top, "chainIDs", is_full)
    if raw_chains is not None:
        ch_table, ch_enc = _encode_string_column(raw_chains, atom_count, default="")
        if "" not in ch_table:
            return PreEncodedStringColumn(ch_table, ch_enc)
        all_empty_chains = ch_table == [""]
    else:
        ch_table, ch_enc = None, None
        all_empty_chains = True

    seg_table: Optional[list[str]] = None
    seg_enc: Any = None
    top_segids = getattr(top, "segids", None) if top is not None else None
    if isinstance(top_segids, SegmentAttr) and hasattr(top_segids, "values"):
        sv = top_segids.values
        if 0 < len(sv) < atom_count:
            raw_st, raw_se = _encode_string_column(sv, len(sv), default="")
            cleaned_st = ["" if s == "SYSTEM" else s for s in raw_st]
            if set(cleaned_st) == {""}:
                seg_table, seg_enc = [""], None
            elif raw_se is None:
                seg_table, seg_enc = [cleaned_st[0]], None
            else:
                seg_u = sorted(set(cleaned_st))
                if len(seg_u) == 1:
                    seg_table, seg_enc = seg_u, None
                else:
                    s_idx = {s: i for i, s in enumerate(seg_u)}
                    s_dt = _uint_code_dtype(len(seg_u))
                    s_lut = np.array(
                        [s_idx[s] for s in cleaned_st], dtype=_NP_DTYPES[s_dt]
                    )
                    rc = _encoded_codes_array(raw_se, len(sv))
                    seg_per_seg = s_lut[rc]
                    segindices = getattr(atoms, "segindices", None)
                    if segindices is not None and len(segindices) == atom_count:
                        remapped = _remap_present_codes(seg_u, seg_per_seg[segindices])
                        seg_table, seg_enc = remapped.table, remapped.encoded

    if seg_table is None:
        raw_segids = _fast_mda_attr(atoms, top, "segids", is_full)
        if raw_segids is not None:
            st, se = _encode_string_column(raw_segids, atom_count, default="")
            if "SYSTEM" in st:
                cleaned_st = ["" if s == "SYSTEM" else s for s in st]
                seg_u = sorted(set(cleaned_st))
                if len(seg_u) == 1:
                    seg_table, seg_enc = seg_u, None
                else:
                    s_idx = {s: i for i, s in enumerate(seg_u)}
                    s_dt = _uint_code_dtype(len(seg_u))
                    s_lut = np.array(
                        [s_idx[s] for s in cleaned_st], dtype=_NP_DTYPES[s_dt]
                    )
                    rc = _encoded_codes_array(se, atom_count)
                    seg_table, seg_enc = seg_u, (s_dt, s_lut[rc])
            else:
                seg_table, seg_enc = st, se

    if all_empty_chains:
        if seg_table is None or seg_table == [""]:
            return None
        return PreEncodedStringColumn(seg_table, seg_enc)

    assert ch_table is not None
    if seg_table is None or seg_table == [""]:
        return PreEncodedStringColumn(ch_table, ch_enc)

    ch_codes = _encoded_codes_array(ch_enc, atom_count)
    seg_codes = _encoded_codes_array(seg_enc, atom_count)
    merged_t = sorted(set(ch_table) | set(seg_table))
    mt_idx = {s: i for i, s in enumerate(merged_t)}
    dt = _uint_code_dtype(len(merged_t))
    ch_lut = np.array([mt_idx[s] for s in ch_table], dtype=_NP_DTYPES[dt])
    sg_lut = np.array([mt_idx[s] for s in seg_table], dtype=_NP_DTYPES[dt])
    empty_ch = ch_table.index("")
    merged_codes = np.where(ch_codes == empty_ch, sg_lut[seg_codes], ch_lut[ch_codes])
    remapped = _remap_present_codes(merged_t, merged_codes)
    return None if remapped.table == [""] else remapped


def _is_mol2_nonbond(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in _MOL2_NONBOND_ORDERS
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        return (
            value.decode("utf-8", errors="replace").strip().lower()
            in _MOL2_NONBOND_ORDERS
        )
    return False


def _mol2_nonbond_mask(raw_orders: Any) -> Optional[np.ndarray]:
    """Return a boolean keep mask excluding MOL2 'nc' and 'du' non-bond edges, or None."""
    if raw_orders is None or len(raw_orders) == 0:
        return None
    if isinstance(raw_orders, list):
        if raw_orders.count(None) == len(raw_orders):
            return None
        try:
            uniq: Optional[set[Any]] = set(raw_orders)
        except TypeError:
            uniq = None
        if uniq is not None:
            bad = {v for v in uniq if _is_mol2_nonbond(v)}
            if not bad:
                return None
            return np.fromiter(
                (v not in bad for v in raw_orders), dtype=bool, count=len(raw_orders)
            )
        mask = np.fromiter(
            (not _is_mol2_nonbond(v) for v in raw_orders),
            dtype=bool,
            count=len(raw_orders),
        )
        return None if bool(np.all(mask)) else mask

    arr = np.asarray(raw_orders)
    if arr.dtype.kind in ("i", "u", "f", "b"):
        return None
    if arr.dtype.kind in ("U", "S"):
        uniq_arr = np.unique(arr)
        bad_vals = [v for v in uniq_arr.tolist() if _is_mol2_nonbond(v)]
        if not bad_vals:
            return None
        return ~np.isin(arr, np.asarray(bad_vals, dtype=arr.dtype))
    if arr.dtype.kind == "O":
        return _mol2_nonbond_mask(arr.tolist())
    return None


def _pack_atomgroup_topology(
    ag: Any,
    atom_map: AtomIndexMap,
    *,
    include_guessed_bonds: bool,
    b_factors: Optional[np.ndarray],
) -> InlineFile:
    from MDAnalysis.core.topologyattrs import ResidueAttr

    atoms = ag.atoms
    atom_count = len(atoms)
    top = getattr(getattr(atoms, "universe", None), "_topology", None)
    is_full = atom_map.is_full

    resindices = _atom_values(atoms, "resindices")
    comp_col = _fast_mda_residue_str_col(
        atoms, top, "resnames", resindices, default="UNL"
    )
    if comp_col is not None and not isinstance(comp_col, PreEncodedStringColumn):
        comp_col = PreEncodedStringColumn(
            *_encode_string_column(comp_col, atom_count, default="UNL")
        )
    names_col, elements_col = _mda_names_and_elements(
        atoms, top, is_full, comp_col, resindices=resindices
    )
    chain_col = _mda_chains(atoms, top, is_full)
    ins_col = _fast_mda_residue_str_col(atoms, top, "icodes", resindices, default="")

    bonds = None
    bond_orders = None
    bonds_complete: Optional[bool] = None
    raw_bonds_attr = getattr(top, "bonds", None) if top is not None else None
    if (
        raw_bonds_attr is not None
        and hasattr(raw_bonds_attr, "values")
        and hasattr(raw_bonds_attr, "_guessed")
        and hasattr(raw_bonds_attr, "order")
    ):
        vals = raw_bonds_attr.values
        n_raw = len(vals)
        if n_raw > 0:
            if isinstance(vals, list):
                pairs = np.fromiter(
                    itertools.chain.from_iterable(vals),
                    dtype=np.int64,
                    count=n_raw * 2,
                ).reshape(-1, 2)
            else:
                pairs = np.asarray(vals, dtype=np.int64)
            mask: Optional[np.ndarray] = None
            if not include_guessed_bonds:
                guessed = raw_bonds_attr._guessed
                if isinstance(guessed, list):
                    if any(guessed):
                        mask = ~np.asarray(guessed, dtype=bool)
                elif guessed is not None:
                    g_arr = np.asarray(guessed, dtype=bool)
                    if bool(np.any(g_arr)):
                        mask = ~g_arr
            raw_orders = raw_bonds_attr.order
            if isinstance(raw_orders, list) and raw_orders.count(None) == len(
                raw_orders
            ):
                raw_orders = None
            nonbond_mask = _mol2_nonbond_mask(raw_orders)
            if nonbond_mask is not None:
                mask = nonbond_mask if mask is None else (mask & nonbond_mask)
            bonds, bond_orders = atom_map.remap_bonds(pairs, raw_orders, mask=mask)
    else:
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
            raw_orders = getattr(top_bonds, "_order", None)
            nonbond_mask = _mol2_nonbond_mask(raw_orders)
            if nonbond_mask is not None:
                mask = nonbond_mask if mask is None else (mask & nonbond_mask)
            bonds, bond_orders = atom_map.remap_bonds(pairs, raw_orders, mask=mask)

    if bonds is not None and len(bonds) > 0 and resindices is not None:
        res_arr = np.asarray(resindices)
        if res_arr.dtype.kind in ("i", "u"):
            res_min = int(res_arr.min())
            res_max = int(res_arr.max())
            n_res_hint = int(getattr(top, "n_residues", atom_count))
            if res_min >= 0 and res_max < max(atom_count, n_res_hint) + 4096:
                dense_res = res_arr
            else:
                _, dense_res = np.unique(res_arr, return_inverse=True)
        else:
            _, dense_res = np.unique(res_arr, return_inverse=True)
        counts = np.bincount(dense_res)
        ra = dense_res[bonds[:, 0]]
        rb = dense_res[bonds[:, 1]]
        has_intra = np.zeros(len(counts), dtype=bool)
        has_intra[ra[ra == rb]] = True
        if bool(np.any((counts >= 2) & ~has_intra)):
            bonds_complete = False

    top_resids = getattr(top, "resids", None) if top is not None else None
    if (
        isinstance(top_resids, ResidueAttr)
        and resindices is not None
        and hasattr(top_resids, "values")
    ):
        seq_ids = top_resids.values[resindices]
    else:
        seq_ids = _fast_mda_attr(atoms, top, "resids", is_full)

    return pack_topology(
        atom_count=atom_count,
        atom_names=names_col,
        comp_ids=comp_col,
        elements=elements_col,
        seq_ids=seq_ids,
        residue_indices=resindices,
        chain_ids=chain_col,
        alt_ids=_fast_mda_attr(atoms, top, "altLocs", is_full),
        ins_codes=ins_col,
        record_types=_fast_mda_attr(atoms, top, "record_types", is_full),
        occupancies=_fast_mda_attr(atoms, top, "occupancies", is_full),
        b_factors=(
            b_factors
            if b_factors is not None
            else _fast_mda_attr(atoms, top, "tempfactors", is_full)
        ),
        formal_charges=_fast_mda_attr(atoms, top, "formalcharges", is_full),
        bonds=bonds,
        bond_orders=bond_orders,
        bonds_complete=bonds_complete,
        _bonds_validated=True,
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
                try:
                    if hasattr(trajectory, "convert_units") and hasattr(
                        reader, "convert_units"
                    ):
                        reader.convert_units = trajectory.convert_units
                    traj_units = getattr(trajectory, "units", None)
                    if isinstance(traj_units, dict) and traj_units != getattr(
                        reader, "units", None
                    ):
                        reader.units = dict(traj_units)
                    traj_scales = getattr(trajectory, "scale_factors", None)
                    if isinstance(traj_scales, dict) and traj_scales != getattr(
                        reader, "scale_factors", None
                    ):
                        reader.scale_factors = dict(traj_scales)
                except Exception:
                    if callable(getattr(reader, "close", None)):
                        try:
                            reader.close()
                        except Exception:
                            pass
                    return None
                return reader
    except Exception:
        return None
    return None


def _step_or_seek(reader: Any, frame: int, previous: Optional[int]) -> Any:
    if (
        previous is not None
        and frame == previous + 1
        and type(reader).__name__ != "PDBReader"
        and getattr(reader, "frame", None) == previous
    ):
        try:
            ts = next(reader)
            if getattr(ts, "frame", frame) == frame:
                return ts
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
        self._last_isolated_frame: Optional[int] = None
        self._last_shared_frame: Optional[int] = None
        self._closed = False
        _open_readers.add(self)

    def _select_positions(self, positions: np.ndarray) -> np.ndarray:
        atom_slice = self._atom_map.slice
        if atom_slice is not None:
            return positions[atom_slice]
        idx = self._atom_map.indices
        return positions if idx is None else positions[idx]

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
        self._last_isolated_frame = None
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
        self._last_shared_frame = None
        self._ag = None
        self._trajectory = None

    def __del__(self) -> None:
        self._release_reader()

    def read_isolated_positions(self, frame: int) -> Optional[np.ndarray]:
        reader = self._ensure_reader()
        if reader is None:
            return None
        ts = _step_or_seek(reader, frame, self._last_isolated_frame)
        self._last_isolated_frame = frame
        return self._select_positions(ts.positions)

    def _read_shared(self, frame: int, *, previous: Optional[int] = None) -> np.ndarray:
        has_transforms = _has_transformations(self._trajectory)
        if has_transforms and self._ag.universe.trajectory is not self._trajectory:
            raise RuntimeError(
                "The Universe's trajectory was replaced after the view was created."
            )
        if type(self._trajectory).__name__ == "DCDReader":
            ts = self._trajectory[frame]
        else:
            effective_prev = self._last_shared_frame if previous is None else previous
            ts = _step_or_seek(self._trajectory, frame, effective_prev)
        self._last_shared_frame = frame
        if has_transforms:
            return np.asarray(self._ag.atoms.positions, dtype=np.float32).copy()
        selected = self._select_positions(ts.positions)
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
                and (
                    not getattr(reader, "convert_units", False)
                    or (
                        isinstance(getattr(reader, "units", None), dict)
                        and reader.units.get("length") == "Angstrom"
                    )
                )
            ):
                self._last_isolated_frame = None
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
                finally:
                    self._last_isolated_frame = None
            return self._iter_isolated(reader, frames)
        return self._iter_shared(frames)

    def _iter_isolated(self, reader: Any, frames: range) -> Any:
        previous = self._last_isolated_frame
        for frame in frames:
            ts = _step_or_seek(reader, frame, previous)
            self._last_isolated_frame = frame
            yield self._select_positions(ts.positions)
            previous = frame

    def _iter_shared(self, frames: range) -> Any:
        with self._lock:
            saved_frame = getattr(self._trajectory, "frame", None)
            frame_count = len(self._trajectory)
        previous: Optional[int] = None
        try:
            for frame in frames:
                with self._lock:
                    positions = self._read_shared(frame, previous=previous)
                yield positions
                previous = frame
        finally:
            with self._lock:
                self._last_shared_frame = None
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
        ArrayFrames(mem_xyz, atom_indices=atom_map.indices, atom_slice=atom_map.slice)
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
