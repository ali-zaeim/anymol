"""Scene state, color coercion, selection normalization, and Mol* option validation."""

from __future__ import annotations

import functools
import json
import math
import numbers
import operator
import pathlib
import re
import sys
from collections.abc import Collection, Sequence
from copy import deepcopy
from typing import Any, Literal, Optional, Union, get_args

from .types import (
    Background,
    CameraMode,
    CameraState,
    Color,
    ColorEntry,
    Interaction,
    Measurement,
    Representation,
    RepresentationType,
    SceneState,
    SelectionDict,
    TooltipEntry,
    Within,
)

_MAX_SAFE_INT = 2**53 - 1
_MISSING = object()

REPRESENTATIONS: dict[str, Any] = {"revision": 0, "keep_defaults": False, "items": []}
COLORS: dict[str, Any] = {"revision": 0, "items": [], "non_selected_color": None}
TOOLTIPS: dict[str, Any] = {"revision": 0, "items": []}
MEASUREMENTS: dict[str, Any] = {"revision": 0, "items": []}
INTERACTIONS: dict[str, Any] = {"revision": 0, "items": []}
FOCUS: dict[str, Any] = {"revision": 0, "seq": 0, "selections": "all"}
CAMERA: dict[str, Any] = {
    "revision": 0,
    "seq": 0,
    "snapshot": {},
    "duration_ms": 0.0,
}
VIEWPORT: dict[str, Any] = {"revision": 0, "settings": {}}

_CAMERA_MODES = get_args(CameraMode)
_VIEWPORT_KEYS = (
    "renderer",
    "postprocessing",
    "marking",
    "illumination",
    "multiSample",
    "camera",
    "sceneRadiusFactor",
    "dpoitIterations",
    "transparency",
)
_VIEWPORT_DICT_KEYS = frozenset(
    {"renderer", "postprocessing", "marking", "illumination", "multiSample", "camera"}
)
_VIEWPORT_CAMERA_KEYS = ("helper", "stereo")
_TRANSPARENCY_MODES = ("blended", "wboit", "dpoit")

_REPRESENTATION_TYPES = get_args(RepresentationType)
_BUILDER_OPTIONS = ("typeParams", "color", "colorParams", "size", "sizeParams")

_HEX_COLOR = re.compile(r"(?:#|0x)([0-9a-f]{6})|#([0-9a-f]{3})", re.IGNORECASE)
_RGB_COLOR = re.compile(
    r"rgb\(\s*([0-9]{1,3})\s*,\s*([0-9]{1,3})\s*,\s*([0-9]{1,3})\s*\)", re.IGNORECASE
)
_COLOR_FORMATS = (
    "an integer 0xRRGGBB, '#RRGGBB', '#RGB', 'rgb(r, g, b)' or a CSS color name"
)

_SELECTION_KEY_HINTS = {
    **dict.fromkeys(("chainid", "chain_id"), "chain"),
    **dict.fromkeys(("resi", "res_id", "resnum", "resseq"), "resid"),
    **dict.fromkeys(("res_range", "residue_range"), "resid_range"),
    **dict.fromkeys(("resn", "res_name"), "resname"),
    **dict.fromkeys(("name", "atom", "atomname"), "atom_name"),
    **dict.fromkeys(("index", "indices"), "atom_index"),
    "not": "exclude",
}
_CAMEL_BOUNDARY = re.compile(r"([A-Z])")

_SCHEMA_NAMES: dict[type, str] = {
    SelectionDict: "selection",
    Within: "within",
    ColorEntry: "color",
    TooltipEntry: "tooltip",
    Representation: "representation",
    Measurement: "measurement",
    Interaction: "interaction",
}

_MEASUREMENT_POINTS = {
    "label": 1,
    "distance": 2,
    "angle": 3,
    "dihedral": 4,
    "orientation": 1,
    "plane": 1,
}
_MEASUREMENT_PARAMS = {
    "label": ("labelParams", "visualParams", "selectionTags", "reprTags"),
    **dict.fromkeys(
        ("distance", "angle", "dihedral"),
        (
            "customText",
            "lineParams",
            "labelParams",
            "visualParams",
            "selectionTags",
            "reprTags",
        ),
    ),
    "orientation": ("visualParams",),
    "plane": ("visualParams",),
}
_MEASUREMENT_STYLE_KEYS = {
    "label": (("labelParams", "textColor"), ("labelParams", "textSize")),
    "distance": (("lineParams", "linesColor"), ("lineParams", "linesSize")),
    "angle": (("visualParams", "color"), ("lineParams", "linesSize")),
    "dihedral": (("visualParams", "color"), ("lineParams", "linesSize")),
    "orientation": (("visualParams", "color"), ("visualParams", "scaleFactor")),
    "plane": (("visualParams", "color"), ("visualParams", "scaleFactor")),
}


@functools.cache
def molstar_names() -> dict[str, Any]:
    path = pathlib.Path(__file__).with_name("_molstar_names.json")
    return json.loads(path.read_text(encoding="utf-8"))


@functools.cache
def _color_names() -> dict[str, int]:
    return {
        name: int(color[1:], 16) for name, color in molstar_names()["colors"].items()
    }


# ---------------------------------------------------------------------------
# Scalar and option validation
# ---------------------------------------------------------------------------


def strict_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"`{name}` must be a boolean.")
    return value


def strict_index(value: Any, message: str) -> int:
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        return operator.index(value)
    except TypeError:
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            raise ValueError(
                f"{message} Got float {value!r}; convert integral floats to int."
            ) from None
        raise ValueError(message) from None


def finite_number(
    value: Any, message: str, error: type[Exception] = ValueError
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
    ):
        raise error(message)
    return float(value)


def positive_number(value: Any, message: str) -> float:
    result = finite_number(value, message)
    if result <= 0:
        raise ValueError(message)
    return result


def non_negative_number(value: Any, message: str) -> float:
    result = finite_number(value, message)
    if result < 0:
        raise ValueError(message)
    return result


def validate_non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"`{name}` must be a non-empty string.")
    return value


def validate_opacity(value: Any) -> Optional[float]:
    if value is None:
        return None
    message = "`opacity` must be between 0 and 1."
    opacity = finite_number(value, message)
    if not 0 <= opacity <= 1:
        raise ValueError(message)
    return opacity


def clean_error_text(error: object) -> str:
    return str(error).encode("utf-8", errors="backslashreplace").decode("utf-8")


def check_options(
    options: Any,
    names: Collection[str],
    group: str,
    owner: str = "",
    *,
    allow_none: bool = True,
) -> None:
    if options is None:
        if allow_none:
            return
        raise TypeError(f"`{group}` must be a dictionary.")
    if not isinstance(options, dict):
        raise TypeError(f"`{group}` must be a dictionary.")
    unknown = sorted(options.keys() - set(names), key=str)
    if unknown:
        expected = f"expected one of {', '.join(names)}" if names else "it takes none"
        raise ValueError(f"Unknown `{group}` options {unknown!r}{owner}; {expected}.")


# ---------------------------------------------------------------------------
# Color coercion
# ---------------------------------------------------------------------------


def coerce_color(value: Color) -> int:
    if isinstance(value, bool) or not isinstance(value, (numbers.Integral, str)):
        raise TypeError(f"Colors must be {_COLOR_FORMATS}, not {value!r}.")
    if isinstance(value, numbers.Integral):
        iv = int(value)
        if not 0 <= iv <= 0xFFFFFF:
            raise ValueError(
                f"Color integers must be between 0x000000 and 0xFFFFFF, not {value!r}."
            )
        return iv
    text = value.strip()
    if match := _HEX_COLOR.fullmatch(text):
        digits, short = match.groups()
        return int(digits or "".join(digit * 2 for digit in short), 16)
    if (color := _color_names().get(text.lower())) is not None:
        return color
    if match := _RGB_COLOR.fullmatch(text):
        red, green, blue = (int(channel) for channel in match.groups())
        if max(red, green, blue) <= 255:
            return red << 16 | green << 8 | blue
    raise ValueError(f"Colors must be {_COLOR_FORMATS}, not {value!r}.")


def format_color(value: int) -> str:
    return f"#{int(value):06x}"


def format_background(
    value: Optional[int | Literal["transparent"]],
) -> Optional[str]:
    if value is None or value == "transparent":
        return value
    return format_color(value)


def coerce_background(
    value: Optional[Background],
) -> Optional[int | Literal["transparent"]]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "transparent":
        return "transparent"
    try:
        return coerce_color(value)
    except TypeError:
        raise TypeError(
            f"Background must be None, 'transparent', or {_COLOR_FORMATS}, not {value!r}."
        ) from None
    except ValueError:
        raise ValueError(
            f"Background must be None, 'transparent', or {_COLOR_FORMATS}, not {value!r}."
        ) from None


# ---------------------------------------------------------------------------
# Selection normalization
# ---------------------------------------------------------------------------


def _check_safe_int(value: int, key: str) -> int:
    if abs(value) > _MAX_SAFE_INT:
        raise ValueError(f"Selection `{key}` integer exceeds safe 53-bit range.")
    return value


def _is_int_ndarray(value: Any) -> bool:
    dtype = getattr(value, "dtype", None)
    if (
        dtype is None
        or getattr(value, "ndim", None) != 1
        or getattr(dtype, "kind", None) not in ("i", "u")
        or not callable(getattr(value, "tolist", None))
    ):
        return False
    np_mod = sys.modules.get("numpy")
    if np_mod is not None:
        if type(value) is np_mod.ndarray:
            return True
        ma_mod = getattr(np_mod, "ma", None)
        masked_cls = getattr(ma_mod, "MaskedArray", None)
        if masked_cls is not None and isinstance(value, masked_cls):
            return False
    return True


def _atom_indices(value: Any) -> Union[int, list[int]]:
    message = "Selection `atom_index` must be an integer or a sequence of integers."
    if type(value) is int:
        if 0 <= value <= _MAX_SAFE_INT:
            return value
        iv = _check_safe_int(value, "atom_index")
        if iv < 0:
            raise ValueError("Selection `atom_index` values must not be negative.")
        return iv
    if _is_int_ndarray(value):
        if len(value) == 0:
            return []
        if int(value.min()) >= 0 and int(value.max()) <= _MAX_SAFE_INT:
            return value.tolist()
    elif type(value) in (list, tuple):
        if not value:
            return []
        if (
            set(map(type, value)) == {int}
            and min(value) >= 0
            and max(value) <= _MAX_SAFE_INT
        ):
            return list(value)
    if isinstance(value, (str, bytes, bytearray, dict)):
        raise TypeError(message)
    single = isinstance(value, numbers.Integral)
    items = [value] if single else value
    try:
        indices = list(items)
    except TypeError:
        raise TypeError(message) from None
    result = []
    for index in indices:
        if isinstance(index, bool) or not isinstance(index, numbers.Integral):
            raise TypeError(message)
        iv = _check_safe_int(int(index), "atom_index")
        if iv < 0:
            raise ValueError("Selection `atom_index` values must not be negative.")
        result.append(iv)
    return result[0] if single else result


def _int_or_ints(value: Any, key: str) -> Union[int, list[int]]:
    message = f"Selection `{key}` must be an integer or a sequence of integers."
    if type(value) is int:
        return _check_safe_int(value, key)
    if _is_int_ndarray(value):
        if len(value) == 0:
            return []
        if -_MAX_SAFE_INT <= int(value.min()) and int(value.max()) <= _MAX_SAFE_INT:
            return value.tolist()
    elif type(value) in (list, tuple):
        if not value:
            return []
        if (
            set(map(type, value)) == {int}
            and -_MAX_SAFE_INT <= min(value)
            and max(value) <= _MAX_SAFE_INT
        ):
            return list(value)
    if isinstance(value, (str, bytes, bytearray, dict, bool)):
        raise TypeError(message)
    if isinstance(value, numbers.Integral):
        return _check_safe_int(int(value), key)
    try:
        items = list(value)
    except TypeError:
        raise TypeError(message) from None
    result = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise TypeError(message)
        result.append(_check_safe_int(int(item), key))
    return result


def _resid_range(value: Any) -> list[Optional[int]]:
    message = "Selection `resid_range` must be a (start, end) pair of integers or None."
    if isinstance(value, (str, bytes, bytearray, dict)):
        raise TypeError(message)
    try:
        items = list(value)
    except TypeError:
        raise TypeError(message) from None
    if len(items) != 2:
        raise ValueError(message)
    bounds: list[Optional[int]] = []
    for bound in items:
        if bound is None:
            bounds.append(None)
        elif isinstance(bound, bool) or not isinstance(bound, numbers.Integral):
            raise TypeError(message)
        else:
            bounds.append(_check_safe_int(int(bound), "resid_range"))
    if bounds[0] is None and bounds[1] is None:
        raise ValueError(
            "Selection `resid_range` must specify at least one of start or end."
        )
    if bounds[0] is not None and bounds[1] is not None and bounds[0] > bounds[1]:
        raise ValueError("Selection `resid_range` start must not exceed end.")
    return bounds


def _string_or_strings(value: Any, key: str) -> Union[str, list[str]]:
    message = f"Selection `{key}` must be a string or a sequence of strings."
    if isinstance(value, str):
        return str(value)
    if isinstance(value, (bytes, bytearray, dict)):
        raise TypeError(message)
    try:
        items = list(value)
    except TypeError:
        raise TypeError(message) from None
    for item in items:
        if not isinstance(item, str):
            raise TypeError(message)
    return [str(item) for item in items]


def dict_entries(
    data: Any, schema: type, required: Optional[Collection[str]] = None
) -> Union[list[Any], tuple[Any, ...]]:
    if required is None:
        required = getattr(schema, "__required_keys__", ())
    name = _SCHEMA_NAMES.get(schema, schema.__name__.lower())
    if isinstance(data, dict):
        entries: Union[list[Any], tuple[Any, ...]] = [data]
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray)):
        entries = data if isinstance(data, (list, tuple)) else list(data)
    else:
        raise TypeError(f"Expected a {name} dictionary or a list of them.")
    annotations = schema.__annotations__
    for entry in entries:
        if not isinstance(entry, dict):
            raise TypeError(
                f"Each {name} must be a dictionary, got {type(entry).__name__}."
            )
        unknown = entry.keys() - annotations.keys()
        if unknown:
            hints = [
                f"{_SELECTION_KEY_HINTS[key.lower()]!r} for {key!r}"
                for key in sorted(unknown, key=str)
                if schema is SelectionDict
                and isinstance(key, str)
                and key.lower() in _SELECTION_KEY_HINTS
            ]
            raise ValueError(
                f"Unknown {name} keys: {sorted(unknown, key=str)!r}"
                + (f"; use {', '.join(hints)}" if hints else "")
                + f". Expected keys: {', '.join(annotations)}."
            )
        missing = set(required) - entry.keys()
        if missing:
            raise ValueError(f"Missing {name} keys: {sorted(missing)!r}.")
    return entries


def _resolve_atom_object(item: Any, atoms: Any) -> Any:
    if isinstance(item, dict):
        return item
    if atoms is not None:
        indices = atoms(item)
        if indices is not None:
            return {"atom_index": indices}
    if _is_int_ndarray(item):
        return {"atom_index": item}
    return item


def normalize_selections(
    selection: Any, atoms: Any = None
) -> Union[Literal["all"], list[dict[str, Any]]]:
    if selection is None:
        raise TypeError('Selection cannot be None; use "all" to select all atoms.')
    if isinstance(selection, str):
        if selection == "all":
            return "all"
        raise TypeError('Expected a selection dictionary, "all", or a list of them.')

    is_seq = isinstance(selection, Sequence) and not isinstance(
        selection, (str, bytes, bytearray, dict)
    )
    if is_seq:
        raw_items = list(selection)
        if not raw_items:
            return []
        has_all = False
        items = []
        for item in raw_items:
            if item is None:
                raise TypeError(
                    'Selection cannot be None; use "all" to select all atoms.'
                )
            if isinstance(item, str):
                if item == "all":
                    has_all = True
                    continue
                raise TypeError(
                    "Each selection must be a dictionary or 'all', got str."
                )
            items.append(_resolve_atom_object(item, atoms))
        if not items and has_all:
            return "all"
        target: Any = items
    else:
        has_all = False
        target = _resolve_atom_object(selection, atoms)

    normalized = []
    for raw_entry in dict_entries(target, SelectionDict):
        entry = {key: value for key, value in raw_entry.items() if value is not None}
        if not entry:
            raise ValueError(
                'Selection dictionary cannot be empty; use "all" to select all atoms.'
            )
        for primary, alias in (
            ("chain", "auth_asym_id"),
            ("resid", "auth_seq_id"),
            ("resname", "label_comp_id"),
        ):
            if primary in entry and alias in entry:
                raise ValueError(f"Provide only one of `{primary}` or `{alias}`.")
        if "resid_range" in entry and (
            "start_auth_seq_id" in entry or "end_auth_seq_id" in entry
        ):
            raise ValueError(
                "Provide only one of `resid_range` or "
                "`start_auth_seq_id`/`end_auth_seq_id`."
            )
        canonical: dict[str, Any] = {}
        start_seq: Optional[int] = None
        end_seq: Optional[int] = None
        for key, value in entry.items():
            if key in {"chain", "auth_asym_id"}:
                canonical["chain"] = _string_or_strings(value, key)
            elif key in {"resid", "auth_seq_id"}:
                canonical["resid"] = _int_or_ints(value, key)
            elif key == "resid_range":
                canonical["resid_range"] = _resid_range(value)
            elif key in {"start_auth_seq_id", "end_auth_seq_id"}:
                if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                    raise TypeError(f"Selection `{key}` must be an integer.")
                bound = _check_safe_int(int(value), key)
                if key == "start_auth_seq_id":
                    start_seq = bound
                else:
                    end_seq = bound
            elif key in {"resname", "label_comp_id"}:
                canonical["resname"] = _string_or_strings(value, key)
            elif key == "atom_index":
                canonical[key] = _atom_indices(value)
            elif key == "within":
                canonical[key] = _within(value, atoms)
            elif key == "exclude":
                canonical[key] = normalize_selections(value, atoms)
            elif key in {"polymer_only", "whole_residues"}:
                if not isinstance(value, bool):
                    raise TypeError(f"Selection `{key}` must be a boolean.")
                canonical[key] = value
            elif key in {"vmd", "pymol", "jmol", "molscript"}:
                validate_non_empty_string(value, f"Selection {key}")
                canonical[key] = value
            else:
                canonical[key] = _string_or_strings(value, key)
        if start_seq is not None or end_seq is not None:
            if start_seq is not None and end_seq is not None and start_seq > end_seq:
                raise ValueError(
                    "Selection `start_auth_seq_id` must not exceed `end_auth_seq_id`."
                )
            canonical["resid_range"] = [start_seq, end_seq]
        normalized.append(canonical)
    return "all" if has_all else normalized


def _within(value: Any, atoms: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("Selection `within` must be a dictionary.")
    dict_entries(value, Within, {"distance", "selection"})
    distance = positive_number(
        value["distance"], "Selection `within` distance must be a positive number."
    )
    include_target = value.get("include_target")
    if include_target is not None:
        strict_bool(include_target, "within.include_target")
    normalized: dict[str, Any] = {
        "distance": distance,
        "selection": normalize_selections(value["selection"], atoms),
    }
    if include_target is False:
        normalized["include_target"] = False
    return normalized


# ---------------------------------------------------------------------------
# Scene builders: entries, representations, measurements, interactions
# ---------------------------------------------------------------------------


def revise(current: dict[str, Any], **fields: Any) -> dict[str, Any]:
    return {**current, **fields, "revision": current["revision"] + 1}


def tooltip_text(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("Tooltip `text` must be a string.")
    return value


def normalize_entries(
    data: Any, schema: type, value_key: str, coerce: Any, atoms: Any = None
) -> list[dict[str, Any]]:
    return [
        {
            "selection": normalize_selections(entry["selection"], atoms),
            value_key: coerce(entry[value_key]),
        }
        for entry in dict_entries(data, schema, {"selection", value_key})
    ]


def _theme(kind: str, name: Any, key: str) -> Optional[str]:
    names = molstar_names()
    themes = names["color_themes"] if kind == "color" else names["size_themes"]
    if name is not None and (not isinstance(name, str) or name not in themes):
        raise ValueError(
            f"Unknown {kind} theme {name!r} in {key}; expected one of "
            f"{', '.join(themes)}."
        )
    return name


def _check_builder_options(
    type: str, color: Any, color_theme: Any, params: dict[str, Any]
) -> None:
    names = molstar_names()
    check_options(params, _BUILDER_OPTIONS, "params")
    representation = names["representations"][type]
    color_theme = _theme("color", color_theme, "`color_theme`")
    params_color = _theme("color", params.get("color"), "`params`")
    size = _theme("size", params.get("size"), "`params`")
    if color is not None:
        color_theme = "uniform"
    effective_color = color_theme or params_color or representation["color_theme"]
    effective_size = size or representation["size_theme"]
    if "typeParams" in params:
        check_options(
            params["typeParams"],
            representation["params"],
            "typeParams",
            f" for {type}",
            allow_none=False,
        )
    if "colorParams" in params:
        check_options(
            params["colorParams"],
            names["color_themes"][effective_color],
            "colorParams",
            f" for the {effective_color} color theme",
            allow_none=False,
        )
    if "sizeParams" in params:
        check_options(
            params["sizeParams"],
            names["size_themes"][effective_size],
            "sizeParams",
            f" for the {effective_size} size theme",
            allow_none=False,
        )


def _validate_color_domain(value: Any) -> list[float]:
    message = (
        "`color_domain` must be a (min, max) pair of finite numbers with min <= max."
    )
    if isinstance(value, (str, bytes, dict)):
        raise TypeError(message)
    try:
        items = list(value)
    except TypeError:
        raise TypeError(message) from None
    if len(items) != 2:
        raise ValueError(message)
    low = finite_number(items[0], message)
    high = finite_number(items[1], message)
    if low > high:
        raise ValueError(message)
    return [low, high]


def representation_options(
    *,
    type: str,
    selection: Any,
    color: Any = None,
    color_theme: Any = None,
    carbon_color: Any = None,
    color_domain: Any = None,
    opacity: Any = None,
    params: Any = None,
    atoms: Any = None,
) -> dict[str, Any]:
    if type not in _REPRESENTATION_TYPES:
        raise ValueError(
            f"Unknown representation `type` {type!r}; expected one of "
            f"{', '.join(_REPRESENTATION_TYPES)}."
        )
    if color is not None and color_theme is not None:
        raise ValueError("Provide only one of `color` or `color_theme`.")
    if color is not None and carbon_color is not None:
        raise ValueError("Provide only one of `color` or `carbon_color`.")
    if color is not None and color_domain is not None:
        raise ValueError("Provide only one of `color` or `color_domain`.")
    opacity = validate_opacity(opacity)
    normalized_selection = normalize_selections(selection, atoms)
    if params is not None and not isinstance(params, dict):
        raise TypeError("`params` must be a dictionary.")
    merged_params = deepcopy(params) if params is not None else {}
    coerced_carbon = None if carbon_color is None else coerce_color(carbon_color)
    domain = None if color_domain is None else _validate_color_domain(color_domain)
    if (
        coerced_carbon is not None
        and color_theme is None
        and merged_params.get("color") is None
    ):
        color_theme = "element-symbol"
    _check_builder_options(type, color, color_theme, merged_params)
    names = molstar_names()
    effective_theme = (
        "uniform"
        if color is not None
        else (
            color_theme
            or merged_params.get("color")
            or names["representations"][type]["color_theme"]
        )
    )
    color_themes = names["color_themes"]
    if coerced_carbon is not None:
        if "carbonColor" not in color_themes[effective_theme]:
            raise ValueError(
                f"`carbon_color` requires a color theme with carbonColor, not {effective_theme!r}."
            )
        merged_params["colorParams"] = {
            **merged_params.get("colorParams", {}),
            "carbonColor": {"name": "uniform", "params": {"value": coerced_carbon}},
        }
    if domain is not None:
        if "domain" not in color_themes[effective_theme]:
            raise ValueError(
                f"`color_domain` is not supported by the {effective_theme!r} color theme."
            )
        merged_params["colorParams"] = {
            **merged_params.get("colorParams", {}),
            "domain": domain,
        }
    return {
        "type": type,
        "selection": normalized_selection,
        "color": None if color is None else coerce_color(color),
        "color_theme": color_theme,
        "opacity": opacity,
        "params": merged_params,
    }


def measurement_item(
    *,
    type: str,
    selection: Any = _MISSING,
    text: Any = None,
    color: Any = None,
    size: Any = None,
    opacity: Any = None,
    params: Any = None,
    atoms: Any = None,
) -> dict[str, Any]:
    if type not in _MEASUREMENT_POINTS:
        raise ValueError(
            f"Unknown measurement `type` {type!r}; expected one of "
            f"{', '.join(_MEASUREMENT_POINTS)}."
        )
    count = _MEASUREMENT_POINTS[type]
    if count == 1:
        if selection is _MISSING:
            raise ValueError(f"A {type} measurement takes `selection`.")
        point_selections = [selection]
    elif (
        selection is _MISSING
        or isinstance(selection, (str, bytes, bytearray, dict))
        or not isinstance(selection, Sequence)
        or len(selection) != count
    ):
        raise ValueError(
            f"A {type} measurement takes `selection` as a list of {count} "
            "selections, one per point."
        )
    else:
        point_selections = list(selection)
    if text is not None:
        if not isinstance(text, str):
            raise TypeError("Measurement `text` must be a string.")
        if type in {"orientation", "plane"}:
            raise ValueError(f"A {type} measurement takes no `text`.")
    if size is not None:
        size = positive_number(size, "`size` must be a positive number.")
    opacity = validate_opacity(opacity)

    owner = f" for {type} measurements"
    check_options(params, _MEASUREMENT_PARAMS[type], "params", owner)
    measurement_options = molstar_names()["measurements"]
    if params is not None:
        if "customText" in params and params["customText"] is not None:
            if not isinstance(params["customText"], str):
                raise TypeError("Measurement `customText` must be a string.")
        for group in ("lineParams", "labelParams", "visualParams"):
            if group in params:
                check_options(
                    params[group],
                    measurement_options[type],
                    group,
                    owner,
                    allow_none=False,
                )
    options = deepcopy(params) if params is not None else {}

    def set_option(group: str, key: str, value: Any) -> None:
        if value is not None:
            options[group] = {**options.get(group, {}), key: value}

    if text is not None:
        options["customText"] = text
        set_option("labelParams", "customText", text)
    color_option, size_option = _MEASUREMENT_STYLE_KEYS[type]
    if color is not None:
        set_option(*color_option, coerce_color(color))
    set_option(*size_option, size)
    set_option("visualParams", "alpha", opacity)
    return {
        "type": type,
        "selections": [
            normalize_selections(point, atoms) for point in point_selections
        ],
        "params": options,
    }


def _camel_to_snake(name: str) -> str:
    return _CAMEL_BOUNDARY.sub(r"_\1", name).lower()


@functools.cache
def _interaction_criteria_tables() -> tuple[
    dict[str, dict[str, tuple[str, Any]]], dict[str, dict[str, str]]
]:
    snake_to_wire: dict[str, dict[str, tuple[str, Any]]] = {}
    wire_to_snake: dict[str, dict[str, str]] = {}
    for kind, defaults in molstar_names()["interaction_criteria"].items():
        s2w: dict[str, tuple[str, Any]] = {}
        w2s: dict[str, str] = {}
        for wire_name, default in defaults.items():
            snake_name = _camel_to_snake(wire_name)
            s2w[snake_name] = (wire_name, default)
            w2s[wire_name] = snake_name
        snake_to_wire[kind] = s2w
        wire_to_snake[kind] = w2s
    return snake_to_wire, wire_to_snake


def _interaction_criteria(kind: Any, criteria: Any) -> dict[str, Any]:
    snake_to_wire, _ = _interaction_criteria_tables()
    if not isinstance(kind, str) or kind not in snake_to_wire:
        raise ValueError(
            f"Unknown interaction kind {kind!r}; expected one of "
            f"{', '.join(snake_to_wire)}."
        )
    if not isinstance(criteria, dict):
        raise TypeError(f"The {kind} criteria must be a dictionary.")
    defaults = snake_to_wire[kind]
    checked: dict[str, Any] = {}
    for name, value in criteria.items():
        if not isinstance(name, str) or name not in defaults:
            raise ValueError(
                f"Unknown {kind} criterion {name!r}; expected one of "
                f"{', '.join(defaults)}."
            )
        wire_name, default = defaults[name]
        if isinstance(default, bool):
            if not isinstance(value, bool):
                raise TypeError(f"The {kind} criterion {name!r} must be a bool.")
            checked[wire_name] = value
        else:
            message = (
                f"The {kind} criterion {name!r} must be a non-negative finite number."
            )
            number = finite_number(value, message, TypeError)
            if number < 0:
                raise ValueError(message)
            checked[wire_name] = number
    return checked


def interaction_item(
    *, selection: Any, partner: Any = "all", kinds: Any = None, atoms: Any = None
) -> dict[str, Any]:
    if kinds is not None:
        if isinstance(kinds, Sequence) and not isinstance(
            kinds, (str, bytes, bytearray, dict)
        ):
            normalized_kinds: dict[str, dict[str, Any]] = {}
            for kind in kinds:
                normalized_kinds[kind] = _interaction_criteria(kind, {})
            kinds = normalized_kinds
        elif isinstance(kinds, dict):
            kinds = {
                kind: _interaction_criteria(kind, criteria)
                for kind, criteria in kinds.items()
            }
        else:
            raise TypeError(
                "`kinds` must be a list of interaction kinds or a dict of their criteria."
            )
    return {
        "selection": normalize_selections(selection, atoms),
        "partner": normalize_selections(partner, atoms),
        "kinds": kinds,
    }


# ---------------------------------------------------------------------------
# Camera, viewport, and scene serialization
# ---------------------------------------------------------------------------


def _vec3(value: Any, key: str) -> list[float]:
    message = f"Camera `{key}` must be a 3-element sequence of finite numbers."
    if isinstance(value, (str, bytes, bytearray, dict)):
        raise TypeError(message)
    try:
        items = list(value)
    except TypeError:
        raise TypeError(message) from None
    if len(items) != 3:
        raise ValueError(message)
    return [finite_number(item, message) for item in items]


def normalize_camera(camera: Any, *, allow_empty: bool = False) -> dict[str, Any]:
    if not isinstance(camera, dict):
        raise TypeError("Expected a camera dictionary.")
    annotations = CameraState.__annotations__
    unknown = camera.keys() - annotations.keys()
    if unknown:
        raise ValueError(
            f"Unknown camera keys: {sorted(unknown, key=str)!r}. "
            f"Expected keys: {', '.join(annotations)}."
        )
    normalized: dict[str, Any] = {}
    for key, value in camera.items():
        if value is None:
            continue
        if key == "mode":
            if not isinstance(value, str) or value not in _CAMERA_MODES:
                raise ValueError(
                    f"Camera `mode` must be one of {', '.join(_CAMERA_MODES)}, not {value!r}."
                )
            normalized[key] = value
        elif key in {"position", "target", "up"}:
            vec = _vec3(value, key)
            if key == "up" and vec[0] == 0.0 and vec[1] == 0.0 and vec[2] == 0.0:
                raise ValueError("Camera `up` vector must be non-zero.")
            normalized[key] = vec
        elif key == "fov":
            fov = finite_number(
                value, "Camera `fov` must be a finite number between 0 and 180 degrees."
            )
            if not (0.0 < fov < 180.0):
                raise ValueError(
                    "Camera `fov` must be a finite number between 0 and 180 degrees."
                )
            normalized[key] = fov
        elif key == "radius":
            normalized[key] = positive_number(
                value, "Camera `radius` must be a positive finite number."
            )
        elif key == "fog":
            fog = finite_number(
                value, "Camera `fog` must be a finite number between 0 and 100."
            )
            if not (0.0 <= fog <= 100.0):
                raise ValueError(
                    "Camera `fog` must be a finite number between 0 and 100."
                )
            normalized[key] = fog
        elif key == "clip_far":
            normalized[key] = strict_bool(value, "clip_far")
        elif key in {"min_near", "min_far"}:
            normalized[key] = non_negative_number(
                value, f"Camera `{key}` must be a non-negative finite number."
            )
    if (
        "position" in normalized
        and "target" in normalized
        and normalized["position"] == normalized["target"]
    ):
        raise ValueError("Camera `position` and `target` must be distinct.")
    if not normalized and not allow_empty:
        raise ValueError("Camera dictionary cannot be empty.")
    return normalized


def _sanitize_json(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"`{path}` must contain only finite numbers.")
        return number
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"`{path}` keys must be strings, got {type(key).__name__}."
                )
            result[key] = _sanitize_json(item, f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if hasattr(value, "tolist") and callable(value.tolist):
        return _sanitize_json(value.tolist(), path)
    raise TypeError(f"`{path}` must be JSON-serializable, got {type(value).__name__}.")


def normalize_viewport(viewport: Any) -> dict[str, Any]:
    check_options(viewport, _VIEWPORT_KEYS, "viewport", allow_none=False)
    normalized: dict[str, Any] = {}
    for key, value in viewport.items():
        if value is None:
            continue
        if key in _VIEWPORT_DICT_KEYS:
            if not isinstance(value, dict):
                raise TypeError(f"`viewport[{key!r}]` must be a dictionary.")
            if key == "renderer" and "backgroundColor" in value:
                raise ValueError(
                    "Set viewport background via top-level `background` instead of "
                    '`viewport["renderer"]["backgroundColor"]`.'
                )
            if key == "camera":
                check_options(
                    value,
                    _VIEWPORT_CAMERA_KEYS,
                    "viewport.camera",
                    allow_none=False,
                )
            normalized[key] = _sanitize_json(value, f"viewport.{key}")
        elif key == "sceneRadiusFactor":
            normalized[key] = positive_number(
                value,
                '`viewport["sceneRadiusFactor"]` must be a positive finite number.',
            )
        elif key == "dpoitIterations":
            count = strict_index(
                value, '`viewport["dpoitIterations"]` must be a positive integer.'
            )
            if count < 1:
                raise ValueError(
                    '`viewport["dpoitIterations"]` must be a positive integer.'
                )
            normalized[key] = count
        elif key == "transparency":
            if not isinstance(value, str) or value not in _TRANSPARENCY_MODES:
                raise ValueError(
                    f'`viewport["transparency"]` must be one of {", ".join(_TRANSPARENCY_MODES)}, '
                    f"not {value!r}."
                )
            normalized[key] = value
    return normalized


def validate_scene_dict(scene: Any) -> dict[str, Any]:
    if not isinstance(scene, dict):
        raise TypeError("Expected a scene dictionary.")
    annotations = SceneState.__annotations__
    unknown = scene.keys() - annotations.keys()
    if unknown:
        raise ValueError(
            f"Unknown scene keys: {sorted(unknown, key=str)!r}. "
            f"Expected keys: {', '.join(annotations)}."
        )
    return scene


def export_representations(
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    keep_defaults = (not state["revision"]) or bool(state["keep_defaults"])
    items: list[dict[str, Any]] = []
    for item in state["items"]:
        entry: dict[str, Any] = {
            "selection": deepcopy(item["selection"]),
            "type": item["type"],
        }
        if item["color"] is not None:
            entry["color"] = format_color(item["color"])
        if item["color_theme"] is not None:
            entry["color_theme"] = item["color_theme"]
        if item["opacity"] is not None:
            entry["opacity"] = item["opacity"]
        if item["params"]:
            entry["params"] = deepcopy(item["params"])
        items.append(entry)
    return items, keep_defaults


def export_colors(
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], Optional[str]]:
    items = [
        {
            "selection": deepcopy(entry["selection"]),
            "color": format_color(entry["color"]),
        }
        for entry in state["items"]
    ]
    non_selected = (
        None
        if state["non_selected_color"] is None
        else format_color(state["non_selected_color"])
    )
    return items, non_selected


def export_measurements(state: dict[str, Any]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for item in state["items"]:
        entry: dict[str, Any] = {"type": item["type"]}
        if _MEASUREMENT_POINTS[item["type"]] == 1:
            entry["selection"] = deepcopy(item["selections"][0])
        else:
            entry["selection"] = deepcopy(item["selections"])
        params = deepcopy(item["params"])
        text = params.pop("customText", None)
        if text is not None:
            entry["text"] = text
            label_params = params.get("labelParams")
            if (
                isinstance(label_params, dict)
                and label_params.get("customText") == text
            ):
                label_params.pop("customText")
                if not label_params:
                    params.pop("labelParams")
        if params:
            entry["params"] = params
        items.append(entry)
    return items


def export_interactions(state: dict[str, Any]) -> list[dict[str, Any]]:
    _, wire_to_snake = _interaction_criteria_tables()
    items: list[dict[str, Any]] = []
    for item in state["items"]:
        entry: dict[str, Any] = {
            "selection": deepcopy(item["selection"]),
            "partner": deepcopy(item["partner"]),
        }
        if item["kinds"] is not None:
            entry["kinds"] = {
                kind: {
                    wire_to_snake.get(kind, {}).get(key, key): value
                    for key, value in criteria.items()
                }
                for kind, criteria in item["kinds"].items()
            }
        items.append(entry)
    return items
