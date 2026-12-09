"""Public type aliases and TypedDicts for scenes, selections, and interactions."""

from collections.abc import Iterable, Sequence
from typing import (
    Any,
    Literal,
    NotRequired,
    Optional,
    Protocol,
    Required,
    SupportsIndex,
    TypedDict,
    Union,
)

type Color = int | str
"""Color value: `0xRRGGBB` int, `"#RRGGBB"`, `"0xRRGGBB"`, `"#RGB"`, `"rgb(r, g, b)"`, or a CSS/Mol* color name."""

type Background = Color | Literal["transparent"]
"""Viewport background: any `Color` or `"transparent"` (pass `None` for Mol*'s `#fcfbf9` default)."""

CameraMode = Literal["perspective", "orthographic"]
"""Camera projection mode."""

RepresentationType = Literal[
    "cartoon",
    "backbone",
    "ball-and-stick",
    "blob-surface",
    "carbohydrate",
    "ellipsoid",
    "gaussian-surface",
    "gaussian-volume",
    "label",
    "line",
    "molecular-surface",
    "orientation",
    "plane",
    "point",
    "putty",
    "spacefill",
    "polyhedron",
]
"""Supported Mol* structure representation names for `MolView.set_representations`."""

MeasurementType = Literal[
    "label", "distance", "angle", "dihedral", "orientation", "plane"
]
"""Supported geometric measurement types for `MolView.set_measurements`."""

InteractionKind = Literal[
    "hydrogen-bonds",
    "weak-hydrogen-bonds",
    "ionic",
    "pi-stacking",
    "cation-pi",
    "halogen-bonds",
    "hydrophobic",
    "metal-coordination",
]
"""Supported non-covalent interaction kinds for `MolView.set_interactions`."""


class _HasAtoms(Protocol):
    @property
    def atoms(self) -> Any: ...


class _HasIndex(Protocol):
    @property
    def index(self) -> Any: ...


class _IntArray1D(Protocol):
    @property
    def ndim(self) -> int: ...

    @property
    def dtype(self) -> Any: ...

    def tolist(self) -> Any: ...


type _AtomObject = _HasAtoms | _HasIndex | _IntArray1D
type _SelectionItem = Literal["all"] | SelectionDict | _AtomObject
type Selection = _SelectionItem | Sequence[_SelectionItem]
"""Atom selection: `"all"`, a `SelectionDict`, a sequence (union) of selections, a 1D integer NumPy array, or an MDAnalysis / MDTraj topology object."""


class Within(TypedDict):
    """Match atoms within `distance` Å of `selection` (without periodic images)."""

    distance: float
    """Cutoff distance in Ångströms (must be positive)."""
    selection: Selection
    """Reference target selection."""
    include_target: NotRequired[Optional[bool]]
    """Whether to include the reference `selection` atoms (defaults to `True`)."""


class SelectionDict(TypedDict, total=False):
    """Atom-matching predicates; an atom matches when it satisfies every set field."""

    chain: Optional[Union[str, Iterable[str]]]
    """Chain / segment identifier(s) (MVS alias: `auth_asym_id`)."""
    resid: Optional[Union[SupportsIndex, Iterable[SupportsIndex]]]
    """Residue sequence number(s) (MVS alias: `auth_seq_id`)."""
    resid_range: Optional[Sequence[Optional[SupportsIndex]]]
    """Inclusive residue number range `(start, end)`; either bound may be `None` for open-ended ranges (MVS aliases: `start_auth_seq_id`, `end_auth_seq_id`)."""
    resname: Optional[Union[str, Iterable[str]]]
    """Residue / ligand component name(s), e.g. `"NEC"` (MVS alias: `label_comp_id`)."""
    atom_name: Optional[Union[str, Iterable[str]]]
    """Atom name(s), e.g. `"CA"` or `["OD1", "OD2"]`."""
    atom_index: Optional[Union[SupportsIndex, Iterable[SupportsIndex]]]
    """Zero-based atom index(es) in the displayed model."""
    polymer_only: Optional[bool]
    """Restrict to protein and nucleic-acid polymer chains."""
    within: Optional[Within]
    """Spatial neighborhood predicate (`{"distance", "selection", "include_target"}`)."""
    whole_residues: Optional[bool]
    """Expand matched atoms to complete residues."""
    exclude: Optional[Selection]
    """Subtract atoms matched by another selection."""
    vmd: Optional[str]
    """VMD selection query string, compiled in the browser by Mol*."""
    pymol: Optional[str]
    """PyMOL selection query string, compiled in the browser by Mol*."""
    jmol: Optional[str]
    """Jmol selection query string, compiled in the browser by Mol*."""
    molscript: Optional[str]
    """MolScript selection query string, compiled in the browser by Mol*."""
    # MolViewSpec (mmCIF) aliases
    auth_asym_id: Optional[Union[str, Iterable[str]]]
    """MolViewSpec alias for `chain`."""
    auth_seq_id: Optional[Union[SupportsIndex, Iterable[SupportsIndex]]]
    """MolViewSpec alias for `resid`."""
    start_auth_seq_id: Optional[SupportsIndex]
    """MolViewSpec alias for the start of `resid_range`."""
    end_auth_seq_id: Optional[SupportsIndex]
    """MolViewSpec alias for the end of `resid_range`."""
    label_comp_id: Optional[Union[str, Iterable[str]]]
    """MolViewSpec alias for `resname`."""


class ColorEntry(TypedDict):
    """Selection-to-color mapping for `MolView.set_colors`."""

    selection: Selection
    """Atoms to overpaint."""
    color: Color
    """Color applied to the matched atoms."""


class TooltipEntry(TypedDict):
    """Hover label for `MolView.set_tooltips`."""

    selection: Selection
    """Atoms that display the hover tooltip."""
    text: str
    """Tooltip text shown on hover."""


class Representation(TypedDict, total=False):
    """Representation specification for `MolView.set_representations`."""

    selection: Required[Selection]
    """Atoms included in this representation."""
    type: Required[RepresentationType]
    """Mol* representation type name (e.g. `"cartoon"`, `"ball-and-stick"`)."""
    color: Optional[Color]
    """Uniform color (mutually exclusive with `color_theme`, `carbon_color`, `color_domain`)."""
    color_theme: Optional[str]
    """Mol* color theme name (e.g. `"chain-id"`, `"element-symbol"`, `"uncertainty"`)."""
    carbon_color: Optional[Color]
    """Custom carbon color for themes supporting `carbonColor` (defaults `color_theme` to `"element-symbol"`)."""
    color_domain: Optional[Sequence[float]]
    """`(min, max)` finite float pair for continuous color themes such as `"uncertainty"`."""
    opacity: Optional[float]
    """Representation opacity in `[0, 1]`."""
    params: Optional[dict[str, Any]]
    """Validated Mol* builder options (`typeParams`, `color`, `colorParams`, `size`, `sizeParams`)."""


class Measurement(TypedDict, total=False):
    """Measurement specification for `MolView.set_measurements`."""

    type: Required[MeasurementType]
    """Measurement kind (`"label"`, `"distance"`, `"angle"`, `"dihedral"`, `"orientation"`, `"plane"`)."""
    selection: Required[Union[Selection, Sequence[Selection]]]
    """Single selection for `"label"`/`"orientation"`/`"plane"`, or 2/3/4 selections for `"distance"`/`"angle"`/`"dihedral"`."""
    text: Optional[str]
    """Custom label text (not valid for `"orientation"` or `"plane"`)."""
    color: Optional[Color]
    """Measurement line, label, or shape color."""
    size: Optional[float]
    """Positive line width, text size, or scale factor."""
    opacity: Optional[float]
    """Measurement opacity in `[0, 1]`."""
    params: Optional[dict[str, Any]]
    """Additional validated Mol* measurement options (`customText`, `lineParams`, `labelParams`, `visualParams`, `selectionTags`, `reprTags`)."""


class HydrogenBondCriteria(TypedDict, total=False):
    """Criteria overrides for `"hydrogen-bonds"`."""

    distance_max: float
    """Maximum donor–acceptor distance in Å (default `3.5`)."""
    sulfur_distance_max: float
    """Maximum sulfur donor–acceptor distance in Å (default `4.1`)."""
    acc_angle_dev_max: float
    """Maximum acceptor angle deviation in degrees (default `45`)."""
    don_angle_dev_max: float
    """Maximum donor angle deviation in degrees (default `45`)."""
    acc_out_of_plane_angle_max: float
    """Maximum acceptor out-of-plane angle in degrees (default `90`)."""
    don_out_of_plane_angle_max: float
    """Maximum donor out-of-plane angle in degrees (default `45`)."""
    backbone: bool
    """Include backbone hydrogen bonds (default `True`)."""
    water: bool
    """Include water-mediated hydrogen bonds (default `False`)."""
    ignore_hydrogens: bool
    """Ignore explicit hydrogens when testing geometry (default `False`)."""


class WeakHydrogenBondCriteria(TypedDict, total=False):
    """Criteria overrides for `"weak-hydrogen-bonds"`."""

    distance_max: float
    """Maximum donor–acceptor distance in Å (default `3.5`)."""
    acc_angle_dev_max: float
    """Maximum acceptor angle deviation in degrees (default `45`)."""
    don_angle_dev_max: float
    """Maximum donor angle deviation in degrees (default `45`)."""
    acc_out_of_plane_angle_max: float
    """Maximum acceptor out-of-plane angle in degrees (default `90`)."""
    don_out_of_plane_angle_max: float
    """Maximum donor out-of-plane angle in degrees (default `45`)."""
    backbone: bool
    """Include backbone weak hydrogen bonds (default `True`)."""
    ignore_hydrogens: bool
    """Ignore explicit hydrogens when testing geometry (default `False`)."""


class PiStackingCriteria(TypedDict, total=False):
    """Criteria overrides for `"pi-stacking"`."""

    distance_max: float
    """Maximum ring-centroid distance in Å (default `5.5`)."""
    offset_max: float
    """Maximum lateral ring offset in Å (default `2.0`)."""
    angle_dev_max: float
    """Maximum plane-angle deviation in degrees (default `30`)."""


class CationPiCriteria(TypedDict, total=False):
    """Criteria overrides for `"cation-pi"`."""

    distance_max: float
    """Maximum cation–ring distance in Å (default `6.0`)."""
    offset_max: float
    """Maximum lateral offset in Å (default `2.0`)."""


class HalogenBondCriteria(TypedDict, total=False):
    """Criteria overrides for `"halogen-bonds"`."""

    distance_max: float
    """Maximum halogen–acceptor distance in Å (default `4.0`)."""
    angle_max: float
    """Maximum angle deviation in degrees (default `30`)."""


class DistanceCriteria(TypedDict, total=False):
    """Criteria overrides for `"ionic"`, `"hydrophobic"`, and `"metal-coordination"`."""

    distance_max: float
    """Maximum contact distance in Å (`5.0` ionic, `4.0` hydrophobic, `3.0` metal-coordination)."""


InteractionKinds = TypedDict(
    "InteractionKinds",
    {
        "hydrogen-bonds": HydrogenBondCriteria,
        "weak-hydrogen-bonds": WeakHydrogenBondCriteria,
        "ionic": DistanceCriteria,
        "pi-stacking": PiStackingCriteria,
        "cation-pi": CationPiCriteria,
        "halogen-bonds": HalogenBondCriteria,
        "hydrophobic": DistanceCriteria,
        "metal-coordination": DistanceCriteria,
    },
    total=False,
)
"""Mapping from `InteractionKind` names to geometric criteria override dicts."""


class Interaction(TypedDict, total=False):
    """Non-covalent contact specification for `MolView.set_interactions`."""

    selection: Required[Selection]
    """Primary atoms whose contacts are computed."""
    partner: Selection
    """Partner atoms to test contacts against (defaults to `"all"`)."""
    kinds: Optional[Union[Sequence[InteractionKind], InteractionKinds]]
    """Sequence of interaction kind names or dict mapping kind names to cutoff overrides."""


class CameraState(TypedDict, total=False):
    """Camera pose, projection, fog, and clipping state."""

    mode: CameraMode
    """Projection mode (`"perspective"` or `"orthographic"`)."""
    position: Sequence[float]
    """Camera world-space `[x, y, z]` coordinates."""
    target: Sequence[float]
    """Camera look-at `[x, y, z]` target coordinates."""
    up: Sequence[float]
    """Non-zero camera up vector `[x, y, z]`."""
    fov: float
    """Vertical field of view in degrees (strictly between 0 and 180)."""
    radius: float
    """Bounding sphere radius in Ångströms (must be positive)."""
    fog: float
    """Depth fog percentage in `[0, 100]`."""
    clip_far: bool
    """Whether far-plane clipping is enabled."""
    min_near: float
    """Minimum near clipping distance (non-negative)."""
    min_far: float
    """Minimum far clipping distance (non-negative)."""


class SceneState(TypedDict, total=False):
    """JSON-serializable snapshot of a `MolView` scene, camera, and viewport."""

    camera: CameraState
    """Camera pose, projection, fog, and clipping state."""
    background: Optional[Background]
    """Viewport background color, `"transparent"`, or `None`."""
    representations: Sequence[Representation]
    """Active custom representations."""
    keep_defaults: bool
    """Whether Mol*'s default representations are kept."""
    colors: Sequence[ColorEntry]
    """Active color overpaint entries."""
    non_selected_color: Optional[Color]
    """Fallback overpaint color for unselected atoms."""
    tooltips: Sequence[TooltipEntry]
    """Active hover tooltips."""
    measurements: Sequence[Measurement]
    """Active geometric measurements."""
    interactions: Sequence[Interaction]
    """Active non-covalent interaction specifications."""
    viewport: dict[str, Any]
    """Non-default Mol* viewport settings (`renderer`, `postprocessing`, `marking`, `illumination`, `multiSample`, `camera`, `sceneRadiusFactor`, `dpoitIterations`, `transparency`)."""
    frame: int
    """Zero-based viewer frame index (for trajectory views)."""


__all__ = [
    "Background",
    "CameraMode",
    "CameraState",
    "CationPiCriteria",
    "Color",
    "ColorEntry",
    "DistanceCriteria",
    "HalogenBondCriteria",
    "HydrogenBondCriteria",
    "Interaction",
    "InteractionKind",
    "InteractionKinds",
    "Measurement",
    "MeasurementType",
    "PiStackingCriteria",
    "Representation",
    "RepresentationType",
    "SceneState",
    "Selection",
    "SelectionDict",
    "TooltipEntry",
    "WeakHydrogenBondCriteria",
    "Within",
]
