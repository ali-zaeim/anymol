"""Mol* AnyWidget viewer for molecular structures and trajectories."""

from __future__ import annotations

import os
import pathlib
import sys
import threading
import weakref
from collections.abc import Sequence
from copy import deepcopy
from datetime import datetime, timezone
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Literal,
    Optional,
    Self,
    SupportsIndex,
    cast,
)

import anywidget
import traitlets

from . import _bundle, _scene, _sources
from ._scene import (
    clean_error_text,
    coerce_background,
    coerce_color,
    dict_entries,
    export_colors,
    export_interactions,
    export_measurements,
    export_representations,
    format_background,
    interaction_item,
    measurement_item,
    non_negative_number,
    normalize_camera,
    normalize_entries,
    normalize_selections,
    normalize_viewport,
    positive_number,
    representation_options,
    revise,
    strict_bool,
    strict_index,
    tooltip_text,
    validate_non_empty_string,
    validate_scene_dict,
)
from ._sources import InlineFile
from .types import (
    Background,
    CameraState,
    Color,
    ColorEntry,
    Interaction,
    Measurement,
    Representation,
    SceneState,
    Selection,
    TooltipEntry,
)

if TYPE_CHECKING:
    import numpy as np

    from ._streamers import LocalTrajectoryStreamer
    from ._trajectory import CoordinateStream

_EMPTY_SOURCE: dict[str, Any] = {"kind": "empty"}
_EMPTY_DICT: dict[str, Any] = {}

_VIEW_OPTION_NAMES = frozenset(
    {"show_playback", "width", "height", "show_panels", "background"}
)


def _fps_interval_ms(fps: Any) -> float:
    if isinstance(fps, str) and fps == "max":
        return 0.0
    rate = positive_number(fps, '`fps` must be a positive finite number or "max".')
    return 1000.0 / rate


def _clamp_frame(frame: SupportsIndex, frame_count: int) -> int:
    idx = max(0, strict_index(frame, "`frame` must be an integer."))
    return min(idx, frame_count - 1) if frame_count else idx


def _step_frame(
    current: SupportsIndex, delta: SupportsIndex, frame_count: int, *, loop: bool
) -> int:
    target = strict_index(current, "`frame` must be an integer.") + strict_index(
        delta, "`delta` must be an integer."
    )
    if loop and frame_count:
        target %= frame_count
    return _clamp_frame(target, frame_count)


def validate_view_options(options: dict[str, Any]) -> None:
    """Validate `MolView` display options before opening a trajectory source."""
    unknown = set(options) - _VIEW_OPTION_NAMES
    if unknown:
        name = sorted(unknown, key=str)[0]
        raise TypeError(f"Unexpected keyword argument {name!r}.")
    if "width" in options:
        validate_non_empty_string(options["width"], "width")
    if "height" in options:
        validate_non_empty_string(options["height"], "height")
    if "show_playback" in options:
        strict_bool(options["show_playback"], "show_playback")
    if "show_panels" in options:
        strict_bool(options["show_panels"], "show_panels")
    if "background" in options:
        coerce_background(options["background"])


def _register_marimo_cleanup(target: Any) -> None:
    """Close `target` when marimo reruns or deletes the cell that created it."""
    if not sys.modules.get("marimo"):
        return
    try:
        from marimo._runtime.cell_lifecycle_item import CellLifecycleItem
        from marimo._runtime.context import ContextNotInitializedError, get_context
    except ImportError:
        return
    try:
        context = get_context()
    except ContextNotInitializedError:
        return
    except Exception:
        return
    registry = getattr(context, "cell_lifecycle_registry", None)
    if registry is None:
        return

    ref = weakref.ref(target)

    class _CellCleanup(CellLifecycleItem):
        def create(self, context: Any) -> None:
            pass

        def dispose(self, context: Any, deletion: bool) -> bool:
            if (obj := ref()) is not None:
                obj.close()
            return True

    registry.add(_CellCleanup())


class MolView(anywidget.AnyWidget):
    """Interactive Mol* 3D viewer for molecular structures and trajectories.

    Load a local structure/topology file with `topology`, in-memory contents
    with `content`, or a PDBe entry with `pdb_id`. Pair `topology` or `content`
    with `trajectory` or `trajectory_content` for trajectory files (local
    `.xtc`, `.dcd`, `.trr`, `.nc`/`.nctraj`, and `.lammpstrj` files stream
    out-of-core on demand with per-frame unit cells), or construct a view from
    analysis objects via `MolView.from_mdanalysis` and `MolView.from_mdtraj`.

    Every layer-based scene method (`set_representations`, `set_colors`,
    `set_tooltips`, `set_measurements`, `set_interactions`) accepts a single
    dictionary or a sequence of dictionaries, replaces what that method
    previously set, and clears its layer when passed `[]`. Observe read-only
    traits with `view.observe(callback, names=...)`.

    Selections accept `"all"`, a `SelectionDict` (matching every set field), a
    sequence of selections (union), a 1D integer NumPy array of atom indices,
    or MDAnalysis / MDTraj objects on views created from them. Colors accept
    `0xRRGGBB` integers, `"#RRGGBB"`, `"0xRRGGBB"`, `"#RGB"`, `"rgb(r, g, b)"`,
    or CSS/Mol* color names.

    In Jupyter notebooks, views deduplicate the Mol* frontend bundle via a
    lightweight kernel shim by default; set `ANYMOL_INLINE_ESM=1` before
    creating views when exporting notebooks to offline static HTML (for example
    with `jupyter nbconvert`).

    Args:
        topology: Positional or keyword local structure or topology file path
            (`str` or `os.PathLike`).
        content: In-memory structure or topology contents (`str` or
            bytes-like), mutually exclusive with `topology` and `pdb_id`.
        format: Explicit format. Structure formats: `"mmcif"`, `"bcif"`,
            `"pdb"`, `"pdbqt"`, `"pqr"`, `"gro"`, `"sdf"`, `"mol"`, `"mol2"`,
            `"xyz"`, `"cifCore"`, `"lammps_data"`, `"lammps_traj_data"`.
            Topology-only formats (require a trajectory): `"psf"`, `"prmtop"`,
            `"top"`. Inferred from `topology` suffix when omitted, defaulting
            to `"mmcif"` (or `"pdb"` when paired with a trajectory).
        pdb_id: 4-character (`"5g53"`) or extended (`"pdb_00001qyn"`) PDB entry
            downloaded from PDBe in the browser. Cannot be combined with
            `format` or trajectory options.
        trajectory: Local trajectory file path (`str` or `os.PathLike`) paired
            with `topology` or `content`. Local `.xtc`, `.dcd`, `.trr`,
            `.nc`/`.nctraj`, and `.lammpstrj` files stream out-of-core on
            demand with per-frame unit cells when present (falling back to
            Mol*'s native loader for unsupported variants).
        trajectory_content: In-memory trajectory contents (`bytes`, or `str`
            for `"lammpstrj"`).
        trajectory_format: Explicit trajectory format (`"xtc"`, `"dcd"`,
            `"trr"`, `"nctraj"`, `"lammpstrj"`). Inferred from `.xtc`, `.dcd`,
            `.trr`, `.nc`, `.nctraj`, or defaults to `"xtc"`. Pass
            `trajectory_format="lammpstrj"` explicitly for LAMMPS dump files.
        preload: When `False` (default), local trajectory files stream
            out-of-core on demand and local structure/topology files are served
            over loopback HTTP when available. When `True`, embed local file
            contents upfront so Mol* loads the entire trajectory in the browser
            with no further Python round-trips (useful for small files and
            standalone HTML exports).
        show_playback: Show the draggable trajectory playback bar when a
            trajectory is loaded (default `True`).
        width: CSS width of the widget (default `"100%"`).
        height: CSS height of the widget (default `"auto"`, maintaining a 16:9
            aspect ratio).
        show_panels: Start with Mol*'s sequence, state tree, and structure
            tools panels expanded (default `False`).
        background: Viewport background color, `"transparent"`, or `None` for
            Mol*'s default (`#fcfbf9`). Update live with `set_background`.
    """

    _esm = pathlib.Path(__file__).parent / "static" / "molstar.js"
    _css = pathlib.Path(__file__).parent / "static" / "molstar.css"

    _width = traitlets.Unicode("100%").tag(sync=True)
    _height = traitlets.Unicode("auto").tag(sync=True)
    _show_panels = traitlets.Bool(default_value=False).tag(sync=True)
    _controls = traitlets.Bool(default_value=True).tag(sync=True)
    _background = traitlets.Union(
        [traitlets.Int(), traitlets.Unicode()], allow_none=True, default_value=None
    ).tag(sync=True)
    _source = traitlets.Dict(default_value=_EMPTY_SOURCE).tag(sync=True)
    _native_frame_count = traitlets.Int(default_value=0).tag(sync=True)
    _file_request = traitlets.Bool(default_value=False).tag(sync=True)
    _playback_interval_ms = traitlets.Float(default_value=_fps_interval_ms(30)).tag(
        sync=True
    )
    _playback_loop = traitlets.Bool(default_value=False).tag(sync=True)

    _representations = traitlets.Dict(default_value=_scene.REPRESENTATIONS).tag(
        sync=True
    )
    _colors = traitlets.Dict(default_value=_scene.COLORS).tag(sync=True)
    _tooltips = traitlets.Dict(default_value=_scene.TOOLTIPS).tag(sync=True)
    _measurements = traitlets.Dict(default_value=_scene.MEASUREMENTS).tag(sync=True)
    _interactions = traitlets.Dict(default_value=_scene.INTERACTIONS).tag(sync=True)
    _focus = traitlets.Dict(default_value=_scene.FOCUS).tag(sync=True)
    _camera = traitlets.Dict(default_value=_scene.CAMERA).tag(sync=True)
    _viewport = traitlets.Dict(default_value=_scene.VIEWPORT).tag(sync=True)
    _viewport_state = traitlets.Dict(default_value=_EMPTY_DICT).tag(sync=True)
    _revision = traitlets.Int(default_value=0).tag(sync=True)
    _shown = traitlets.Dict(default_value=_EMPTY_DICT).tag(sync=True)

    if TYPE_CHECKING:
        frame: int
        """Read-only trait: target zero-based viewer frame index."""
        displayed_frame: int
        """Read-only trait: most recently rendered frame index (`-1` before first render)."""
        playing: bool
        """Read-only trait: whether trajectory playback is active."""
        camera: CameraState
        """Read-only trait: latest synced camera snapshot, or `{}` before first render."""
        representation_error: str
        """Read-only trait: error message from the most recent representation build, or `""`."""
        selection_error: str
        """Read-only trait: newline-separated diagnostics for selections that fail translation or match zero atoms."""
        viewer_error: dict[str, str]
        """Read-only trait: `{"stage", "error", "timestamp"}` for source or frame-loading failures."""
        status: Literal["pending", "ready", "error"]
        """Read-only trait: `"pending"` until the browser applies the latest source and scene calls, then `"ready"` or `"error"`."""
    else:
        frame = traitlets.Int(default_value=0, read_only=True).tag(sync=True)
        displayed_frame = traitlets.Int(default_value=-1, read_only=True).tag(sync=True)
        playing = traitlets.Bool(default_value=False, read_only=True).tag(sync=True)
        camera = traitlets.Dict(default_value=_EMPTY_DICT, read_only=True).tag(
            sync=True
        )
        viewer_error = traitlets.Dict(default_value=_EMPTY_DICT, read_only=True).tag(
            sync=True
        )
        representation_error = traitlets.Unicode("", read_only=True)
        selection_error = traitlets.Unicode("", read_only=True)
        status = traitlets.Enum(
            ("pending", "ready", "error"), default_value="pending", read_only=True
        )

    _library_atoms: Optional[Callable[[Any], Optional[list[int]]]] = None
    _active_linked_view: Optional[Any] = None

    def __init__(
        self,
        topology: str | os.PathLike[str] | None = None,
        *,
        content: str | bytes | bytearray | memoryview | None = None,
        format: Optional[str] = None,
        pdb_id: Optional[str] = None,
        trajectory: str | os.PathLike[str] | None = None,
        trajectory_content: str | bytes | bytearray | memoryview | None = None,
        trajectory_format: Optional[str] = None,
        preload: bool = False,
        show_playback: bool = True,
        width: str = "100%",
        height: str = "auto",
        show_panels: bool = False,
        background: Optional[Background] = None,
    ) -> None:
        self._source_failed = False
        self._nav_seq = 0
        self._frame_indices = range(0)
        self._trajectory_provider: Optional[
            CoordinateStream | LocalTrajectoryStreamer
        ] = None
        self._trajectory_lock = threading.Lock()
        self._frames_url_released = False

        width = validate_non_empty_string(width, "width").strip()
        height = validate_non_empty_string(height, "height").strip()
        strict_bool(preload, "preload")
        strict_bool(show_playback, "show_playback")
        strict_bool(show_panels, "show_panels")
        coerced_bg = coerce_background(background)

        def _open_streamer(path: pathlib.Path, fmt: str) -> Any:
            from . import _streamers

            return _streamers.open_trajectory_streamer(path, fmt)

        source, streamer = _sources.build_source_with_streamer(
            topology=topology,
            content=content,
            format=format,
            pdb_id=pdb_id,
            trajectory=trajectory,
            trajectory_content=trajectory_content,
            trajectory_format=trajectory_format,
            preload=preload,
            open_streamer=_open_streamer,
        )

        frames_url: Optional[str] = None
        widget_initialized = False
        use_bundle_shim = (
            type(self)._esm is MolView._esm
            and type(self)._css is MolView._css
            and _bundle.use_shim()
        )
        try:
            if use_bundle_shim:
                self.add_traits(
                    _esm=traitlets.Unicode(_bundle.shim_esm()).tag(sync=True),
                    _css=traitlets.Unicode("").tag(sync=True),
                )
            super().__init__(
                _controls=show_playback,
                _width=width,
                _height=height,
                _show_panels=show_panels,
                _background=coerced_bg,
            )
            widget_initialized = True
            if use_bundle_shim:
                self.on_msg(self._handle_bundle_message)
            if streamer is not None:
                self._frame_indices = range(streamer.frame_count)
                self._trajectory_provider = streamer
                try:
                    frames_url = _sources.serve_frames(self._read_served_frame)
                except OSError:
                    frames_url = None
                self._source = {**source, "frames_url": frames_url}
                self.on_msg(self._handle_trajectory_message)
            elif source["kind"] != "empty":
                self._source = dict(source)
        except BaseException:
            if frames_url is not None:
                _sources.release_url(frames_url)
            _sources.release_files(source)
            if streamer is not None:
                self._trajectory_provider = None
                streamer.close()
            if widget_initialized:
                self.close()
                if (layout := getattr(self, "layout", None)) is not None:
                    layout.close()
            raise

        _register_marimo_cleanup(self)

    @classmethod
    def _from_coordinates(
        cls,
        model: InlineFile,
        *,
        frame_indices: range,
        atom_count: int,
        frames_data: bytes = b"",
        provider: Optional[CoordinateStream] = None,
        library_atoms: Optional[Callable[[Any], Optional[list[int]]]] = None,
        **view_options: Any,
    ) -> Self:
        view = cls(**view_options)
        view._frame_indices = frame_indices
        view._trajectory_provider = provider
        view._library_atoms = library_atoms
        frames_url = None
        if provider is not None and not frames_data and provider.thread_isolated:
            try:
                frames_url = _sources.serve_frames(view._read_served_frame)
            except OSError:
                frames_url = None
        try:
            view._source = dict(
                _sources.coordinates_source(
                    model,
                    frame_count=len(frame_indices),
                    atom_count=atom_count,
                    frames_data=frames_data,
                    frames_url=frames_url,
                )
            )
        except BaseException:
            if frames_url is not None:
                _sources.release_url(frames_url)
            view.close()
            raise
        view.on_msg(view._handle_trajectory_message)
        return view

    @classmethod
    def from_mdanalysis(
        cls,
        universe_or_atomgroup: Any,
        *,
        start: Optional[SupportsIndex] = None,
        stop: Optional[SupportsIndex] = None,
        step: Optional[SupportsIndex] = None,
        preload: bool = False,
        precision: Literal["auto"] | float | None = "auto",
        include_guessed_bonds: bool = False,
        b_factors: Optional[Sequence[float] | np.ndarray] = None,
        show_playback: bool = True,
        width: str = "100%",
        height: str = "auto",
        show_panels: bool = False,
        background: Optional[Background] = None,
    ) -> Self:
        """Create a trajectory viewer from an MDAnalysis `Universe` or `AtomGroup`.

        Args:
            universe_or_atomgroup: An MDAnalysis `Universe` or static
                `AtomGroup`, `ResidueGroup`, `SegmentGroup`, `Residue`,
                `Segment`, or `Atom` (`UpdatingAtomGroup` raises `ValueError`).
            start: Optional starting frame index (Python slice semantics).
            stop: Optional stopping frame index (Python slice semantics).
            step: Optional frame stride; negative values play in reverse.
                `view.frame_indices` records the corresponding source
                `ts.frame` IDs.
            preload: When `False` (default), frames stream on demand (via
                zero-deflate loopback HTTP for untransformed local readers, or
                binary widget messages for remote kernels and active
                `u.trajectory.transformations`); when `True`, transfers all
                selected frames upfront as planar `float32`.
            precision: Quantization for streamed frames: `"auto"` streams full
                `float32` over loopback HTTP, and over widget messages
                losslessly encodes frames lying on a `0.01 Å` grid (e.g.
                XTC/GRO) as `uint16` and sends `float32` otherwise; `None`
                always sends `float32`; a positive float quantizes streamed
                frames to that spacing in Å over both widget messages and
                loopback HTTP.
            include_guessed_bonds: Whether to include bonds flagged as guessed
                by MDAnalysis (default `False`).
            b_factors: Optional 1D array of finite per-atom values (e.g. RMSF)
                written to the topology's B-factor column for
                `color_theme="uncertainty"`.
            show_playback: Show the draggable trajectory playback bar.
            width: CSS width of the widget (default `"100%"`).
            height: CSS height of the widget (default `"auto"`, 16:9 ratio).
            show_panels: Start with Mol*'s side and sequence panels expanded.
            background: Viewport background color, `"transparent"`, or `None`.

        Returns:
            A configured `MolView` streaming or preloading the trajectory.
        """
        from .mdanalysis import from_mdanalysis

        return from_mdanalysis(
            cls,
            universe_or_atomgroup,
            start=start,
            stop=stop,
            step=step,
            preload=preload,
            precision=precision,
            include_guessed_bonds=include_guessed_bonds,
            b_factors=b_factors,
            show_playback=show_playback,
            width=width,
            height=height,
            show_panels=show_panels,
            background=background,
        )

    @classmethod
    def from_mdtraj(
        cls,
        trajectory: Any,
        *,
        atom_indices: Optional[Sequence[SupportsIndex] | np.ndarray] = None,
        start: Optional[SupportsIndex] = None,
        stop: Optional[SupportsIndex] = None,
        step: Optional[SupportsIndex] = None,
        preload: bool = False,
        precision: Literal["auto"] | float | None = "auto",
        b_factors: Optional[Sequence[float] | np.ndarray] = None,
        show_playback: bool = True,
        width: str = "100%",
        height: str = "auto",
        show_panels: bool = False,
        background: Optional[Background] = None,
    ) -> Self:
        """Create a trajectory viewer from an `mdtraj.Trajectory`.

        Converts coordinates from nanometers to Ångströms automatically and
        streams lock-free from `trajectory.xyz`.

        Args:
            trajectory: An `mdtraj.Trajectory` instance.
            atom_indices: Optional 1D sequence or array of zero-based atom
                indices subsetting `trajectory` without copying the full
                coordinate array upfront. You can also pass
                `trajectory.atom_slice(...)` directly.
            start: Optional starting frame index (Python slice semantics).
            stop: Optional stopping frame index (Python slice semantics).
            step: Optional frame stride; negative values play in reverse.
            preload: When `False` (default), frames stream on demand; when
                `True`, transfers all selected frames upfront as planar
                `float32`.
            precision: Quantization for streamed frames (`"auto"`, `None` for
                full `float32`, or a positive spacing in Å applied over both
                widget messages and loopback HTTP).
            b_factors: Optional 1D array of finite per-atom values (e.g. RMSF)
                written to the topology's B-factor column for
                `color_theme="uncertainty"`.
            show_playback: Show the draggable trajectory playback bar.
            width: CSS width of the widget (default `"100%"`).
            height: CSS height of the widget (default `"auto"`, 16:9 ratio).
            show_panels: Start with Mol*'s side and sequence panels expanded.
            background: Viewport background color, `"transparent"`, or `None`.

        Returns:
            A configured `MolView` streaming or preloading the trajectory.
        """
        from .mdtraj import from_mdtraj

        return from_mdtraj(
            cls,
            trajectory,
            atom_indices=atom_indices,
            start=start,
            stop=stop,
            step=step,
            preload=preload,
            precision=precision,
            b_factors=b_factors,
            show_playback=show_playback,
            width=width,
            height=height,
            show_panels=show_panels,
            background=background,
        )

    # -----------------------------------------------------------------------
    # Scene methods
    # -----------------------------------------------------------------------

    def set_background(self, background: Optional[Background] = None) -> None:
        """Update the viewport background live.

        Args:
            background: Any `Color`, `"transparent"`, or `None` to restore
                Mol*'s default background (`#fcfbf9`).
        """
        self._background = coerce_background(background)

    def set_colors(
        self,
        colors: ColorEntry | Sequence[ColorEntry],
        non_selected_color: Color | None = None,
    ) -> None:
        """Apply color overpaint entries, replacing earlier `set_colors` calls.

        Args:
            colors: A `ColorEntry` dict (`{"selection": ..., "color": ...}`) or
                sequence of entries; later entries take precedence. Pass `[]`
                to clear color overpainting.
            non_selected_color: Optional fallback color painted on all atoms
                not matched by `colors`.
        """
        items = normalize_entries(
            colors, ColorEntry, "color", coerce_color, self._library_atoms
        )
        if non_selected_color is not None:
            non_selected_color = coerce_color(non_selected_color)
        self._set_scene("_colors", items=items, non_selected_color=non_selected_color)

    def set_tooltips(self, tooltips: TooltipEntry | Sequence[TooltipEntry]) -> None:
        """Show hover text for matched selections, replacing earlier tooltips.

        Args:
            tooltips: A `TooltipEntry` dict (`{"selection": ..., "text": ...}`)
                or sequence of entries. Pass `[]` to clear custom tooltips.
        """
        items = normalize_entries(
            tooltips, TooltipEntry, "text", tooltip_text, self._library_atoms
        )
        self._set_scene("_tooltips", items=items)

    def focus(  # type: ignore[override]
        self, selection: Selection = "all"
    ) -> None:
        """Frame the atoms matched by `selection` in the camera.

        Args:
            selection: Atoms to frame (defaults to `"all"`).
        """
        selections = normalize_selections(selection, self._library_atoms)
        self._set_scene("_focus", selections=selections)

    def set_representations(
        self,
        representations: Representation | Sequence[Representation],
        *,
        keep_defaults: bool = False,
    ) -> None:
        """Show representations, replacing earlier calls unless `keep_defaults` is set.

        Each `Representation` requires `selection` and `type` (`"cartoon"`,
        `"backbone"`, `"ball-and-stick"`, `"spacefill"`, `"line"`, `"point"`,
        `"putty"`, `"molecular-surface"`, `"gaussian-surface"`,
        `"gaussian-volume"`, `"blob-surface"`, `"carbohydrate"`, `"ellipsoid"`,
        `"label"`, `"orientation"`, `"plane"`, `"polyhedron"`), with optional:

        - `color` or `color_theme` (mutually exclusive): uniform `Color`, or a
          Mol* color theme name such as `"chain-id"`, `"element-symbol"`,
          `"secondary-structure"`, `"hydrophobicity"`, `"residue-charge"`,
          `"sequence-id"`, `"uncertainty"`, `"occupancy"`, or
          `"formal-charge"`.
        - `carbon_color`: custom carbon color for themes supporting
          `carbonColor` (defaults `color_theme` to `"element-symbol"`, mutually
          exclusive with `color`).
        - `color_domain`: `(min, max)` finite float pair for continuous themes
          such as `"uncertainty"` (mutually exclusive with `color`).
        - `opacity`: float in `[0, 1]`.
        - `params`: validated Mol* builder options (`typeParams`, `color`,
          `colorParams`, `size`, `sizeParams`).

        Args:
            representations: A `Representation` dict or sequence of dicts. Pass
                `[]` to clear custom representations.
            keep_defaults: If `True`, keep Mol*'s default representations
                alongside the custom ones.
        """
        items = [
            representation_options(**entry, atoms=self._library_atoms)
            for entry in dict_entries(
                representations, Representation, {"selection", "type"}
            )
        ]
        strict_bool(keep_defaults, "keep_defaults")
        self._set_scene("_representations", keep_defaults=keep_defaults, items=items)

    def set_measurements(
        self, measurements: Measurement | Sequence[Measurement]
    ) -> None:
        """Show labels, distances, angles, dihedrals, orientations, or planes.

        Single-selection types (`"label"`, `"orientation"`, `"plane"`) take one
        `selection`; multi-point types take a list of 2 (`"distance"`), 3
        (`"angle"`, vertex second), or 4 (`"dihedral"`) selections. Optional
        styling keys include `text` (except `"orientation"` and `"plane"`),
        `color`, `size` (positive float), `opacity` (`[0, 1]`), and Mol*
        `params` (`customText`, `lineParams`, `labelParams`, `visualParams`,
        `selectionTags`, `reprTags` depending on type).

        Args:
            measurements: A `Measurement` dict or sequence of dicts. Pass `[]`
                to clear measurements.
        """
        self._set_scene(
            "_measurements",
            items=[
                measurement_item(**entry, atoms=self._library_atoms)
                for entry in dict_entries(
                    measurements, Measurement, {"type", "selection"}
                )
            ],
        )

    def set_interactions(
        self, interactions: Interaction | Sequence[Interaction]
    ) -> None:
        """Show non-covalent contacts between `selection` and `partner`.

        Draws contacts as dashed lines colored by interaction kind. `kinds`
        accepts `None` (all kinds with Mol* defaults), a sequence of
        `InteractionKind` names, or an `InteractionKinds` dict overriding
        geometric criteria (pass `{}` to use defaults for a kind):

        | Interaction kind | Criteria keys (Mol* default) |
        | --- | --- |
        | `"hydrogen-bonds"` | `distance_max` (`3.5` Å), `sulfur_distance_max` (`4.1` Å), `acc_angle_dev_max` (`45`°), `don_angle_dev_max` (`45`°), `acc_out_of_plane_angle_max` (`90`°), `don_out_of_plane_angle_max` (`45`°), `backbone` (`True`), `water` (`False`), `ignore_hydrogens` (`False`) |
        | `"weak-hydrogen-bonds"` | `distance_max` (`3.5` Å), `acc_angle_dev_max` (`45`°), `don_angle_dev_max` (`45`°), `acc_out_of_plane_angle_max` (`90`°), `don_out_of_plane_angle_max` (`45`°), `backbone` (`True`), `ignore_hydrogens` (`False`) |
        | `"ionic"` | `distance_max` (`5.0` Å) |
        | `"pi-stacking"` | `distance_max` (`5.5` Å), `offset_max` (`2.0` Å), `angle_dev_max` (`30`°) |
        | `"cation-pi"` | `distance_max` (`6.0` Å), `offset_max` (`2.0` Å) |
        | `"halogen-bonds"` | `distance_max` (`4.0` Å), `angle_max` (`30`°) |
        | `"hydrophobic"` | `distance_max` (`4.0` Å) |
        | `"metal-coordination"` | `distance_max` (`3.0` Å) |

        Args:
            interactions: An `Interaction` dict or sequence of dicts with
                `selection`, optional `partner` (default `"all"`), and optional
                `kinds`. Pass `[]` to clear interactions.
        """
        self._set_scene(
            "_interactions",
            items=[
                interaction_item(**entry, atoms=self._library_atoms)
                for entry in dict_entries(interactions, Interaction, {"selection"})
            ],
        )

    def get_camera(self) -> CameraState:
        """Return a JSON-serializable copy of the current camera state.

        Returns:
            A `CameraState` dict (`mode`, `position`, `target`, `up`, `fov` in
            degrees, `radius`, `fog`, `clip_far`, `min_near`, `min_far`), or
            `{}` before the viewer's first render.
        """
        return deepcopy(self.camera)

    def _camera_wire_snapshot(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        shown_rev = (
            self._shown.get("revision", 0) if isinstance(self._shown, dict) else 0
        )
        pending = (
            self._camera["seq"] > shown_rev and self._camera["seq"] > self._focus["seq"]
        )
        if pending and self._camera["snapshot"]:
            return {**self._camera["snapshot"], **snapshot}
        return snapshot

    def set_camera(
        self,
        camera: CameraState,
        *,
        duration_ms: float = 0,
    ) -> None:
        """Set camera orientation, projection, fog, or clipping (full or partial dict).

        Args:
            camera: A full `CameraState` snapshot from `get_camera()` or a
                partial dict such as `{"mode": "orthographic", "fog": 0}`.
            duration_ms: Transition duration in milliseconds (`0` applies
                immediately).
        """
        snapshot = normalize_camera(camera)
        duration = non_negative_number(
            duration_ms, "`duration_ms` must be a non-negative finite number."
        )
        wire_snapshot = self._camera_wire_snapshot(snapshot)
        with self.hold_sync():
            self._revision += 1
            if not self._source_failed:
                self.set_trait("status", "pending")
            self.set_trait("camera", {**self.camera, **deepcopy(snapshot)})
            self._camera = revise(
                self._camera,
                seq=self._revision,
                snapshot=wire_snapshot,
                duration_ms=duration,
            )

    def get_scene(self) -> SceneState:
        """Return a JSON-serializable snapshot of camera, scene layers, and viewport style.

        Returns:
            A `SceneState` dict containing `camera` (when available),
            `background`, `representations`, `keep_defaults`, `colors`,
            `non_selected_color`, `tooltips`, `measurements`, `interactions`,
            `viewport`, and `frame` (for trajectories).
        """
        representations, keep_defaults = export_representations(self._representations)
        colors, non_selected_color = export_colors(self._colors)
        scene: dict[str, Any] = {}
        if self.camera:
            scene["camera"] = deepcopy(self.camera)
        scene["background"] = format_background(self._background)
        scene["representations"] = representations
        scene["keep_defaults"] = keep_defaults
        scene["colors"] = colors
        scene["non_selected_color"] = non_selected_color
        scene["tooltips"] = deepcopy(self._tooltips["items"])
        scene["measurements"] = export_measurements(self._measurements)
        scene["interactions"] = export_interactions(self._interactions)
        scene["viewport"] = deepcopy(self._viewport_state)
        if self._source["kind"] in {"native", "coordinates"}:
            scene["frame"] = int(self.frame)
        return cast(SceneState, scene)

    def set_scene(
        self,
        scene: SceneState,
        *,
        camera: bool = True,
        frame: bool = True,
        duration_ms: float = 0,
    ) -> None:
        """Restore a scene snapshot (or partial dict) atomically for reproducible views.

        Validates every supplied field before mutating widget state. Supported
        `viewport` keys are `renderer`, `postprocessing`, `marking`,
        `illumination`, `multiSample`, `camera` (`helper`, `stereo`),
        `sceneRadiusFactor`, `dpoitIterations`, and `transparency`
        (`"blended"`, `"wboit"`, `"dpoit"`). Set background via top-level
        `background` rather than `viewport["renderer"]["backgroundColor"]`.

        Args:
            scene: A full `SceneState` dictionary from `get_scene()` or a
                partial dictionary of scene keys to update.
            camera: Whether to apply `scene["camera"]` if present.
            frame: Whether to seek to `scene["frame"]` on trajectory views.
            duration_ms: Camera transition duration in milliseconds (`0`
                applies immediately).
        """
        raw = validate_scene_dict(scene)
        strict_bool(camera, "camera")
        strict_bool(frame, "frame")
        duration = non_negative_number(
            duration_ms, "`duration_ms` must be a non-negative finite number."
        )

        # Validate every supplied field before mutating any widget state.
        has_background = "background" in raw
        coerced_bg = coerce_background(raw["background"]) if has_background else None

        has_reps = "representations" in raw or "keep_defaults" in raw
        rep_items: list[dict[str, Any]] = []
        rep_keep_defaults = False
        if has_reps:
            if "keep_defaults" in raw:
                rep_keep_defaults = strict_bool(raw["keep_defaults"], "keep_defaults")
            if "representations" in raw:
                rep_items = [
                    representation_options(**entry, atoms=self._library_atoms)
                    for entry in dict_entries(
                        raw["representations"], Representation, {"selection", "type"}
                    )
                ]
            else:
                rep_items = deepcopy(self._representations["items"])

        has_colors = "colors" in raw or "non_selected_color" in raw
        color_items: list[dict[str, Any]] = []
        non_selected: Optional[int] = None
        if has_colors:
            if "colors" in raw:
                color_items = normalize_entries(
                    raw["colors"],
                    ColorEntry,
                    "color",
                    coerce_color,
                    self._library_atoms,
                )
            else:
                color_items = deepcopy(self._colors["items"])
            if "non_selected_color" in raw and raw["non_selected_color"] is not None:
                non_selected = coerce_color(raw["non_selected_color"])

        has_tooltips = "tooltips" in raw
        tooltip_items = (
            normalize_entries(
                raw["tooltips"],
                TooltipEntry,
                "text",
                tooltip_text,
                self._library_atoms,
            )
            if has_tooltips
            else []
        )

        has_measurements = "measurements" in raw
        measurement_items = (
            [
                measurement_item(**entry, atoms=self._library_atoms)
                for entry in dict_entries(
                    raw["measurements"], Measurement, {"type", "selection"}
                )
            ]
            if has_measurements
            else []
        )

        has_interactions = "interactions" in raw
        interaction_items = (
            [
                interaction_item(**entry, atoms=self._library_atoms)
                for entry in dict_entries(
                    raw["interactions"], Interaction, {"selection"}
                )
            ]
            if has_interactions
            else []
        )

        has_viewport = "viewport" in raw
        viewport_settings = normalize_viewport(raw["viewport"]) if has_viewport else {}

        camera_snapshot: dict[str, Any] = {}
        if "camera" in raw and raw["camera"] is not None:
            camera_snapshot = normalize_camera(raw["camera"], allow_empty=True)
        apply_camera = camera and bool(camera_snapshot)

        target_frame: Optional[int] = None
        if "frame" in raw and raw["frame"] is not None:
            parsed_frame = strict_index(
                raw["frame"], "Scene `frame` must be a non-negative integer."
            )
            if parsed_frame < 0:
                raise ValueError("Scene `frame` must be a non-negative integer.")
            if frame and self._source["kind"] in {"native", "coordinates"}:
                target_frame = _clamp_frame(parsed_frame, self.frame_count)

        has_scene_revision = any(
            (
                has_reps,
                has_colors,
                has_tooltips,
                has_measurements,
                has_interactions,
                has_viewport,
                apply_camera,
            )
        )

        with self.hold_sync():
            if has_background:
                self._background = coerced_bg
            if has_scene_revision:
                self._revision += 1
                if not self._source_failed:
                    self.set_trait("status", "pending")
                if any(
                    (
                        has_reps,
                        has_colors,
                        has_tooltips,
                        has_measurements,
                        has_interactions,
                    )
                ):
                    self.set_trait("selection_error", "")
                if has_reps:
                    self.set_trait("representation_error", "")
                if has_reps:
                    self._representations = revise(
                        self._representations,
                        keep_defaults=rep_keep_defaults,
                        items=rep_items,
                    )
                if has_colors:
                    self._colors = revise(
                        self._colors,
                        items=color_items,
                        non_selected_color=non_selected,
                    )
                if has_tooltips:
                    self._tooltips = revise(self._tooltips, items=tooltip_items)
                if has_measurements:
                    self._measurements = revise(
                        self._measurements, items=measurement_items
                    )
                if has_interactions:
                    self._interactions = revise(
                        self._interactions, items=interaction_items
                    )
                if has_viewport:
                    self._viewport_state = deepcopy(viewport_settings)
                    self._viewport = revise(self._viewport, settings=viewport_settings)
                if apply_camera:
                    wire_snapshot = self._camera_wire_snapshot(camera_snapshot)
                    self.set_trait(
                        "camera", {**self.camera, **deepcopy(camera_snapshot)}
                    )
                    self._camera = revise(
                        self._camera,
                        seq=self._revision,
                        snapshot=wire_snapshot,
                        duration_ms=duration,
                    )
            if target_frame is not None:
                self._nav_seq += 1
                self.set_trait("frame", target_frame)

    def _set_scene(self, name: str, **fields: Any) -> None:
        with self.hold_sync():
            self._revision += 1
            if not self._source_failed:
                self.set_trait("status", "pending")
            self.set_trait("selection_error", "")
            if name == "_representations":
                self.set_trait("representation_error", "")
            if name == "_focus":
                fields["seq"] = self._revision
            setattr(self, name, revise(getattr(self, name), **fields))

    @traitlets.observe("_shown")
    def _update_status(self, change: Any) -> None:
        shown = change["new"]
        if not isinstance(shown, dict) or shown.get("revision") != self._revision:
            return
        status = shown.get("status")
        selection_error = shown.get("selection_error", "")
        representation_error = shown.get("representation_error", "")
        if (
            status not in {"pending", "ready", "error"}
            or not isinstance(selection_error, str)
            or not isinstance(representation_error, str)
        ):
            return
        if status in {"ready", "error"}:
            self._source_failed = status == "error"
        self.set_trait("selection_error", selection_error)
        self.set_trait("representation_error", representation_error)
        self.set_trait("status", status)

    # -----------------------------------------------------------------------
    # Playback and frame streaming
    # -----------------------------------------------------------------------

    @property
    def frame_count(self) -> int:
        """Number of frames in the trajectory (`0` for static structures or before an in-memory/fallback native trajectory loads; known immediately for streamed local files and MDAnalysis/MDTraj views)."""
        kind = self._source["kind"]
        if kind == "coordinates":
            return int(self._source["frame_count"])
        return self._native_frame_count if kind == "native" else 0

    @property
    def frame_indices(self) -> range:
        """Source trajectory frame IDs in viewer order (reflecting `start`, `stop`, `step` slices)."""
        kind = self._source["kind"]
        if kind == "coordinates":
            return self._frame_indices
        if kind == "native":
            return range(self._native_frame_count)
        return range(0)

    def _require_trajectory_frames(self) -> None:
        if self._source["kind"] not in {"native", "coordinates"}:
            raise ValueError("Frame playback controls require a trajectory.")

    def set_frame(self, frame: SupportsIndex) -> None:
        """Seek to a zero-based frame, clamped to the trajectory."""
        self._require_trajectory_frames()
        target = _clamp_frame(frame, self.frame_count)
        self._nav_seq += 1
        self.set_trait("frame", target)

    def step_frame(
        self, delta: SupportsIndex = 1, *, loop: Optional[bool] = None
    ) -> None:
        """Advance or rewind `delta` frames from `frame`.

        Args:
            delta: Signed frame offset to add to `frame` (default `1`).
            loop: Whether to wrap around trajectory ends; defaults to the
                current playback loop setting when `None`.
        """
        self._require_trajectory_frames()
        if loop is not None:
            strict_bool(loop, "loop")
        target = _step_frame(
            self.frame,
            delta,
            self.frame_count,
            loop=self._playback_loop if loop is None else loop,
        )
        self._nav_seq += 1
        self.set_trait("frame", target)

    def play(
        self,
        *,
        fps: Optional[float | Literal["max"]] = None,
        loop: Optional[bool] = None,
    ) -> None:
        """Start trajectory playback.

        Args:
            fps: Target frames per second (default `30`), or `"max"` for
                unpaced rendering. Keeps the previous rate when `None`.
            loop: Whether playback repeats at the end of the trajectory. When
                `False` and already on the final frame, rewinds to frame `0`.
        """
        self._require_trajectory_frames()
        if loop is not None:
            strict_bool(loop, "loop")
        effective_loop = self._playback_loop if loop is None else loop
        with self.hold_sync():
            if fps is not None:
                self._playback_interval_ms = _fps_interval_ms(fps)
            if loop is not None:
                self._playback_loop = loop
            if (
                not self.playing
                and not effective_loop
                and self.frame_count > 1
                and self.frame >= self.frame_count - 1
            ):
                self._nav_seq += 1
                self.set_trait("frame", 0)
            self.set_trait("playing", True)

    def pause(self) -> None:
        """Pause trajectory playback."""
        self.set_trait("playing", False)

    def _source_frame(self, frame: int) -> int:
        if not 0 <= frame < self._source["frame_count"]:
            raise IndexError(f"Trajectory frame {frame} is out of range.")
        return self._frame_indices[frame]

    def _release_frames_url(self) -> None:
        if not self._frames_url_released and (url := self._source.get("frames_url")):
            self._frames_url_released = True
            _sources.release_url(url)

    def _read_served_frame(
        self, frame_part: str
    ) -> Optional[memoryview | tuple[dict[str, str], memoryview]]:
        try:
            frame = int(frame_part)
        except ValueError as error:
            raise ValueError("Trajectory frame must be an integer.") from error
        if str(frame) != frame_part:
            raise IndexError(f"Trajectory frame {frame} is out of range.")
        source_frame = self._source_frame(frame)
        provider = self._trajectory_provider
        if provider is None:
            return None
        read_wire = getattr(provider, "read_wire_frame", None)
        if read_wire is not None:
            if getattr(provider, "lock_free", False):
                result = read_wire(source_frame)
                if result is None:
                    with self._trajectory_lock:
                        self._release_frames_url()
                    return None
            else:
                with self._trajectory_lock:
                    provider = self._trajectory_provider
                    if provider is None:
                        return None
                    locked_read_wire = getattr(provider, "read_wire_frame", None)
                    if locked_read_wire is None:
                        return None
                    result = locked_read_wire(source_frame)
                    if result is None:
                        self._release_frames_url()
                        return None
            headers, payload = result
            view = memoryview(payload).cast("B")
            return (headers, view) if headers else view
        if getattr(provider, "lock_free", False):
            served_fn = getattr(provider, "served_frame")
            coordinates = served_fn(source_frame)
            if coordinates is None:
                with self._trajectory_lock:
                    self._release_frames_url()
                return None
            return memoryview(coordinates).cast("B")
        with self._trajectory_lock:
            provider = self._trajectory_provider
            if provider is None:
                return None
            served_fn = getattr(provider, "served_frame")
            coordinates = served_fn(source_frame)
            if coordinates is None:
                self._release_frames_url()
                return None
        return memoryview(coordinates).cast("B")

    def _read_trajectory_frame(self, frame: object) -> tuple[dict[str, Any], Any]:
        source_frame = self._source_frame(
            strict_index(frame, "Trajectory frame must be an integer.")
        )
        with self._trajectory_lock:
            provider = self._trajectory_provider
            if provider is None:
                raise RuntimeError("Trajectory stream is closed.")
            return provider.read(source_frame)

    def _handle_bundle_message(self, _widget: Any, content: Any, _buffers: Any) -> None:
        _bundle.handle_bundle_message(self, content)

    def _handle_trajectory_message(
        self, _widget: Any, content: Any, _buffers: Any
    ) -> None:
        if not isinstance(content, dict):
            return
        if content.get("type") != "trajectory_frame_request":
            return
        if (
            self._source["kind"] != "coordinates"
            or self._source["frames_data"]
            or self._trajectory_provider is None
        ):
            return
        metadata = {
            "frame": content.get("frame"),
            "request_id": content.get("request_id"),
        }
        try:
            fields, coordinates = self._read_trajectory_frame(content.get("frame"))
            message = {
                "type": "trajectory_frame",
                **metadata,
                "atom_count": self._source["atom_count"],
                **fields,
            }
            self.send(message, buffers=[memoryview(coordinates).cast("B")])
        except Exception as error:
            self.send(
                {
                    "type": "trajectory_frame_error",
                    **metadata,
                    "error": clean_error_text(error),
                }
            )

    @traitlets.observe("_file_request")
    def _embed_served_files(self, change: Any) -> None:
        if not change["new"]:
            return
        try:
            embedded = _sources.embedded_files(self._source)
        except Exception as error:
            _sources.release_files(self._source)
            if self._source.get("frames_url"):
                with self._trajectory_lock:
                    self._frames_url_released = True
            self._source_failed = True
            with self.hold_sync():
                self._file_request = False
                self.set_trait("status", "error")
                self.set_trait(
                    "viewer_error",
                    {
                        "stage": "load-current-source",
                        "error": clean_error_text(error),
                        "timestamp": datetime.now(timezone.utc)
                        .isoformat()
                        .replace("+00:00", "Z"),
                    },
                )
            return
        clear_frames_url = self._source.get("kind") == "coordinates" and bool(
            self._source.get("frames_url")
        )
        updated: Optional[dict[str, Any]] = None
        if embedded or clear_frames_url:
            _sources.release_files(self._source)
            updated = {**self._source, **embedded}
            if updated.get("kind") == "coordinates":
                updated["frames_url"] = None
                with self._trajectory_lock:
                    self._frames_url_released = True
        with self.hold_sync():
            self._file_request = False
            if updated is not None:
                self._source = updated

    def close(self) -> None:
        """Close the widget and release served files, trajectory readers, and any attached `LinkedView`.

        In marimo, cell reruns and deletions call `close()` automatically.
        """
        if (linked := getattr(self, "_active_linked_view", None)) is not None:
            linked.close()
        if hasattr(self, "_source"):
            _sources.release_files(self._source)
        if (lock := getattr(self, "_trajectory_lock", None)) is not None:
            with lock:
                self._frames_url_released = True
                provider, self._trajectory_provider = self._trajectory_provider, None
                if provider is not None:
                    provider.close()
        self._library_atoms = None
        super().close()

    def __repr__(self) -> str:
        source = self._source
        kind = source["kind"]
        fields = []
        if kind == "pdb":
            fields.append(f"pdb_id={source['id']!r}")
        elif kind in {"structure", "native"}:
            model = source["model"]
            binary_cif = model["format"] == "mmcif" and model["binary"]
            fields.append(f"format={'bcif' if binary_cif else model['format']!r}")
        if kind == "native":
            fields.append(f"trajectory_format={source['coordinates']['format']!r}")
        elif kind == "coordinates":
            fields.append(f"atoms={source['atom_count']}")
        if kind in {"native", "coordinates"}:
            fields += [f"frames={self.frame_count}", f"frame={self.frame}"]
        fields.append(f"status={self.status!r}")
        representations = self._representations
        shown = [item["type"] for item in representations["items"]]
        if not representations["revision"] or representations["keep_defaults"]:
            shown.insert(0, "Mol* defaults")
        fields.append(f"representations={shown!r}")
        lines = [f"{type(self).__name__}({', '.join(fields)})"]
        for name in ("selection_error", "representation_error"):
            if value := getattr(self, name):
                lines.append(f"{name}: " + value.replace("\n", "\n  "))
        if self.viewer_error:
            error = self.viewer_error
            lines.append(f"viewer_error: {error.get('error')} ({error.get('stage')})")
        return "\n".join(lines)
