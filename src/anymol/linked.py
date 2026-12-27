"""Linked Plotly and Mol* trajectory panels for marimo and Jupyter notebooks."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Optional, SupportsIndex, cast

from ._scene import normalize_selections, positive_number, strict_index
from .molview import MolView, _register_marimo_cleanup
from .types import Selection

if TYPE_CHECKING:
    from plotly.graph_objs import Figure
    from plotly.graph_objs._figurewidget import FigureWidget

_LINKABLE_TRACE_TYPES = {"scatter", "scattergl"}
_DEFAULT_HEIGHT = 450
_UNSET = object()
_SCALAR_DTYPE_KINDS = frozenset(("b", "i", "u", "f", "c", "m", "M", "S", "U", "T"))


def _pixels(length: str) -> float | None:
    text = length.strip()
    if not text.lower().endswith("px"):
        return None
    raw = text[:-2].strip()
    if "_" in raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) and value > 0 else None


def _is_1d_values(values: Any) -> bool:
    if getattr(values, "ndim", 1) != 1:
        return False
    if getattr(values, "ndim", None) == 1:
        dtype = getattr(values, "dtype", None)
        if dtype is not None and getattr(dtype, "kind", None) in _SCALAR_DTYPE_KINDS:
            return True
    return not any(
        isinstance(item, (Sequence, Mapping, set))
        and not isinstance(item, (str, bytes, bytearray))
        for item in values
    )


def _trace_frames(
    figure: Any,
    index: int,
    values: Iterable[Any],
    source_frames: Optional[range],
) -> tuple[int, ...]:
    if not 0 <= index < len(figure.data):
        raise ValueError(f"Trace index {index} is out of range.")
    trace = figure.data[index]
    if trace.type not in _LINKABLE_TRACE_TYPES:
        raise ValueError(f"Trace {index} must be scatter or scattergl.")
    if trace.x is None or trace.y is None:
        raise ValueError(f"Trace {index} requires explicit x and y values.")
    if not _is_1d_values(trace.x) or not _is_1d_values(trace.y):
        raise ValueError(f"Trace {index}: x and y must be 1D sequences.")
    seq = tuple(values)
    if not seq or len(seq) != len(trace.x) or len(seq) != len(trace.y):
        raise ValueError(
            f"Trace {index}: frames, x, and y must have equal nonzero lengths."
        )
    frames = []
    for value in seq:
        frame = strict_index(value, "Frame IDs must be zero-based integers.")
        if frame < 0 or (source_frames is not None and frame not in source_frames):
            raise ValueError(
                f"Frame {value!r} is absent from the viewer's trajectory slice."
            )
        frames.append(frame)
    return tuple(frames)


def _frame_mappings(
    figure: Any, viewer: MolView, frames: Any
) -> dict[int, tuple[int, ...]]:
    if not isinstance(viewer, MolView):
        raise TypeError("`viewer` must be a trajectory MolView.")
    if viewer._source["kind"] not in {"native", "coordinates"}:
        raise ValueError("`viewer` must load a trajectory.")
    if viewer.comm is None:
        raise ValueError("Cannot link a closed viewer.")

    is_native_unloaded = (
        viewer._source["kind"] == "native" and viewer._native_frame_count == 0
    )
    source_frames = None if is_native_unloaded else viewer.frame_indices

    if frames is None:
        linkable = [
            i
            for i, trace in enumerate(figure.data)
            if trace.type in _LINKABLE_TRACE_TYPES
        ]
        if not linkable:
            raise ValueError("Provide at least one linked scatter or scattergl trace.")
        for index in linkable:
            trace = figure.data[index]
            if trace.x is None or trace.y is None:
                raise ValueError(f"Trace {index} requires explicit x and y values.")
            if not _is_1d_values(trace.x) or not _is_1d_values(trace.y):
                raise ValueError(f"Trace {index}: x and y must be 1D sequences.")
        if source_frames is None:
            lengths = {len(figure.data[i].x) for i in linkable}
            if len(lengths) > 1 or any(
                len(figure.data[i].x) != len(figure.data[i].y)
                or not len(figure.data[i].x)
                for i in linkable
            ):
                raise ValueError(
                    "Pass `frames` explicitly when traces have unequal or empty lengths."
                )
            shared = tuple(range(next(iter(lengths))))
        else:
            shared = tuple(source_frames)
            for index in linkable:
                trace = figure.data[index]
                if len(trace.x) != len(shared) or len(trace.y) != len(shared):
                    raise ValueError(
                        f"Trace {index} has {len(trace.x)} points, but the viewer has "
                        f"{len(shared)} frames; pass `frames` explicitly when trace "
                        "sampling differs from the viewer."
                    )
        return {index: shared for index in linkable}

    if isinstance(frames, (str, bytes, bytearray)):
        raise TypeError("`frames` must be a sequence of frame IDs or a trace mapping.")
    if isinstance(frames, Mapping):
        raw_mappings: Mapping[Any, Any] = frames
    else:
        shared = tuple(frames)
        raw_mappings = {
            i: shared
            for i, trace in enumerate(figure.data)
            if trace.type in _LINKABLE_TRACE_TYPES
        }
    if not raw_mappings:
        raise ValueError("Provide at least one linked scatter or scattergl trace.")
    result: dict[int, tuple[int, ...]] = {}
    for raw_index, values in raw_mappings.items():
        index = strict_index(raw_index, "Trace indices must be integers.")
        if index in result:
            raise ValueError(f"Duplicate trace index {index}.")
        result[index] = _trace_frames(figure, index, values, source_frames)
    return result


def _focus_mappings(
    focus: Any, mappings: Mapping[int, Sequence[int]], viewer: MolView
) -> dict[int, Any]:
    if focus is None or (isinstance(focus, Mapping) and not focus):
        return {}
    per_trace = isinstance(focus, Mapping) and not any(
        isinstance(key, str) for key in focus
    )
    selection_by_trace = focus if per_trace else {index: focus for index in mappings}
    result: dict[int, Any] = {}
    seen_traces: set[int] = set()
    for index, selection in selection_by_trace.items():
        message = "Focus keys must be linked trace indices."
        trace_index = strict_index(index, message)
        if trace_index not in mappings:
            raise ValueError(message)
        if trace_index in seen_traces:
            raise ValueError(f"Duplicate focus trace index {trace_index}.")
        seen_traces.add(trace_index)
        if per_trace and selection is None:
            continue
        try:
            result[trace_index] = normalize_selections(selection, viewer._library_atoms)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid focus selections: {error}") from error
    return result


class LinkedView:
    """Displayable side-by-side Plotly graph and `MolView` trajectory.

    Clicking a point on any linked `scatter` or `scattergl` trace pauses
    playback and seeks to that frame, while red marker rings track
    `viewer.displayed_frame` during playback.

    Args:
        figure: A Plotly `Figure` or `FigureWidget` containing at least one
            `scatter` or `scattergl` trace with explicit 1D `x` and `y` data.
            A copy is wrapped as `self.figure` (`FigureWidget`).
        viewer: A trajectory `MolView` (from `from_mdanalysis`, `from_mdtraj`,
            or a native file pair). Creating a new `LinkedView` on a viewer
            closes any previously attached `LinkedView`.
        frames: Source trajectory frame IDs per plotted point. When `None`,
            links every `scatter` / `scattergl` trace 1-to-1 against
            `viewer.frame_indices`. Pass a sequence for shared custom frame
            IDs, or `{trace_index: frame_ids}` for per-trace sampling.
        widths: Two positive relative column widths `(plot_width, viewer_width)`.
        focus: Optional `Selection` (or `{trace_index: Selection | None}`)
            framed in the camera when clicking a point on the plot. Normal
            playback and scrubbing preserve the camera.
    """

    viewer: MolView
    """The linked trajectory `MolView` instance."""
    figure: FigureWidget
    """The owned Plotly `FigureWidget` copy displayed beside `viewer`."""

    def __init__(
        self,
        figure: Figure | FigureWidget,
        viewer: MolView,
        *,
        frames: Optional[
            Iterable[SupportsIndex] | Mapping[int, Iterable[SupportsIndex]]
        ] = None,
        widths: Sequence[float] = (1, 1),
        focus: Selection | Mapping[int, Optional[Selection]] | None = None,
    ) -> None:
        try:
            import plotly.graph_objects as go
        except ImportError as error:
            raise ImportError("Install anymol[plotly] to use LinkedView.") from error
        if not isinstance(figure, (go.Figure, go.FigureWidget)):
            raise TypeError("`figure` must be a Plotly Figure or FigureWidget.")
        widths_message = "`widths` must contain two finite, positive numbers."
        try:
            checked_widths = tuple(
                int(v) if (v := positive_number(w, widths_message)).is_integer() else v
                for w in widths
            )
        except TypeError:
            raise ValueError(widths_message) from None
        if len(checked_widths) != 2:
            raise ValueError(widths_message)
        mappings = _frame_mappings(figure, viewer, frames)
        focus_mappings = _focus_mappings(focus, mappings, viewer)

        previous = getattr(viewer, "_active_linked_view", None)
        if previous is not None:
            previous.close()

        self.viewer = viewer
        self._prior_ui_element_id = (
            getattr(viewer.comm, "ui_element_id", None)
            if viewer.comm is not None
            else None
        )
        self.figure = cast("FigureWidget", go.FigureWidget(figure))
        self._widths = checked_widths
        self._layout: Any = None
        self._jupyter_layout: Any = None
        self._jupyter_boxes: tuple[Any, ...] = ()
        self._closed = False
        self._mappings = mappings
        self._focus = focus_mappings
        self._pending_focus: Optional[tuple[int, Any]] = None
        self._pause_seek: Optional[tuple[int, int]] = None
        self._overlays: dict[int, Any] = {}
        self._overlay_indices: list[int] = []
        self._trace_xy: dict[int, tuple[Any, Any]] = {}
        self._last_marker_source_frame: Any = _UNSET
        self._last_marker_points: Optional[tuple[tuple[int, ...], ...]] = None
        self._points_by_frame: dict[int, dict[int, list[int]]] = {}
        self._observers: tuple[tuple[Any, Any], ...] = ()
        self._saved_height = viewer._height

        try:
            height = (
                self.figure.layout.height or _pixels(viewer._height) or _DEFAULT_HEIGHT
            )
            with self.figure.batch_update():
                self.figure.layout.height = height
                for index, trace_frames in mappings.items():
                    self._link_trace(index, trace_frames)
                if self.figure.layout.uirevision is None:
                    self.figure.layout.uirevision = "anymol-linked-view"
            viewer._height = f"{height:g}px"
            observers = (
                (self._on_displayed_frame, "displayed_frame"),
                (self._on_navigation, ["frame", "playing"]),
            )
            registered = []
            try:
                for handler, names in observers:
                    self.viewer.observe(handler, names=names)
                    registered.append((handler, names))
            finally:
                self._observers = tuple(registered)
            viewer._active_linked_view = self
            self._update_markers(viewer.displayed_frame)
            _register_marimo_cleanup(self)
        except BaseException:
            self.close()
            raise

    def _local_frame_for(self, source_frame: int) -> Optional[int]:
        if self.viewer._source["kind"] == "native":
            count = self.viewer.frame_count
            if count and source_frame >= count:
                return None
            return source_frame
        try:
            return self.viewer.frame_indices.index(source_frame)
        except ValueError:
            return None

    def _source_frame_for(self, local_frame: int) -> Optional[int]:
        if local_frame < 0:
            return None
        if self.viewer._source["kind"] == "native":
            count = self.viewer.frame_count
            if count and local_frame >= count:
                return None
            return local_frame
        indices = self.viewer.frame_indices
        return indices[local_frame] if local_frame < len(indices) else None

    def _link_trace(self, index: int, frame_ids: Sequence[int]) -> None:
        import plotly.graph_objects as go

        trace = self.figure.data[index]
        overlay_type = go.Scattergl if trace.type == "scattergl" else go.Scatter
        self.figure.add_trace(
            overlay_type(
                x=[],
                y=[],
                mode="markers",
                showlegend=False,
                name=f"{trace.name or 'Series'} — current frame",
                legendgroup=trace.legendgroup,
                visible=trace.visible,
                xaxis=trace.xaxis,
                yaxis=trace.yaxis,
                hoverinfo="skip",
                marker=dict(
                    size=14,
                    symbol="circle-open",
                    color="#e11d48",
                    line=dict(width=3),
                ),
            )
        )
        overlay_index = len(self.figure.data) - 1
        overlay = self.figure.data[overlay_index]
        self._overlays[index] = overlay
        self._overlay_indices.append(overlay_index)
        self._trace_xy[index] = (trace.x, trace.y)
        trace.on_change(
            lambda _trace, visible: setattr(overlay, "visible", visible), "visible"
        )

        def on_xy_change(_trace: Any, x: Any, y: Any) -> None:
            self._trace_xy[index] = (x, y)
            self._last_marker_source_frame = _UNSET
            self._last_marker_points = None

        trace.on_change(on_xy_change, "x", "y")
        by_frame: dict[int, list[int]] = {}
        for point, frame in enumerate(frame_ids):
            by_frame.setdefault(frame, []).append(point)
        self._points_by_frame[index] = by_frame

        def on_click(_trace: Any, points: Any, _state: Any) -> None:
            if self._closed or not points.point_inds:
                return
            point = points.point_inds[0]
            if not 0 <= point < len(frame_ids):
                return
            local_frame = self._local_frame_for(frame_ids[point])
            if local_frame is not None:
                self._seek_frame(local_frame, self._focus.get(index))

        trace.on_click(on_click)

    def _seek_frame(self, local_frame: int, selections: Any) -> None:
        was_playing = bool(self.viewer.playing)
        self._pending_focus = (local_frame, selections) if selections else None
        with self.viewer.hold_sync():
            self.viewer.pause()
            self.viewer.set_frame(local_frame)
            self._pause_seek = (
                (local_frame, self.viewer._nav_seq) if was_playing else None
            )
        self._focus_if_ready()

    def _on_displayed_frame(self, change: Any) -> None:
        if not self._closed:
            if self._pause_seek is not None and change["new"] == self._pause_seek[0]:
                self._pause_seek = None
            self._update_markers(change["new"])
            self._focus_if_ready()

    def _on_navigation(self, change: Any) -> None:
        if change["name"] == "playing" and change["new"]:
            self._pause_seek = None
            self._pending_focus = None
            return
        if change["name"] == "frame":
            if self._pause_seek is not None:
                target, nav_seq = self._pause_seek
                if self.viewer._nav_seq == nav_seq:
                    if change["new"] != target:
                        self.viewer.set_trait("frame", target)
                    return
                self._pause_seek = None
            if (
                self._pending_focus is not None
                and change["new"] != self._pending_focus[0]
            ):
                self._pending_focus = None

    def _focus_if_ready(self) -> None:
        if self._closed or self._pending_focus is None:
            return
        frame, selections = self._pending_focus
        if (
            self.viewer.displayed_frame == frame
            and self.viewer.frame == frame
            and not self.viewer.playing
        ):
            self._pending_focus = None
            self.viewer.focus(
                "all"
                if selections == "all"
                else cast(Selection, [dict(s) for s in selections])
            )

    def _update_markers(self, local_frame: int) -> None:
        source_frame = self._source_frame_for(local_frame)
        if source_frame == self._last_marker_source_frame:
            return
        if not self._overlays:
            self._last_marker_source_frame = source_frame
            return
        points_per_trace = tuple(
            tuple(self._points_by_frame[index].get(source_frame, ()))
            if source_frame is not None
            else ()
            for index in self._overlays
        )
        self._last_marker_source_frame = source_frame
        if points_per_trace == self._last_marker_points:
            return
        self._last_marker_points = points_per_trace
        xs = []
        ys = []
        for index, points in zip(self._overlays, points_per_trace):
            if points:
                trace_x, trace_y = self._trace_xy[index]
                xs.append([trace_x[point] for point in points])
                ys.append([trace_y[point] for point in points])
            else:
                xs.append([])
                ys.append([])
        self.figure.plotly_restyle({"x": xs, "y": ys}, self._overlay_indices)

    def __repr__(self) -> str:
        viewer_line = repr(self.viewer).splitlines()[0]
        closed = ", closed=True" if self._closed else ""
        return f"LinkedView(traces={len(self._mappings)}, viewer={viewer_line}{closed})"

    def _mime_(self) -> tuple[str, str]:
        if self._closed:
            raise RuntimeError("Cannot display a closed LinkedView.")
        try:
            import marimo as mo
        except ImportError as error:
            raise ImportError(
                "Install marimo to display LinkedView in marimo."
            ) from error

        if self._layout is None:
            if self._prior_ui_element_id is None and self.viewer.comm is not None:
                self._prior_ui_element_id = getattr(
                    self.viewer.comm, "ui_element_id", None
                )
            try:
                from marimo._plugins.ui._impl.from_anywidget import (
                    from_anywidget as wrap_viewer,
                )
            except ImportError:
                wrap_viewer = mo.ui.anywidget
            self._layout = mo.hstack(
                [
                    mo.ui.anywidget(self.figure).style(
                        {
                            "min-width": "300px",
                            "flex": str(self._widths[0]),
                            "overflow": "hidden",
                        }
                    ),
                    wrap_viewer(self.viewer).style(
                        {
                            "min-width": "300px",
                            "flex": str(self._widths[1]),
                            "overflow": "hidden",
                        }
                    ),
                ],
                widths=self._widths,
                align="start",
                wrap=True,
                gap=1,
            )
        return self._layout._mime_()

    def _repr_mimebundle_(self, **kwargs: Any) -> Any:
        if self._closed:
            raise RuntimeError("Cannot display a closed LinkedView.")
        import ipywidgets as widgets

        if self._jupyter_layout is None:
            plot_box = widgets.VBox(
                [self.figure],
                layout=widgets.Layout(
                    flex=f"{self._widths[0]} 1 0px",
                    min_width="300px",
                    overflow="hidden",
                ),
            )
            viewer_box = widgets.VBox(
                [self.viewer],
                layout=widgets.Layout(
                    flex=f"{self._widths[1]} 1 0px",
                    min_width="300px",
                    overflow="hidden",
                ),
            )
            self._jupyter_layout = widgets.HBox(
                [plot_box, viewer_box],
                layout=widgets.Layout(
                    width="100%",
                    flex_flow="row wrap",
                    align_items="flex-start",
                    grid_gap="16px",
                    overflow="visible",
                ),
            )
            self._jupyter_boxes = (plot_box, viewer_box, self._jupyter_layout)
        bundle = dict(self._jupyter_layout._repr_mimebundle_(**kwargs))
        bundle["text/plain"] = repr(self)
        return bundle

    def close(self) -> None:
        """Detach callbacks, close `figure`, and restore `viewer`'s original height without closing `viewer`."""
        if self._closed:
            return
        self._closed = True
        self._pending_focus = None
        self._pause_seek = None
        self._last_marker_source_frame = _UNSET
        self._last_marker_points = None
        self._overlay_indices.clear()
        self._trace_xy.clear()
        if getattr(self.viewer, "_active_linked_view", None) is self:
            self.viewer._active_linked_view = None
        for handler, names in self._observers:
            self.viewer.unobserve(handler, names=names)
        for index in self._mappings:
            if index < len(self.figure.data):
                self.figure.data[index].on_click(None)
        if (
            self._prior_ui_element_id is not None
            and self.viewer.comm is not None
            and hasattr(self.viewer.comm, "ui_element_id")
        ):
            self.viewer.comm.ui_element_id = self._prior_ui_element_id
        self.viewer._height = self._saved_height
        for box in self._jupyter_boxes:
            box.close()
        self._jupyter_boxes = ()
        self._jupyter_layout = None
        self._layout = None
        self.figure.close()
