"""Frame identity and event/lifecycle checks for LinkedView without a browser."""

import sys
import types

import pytest
from test_mdanalysis import _build_synthetic_universe

from anymol import LinkedView, MolView

go = pytest.importorskip("plotly.graph_objects")
callbacks = pytest.importorskip("plotly.callbacks")


def click(panel, trace, *points):
    panel.figure.data[trace]._dispatch_on_click(
        callbacks.Points(point_inds=list(points)), callbacks.InputDeviceState()
    )


def trajectory_view(n_frames=6):
    universe, _ = _build_synthetic_universe(n_atoms=1, n_frames=n_frames)
    return MolView.from_mdanalysis(universe, preload=True)


@pytest.fixture
def view():
    widget = trajectory_view()
    yield widget
    widget.close()


def test_original_frames_click_and_rendered_marker():
    universe, _ = _build_synthetic_universe(n_atoms=2, n_frames=6)
    view = MolView.from_mdanalysis(universe, step=-2)
    frames = [5, 3, 1]
    assert list(view.frame_indices) == frames
    with pytest.raises(AttributeError):
        view.frame_indices = range(3)
    figure = go.Figure(go.Scatter(x=[100 + i for i in frames], y=frames))
    panel = LinkedView(figure, view, frames=frames, focus=[universe.atoms[[1]]])
    try:
        view.play()
        click(panel, 0, 2)
        assert not view.playing
        assert view.frame == 2
        assert not panel.figure.data[1].x  # A request isn't a displayed frame.
        view.set_state({"displayed_frame": 2})
        assert view._focus["selections"] == [{"atom_index": [1]}]
        assert list(panel.figure.data[1].x) == [101]
        assert list(panel.figure.data[1].y) == [1]
        view.set_state({"displayed_frame": 0})
        assert list(panel.figure.data[1].y) == [5]
        assert len(figure.data) == 1
        assert figure.data[0].legendgroup is None
        assert view._controls is True
        assert view._height == "450px" and panel.figure.layout.height == 450
    finally:
        panel.close()
        view.close()


def test_native_and_mdtraj_trajectories_work_with_linked_view():
    native = MolView(content="MODEL\n", format="psf", trajectory_content=b"XTC")
    fig = go.Figure(go.Scatter(x=[0, 1, 2], y=[10, 20, 30]))
    panel = LinkedView(fig, native)
    try:
        assert panel._mappings == {0: (0, 1, 2)}
        click(panel, 0, 2)
        assert native.frame == 2
        native._native_frame_count = 3
        native.set_state({"displayed_frame": 2})
        assert list(panel.figure.data[1].x) == [2]
        assert list(panel.figure.data[1].y) == [30]
    finally:
        panel.close()
        native.close()

    md = pytest.importorskip("mdtraj")
    np = pytest.importorskip("numpy")
    top = md.Topology()
    chain = top.add_chain()
    res = top.add_residue("ALA", chain, resSeq=1)
    top.add_atom("CA", md.element.carbon, res)
    traj = md.Trajectory(np.zeros((4, 1, 3), dtype=np.float32), top)
    mdt_view = MolView.from_mdtraj(traj, start=1, stop=4, preload=True)
    mdt_panel = LinkedView(fig, mdt_view)
    try:
        assert mdt_panel._mappings == {0: (1, 2, 3)}
        click(mdt_panel, 0, 1)
        assert mdt_view.frame == 1
    finally:
        mdt_panel.close()
        mdt_view.close()


def test_sparse_multitrace_repeated_frames_and_legend_items(view):
    figure = go.Figure(
        [
            go.Scatter(x=[4, 2, 9], y=[1, 2, 3], legendgroup="user-group"),
            go.Bar(x=[0], y=[7]),
            go.Scattergl(x=[1, 7], y=[4, 5]),
        ]
    )
    figure.update_layout(legend_groupclick="toggleitem", uirevision="user-revision")
    panel = LinkedView(figure, view, frames={0: [4, 2, 4], 2: [0, 2]})
    try:
        click(panel, 2, 1)
        assert view.frame == 2
        click(panel, 0)
        click(panel, 0, 3)
        assert view.frame == 2
        assert view._focus["revision"] == 0
        view.set_state({"displayed_frame": 2})
        assert list(panel.figure.data[3].x) == [2]
        assert list(panel.figure.data[4].x) == [7]
        view.set_state({"displayed_frame": 4})
        assert list(panel.figure.data[3].x) == [4, 9]
        assert not panel.figure.data[4].x
        view.set_state({"displayed_frame": 5})
        assert not panel.figure.data[3].x
        view.set_state({"displayed_frame": -1})
        assert not panel.figure.data[4].x
        panel.figure.data[0].visible = "legendonly"
        assert panel.figure.data[3].visible == "legendonly"
        assert panel.figure.data[0].legendgroup == "user-group"
        assert panel.figure.layout.uirevision == "user-revision"
    finally:
        panel.close()


def test_invalid_inputs_are_rejected(view, monkeypatch):
    figure = go.Figure(go.Scatter(x=[0, 1], y=[2, 3]))
    for frames in [[0], [0, 6], [0.0, 1], {}, {9: [0, 1]}]:
        with pytest.raises(ValueError):
            LinkedView(figure, view, frames=frames)
    for focus in [{1: [{"resid": 7}]}, {True: "all"}, ["protein"], {0: {}}]:
        with pytest.raises(ValueError, match="[Ff]ocus|empty"):
            LinkedView(figure, view, frames=[0, 1], focus=focus)
    with pytest.raises(ValueError, match="1D"):
        LinkedView(
            go.Figure(go.Scatter(x=[[0, 1], [2, 3]], y=[[1, 2], [3, 4]])),
            view,
            frames=[0, 1],
        )
    view._frame_indices = range(0, 12, 2)
    with pytest.raises(ValueError, match="absent"):
        LinkedView(figure, view, frames=[0, 3])
    with pytest.raises(ValueError, match="scatter"):
        LinkedView(go.Figure(go.Bar(x=[0], y=[1])), view, frames={0: [0]})
    with pytest.raises(ValueError, match="explicit"):
        LinkedView(go.Figure(go.Scatter(y=[0, 1])), view, frames=[0, 2])
    with pytest.raises(TypeError, match="Figure"):
        LinkedView({}, view, frames=[0])

    structure_only = MolView(pdb_id="1qyn")
    try:
        with pytest.raises(ValueError, match="trajectory"):
            LinkedView(figure, structure_only, frames=[0, 2])
    finally:
        structure_only.close()

    with pytest.raises(TypeError, match="MolView"):
        LinkedView(figure, object(), frames=[0, 2])

    for widths in [(1,), (1, 0), (True, True), ("1", "2")]:
        with pytest.raises(ValueError, match="widths"):
            LinkedView(figure, view, frames=[0, 2], widths=widths)
    monkeypatch.setitem(sys.modules, "plotly.graph_objects", None)
    with pytest.raises(ImportError, match=r"anymol\[plotly\]"):
        LinkedView(figure, view, frames=[0, 2])


def test_close_detaches_without_closing_viewer(view):
    figure = go.FigureWidget(go.Scatter(x=[0, 1], y=[3, 4]))
    view._height = "600px"
    try:
        panel = LinkedView(figure, view, frames=[0, 1])
        assert panel.figure.layout.height == 600 and figure.layout.height is None
        panel.close()
        panel.close()
        click(panel, 0, 1)
        assert view.frame == 0
        assert not view._trait_notifiers["displayed_frame"]["change"]
        assert not view._trait_notifiers["frame"]["change"]
        assert view.comm is not None and figure.comm is not None
        assert view._controls and view._height == "600px"
        override = LinkedView(
            go.Figure(go.Scatter(x=[0, 1], y=[3, 4]), layout={"height": 320}),
            view,
            frames=[0, 1],
            focus={},
        )
        assert view._height == "320px" and override.figure.layout.height == 320
        assert override._focus == {}
        override.close()
        assert view._height == "600px"
    finally:
        figure.close()


def test_display_embeds_plot_and_viewer_once(view, monkeypatch):
    pytest.importorskip("marimo")
    from marimo._plugins.ui._impl.from_anywidget import from_anywidget

    standalone = from_anywidget(view)
    view.comm.ui_element_id = standalone._id
    initial_ui_id = standalone._id
    figure = go.Figure(go.Scatter(x=[0], y=[3]), layout={"height": 300})
    panel = LinkedView(figure, view, frames=[0], widths=(2, 1))
    try:
        assert view._height == "300px"
        mimetype, html = panel._mime_()
        assert getattr(view.comm, "ui_element_id", None) == initial_ui_id
        layout = panel._layout
        assert mimetype == "text/html"
        for widget in (panel.figure, view):
            assert widget.model_id in html
        assert "min-width:300px;flex:2" in html and "min-width:300px;flex:1" in html
        assert panel._mime_() == (mimetype, html)
        assert panel._layout is layout

        monkeypatch.setitem(sys.modules, "marimo", None)
        bundle = panel._repr_mimebundle_()
        jupyter_layout = panel._jupyter_layout
        assert "application/vnd.jupyter.widget-view+json" in bundle
        assert "text/html" not in bundle
        assert (
            bundle["application/vnd.jupyter.widget-view+json"]["model_id"]
            == jupyter_layout.model_id
        )
        plot_box, viewer_box = jupyter_layout.children
        assert plot_box.children == (panel.figure,)
        assert viewer_box.children == (view,)
        assert plot_box.layout.flex == "2 1 0px"
        assert viewer_box.layout.flex == "1 1 0px"
        assert panel._repr_mimebundle_() == bundle
        assert panel._jupyter_layout is jupyter_layout
        boxes = panel._jupyter_boxes

        panel_no_mo = LinkedView(figure, view, frames=[0])
        assert panel._closed
        assert all(box.comm is None for box in boxes)
        assert view.comm is not None
        with pytest.raises(ImportError, match="Install marimo"):
            panel_no_mo._mime_()
        panel_no_mo.close()
        assert getattr(view.comm, "ui_element_id", None) == initial_ui_id
        assert view._controls and view._height == "auto"
    finally:
        panel.close()


def test_marimo_cell_disposal_cleans_up(view, monkeypatch):
    pytest.importorskip("marimo")
    import marimo._runtime.context as context

    from anymol import _sources

    items = []
    monkeypatch.setattr(
        context,
        "get_context",
        lambda: types.SimpleNamespace(
            cell_lifecycle_registry=types.SimpleNamespace(add=items.append)
        ),
    )
    panel = LinkedView(go.Figure(go.Scatter(x=[0], y=[2])), view, frames=[0])
    assert len(items) == 1
    assert items[0].dispose(None, deletion=False)
    assert panel._closed
    assert not view._trait_notifiers["displayed_frame"]["change"]

    universe, _ = _build_synthetic_universe(n_atoms=2, n_frames=4)
    cell_view = MolView.from_mdanalysis(universe)
    url = cell_view._source["frames_url"]
    provider = cell_view._trajectory_provider
    assert len(items) == 2
    assert provider is not None and provider._source._xyz is not None
    if url is not None:
        assert _sources._token(url) in _sources._streams
    assert items[1].dispose(None, deletion=False)
    assert provider._source._xyz is None
    assert cell_view.comm is None
    if url is not None:
        assert _sources._token(url) not in _sources._streams


def test_focus_follows_the_clicked_series_once_its_frame_renders(view, monkeypatch):
    view._frame_indices = range(11, -1, -2)  # 11, 9, 7, 5, 3, 1
    first = {"resid": 7}
    second = [{"resid_range": [20, 30]}]
    calls = []
    monkeypatch.setattr(view, "focus", calls.append)
    figure = go.Figure(
        [
            go.Scatter(x=[0, 1], y=[3, 4]),
            go.Scatter(x=[0, 1], y=[5, 6]),
            go.Scatter(x=[0], y=[7]),
        ]
    )
    panel = LinkedView(
        figure,
        view,
        frames={0: [11, 7], 1: [9, 7], 2: [1]},
        focus={0: first, 1: second},
    )
    try:
        view.play()
        click(panel, 0, 1)
        assert not view.playing and view.frame == 2
        view.set_state({"displayed_frame": 0})
        assert calls == []
        view.set_state({"displayed_frame": 2})
        assert calls == [[first]]
        click(panel, 1, 1)
        assert calls == [[first], second]
        click(panel, 1, 0)
        click(panel, 0, 0)
        view.set_state({"displayed_frame": 1})
        assert len(calls) == 2
        view.set_state({"displayed_frame": 0})
        assert calls[2:] == [[first]]
        click(panel, 1, 0)
        view.set_frame(3)
        view.set_frame(1)
        view.set_state({"displayed_frame": 1})
        click(panel, 1, 1)
        view.play()
        view.pause()
        view.set_state({"displayed_frame": 2})
        click(panel, 0, 0)
        click(panel, 2, 0)
        view.set_state({"displayed_frame": 0})
        view.set_state({"displayed_frame": 5})
        assert len(calls) == 3
        view.play()
        view.set_state({"frame": 3})
        view.set_state({"displayed_frame": 3})
        assert view.playing and len(calls) == 3
        click(panel, 0, 1)
        panel.close()
        view.set_state({"displayed_frame": 2})
        assert len(calls) == 3
    finally:
        panel.close()


def test_default_frames_repr_and_closed_lifecycle_guards():
    np = pytest.importorskip("numpy")

    universe, _ = _build_synthetic_universe(n_atoms=2, n_frames=4)
    sliced = MolView.from_mdanalysis(universe, start=1, stop=4, height="480PX")
    try:
        fig = go.Figure(
            [
                go.Scatter(x=[10, 20, 30], y=[1.0, 2.0, 3.0]),
                go.Scatter(x=[10, 20, 30], y=[4.0, 5.0, 6.0]),
            ]
        )
        panel = LinkedView(
            fig,
            sliced,
            focus={0: None, 1: universe.atoms[[0]]},
        )
        assert isinstance(panel, LinkedView)
        assert sliced._height == "480px"
        assert panel._mappings == {0: (1, 2, 3), 1: (1, 2, 3)}
        assert repr(panel).startswith("LinkedView(traces=2, viewer=MolView(")
        bundle = panel._repr_mimebundle_()
        assert bundle["text/plain"] == repr(panel)

        click(panel, 0, 2)
        sliced.set_state({"displayed_frame": 2})
        assert sliced._focus["revision"] == 0
        click(panel, 1, 2)
        assert sliced._focus["selections"] == [{"atom_index": [0]}]

        all_panel = LinkedView(fig, sliced, focus="all")
        sliced.play()
        click(all_panel, 0, 0)
        assert not sliced.playing and sliced.frame == 0
        sliced.set_state({"frame": 2})  # stale in-flight browser playback update
        assert sliced.frame == 0
        sliced.set_state({"displayed_frame": 0})
        assert sliced._focus["selections"] == "all"
        all_panel.close()

        with pytest.raises(ValueError, match="pass `frames` explicitly"):
            LinkedView(go.Figure(go.Scatter(x=[0, 1], y=[1, 2])), sliced)
        with pytest.raises(TypeError, match="frames"):
            LinkedView(
                go.Figure(go.Scatter(x=[0, 1, 2], y=[1, 2, 3])),
                sliced,
                frames=b"\x01\x02\x03",
            )
        with pytest.raises(ValueError, match="zero-based integers"):
            LinkedView(fig, sliced, frames=[1.0, 2.0, 3.0])

        arr_panel = LinkedView(
            go.Figure(go.Scatter(x=[0, 1], y=[1, 2])),
            sliced,
            frames=np.array([1, 3]),
        )
        assert arr_panel._mappings == {0: (1, 3)}

        sliced.close()
        assert arr_panel._closed
        assert "closed=True" in repr(arr_panel)
        with pytest.raises(RuntimeError, match="closed"):
            arr_panel._repr_mimebundle_()
        with pytest.raises(ValueError, match="closed viewer"):
            LinkedView(fig, sliced)
    finally:
        sliced.close()
