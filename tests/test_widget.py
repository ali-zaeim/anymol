import copy
import errno
import http.client
import importlib.util
import io
import json
import pathlib
import re
import subprocess
import sys
import typing
from urllib.parse import urlparse

import pytest
import traitlets

from anymol import LinkedView, MolView, _scene, _sources
from anymol.types import (
    Interaction,
    InteractionKinds,
    Measurement,
    Representation,
    Within,
)

NATIVE = {"content": "MODEL\n", "format": "psf", "trajectory_content": b"XTC"}
BCIF = b"\x83\xff\x00BinaryCIF"


def _loopback_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Perform an HTTP request against `_sources`, falling back to `_Handler` if sandbox blocks TCP connect."""
    parsed = urlparse(url)
    req_headers = headers or {}
    try:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5)
        try:
            conn.putrequest(method, parsed.path)
            for k, v in req_headers.items():
                conn.putheader(k, v)
            conn.endheaders()
            res = conn.getresponse()
            body = res.read()
            return (
                res.status,
                {k.lower(): v for k, v in res.getheaders()},
                body,
            )
        finally:
            conn.close()
    except OSError as exc:
        if getattr(exc, "errno", None) not in (errno.EPERM, errno.EACCES):
            raise

    # Sandbox blocked loopback connect(): exercise `_sources._Handler` directly.
    header_lines = "".join(f"{k}: {v}\r\n" for k, v in req_headers.items())
    raw_req = f"{method} {parsed.path} HTTP/1.1\r\nHost: 127.0.0.1\r\n{header_lines}\r\n".encode(
        "latin-1"
    )
    out = io.BytesIO()

    class _MockSocket:
        def makefile(self, mode: str, *_args: object) -> io.BytesIO:
            return io.BytesIO(raw_req) if "r" in mode else out

        def sendall(self, data: bytes) -> None:
            out.write(data)

        def sendfile(
            self, file: io.BufferedReader, offset: int = 0, count: int | None = None
        ) -> int:
            if offset:
                file.seek(offset)
            chunk = file.read() if count is None else file.read(count)
            out.write(chunk)
            return len(chunk)

    handler = _sources._Handler.__new__(_sources._Handler)
    handler.rfile = io.BytesIO(raw_req)
    handler.wfile = out
    handler.connection = _MockSocket()
    handler.client_address = ("127.0.0.1", 0)
    handler.server = None
    handler.close_connection = True
    handler.raw_requestline = handler.rfile.readline()
    assert handler.parse_request()
    getattr(handler, f"do_{method}")()

    raw_resp = out.getvalue()
    head_bytes, _, body = raw_resp.partition(b"\r\n\r\n")
    lines = head_bytes.decode("latin-1").split("\r\n")
    status = int(lines[0].split()[1])
    resp_headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status, resp_headers, body


def test_constructor_options_and_rejections(tmp_path):
    view = MolView(
        **NATIVE,
        show_playback=False,
        height=" 300px ",
        background=" Transparent ",
    )
    assert view._controls is False and view._height == "300px"
    assert view._background == "transparent"
    view.set_background("#112233")
    assert view._background == 0x112233
    view.set_background(None)
    assert view._background is None
    assert MolView(pdb_id=" PDB_00001QYN ")._source == {
        "kind": "pdb",
        "id": "pdb_00001qyn",
    }
    assert repr(view) == (
        "MolView(format='psf', trajectory_format='xtc', frames=0, frame=0, "
        "status='pending', representations=['Mol* defaults'])"
    )
    assert MolView(show_panels=True)._show_panels is True

    model = tmp_path / "model.pdb"
    model.write_text("ATOM\nEND\n")
    pos_view = MolView(model)
    assert pos_view._source["kind"] == "structure"
    assert pos_view._source["model"]["format"] == "pdb"
    pos_view.close()

    missing = tmp_path / "missing.pdb"
    served = dict(_sources._files)
    for args, options, error, match in [
        ((), {"show_playback": "molstar"}, TypeError, "show_playback"),
        ((), {"show_panels": "yes"}, TypeError, "show_panels"),
        ((), {"width": ""}, ValueError, "width"),
        ((), {"pdb_id": 1234}, ValueError, "pdb_id"),
        ((), {"pdb_id": "1qyn.cif"}, ValueError, "pdb_id"),
        ((), {"pdb_id": "../1qyn"}, ValueError, "pdb_id"),
        ((), {"background": True}, TypeError, "Background"),
        ((), {"background": "not-a-color"}, ValueError, "Background"),
        ((model,), {"content": "ATOM\n"}, ValueError, "at most one"),
        ((), {"pdb_id": "4hhb", "content": "ATOM\n"}, ValueError, "at most one"),
        ((), {"pdb_id": "4hhb", "format": "pdb"}, ValueError, "pdb_id"),
        ((), {"format": "pdb"}, ValueError, "`topology` or `content`"),
        ((), {"content": model, "format": "pdb"}, TypeError, "`topology`"),
        ((model,), {"trajectory_content": model}, TypeError, "`trajectory`"),
        (
            (model,),
            {"trajectory": model, "trajectory_content": b"XTC"},
            ValueError,
            "at most one",
        ),
        ((missing,), {}, FileNotFoundError, "File not found"),
        ((tmp_path,), {}, ValueError, "not a regular file"),
        # Model is served before trajectory fails; its registration is cleaned up.
        ((model,), {"trajectory": missing}, FileNotFoundError, "File not found"),
        ((), {"content": "data_demo\n#\n", "format": "bcif"}, ValueError, "bytes-like"),
        ((), {"content": "", "format": "pdb"}, ValueError, "empty"),
        ((), {"content": b"", "format": "bcif"}, ValueError, "empty"),
        ((), {"content": 123, "format": "pdb"}, TypeError, "bytes-like"),
        ((), {"content": "ATOM\nEND\n", "format": ""}, ValueError, "`format`"),
        ((), {"content": "ATOM\nEND\n", "format": 123}, ValueError, "`format`"),
        (
            (),
            {"content": "ATOM\nEND\n", "format": "unknown"},
            ValueError,
            "Unknown `format`",
        ),
        (
            (),
            {"content": "PSF\n\n", "format": "psf"},
            ValueError,
            "provide `trajectory` or `trajectory_content`",
        ),
        ((), {**NATIVE, "trajectory_format": ""}, ValueError, "`trajectory_format`"),
        ((), {**NATIVE, "trajectory_format": 123}, ValueError, "`trajectory_format`"),
        (
            (),
            {**NATIVE, "trajectory_format": "unknown"},
            ValueError,
            "Unknown `trajectory_format`",
        ),
    ]:
        with pytest.raises(error, match=match):
            MolView(*args, **options)
    assert _sources._files == served
    view.close()


def test_frame_navigation_and_playback():
    with pytest.raises(ValueError, match="require a trajectory"):
        MolView(pdb_id="1qyn").set_frame(0)
    view = MolView(**NATIVE)
    with pytest.raises(traitlets.TraitError, match="read-only"):
        view.frame = 1
    view.set_frame(5)
    view.step_frame(loop=True)
    assert view.frame == 6 and view.frame_count == 0
    view._native_frame_count = 3
    assert view.frame_count == 3
    view.set_frame(1)
    view.step_frame()
    view.step_frame()
    assert view.frame == 2, "stepping stops at the last frame"
    view.step_frame(loop=True)
    assert view.frame == 0
    view.step_frame(-1, loop=True)
    assert view.frame == 2
    view.step_frame(-1)
    assert view.frame == 1

    view.play()
    assert view.playing and view._playback_interval_ms == 1000 / 30
    view.play(fps=60)
    assert view._playback_interval_ms == 1000 / 60
    view.play(fps=29.97, loop=True)
    assert view._playback_interval_ms == pytest.approx(1000 / 29.97)
    view.pause()
    view.play()
    assert view.playing and view._playback_loop
    assert view._playback_interval_ms == pytest.approx(1000 / 29.97)
    view.play(fps="max")
    assert view._playback_interval_ms == 0
    view.pause()

    view.set_frame(2)
    view.play(loop=False)
    assert view.playing and view.frame == 0 and not view._playback_loop
    view.play(loop=True)
    view.pause()
    for fps in (0, float("nan"), "fast", True, "30"):
        with pytest.raises((TypeError, ValueError), match="`fps`"):
            view.play(fps=fps, loop=False)
    for bad_frame in (True, 1.5, "1"):
        with pytest.raises(ValueError, match="`frame`"):
            view.set_frame(bad_frame)
    for bad_delta in (True, 1.5, "1"):
        with pytest.raises(ValueError, match="`delta`"):
            view.step_frame(bad_delta)
    with pytest.raises(TypeError, match="`loop`"):
        view.step_frame(1, loop="yes")
    with pytest.raises(TypeError, match="`loop`"):
        view.play(loop="yes")
    assert not view.playing and view._playback_loop
    assert view._playback_interval_ms == 0
    view.close()


@pytest.mark.parametrize(
    "name, data, format, expected",
    [
        ("structure.pdb", b"ATOM\n", None, ("pdb", False)),
        ("structure.BCIF", BCIF, None, ("mmcif", True)),
        ("structure.pdb", b"ATOM\n", "pqr", ("pqr", False)),
        ("structure.dat", b"ATOM\n", None, ("mmcif", False)),
        ("structure.cif", BCIF, "bcif", ("mmcif", True)),
        ("structure.bcif", b"data_demo\n#\n", "mmcif", ("mmcif", False)),
        (None, memoryview(BCIF), "BCIF", ("mmcif", True)),
        (None, b"data_demo\n#\n", None, ("mmcif", False)),
        (None, "ATOM\nEND\n", "pdb", ("pdb", False)),
        (None, "ATOM\nEND\n", "PDB", ("pdb", False)),
        (None, "data_demo\n#\n", "CIFCORE", ("cifCore", False)),
        ("latin1.pdb", b"REMARK \xc5\nATOM\n", None, ("pdb", False)),
    ],
)
def test_source_formats(tmp_path, name, data, format, expected):
    payload = data.encode() if isinstance(data, str) else bytes(data)
    if name is not None:
        file_path = tmp_path / name
        file_path.write_bytes(payload)
        view = MolView(file_path, format=format)
    else:
        view = MolView(content=data, format=format)
    try:
        assert view._source["kind"] == "structure"
        model = view._source["model"]
        assert (model["format"], model["binary"]) == expected
        actual_bytes = (
            model["data"]
            if "data" in model
            else _sources.embedded_files(view._source)["model"]["data"]
        )
        assert actual_bytes == payload
    finally:
        view.close()


def test_served_files_comm_fallback_and_frame_server(tmp_path, monkeypatch):
    topology, trajectory = tmp_path / "system.psf", tmp_path / "frames.dcd"
    topology.write_text("MODEL")
    trajectory.write_bytes(b"\x00\x01")
    view = MolView(topology, trajectory=trajectory)
    sent = []
    view._send = lambda message, buffers=None: sent.append((message, buffers))
    assert view._source["kind"] == "native"
    assert view._source["model"]["format"] == "psf"
    assert view._source["coordinates"]["format"] == "dcd"
    assert view._source["coordinates"]["binary"] is True
    assert view._controls is True

    urls = [view._source[key]["url"] for key in ("model", "coordinates")]
    fetched = []
    for url in urls:
        status, headers, body = _loopback_request(url)
        assert status == 200
        assert headers.get("x-anymol-file") == "1"
        fetched.append(body)
    assert fetched == [b"MODEL", b"\x00\x01"]

    # Remote kernel fallback embeds bytes via binary comm buffers when _file_request=True.
    view._file_request = True
    message, buffers = sent[-1]
    transported = dict(zip(map(tuple, message["buffer_paths"]), map(bytes, buffers)))
    assert transported == {
        ("_source", "model", "data"): b"MODEL",
        ("_source", "coordinates", "data"): b"\x00\x01",
    }
    view.close()

    closed = MolView(topology, trajectory=trajectory)
    closed_url = closed._source["model"]["url"]
    closed.close()
    for url in [*urls, closed_url]:
        status, _, _ = _loopback_request(url)
        assert status == 404

    class StreamOwner:
        def read(self, frame_part):
            if frame_part == "bad":
                raise RuntimeError("corrupt frame: \udcff")
            return memoryview(b"\x00\x00\x80?")

    owner = StreamOwner()
    frames_url = _sources.serve_frames(owner.read)
    status_ok, headers_ok, body_ok = _loopback_request(f"{frames_url}/0")
    assert status_ok == 200 and headers_ok.get("x-anymol-frame") == "1"
    assert body_ok == b"\x00\x00\x80?"

    status_err, headers_err, body_err = _loopback_request(f"{frames_url}/bad")
    assert status_err == 500 and headers_err.get("x-anymol-error") == "1"
    assert b"corrupt frame: \\udcff" in body_err

    _sources.release_url(frames_url)
    status_404, _, _ = _loopback_request(f"{frames_url}/0")
    assert status_404 == 404

    # Token-gated CORS/PNA and GET Content-Length request-smuggling rejection.
    sample = tmp_path / "confidential_name.pdb"
    sample.write_bytes(b"ATOM\n")
    served_url = _sources.serve_file(sample)
    try:
        assert "confidential_name" not in served_url
        bad_opt_status, bad_opt_headers, _ = _loopback_request(
            served_url.replace(_sources._token(served_url), "wrong-token"),
            method="OPTIONS",
        )
        assert bad_opt_status == 404
        assert "access-control-allow-origin" not in bad_opt_headers

        ok_opt_status, ok_opt_headers, _ = _loopback_request(
            served_url,
            method="OPTIONS",
            headers={"Access-Control-Request-Headers": "X-Custom"},
        )
        assert ok_opt_status == 204
        assert ok_opt_headers.get("access-control-allow-origin") == "*"
        assert ok_opt_headers.get("access-control-allow-private-network") == "true"
        assert ok_opt_headers.get("access-control-allow-headers") == "X-Custom"

        smuggle_status, _, _ = _loopback_request(
            served_url, method="GET", headers={"Content-Length": "4"}
        )
        assert smuggle_status == 400
    finally:
        _sources.release_url(served_url)

    # Deleted served file reports viewer_error, releases remaining served files, and keeps status='error'.
    baseline = set(_sources._files)
    missing_traj = tmp_path / "deleted.dcd"
    missing_traj.write_bytes(b"\x00\x01")
    broken = MolView(topology, trajectory=missing_traj)
    missing_traj.unlink()
    broken._file_request = True
    assert broken._file_request is False
    assert broken.status == "error"
    assert "no longer available" in broken.viewer_error["error"]
    assert "timestamp" in broken.viewer_error
    assert set(_sources._files) == baseline
    broken.set_representations({"selection": "all", "type": "cartoon"})
    assert broken.status == "error"
    broken.close()

    # Restricted environments that cannot bind loopback fall back to inline bytes.
    monkeypatch.setattr(
        _sources,
        "serve_file",
        lambda _path: (_ for _ in ()).throw(PermissionError("Operation not permitted")),
    )
    dump = tmp_path / "frames.lammpstrj"
    dump.write_text("ITEM: TIMESTEP\n0\n")
    inline = MolView(topology, trajectory=dump, trajectory_format="LAMMPSTRJ")
    try:
        assert inline._source == {
            "kind": "native",
            "model": {"data": b"MODEL", "format": "psf", "binary": False},
            "coordinates": {
                "data": b"ITEM: TIMESTEP\n0\n",
                "format": "lammpstrj",
                "binary": False,
            },
        }
    finally:
        inline.close()
    monkeypatch.undo()

    # Oversized inline files raise a clear ValueError before allocating multi-GB buffers.
    monkeypatch.setattr(_sources, "_MAX_INLINE_BYTES", 2)
    monkeypatch.setattr(
        _sources,
        "serve_file",
        lambda _path: (_ for _ in ()).throw(PermissionError("blocked")),
    )
    with pytest.raises(ValueError, match="inline transport limit"):
        MolView(sample)


@pytest.mark.parametrize(
    "kind,count",
    [
        ("label", 1),
        ("distance", 2),
        ("angle", 3),
        ("dihedral", 4),
        ("orientation", 3),
        ("plane", 3),
    ],
)
def test_measurements_keep_common_styles_and_raw_options(kind, count):
    view = MolView()
    selections = [{"resid": i + 1, "atom_name": "CA"} for i in range(count)]
    single = kind in {"label", "orientation", "plane"}
    params = {"visualParams": {"alpha": 0.9, "quality": "high"}}
    if kind not in {"orientation", "plane"}:
        params["labelParams"] = {"textColor": 0xABCDEF}
    original = copy.deepcopy(params)
    view.set_measurements(
        {
            "type": kind,
            "selection": selections,
            "color": "#123456",
            "size": 2,
            "opacity": 0.5,
            "params": params,
        }
    )
    [payload] = view._measurements["items"]
    assert payload["selections"] == (
        [selections] if single else [[point] for point in selections]
    )
    options = payload["params"]
    assert options["visualParams"]["alpha"] == 0.5
    assert options["visualParams"]["quality"] == "high"
    if kind == "label":
        assert options["labelParams"] == {"textColor": 0x123456, "textSize": 2}
    elif kind == "distance":
        assert options["lineParams"] == {"linesColor": 0x123456, "linesSize": 2}
    else:
        assert options["visualParams"]["color"] == 0x123456
        if kind in {"orientation", "plane"}:
            assert options["visualParams"]["scaleFactor"] == 2
        else:
            assert options["lineParams"]["linesSize"] == 2
    assert params == original
    if "labelParams" in params:
        params["labelParams"]["textColor"] = 0x000000
        assert payload["params"]["labelParams"]["textColor"] == (
            0x123456 if kind == "label" else 0xABCDEF
        )


def test_measurements_replace_earlier_calls_and_reject_invalid_entries():
    view = MolView()
    selection = {"resid": 1}
    label = {
        "type": "label",
        "selection": selection,
        "text": "Hello",
        "params": {"labelParams": {"customText": "old"}},
    }
    distance = {"type": "distance", "selection": [selection, selection]}
    view.set_measurements([label, distance])
    assert [item["params"] for item in view._measurements["items"]] == [
        {"customText": "Hello", "labelParams": {"customText": "Hello"}},
        {},
    ]
    view.set_measurements(distance)
    view.set_measurements(distance)
    assert [item["type"] for item in view._measurements["items"]] == ["distance"]
    assert view._measurements["revision"] == 3
    before = view._measurements
    for entry, match in [
        ({**label, "color": "reddish"}, "reddish"),
        ({"type": "ruler", "selection": selection}, "ruler"),
        ({"type": "label", "selections": [selection]}, "Unknown measurement keys"),
        ({"type": "distance", "selection": selection}, "`selection`"),
        ({"type": "angle", "selection": [selection] * 2}, "`selection`"),
        ({"type": "plane", "selection": selection, "text": "x"}, "`text`"),
        ({**distance, "size": 0}, "`size`"),
        ({**distance, "opacity": 2}, "`opacity`"),
        ({**label, "params": {"lineParams": {}}}, "lineParams"),
        ({**distance, "params": {"lineParams": {"dashlength": 1}}}, "dashlength"),
    ]:
        with pytest.raises((TypeError, ValueError), match=match):
            view.set_measurements([distance, entry])
    with pytest.raises(TypeError, match="Measurement `text`"):
        view.set_measurements({**label, "text": 123})
    assert view._measurements == before


def test_interactions_normalize_kinds_replace_earlier_calls_and_reject_invalid_entries():
    view = MolView()
    ligand = {"resname": "LIG"}
    criteria = {"distance_max": 3, "water": True}
    view.set_interactions(
        [
            {"selection": ligand},
            {"selection": "all", "partner": ligand, "kinds": ("ionic",)},
            {"selection": ligand, "kinds": {"hydrogen-bonds": criteria}},
        ]
    )
    criteria["water"] = False
    assert view._interactions["items"] == [
        {"selection": [ligand], "partner": "all", "kinds": None},
        {"selection": "all", "partner": [ligand], "kinds": {"ionic": {}}},
        {
            "selection": [ligand],
            "partner": "all",
            "kinds": {"hydrogen-bonds": {"distanceMax": 3.0, "water": True}},
        },
    ]
    previous = view._interactions
    view.set_interactions(view.get_scene()["interactions"])
    assert view._interactions["items"] == previous["items"]
    assert view._interactions["revision"] == previous["revision"] + 1
    before = view._interactions
    for entry, error, match in [
        ({"partner": ligand}, ValueError, "selection"),
        ({"selection": None}, TypeError, "[Ss]election"),
        ({"selection": {}}, ValueError, "empty"),
        ({"selection": "all", "partner": None}, TypeError, "[Ss]election"),
        ({"selection": "all", "partner": {}}, ValueError, "empty"),
        ({"selection": ligand, "kinds": "ionic"}, TypeError, "kinds"),
        ({"selection": ligand, "kinds": ["salt-bridges"]}, ValueError, "salt-bridges"),
        ({"selection": ligand, "kinds": {"ionic": 4.0}}, TypeError, "ionic"),
        (
            {"selection": ligand, "kinds": {"ionic": {"angle_max": 30}}},
            ValueError,
            "angle_max",
        ),
        (
            {"selection": ligand, "kinds": {"ionic": {"distanceMax": 4}}},
            ValueError,
            "distanceMax",
        ),
        (
            {"selection": ligand, "kinds": {"ionic": {"distance_max": "4"}}},
            TypeError,
            "distance_max",
        ),
        (
            {"selection": ligand, "kinds": {"ionic": {"distance_max": -1}}},
            ValueError,
            "non-negative",
        ),
        (
            {"selection": ligand, "kinds": [{}]},
            ValueError,
            "Unknown interaction kind",
        ),
        (
            {"selection": ligand, "kinds": {"hydrogen-bonds": {"water": 1}}},
            TypeError,
            "water",
        ),
    ]:
        with pytest.raises(error, match=match):
            view.set_interactions([{"selection": "all"}, entry])
    assert view._interactions == before


def test_typed_names_match_molstar():
    names_path = pathlib.Path(__file__).parents[1] / "src/anymol/_molstar_names.json"
    names = json.loads(names_path.read_text())
    for rep_type in _scene._REPRESENTATION_TYPES:
        representation = names["representations"][rep_type]
        assert representation["color_theme"] in names["color_themes"]
        assert representation["size_theme"] in names["size_themes"]
    molstar = names["interaction_criteria"]
    kinds = InteractionKinds.__annotations__
    assert kinds.keys() == molstar.keys()
    for kind, criteria in molstar.items():
        assert typing.get_type_hints(kinds[kind]) == {
            _scene._camel_to_snake(name): bool if isinstance(default, bool) else float
            for name, default in criteria.items()
        }


def test_selection_requests_drop_none_and_reject_invalid_entries():
    view = MolView()
    selection = {"chain": "A", "resid": None, "atom_name": "CA"}
    kept = {"chain": "A", "atom_name": "CA"}
    for color in ("#FF0000", " #f00 ", "0xff0000", "rgb(255, 0, 0)", "Red", 0xFF0000):
        view.set_colors(
            [{"selection": selection, "color": color}], non_selected_color=color
        )
        assert view._colors["items"] == [{"selection": [kept], "color": 0xFF0000}]
        assert view._colors["non_selected_color"] == 0xFF0000
    view.focus(selection)
    assert view._focus["selections"] == [kept]
    view.set_measurements(
        {"type": "distance", "selection": [selection, [selection, selection]]}
    )
    assert view._measurements["items"][-1]["selections"] == [[kept], [kept, kept]]
    view.set_tooltips([{"selection": selection, "text": "CA"}])
    assert view._tooltips["items"] == [{"selection": [kept], "text": "CA"}]

    np = pytest.importorskip("numpy")
    # 1D integer NumPy arrays work directly as atom-index selections.
    view.focus(np.array([0, 3]))
    assert view._focus["selections"] == [{"atom_index": [0, 3]}]

    view.focus([{"resid": np.int64(5)}])
    assert view._focus["selections"] == [{"resid": 5}]
    assert type(view._focus["selections"][0]["resid"]) is int

    view.set_colors({"selection": "all", "color": np.int64(0xFF0000)})
    assert view._colors["items"] == [{"selection": "all", "color": 0xFF0000}]
    assert type(view._colors["items"][0]["color"]) is int

    view.focus([{"atom_index": np.arange(2, 5)}, {"atom_index": np.int64(7)}])
    assert view._focus["selections"] == [{"atom_index": [2, 3, 4]}, {"atom_index": 7}]
    assert type(view._focus["selections"][1]["atom_index"]) is int

    near = {"distance": np.int64(5), "selection": selection}
    view.focus({"within": near, "whole_residues": True, "atom_name": None})
    assert view._focus["selections"] == [
        {"within": {"distance": 5.0, "selection": [kept]}, "whole_residues": True}
    ]
    view.focus({"within": {"distance": 3.5, "selection": "all"}, "exclude": "all"})
    assert view._focus["selections"] == [
        {"within": {"distance": 3.5, "selection": "all"}, "exclude": "all"}
    ]
    view.focus()
    assert view._focus["selections"] == "all"
    view.focus("all")
    assert view._focus["selections"] == "all"
    view.focus(
        {
            "chain": ("A", "C"),
            "resid": np.array([10, 20]),
            "resid_range": (1, 100),
            "resname": ["ALA", "GLY"],
            "atom_name": ("N", "CA"),
            "within": {"distance": 4, "selection": selection, "include_target": False},
            "exclude": {"atom_index": 0},
        }
    )
    assert view._focus["selections"] == [
        {
            "chain": ["A", "C"],
            "resid": [10, 20],
            "resid_range": [1, 100],
            "resname": ["ALA", "GLY"],
            "atom_name": ["N", "CA"],
            "within": {"distance": 4.0, "selection": [kept], "include_target": False},
            "exclude": [{"atom_index": 0}],
        }
    ]
    # MolViewSpec (mmCIF) aliases normalize to canonical primary keys, including one-sided ranges.
    view.focus(
        {
            "auth_asym_id": "A",
            "auth_seq_id": 7,
            "start_auth_seq_id": 10,
            "end_auth_seq_id": 20,
            "label_comp_id": "NEC",
        }
    )
    assert view._focus["selections"] == [
        {
            "chain": "A",
            "resid": 7,
            "resid_range": [10, 20],
            "resname": "NEC",
        }
    ]
    view.focus({"start_auth_seq_id": 10})
    assert view._focus["selections"] == [{"resid_range": [10, None]}]
    view.focus({"end_auth_seq_id": 20})
    assert view._focus["selections"] == [{"resid_range": [None, 20]}]
    view.focus({"resid_range": (None, 20)})
    assert view._focus["selections"] == [{"resid_range": [None, 20]}]

    with pytest.raises(ValueError, match="use 'exclude' for 'not'"):
        view.focus({"not": selection})
    with pytest.raises(ValueError, match="Unknown selection keys"):
        view.focus({0: "a", "b": "c"})
    with pytest.raises(ValueError, match="start_auth_seq_id"):
        view.focus({"start_auth_seq_id": 10, "end_auth_seq_id": 5})
    with pytest.raises(ValueError, match="resid_range"):
        view.focus({"resid_range": (10, 5)})
    with pytest.raises(ValueError, match="resid_range"):
        view.focus({"resid_range": (None, None)})
    for conflict in (
        {"chain": "A", "auth_asym_id": "A"},
        {"resid": 1, "auth_seq_id": 1},
        {"resname": "ALA", "label_comp_id": "ALA"},
        {"resid_range": (1, 5), "start_auth_seq_id": 1},
        {"resid_range": (1, 5), "end_auth_seq_id": 5},
    ):
        with pytest.raises(ValueError, match="Provide only one"):
            view.focus(conflict)

    assert view.status == "pending"
    unmatched = "focus: selection matches no atoms: {}"
    shown = {
        "revision": view._revision,
        "status": "ready",
        "selection_error": f"{unmatched}\n{unmatched}",
        "representation_error": "",
    }
    view.set_state({"_shown": shown})
    assert view.status == "ready"
    assert repr(view) == (
        "MolView(status='ready', representations=['Mol* defaults'])\n"
        f"selection_error: {unmatched}\n  {unmatched}"
    )
    view.set_tooltips({"selection": {"vmd": "resname LIG", "pymol": None}, "text": "L"})
    assert view._tooltips["items"] == [
        {"selection": [{"vmd": "resname LIG"}], "text": "L"}
    ]
    assert view.selection_error == ""
    assert view.status == "pending"
    view.set_state({"_shown": {**shown, "status": "error"}})
    assert view.status == "pending" and view.selection_error == ""

    requests = (view._colors, view._focus, view._measurements, view._tooltips)
    with pytest.raises(ValueError, match="use 'chain' for 'chainID'. Expected"):
        view.focus({"chainID": "A"})
    with pytest.raises(
        TypeError, match=r"^Selection `polymer_only` must be a boolean\.$"
    ):
        view.focus({"polymer_only": 1})
    for bad_all in (None, "none", "atoms"):
        with pytest.raises((TypeError, ValueError)):
            view.focus(bad_all)
    for empty_sel in ({}, {"resid": None}):
        with pytest.raises(ValueError, match="empty"):
            view.focus(empty_sel)
    for invalid in (
        {"chainID": "A"},
        {"resid": "10"},
        {"resid_range": "1-5"},
        {"resid_range": (1,)},
        {"resid_range": (True, 5)},
        {"atom_name": 1},
        {"atom_index": "1"},
        {"atom_index": [0, 1.5]},
        {"atom_index": [0, -1]},
        {"whole_residues": 1},
        {"within": [near]},
        {"within": {"distance": 5}},
        {"within": {**near, "selection": None}},
        {"within": {**near, "selection": {"chainID": "A"}}},
        {"within": {**near, "distance": 0}},
        {"within": {**near, "distance": float("inf")}},
        {"within": {**near, "radius": 5}},
        {"pymol": " "},
        {"molscript": 1},
        {"color": "red"},
    ):
        with pytest.raises((TypeError, ValueError)):
            view.focus([invalid])
    invalid = {"chainID": "A"}
    for request in (
        lambda: view.set_colors([{"selection": invalid, "color": "red"}]),
        lambda: view.set_measurements({"type": "label", "selection": invalid}),
        lambda: view.set_tooltips([{"selection": invalid, "text": "CA"}]),
        lambda: view.set_colors({"resid": 1, "color": "red"}),
        lambda: view.set_colors("red"),
        lambda: view.set_tooltips(["CA"]),
        lambda: view.set_tooltips([{"selection": "all", "text": 1}]),
        lambda: view.set_colors({"selection": None, "color": "red"}),
        lambda: view.set_colors({"selection": {}, "color": "red"}),
        lambda: view.set_measurements(
            {
                "type": "distance",
                "selection": [{"atom_index": 0}, {"atom_index": 1}],
                "color": "red",
                "params": {"labelParams": None},
            }
        ),
    ):
        with pytest.raises((TypeError, ValueError)):
            request()
    assert (view._colors, view._focus, view._measurements, view._tooltips) == requests


def test_synced_traits_match_the_frontend_types():
    types_ts = (pathlib.Path(__file__).parents[1] / "js" / "types.ts").read_text(
        encoding="utf-8"
    )
    block = re.search(r"^export interface Traits \{\n(.*?)^\}", types_ts, re.M | re.S)
    assert block is not None
    frontend = set(re.findall(r"^    (\w+):", block[1], re.M))
    python = set(MolView.class_own_traits(sync=True).keys())
    assert frontend == python


def test_public_exports_types_numpy_free_import_and_notebooks():
    import anymol
    import anymol.types

    assert anymol.__all__ == ["LinkedView", "MolView", "__version__"]
    for name in anymol.__all__:
        assert hasattr(anymol, name)
    assert callable(LinkedView)

    for name in anymol.types.__all__:
        assert hasattr(anymol.types, name)
    assert Within.__required_keys__ == frozenset({"distance", "selection"})
    assert Within.__optional_keys__ == frozenset({"include_target"})
    assert Representation.__required_keys__ == frozenset({"selection", "type"})
    assert Interaction.__required_keys__ == frozenset({"selection"})
    assert Measurement.__required_keys__ == frozenset({"type", "selection"})

    # Base package imports cleanly without NumPy, MDAnalysis, MDTraj, or Plotly.
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['numpy'] = None; "
            "from anymol import LinkedView, MolView; "
            "from anymol.types import Representation, SelectionDict",
        ],
        check=True,
    )

    # Unclosed streaming views must not emit tracebacks on interpreter shutdown.
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import numpy as np, MDAnalysis as mda; "
            "from MDAnalysis.coordinates.memory import MemoryReader; "
            "from anymol import MolView; "
            "u = mda.Universe.empty(2, trajectory=True); "
            "u.load_new(np.zeros((2, 2, 3), dtype=np.float32), format=MemoryReader); "
            "v = MolView.from_mdanalysis(u)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Exception ignored" not in proc.stderr
    assert "AttributeError" not in proc.stderr

    nb_dir = pathlib.Path(__file__).parents[1] / "notebooks" / "jupyter"
    notebooks = sorted(nb_dir.glob("*.ipynb"))
    assert [nb.name for nb in notebooks] == [
        "conformers.ipynb",
        "structure.ipynb",
        "trajectory.ipynb",
    ]
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb["cells"]):
            assert cell["source"], f"{nb_path.name} cell {idx} is empty"
            if cell["cell_type"] == "code":
                assert cell["execution_count"] is None, (
                    f"{nb_path.name} cell {idx} has uncleaned execution_count"
                )
                assert cell["outputs"] == [], (
                    f"{nb_path.name} cell {idx} has uncleaned outputs"
                )

    pytest.importorskip("MDAnalysis")
    pytest.importorskip("MDAnalysisTests.datafiles")
    pytest.importorskip("plotly.graph_objects")

    exec_notebooks = ["structure.ipynb", "trajectory.ipynb"]
    if importlib.util.find_spec("rdkit") is not None:
        exec_notebooks.append("conformers.ipynb")

    for nb_name in exec_notebooks:
        nb = json.loads((nb_dir / nb_name).read_text(encoding="utf-8"))
        ns = {"__name__": "__notebook__"}
        try:
            for idx, cell in enumerate(nb["cells"]):
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                exec(compile(source, f"{nb_name}#cell-{idx}", "exec"), ns)
            if nb_name == "trajectory.ipynb":
                assert ns["u"].trajectory.frame == 0, (
                    "trajectory.ipynb mutated shared Universe `u` cursor"
                )
        finally:
            for val in list(ns.values()):
                if isinstance(val, MolView) or hasattr(val, "viewer"):
                    val.close()


def test_camera_get_set_and_validation():
    view = MolView(content="ATOM\nEND\n", format="pdb")
    assert view.get_camera() == {}
    assert view.camera == {}

    full_camera = {
        "mode": "orthographic",
        "position": (10, 20.5, 30),
        "target": [0, 1, 2],
        "up": [0, 1, 0],
        "fov": 60,
        "radius": 25.0,
        "fog": 35,
        "clip_far": False,
        "min_near": 2.5,
        "min_far": 0,
    }
    view.set_camera(full_camera, duration_ms=150)
    got = view.get_camera()
    assert got == {
        "mode": "orthographic",
        "position": [10.0, 20.5, 30.0],
        "target": [0.0, 1.0, 2.0],
        "up": [0.0, 1.0, 0.0],
        "fov": 60.0,
        "radius": 25.0,
        "fog": 35.0,
        "clip_far": False,
        "min_near": 2.5,
        "min_far": 0.0,
    }
    assert json.loads(json.dumps(got)) == got
    # Mutating returned dict does not mutate widget state.
    got["position"][0] = 999.0
    assert view.get_camera()["position"][0] == 10.0

    assert view._camera["revision"] == 1
    assert view._camera["seq"] == view._revision
    assert view._camera["duration_ms"] == 150.0

    # Partial update preserves previously set fields in `get_camera()`, and
    # before the viewer has acknowledged the prior camera revision, keeps them
    # in the wire snapshot too so pre-render chaining does not drop pose keys.
    view.set_camera({"mode": "perspective", "fov": 45})
    assert view.get_camera()["mode"] == "perspective"
    assert view.get_camera()["fov"] == 45.0
    assert view.get_camera()["position"] == [10.0, 20.5, 30.0]
    assert view._camera["snapshot"]["position"] == [10.0, 20.5, 30.0]

    # Once the frontend acknowledges the revision, partial updates send only the patch.
    view._shown = {"revision": view._revision, "status": "ready"}
    view.set_camera({"fog": 15})
    assert view._camera["snapshot"] == {"fog": 15.0}

    # Focus and camera track relative seq order, and focus clears pending camera merge.
    view.set_camera(full_camera)
    view.focus({"chain": "A"})
    assert view._focus["seq"] > view._camera["seq"]
    view.set_camera({"fov": 50})
    assert view._camera["seq"] > view._focus["seq"]
    assert view._camera["snapshot"] == {"fov": 50.0}

    # Validation errors.
    for payload, kwargs, error, match in [
        ("not-a-dict", {}, TypeError, "camera dictionary"),
        ({}, {}, ValueError, "cannot be empty"),
        ({"unknown": 1}, {}, ValueError, "Unknown camera keys"),
        ({"mode": "isometric"}, {}, ValueError, "mode"),
        ({"position": "123"}, {}, TypeError, "3-element"),
        ({"position": [1, 2]}, {}, ValueError, "3-element"),
        ({"position": [1, float("nan"), 3]}, {}, ValueError, "position"),
        ({"up": [0, 0, 0]}, {}, ValueError, "non-zero"),
        ({"position": [1, 2, 3], "target": [1, 2, 3]}, {}, ValueError, "distinct"),
        ({"fov": 0}, {}, ValueError, "fov"),
        ({"fov": 180}, {}, ValueError, "fov"),
        ({"radius": 0}, {}, ValueError, "radius"),
        ({"fog": -1}, {}, ValueError, "fog"),
        ({"fog": 101}, {}, ValueError, "fog"),
        ({"clip_far": "yes"}, {}, TypeError, "clip_far"),
        ({"min_near": -1}, {}, ValueError, "min_near"),
        ({"min_far": -0.5}, {}, ValueError, "min_far"),
        ({"fov": 45}, {"duration_ms": -1}, ValueError, "duration_ms"),
    ]:
        with pytest.raises(error, match=match):
            view.set_camera(payload, **kwargs)  # type: ignore[arg-type]


def test_scene_roundtrip_partial_updates_and_atomicity():
    # Static structure with every scene layer populated.
    v1 = MolView(content="ATOM\nEND\n", format="pdb", background="#112233")
    v1.set_representations(
        [
            {
                "selection": {"chain": "A"},
                "type": "cartoon",
                "color_theme": "chain-id",
                "opacity": 0.8,
            },
            {
                "selection": {"resname": "LIG"},
                "type": "ball-and-stick",
                "carbon_color": "cyan",
            },
            {
                "selection": "all",
                "type": "spacefill",
                "color": "tomato",
                "params": {"typeParams": {"sizeFactor": 0.5}},
            },
        ],
        keep_defaults=False,
    )
    v1.set_colors(
        [{"selection": {"resid": [1, 2]}, "color": "#00ff00"}],
        non_selected_color="#cccccc",
    )
    v1.set_tooltips([{"selection": {"resid": 1}, "text": "Catalytic"}])
    v1.set_measurements(
        [
            {
                "type": "label",
                "selection": {"resid": 1},
                "text": "Active",
                "color": "#ff0000",
                "size": 2.0,
                "opacity": 0.7,
            },
            {
                "type": "distance",
                "selection": [{"resid": 1}, {"resid": 2}],
                "text": "H-bond",
                "color": "yellow",
            },
            {"type": "orientation", "selection": {"chain": "A"}},
            {"type": "plane", "selection": {"resname": "LIG"}},
        ]
    )
    v1.set_interactions(
        [
            {
                "selection": {"resname": "LIG"},
                "partner": {"chain": "A"},
                "kinds": {"hydrogen-bonds": {"distance_max": 3.2}},
            }
        ]
    )
    v1.set_camera(
        {
            "mode": "perspective",
            "position": [12.0, -4.0, 35.0],
            "target": [0.0, 0.0, 0.0],
            "up": [0.0, 1.0, 0.0],
            "fov": 45.0,
            "radius": 20.0,
            "fog": 25.0,
            "clip_far": True,
            "min_near": 5.0,
            "min_far": 0.0,
        }
    )
    v1._viewport_state = {
        "postprocessing": {
            "outline": {
                "name": "on",
                "params": {
                    "scale": 1,
                    "threshold": 0.33,
                    "color": 0,
                    "includeTransparent": True,
                },
            }
        },
        "transparency": "dpoit",
    }

    exported = v1.get_scene()
    assert "frame" not in exported
    assert exported["background"] == "#112233"
    assert exported["keep_defaults"] is False
    assert exported["non_selected_color"] == "#cccccc"
    assert exported["colors"] == [
        {"selection": [{"resid": [1, 2]}], "color": "#00ff00"}
    ]
    assert exported["measurements"][0]["selection"] == [{"resid": 1}]
    assert exported["measurements"][1]["selection"] == [[{"resid": 1}], [{"resid": 2}]]
    assert exported["measurements"][0]["text"] == "Active"
    assert "customText" not in exported["measurements"][0].get("params", {})
    assert exported["interactions"][0]["kinds"] == {
        "hydrogen-bonds": {"distance_max": 3.2}
    }

    # Full JSON round-trip into a fresh view reproduces every layer identically.
    serialized = json.dumps(exported)
    reloaded = json.loads(serialized)
    v2 = MolView(content="ATOM\nEND\n", format="pdb")
    v2.set_scene(reloaded)
    assert v2.get_scene() == exported
    assert v2._background == v1._background
    assert v2._representations["items"] == v1._representations["items"]
    assert v2._representations["keep_defaults"] is False
    assert v2._colors["items"] == v1._colors["items"]
    assert v2._colors["non_selected_color"] == v1._colors["non_selected_color"]
    assert v2._tooltips["items"] == v1._tooltips["items"]
    assert v2._measurements["items"] == v1._measurements["items"]
    assert v2._interactions["items"] == v1._interactions["items"]
    assert v2._viewport["settings"] == v1._viewport_state
    assert v2.get_camera() == v1.get_camera()

    # Restoring a default view's scene clears all custom layers and restores keep_defaults.
    default_view = MolView(content="ATOM\nEND\n", format="pdb")
    default_scene = default_view.get_scene()
    assert default_scene["keep_defaults"] is True
    assert default_scene["representations"] == []
    assert default_scene["background"] is None
    assert default_scene["viewport"] == {}
    assert "camera" not in default_scene
    v2.set_scene(default_scene)
    assert v2._representations["keep_defaults"] is True
    assert v2._representations["items"] == []
    assert v2._colors["items"] == []
    assert v2._colors["non_selected_color"] is None
    assert v2._tooltips["items"] == []
    assert v2._measurements["items"] == []
    assert v2._interactions["items"] == []
    assert v2._viewport["settings"] == {}
    assert v2._background is None

    # Partial update touches only specified keys.
    v1_before = v1.get_scene()
    v1.set_scene({"background": "transparent"})
    assert v1._background == "transparent"
    assert v1.get_scene()["representations"] == v1_before["representations"]
    assert v1.get_scene()["colors"] == v1_before["colors"]
    assert v1.get_scene()["camera"] == v1_before["camera"]

    # `camera=False` skips applying camera even when present in scene dict.
    v3 = MolView(content="ATOM\nEND\n", format="pdb")
    v3.set_scene(exported, camera=False)
    assert v3.get_camera() == {}
    assert v3._camera["revision"] == 0
    assert v3._background == 0x112233

    # Atomicity: an invalid key mutates nothing on the view.
    snapshot_before = v1.get_scene()
    rev_before = v1._revision
    with pytest.raises(ValueError, match="backgroundColor"):
        v1.set_scene(
            {
                "background": "#000000",
                "viewport": {"renderer": {"backgroundColor": 0}},
            }
        )
    assert v1.get_scene() == snapshot_before
    assert v1._revision == rev_before

    # Viewport & scene key validation errors.
    for payload, error, match in [
        ("bad", TypeError, "scene dictionary"),
        ({"nope": 1}, ValueError, "Unknown scene keys"),
        ({"viewport": "bad"}, TypeError, "viewport"),
        ({"viewport": {"unknownGroup": {}}}, ValueError, "viewport"),
        (
            {"viewport": {"camera": {"mode": "orthographic"}}},
            ValueError,
            "viewport.camera",
        ),
        ({"viewport": {"transparency": "magic"}}, ValueError, "transparency"),
        ({"viewport": {"sceneRadiusFactor": 0}}, ValueError, "sceneRadiusFactor"),
        ({"viewport": {"dpoitIterations": 0}}, ValueError, "dpoitIterations"),
        ({"viewport": {"renderer": {"exposure": float("inf")}}}, ValueError, "finite"),
        ({"frame": -1}, ValueError, "non-negative integer"),
        ({"frame": True}, ValueError, "non-negative integer"),
    ]:
        with pytest.raises(error, match=match):
            v1.set_scene(payload)  # type: ignore[arg-type]


def test_scene_trajectory_frame_handling():
    traj = MolView(**NATIVE)
    traj._native_frame_count = 10
    traj.set_frame(6)
    scene = traj.get_scene()
    assert scene["frame"] == 6

    traj2 = MolView(**NATIVE)
    traj2._native_frame_count = 10
    traj2.set_scene(scene)
    assert traj2.frame == 6

    # `frame=False` leaves trajectory frame unchanged.
    traj3 = MolView(**NATIVE)
    traj3._native_frame_count = 10
    traj3.set_frame(2)
    traj3.set_scene(scene, frame=False)
    assert traj3.frame == 2

    # Applying a trajectory scene to a static structure ignores `frame` gracefully.
    static = MolView(content="ATOM\nEND\n", format="pdb")
    static.set_scene(scene)
    assert "frame" not in static.get_scene()


def test_sources_http_options_smuggling_cors_sanitization_and_buffer_normalization(
    tmp_path,
):
    np = pytest.importorskip("numpy")

    sample = tmp_path / "sample.pdb"
    sample.write_bytes(b"ATOM\n")
    served_url = _sources.serve_file(sample)
    try:
        # 1. OPTIONS with Content-Length or Transfer-Encoding returns 400 + Connection: close.
        for smuggle_headers in (
            {"Content-Length": "4"},
            {"Transfer-Encoding": "chunked"},
        ):
            status, headers, body = _loopback_request(
                served_url, method="OPTIONS", headers=smuggle_headers
            )
            assert status == 400
            assert headers.get("connection") == "close"
            assert "access-control-allow-origin" not in headers
            assert body == b""

        # 2. Valid OPTIONS preflight returns 204 with NO Content-Length header.
        ok_status, ok_headers, ok_body = _loopback_request(
            served_url,
            method="OPTIONS",
            headers={"Access-Control-Request-Headers": "X-Custom, Content-Type"},
        )
        assert ok_status == 204
        assert "content-length" not in ok_headers
        assert (
            ok_headers.get("access-control-allow-headers") == "X-Custom, Content-Type"
        )
        assert ok_body == b""

        # 3. Invalid token characters in Access-Control-Request-Headers are omitted.
        for bad_hdr in ("X-Bad Header", "X-Foo;bar", "X-Foo:bar"):
            bad_status, bad_headers, _ = _loopback_request(
                served_url,
                method="OPTIONS",
                headers={"Access-Control-Request-Headers": bad_hdr},
            )
            assert bad_status == 204
            assert "content-length" not in bad_headers
            assert "access-control-allow-headers" not in bad_headers

        # 4. CRLF injection payloads are rejected by _sanitize_request_headers and
        #    never reflected on the wire by _Handler.do_OPTIONS().
        assert _sources._sanitize_request_headers(["X-Ok\r\nX-Injected: 1"]) is None
        assert _sources._sanitize_request_headers(["X-Ok\nX-Injected: 1"]) is None
        assert (
            _sources._sanitize_request_headers(["X-A", "X-B, X-C"]) == "X-A, X-B, X-C"
        )

        out = io.BytesIO()
        handler = _sources._Handler.__new__(_sources._Handler)
        handler.rfile = io.BytesIO(b"")
        handler.wfile = out
        handler.client_address = ("127.0.0.1", 0)
        handler.server = None
        handler.close_connection = True
        handler.request_version = "HTTP/1.1"
        handler.command = "OPTIONS"
        handler.path = urlparse(served_url).path
        handler.requestline = f"OPTIONS {handler.path} HTTP/1.1"
        handler.headers = http.client.HTTPMessage()
        handler.headers["Access-Control-Request-Headers"] = "X-Safe\r\nX-Injected: 1"
        handler.do_OPTIONS()
        raw_resp = out.getvalue()
        assert raw_resp.startswith(b"HTTP/1.1 204 No Content\r\n")
        assert b"Content-Length" not in raw_resp
        assert b"Access-Control-Allow-Headers" not in raw_resp
        assert b"X-Injected" not in raw_resp
    finally:
        _sources.release_url(served_url)

    # 5. _normalize_buffer and _send_bytes handle non-C-contiguous memoryviews
    #    (strided slice and Fortran-ordered array), raw ND arrays, and empty arrays
    #    with exact byte Content-Length.
    arr = np.arange(12, dtype=np.float32).reshape(3, 4)
    strided_mv = memoryview(arr[:, ::2])
    assert not strided_mv.c_contiguous
    fortran_mv = memoryview(np.asfortranarray(arr))
    assert not fortran_mv.c_contiguous
    empty_arr = np.empty((0, 3), dtype=np.float32)

    cases = {
        "strided": (strided_mv, np.ascontiguousarray(arr[:, ::2]).tobytes()),
        "fortran": (fortran_mv, arr.tobytes(order="C")),
        "ndarray": (arr, arr.tobytes(order="C")),
        "empty": (empty_arr, b""),
    }
    for payload, expected_bytes in cases.values():
        normalized = _sources._normalize_buffer(payload)
        assert len(normalized) == len(expected_bytes)
        assert bytes(normalized) == expected_bytes

        wire = io.BytesIO()
        direct = _sources._Handler.__new__(_sources._Handler)
        direct.wfile = wire
        direct.connection = object()
        direct.close_connection = True
        direct._send_bytes(200, payload)
        head, _, body = wire.getvalue().partition(b"\r\n\r\n")
        assert f"Content-Length: {len(expected_bytes)}\r\n".encode("latin-1") in head
        assert body == expected_bytes

    class BufferStream:
        def read(self, frame_part: str):
            return cases[frame_part][0]

    stream_owner = BufferStream()
    frames_url = _sources.serve_frames(stream_owner.read)
    try:
        for key, (_, expected_bytes) in cases.items():
            status, headers, body = _loopback_request(f"{frames_url}/{key}")
            assert status == 200
            assert headers.get("x-anymol-frame") == "1"
            assert int(headers["content-length"]) == len(expected_bytes)
            assert body == expected_bytes
    finally:
        _sources.release_url(frames_url)


def test_array_frames_close_toctou_snapshot_and_atom_slice_validation():
    import threading

    np = pytest.importorskip("numpy")
    from anymol._trajectory import ArrayFrames

    xyz = np.arange(3 * 6 * 3, dtype=np.float32).reshape(3, 6, 3)

    # 1. Deterministic TOCTOU snapshot check: close() firing after xyz snapshot still
    #    completes cleanly, and subsequent isolated reads return None without RuntimeError.
    for method_name, expected in (
        ("read_isolated_positions", xyz[1]),
        ("read_isolated_planar_positions", xyz[1].T),
    ):
        frames = ArrayFrames(xyz)
        orig_raw = frames._raw_frame_from

        def close_during_read(arr, frame, _orig=orig_raw, _f=frames):
            _f.close()
            return _orig(arr, frame)

        frames._raw_frame_from = close_during_read  # type: ignore[method-assign]
        in_flight = getattr(frames, method_name)(1)
        assert in_flight is not None
        np.testing.assert_array_equal(in_flight, expected)
        assert getattr(frames, method_name)(1) is None
        with pytest.raises(RuntimeError, match="closed"):
            frames.read_positions(1)
        with pytest.raises(RuntimeError, match="closed"):
            frames.read_planar_positions(1)
        with pytest.raises(RuntimeError, match="closed"):
            frames.read_frames(range(1))

    # 2. Concurrent close() vs isolated reads never raises RuntimeError.
    errors: list[BaseException] = []
    for _ in range(20):
        frames = ArrayFrames(xyz, scale=10.0)
        started = threading.Event()

        def reader(_f=frames, _started=started):
            _started.set()
            try:
                while True:
                    pos = _f.read_isolated_positions(0)
                    planar = _f.read_isolated_planar_positions(0)
                    if pos is None or planar is None:
                        break
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        thread = threading.Thread(target=reader)
        thread.start()
        started.wait()
        frames.close()
        thread.join()
    assert errors == []

    # 3. Invalid atom_slice values (negative step, negative start, OOB stop, length
    #    mismatch, bool bounds) safely fall back to atom_indices.
    rev_indices = np.array([4, 2, 0], dtype=np.intp)
    for bad_slice in (
        slice(4, None, -2),
        slice(4, -1, -2),
        slice(-3, 6, 1),
        slice(0, 99, 1),
        slice(0, 2, 1),
        slice(False, 3, True),
    ):
        frames = ArrayFrames(
            xyz, atom_indices=rev_indices, atom_slice=bad_slice, scale=2.0
        )
        assert frames._atom_slice is None
        np.testing.assert_array_equal(
            frames.read_positions(1), xyz[1, rev_indices] * 2.0
        )
        np.testing.assert_array_equal(
            frames.read_planar_positions(1), (xyz[1, rev_indices] * 2.0).T
        )
        iso = frames.read_isolated_positions(1)
        iso_planar = frames.read_isolated_planar_positions(1)
        assert iso is not None and iso_planar is not None
        np.testing.assert_array_equal(iso, xyz[1, rev_indices] * 2.0)
        np.testing.assert_array_equal(iso_planar, (xyz[1, rev_indices] * 2.0).T)
        np.testing.assert_array_equal(
            frames.read_frames(range(3)), xyz[:, rev_indices, :] * 2.0
        )
        frames.close()

    # Valid positive-stride atom_slice is preserved and produces identical values.
    strided_indices = np.array([1, 3, 5], dtype=np.intp)
    valid_frames = ArrayFrames(
        xyz, atom_indices=strided_indices, atom_slice=slice(1, 6, 2), scale=10.0
    )
    assert valid_frames._atom_slice == slice(1, 6, 2)
    np.testing.assert_array_equal(
        valid_frames.read_isolated_planar_positions(2),
        (xyz[2, strided_indices] * 10.0).T,
    )
    valid_frames.close()


def test_scene_rejects_masked_array_selections():
    np = pytest.importorskip("numpy")
    view = MolView()
    masked_partial = np.ma.array([0, 1], mask=[False, True], dtype=np.intp)
    masked_negative = np.ma.array([0, -5], mask=[False, True], dtype=np.intp)
    masked_all = np.ma.array([0, 1], mask=[True, True], dtype=np.intp)

    for bad_sel in (
        {"atom_index": masked_partial},
        {"atom_index": masked_negative},
        {"atom_index": masked_all},
        masked_partial,
        {"resid": masked_partial},
        {"resid": masked_all},
    ):
        with pytest.raises(TypeError):
            view.focus(bad_sel)
    view.close()


def _build_synthetic_dcd(
    frames_xyz: list[list[tuple[float, float, float]]],
    *,
    endian: str = "<",
    namnf: int = 0,
    extra_block: bool = False,
    four_dims: bool = False,
    header_nset: int | None = None,
) -> bytes:
    import struct

    n_frames = len(frames_xyz)
    n_atoms = len(frames_xyz[0])
    nset = n_frames if header_nset is None else header_nset
    hdr = bytearray(92)
    struct.pack_into(f"{endian}i", hdr, 0, 84)
    hdr[4:8] = b"CORD"
    struct.pack_into(f"{endian}i", hdr, 8, nset)
    struct.pack_into(f"{endian}i", hdr, 16, 1)
    struct.pack_into(f"{endian}i", hdr, 40, namnf)
    struct.pack_into(f"{endian}f", hdr, 44, 1.0)
    struct.pack_into(f"{endian}i", hdr, 48, 1 if extra_block else 0)
    struct.pack_into(f"{endian}i", hdr, 52, 1 if four_dims else 0)
    struct.pack_into(f"{endian}i", hdr, 84, 24)  # CHARMM version flag
    struct.pack_into(f"{endian}i", hdr, 88, 84)

    title = b"REMARK synthetic test DCD".ljust(80, b" ")
    title_block = (
        struct.pack(f"{endian}ii", 84, 1) + title + struct.pack(f"{endian}i", 84)
    )
    natom_block = struct.pack(f"{endian}iii", 4, n_atoms, 4)

    out = bytearray(hdr)
    out.extend(title_block)
    out.extend(natom_block)
    for frame in frames_xyz:
        if extra_block:
            cell = struct.pack(f"{endian}6d", 10.0, 0.0, 10.0, 0.0, 0.0, 10.0)
            out.extend(
                struct.pack(f"{endian}i", 48) + cell + struct.pack(f"{endian}i", 48)
            )
        for axis in range(3):
            vals = struct.pack(f"{endian}{n_atoms}f", *(atom[axis] for atom in frame))
            out.extend(
                struct.pack(f"{endian}i", n_atoms * 4)
                + vals
                + struct.pack(f"{endian}i", n_atoms * 4)
            )
        if four_dims:
            w = struct.pack(f"{endian}{n_atoms}f", *([0.0] * n_atoms))
            out.extend(
                struct.pack(f"{endian}i", n_atoms * 4)
                + w
                + struct.pack(f"{endian}i", n_atoms * 4)
            )
    return bytes(out)


def _build_synthetic_trr_record(
    coords_nm: list[tuple[float, float, float]] | None,
    *,
    natoms: int,
    endian: str = ">",
    double_precision: bool = False,
    has_velocities: bool = False,
    version: bytes = b"GMX_trn_file",
) -> bytes:
    import struct

    fsize = 8 if double_precision else 4
    fcode = "d" if double_precision else "f"
    box_size = 9 * fsize
    x_size = natoms * 3 * fsize if coords_nm is not None else 0
    v_size = natoms * 3 * fsize if has_velocities else 0
    v_pad = (len(version) + 3) & ~3
    buf = bytearray()
    buf.extend(struct.pack(f"{endian}iii", 1993, len(version) + 1, len(version)))
    buf.extend(version.ljust(v_pad, b"\x00"))
    buf.extend(
        struct.pack(
            f"{endian}13i",
            0,  # ir_size
            0,  # e_size
            box_size,
            0,  # vir_size
            0,  # pres_size
            0,  # top_size
            0,  # sym_size
            x_size,
            v_size,
            0,  # force_size
            natoms,
            0,  # step
            0,  # nre
        )
    )
    buf.extend(struct.pack(f"{endian}2{fcode}", 0.0, 0.0))  # time, lambda
    buf.extend(
        struct.pack(f"{endian}9{fcode}", 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0)
    )
    if coords_nm is not None:
        flat = [c for atom in coords_nm for c in atom]
        buf.extend(struct.pack(f"{endian}{len(flat)}{fcode}", *flat))
    if has_velocities:
        buf.extend(b"\x00" * v_size)
    return bytes(buf)


def _build_synthetic_netcdf_v3(
    frames_xyz: list[list[tuple[float, float, float]]],
    *,
    version: int = 2,
    double_precision: bool = True,
    scale_factor: float | None = None,
    add_offset: float | None = None,
) -> bytes:
    import struct

    def nc_str(name: str) -> bytes:
        raw = name.encode("ascii")
        pad = (-len(raw)) & 3
        return struct.pack(">I", len(raw)) + raw + (b"\x00" * pad)

    n_frames = len(frames_xyz)
    n_atoms = len(frames_xyz[0])
    vtype = 6 if double_precision else 5
    fcode = "d" if double_precision else "f"
    elem_bytes = 8 if double_precision else 4
    vsize = n_atoms * 3 * elem_bytes

    attrs: list[tuple[str, float]] = []
    if scale_factor is not None:
        attrs.append(("scale_factor", scale_factor))
    if add_offset is not None:
        attrs.append(("add_offset", add_offset))

    hdr = bytearray()
    hdr.extend(b"CDF" + bytes([version]))
    hdr.extend(struct.pack(">I", n_frames))
    # Dimension list: frame=0 (unlimited), atom=n_atoms, spatial=3
    hdr.extend(struct.pack(">II", 10, 3))
    hdr.extend(nc_str("frame") + struct.pack(">I", 0))
    hdr.extend(nc_str("atom") + struct.pack(">I", n_atoms))
    hdr.extend(nc_str("spatial") + struct.pack(">I", 3))
    # Global attributes: ABSENT
    hdr.extend(struct.pack(">II", 0, 0))
    # Variable list: 1 variable ("coordinates")
    hdr.extend(struct.pack(">II", 11, 1))
    hdr.extend(nc_str("coordinates"))
    hdr.extend(struct.pack(">IIII", 3, 0, 1, 2))
    if attrs:
        hdr.extend(struct.pack(">II", 12, len(attrs)))
        for aname, aval in attrs:
            hdr.extend(nc_str(aname))
            hdr.extend(struct.pack(">IId", 6, 1, aval))
    else:
        hdr.extend(struct.pack(">II", 0, 0))
    hdr.extend(struct.pack(">II", vtype, vsize))
    offset_pos = len(hdr)
    hdr.extend(b"\x00" * (8 if version == 2 else 4))
    data_offset = len(hdr)
    if version == 2:
        struct.pack_into(">Q", hdr, offset_pos, data_offset)
    else:
        struct.pack_into(">I", hdr, offset_pos, data_offset)

    for frame in frames_xyz:
        flat = [c for atom in frame for c in atom]
        hdr.extend(struct.pack(f">{len(flat)}{fcode}", *flat))
    return bytes(hdr)


def _build_synthetic_xtc_uncompressed(
    frames_nm: list[list[tuple[float, float, float]]], *, magic: int = 1995
) -> bytes:
    import struct

    out = bytearray()
    for step, frame in enumerate(frames_nm):
        n = len(frame)
        hdr = bytearray(56)
        struct.pack_into(">iiif", hdr, 0, magic, n, step, float(step))
        struct.pack_into(">9f", hdr, 16, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0)
        struct.pack_into(">i", hdr, 52, n)
        out.extend(hdr)
        for x, y, z in frame:
            out.extend(struct.pack(">3f", x, y, z))
    return bytes(out)


def test_python_streamers_all_five_formats(tmp_path, monkeypatch):
    import struct

    np = pytest.importorskip("numpy")
    mda = pytest.importorskip("MDAnalysis")
    df = pytest.importorskip("MDAnalysisTests.datafiles")

    from anymol import _streamers

    _streamers.clear_index_cache()

    # 1. XTC: real GROMACS magic 1995 file via MolView HTTP + comm + synthetic magic 2023.
    u_xtc = mda.Universe(df.GRO, df.XTC)
    xtc_view = MolView(df.GRO, trajectory=df.XTC)
    try:
        assert xtc_view._source["kind"] == "coordinates"
        assert "url" in xtc_view._source["model"]
        assert xtc_view._source["frames_url"] is not None
        assert xtc_view.frame_count == len(u_xtc.trajectory)
        assert xtc_view._source["atom_count"] == u_xtc.atoms.n_atoms

        raw_xtc_file = pathlib.Path(df.XTC).read_bytes()
        frame0_bytecnt = struct.unpack_from(">I", raw_xtc_file, 88)[0]
        frame0_len = 92 + ((frame0_bytecnt + 3) & ~3)
        expected_frame0 = raw_xtc_file[:frame0_len]

        status, headers, body = _loopback_request(f"{xtc_view._source['frames_url']}/0")
        assert status == 200
        assert headers.get("x-anymol-frame") == "1"
        assert headers.get("x-anymol-encoding") == "xtc"
        assert body == expected_frame0

        comm_replies = []
        xtc_view.send = lambda msg, buffers=None: comm_replies.append((msg, buffers))
        xtc_view._handle_trajectory_message(
            xtc_view,
            {"type": "trajectory_frame_request", "request_id": "req-0", "frame": 0},
            [],
        )
        assert len(comm_replies) == 1
        msg, bufs = comm_replies[0]
        assert msg == {
            "type": "trajectory_frame",
            "frame": 0,
            "request_id": "req-0",
            "atom_count": u_xtc.atoms.n_atoms,
            "encoding": "xtc",
        }
        assert bytes(bufs[0]) == expected_frame0

        # Re-header real compressed frame 0 as GROMACS 2023+ (magic 2023, 64-bit bytecnt).
        frame0_2023 = (
            struct.pack(">i", 2023)
            + expected_frame0[4:88]
            + struct.pack(">Q", frame0_bytecnt)
            + expected_frame0[92:]
        )
        xtc_2023_path = tmp_path / "magic2023.xtc"
        xtc_2023_path.write_bytes(frame0_2023 * 2)
        s2023 = _streamers.open_trajectory_streamer(xtc_2023_path, "xtc")
        assert s2023 is not None
        try:
            assert s2023.atom_count == u_xtc.atoms.n_atoms
            assert s2023.frame_count == 2
            hdr0, data0 = s2023.read_wire_frame(0)
            hdr1, data1 = s2023.read_wire_frame(1)
            assert hdr0 == {"X-Anymol-Encoding": "xtc"}
            assert hdr1 == {"X-Anymol-Encoding": "xtc"}
            assert data0 == frame0_2023
            assert data1 == frame0_2023
        finally:
            s2023.close()
    finally:
        xtc_view.close()

    # 2. DCD: real truncated-header adk_dims.dcd (NSET=500 vs 98 actual frames),
    #    big-endian + extra_block + four_dims, and NAMNF > 0 fallback.
    u_dcd = mda.Universe(df.PSF, df.DCD)
    dcd_view = MolView(df.PSF, trajectory=df.DCD)
    try:
        assert dcd_view._source["kind"] == "coordinates"
        assert dcd_view.frame_count == len(u_dcd.trajectory) == 98
        assert dcd_view._source["atom_count"] == u_dcd.atoms.n_atoms
        for idx in (0, 49, 97):
            status, headers, body = _loopback_request(
                f"{dcd_view._source['frames_url']}/{idx}"
            )
            assert status == 200
            assert headers.get("x-anymol-frame") == "1"
            assert "x-anymol-encoding" not in headers
            got = np.frombuffer(body, dtype="<f4").reshape(3, u_dcd.atoms.n_atoms)
            u_dcd.trajectory[idx]
            np.testing.assert_allclose(got, u_dcd.atoms.positions.T, rtol=0, atol=1e-5)
    finally:
        dcd_view.close()

    be_frames = [
        [(1.25, 2.5, 3.75), (-4.0, 5.5, 6.25)],
        [(7.0, 8.25, 9.5), (10.5, -11.25, 12.0)],
    ]
    be_dcd = tmp_path / "be_4d.dcd"
    be_dcd.write_bytes(
        _build_synthetic_dcd(
            be_frames, endian=">", extra_block=True, four_dims=True, header_nset=999
        )
    )
    be_s = _streamers.open_trajectory_streamer(be_dcd, "dcd")
    assert be_s is not None
    try:
        assert be_s.atom_count == 2 and be_s.frame_count == 2
        _, payload1 = be_s.read_wire_frame(1)
        got1 = np.frombuffer(payload1, dtype="<f4").reshape(3, 2)
        np.testing.assert_allclose(
            got1, np.array(be_frames[1], dtype=np.float32).T, rtol=0, atol=1e-6
        )
    finally:
        be_s.close()

    fixed_dcd = tmp_path / "fixed.dcd"
    fixed_dcd.write_bytes(_build_synthetic_dcd(be_frames, namnf=1))
    assert _streamers.open_trajectory_streamer(fixed_dcd, "dcd") is None
    fixed_view = MolView(df.PSF, trajectory=fixed_dcd)
    try:
        assert fixed_view._source["kind"] == "native"
    finally:
        fixed_view.close()

    # 3. TRR: real adk_oplsaa.trr (NumPy + stdlib fallback), uniform double/LE,
    #    and mixed-frequency <= 64 and > 64 lazy fallback.
    u_trr = mda.Universe(df.TPR, df.TRR)
    trr_s = _streamers.open_trajectory_streamer(df.TRR, "trr")
    assert trr_s is not None
    try:
        assert trr_s.atom_count == u_trr.atoms.n_atoms
        assert trr_s.frame_count == len(u_trr.trajectory)
        for idx in (0, len(u_trr.trajectory) - 1):
            u_trr.trajectory[idx]
            expected = u_trr.atoms.positions.T
            _, np_bytes = trr_s.read_wire_frame(idx)
            np.testing.assert_allclose(
                np.frombuffer(np_bytes, dtype="<f4").reshape(3, trr_s.atom_count),
                expected,
                rtol=0,
                atol=1e-4,
            )
            with monkeypatch.context() as mp:
                mp.setitem(sys.modules, "numpy", None)
                _, py_bytes = trr_s.read_wire_frame(idx)
            np.testing.assert_allclose(
                np.frombuffer(py_bytes, dtype="<f4").reshape(3, trr_s.atom_count),
                expected,
                rtol=0,
                atol=1e-4,
            )
    finally:
        trr_s.close()

    # Mixed-frequency <= 64 frames: frame 1 is velocity-only (coord_size=0).
    mixed_small = tmp_path / "mixed_small.trr"
    mixed_small.write_bytes(
        _build_synthetic_trr_record(
            [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)], natoms=2, double_precision=True
        )
        + _build_synthetic_trr_record(
            None, natoms=2, double_precision=True, has_velocities=True
        )
        + _build_synthetic_trr_record(
            [(1.1, 1.2, 1.3), (1.4, 1.5, 1.6)], natoms=2, double_precision=True
        )
    )
    ms = _streamers.open_trajectory_streamer(mixed_small, "trr")
    assert ms is not None
    try:
        assert ms.atom_count == 2 and ms.frame_count == 2
        _, b1 = ms.read_wire_frame(1)
        np.testing.assert_allclose(
            np.frombuffer(b1, dtype="<f4").reshape(3, 2),
            np.array([[11.0, 14.0], [12.0, 15.0], [13.0, 16.0]], dtype=np.float32),
            rtol=0,
            atol=1e-4,
        )
    finally:
        ms.close()

    # Mixed-frequency > 64 frames: identical stride on all 70 records, but record 17
    # is velocity-only (coord_size=0, v_size=x_size) -> exact frame_count=69 at open().
    records = []
    for k in range(70):
        if k == 17:
            records.append(
                _build_synthetic_trr_record(None, natoms=2, has_velocities=True)
            )
        else:
            records.append(
                _build_synthetic_trr_record(
                    [(k * 0.1, k * 0.2, k * 0.3), (k * 0.4, k * 0.5, k * 0.6)],
                    natoms=2,
                )
            )
    mixed_large = tmp_path / "mixed_large.trr"
    mixed_large.write_bytes(b"".join(records))
    ml = _streamers.open_trajectory_streamer(mixed_large, "trr")
    assert ml is not None
    try:
        assert ml.frame_count == 69
        _, b50_before = ml.read_wire_frame(50)
        _, b17 = ml.read_wire_frame(17)
        _, b50_after = ml.read_wire_frame(50)
        assert ml.frame_count == 69
        assert bytes(b50_before) == bytes(b50_after)
        # Coordinate frame 17 is record 18 (18 * 1, 18 * 2, ...).
        np.testing.assert_allclose(
            np.frombuffer(b17, dtype="<f4").reshape(3, 2),
            np.array([[18.0, 72.0], [36.0, 90.0], [54.0, 108.0]], dtype=np.float32),
            rtol=0,
            atol=1e-3,
        )
    finally:
        ml.close()

    # 4. NetCDF: real classic CDF\x01 (bala.ncdf) + synthetic 64-bit CDF\x02 with scale/offset.
    u_nc = mda.Universe(df.NCDF, format="NCDF")
    nc_s = _streamers.open_trajectory_streamer(df.NCDF, "nctraj")
    assert nc_s is not None
    try:
        assert nc_s.atom_count == u_nc.atoms.n_atoms
        assert nc_s.frame_count == len(u_nc.trajectory)
        last_nc = len(u_nc.trajectory) - 1
        u_nc.trajectory[last_nc]
        expected_nc = u_nc.atoms.positions.T
        _, nc_np = nc_s.read_wire_frame(last_nc)
        np.testing.assert_allclose(
            np.frombuffer(nc_np, dtype="<f4").reshape(3, nc_s.atom_count),
            expected_nc,
            rtol=0,
            atol=1e-4,
        )
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "numpy", None)
            _, nc_py = nc_s.read_wire_frame(last_nc)
        np.testing.assert_allclose(
            np.frombuffer(nc_py, dtype="<f4").reshape(3, nc_s.atom_count),
            expected_nc,
            rtol=0,
            atol=1e-4,
        )
    finally:
        nc_s.close()

    nc64_frames = [
        [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)],
        [(-1.0, 0.5, 2.5), (3.5, -2.0, 1.0)],
    ]
    nc64_path = tmp_path / "traj64.nc"
    nc64_path.write_bytes(
        _build_synthetic_netcdf_v3(
            nc64_frames,
            version=2,
            double_precision=True,
            scale_factor=2.0,
            add_offset=5.0,
        )
    )
    nc64_s = _streamers.open_trajectory_streamer(nc64_path, "nctraj")
    assert nc64_s is not None
    try:
        assert nc64_s.atom_count == 2 and nc64_s.frame_count == 2
        expected_f1 = (np.array(nc64_frames[1], dtype=np.float64).T * 2.0 + 5.0).astype(
            np.float32
        )
        _, b_np = nc64_s.read_wire_frame(1)
        np.testing.assert_allclose(
            np.frombuffer(b_np, dtype="<f4").reshape(3, 2),
            expected_f1,
            rtol=0,
            atol=1e-5,
        )
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "numpy", None)
            _, b_py = nc64_s.read_wire_frame(1)
        np.testing.assert_allclose(
            np.frombuffer(b_py, dtype="<f4").reshape(3, 2),
            expected_f1,
            rtol=0,
            atol=1e-5,
        )
    finally:
        nc64_s.close()

    corrupt_hdf = tmp_path / "corrupt_hdf5.nc"
    corrupt_hdf.write_bytes(b"\x89HDF\r\n\x1a\nnot-a-real-hdf5")
    assert _streamers.open_trajectory_streamer(corrupt_hdf, "nctraj") is None

    # 5. LAMMPS: triclinic + scaled + out-of-order arbitrary MPI IDs + non-numeric columns.
    lammps_text = "\n".join(
        [
            "ITEM: TIMESTEP",
            "0",
            "ITEM: NUMBER OF ATOMS",
            "3",
            "ITEM: BOX BOUNDS xy xz yz",
            "0.0 15.0 5.0",
            "0.0 10.0 0.0",
            "0.0 10.0 0.0",
            "ITEM: ATOMS id type xs ys zs",
            "105 1 0.0 0.5 0.0",
            "12  1 1.0 0.0 0.0",
            "42  1 0.5 0.5 0.5",
            "ITEM: TIMESTEP",
            "10",
            "ITEM: NUMBER OF ATOMS",
            "3",
            "ITEM: BOX BOUNDS pp pp pp",
            "0.0 10.0",
            "0.0 10.0",
            "0.0 10.0",
            "ITEM: ATOMS id element xu yu zu",
            "3 O 7.0 8.0 9.0",
            "1 C 1.0 2.0 3.0",
            "2 N 4.0 5.0 6.0",
            "",
        ]
    )
    lammps_path = tmp_path / "traj.lammpstrj"
    lammps_path.write_text(lammps_text, encoding="utf-8")
    ls = _streamers.open_trajectory_streamer(lammps_path, "lammpstrj")
    assert ls is not None
    try:
        assert ls.atom_count == 3 and ls.frame_count == 2
        expected_tri = np.array(
            [[10.0, 7.5, 2.5], [0.0, 5.0, 5.0], [0.0, 5.0, 0.0]], dtype=np.float32
        )
        expected_unwrapped = np.array(
            [[1.0, 4.0, 7.0], [2.0, 5.0, 8.0], [3.0, 6.0, 9.0]], dtype=np.float32
        )
        for use_np in (True, False):
            with monkeypatch.context() as mp:
                if not use_np:
                    mp.setitem(sys.modules, "numpy", None)
                _, lf0 = ls.read_wire_frame(0)
                _, lf1 = ls.read_wire_frame(1)
            np.testing.assert_allclose(
                np.frombuffer(lf0, dtype="<f4").reshape(3, 3),
                expected_tri,
                rtol=0,
                atol=1e-5,
            )
            np.testing.assert_allclose(
                np.frombuffer(lf1, dtype="<f4").reshape(3, 3),
                expected_unwrapped,
                rtol=0,
                atol=1e-5,
            )
    finally:
        ls.close()


def test_numpy_free_dcd_and_xtc_streaming_subprocess(tmp_path):
    pdb_path = tmp_path / "two.pdb"
    pdb_path.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA A   2       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n",
        encoding="utf-8",
    )
    dcd_path = tmp_path / "two.dcd"
    dcd_path.write_bytes(
        _build_synthetic_dcd(
            [
                [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)],
                [(7.0, 8.0, 9.0), (10.0, 11.0, 12.0)],
            ],
            endian=">",
        )
    )
    xtc_path = tmp_path / "two.xtc"
    xtc_bytes = _build_synthetic_xtc_uncompressed(
        [
            [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)],
            [(0.7, 0.8, 0.9), (1.0, 1.1, 1.2)],
        ],
        magic=2023,
    )
    xtc_path.write_bytes(xtc_bytes)

    script = f"""
import struct, sys
sys.modules["numpy"] = None
sys.modules["MDAnalysis"] = None
sys.modules["mdtraj"] = None

from anymol import MolView

v_dcd = MolView({str(pdb_path)!r}, trajectory={str(dcd_path)!r})
assert v_dcd._source["kind"] == "coordinates"
assert v_dcd.frame_count == 2
raw_f1 = bytes(v_dcd._read_served_frame("1"))
assert struct.unpack("<6f", raw_f1) == (7.0, 10.0, 8.0, 11.0, 9.0, 12.0)
v_dcd.close()

v_xtc = MolView({str(pdb_path)!r}, trajectory={str(xtc_path)!r})
assert v_xtc._source["kind"] == "coordinates"
assert v_xtc.frame_count == 2
hdrs, raw_x0 = v_xtc._read_served_frame("0")
assert hdrs == {{"X-Anymol-Encoding": "xtc"}}
assert len(raw_x0) == 56 + 2 * 12
replies = []
v_xtc.send = lambda msg, buffers=None: replies.append((msg, buffers))
v_xtc._handle_trajectory_message(
    v_xtc, {{"type": "trajectory_frame_request", "request_id": "r1", "frame": 1}}, []
)
assert replies[0][0]["encoding"] == "xtc"
assert replies[0][0]["atom_count"] == 2
assert len(replies[0][1][0]) == 56 + 2 * 12
v_xtc.close()
assert sys.modules["numpy"] is None
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Exception ignored" not in proc.stderr


def test_streamed_local_trajectory_remote_fallback_fd_cleanup_and_linked_view():
    import os

    df = pytest.importorskip("MDAnalysisTests.datafiles")
    from anymol import _streamers

    # Remote _file_request fallback embeds model, clears frames_url, and keeps comm streaming alive.
    view = MolView(df.GRO, trajectory=df.XTC)
    try:
        assert view._source["kind"] == "coordinates"
        old_model_url = view._source["model"]["url"]
        old_frames_url = view._source["frames_url"]
        assert old_frames_url is not None
        fd = view._trajectory_provider._fd
        assert isinstance(fd, int)

        view._file_request = True
        assert view._file_request is False
        assert "data" in view._source["model"] and "url" not in view._source["model"]
        assert view._source["frames_url"] is None
        assert view._frames_url_released is True
        assert view._trajectory_provider is not None

        for url in (old_model_url, f"{old_frames_url}/0"):
            status, _, _ = _loopback_request(url)
            assert status == 404

        sent = []
        view.send = lambda msg, buffers=None: sent.append((msg, buffers))
        view._handle_trajectory_message(
            view,
            {"type": "trajectory_frame_request", "request_id": "remote-0", "frame": 0},
            [],
        )
        assert len(sent) == 1
        assert sent[0][0]["type"] == "trajectory_frame"
        assert sent[0][0]["encoding"] == "xtc"
        assert len(sent[0][1][0]) > 92
    finally:
        view.close()

    # close() released the OS file descriptor cleanly.
    assert view._trajectory_provider is None
    with pytest.raises(OSError) as exc_info:
        os.fstat(fd)
    assert exc_info.value.errno == errno.EBADF

    # Direct streamer closed-state contract.
    direct = _streamers.open_trajectory_streamer(df.DCD, "dcd")
    assert direct is not None
    direct_fd = direct._fd
    direct.close()
    assert direct.read_wire_frame(0) is None
    with pytest.raises(RuntimeError, match="closed"):
        direct.read(0)
    with pytest.raises(OSError) as exc_info2:
        os.fstat(direct_fd)
    assert exc_info2.value.errno == errno.EBADF

    # Immediate view.frame_count and frame_indices work directly with LinkedView.
    go = pytest.importorskip("plotly.graph_objects")
    dcd_view = MolView(df.PSF, trajectory=df.DCD)
    try:
        assert dcd_view.frame_count == 98
        assert dcd_view.frame_indices == range(98)
        fig = go.Figure(go.Scatter(x=list(range(98)), y=list(range(98))))
        panel = LinkedView(fig, dcd_view)
        try:
            assert panel._mappings == {0: tuple(range(98))}
        finally:
            panel.close()
    finally:
        dcd_view.close()


def test_bundle_shim_dedup_gating_and_message_protocol(monkeypatch):
    import types

    from anymol import _bundle

    static_dir = pathlib.Path(__file__).parents[1] / "src" / "anymol" / "static"
    expected_js = (static_dir / "molstar.js").read_bytes()
    expected_css = (static_dir / "molstar.css").read_bytes()

    monkeypatch.delenv("ANYWIDGET_HMR", raising=False)
    monkeypatch.delenv("ANYMOL_INLINE_ESM", raising=False)
    assert _bundle.use_shim() is True

    # Default MolView uses the tiny deduplication shim instead of syncing 3.8 MB per instance.
    view = MolView()
    try:
        state = view.get_state()
        assert len(state["_esm"]) < 10_000
        assert state["_css"] == ""
        assert _bundle.bundle_hash() in state["_esm"]
        assert (
            "Timed out loading Anymol viewer bundle (no active Python kernel). "
            "Set ANYMOL_INLINE_ESM=1 before creating views for static HTML export."
            in state["_esm"]
        )

        sent = []
        view.send = lambda msg, buffers=None: sent.append((msg, buffers))

        # Matching bundle request returns exact JS + CSS bytes.
        view._handle_bundle_message(
            view,
            {
                "type": "anymol_bundle_request",
                "request_id": "req-1",
                "hash": _bundle.bundle_hash(),
            },
            [],
        )
        assert len(sent) == 1
        msg, bufs = sent[0]
        assert msg == {
            "type": "anymol_bundle",
            "request_id": "req-1",
            "hash": _bundle.bundle_hash(),
        }
        assert bufs is not None and len(bufs) == 2
        assert bytes(bufs[0]) == expected_js
        assert bytes(bufs[1]) == expected_css

        # Mismatched hash returns an explicit error message without buffers.
        sent.clear()
        view._handle_bundle_message(
            view,
            {
                "type": "anymol_bundle_request",
                "request_id": "req-2",
                "hash": "0000000000000000",
            },
            [],
        )
        assert len(sent) == 1
        assert sent[0][0]["type"] == "anymol_bundle_error"
        assert sent[0][0]["request_id"] == "req-2"
        assert sent[0][1] is None

        # Unrelated custom messages and malformed request_id are ignored cleanly.
        sent.clear()
        view._handle_bundle_message(
            view, {"type": "trajectory_frame_request", "frame": 0}, []
        )
        view._handle_bundle_message(
            view,
            {
                "type": "anymol_bundle_request",
                "request_id": "x" * 200,
                "hash": _bundle.bundle_hash(),
            },
            [],
        )
        assert sent == []
    finally:
        view.close()

    # Environment opt-outs fall back to full inline _esm/_css.
    for env_key in ("ANYWIDGET_HMR", "ANYMOL_INLINE_ESM"):
        monkeypatch.setenv(env_key, "1")
        assert _bundle.use_shim() is False
        inline_view = MolView()
        try:
            inline_state = inline_view.get_state()
            assert len(inline_state["_esm"]) == len(expected_js.decode("utf-8"))
            assert len(inline_state["_css"]) == len(expected_css.decode("utf-8"))
        finally:
            inline_view.close()
        monkeypatch.delenv(env_key, raising=False)

    # Active marimo runtime skips the shim so marimo's native ModuleCache and export html work.
    fake_context = types.ModuleType("marimo._runtime.context")
    fake_context.get_context = lambda: object()  # type: ignore[attr-defined]
    fake_runtime = types.ModuleType("marimo._runtime")
    fake_runtime.context = fake_context  # type: ignore[attr-defined]
    fake_marimo = types.ModuleType("marimo")
    fake_marimo._runtime = fake_runtime  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "marimo", fake_marimo)
    monkeypatch.setitem(sys.modules, "marimo._runtime", fake_runtime)
    monkeypatch.setitem(sys.modules, "marimo._runtime.context", fake_context)
    assert _bundle.use_shim() is False
    marimo_view = MolView()
    try:
        assert len(marimo_view.get_state()["_esm"]) == len(expected_js.decode("utf-8"))
    finally:
        marimo_view.close()


def test_streamer_fd_reuse_safety_and_fifo_nonblocking(tmp_path, monkeypatch):
    import os
    import threading
    import time

    from anymol import _streamers

    xtc_path = tmp_path / "tiny.xtc"
    xtc_path.write_bytes(
        _build_synthetic_xtc_uncompressed(
            [
                [(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)],
                [(0.7, 0.8, 0.9), (1.0, 1.1, 1.2)],
            ]
        )
    )
    secret_path = tmp_path / "secret.bin"
    secret_path.write_bytes(b"SECRET_UNRELATED_FILE_CONTENT" * 200)

    # 1. Deterministic pin test: close() blocks until an in-flight read completes,
    #    blocks new acquisitions immediately, and closes the FD only afterward.
    _streamers.clear_index_cache()
    pinned = _streamers.open_trajectory_streamer(xtc_path, "xtc")
    assert pinned is not None
    orig_fd = pinned._fd
    expected_frame0 = pinned.read_wire_frame(0)
    assert expected_frame0 is not None
    expected_bytes = bytes(expected_frame0[1])

    entered = threading.Event()
    release = threading.Event()
    real_pread_exact_fd = pinned._pread_exact_fd

    def _delayed_read(fd: int, offset: int, length: int) -> bytes:
        entered.set()
        assert release.wait(timeout=5.0)
        return real_pread_exact_fd(fd, offset, length)

    monkeypatch.setattr(pinned, "_pread_exact_fd", _delayed_read)
    read_result: list[object] = []

    def _reader() -> None:
        read_result.append(pinned.read_wire_frame(0))

    reader_thread = threading.Thread(target=_reader)
    reader_thread.start()
    assert entered.wait(timeout=5.0)

    closer_thread = threading.Thread(target=pinned.close)
    closer_thread.start()
    deadline = time.monotonic() + 2.0
    while not pinned._closing and time.monotonic() < deadline:
        time.sleep(0.001)
    assert pinned._closing is True
    assert closer_thread.is_alive()
    assert os.fstat(orig_fd).st_size > 0
    # Concurrent newcomer sees closing state and gets None immediately.
    assert pinned.read_wire_frame(0) is None

    release.set()
    reader_thread.join(timeout=5.0)
    closer_thread.join(timeout=5.0)
    assert not reader_thread.is_alive() and not closer_thread.is_alive()
    assert len(read_result) == 1 and read_result[0] is not None
    assert bytes(read_result[0][1]) == expected_bytes  # type: ignore[index]
    with pytest.raises(OSError) as exc_info:
        os.fstat(orig_fd)
    assert exc_info.value.errno == errno.EBADF

    # 2. Concurrent readers + close() + immediate FD recycling (pipe & secret file)
    #    under both POSIX (pread) and simulated Windows (lseek+read) paths.
    for simulate_windows in (False, True):
        with monkeypatch.context() as mp:
            if simulate_windows:
                mp.setattr(_streamers, "_HAS_PREAD", False)
                mp.setattr(_streamers.LocalTrajectoryStreamer, "lock_free", False)
            errors: list[str] = []
            for _ in range(12):
                s = _streamers.open_trajectory_streamer(xtc_path, "xtc")
                assert s is not None
                stop = threading.Event()
                recycled_fds: list[int] = []

                def _worker(
                    streamer: typing.Any = s, flag: threading.Event = stop
                ) -> None:
                    while not flag.is_set():
                        try:
                            res = streamer.read_wire_frame(0)
                            if res is None:
                                break
                            payload = bytes(res[1])
                            if (
                                b"SECRET_UNRELATED" in payload
                                or payload != expected_bytes
                            ):
                                errors.append("leaked or corrupted payload")
                                flag.set()
                                break
                        except Exception as exc:
                            errors.append(f"{type(exc).__name__}: {exc}")
                            flag.set()
                            break

                def _closer(
                    streamer: typing.Any = s,
                    flag: threading.Event = stop,
                    fds: list[int] = recycled_fds,
                ) -> None:
                    time.sleep(0.0005)
                    streamer.close()
                    r_fd, w_fd = os.pipe()
                    sec_fd = os.open(secret_path, os.O_RDONLY)
                    fds.extend([r_fd, w_fd, sec_fd])
                    time.sleep(0.001)
                    flag.set()

                threads = [threading.Thread(target=_worker) for _ in range(4)]
                tc = threading.Thread(target=_closer)
                for t in threads:
                    t.start()
                tc.start()
                tc.join(timeout=5.0)
                for t in threads:
                    t.join(timeout=5.0)
                for fd_num in recycled_fds:
                    try:
                        os.close(fd_num)
                    except OSError:
                        pass
                s.close()
                assert not errors, (
                    f"FD-reuse errors (windows={simulate_windows}): {errors}"
                )

    # 3. FIFO paths return None immediately without blocking on open().
    if hasattr(os, "mkfifo"):
        fifo_path = tmp_path / "trap.xtc"
        os.mkfifo(fifo_path)
        result_box: list[object] = []

        def _open_fifo() -> None:
            result_box.append(_streamers.open_trajectory_streamer(fifo_path, "xtc"))

        t_fifo = threading.Thread(target=_open_fifo, daemon=True)
        t0 = time.monotonic()
        t_fifo.start()
        t_fifo.join(timeout=2.0)
        assert not t_fifo.is_alive(), "open_trajectory_streamer blocked on FIFO"
        assert time.monotonic() - t0 < 2.0
        assert result_box == [None]


def test_trr_exact_count_long_version_lammps_validation_and_f32_scale_parity(
    tmp_path, monkeypatch
):
    import struct

    np = pytest.importorskip("numpy")
    from anymol import _streamers

    _streamers.clear_index_cache()

    # 1. Mixed-frequency > 64-frame TRR reports exact frame_count at open() and never mutates.
    mixed_records = []
    for k in range(100):
        if k in (0, 1, 2) or k >= 50:
            mixed_records.append(
                _build_synthetic_trr_record(
                    [(float(k), 0.5, 0.25), (float(k) + 0.1, 0.6, 0.35)], natoms=2
                )
            )
        else:
            mixed_records.append(
                _build_synthetic_trr_record(None, natoms=2, has_velocities=True)
            )
    trr_mixed = tmp_path / "mixed100.trr"
    trr_mixed.write_bytes(b"".join(mixed_records))
    s_mixed = _streamers.open_trajectory_streamer(trr_mixed, "trr")
    assert s_mixed is not None
    try:
        assert s_mixed.frame_count == 53
        _, raw50_before = s_mixed.read_wire_frame(50)
        _, raw3 = s_mixed.read_wire_frame(3)
        _, raw50_after = s_mixed.read_wire_frame(50)
        assert s_mixed.frame_count == 53
        assert bytes(raw50_before) == bytes(raw50_after)
        # Coordinate frame 3 corresponds to record 50 (x0 = 50.0 nm = 500.0 A).
        assert np.frombuffer(raw3, dtype="<f4")[0] == pytest.approx(500.0)
    finally:
        s_mixed.close()

    # 2. TRR headers with 200-byte and 256-byte version strings open and decode cleanly.
    for vlen in (200, 256):
        longver_path = tmp_path / f"longver_{vlen}.trr"
        longver_path.write_bytes(
            _build_synthetic_trr_record(
                [(0.2, 0.4, 0.6), (0.8, 1.0, 1.2)],
                natoms=2,
                version=b"V" * vlen,
            )
        )
        s_lv = _streamers.open_trajectory_streamer(longver_path, "trr")
        assert s_lv is not None
        try:
            assert s_lv.atom_count == 2 and s_lv.frame_count == 1
            _, raw_lv = s_lv.read_wire_frame(0)
            np.testing.assert_allclose(
                np.frombuffer(raw_lv, dtype="<f4").reshape(3, 2),
                np.array([[2.0, 8.0], [4.0, 10.0], [6.0, 12.0]], dtype=np.float32),
                rtol=0,
                atol=1e-5,
            )
        finally:
            s_lv.close()

    # 3. LAMMPS uneven per-row column counts rejected in both NumPy and stdlib paths.
    uneven_path = tmp_path / "uneven.lammpstrj"
    uneven_path.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
        "ITEM: ATOMS id x y z\n"
        "1 1.0 2.0\n"
        "2 4.0 5.0 6.0 7.0\n",
        encoding="utf-8",
    )
    s_uneven = _streamers.open_trajectory_streamer(uneven_path, "lammpstrj")
    assert s_uneven is not None
    try:
        with pytest.raises(ValueError, match="Missing columns"):
            s_uneven.read_wire_frame(0)
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "numpy", None)
            with pytest.raises(ValueError, match="Missing columns"):
                s_uneven.read_wire_frame(0)
    finally:
        s_uneven.close()

    # 4. LAMMPS non-finite box bounds rejected at open (frame 0) and on read (frame 1).
    nanbox_path = tmp_path / "nanbox.lammpstrj"
    nanbox_path.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 nan\n0 10\n0 10\n"
        "ITEM: ATOMS id xs ys zs\n1 0.1 0.2 0.3\n2 0.4 0.5 0.6\n",
        encoding="utf-8",
    )
    assert _streamers.open_trajectory_streamer(nanbox_path, "lammpstrj") is None

    nanbox_f1_path = tmp_path / "nanbox_f1.lammpstrj"
    nanbox_f1_path.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
        "ITEM: ATOMS id x y z\n1 1.0 2.0 3.0\n"
        "ITEM: TIMESTEP\n1\nITEM: NUMBER OF ATOMS\n1\n"
        "ITEM: BOX BOUNDS pp pp pp\n-1e308 1e308\n0 10\n0 10\n"
        "ITEM: ATOMS id xs ys zs\n1 0.5 0.5 0.5\n",
        encoding="utf-8",
    )
    s_nan1 = _streamers.open_trajectory_streamer(nanbox_f1_path, "lammpstrj")
    assert s_nan1 is not None
    try:
        assert s_nan1.read_wire_frame(0) is not None
        with pytest.raises(ValueError, match="Invalid or incomplete LAMMPS"):
            s_nan1.read_wire_frame(1)
    finally:
        s_nan1.close()

    # 5. LAMMPS float-syntax IDs and subnormal box_len match bit-for-bit across NumPy & stdlib.
    fltid_path = tmp_path / "fltid.lammpstrj"
    fltid_path.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\n"
        "ITEM: BOX BOUNDS pp pp pp\n0 10\n0 10\n0 10\n"
        "ITEM: ATOMS id x y z\n2.0 9.0 8.0 7.0\n1.0 1.0 2.0 3.0\n",
        encoding="utf-8",
    )
    s_fltid = _streamers.open_trajectory_streamer(fltid_path, "lammpstrj")
    assert s_fltid is not None
    try:
        _, np_id = s_fltid.read_wire_frame(0)
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "numpy", None)
            _, py_id = s_fltid.read_wire_frame(0)
        assert bytes(np_id) == bytes(py_id)
        assert struct.unpack("<6f", bytes(np_id)) == (1.0, 9.0, 2.0, 8.0, 3.0, 7.0)
    finally:
        s_fltid.close()

    subbox_path = tmp_path / "subbox.lammpstrj"
    subbox_path.write_text(
        "ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n2\n"
        "ITEM: BOX BOUNDS xy xz yz pp pp pp\n0 10 1.0\n0 10 1.0\n0 1e-320 1.0\n"
        "ITEM: ATOMS id xs ys z\n1 0.5 0.5 1e-321\n2 0.5 0.5 2e-321\n",
        encoding="utf-8",
    )
    s_sub = _streamers.open_trajectory_streamer(subbox_path, "lammpstrj")
    assert s_sub is not None
    try:
        _, np_sub = s_sub.read_wire_frame(0)
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "numpy", None)
            _, py_sub = s_sub.read_wire_frame(0)
        assert bytes(np_sub) == bytes(py_sub)
        assert np.all(np.isfinite(np.frombuffer(np_sub, dtype="<f4")))
    finally:
        s_sub.close()

    # 6. NumPy vs stdlib float32 scale_factor bit-exactness (non-power-of-two scale=0.1).
    nc_coords = [
        [(1.234567, -2.345678, 3.456789), (-4.567891, 5.678912, -6.789123)],
    ]
    nc_path = tmp_path / "scale_f32.nc"
    nc_path.write_bytes(
        _build_synthetic_netcdf_v3(
            nc_coords, version=1, double_precision=False, scale_factor=0.1
        )
    )
    s_nc = _streamers.open_trajectory_streamer(nc_path, "nctraj")
    assert s_nc is not None
    try:
        _, np_nc = s_nc.read_wire_frame(0)
        with monkeypatch.context() as mp:
            mp.setitem(sys.modules, "numpy", None)
            _, py_nc = s_nc.read_wire_frame(0)
        assert bytes(np_nc) == bytes(py_nc)
        expected_f64 = (
            np.array(nc_coords[0], dtype=np.float32).T.astype(np.float64) * 0.1
        ).astype("<f4")
        assert bytes(np_nc) == expected_f64.tobytes()
    finally:
        s_nc.close()


def test_sources_frame_header_validation_and_molview_subclass_and_init_cleanup(
    tmp_path, monkeypatch
):
    import os

    from anymol import _bundle, _streamers

    # 1. _sources rejects reserved and invalid frame response headers with HTTP 500.
    bad_headers = [
        {"Content-Length": "0"},
        {"Connection": "close"},
        {"Transfer-Encoding": "chunked"},
        {"Access-Control-Allow-Origin": "https://evil.example"},
        {"Bad Header": "1"},
        {"X-Test:Inject": "1"},
        {"": "1"},
        {"X-Anymol-Encoding": "xtc\r\nX-Evil: 1"},
        {"X-Anymol-Encoding": "xtc\x00bad"},
        {"X-Anymol-Encoding": "xtc-\u2603"},
    ]
    active_headers: dict[str, str] = {}

    class _HeaderReader:
        def read(self, _frame_part: str):
            return active_headers, b"\x00\x00\x80?"

    reader = _HeaderReader()
    frames_url = _sources.serve_frames(reader.read)
    try:
        for hdrs in bad_headers:
            active_headers = hdrs
            status, resp_headers, body = _loopback_request(f"{frames_url}/0")
            assert status == 500, f"Expected 500 for {hdrs!r}, got {status}"
            assert resp_headers.get("x-anymol-error") == "1"
            assert b"Invalid response header" in body

        active_headers = {"X-Anymol-Encoding": "xtc"}
        status_ok, resp_ok, body_ok = _loopback_request(f"{frames_url}/0")
        assert status_ok == 200
        assert resp_ok.get("x-anymol-encoding") == "xtc"
        assert body_ok == b"\x00\x00\x80?"
    finally:
        _sources.release_url(frames_url)

    # 2. MolView subclasses overriding _esm or _css preserve their custom assets
    #    even when the bundle deduplication shim is active.
    monkeypatch.delenv("ANYWIDGET_HMR", raising=False)
    monkeypatch.delenv("ANYMOL_INLINE_ESM", raising=False)
    assert _bundle.use_shim() is True

    class _CustomEsmView(MolView):
        _esm = "export default { render() {} }"

    class _CustomCssView(MolView):
        _css = ".anymol-custom { outline: 1px solid red; }"

    esm_sub = _CustomEsmView()
    css_sub = _CustomCssView()
    try:
        assert esm_sub.get_state()["_esm"] == "export default { render() {} }"
        assert (
            css_sub.get_state()["_css"] == ".anymol-custom { outline: 1px solid red; }"
        )
    finally:
        esm_sub.close()
        css_sub.close()

    # 3. Late failure inside MolView.__init__ (after super().__init__ and serve_frames)
    #    releases served URLs, closes the streamer FD, and closes the widget cleanly.
    pdb_path = tmp_path / "sys.pdb"
    pdb_path.write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  ALA A   2       1.000   0.000   0.000  1.00  0.00           C\n"
        "END\n",
        encoding="utf-8",
    )
    dcd_path = tmp_path / "sys.dcd"
    dcd_path.write_bytes(_build_synthetic_dcd([[(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)]]))
    baseline_files = dict(_sources._files)
    baseline_streams = set(_sources._streams)
    opened_fds: list[int] = []
    real_open = _streamers.open_trajectory_streamer

    def _tracking_open(path: typing.Any, fmt: str):
        s = real_open(path, fmt)
        if s is not None:
            opened_fds.append(s._fd)
        return s

    closed_count = 0
    real_close = MolView.close

    def _tracking_close(self: MolView) -> None:
        nonlocal closed_count
        closed_count += 1
        real_close(self)

    real_on_msg = MolView.on_msg

    def _failing_on_msg(
        self: MolView, callback: typing.Any, remove: bool = False
    ) -> None:
        if callback == self._handle_trajectory_message:
            raise RuntimeError("injected late init failure")
        real_on_msg(self, callback, remove=remove)

    monkeypatch.setattr(_streamers, "open_trajectory_streamer", _tracking_open)
    monkeypatch.setattr(MolView, "close", _tracking_close)
    monkeypatch.setattr(MolView, "on_msg", _failing_on_msg)

    import ipywidgets

    baseline_widgets = len(ipywidgets.Widget._active_widgets)
    with pytest.raises(RuntimeError, match="injected late init failure"):
        MolView(pdb_path, trajectory=dcd_path)

    assert closed_count >= 1
    assert len(ipywidgets.Widget._active_widgets) == baseline_widgets
    assert _sources._files == baseline_files
    assert set(_sources._streams) == baseline_streams
    assert len(opened_fds) == 1
    with pytest.raises(OSError) as exc_info:
        os.fstat(opened_fds[0])
    assert exc_info.value.errno == errno.EBADF


def test_streamer_per_frame_unit_cell_passthrough(tmp_path):
    """Streamers emit accurate per-frame unit cells over both HTTP and comm."""
    import math
    import struct

    mda = pytest.importorskip("MDAnalysis")
    df = pytest.importorskip("MDAnalysisTests.datafiles")
    from anymol import _streamers

    def _parse_cell_hdr(val: str) -> list[float]:
        parts = [float(x) for x in val.split(",")]
        assert len(parts) == 6
        return parts

    # 1. DCD: real triclinic CHARMM C36, NAMD cosine, orthogonal cosine, and boxless.
    for dcd_file in (df.DCD_TRICLINIC, df.DCD_NAMD_TRICLINIC, df.waterDCD):
        ref = mda.coordinates.DCD.DCDReader(dcd_file)
        s = _streamers.open_trajectory_streamer(dcd_file, "dcd")
        assert s is not None
        try:
            for idx in (0, min(1, len(ref) - 1)):
                ref_dims = [float(x) for x in ref[idx].dimensions]
                wire = s.read_wire_frame(idx)
                assert wire is not None
                headers, _ = wire
                assert "X-Anymol-Cell" in headers
                assert _parse_cell_hdr(headers["X-Anymol-Cell"]) == pytest.approx(
                    ref_dims, abs=1e-4, rel=1e-5
                )
                comm = s.read(idx)
                assert comm is not None
                meta, _ = comm
                assert meta["cell"] == pytest.approx(ref_dims, abs=1e-4, rel=1e-5)
        finally:
            s.close()
            ref.close()

    boxless_dcd = _streamers.open_trajectory_streamer(df.DCD, "dcd")
    assert boxless_dcd is not None
    try:
        wire0 = boxless_dcd.read_wire_frame(0)
        assert wire0 is not None
        assert "X-Anymol-Cell" not in wire0[0]
        comm0 = boxless_dcd.read(0)
        assert comm0 is not None
        assert "cell" not in comm0[0]
    finally:
        boxless_dcd.close()

    # Synthetic DCD: NAMD 2.5 direct degrees on frame 0 and zeroed box on frame 1.
    raw_deg_dcd = bytearray(
        _build_synthetic_dcd(
            [
                [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)],
                [(7.0, 8.0, 9.0), (10.0, 11.0, 12.0)],
            ],
            extra_block=True,
        )
    )
    # Header (92) + title (92) + natom (12) = 196; frame 0 extra block at 200..248.
    struct.pack_into("<6d", raw_deg_dcd, 200, 40.0, 85.0, 50.0, 80.0, 75.0, 60.0)
    # Frame stride = 56 (extra) + 3 * (8 + 8) = 104; frame 1 extra block at 304..352.
    struct.pack_into("<6d", raw_deg_dcd, 304, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    deg_dcd_path = tmp_path / "namd_deg.dcd"
    deg_dcd_path.write_bytes(bytes(raw_deg_dcd))
    deg_s = _streamers.open_trajectory_streamer(deg_dcd_path, "dcd")
    assert deg_s is not None
    try:
        wire0 = deg_s.read_wire_frame(0)
        assert wire0 is not None
        assert _parse_cell_hdr(wire0[0]["X-Anymol-Cell"]) == pytest.approx(
            [40.0, 50.0, 60.0, 75.0, 80.0, 85.0], abs=1e-5
        )
        comm0 = deg_s.read(0)
        assert comm0 is not None
        assert comm0[0]["cell"] == pytest.approx(
            [40.0, 50.0, 60.0, 75.0, 80.0, 85.0], abs=1e-5
        )
        wire1 = deg_s.read_wire_frame(1)
        assert wire1 is not None
        assert "X-Anymol-Cell" not in wire1[0]
        comm1 = deg_s.read(1)
        assert comm1 is not None
        assert "cell" not in comm1[0]
    finally:
        deg_s.close()

    # 2. TRR (triclinic GRO+TRR): HTTP loopback (with CORS expose) + WebSocket comm.
    u_trr = mda.Universe(df.GRO, df.TRR)
    trr_view = MolView(df.GRO, trajectory=df.TRR)
    try:
        comm_replies: list[tuple[dict, list]] = []
        trr_view.send = lambda msg, buffers=None: comm_replies.append(
            (msg, buffers or [])
        )
        for idx in (0, 1):
            expected = [float(x) for x in u_trr.trajectory[idx].dimensions]
            status, headers, _ = _loopback_request(
                f"{trr_view._source['frames_url']}/{idx}"
            )
            assert status == 200
            assert "X-Anymol-Cell" in headers.get("access-control-expose-headers", "")
            assert "x-anymol-cell" in headers
            assert _parse_cell_hdr(headers["x-anymol-cell"]) == pytest.approx(
                expected, abs=1e-4, rel=1e-5
            )

            comm_replies.clear()
            trr_view._handle_trajectory_message(
                trr_view,
                {
                    "type": "trajectory_frame_request",
                    "request_id": f"trr-{idx}",
                    "frame": idx,
                },
                [],
            )
            assert len(comm_replies) == 1
            msg, _ = comm_replies[0]
            assert msg["cell"] == pytest.approx(expected, abs=1e-4, rel=1e-5)
    finally:
        trr_view.close()
        u_trr.trajectory.close()

    # 3. NetCDF (PRMncdf+NCDF): HTTP loopback + WebSocket comm, plus synthetic lengths-only.
    u_nc = mda.Universe(df.PRMncdf, df.NCDF)
    nc_view = MolView(df.PRMncdf, trajectory=df.NCDF, trajectory_format="nctraj")
    try:
        comm_replies = []
        nc_view.send = lambda msg, buffers=None: comm_replies.append(
            (msg, buffers or [])
        )
        for idx in (0, 1):
            expected = [float(x) for x in u_nc.trajectory[idx].dimensions]
            status, headers, _ = _loopback_request(
                f"{nc_view._source['frames_url']}/{idx}"
            )
            assert status == 200
            assert "x-anymol-cell" in headers
            assert _parse_cell_hdr(headers["x-anymol-cell"]) == pytest.approx(
                expected, abs=1e-4, rel=1e-5
            )

            comm_replies.clear()
            nc_view._handle_trajectory_message(
                nc_view,
                {
                    "type": "trajectory_frame_request",
                    "request_id": f"nc-{idx}",
                    "frame": idx,
                },
                [],
            )
            assert len(comm_replies) == 1
            msg, _ = comm_replies[0]
            assert msg["cell"] == pytest.approx(expected, abs=1e-4, rel=1e-5)
    finally:
        nc_view.close()
        u_nc.trajectory.close()

    # Synthetic NetCDF v3 with cell_lengths only (no cell_angles -> defaults to 90 deg).
    def _nc_str(name: str) -> bytes:
        raw = name.encode("ascii")
        return struct.pack(">I", len(raw)) + raw + (b"\x00" * ((-len(raw)) & 3))

    nc_hdr = bytearray(b"CDF\x02")
    nc_hdr.extend(struct.pack(">I", 2))  # 2 frames
    nc_hdr.extend(struct.pack(">II", 10, 4))  # 4 dims
    nc_hdr.extend(_nc_str("frame") + struct.pack(">I", 0))
    nc_hdr.extend(_nc_str("atom") + struct.pack(">I", 2))
    nc_hdr.extend(_nc_str("spatial") + struct.pack(">I", 3))
    nc_hdr.extend(_nc_str("cell_spatial") + struct.pack(">I", 3))
    nc_hdr.extend(struct.pack(">II", 0, 0))  # no global attrs
    nc_hdr.extend(struct.pack(">II", 11, 2))  # 2 vars
    # coordinates(frame, atom, spatial): float32, vsize = 24
    nc_hdr.extend(_nc_str("coordinates"))
    nc_hdr.extend(struct.pack(">IIII", 3, 0, 1, 2))
    nc_hdr.extend(struct.pack(">II", 0, 0))
    nc_hdr.extend(struct.pack(">II", 5, 24))
    coords_off_pos = len(nc_hdr)
    nc_hdr.extend(b"\x00" * 8)
    # cell_lengths(frame, cell_spatial): float64, vsize = 24
    nc_hdr.extend(_nc_str("cell_lengths"))
    nc_hdr.extend(struct.pack(">III", 2, 0, 3))
    nc_hdr.extend(struct.pack(">II", 0, 0))
    nc_hdr.extend(struct.pack(">II", 6, 24))
    cell_off_pos = len(nc_hdr)
    nc_hdr.extend(b"\x00" * 8)
    data_start = len(nc_hdr)
    struct.pack_into(">Q", nc_hdr, coords_off_pos, data_start)
    struct.pack_into(">Q", nc_hdr, cell_off_pos, data_start + 24)
    # Record 0
    nc_hdr.extend(struct.pack(">6f", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
    nc_hdr.extend(struct.pack(">3d", 25.5, 30.25, 40.75))
    # Record 1
    nc_hdr.extend(struct.pack(">6f", 7.0, 8.0, 9.0, 10.0, 11.0, 12.0))
    nc_hdr.extend(struct.pack(">3d", 26.0, 31.0, 41.0))

    nc_len_path = tmp_path / "lengths_only.nc"
    nc_len_path.write_bytes(bytes(nc_hdr))
    nc_len_s = _streamers.open_trajectory_streamer(nc_len_path, "nctraj")
    assert nc_len_s is not None
    try:
        for idx, expected in (
            (0, [25.5, 30.25, 40.75, 90.0, 90.0, 90.0]),
            (1, [26.0, 31.0, 41.0, 90.0, 90.0, 90.0]),
        ):
            wire = nc_len_s.read_wire_frame(idx)
            assert wire is not None
            assert _parse_cell_hdr(wire[0]["X-Anymol-Cell"]) == pytest.approx(
                expected, abs=1e-5
            )
            comm = nc_len_s.read(idx)
            assert comm is not None
            assert comm[0]["cell"] == pytest.approx(expected, abs=1e-5)
    finally:
        nc_len_s.close()

    # 4. LAMMPS: triclinic frame 0 and orthogonal frame 1.
    lammps_path = tmp_path / "cells.lammpstrj"
    lammps_path.write_text(
        "ITEM: TIMESTEP\n"
        "0\n"
        "ITEM: NUMBER OF ATOMS\n"
        "2\n"
        "ITEM: BOX BOUNDS xy xz yz pp pp pp\n"
        "0.0 15.0 5.0\n"
        "0.0 10.0 0.0\n"
        "0.0 10.0 0.0\n"
        "ITEM: ATOMS id x y z\n"
        "1 1.0 2.0 3.0\n"
        "2 4.0 5.0 6.0\n"
        "ITEM: TIMESTEP\n"
        "1\n"
        "ITEM: NUMBER OF ATOMS\n"
        "2\n"
        "ITEM: BOX BOUNDS pp pp pp\n"
        "0.0 12.0\n"
        "1.0 16.0\n"
        "-2.0 16.0\n"
        "ITEM: ATOMS id x y z\n"
        "1 2.0 3.0 4.0\n"
        "2 5.0 6.0 7.0\n",
        encoding="utf-8",
    )
    lmp_s = _streamers.open_trajectory_streamer(lammps_path, "lammpstrj")
    assert lmp_s is not None
    try:
        expected_tric = [
            10.0,
            math.sqrt(125.0),
            10.0,
            90.0,
            90.0,
            math.degrees(math.acos(1.0 / math.sqrt(5.0))),
        ]
        wire0 = lmp_s.read_wire_frame(0)
        assert wire0 is not None
        assert _parse_cell_hdr(wire0[0]["X-Anymol-Cell"]) == pytest.approx(
            expected_tric, abs=1e-5
        )
        comm0 = lmp_s.read(0)
        assert comm0 is not None
        assert comm0[0]["cell"] == pytest.approx(expected_tric, abs=1e-5)

        expected_orth = [12.0, 15.0, 18.0, 90.0, 90.0, 90.0]
        wire1 = lmp_s.read_wire_frame(1)
        assert wire1 is not None
        assert _parse_cell_hdr(wire1[0]["X-Anymol-Cell"]) == pytest.approx(
            expected_orth, abs=1e-5
        )
        comm1 = lmp_s.read(1)
        assert comm1 is not None
        assert comm1[0]["cell"] == pytest.approx(expected_orth, abs=1e-5)
    finally:
        lmp_s.close()


def test_molview_preload_inlines_local_files_and_validates(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from MDAnalysis.tests import datafiles as df

    files_before = dict(_sources._files)
    streams_before = dict(_sources._streams)

    # 1. Local topology + trajectory with preload=True embeds both inline as NativeSource
    #    without opening a streamer or registering loopback HTTP URLs.
    xtc_view = MolView(df.GRO, trajectory=df.XTC, preload=True)
    try:
        assert xtc_view._source["kind"] == "native"
        assert xtc_view._trajectory_provider is None
        assert "data" in xtc_view._source["model"]
        assert "url" not in xtc_view._source["model"]
        assert xtc_view._source["model"]["data"] == pathlib.Path(df.GRO).read_bytes()
        assert "data" in xtc_view._source["coordinates"]
        assert "url" not in xtc_view._source["coordinates"]
        assert (
            xtc_view._source["coordinates"]["data"] == pathlib.Path(df.XTC).read_bytes()
        )
        assert _sources._files == files_before
        assert _sources._streams == streams_before
    finally:
        xtc_view.close()

    # 2. Single local structure with preload=True embeds model bytes inline.
    pdb_path = tmp_path / "mini.pdb"
    pdb_path.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n")
    struct_view = MolView(pdb_path, preload=True)
    try:
        assert struct_view._source["kind"] == "structure"
        assert struct_view._source["model"]["data"] == pdb_path.read_bytes()
        assert "url" not in struct_view._source["model"]
        assert _sources._files == files_before
    finally:
        struct_view.close()

    # 3. Mixed in-memory topology + local trajectory with preload=True embeds trajectory inline.
    mixed_view = MolView(
        content=pathlib.Path(df.PSF).read_text(encoding="utf-8"),
        format="psf",
        trajectory=df.DCD2,
        preload=True,
    )
    try:
        assert mixed_view._source["kind"] == "native"
        assert mixed_view._trajectory_provider is None
        assert (
            mixed_view._source["coordinates"]["data"]
            == pathlib.Path(df.DCD2).read_bytes()
        )
        assert _sources._files == files_before
    finally:
        mixed_view.close()

    # 4. Validation errors and inline size limit.
    with pytest.raises(TypeError, match="preload"):
        MolView(pdb_path, preload="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="`topology` or `content`"):
        MolView(preload=True)
    with pytest.raises(ValueError, match="pdb_id"):
        MolView(pdb_id="5g53", preload=True)

    monkeypatch.setattr(_sources, "_MAX_INLINE_BYTES", 8)
    with pytest.raises(ValueError, match="inline transport limit"):
        MolView(pdb_path, preload=True)
    assert _sources._files == files_before
    assert _sources._streams == streams_before
