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
