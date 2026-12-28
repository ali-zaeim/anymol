import gc
import json
import struct
import sys
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor

import pytest

from anymol import MolView, _sources
from anymol._trajectory import (
    TOPOLOGY_FORMAT,
    encode_bond_orders,
    pack_topology,
    quantize_frame,
)

_HEADER = struct.Struct("<4sII")


def unpack_topology(data):
    """Decode a binary payload produced by `pack_topology` into Python/NumPy fields."""
    np = pytest.importorskip("numpy")
    dtypes = {
        code: np.dtype(f"<{code}") for code in ("u1", "u2", "u4", "i2", "i4", "f4")
    }
    view = memoryview(data).cast("B")
    if len(view) < _HEADER.size:
        raise ValueError("Invalid topology payload: truncated header.")
    magic, version, header_len = _HEADER.unpack_from(view, 0)
    if magic != b"AMTP" or version != 1:
        raise ValueError(f"Unsupported topology header: {magic!r} v{version}.")
    body_start = _HEADER.size + header_len
    if len(view) < body_start:
        raise ValueError("Invalid topology payload: truncated metadata.")
    header = json.loads(bytes(view[_HEADER.size : body_start]).decode("utf-8"))
    atom_count = int(header["atom_count"])
    bond_count = int(header["bond_count"])
    strings = header["strings"]
    scalars = header.get("scalars", {})
    columns = header["columns"]
    body = view[body_start:]

    def read_col(name):
        spec = columns.get(name)
        if spec is None:
            return None
        start = int(spec["offset"])
        end = start + int(spec["byte_length"])
        return np.frombuffer(body[start:end], dtype=dtypes[spec["dtype"]]).copy()

    def decode_strings(table_key, col_key, default):
        table = strings.get(table_key)
        if not table:
            return [default] * atom_count
        codes = read_col(col_key)
        if codes is None:
            return [table[0]] * atom_count
        return [table[int(i)] for i in codes]

    def int_or_scalar(col_key, default):
        col = read_col(col_key)
        if col is not None:
            return col.astype(np.int64)
        return np.full(atom_count, int(scalars.get(col_key, default)), dtype=np.int64)

    if bond_count > 0:
        bonds = np.column_stack(
            [read_col("bond_atom_a"), read_col("bond_atom_b")]
        ).astype(np.int64)
        ord_col = read_col("bond_order")
        bond_orders = (
            ord_col if ord_col is not None else np.ones(bond_count, dtype=np.uint8)
        )
    else:
        bonds = np.empty((0, 2), dtype=np.int64)
        bond_orders = np.empty(0, dtype=np.uint8)

    occ_col = read_col("occupancy")
    bfac_col = read_col("b_factor")
    chg_col = read_col("formal_charge")
    return {
        "atom_count": atom_count,
        "bond_count": bond_count,
        "atom_names": decode_strings("atom_names", "atom_name", "X"),
        "comp_ids": decode_strings("comp_ids", "comp_id", "UNK"),
        "elements": decode_strings("elements", "element", ""),
        "chain_ids": decode_strings("chain_ids", "chain_id", ""),
        "alt_ids": decode_strings("alt_ids", "alt_id", ""),
        "ins_codes": decode_strings("ins_codes", "ins_code", ""),
        "record_types": decode_strings("record_types", "record_type", "ATOM"),
        "seq_ids": int_or_scalar("seq_id", 1),
        "residue_indices": int_or_scalar("residue_index", 0),
        "occupancies": (
            occ_col if occ_col is not None else np.ones(atom_count, dtype=np.float32)
        ),
        "b_factors": (
            bfac_col if bfac_col is not None else np.zeros(atom_count, dtype=np.float32)
        ),
        "formal_charges": (
            chg_col.astype(np.int64)
            if chg_col is not None
            else np.zeros(atom_count, dtype=np.int64)
        ),
        "bonds": bonds,
        "bond_orders": bond_orders,
    }


def _build_synthetic_universe(n_atoms, n_frames):
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    from MDAnalysis.coordinates.memory import MemoryReader

    universe = mda.Universe.empty(
        n_atoms,
        n_residues=n_atoms,
        atom_resindex=np.arange(n_atoms, dtype=int),
        trajectory=True,
    )
    universe.add_TopologyAttr("name", ["CA"] * n_atoms)
    universe.add_TopologyAttr("type", ["C"] * n_atoms)
    universe.add_TopologyAttr("resname", ["GLY"] * n_atoms)
    universe.add_TopologyAttr("resid", np.arange(1, n_atoms + 1, dtype=int))
    universe.add_TopologyAttr("segid", ["A"])
    for name, value in {
        "altLocs": "",
        "chainIDs": "A",
        "icodes": "",
        "occupancies": 1.0,
        "tempfactors": 0.0,
        "elements": "C",
        "record_types": "ATOM",
        "formalcharges": 0,
    }.items():
        universe.add_TopologyAttr(name, [value] * n_atoms)

    coordinates = np.arange(n_frames * n_atoms * 3, dtype=np.float32).reshape(
        n_frames, n_atoms, 3
    )
    universe.load_new(
        coordinates,
        format=MemoryReader,
        dimensions=np.tile([100, 100, 100, 90, 90, 90], (n_frames, 1)),
    )
    return universe, coordinates


def _request_frames(view, frames):
    sent = []
    view.send = lambda content, buffers=None: sent.append((content, buffers[0]))
    for frame in frames:
        view._handle_trajectory_message(
            view,
            {
                "type": "trajectory_frame_request",
                "request_id": f"frame-{frame}",
                "frame": frame,
            },
            [],
        )
    return sent


def _planar_frame(view, frame):
    return view._trajectory_provider.planar_frame(view.frame_indices[frame])


def _decode_frame(content, payload):
    np = pytest.importorskip("numpy")
    if content.get("encoding") is None:
        return np.frombuffer(payload, dtype=np.float32).reshape(3, -1)
    assert content["encoding"] == "uint16"
    steps = np.frombuffer(payload, dtype="<u2").reshape(3, -1)
    return (np.asarray(content["origin"])[:, None] + steps) * content["scale"]


def test_generated_topology_carries_elements_charges_orders_and_bonds(monkeypatch):
    np = pytest.importorskip("numpy")
    universe, _ = _build_synthetic_universe(n_atoms=4, n_frames=2)
    universe.add_bonds([(0, 1)], order=[2])
    universe.add_bonds([(1, 2)], order=[1.5])
    universe.add_bonds([(2, 3)], guessed=True)
    universe.atoms.formalcharges = [0, 1, -2, 0]
    universe.atoms.tempfactors = [0.0, 12.5, 34.0, 56.25]
    universe.atoms.occupancies = [1.0, 0.5, 1.0, 0.25]
    universe.atoms.altLocs = ["", "A", "", "B"]
    universe.residues.icodes = ["", "A", "", ""]
    universe.atoms.record_types = ["ATOM", "ATOM", "HETATM", "HETATM"]

    def fail_getitem(_self, _frame):
        pytest.fail("Topology generation unexpectedly read a trajectory frame")

    monkeypatch.setattr(type(universe.trajectory), "__getitem__", fail_getitem)

    for include_guessed_bonds, expected_bonds, expected_orders in [
        (False, [(0, 1), (1, 2)], [2, 15]),
        (True, [(0, 1), (1, 2), (2, 3)], [2, 15, 1]),
    ]:
        view = MolView.from_mdanalysis(
            universe, include_guessed_bonds=include_guessed_bonds
        )
        model = view._source["model"]
        assert model["format"] == TOPOLOGY_FORMAT and model["binary"] is True
        decoded = unpack_topology(model["data"])
        assert decoded["elements"] == ["C", "C", "C", "C"]
        assert decoded["formal_charges"].tolist() == [0, 1, -2, 0]
        np.testing.assert_allclose(decoded["b_factors"], [0.0, 12.5, 34.0, 56.25])
        np.testing.assert_allclose(decoded["occupancies"], [1.0, 0.5, 1.0, 0.25])
        assert decoded["alt_ids"] == ["", "A", "", "B"]
        assert decoded["ins_codes"] == ["", "A", "", ""]
        assert decoded["record_types"] == ["ATOM", "ATOM", "HETATM", "HETATM"]
        assert [tuple(row) for row in decoded["bonds"].tolist()] == expected_bonds
        assert decoded["bond_orders"].tolist() == expected_orders
        view.close()

    subset_view = MolView.from_mdanalysis(
        universe.atoms[[2, 1]], include_guessed_bonds=True
    )
    subset_decoded = unpack_topology(subset_view._source["model"]["data"])
    assert [tuple(row) for row in subset_decoded["bonds"].tolist()] == [(0, 1)]
    assert subset_decoded["bond_orders"].tolist() == [15]
    subset_view.close()


def test_options_are_validated():
    universe, _ = _build_synthetic_universe(n_atoms=2, n_frames=4)
    view = MolView.from_mdanalysis(universe, preload=True, precision=None)
    assert view._source["frames_data"] and view._trajectory_provider is None
    assert view._source["frames_url"] is None
    with pytest.raises(TypeError, match="frame_cache_size"):
        MolView.from_mdanalysis(universe, frame_cache_size=2)
    for options, exc, match in [
        ({"precision": "exact"}, ValueError, "precision"),
        ({"precision": 0}, ValueError, "precision"),
        (
            {"preload": True, "precision": 0.01},
            ValueError,
            "precision",
        ),
        ({"preload": "yes"}, TypeError, "preload"),
        ({"start": 2, "stop": 2}, ValueError, "empty"),
        ({"step": 0}, ValueError, "step"),
        ({"start": True}, ValueError, "start"),
        ({"include_guessed_bonds": "yes"}, TypeError, "include_guessed_bonds"),
        ({"background": "not-a-color"}, ValueError, "Background"),
    ]:
        with pytest.raises(exc, match=match):
            MolView.from_mdanalysis(universe, **options)
    with pytest.raises(TypeError, match="Universe"):
        MolView.from_mdanalysis("protein")
    updating = universe.select_atoms("around 5 resid 1", updating=True)
    with pytest.raises(ValueError, match="UpdatingAtomGroup"):
        MolView.from_mdanalysis(updating)
    view.close()


def test_frame_slicing_selection_order_and_transformations():
    np = pytest.importorskip("numpy")
    universe, coordinates = _build_synthetic_universe(n_atoms=4, n_frames=8)
    expected = coordinates.copy()

    def translate(ts):
        ts.positions += np.array([1, 2, 3], dtype=np.float32)
        return ts

    universe.trajectory.add_transformations(translate)
    selected = universe.atoms[[3, 1]]
    view = MolView.from_mdanalysis(selected, start=1, stop=8, step=2)
    view.set_representations(
        {"selection": [universe.atoms[[1, 1, 3]], selected[[1]]], "type": "line"}
    )
    assert view._representations["items"][0]["selection"] == [
        {"atom_index": [1, 1, 0]},
        {"atom_index": [1]},
    ]
    assert repr(view) == (
        "MolView(atoms=2, frames=4, frame=0, status='pending', "
        "representations=['line'])"
    )
    view.focus({"within": {"distance": 4, "selection": universe.atoms[[]]}})
    assert view._focus["selections"] == [
        {"within": {"distance": 4.0, "selection": [{"atom_index": []}]}}
    ]
    view.set_measurements({"type": "orientation", "selection": selected})
    assert view._measurements["items"][-1]["selections"] == [[{"atom_index": [0, 1]}]]
    view.set_measurements({"type": "distance", "selection": list(selected)})
    assert view._measurements["items"][-1]["selections"] == [
        [{"atom_index": [0]}],
        [{"atom_index": [1]}],
    ]
    r_view = MolView.from_mdanalysis(universe.residues[:2])
    a_view = MolView.from_mdanalysis(universe.atoms[0])
    assert r_view._source["atom_count"] == 2
    assert a_view._source["atom_count"] == 1
    r_view.close()
    a_view.close()

    other, _ = _build_synthetic_universe(n_atoms=4, n_frames=1)
    updating = universe.select_atoms("around 5 resid 2", updating=True)
    for group, message in [
        (universe.atoms[[0, 1, 2]], "2 selected atoms"),
        (other.atoms[[1]], "another Universe"),
        (updating, "UpdatingAtomGroup"),
    ]:
        with pytest.raises(ValueError, match=message):
            view.set_measurements({"type": "label", "selection": group})
    for call in [
        lambda: view.set_representations({"selection": updating, "type": "line"}),
        lambda: view.set_colors({"selection": [updating], "color": "red"}),
        lambda: view.focus({"within": {"distance": 4, "selection": updating}}),
    ]:
        with pytest.raises(ValueError, match="UpdatingAtomGroup"):
            call()
    for index, original in enumerate([1, 3, 5, 7]):
        frame = _planar_frame(view, index)
        wanted = expected[original, [3, 1], :] + [1, 2, 3]
        np.testing.assert_allclose(frame, wanted.T)
    view.close()

    preloaded = MolView.from_mdanalysis(selected, start=1, stop=5, preload=True)
    shipped = np.frombuffer(preloaded._source["frames_data"], dtype=np.float32)
    wanted = expected[1:5][:, [3, 1], :] + [1, 2, 3]
    np.testing.assert_allclose(shipped.reshape(4, 3, 2), np.moveaxis(wanted, 2, 1))
    preloaded.close()


def test_frame_request_errors_and_stream_payloads(monkeypatch):
    np = pytest.importorskip("numpy")
    universe, _ = _build_synthetic_universe(n_atoms=2, n_frames=3)
    view = MolView.from_mdanalysis(universe)
    sent = []
    view.send = lambda content, buffers=None: sent.append(content)
    request = {"type": "trajectory_frame_request", "request_id": "r", "frame": 0}
    view._handle_trajectory_message(view, "trajectory_frame_request", [])
    view._handle_trajectory_message(view, {**request, "type": "other"}, [])
    preloaded = MolView.from_mdanalysis(universe, preload=True)
    preloaded.send = view.send
    preloaded._handle_trajectory_message(preloaded, request, [])
    assert sent == []
    preloaded.close()

    monkeypatch.setattr(
        view._trajectory_provider,
        "read",
        lambda _f: (_ for _ in ()).throw(RuntimeError("Reader failed")),
    )
    for frame in [3, "0", 0]:
        view._handle_trajectory_message(view, {**request, "frame": frame}, [])
    assert [(reply["type"], reply["frame"]) for reply in sent] == [
        ("trajectory_frame_error", 3),
        ("trajectory_frame_error", "0"),
        ("trajectory_frame_error", 0),
    ]
    assert sent[-1]["error"] == "Reader failed"
    view.close()
    monkeypatch.undo()

    # Transform-backed stream steps through u.trajectory only for requested frames.
    u2, coordinates = _build_synthetic_universe(n_atoms=2, n_frames=7)
    u2.trajectory.add_transformations(lambda ts: ts)
    s_view = MolView.from_mdanalysis(u2, start=1, stop=7, step=2, precision=None)
    reads = []
    reader = type(u2.trajectory)
    original_getitem = reader.__getitem__
    monkeypatch.setattr(
        reader,
        "__getitem__",
        lambda self, f: (reads.append(f), original_getitem(self, f))[1],
    )
    captured = []
    s_view.send = lambda content, buffers=None: captured.append(
        (content, buffers or [])
    )
    for frame in [0, 2, 1, 0]:
        req = {
            "type": "trajectory_frame_request",
            "request_id": f"frame-{frame}",
            "frame": frame,
        }
        s_view._handle_trajectory_message(s_view, req, [])
        content, buffers = captured[-1]
        assert content == {**req, "type": "trajectory_frame", "atom_count": 2}
        np.testing.assert_array_equal(
            np.frombuffer(buffers[0], dtype=np.float32),
            coordinates[1 + frame * 2].T.ravel(),
        )
    assert reads == [1, 5, 3, 1]
    np.testing.assert_array_equal(
        np.frombuffer(captured[1][1][0], dtype=np.float32), coordinates[5].T.ravel()
    )
    s_view.close()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_streamed_frame_encodings_and_served_precision(monkeypatch):
    np = pytest.importorskip("numpy")
    mda = pytest.importorskip("MDAnalysis")
    datafiles = pytest.importorskip("MDAnalysisTests.datafiles")

    universe = mda.Universe(datafiles.GRO, datafiles.XTC)
    view = MolView.from_mdanalysis(universe, stop=3)
    sent = _request_frames(view, [0, 2, 1])
    for (content, payload), frame in zip(sent, [0, 2, 1]):
        assert content["encoding"] == "uint16"
        assert content["scale"] == 0.01
        assert memoryview(payload).nbytes == universe.atoms.n_atoms * 3 * 2
        universe.trajectory[frame]
        np.testing.assert_allclose(
            _decode_frame(content, payload),
            universe.atoms.positions.T,
            rtol=0,
            atol=1e-4,
        )
    view.close()

    dcd_u = mda.Universe(datafiles.PSF, datafiles.DCD)
    dcd_view = MolView.from_mdanalysis(dcd_u, stop=3)
    sent_dcd = _request_frames(dcd_view, [0, 1])
    assert all("encoding" not in content for content, _ in sent_dcd)
    assert dcd_view._trajectory_provider.precision is None
    dcd_u.trajectory[1]
    np.testing.assert_array_equal(_decode_frame(*sent_dcd[1]), dcd_u.atoms.positions.T)
    dcd_view.close()

    forced = MolView.from_mdanalysis(dcd_u, stop=3, precision=0.01)
    content, payload = _request_frames(forced, [1])[0]
    assert content["encoding"] == "uint16"
    error = np.abs(_decode_frame(content, payload) - dcd_u.atoms.positions.T)
    assert 0 < error.max() <= 0.005 + 1e-6
    forced.close()

    fine = MolView.from_mdanalysis(dcd_u, stop=3, precision=1e-4)
    content, payload = _request_frames(fine, [1])[0]
    assert "encoding" not in content
    fine.close()

    baseline = set(_sources._streams)
    served_view = MolView.from_mdanalysis(universe, start=1, stop=6, step=2)
    assert served_view._source["frames_url"].endswith("/frames")
    assert len(set(_sources._streams) - baseline) == 1
    universe.trajectory[3]
    expected = universe.atoms.positions.T.copy()
    served = np.frombuffer(
        served_view._read_served_frame("1"), dtype=np.float32
    ).reshape(3, -1)
    np.testing.assert_allclose(served, expected, rtol=0, atol=1e-4)
    for bad, exc in [
        ("3", IndexError),
        ("-1", IndexError),
        ("01", IndexError),
        ("x", ValueError),
    ]:
        with pytest.raises(exc):
            served_view._read_served_frame(bad)
    served_view.close()
    assert set(_sources._streams) == baseline

    quantized = MolView.from_mdanalysis(dcd_u, stop=2, precision=0.05)
    dcd_u.trajectory[1]
    snapped = np.frombuffer(
        quantized._read_served_frame("1"), dtype=np.float32
    ).reshape(3, -1)
    err = np.abs(snapped - dcd_u.atoms.positions.T)
    assert 0 < err.max() <= 0.025 + 1e-6
    quantized.close()

    class TransientStream:
        def read(self, _frame):
            return memoryview(b"")

    def make_unclosed():
        owner = TransientStream()
        _sources.serve_frames(owner.read)
        assert len(set(_sources._streams) - baseline) == 1

    make_unclosed()
    gc.collect()
    assert set(_sources._streams) == baseline

    monkeypatch.setattr(
        _sources,
        "serve_frames",
        lambda _reader: (_ for _ in ()).throw(PermissionError("blocked")),
    )
    fallback = MolView.from_mdanalysis(dcd_u, stop=2)
    assert fallback._source["frames_url"] is None
    fallback.close()


def test_quantize_frame_edge_cases():
    np = pytest.importorskip("numpy")
    frame = np.array(
        [[-12.34, 0.0, 643.01], [1.25, 2.5, 3.75], [-0.01, 0.0, 0.01]], np.float32
    )
    origin, steps = quantize_frame(frame, 0.01, exact=True)
    assert origin == [-1234, 125, -1]
    np.testing.assert_allclose(
        _decode_frame({"encoding": "uint16", "origin": origin, "scale": 0.01}, steps),
        frame,
        rtol=0,
        atol=1e-4,
    )
    frame[0, 1] = 1.0
    frame[0, 2] = 643.02
    assert quantize_frame(frame, 0.01, exact=False) is None
    frame[0, 2] = 0.123
    assert quantize_frame(frame, 0.01, exact=True) is None
    assert quantize_frame(frame, 0.01, exact=False) is not None
    for value in [np.nan, np.inf, -np.inf]:
        frame[1, 0] = value
        assert quantize_frame(frame, 0.01, exact=False) is None


@pytest.mark.parametrize(
    "start, stop, step, preload",
    [
        (None, None, -1, True),
        (1, -1, 2, True),
        (6, -99, -2, False),
    ],
)
def test_frame_selection_matches_python_slicing(start, stop, step, preload):
    np = pytest.importorskip("numpy")
    universe, coordinates = _build_synthetic_universe(n_atoms=3, n_frames=8)
    selected = universe.atoms[[2, 0]]
    expected = np.moveaxis(coordinates[start:stop:step][:, [2, 0], :], 2, 1)
    view = MolView.from_mdanalysis(
        selected, start=start, stop=stop, step=step, preload=preload
    )
    frame_ids = range(8)[start:stop:step]
    assert view.frame_indices == frame_ids
    assert view.frame_count == len(frame_ids)
    if view._source["frames_data"]:
        actual = np.frombuffer(view._source["frames_data"], dtype=np.float32).reshape(
            expected.shape
        )
    else:
        actual = np.stack([_planar_frame(view, i) for i in range(len(expected))])
    np.testing.assert_array_equal(actual, expected)
    view.close()


@pytest.mark.parametrize("start, stop, step", [(1, 8, 2), (6, None, -2)])
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_dcd_preloads_match_reader_coordinates(start, stop, step):
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    datafiles = pytest.importorskip("MDAnalysisTests.datafiles")

    universe = mda.Universe(datafiles.PSF, datafiles.DCD)
    selected = universe.atoms
    expected = np.moveaxis(
        np.stack(
            [selected.positions.copy() for _ in universe.trajectory[start:stop:step]]
        ),
        2,
        1,
    )
    view = MolView.from_mdanalysis(
        selected, start=start, stop=stop, step=step, preload=True
    )
    actual = np.frombuffer(view._source["frames_data"], dtype=np.float32)
    np.testing.assert_array_equal(actual.reshape(expected.shape), expected)
    view.close()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_reader_isolation_concurrent_analysis_and_transformation_fallback(monkeypatch):
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    trans = pytest.importorskip("MDAnalysis.transformations")
    datafiles = pytest.importorskip("MDAnalysisTests.datafiles")

    # Tier 1: MemoryReader streams via ArrayFrames without moving u.trajectory.
    mem_u, mem_coords = _build_synthetic_universe(n_atoms=4, n_frames=6)
    mem_u.trajectory[2]
    mem_view = MolView.from_mdanalysis(mem_u.atoms[[3, 1]], start=1, step=2)
    assert mem_u.trajectory.frame == 2
    assert mem_view._source["frames_url"] is not None
    served = np.frombuffer(mem_view._read_served_frame("2"), dtype=np.float32).reshape(
        3, 2
    )
    np.testing.assert_array_equal(served, mem_coords[5, [3, 1]].T)
    assert mem_u.trajectory.frame == 2
    mem_view.close()

    # Tier 2: File-backed DCD streams keep u.trajectory stationary and race-free.
    u = mda.Universe(datafiles.PSF, datafiles.DCD)
    reference_u = mda.Universe(datafiles.PSF, datafiles.DCD)
    expected_rgyr = [
        float(reference_u.atoms.radius_of_gyration()) for _ in reference_u.trajectory
    ]
    expected_frames = {
        frame: reference_u.trajectory[frame].positions.T.astype(np.float32)
        for frame in (0, 1, 5, 10, 25, 50, 75, 97)
    }

    u.trajectory[4]
    u.atoms.positions += 500.0
    edited_pos_at_4 = u.atoms.positions.copy()
    forward_preloaded = MolView.from_mdanalysis(
        u, start=0, stop=20, step=2, preload=True
    )
    preloaded = MolView.from_mdanalysis(u, start=8, stop=2, step=-2, preload=True)
    view_a = MolView.from_mdanalysis(u, start=0, stop=98)
    view_b = MolView.from_mdanalysis(u.atoms[:200], start=10, stop=90)
    assert u.trajectory.frame == 4
    np.testing.assert_array_equal(u.atoms.positions, edited_pos_at_4)
    ts_after = next(u.trajectory)
    assert ts_after.frame == 5
    np.testing.assert_allclose(ts_after.positions.T, expected_frames[5])
    forward_preloaded.close()

    def stream_worker(view, subset_size):
        for frame in (0, 10, 25, 50, 75, 97) * 4:
            local = min(frame, view.frame_count - 1)
            orig = view.frame_indices[local]
            if orig not in expected_frames:
                continue
            raw = view._read_served_frame(str(local))
            arr = np.frombuffer(raw, dtype=np.float32).reshape(3, subset_size)
            np.testing.assert_allclose(arr, expected_frames[orig][:, :subset_size])

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(stream_worker, view_a, u.atoms.n_atoms)
        fut_b = pool.submit(stream_worker, view_b, 200)
        actual_rgyr = [float(u.atoms.radius_of_gyration()) for _ in u.trajectory]
        fut_a.result()
        fut_b.result()

    np.testing.assert_allclose(actual_rgyr, expected_rgyr)
    preloaded.close()
    view_a.close()
    view_b.close()

    # Tier 3a: Pre-existing transformations skip loopback HTTP and preserve u.trajectory.frame.
    wrapped_u = mda.Universe(datafiles.GRO, datafiles.XTC)
    wrapped_u.trajectory.add_transformations(trans.wrap(wrapped_u.atoms))
    wrapped_ref = mda.Universe(datafiles.GRO, datafiles.XTC)
    wrapped_ref.trajectory.add_transformations(trans.wrap(wrapped_ref.atoms))
    wrapped_u.trajectory[3]
    wrapped_preload = MolView.from_mdanalysis(wrapped_u, start=1, stop=5, preload=True)
    assert wrapped_u.trajectory.frame == 3
    wrapped_view = MolView.from_mdanalysis(wrapped_u, stop=6)
    assert wrapped_u.trajectory.frame == 3
    assert wrapped_view._source["frames_url"] is None
    replies = _request_frames(wrapped_view, [5])
    np.testing.assert_allclose(
        _decode_frame(*replies[0]),
        wrapped_ref.trajectory[5].positions.T,
        rtol=0,
        atol=1e-2,
    )
    wrapped_preload.close()
    wrapped_view.close()

    # Tier 3b: Late transformations release loopback HTTP and fall back to widget messages.
    late_u = mda.Universe(datafiles.PSF, datafiles.DCD)
    late_view = MolView.from_mdanalysis(late_u, stop=4, precision=None)
    late_url = late_view._source["frames_url"]
    assert late_url is not None
    assert late_view._read_served_frame("1") is not None
    late_u.trajectory.add_transformations(
        trans.translate(np.array([5.0, -3.0, 2.0], dtype=np.float32))
    )
    assert late_view._read_served_frame("1") is None
    assert _sources._token(late_url) not in _sources._streams
    shifted_reply = _request_frames(late_view, [1])[0]
    np.testing.assert_allclose(
        _decode_frame(*shifted_reply),
        expected_frames[1] + np.array([[5.0], [-3.0], [2.0]], dtype=np.float32),
        atol=1e-5,
    )
    late_view.close()

    # Tier 3c: Readers without `.copy()` fall back to widget messages and restore cursor.
    nocopy_u, nocopy_coords = _build_synthetic_universe(n_atoms=2, n_frames=5)
    monkeypatch.setattr(nocopy_u.trajectory, "get_array", None)
    monkeypatch.setattr(
        type(nocopy_u.trajectory),
        "copy",
        lambda _self: (_ for _ in ()).throw(NotImplementedError("no copy")),
    )
    nocopy_u.trajectory[3]
    nocopy_preload = MolView.from_mdanalysis(
        nocopy_u, start=4, stop=0, step=-2, preload=True
    )
    assert nocopy_u.trajectory.frame == 3
    nocopy_view = MolView.from_mdanalysis(nocopy_u, precision=None)
    assert nocopy_u.trajectory.frame == 3
    assert nocopy_view._source["frames_url"] is None
    reply = _request_frames(nocopy_view, [2])[0]
    np.testing.assert_array_equal(_decode_frame(*reply), nocopy_coords[2].T)
    nocopy_preload.close()
    nocopy_view.close()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_close_and_transformation_races():
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    trans = pytest.importorskip("MDAnalysis.transformations")
    datafiles = pytest.importorskip("MDAnalysisTests.datafiles")

    closed_u = mda.Universe(datafiles.PSF, datafiles.DCD)
    closed_u.trajectory[4]
    closed_view = MolView.from_mdanalysis(closed_u)
    source_obj = closed_view._trajectory_provider._source
    closed_view.close()
    assert closed_view._read_served_frame("1") is None
    sent = []
    closed_view.send = lambda content, buffers=None: sent.append(content)
    closed_view._handle_trajectory_message(
        closed_view,
        {"type": "trajectory_frame_request", "request_id": "late", "frame": 20},
        [],
    )
    assert sent == []
    assert closed_u.trajectory.frame == 4
    with pytest.raises(RuntimeError, match="closed"):
        closed_view._read_trajectory_frame(0)
    with pytest.raises(RuntimeError, match="closed"):
        source_obj.read_positions(0)

    swap_u = mda.Universe(datafiles.PSF, datafiles.DCD)
    expected_f10 = swap_u.trajectory[10].positions.T.astype(np.float32).copy()
    isolated_view = MolView.from_mdanalysis(swap_u)
    short_coords = np.zeros((2, swap_u.atoms.n_atoms, 3), dtype=np.float32)
    swap_u.load_new(short_coords, format=mda.coordinates.memory.MemoryReader)
    swap_u.trajectory.add_transformations(trans.translate([9.0, 9.0, 9.0]))
    served_f10 = np.frombuffer(
        isolated_view._read_served_frame("10"), dtype=np.float32
    ).reshape(3, -1)
    np.testing.assert_allclose(served_f10, expected_f10)
    isolated_view.close()

    replaced_tr = MolView.from_mdanalysis(swap_u)
    swap_u.load_new(short_coords, format=mda.coordinates.memory.MemoryReader)
    replies = []
    replaced_tr.send = lambda content, buffers=None: replies.append(content)
    replaced_tr._handle_trajectory_message(
        replaced_tr,
        {"type": "trajectory_frame_request", "request_id": "swap", "frame": 0},
        [],
    )
    assert replies[0]["type"] == "trajectory_frame_error"
    assert "replaced" in replies[0]["error"]
    replaced_tr.close()

    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        xtc_u = mda.Universe(datafiles.GRO, datafiles.XTC)
        for _ in range(10):
            view = MolView.from_mdanalysis(xtc_u)
            started = threading.Event()
            stop = False

            def close_worker():
                started.set()
                while not stop:
                    if view._read_served_frame("2") is None:
                        break

            thread = threading.Thread(target=close_worker)
            thread.start()
            started.wait()
            view.close()
            stop = True
            thread.join()

        assert len(mda.Universe(datafiles.GRO, datafiles.XTC).trajectory) == 10
    finally:
        sys.setswitchinterval(old_interval)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_diverse_topologies_bfactors_and_packer_validation():
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    df = pytest.importorskip("MDAnalysisTests.datafiles")

    gro_u = mda.Universe(df.GRO, df.XTC)
    gro_view = MolView.from_mdanalysis(gro_u)
    gro_top = unpack_topology(gro_view._source["model"]["data"])
    assert gro_top["atom_count"] == 47681
    assert len(set(gro_top["residue_indices"].tolist())) == 11302
    assert "DUMMY" not in set(gro_top["elements"])
    mw_idx = int(np.where(gro_u.atoms.names == "MW")[0][0])
    assert gro_top["elements"][mw_idx] == "X"
    gro_view.close()

    tpr_u = mda.Universe(df.TPR, df.XTC)
    tpr_view = MolView.from_mdanalysis(tpr_u)
    tpr_top = unpack_topology(tpr_view._source["model"]["data"])
    assert tpr_top["atom_count"] == 47681
    assert len(tpr_top["bonds"]) == 25533
    tpr_view.close()

    for path, expected_atoms, expected_res, expected_bonds in [
        (df.PSF_inscode, 571, 35, 574),
        (df.PRMcs, 255, 11, 264),
        (df.DMS_DOMAINS, 3341, 214, 3365),
        (df.LAMMPSdata, 18364, 25, 18336),
        (df.Martini_membrane_gro, 5040, 450, 0),
        (df.mol2_ligand, 297, 17, 297),
        (df.mol2_zinc, 45, 1, 47),
        (df.PQR_icodes, 5313, 474, 0),
    ]:
        u = mda.Universe(path)
        coords = np.zeros((1, u.atoms.n_atoms, 3), dtype=np.float32)
        u.load_new(coords, format=mda.coordinates.memory.MemoryReader)
        view = MolView.from_mdanalysis(u)
        top = unpack_topology(view._source["model"]["data"])
        assert top["atom_count"] == expected_atoms
        assert len(set(top["residue_indices"].tolist())) == expected_res
        assert len(top["bonds"]) == expected_bonds
        view.close()

    # Large AtomGroups, extreme residue IDs, custom b_factors, preload weakref GC, and duplicate AtomGroups.
    edge, _ = _build_synthetic_universe(n_atoms=2, n_frames=1)
    edge.residues.resids = [-100_000, 250_000]
    edge_view = MolView.from_mdanalysis(edge)
    assert unpack_topology(edge_view._source["model"]["data"])["seq_ids"].tolist() == [
        -100_000,
        250_000,
    ]
    edge_view.close()

    u_bfac, _ = _build_synthetic_universe(n_atoms=4, n_frames=3)
    custom_bfac = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float64)
    bfac_view = MolView.from_mdanalysis(
        u_bfac, preload=True, b_factors=custom_bfac, background="#112233"
    )
    assert isinstance(bfac_view, MolView)
    assert bfac_view._background == 0x112233
    assert np.allclose(
        unpack_topology(bfac_view._source["model"]["data"])["b_factors"], custom_bfac
    )
    u_ref = weakref.ref(u_bfac)
    del u_bfac
    gc.collect()
    assert u_ref() is None
    bfac_view.close()

    u2, _ = _build_synthetic_universe(n_atoms=3, n_frames=2)
    for bad_bfac, exc in [
        ([1.0, 2.0], ValueError),
        ([1.0, float("nan"), 2.0], ValueError),
        ([True, False, True], TypeError),
        ("123", TypeError),
    ]:
        with pytest.raises(exc):
            MolView.from_mdanalysis(u2, b_factors=bad_bfac)

    with pytest.warns(UserWarning):
        no_coords = mda.Universe(df.PSF)
    with pytest.raises(ValueError, match="no trajectory"):
        MolView.from_mdanalysis(no_coords)
    with pytest.raises(ValueError, match="no atoms"):
        MolView.from_mdanalysis(gro_u.atoms[[]], stop=1)

    byte_orders = encode_bond_orders(np.array([b"ar", b"2", b"1"], dtype="S2"))
    assert byte_orders is not None and byte_orders.tolist() == [15, 2, 1]
    assert encode_bond_orders(np.array([None, None], dtype=object)) is None

    cleaned_top = unpack_topology(
        pack_topology(
            atom_count=2,
            atom_names=["\x00 ", "CA"],
            record_types=["atom", "hetatm"],
            occupancies=[float("nan"), 0.75],
            b_factors=[float("inf"), 12.5],
            formal_charges=[float("nan"), -1.0],
            bonds=[(0, 0), (0, 1), (1, 0)],
            bond_orders=[1, 2, 2],
        )["data"]
    )
    assert cleaned_top["atom_names"] == ["X", "CA"]
    assert cleaned_top["record_types"] == ["ATOM", "HETATM"]
    assert np.allclose(cleaned_top["occupancies"], [1.0, 0.75])
    assert np.allclose(cleaned_top["b_factors"], [0.0, 12.5])
    assert cleaned_top["formal_charges"].tolist() == [0, -1]
    assert [tuple(row) for row in cleaned_top["bonds"].tolist()] == [(0, 1)]
    assert cleaned_top["bond_orders"].tolist() == [2]

    for kwargs, match in [
        ({"atom_count": 0}, "atom_count"),
        ({"atom_count": 2, "bonds": [(0, 2)]}, "Bond atom indices"),
        ({"atom_count": 2, "bonds": [], "bond_orders": [1]}, "bond_orders"),
        ({"atom_count": 2, "seq_ids": [10**12, 10**12]}, "int32"),
        ({"atom_count": 1, "record_types": ["TER"]}, "record_types"),
        ({"atom_count": 2, "bonds": [(0, 1)], "bond_orders": [99]}, "bond_orders"),
    ]:
        with pytest.raises(ValueError, match=match):
            pack_topology(**kwargs)
    with pytest.raises(ValueError, match="truncated"):
        unpack_topology(b"AMTP")

    obj_u, _ = _build_synthetic_universe(n_atoms=3, n_frames=2)
    obj_u.atoms.elements = np.array(["C", None, "O"], dtype=object)
    obj_u.atoms.chainIDs = np.array(["B", None, "B"], dtype=object)
    obj_u.atoms.altLocs = np.array(["", None, "A"], dtype=object)
    obj_u.atoms.tempfactors = np.array([float("nan"), 5.0, float("inf")])
    obj_u.add_bonds([(0, 1), (1, 2)])
    dup_group = obj_u.atoms[[0, 1]] + obj_u.atoms[[1, 2]]
    dup_view = MolView.from_mdanalysis(dup_group, preload=True)
    dup_top = unpack_topology(dup_view._source["model"]["data"])
    assert "NO" not in set(dup_top["elements"])
    assert "None" not in set(dup_top["chain_ids"])
    assert dup_top["alt_ids"] == ["", "", "", "A"]
    assert np.allclose(dup_top["b_factors"], [0.0, 5.0, 5.0, 0.0])
    assert dup_view._library_atoms(obj_u.atoms[[1]]) == [1, 2]
    dup_view.close()


def _amtp_header(data: bytes) -> dict:
    magic, version, header_len = _HEADER.unpack_from(data, 0)
    assert magic == b"AMTP" and version == 1
    return json.loads(data[_HEADER.size : _HEADER.size + header_len].decode("utf-8"))


def test_pack_topology_unl_optional_residx_scalar_charge_and_bond_order_merge():
    default_bytes = pack_topology(atom_count=3)["data"]
    default_header = _amtp_header(default_bytes)
    assert default_header["strings"]["comp_ids"] == ["UNL"]
    assert "residue_index" not in default_header["columns"]
    assert "residue_index" not in default_header["scalars"]
    assert unpack_topology(default_bytes)["comp_ids"] == ["UNL", "UNL", "UNL"]

    int_chg_header = _amtp_header(
        pack_topology(atom_count=3, formal_charges=[2, 2, 2])["data"]
    )
    assert int_chg_header["scalars"]["formal_charge"] == 2
    assert "formal_charge" not in int_chg_header["columns"]

    flt_chg_header = _amtp_header(
        pack_topology(atom_count=2, formal_charges=[-1.0, -1.0])["data"]
    )
    assert flt_chg_header["scalars"]["formal_charge"] == -1
    assert "formal_charge" not in flt_chg_header["columns"]

    merged_double = unpack_topology(
        pack_topology(atom_count=3, bonds=[(0, 1), (1, 0)], bond_orders=[1, 2])["data"]
    )
    assert merged_double["bonds"].tolist() == [[0, 1]]
    assert merged_double["bond_orders"].tolist() == [2]

    merged_aromatic = unpack_topology(
        pack_topology(atom_count=3, bonds=[(0, 1), (1, 0)], bond_orders=[1, 15])["data"]
    )
    assert merged_aromatic["bonds"].tolist() == [[0, 1]]
    assert merged_aromatic["bond_orders"].tolist() == [15]

    merged_aromatic_beats_triple = unpack_topology(
        pack_topology(
            atom_count=3,
            bonds=[(0, 1), (1, 0), (0, 1)],
            bond_orders=[2, 15, 3],
        )["data"]
    )
    assert merged_aromatic_beats_triple["bonds"].tolist() == [[0, 1]]
    assert merged_aromatic_beats_triple["bond_orders"].tolist() == [15]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_mdanalysis_mol2_nonbonds_element_inference_lammps_and_partial_bonds(tmp_path):
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    df = pytest.importorskip("MDAnalysisTests.datafiles")
    from MDAnalysis.coordinates.memory import MemoryReader

    # 1. MOL2 "nc" and "du" non-bonds are filtered out while real bonds & orders survive.
    mol2_path = tmp_path / "nonbonds.mol2"
    mol2_path.write_text(
        "@<TRIPOS>MOLECULE\n"
        "test\n"
        " 5 5 1 0 0\n"
        "SMALL\n"
        "USER_CHARGES\n\n"
        "@<TRIPOS>ATOM\n"
        " 1 C1 0.0 0.0 0.0 C.3 1 LIG 0.0\n"
        " 2 C2 1.5 0.0 0.0 C.2 1 LIG 0.0\n"
        " 3 O1 2.7 0.0 0.0 O.2 1 LIG 0.0\n"
        " 4 N1 4.0 0.0 0.0 N.ar 1 LIG 0.0\n"
        " 5 C3 5.3 0.0 0.0 C.ar 1 LIG 0.0\n"
        "@<TRIPOS>BOND\n"
        " 1 1 2 1\n"
        " 2 2 3 2\n"
        " 3 3 4 ar\n"
        " 4 4 5 nc\n"
        " 5 1 5 du\n",
        encoding="utf-8",
    )
    u_mol2 = mda.Universe(str(mol2_path))
    v_mol2 = MolView.from_mdanalysis(u_mol2, preload=True)
    try:
        top_mol2 = unpack_topology(v_mol2._source["model"]["data"])
        assert top_mol2["bonds"].tolist() == [[0, 1], [1, 2], [2, 3]]
        assert top_mol2["bond_orders"].tolist() == [1, 2, 15]
    finally:
        v_mol2.close()

    # 2. EPW zero-mass virtual site stays "X" (not "P"), with and without an elements column.
    u_opc = mda.Universe.empty(
        4, n_residues=1, atom_resindex=np.zeros(4, dtype=int), trajectory=True
    )
    u_opc.add_TopologyAttr("names", ["O", "H1", "H2", "EPW"])
    u_opc.add_TopologyAttr("resnames", ["OPC"])
    u_opc.add_TopologyAttr("masses", [15.9994, 1.008, 1.008, 0.0])
    u_opc.load_new(np.zeros((1, 4, 3), dtype=np.float32), format=MemoryReader)
    v_opc = MolView.from_mdanalysis(u_opc, preload=True)
    try:
        assert unpack_topology(v_opc._source["model"]["data"])["elements"] == [
            "O",
            "H",
            "H",
            "X",
        ]
    finally:
        v_opc.close()

    u_opc.add_TopologyAttr("elements", ["O", "H", "H", ""])
    v_opc_blank = MolView.from_mdanalysis(u_opc, preload=True)
    try:
        assert unpack_topology(v_opc_blank._source["model"]["data"])["elements"] == [
            "O",
            "H",
            "H",
            "X",
        ]
    finally:
        v_opc_blank.close()

    # 3. Context-aware element inference without an elements column: HEM.NA, NAD.N9A, CA/MN ions, MSE.SE, ALA.CA.
    u_ctx = mda.Universe.empty(
        6, n_residues=6, atom_resindex=np.arange(6, dtype=int), trajectory=True
    )
    u_ctx.add_TopologyAttr("resnames", ["HEM", "NAD", "CA", "MN", "MSE", "ALA"])
    u_ctx.add_TopologyAttr("names", ["NA", "N9A", "CA", "MN", "SE", "CA"])
    u_ctx.load_new(np.zeros((1, 6, 3), dtype=np.float32), format=MemoryReader)
    v_ctx = MolView.from_mdanalysis(u_ctx, preload=True)
    try:
        assert unpack_topology(v_ctx._source["model"]["data"])["elements"] == [
            "N",
            "N",
            "CA",
            "MN",
            "SE",
            "C",
        ]
    finally:
        v_ctx.close()

    # 4. LAMMPS mass-based element inference (synthetic no-names universe + real LAMMPSdata2).
    u_mass = mda.Universe.empty(
        5, n_residues=1, atom_resindex=np.zeros(5, dtype=int), trajectory=True
    )
    u_mass.add_TopologyAttr("masses", [12.011, 15.999, 1.008, 22.990, 0.0])
    u_mass.load_new(np.zeros((1, 5, 3), dtype=np.float32), format=MemoryReader)
    v_mass = MolView.from_mdanalysis(u_mass, preload=True)
    try:
        assert unpack_topology(v_mass._source["model"]["data"])["elements"] == [
            "C",
            "O",
            "H",
            "NA",
            "X",
        ]
    finally:
        v_mass.close()

    u_lmp = mda.Universe(df.LAMMPSdata2, format="DATA")
    u_lmp.load_new(
        np.zeros((1, u_lmp.atoms.n_atoms, 3), dtype=np.float32), format=MemoryReader
    )
    v_lmp = MolView.from_mdanalysis(u_lmp, preload=True)
    try:
        lmp_elems = set(unpack_topology(v_lmp._source["model"]["data"])["elements"])
        assert {"C", "H", "N", "O"}.issubset(lmp_elems)
        assert "" not in lmp_elems
    finally:
        v_lmp.close()

    # 5. Partial bonds emit bonds_complete=False; complete bonds omit bonds_complete.
    u_part = mda.Universe.empty(
        5,
        n_residues=2,
        atom_resindex=np.array([0, 0, 0, 1, 1], dtype=int),
        trajectory=True,
    )
    u_part.add_TopologyAttr("names", ["N", "CA", "C", "C1", "O1"])
    u_part.add_TopologyAttr("resnames", ["ALA", "LIG"])
    u_part.add_TopologyAttr("elements", ["N", "C", "C", "C", "O"])
    u_part.add_bonds([(0, 1), (1, 2)])
    u_part.load_new(np.zeros((1, 5, 3), dtype=np.float32), format=MemoryReader)
    v_part = MolView.from_mdanalysis(u_part, preload=True)
    try:
        part_header = _amtp_header(v_part._source["model"]["data"])
        assert part_header["bond_count"] == 2
        assert part_header["bonds_complete"] is False
    finally:
        v_part.close()

    u_part.add_bonds([(3, 4)])
    v_full = MolView.from_mdanalysis(u_part, preload=True)
    try:
        full_header = _amtp_header(v_full._source["model"]["data"])
        assert full_header["bond_count"] == 3
        assert "bonds_complete" not in full_header
    finally:
        v_full.close()


def test_amber_gaff_types_mass_crosscheck_and_sybyl_types():
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    from MDAnalysis.coordinates.memory import MemoryReader

    def build_typed_universe(names, types, masses=None, resname="LIG"):
        n = len(types)
        u = mda.Universe.empty(
            n, n_residues=1, atom_resindex=np.zeros(n, dtype=int), trajectory=True
        )
        if names is not None:
            u.add_TopologyAttr("names", names)
        u.add_TopologyAttr("types", types)
        u.add_TopologyAttr("resnames", [resname])
        if masses is not None:
            u.add_TopologyAttr("masses", masses)
        u.load_new(np.zeros((1, n, 3), dtype=np.float32), format=MemoryReader)
        return u

    bogus_elements = {"NB", "CR", "NA", "CN", "CA", "CD", "OS", "HO", "HS"}

    # Dotless AMBER/GAFF atom types with real organic masses must never resolve to
    # heavy/rare-earth element homonyms (Nb/Cr/Na/Cn/Ca/Cd/Os/Ho/Hs).
    amber_gaff_types = ["NB", "CR", "NA", "CN", "ca", "cd", "os", "ho", "hs"]
    amber_gaff_masses = [
        14.007,
        12.011,
        14.007,
        12.011,
        12.011,
        12.011,
        15.999,
        1.008,
        1.008,
    ]
    amber_gaff_names = ["N1", "C1", "N2", "C2", "C3", "C4", "O1", "H1", "H2"]
    expected_organic = ["N", "C", "N", "C", "C", "C", "O", "H", "H"]

    for names in (amber_gaff_names, None):
        u_all = build_typed_universe(names, amber_gaff_types, amber_gaff_masses)
        v_all = MolView.from_mdanalysis(u_all, preload=True)
        try:
            elems = unpack_topology(v_all._source["model"]["data"])["elements"]
            assert elems == expected_organic
            assert set(elems).isdisjoint(bogus_elements)
        finally:
            v_all.close()

    # Uppercase-only dotless AMBER types in a non-polymer ligand are caught by the mass check.
    u_upper = build_typed_universe(
        ["N1", "C1", "N2", "C2"],
        ["NB", "CR", "NA", "CN"],
        [14.007, 12.011, 14.007, 12.011],
    )
    v_upper = MolView.from_mdanalysis(u_upper, preload=True)
    try:
        elems = unpack_topology(v_upper._source["model"]["data"])["elements"]
        assert elems == ["N", "C", "N", "C"]
        assert set(elems).isdisjoint(bogus_elements)
    finally:
        v_upper.close()

    # Uniform single-type AMBER universe hits the scalar-encoded mass cross-check branch.
    u_scalar = build_typed_universe(["N1", "N2"], ["NB", "NB"], [14.007, 14.007])
    v_scalar = MolView.from_mdanalysis(u_scalar, preload=True)
    try:
        assert unpack_topology(v_scalar._source["model"]["data"])["elements"] == [
            "N",
            "N",
        ]
    finally:
        v_scalar.close()

    # Lowercase 2-letter GAFF types are rejected both with organic masses and without masses.
    for masses in ([12.011, 12.011, 15.999, 1.008, 1.008], None):
        u_gaff = build_typed_universe(
            ["C1", "C2", "O1", "H1", "H2"],
            ["ca", "cd", "os", "ho", "hs"],
            masses,
        )
        v_gaff = MolView.from_mdanalysis(u_gaff, preload=True)
        try:
            elems = unpack_topology(v_gaff._source["model"]["data"])["elements"]
            assert elems == ["C", "C", "O", "H", "H"]
            assert set(elems).isdisjoint(bogus_elements)
        finally:
            v_gaff.close()

    # Genuine SYBYL/MOL2 types (both dotted and dotless with matching masses) resolve accurately.
    u_sybyl = build_typed_universe(
        ["M1", "X1", "X2"],
        ["FE", "P.3", "O.co2"],
        [55.845, 30.974, 15.999],
    )
    v_sybyl = MolView.from_mdanalysis(u_sybyl, preload=True)
    try:
        assert unpack_topology(v_sybyl._source["model"]["data"])["elements"] == [
            "FE",
            "P",
            "O",
        ]
    finally:
        v_sybyl.close()

    u_sybyl_bare = build_typed_universe(["M1", "M2"], ["FE", "ZN"], [55.845, 65.38])
    v_sybyl_bare = MolView.from_mdanalysis(u_sybyl_bare, preload=True)
    try:
        assert unpack_topology(v_sybyl_bare._source["model"]["data"])["elements"] == [
            "FE",
            "ZN",
        ]
    finally:
        v_sybyl_bare.close()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_dcd_timeseries_does_not_desync_isolated_reader_cursor(monkeypatch):
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    df = pytest.importorskip("MDAnalysisTests.datafiles")

    u = mda.Universe(df.PSF, df.DCD)
    expected = {frame: u.trajectory[frame].positions.copy() for frame in range(6)}
    u.trajectory[0]

    view = MolView.from_mdanalysis(u)
    try:
        source = view._trajectory_provider._source
        # Prime `_last_isolated_frame = 2` so any cursor desync after `timeseries()`
        # would cause `read_positions(3)` to erroneously `next(reader)` into frame 5.
        np.testing.assert_array_equal(source.read_positions(2), expected[2])
        assert type(source._reader).__name__ == "DCDReader"

        timeseries_calls = 0
        orig_timeseries = source._reader.timeseries

        def spy_timeseries(*args, **kwargs):
            nonlocal timeseries_calls
            timeseries_calls += 1
            return orig_timeseries(*args, **kwargs)

        monkeypatch.setattr(source._reader, "timeseries", spy_timeseries)

        batch = source.read_frames(range(0, 5, 2))
        assert timeseries_calls == 1
        assert source._last_isolated_frame is None
        np.testing.assert_array_equal(
            batch, np.stack([expected[0], expected[2], expected[4]])
        )

        # Sequential reads after `timeseries()` must match exact frame coordinates.
        np.testing.assert_array_equal(source.read_positions(3), expected[3])
        np.testing.assert_array_equal(source.read_positions(1), expected[1])
        np.testing.assert_array_equal(source.read_positions(2), expected[2])
        assert u.trajectory.frame == 0
    finally:
        view.close()


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_isolated_reader_propagates_mutated_convert_units_units_and_scale_factors():
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    df = pytest.importorskip("MDAnalysisTests.datafiles")

    # 1. Post-init `convert_units = False` on XTC propagates to isolated reader.
    u_xtc = mda.Universe(df.GRO, df.XTC)
    u_xtc.trajectory.convert_units = False
    expected_xtc = [u_xtc.trajectory[f].positions.T.copy() for f in (0, 2)]
    u_xtc.trajectory[0]
    v_xtc = MolView.from_mdanalysis(u_xtc, stop=3, precision=None)
    try:
        for idx, f in enumerate((0, 2)):
            served = np.frombuffer(
                v_xtc._read_served_frame(str(f)), dtype=np.float32
            ).reshape(3, -1)
            np.testing.assert_allclose(served, expected_xtc[idx], rtol=0, atol=1e-5)
    finally:
        v_xtc.close()

    # 2. Post-init mutated `units` dict on DCD propagates to both streamed and preloaded views.
    u_dcd = mda.Universe(df.PSF, df.DCD)
    u_dcd.trajectory.units = {"time": "AKMA", "length": "nm"}
    expected_dcd = np.stack([u_dcd.trajectory[f].positions.T.copy() for f in range(3)])
    u_dcd.trajectory[0]
    v_dcd_stream = MolView.from_mdanalysis(u_dcd, stop=3, precision=None)
    try:
        for f in range(3):
            served = np.frombuffer(
                v_dcd_stream._read_served_frame(str(f)), dtype=np.float32
            ).reshape(3, -1)
            np.testing.assert_allclose(served, expected_dcd[f], rtol=0, atol=1e-4)
    finally:
        v_dcd_stream.close()

    v_dcd_pre = MolView.from_mdanalysis(u_dcd, stop=3, preload=True)
    try:
        pre_block = np.frombuffer(
            v_dcd_pre._source["frames_data"], dtype=np.float32
        ).reshape(3, 3, -1)
        np.testing.assert_allclose(pre_block, expected_dcd, rtol=0, atol=1e-4)
    finally:
        v_dcd_pre.close()

    # 3. Post-init mutated `scale_factors['coordinates'] = 2.0` on NCDF propagates to isolated reader.
    u_nc = mda.Universe(df.PRMncdf, df.NCDF)
    u_nc.trajectory.scale_factors["coordinates"] = 2.0
    expected_nc = [u_nc.trajectory[f].positions.T.copy() for f in (0, 1)]
    u_nc.trajectory[0]
    v_nc = MolView.from_mdanalysis(u_nc, stop=2, precision=None)
    try:
        for f in (0, 1):
            served = np.frombuffer(
                v_nc._read_served_frame(str(f)), dtype=np.float32
            ).reshape(3, -1)
            np.testing.assert_allclose(served, expected_nc[f], rtol=0, atol=1e-5)
    finally:
        v_nc.close()


def test_mdanalysis_element_inference_ions_united_atom_virtual_sites_and_massless_amber():
    mda = pytest.importorskip("MDAnalysis")
    np = pytest.importorskip("numpy")
    from MDAnalysis.coordinates.memory import MemoryReader

    # 1. Single-atom CA2 -> CA, RUB -> RB, united-atom CS1/CS2 -> C, expanded virtual sites -> X,
    #    water OM/M -> X, while non-water ligand OM -> O (not X) and multi-atom CA2 ligand -> C.
    atom_specs = [
        ("CA2", "CA2", 0),
        ("RUB", "RUB", 1),
        ("CS1", "POPC", 2),
        ("CS2", "POPC", 2),
        ("CS1", "CS", 3),
        ("LP3", "LIG", 4),
        ("LP4", "LIG", 4),
        ("LP", "LIG", 4),
        ("VS1", "LIG", 4),
        ("DUM", "LIG", 4),
        ("DUM1", "LIG", 4),
        ("EP1", "LIG", 4),
        ("OM", "LIG", 4),
        ("M", "LIG", 4),
        ("OM", "SWM4", 5),
        ("M", "TIP4", 6),
        ("CA2", "CA2", 7),
        ("O1", "CA2", 7),
    ]
    n = len(atom_specs)
    res_indices = np.array([r for _, _, r in atom_specs], dtype=int)
    n_res = int(res_indices.max()) + 1
    resnames = [""] * n_res
    for _, rn, ri in atom_specs:
        resnames[ri] = rn

    u = mda.Universe.empty(
        n, n_residues=n_res, atom_resindex=res_indices, trajectory=True
    )
    u.add_TopologyAttr("names", [nm for nm, _, _ in atom_specs])
    u.add_TopologyAttr("resnames", resnames)
    u.load_new(np.zeros((1, n, 3), dtype=np.float32), format=MemoryReader)
    v = MolView.from_mdanalysis(u, preload=True)
    try:
        elems = unpack_topology(v._source["model"]["data"])["elements"]
        expected = [
            "CA",  # 1-atom CA2
            "RB",  # 1-atom RUB
            "C",  # POPC.CS1
            "C",  # POPC.CS2
            "CS",  # CS.CS1 ion
            "X",  # LP3
            "X",  # LP4
            "X",  # LP
            "X",  # VS1
            "X",  # DUM
            "X",  # DUM1
            "X",  # EP1
            "O",  # LIG.OM (not X!)
            "M",  # LIG.M (not X!)
            "X",  # SWM4.OM (water virtual site)
            "X",  # TIP4.M (water virtual site)
            "C",  # multi-atom CA2 ligand atom CA2
            "O",  # multi-atom CA2 ligand atom O1
        ]
        assert elems == expected
    finally:
        v.close()

    # Subsetting to the single atom CA2 inside the 2-atom CA2 ligand must still resolve to C.
    v_sub = MolView.from_mdanalysis(u.atoms[[16]], preload=True)
    try:
        assert unpack_topology(v_sub._source["model"]["data"])["elements"] == ["C"]
    finally:
        v_sub.close()

    # 2. Mass-less ligand-only dotless AMBER types (CA, OS, NB, CD, CR, CS, NA, CN)
    #    must NOT resolve to metals, while dotted SYBYL types and unambiguous bare metals still work.
    amber_names = ["C1", "O1", "N1", "C2", "C3", "C4", "N2", "C5"]
    amber_types = ["CA", "OS", "NB", "CD", "CR", "CS", "NA", "CN"]
    u_amber = mda.Universe.empty(
        len(amber_names),
        n_residues=1,
        atom_resindex=np.zeros(len(amber_names), dtype=int),
        trajectory=True,
    )
    u_amber.add_TopologyAttr("names", amber_names)
    u_amber.add_TopologyAttr("types", amber_types)
    u_amber.add_TopologyAttr("resnames", ["LIG"])
    u_amber.load_new(
        np.zeros((1, len(amber_names), 3), dtype=np.float32), format=MemoryReader
    )
    v_amber = MolView.from_mdanalysis(u_amber, preload=True)
    try:
        assert unpack_topology(v_amber._source["model"]["data"])["elements"] == [
            "C",
            "O",
            "N",
            "C",
            "C",
            "C",
            "N",
            "C",
        ]
    finally:
        v_amber.close()

    u_sybyl_nomass = mda.Universe.empty(
        4, n_residues=1, atom_resindex=np.zeros(4, dtype=int), trajectory=True
    )
    u_sybyl_nomass.add_TopologyAttr("names", ["X1", "X2", "X3", "X4"])
    u_sybyl_nomass.add_TopologyAttr("types", ["C.ar", "N.pl3", "O.co2", "FE"])
    u_sybyl_nomass.add_TopologyAttr("resnames", ["LIG"])
    u_sybyl_nomass.load_new(np.zeros((1, 4, 3), dtype=np.float32), format=MemoryReader)
    v_sybyl = MolView.from_mdanalysis(u_sybyl_nomass, preload=True)
    try:
        assert unpack_topology(v_sybyl._source["model"]["data"])["elements"] == [
            "C",
            "N",
            "O",
            "FE",
        ]
    finally:
        v_sybyl.close()

    u_bare_metals = mda.Universe.empty(
        3, n_residues=3, atom_resindex=np.arange(3, dtype=int), trajectory=True
    )
    u_bare_metals.add_TopologyAttr("names", ["M1", "M2", "M3"])
    u_bare_metals.add_TopologyAttr("types", ["FE", "ZN", "MG"])
    u_bare_metals.add_TopologyAttr("resnames", ["LIG", "LIG", "LIG"])
    u_bare_metals.load_new(np.zeros((1, 3, 3), dtype=np.float32), format=MemoryReader)
    v_metals = MolView.from_mdanalysis(u_bare_metals, preload=True)
    try:
        assert unpack_topology(v_metals._source["model"]["data"])["elements"] == [
            "FE",
            "ZN",
            "MG",
        ]
    finally:
        v_metals.close()
