"""Tests for MDTraj integration (`MolView.from_mdtraj`)."""

import gc
import json
import struct
import sys
import weakref

import pytest

from anymol import LinkedView, MolView
from anymol._trajectory import TOPOLOGY_FORMAT

md = pytest.importorskip("mdtraj")
np = pytest.importorskip("numpy")

_HEADER = struct.Struct("<4sII")


def _amtp_header(data: bytes) -> dict:
    magic, version, header_len = _HEADER.unpack_from(data, 0)
    assert magic == b"AMTP" and version == 1
    return json.loads(data[_HEADER.size : _HEADER.size + header_len].decode("utf-8"))


def _decode_ws_frame(content: dict, payload: bytes) -> np.ndarray:
    if content.get("encoding") is None:
        return np.frombuffer(payload, dtype=np.float32).reshape(3, -1)
    assert content["encoding"] == "uint16"
    steps = np.frombuffer(payload, dtype="<u2").reshape(3, -1)
    return (np.asarray(content["origin"])[:, None] + steps) * content["scale"]


def _build_peptide_ligand_trajectory(n_frames: int = 5):
    top = md.Topology()
    chain_a = top.add_chain()
    ala = top.add_residue("ALA", chain_a, resSeq=1)
    n = top.add_atom("N", md.element.nitrogen, ala)
    ca = top.add_atom("CA", md.element.carbon, ala)
    c = top.add_atom("C", md.element.carbon, ala)
    top.add_bond(n, ca, type=md.core.topology.Single, order=1)
    top.add_bond(ca, c, type=md.core.topology.Aromatic, order=1)

    chain_b = top.add_chain()
    lig = top.add_residue("LIG", chain_b, resSeq=10)
    c1 = top.add_atom("C1", md.element.carbon, lig)
    o1 = top.add_atom("O1", md.element.oxygen, lig)
    vs = top.add_atom("MW", md.element.virtual_site, lig)
    c1.formal_charge = 1
    o1.formal_charge = -1
    top.add_bond(c1, o1, type=md.core.topology.Double, order=2)
    top.add_bond(c1, vs)

    # Grid-aligned 0.001 nm (= 0.01 A) coordinates to verify nm -> A scaling and uint16 quantization.
    base_nm = np.array(
        [
            [0.000, 0.000, 0.000],
            [0.145, 0.000, 0.000],
            [0.200, 0.135, 0.000],
            [0.800, -0.250, 0.100],
            [0.925, -0.250, 0.100],
            [0.850, -0.200, 0.100],
        ],
        dtype=np.float32,
    )
    xyz_nm = np.stack(
        [base_nm + frame * np.float32(0.050) for frame in range(n_frames)], axis=0
    )
    return md.Trajectory(xyz_nm, top), xyz_nm


def test_nm_to_angstrom_scaling_stream_and_preload():
    traj, xyz_nm = _build_peptide_ligand_trajectory(n_frames=4)
    expected_angstrom = xyz_nm * np.float32(10.0)

    preloaded = MolView.from_mdtraj(traj, preload=True)
    try:
        assert preloaded.frame_count == 4
        assert list(preloaded.frame_indices) == [0, 1, 2, 3]
        block = np.frombuffer(
            preloaded._source["frames_data"], dtype=np.float32
        ).reshape(4, 3, 6)
        np.testing.assert_allclose(
            block, np.moveaxis(expected_angstrom, 2, 1), rtol=0, atol=1e-4
        )
    finally:
        preloaded.close()

    streamed = MolView.from_mdtraj(traj, preload=False)
    try:
        # Loopback HTTP stream serves exact planar float32 in angstroms.
        served_f2 = np.frombuffer(
            streamed._read_served_frame("2"), dtype=np.float32
        ).reshape(3, 6)
        np.testing.assert_allclose(served_f2, expected_angstrom[2].T, rtol=0, atol=1e-4)

        # WebSocket fallback quantizes 0.001 nm (= 0.01 A) grid coordinates into lossless uint16.
        sent = []
        streamed.send = lambda content, buffers=None: sent.append((content, buffers[0]))
        streamed._handle_trajectory_message(
            streamed,
            {"type": "trajectory_frame_request", "request_id": "r2", "frame": 2},
            [],
        )
        content, payload = sent[0]
        assert content["encoding"] == "uint16"
        assert content["scale"] == 0.01
        assert memoryview(payload).nbytes == 6 * 3 * 2
        np.testing.assert_allclose(
            _decode_ws_frame(content, payload),
            expected_angstrom[2].T,
            rtol=0,
            atol=1e-4,
        )
    finally:
        streamed.close()


def test_slicing_atom_indices_bfactors_and_preload_gc():
    traj, xyz_nm = _build_peptide_ligand_trajectory(n_frames=6)
    expected_angstrom = xyz_nm * np.float32(10.0)

    subset = MolView.from_mdtraj(
        traj,
        atom_indices=[4, 1, 0],
        start=5,
        stop=0,
        step=-2,
        preload=True,
        b_factors=[10.5, 20.0, 30.25],
        background="#123456",
    )
    assert subset._background == 0x123456
    assert list(subset.frame_indices) == [5, 3, 1]
    assert subset.frame_count == 3
    assert subset._source["atom_count"] == 3

    block = np.frombuffer(subset._source["frames_data"], dtype=np.float32).reshape(
        3, 3, 3
    )
    wanted = np.moveaxis(expected_angstrom[[5, 3, 1]][:, [4, 1, 0], :], 2, 1)
    np.testing.assert_allclose(block, wanted, rtol=0, atol=1e-4)

    header = _amtp_header(subset._source["model"]["data"])
    assert "b_factor" in header["columns"]
    assert header["bond_count"] == 1  # (1, 0) CA-N survives, external bonds dropped

    # Preloading releases coordinate references so the Trajectory can be garbage-collected.
    traj_ref = weakref.ref(traj)
    del traj
    gc.collect()
    assert traj_ref() is None
    subset.close()


def test_topology_chains_bonds_orders_and_partial_bonds_complete():
    traj, _ = _build_peptide_ligand_trajectory(n_frames=1)
    view = MolView.from_mdtraj(traj, preload=True)
    try:
        assert view._source["model"]["format"] == TOPOLOGY_FORMAT
        header = _amtp_header(view._source["model"]["data"])
        assert header["atom_count"] == 6
        assert header["bond_count"] == 4
        assert header["strings"]["chain_ids"] == ["A", "B"]
        assert "X" in header["strings"]["elements"]  # virtual_site -> "X"
        assert "formal_charge" in header["columns"]
        assert "bond_order" in header["columns"]
        assert "bonds_complete" not in header
    finally:
        view.close()

    # When MDTraj's create_standard_bonds() bonds standard residues (ALA) while leaving a
    # multi-atom non-standard ligand (LIG) with 0 bonds, bonds_complete=False is emitted
    # so Mol* infers missing covalent bonds on LIG instead of treating bonds as exhaustive.
    top = md.Topology()
    ch = top.add_chain()
    ala = top.add_residue("ALA", ch, resSeq=1)
    for name, elem in [
        ("N", md.element.nitrogen),
        ("CA", md.element.carbon),
        ("C", md.element.carbon),
    ]:
        top.add_atom(name, elem, ala)
    lig = top.add_residue("LIG", ch, resSeq=2)
    top.add_atom("C1", md.element.carbon, lig)
    top.add_atom("O1", md.element.oxygen, lig)
    top.create_standard_bonds()
    partial_traj = md.Trajectory(np.zeros((1, 5, 3), dtype=np.float32), top)
    partial_view = MolView.from_mdtraj(partial_traj, preload=True)
    try:
        partial_header = _amtp_header(partial_view._source["model"]["data"])
        assert partial_header["bond_count"] == 2
        assert partial_header["bonds_complete"] is False
    finally:
        partial_view.close()


def test_mdtraj_selections_and_input_validation(monkeypatch):
    traj, _ = _build_peptide_ligand_trajectory(n_frames=2)
    shown = [4, 3, 1, 0]  # O1, C1 (LIG), CA, N (ALA)
    view = MolView.from_mdtraj(traj, atom_indices=shown, preload=True)
    try:
        # 1D integer ndarray from traj.top.select(...) remaps to viewer atom indices!
        ca_sel = traj.top.select("name CA")
        view.focus(ca_sel)
        assert view._focus["selections"] == [{"atom_index": [2]}]

        # MDTraj Atom, Residue, Chain, Topology, and Trajectory objects work directly.
        view.focus(traj.top.atom(4))
        assert view._focus["selections"] == [{"atom_index": [0]}]

        ala_res = traj.top.residue(0)
        with pytest.raises(ValueError, match="1 selected atoms are not shown"):
            view.focus(ala_res)  # atom 2 (C) is not in `shown`

        full_view = MolView.from_mdtraj(traj, preload=True)
        try:
            full_view.focus(ala_res)
            assert full_view._focus["selections"] == [{"atom_index": [0, 1, 2]}]
            full_view.focus(traj.top.chain(1))
            assert full_view._focus["selections"] == [{"atom_index": [3, 4, 5]}]
            full_view.focus(traj.top)
            assert full_view._focus["selections"] == [
                {"atom_index": [0, 1, 2, 3, 4, 5]}
            ]
            full_view.focus(traj)
            assert full_view._focus["selections"] == [
                {"atom_index": [0, 1, 2, 3, 4, 5]}
            ]
        finally:
            full_view.close()

        other_traj, _ = _build_peptide_ligand_trajectory(n_frames=1)
        for foreign in (
            other_traj.top.atom(0),
            other_traj.top.residue(0),
            other_traj.top.chain(0),
            other_traj.top,
            other_traj,
        ):
            with pytest.raises(ValueError, match="another MDTraj Topology"):
                view.focus(foreign)
    finally:
        view.close()

    with pytest.raises(TypeError, match="mdtraj.Trajectory"):
        MolView.from_mdtraj("not-a-trajectory")

    for bad_indices, exc in [
        ([], ValueError),
        ([-1], ValueError),
        ([99], ValueError),
        ([True], TypeError),
        ([1.5], TypeError),
        ("01", TypeError),
    ]:
        with pytest.raises(exc):
            MolView.from_mdtraj(traj, atom_indices=bad_indices)

    monkeypatch.setitem(sys.modules, "mdtraj", None)
    with pytest.raises(ImportError, match=r"anymol\[mdtraj\]"):
        MolView.from_mdtraj(traj)


def test_real_xtc_trajectory_matches_mdanalysis_and_links_plotly():
    mda = pytest.importorskip("MDAnalysis")
    df = pytest.importorskip("MDAnalysisTests.datafiles")
    go = pytest.importorskip("plotly.graph_objects")

    u = mda.Universe(df.GRO, df.XTC)
    mdt = md.load(df.XTC, top=df.GRO)

    view = MolView.from_mdtraj(mdt, stop=3, preload=True)
    try:
        assert view._source["atom_count"] == u.atoms.n_atoms
        assert view.frame_count == 3
        shipped = np.frombuffer(view._source["frames_data"], dtype=np.float32).reshape(
            3, 3, u.atoms.n_atoms
        )
        u.trajectory[2]
        np.testing.assert_allclose(shipped[2], u.atoms.positions.T, rtol=0, atol=1e-3)

        fig = go.Figure(go.Scatter(x=[0, 1, 2], y=[1.0, 2.0, 3.0]))
        panel = LinkedView(fig, view)
        assert panel._mappings == {0: (0, 1, 2)}
        panel.close()
    finally:
        view.close()
