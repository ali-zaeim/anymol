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


def _decode_chain_ids(data: bytes) -> list[str]:
    magic, version, header_len = _HEADER.unpack_from(data, 0)
    assert magic == b"AMTP" and version == 1
    header = json.loads(data[_HEADER.size : _HEADER.size + header_len].decode("utf-8"))
    table = header["strings"].get("chain_ids", [""])
    spec = header["columns"].get("chain_id")
    if spec is None:
        return [table[0]] * int(header["atom_count"])
    body = memoryview(data)[_HEADER.size + header_len :]
    codes = np.frombuffer(
        body[spec["offset"] : spec["offset"] + spec["byte_length"]],
        dtype=np.dtype(f"<{spec['dtype']}"),
    )
    return [table[int(c)] for c in codes]


def test_mixed_named_and_unnamed_chains_get_distinct_fallbacks():
    top = md.Topology()
    c0 = top.add_chain(chain_id="")
    c1 = top.add_chain(chain_id="A")
    c2 = top.add_chain(chain_id="")
    for ch, resname, seq in [(c0, "ALA", 1), (c1, "GLY", 1), (c2, "VAL", 1)]:
        res = top.add_residue(resname, ch, resSeq=seq)
        top.add_atom("CA", md.element.carbon, res)

    traj = md.Trajectory(np.zeros((1, 3, 3), dtype=np.float32), top)
    view = MolView.from_mdtraj(traj, preload=True)
    try:
        assert _decode_chain_ids(view._source["model"]["data"]) == ["B", "A", "C"]
    finally:
        view.close()

    top2 = md.Topology()
    ca = top2.add_chain(chain_id="A")
    cu = top2.add_chain(chain_id="")
    top2.add_atom("CA", md.element.carbon, top2.add_residue("ALA", ca, resSeq=1))
    top2.add_atom("CA", md.element.carbon, top2.add_residue("GLY", cu, resSeq=1))
    traj2 = md.Trajectory(np.zeros((1, 2, 3), dtype=np.float32), top2)
    view2 = MolView.from_mdtraj(traj2, preload=True)
    try:
        assert _decode_chain_ids(view2._source["model"]["data"]) == ["A", "B"]
    finally:
        view2.close()


def test_nucleic_chain_missing_inter_residue_bonds_emits_bonds_complete_false():
    top = md.Topology()
    ch = top.add_chain(chain_id="A")
    da = top.add_residue("DA", ch, resSeq=1)
    c4_1 = top.add_atom("C4'", md.element.carbon, da)
    c3_1 = top.add_atom("C3'", md.element.carbon, da)
    o3_1 = top.add_atom("O3'", md.element.oxygen, da)
    top.add_bond(c4_1, c3_1)
    top.add_bond(c3_1, o3_1)

    dg = top.add_residue("DG", ch, resSeq=2)
    p_2 = top.add_atom("P", md.element.phosphorus, dg)
    o5_2 = top.add_atom("O5'", md.element.oxygen, dg)
    c4_2 = top.add_atom("C4'", md.element.carbon, dg)
    c3_2 = top.add_atom("C3'", md.element.carbon, dg)
    top.add_bond(p_2, o5_2)
    top.add_bond(c4_2, c3_2)

    traj = md.Trajectory(np.zeros((1, 7, 3), dtype=np.float32), top)
    missing_view = MolView.from_mdtraj(traj, preload=True)
    try:
        header = _amtp_header(missing_view._source["model"]["data"])
        assert header["bond_count"] == 4
        assert header["bonds_complete"] is False
    finally:
        missing_view.close()

    top.add_bond(o3_1, p_2)
    linked_traj = md.Trajectory(np.zeros((1, 7, 3), dtype=np.float32), top)
    linked_view = MolView.from_mdtraj(linked_traj, preload=True)
    try:
        header = _amtp_header(linked_view._source["model"]["data"])
        assert header["bond_count"] == 5
        assert "bonds_complete" not in header
    finally:
        linked_view.close()


def test_ca_only_polymer_with_bonded_ligand_emits_bonds_complete_false():
    top = md.Topology()
    ch_prot = top.add_chain(chain_id="A")
    for seq, name in [(1, "ALA"), (2, "GLY"), (3, "VAL")]:
        res = top.add_residue(name, ch_prot, resSeq=seq)
        top.add_atom("CA", md.element.carbon, res)
    ch_lig = top.add_chain(chain_id="B")
    lig = top.add_residue("LIG", ch_lig, resSeq=10)
    c1 = top.add_atom("C1", md.element.carbon, lig)
    o1 = top.add_atom("O1", md.element.oxygen, lig)
    top.add_bond(c1, o1)

    traj = md.Trajectory(np.zeros((1, 5, 3), dtype=np.float32), top)
    view = MolView.from_mdtraj(traj, preload=True)
    try:
        header = _amtp_header(view._source["model"]["data"])
        assert header["bond_count"] == 1
        assert header["bonds_complete"] is False
    finally:
        view.close()

    # Single-atom CA ion alongside a bonded ligand must NOT falsely trigger bonds_complete=False.
    ion_top = md.Topology()
    ch_ion = ion_top.add_chain(chain_id="A")
    ca_res = ion_top.add_residue("CA", ch_ion, resSeq=1)
    ion_top.add_atom("CA", md.element.calcium, ca_res)
    ch_lig2 = ion_top.add_chain(chain_id="B")
    lig2 = ion_top.add_residue("LIG", ch_lig2, resSeq=2)
    c2 = ion_top.add_atom("C1", md.element.carbon, lig2)
    o2 = ion_top.add_atom("O1", md.element.oxygen, lig2)
    ion_top.add_bond(c2, o2)

    ion_traj = md.Trajectory(np.zeros((1, 3, 3), dtype=np.float32), ion_top)
    ion_view = MolView.from_mdtraj(ion_traj, preload=True)
    try:
        header = _amtp_header(ion_view._source["model"]["data"])
        assert "bonds_complete" not in header
    finally:
        ion_view.close()


def _decode_topology_columns(data: bytes) -> dict:
    magic, version, header_len = _HEADER.unpack_from(data, 0)
    assert magic == b"AMTP" and version == 1
    body_start = _HEADER.size + header_len
    header = json.loads(data[_HEADER.size : body_start].decode("utf-8"))
    atom_count = int(header["atom_count"])
    strings = header["strings"]
    scalars = header.get("scalars", {})
    columns = header["columns"]
    body = memoryview(data)[body_start:]

    def read_col(name: str):
        spec = columns.get(name)
        if spec is None:
            return None
        start = int(spec["offset"])
        end = start + int(spec["byte_length"])
        return np.frombuffer(
            body[start:end], dtype=np.dtype(f"<{spec['dtype']}")
        ).copy()

    def decode_strings(table_key: str, col_key: str, default: str) -> list[str]:
        table = strings.get(table_key)
        if not table:
            return [default] * atom_count
        codes = read_col(col_key)
        if codes is None:
            return [table[0]] * atom_count
        return [table[int(i)] for i in codes]

    seq_col = read_col("seq_id")
    seq_ids = (
        seq_col.astype(np.int64).tolist()
        if seq_col is not None
        else [int(scalars.get("seq_id", 1))] * atom_count
    )
    return {
        "header": header,
        "atom_names": decode_strings("atom_names", "atom_name", "X"),
        "comp_ids": decode_strings("comp_ids", "comp_id", "UNL"),
        "elements": decode_strings("elements", "element", ""),
        "chain_ids": decode_strings("chain_ids", "chain_id", ""),
        "seq_ids": seq_ids,
    }


def test_noncontiguous_topology_atoms_preserve_residue_attributes():
    top = md.Topology()
    ch_a = top.add_chain(chain_id="A")
    ch_b = top.add_chain(chain_id="B")
    res_ala = top.add_residue("ALA", ch_a, resSeq=10)
    res_gly = top.add_residue("GLY", ch_b, resSeq=20)
    res_val = top.add_residue("VAL", ch_a, resSeq=30)

    # Interleave add_atom calls across residues so topology._atoms is not grouped by residue.
    top.add_atom("N", md.element.nitrogen, res_ala)
    top.add_atom("N", md.element.nitrogen, res_gly)
    top.add_atom("CA", md.element.carbon, res_ala)
    top.add_atom("CA", md.element.carbon, res_val)
    top.add_atom("CA", md.element.carbon, res_gly)
    top.add_atom("C", md.element.carbon, res_ala)

    # Confirm topology._atoms is genuinely non-contiguous by residue index.
    assert [a.residue.index for a in top._atoms] == [0, 1, 0, 2, 1, 0]

    traj = md.Trajectory(np.zeros((1, top.n_atoms, 3), dtype=np.float32), top)
    view = MolView.from_mdtraj(traj, preload=True)
    try:
        decoded = _decode_topology_columns(view._source["model"]["data"])
        assert decoded["atom_names"] == [a.name for a in top._atoms]
        assert decoded["comp_ids"] == [a.residue.name for a in top._atoms]
        assert decoded["chain_ids"] == [a.residue.chain.chain_id for a in top._atoms]
        assert decoded["seq_ids"] == [a.residue.resSeq for a in top._atoms]
    finally:
        view.close()

    # Subsetting interleaved atoms also maps every atom's residue attributes accurately.
    subset_idx = [5, 1, 3, 2]
    sub_view = MolView.from_mdtraj(traj, atom_indices=subset_idx, preload=True)
    try:
        sub_decoded = _decode_topology_columns(sub_view._source["model"]["data"])
        chosen = [top._atoms[i] for i in subset_idx]
        assert sub_decoded["comp_ids"] == [a.residue.name for a in chosen]
        assert sub_decoded["chain_ids"] == [a.residue.chain.chain_id for a in chosen]
        assert sub_decoded["seq_ids"] == [a.residue.resSeq for a in chosen]
    finally:
        sub_view.close()


def test_masked_array_atom_indices_rejected():
    traj, _ = _build_peptide_ligand_trajectory(n_frames=1)
    for bad in (
        np.ma.array([0, 999], mask=[False, True], dtype=np.intp),
        np.ma.array([0, -5], mask=[False, True], dtype=np.intp),
        np.ma.array([0, 1], mask=[True, True], dtype=np.intp),
    ):
        with pytest.raises(TypeError, match="atom_indices"):
            MolView.from_mdtraj(traj, atom_indices=bad, preload=True)


def test_nul_stripping_ca2_ion_and_gapped_nucleic_bond_guard():
    # 1. NUL bytes in chain IDs and segment IDs are stripped cleanly; NUL-only chain gets fallback.
    nul_top = md.Topology()
    c_named = nul_top.add_chain(chain_id="\x00A\x00")
    c_only_nul = nul_top.add_chain(chain_id="\x00")
    c_seg = nul_top.add_chain(chain_id="")
    r1 = nul_top.add_residue("ALA", c_named, resSeq=1)
    r2 = nul_top.add_residue("GLY", c_only_nul, resSeq=2)
    r3 = nul_top.add_residue("VAL", c_seg, resSeq=3, segment_id="\x00S1\x00")
    nul_top.add_atom("CA", md.element.carbon, r1)
    nul_top.add_atom("CA", md.element.carbon, r2)
    nul_top.add_atom("CA", md.element.carbon, r3)

    nul_traj = md.Trajectory(np.zeros((1, 3, 3), dtype=np.float32), nul_top)
    nul_view = MolView.from_mdtraj(nul_traj, preload=True)
    try:
        decoded_chains = _decode_chain_ids(nul_view._source["model"]["data"])
        assert decoded_chains == ["A", "B", "S1"]
        assert all("\x00" not in cid for cid in decoded_chains)
    finally:
        nul_view.close()

    # 2. CA2 (and CA2+/CAL) ion residue resolves to calcium ("CA") and does NOT trigger
    #    bonds_complete=False alongside a bonded ligand.
    for ion_resname in ("CA2", "CA2+", "CAL"):
        ion_top = md.Topology()
        ch_ion = ion_top.add_chain(chain_id="A")
        ion_res = ion_top.add_residue(ion_resname, ch_ion, resSeq=1)
        ion_top.add_atom("CA", md.element.calcium, ion_res)
        ch_lig = ion_top.add_chain(chain_id="B")
        lig = ion_top.add_residue("LIG", ch_lig, resSeq=2)
        c1 = ion_top.add_atom("C1", md.element.carbon, lig)
        o1 = ion_top.add_atom("O1", md.element.oxygen, lig)
        ion_top.add_bond(c1, o1)

        ion_traj = md.Trajectory(np.zeros((1, 3, 3), dtype=np.float32), ion_top)
        ion_view = MolView.from_mdtraj(ion_traj, preload=True)
        try:
            decoded = _decode_topology_columns(ion_view._source["model"]["data"])
            assert decoded["elements"] == ["CA", "C", "O"]
            assert "bonds_complete" not in decoded["header"]
        finally:
            ion_view.close()

    # 3. Gapped nucleic residues in the same chain (resSeq 1 -> 5) without an inter-residue bond
    #    must NOT falsely emit bonds_complete=False.
    nuc_top = md.Topology()
    ch_n = nuc_top.add_chain(chain_id="A")
    da = nuc_top.add_residue("DA", ch_n, resSeq=1)
    c4_1 = nuc_top.add_atom("C4'", md.element.carbon, da)
    c3_1 = nuc_top.add_atom("C3'", md.element.carbon, da)
    o3_1 = nuc_top.add_atom("O3'", md.element.oxygen, da)
    nuc_top.add_bond(c4_1, c3_1)
    nuc_top.add_bond(c3_1, o3_1)

    dg = nuc_top.add_residue("DG", ch_n, resSeq=5)
    p_5 = nuc_top.add_atom("P", md.element.phosphorus, dg)
    o5_5 = nuc_top.add_atom("O5'", md.element.oxygen, dg)
    c4_5 = nuc_top.add_atom("C4'", md.element.carbon, dg)
    c3_5 = nuc_top.add_atom("C3'", md.element.carbon, dg)
    nuc_top.add_bond(p_5, o5_5)
    nuc_top.add_bond(c4_5, c3_5)

    nuc_traj = md.Trajectory(np.zeros((1, 7, 3), dtype=np.float32), nuc_top)
    nuc_view = MolView.from_mdtraj(nuc_traj, preload=True)
    try:
        header = _amtp_header(nuc_view._source["model"]["data"])
        assert header["bond_count"] == 4
        assert "bonds_complete" not in header
    finally:
        nuc_view.close()


def _decode_bonds(data: bytes) -> tuple[dict, set[tuple[int, int]]]:
    magic, version, header_len = _HEADER.unpack_from(data, 0)
    assert magic == b"AMTP" and version == 1
    body_start = _HEADER.size + header_len
    header = json.loads(data[_HEADER.size : body_start].decode("utf-8"))
    columns = header["columns"]
    if "bond_atom_a" not in columns or "bond_atom_b" not in columns:
        return header, set()
    body = memoryview(data)[body_start:]

    def read_col(name: str) -> np.ndarray:
        spec = columns[name]
        start = int(spec["offset"])
        end = start + int(spec["byte_length"])
        return np.frombuffer(
            body[start:end], dtype=np.dtype(f"<{spec['dtype']}")
        ).copy()

    ba = read_col("bond_atom_a").tolist()
    bb = read_col("bond_atom_b").tolist()
    return header, {(min(a, b), max(a, b)) for a, b in zip(ba, bb)}


def _make_dipeptide_topology(
    res1_name: str,
    res1_seq: int,
    res2_name: str,
    res2_seq: int,
    *,
    standard_bonds: bool = True,
):
    top = md.Topology()
    ch = top.add_chain(chain_id="A")
    r1 = top.add_residue(res1_name, ch, resSeq=res1_seq)
    top.add_atom("N", md.element.nitrogen, r1)
    top.add_atom("CA", md.element.carbon, r1)
    c1 = top.add_atom("C", md.element.carbon, r1)
    r2 = top.add_residue(res2_name, ch, resSeq=res2_seq)
    n2 = top.add_atom("N", md.element.nitrogen, r2)
    top.add_atom("CA", md.element.carbon, r2)
    top.add_atom("C", md.element.carbon, r2)
    if standard_bonds:
        top.create_standard_bonds()
    return top, c1.index, n2.index


def test_filter_missing_loop_peptide_cn_and_preserve_legitimate_cn_bonds():
    # 1. Missing-loop peptide C-N rod (dSeq > 1, d = 8.0 A = 0.80 nm) is filtered out.
    top_gap, c_idx, n_idx = _make_dipeptide_topology("ALA", 10, "GLY", 15)
    xyz_gap = np.array(
        [
            [
                [0.000, 0.0, 0.0],
                [0.145, 0.0, 0.0],
                [0.290, 0.0, 0.0],
                [1.090, 0.0, 0.0],  # 0.80 nm = 8.0 A from C
                [1.235, 0.0, 0.0],
                [1.380, 0.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    view_gap = MolView.from_mdtraj(md.Trajectory(xyz_gap, top_gap), preload=True)
    try:
        hdr, pairs = _decode_bonds(view_gap._source["model"]["data"])
        assert (c_idx, n_idx) not in pairs
        assert hdr["bond_count"] == 4  # 4 intra-residue bonds kept
        assert "bonds_complete" not in hdr
    finally:
        view_gap.close()

    # 2. Legitimate non-sequential dSeq=0 (insertion code) and dSeq=2 (numbering skip)
    #    peptide C-N bonds at 1.33 A are preserved.
    xyz_intact = np.array(
        [
            [
                [0.000, 0.0, 0.0],
                [0.145, 0.0, 0.0],
                [0.290, 0.0, 0.0],
                [0.423, 0.0, 0.0],  # 0.133 nm = 1.33 A from C
                [0.568, 0.0, 0.0],
                [0.713, 0.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    for r1_seq, r2_seq in [(10, 10), (10, 12)]:
        top_ns, c_i, n_i = _make_dipeptide_topology("ALA", r1_seq, "GLY", r2_seq)
        view_ns = MolView.from_mdtraj(md.Trajectory(xyz_intact, top_ns), preload=True)
        try:
            hdr, pairs = _decode_bonds(view_ns._source["model"]["data"])
            assert (c_i, n_i) in pairs
            assert hdr["bond_count"] == 5
            assert "bonds_complete" not in hdr
        finally:
            view_ns.close()

    # 3. Legitimate peptide C-N wrapped across orthorhombic AND skewed triclinic (gamma=60)
    #    PBC boxes (raw 48.7 A, MIC 1.33 A) are preserved for both dSeq=1 and dSeq!=1.
    xyz_ortho = np.array(
        [
            [
                [0.000, 0.0, 0.0],
                [0.020, 0.0, 0.0],
                [0.050, 0.0, 0.0],
                [4.917, 0.0, 0.0],  # raw = 4.867 nm = 48.7 A, MIC = 0.133 nm = 1.33 A
                [4.772, 0.0, 0.0],
                [4.627, 0.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    for r2_seq in (11, 15):
        top_pbc, c_i, n_i = _make_dipeptide_topology("ALA", 10, "GLY", r2_seq)
        traj_ortho = md.Trajectory(
            xyz_ortho,
            top_pbc,
            unitcell_lengths=np.array([[5.0, 5.0, 5.0]], dtype=np.float32),
            unitcell_angles=np.array([[90.0, 90.0, 90.0]], dtype=np.float32),
        )
        view_ortho = MolView.from_mdtraj(traj_ortho, preload=True)
        try:
            hdr, pairs = _decode_bonds(view_ortho._source["model"]["data"])
            assert (c_i, n_i) in pairs
            assert "bonds_complete" not in hdr
        finally:
            view_ortho.close()

        traj_tri = md.Trajectory(
            xyz_ortho.copy(),
            top_pbc,
            unitcell_lengths=np.array([[5.0, 5.0, 5.0]], dtype=np.float32),
            unitcell_angles=np.array([[90.0, 90.0, 60.0]], dtype=np.float32),
        )
        bv = traj_tri.unitcell_vectors[0]
        # Shift residue 2 by lattice vector a + b so raw dist > 80 A while MIC = 1.33 A.
        xyz_tri = xyz_ortho.copy()
        xyz_tri[0, 3] = xyz_tri[0, 2] + bv[0] + bv[1] - np.array([0.133, 0.0, 0.0])
        xyz_tri[0, 4] = xyz_tri[0, 3] - np.array([0.145, 0.0, 0.0])
        xyz_tri[0, 5] = xyz_tri[0, 4] - np.array([0.145, 0.0, 0.0])
        traj_tri.xyz = xyz_tri
        view_tri = MolView.from_mdtraj(traj_tri, preload=True)
        try:
            hdr, pairs = _decode_bonds(view_tri._source["model"]["data"])
            assert (c_i, n_i) in pairs
            assert "bonds_complete" not in hdr
        finally:
            view_tri.close()

    # 4. Box-less stretched dSeq=1 peptide C-N bonds (2.2 A and 3.2 A) are preserved.
    for stretch_nm in (0.22, 0.32):
        top_smd, c_i, n_i = _make_dipeptide_topology("ALA", 1, "GLY", 2)
        xyz_smd = np.array(
            [
                [
                    [0.000, 0.0, 0.0],
                    [0.145, 0.0, 0.0],
                    [0.290, 0.0, 0.0],
                    [0.290 + stretch_nm, 0.0, 0.0],
                    [0.435 + stretch_nm, 0.0, 0.0],
                    [0.580 + stretch_nm, 0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        )
        view_smd = MolView.from_mdtraj(md.Trajectory(xyz_smd, top_smd), preload=True)
        try:
            hdr, pairs = _decode_bonds(view_smd._source["model"]["data"])
            assert (c_i, n_i) in pairs
            assert "bonds_complete" not in hdr
        finally:
            view_smd.close()

    # 5. ACE-NH2 cap gap (dSeq=1, 6.2 A) is filtered out; intact ACE-NH2 (1.33 A) is kept.
    top_cap = md.Topology()
    ch_cap = top_cap.add_chain(chain_id="A")
    ace = top_cap.add_residue("ACE", ch_cap, resSeq=1)
    ch3 = top_cap.add_atom("CH3", md.element.carbon, ace)
    c_ace = top_cap.add_atom("C", md.element.carbon, ace)
    o_ace = top_cap.add_atom("O", md.element.oxygen, ace)
    nh2 = top_cap.add_residue("NH2", ch_cap, resSeq=2)
    n_nh2 = top_cap.add_atom("N", md.element.nitrogen, nh2)
    h1_nh2 = top_cap.add_atom("HN1", md.element.hydrogen, nh2)
    top_cap.create_standard_bonds()
    top_cap.add_bond(n_nh2, h1_nh2)
    assert any(
        {b[0].index, b[1].index} == {c_ace.index, n_nh2.index} for b in top_cap.bonds
    )
    assert ch3.index == 0 and o_ace.index == 2

    xyz_cap_gap = np.array(
        [
            [
                [0.00, 0.0, 0.0],
                [0.15, 0.0, 0.0],
                [0.15, 0.12, 0.0],
                [0.77, 0.0, 0.0],  # 0.62 nm = 6.2 A from ACE.C
                [0.87, 0.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    view_cap_gap = MolView.from_mdtraj(
        md.Trajectory(xyz_cap_gap, top_cap), preload=True
    )
    try:
        _, pairs = _decode_bonds(view_cap_gap._source["model"]["data"])
        assert (c_ace.index, n_nh2.index) not in pairs
    finally:
        view_cap_gap.close()

    xyz_cap_ok = xyz_cap_gap.copy()
    xyz_cap_ok[0, 3] = [0.283, 0.0, 0.0]  # 1.33 A
    xyz_cap_ok[0, 4] = [0.383, 0.0, 0.0]
    view_cap_ok = MolView.from_mdtraj(md.Trajectory(xyz_cap_ok, top_cap), preload=True)
    try:
        _, pairs = _decode_bonds(view_cap_ok._source["model"]["data"])
        assert (c_ace.index, n_nh2.index) in pairs
    finally:
        view_cap_ok.close()

    # 6. Cyclic peptide CYS1.N-VAL29.C (1.33 A) and isopeptide GLY.C-LYS.NZ (1.33 A & 6.0 A)
    #    are preserved.
    top_cyc = md.Topology()
    ch_cyc = top_cyc.add_chain(chain_id="A")
    cyc_res = []
    for seq, nm in [(1, "CYS"), (2, "ALA"), (29, "VAL")]:
        res = top_cyc.add_residue(nm, ch_cyc, resSeq=seq)
        top_cyc.add_atom("N", md.element.nitrogen, res)
        top_cyc.add_atom("CA", md.element.carbon, res)
        top_cyc.add_atom("C", md.element.carbon, res)
        cyc_res.append(res)
    top_cyc.create_standard_bonds()
    c_val29 = cyc_res[2].atom("C")
    n_cys1 = cyc_res[0].atom("N")
    top_cyc.add_bond(c_val29, n_cys1)
    xyz_cyc = np.array(
        [
            [
                [0.00, 0.00, 0.0],
                [0.145, 0.00, 0.0],
                [0.29, 0.00, 0.0],
                [0.35, 0.12, 0.0],
                [0.25, 0.25, 0.0],
                [0.15, 0.30, 0.0],
                [0.05, 0.25, 0.0],
                [0.00, 0.20, 0.0],
                [0.00, 0.133, 0.0],  # 1.33 A from CYS1.N
            ]
        ],
        dtype=np.float32,
    )
    view_cyc = MolView.from_mdtraj(md.Trajectory(xyz_cyc, top_cyc), preload=True)
    try:
        hdr, pairs = _decode_bonds(view_cyc._source["model"]["data"])
        assert (min(n_cys1.index, c_val29.index), max(n_cys1.index, c_val29.index)) in (
            pairs
        )
        assert "bonds_complete" not in hdr
    finally:
        view_cyc.close()

    for iso_dist_nm in (0.133, 0.600):
        top_iso = md.Topology()
        ch_iso = top_iso.add_chain(chain_id="A")
        lys = top_iso.add_residue("LYS", ch_iso, resSeq=48)
        ce = top_iso.add_atom("CE", md.element.carbon, lys)
        nz = top_iso.add_atom("NZ", md.element.nitrogen, lys)
        top_iso.add_bond(ce, nz)
        gly = top_iso.add_residue("GLY", ch_iso, resSeq=76)
        ca_g = top_iso.add_atom("CA", md.element.carbon, gly)
        c_g = top_iso.add_atom("C", md.element.carbon, gly)
        top_iso.add_bond(ca_g, c_g)
        top_iso.add_bond(c_g, nz)
        xyz_iso = np.array(
            [
                [
                    [0.0, 0.0, 0.0],
                    [0.15, 0.0, 0.0],
                    [0.15 + iso_dist_nm + 0.15, 0.0, 0.0],
                    [0.15 + iso_dist_nm, 0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        )
        view_iso = MolView.from_mdtraj(md.Trajectory(xyz_iso, top_iso), preload=True)
        try:
            _, pairs = _decode_bonds(view_iso._source["model"]["data"])
            assert (nz.index, c_g.index) in pairs
        finally:
            view_iso.close()

    # 7. Explicitly ordered/typed bonds (bond.order = 1) across a gap are preserved.
    top_ord, c_ord, n_ord = _make_dipeptide_topology(
        "ALA", 10, "GLY", 15, standard_bonds=False
    )
    a = top_ord._atoms
    top_ord.add_bond(a[0], a[1], order=1)
    top_ord.add_bond(a[1], a[2], order=1)
    top_ord.add_bond(a[3], a[4], order=1)
    top_ord.add_bond(a[4], a[5], order=1)
    top_ord.add_bond(a[c_ord], a[n_ord], order=1)
    view_ord = MolView.from_mdtraj(md.Trajectory(xyz_gap, top_ord), preload=True)
    try:
        hdr, pairs = _decode_bonds(view_ord._source["model"]["data"])
        assert (c_ord, n_ord) in pairs
        assert hdr["bond_count"] == 5
    finally:
        view_ord.close()


def test_filter_bogus_inter_residue_op3_p_and_preserve_intra_op3_p():
    top = md.Topology()
    ch = top.add_chain(chain_id="A")

    g1 = top.add_residue("G", ch, resSeq=1)
    g1_p = top.add_atom("P", md.element.phosphorus, g1)
    g1_op1 = top.add_atom("OP1", md.element.oxygen, g1)
    g1_op2 = top.add_atom("OP2", md.element.oxygen, g1)
    g1_op3 = top.add_atom("OP3", md.element.oxygen, g1)
    g1_o5 = top.add_atom("O5'", md.element.oxygen, g1)
    g1_c5 = top.add_atom("C5'", md.element.carbon, g1)
    g1_c4 = top.add_atom("C4'", md.element.carbon, g1)
    g1_c3 = top.add_atom("C3'", md.element.carbon, g1)
    g1_o3 = top.add_atom("O3'", md.element.oxygen, g1)

    c2 = top.add_residue("C", ch, resSeq=2)
    c2_p = top.add_atom("P", md.element.phosphorus, c2)
    c2_op1 = top.add_atom("OP1", md.element.oxygen, c2)
    c2_op2 = top.add_atom("OP2", md.element.oxygen, c2)
    c2_o5 = top.add_atom("O5'", md.element.oxygen, c2)
    c2_c5 = top.add_atom("C5'", md.element.carbon, c2)
    c2_c4 = top.add_atom("C4'", md.element.carbon, c2)
    c2_c3 = top.add_atom("C3'", md.element.carbon, c2)
    c2_o3 = top.add_atom("O3'", md.element.oxygen, c2)

    top.create_standard_bonds()
    raw_pairs = {
        (min(b[0].index, b[1].index), max(b[0].index, b[1].index)) for b in top.bonds
    }
    # Confirm MDTraj's residues.xml typo created G1.OP3-C2.P AND intra G1.OP3-G1.P.
    assert (g1_op3.index, c2_p.index) in raw_pairs
    assert (g1_p.index, g1_op3.index) in raw_pairs
    assert (g1_o3.index, c2_p.index) not in raw_pairs
    assert g1_op1.index == 1 and g1_op2.index == 2 and g1_o5.index == 4
    assert g1_c5.index == 5 and g1_c4.index == 6 and g1_c3.index == 7
    assert c2_op1.index == 10 and c2_op2.index == 11 and c2_o5.index == 12
    assert (
        c2_c5.index == 13
        and c2_c4.index == 14
        and c2_c3.index == 15
        and c2_o3.index == 16
    )

    # G1.OP3-G1.P = 1.52 A (0.152 nm), G1.OP3-C2.P = 5.5 A (0.55 nm), G1.O3'-C2.P = 1.60 A.
    xyz = np.array(
        [
            [
                [0.000, 0.000, 0.000],  # G1.P
                [0.000, 0.148, 0.000],  # G1.OP1
                [0.000, -0.148, 0.000],  # G1.OP2
                [-0.152, 0.000, 0.000],  # G1.OP3 (1.52 A from G1.P)
                [0.160, 0.000, 0.000],  # G1.O5'
                [0.240, 0.100, 0.000],  # G1.C5'
                [0.240, 0.250, 0.000],  # G1.C4'
                [0.240, 0.400, 0.000],  # G1.C3'
                [0.398, 0.400, 0.000],  # G1.O3'
                [0.398, 0.000, 0.000],  # C2.P (0.550 nm = 5.5 A from G1.OP3)
                [0.398, 0.148, 0.000],  # C2.OP1
                [0.398, -0.148, 0.000],  # C2.OP2
                [0.558, 0.000, 0.000],  # C2.O5'
                [0.650, 0.100, 0.000],  # C2.C5'
                [0.650, 0.250, 0.000],  # C2.C4'
                [0.650, 0.400, 0.000],  # C2.C3'
                [0.790, 0.400, 0.000],  # C2.O3'
            ]
        ],
        dtype=np.float32,
    )
    view = MolView.from_mdtraj(md.Trajectory(xyz, top), preload=True)
    try:
        hdr, pairs = _decode_bonds(view._source["model"]["data"])
        assert (g1_op3.index, c2_p.index) not in pairs
        assert (g1_p.index, g1_op3.index) in pairs
        assert hdr["bond_count"] == len(raw_pairs) - 1
        assert hdr["bonds_complete"] is False
    finally:
        view.close()


def test_detect_missing_disulfide_and_covalent_bonds_pdbx_style():
    # 1. Missing CYS.SG-CYS.SG disulfide (2.04 A, no HG) -> bonds_complete=False;
    #    with HG present (or explicit SG-SG bond, or only one CYS shown) -> bonds_complete omitted.
    def _build_cys_pair(*, with_hg: bool, with_ss_bond: bool):
        top = md.Topology()
        ch = top.add_chain(chain_id="A")
        sgs = []
        for seq in (10, 42):
            r = top.add_residue("CYS", ch, resSeq=seq)
            cb = top.add_atom("CB", md.element.carbon, r)
            sg = top.add_atom("SG", md.element.sulfur, r)
            top.add_bond(cb, sg)
            if with_hg:
                hg = top.add_atom("HG", md.element.hydrogen, r)
                top.add_bond(sg, hg)
            sgs.append(sg)
        if with_ss_bond:
            top.add_bond(sgs[0], sgs[1])
        if with_hg:
            xyz = np.array(
                [
                    [
                        [-0.180, 0.0, 0.0],
                        [0.000, 0.0, 0.0],
                        [0.000, 0.133, 0.0],
                        [0.384, 0.0, 0.0],
                        [0.204, 0.0, 0.0],  # 2.04 A from first SG
                        [0.204, -0.133, 0.0],
                    ]
                ],
                dtype=np.float32,
            )
        else:
            xyz = np.array(
                [
                    [
                        [-0.180, 0.0, 0.0],
                        [0.000, 0.0, 0.0],
                        [0.384, 0.0, 0.0],
                        [0.204, 0.0, 0.0],  # 2.04 A from first SG
                    ]
                ],
                dtype=np.float32,
            )
        return md.Trajectory(xyz, top)

    v_ss_miss = MolView.from_mdtraj(
        _build_cys_pair(with_hg=False, with_ss_bond=False), preload=True
    )
    try:
        assert (
            _amtp_header(v_ss_miss._source["model"]["data"])["bonds_complete"] is False
        )
    finally:
        v_ss_miss.close()

    v_ss_hg = MolView.from_mdtraj(
        _build_cys_pair(with_hg=True, with_ss_bond=False), preload=True
    )
    try:
        assert "bonds_complete" not in _amtp_header(v_ss_hg._source["model"]["data"])
    finally:
        v_ss_hg.close()

    v_ss_bonded = MolView.from_mdtraj(
        _build_cys_pair(with_hg=False, with_ss_bond=True), preload=True
    )
    try:
        assert "bonds_complete" not in _amtp_header(
            v_ss_bonded._source["model"]["data"]
        )
    finally:
        v_ss_bonded.close()

    # Subsetting to only one CYS residue keeps check strictly scoped to shown residues.
    v_ss_sub = MolView.from_mdtraj(
        _build_cys_pair(with_hg=False, with_ss_bond=False),
        atom_indices=[0, 1],
        preload=True,
    )
    try:
        assert "bonds_complete" not in _amtp_header(v_ss_sub._source["model"]["data"])
    finally:
        v_ss_sub.close()

    # 2. Missing consecutive modified-AA (CRO, MSE) covalent link at 1.33 A -> bonds_complete=False.
    for mod_name in ("CRO", "MSE"):
        top_mod = md.Topology()
        ch_m = top_mod.add_chain(chain_id="A")
        ala = top_mod.add_residue("ALA", ch_m, resSeq=1)
        n1 = top_mod.add_atom("N", md.element.nitrogen, ala)
        ca1 = top_mod.add_atom("CA", md.element.carbon, ala)
        c1 = top_mod.add_atom("C", md.element.carbon, ala)
        top_mod.add_bond(n1, ca1)
        top_mod.add_bond(ca1, c1)

        mod = top_mod.add_residue(mod_name, ch_m, resSeq=2)
        n2 = top_mod.add_atom("N", md.element.nitrogen, mod)
        ca2 = top_mod.add_atom("CA", md.element.carbon, mod)
        c2 = top_mod.add_atom("C", md.element.carbon, mod)
        top_mod.add_bond(n2, ca2)
        top_mod.add_bond(ca2, c2)

        xyz_mod = np.array(
            [
                [
                    [0.000, 0.0, 0.0],
                    [0.145, 0.0, 0.0],
                    [0.290, 0.0, 0.0],
                    [0.423, 0.0, 0.0],  # 1.33 A from ALA.C
                    [0.568, 0.0, 0.0],
                    [0.713, 0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        )
        v_mod = MolView.from_mdtraj(md.Trajectory(xyz_mod, top_mod), preload=True)
        try:
            assert (
                _amtp_header(v_mod._source["model"]["data"])["bonds_complete"] is False
            )
        finally:
            v_mod.close()

        top_mod.add_bond(c1, n2)
        v_mod_ok = MolView.from_mdtraj(md.Trajectory(xyz_mod, top_mod), preload=True)
        try:
            assert "bonds_complete" not in _amtp_header(
                v_mod_ok._source["model"]["data"]
            )
        finally:
            v_mod_ok.close()

    # 3. Missing cyclic termini (CYS1.N-VAL29.C at 1.33 A) -> bonds_complete=False.
    top_cyc = md.Topology()
    ch_cyc = top_cyc.add_chain(chain_id="A")
    rs = []
    for seq, nm in [(1, "ALA"), (2, "GLY"), (29, "VAL")]:
        r = top_cyc.add_residue(nm, ch_cyc, resSeq=seq)
        top_cyc.add_atom("N", md.element.nitrogen, r)
        top_cyc.add_atom("CA", md.element.carbon, r)
        top_cyc.add_atom("C", md.element.carbon, r)
        rs.append(r)
    top_cyc.create_standard_bonds()
    xyz_cyc = np.array(
        [
            [
                [0.000, 0.000, 0.0],
                [0.145, 0.000, 0.0],
                [0.290, 0.000, 0.0],
                [0.350, 0.120, 0.0],
                [0.250, 0.250, 0.0],
                [0.150, 0.300, 0.0],
                [0.050, 0.250, 0.0],
                [0.000, 0.200, 0.0],
                [0.000, 0.133, 0.0],  # 1.33 A from ALA1.N
            ]
        ],
        dtype=np.float32,
    )
    v_cyc_miss = MolView.from_mdtraj(md.Trajectory(xyz_cyc, top_cyc), preload=True)
    try:
        assert (
            _amtp_header(v_cyc_miss._source["model"]["data"])["bonds_complete"] is False
        )
    finally:
        v_cyc_miss.close()

    top_cyc_bonded = top_cyc.copy()
    top_cyc_bonded.add_bond(
        top_cyc_bonded.residue(2).atom("C"), top_cyc_bonded.residue(0).atom("N")
    )
    v_cyc_ok = MolView.from_mdtraj(md.Trajectory(xyz_cyc, top_cyc_bonded), preload=True)
    try:
        assert "bonds_complete" not in _amtp_header(v_cyc_ok._source["model"]["data"])
    finally:
        v_cyc_ok.close()

    # 4. Isolated non-standard glycan/covalent inhibitor (NAG touching ASN.ND2 at 1.45 A)
    #    -> bonds_complete=False (including with reordered atom_indices);
    #    clean bonded protein + non-covalent ligand (> 3.0 A) + metal + water -> omitted.
    top_gly = md.Topology()
    ch_p = top_gly.add_chain(chain_id="A")
    asn = top_gly.add_residue("ASN", ch_p, resSeq=10)
    cg = top_gly.add_atom("CG", md.element.carbon, asn)
    nd2 = top_gly.add_atom("ND2", md.element.nitrogen, asn)
    top_gly.add_bond(cg, nd2)

    ch_g = top_gly.add_chain(chain_id="B")
    nag = top_gly.add_residue("NAG", ch_g, resSeq=1)
    c1_nag = top_gly.add_atom("C1", md.element.carbon, nag)
    c2_nag = top_gly.add_atom("C2", md.element.carbon, nag)
    top_gly.add_bond(c1_nag, c2_nag)

    xyz_cov = np.array(
        [
            [
                [0.000, 0.0, 0.0],
                [0.133, 0.0, 0.0],  # ASN.ND2
                [0.278, 0.0, 0.0],  # NAG.C1 (1.45 A from ASN.ND2)
                [0.430, 0.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    v_cov = MolView.from_mdtraj(md.Trajectory(xyz_cov, top_gly), preload=True)
    try:
        assert _amtp_header(v_cov._source["model"]["data"])["bonds_complete"] is False
    finally:
        v_cov.close()

    v_cov_reordered = MolView.from_mdtraj(
        md.Trajectory(xyz_cov, top_gly), atom_indices=[3, 1, 2, 0], preload=True
    )
    try:
        assert (
            _amtp_header(v_cov_reordered._source["model"]["data"])["bonds_complete"]
            is False
        )
    finally:
        v_cov_reordered.close()

    top_clean = md.Topology()
    ch_prot = top_clean.add_chain(chain_id="A")
    ala = top_clean.add_residue("ALA", ch_prot, resSeq=1)
    top_clean.add_atom("N", md.element.nitrogen, ala)
    top_clean.add_atom("CA", md.element.carbon, ala)
    top_clean.add_atom("C", md.element.carbon, ala)
    gly = top_clean.add_residue("GLY", ch_prot, resSeq=2)
    top_clean.add_atom("N", md.element.nitrogen, gly)
    top_clean.add_atom("CA", md.element.carbon, gly)
    top_clean.add_atom("C", md.element.carbon, gly)
    top_clean.create_standard_bonds()

    ch_lig = top_clean.add_chain(chain_id="B")
    lig = top_clean.add_residue("LIG", ch_lig, resSeq=1)
    l1 = top_clean.add_atom("C1", md.element.carbon, lig)
    l2 = top_clean.add_atom("O1", md.element.oxygen, lig)
    top_clean.add_bond(l1, l2)
    ch_zn = top_clean.add_chain(chain_id="C")
    zn_res = top_clean.add_residue("ZN", ch_zn, resSeq=1)
    top_clean.add_atom("ZN", md.element.zinc, zn_res)
    ch_w = top_clean.add_chain(chain_id="D")
    hoh = top_clean.add_residue("HOH", ch_w, resSeq=1)
    wo = top_clean.add_atom("O", md.element.oxygen, hoh)
    wh1 = top_clean.add_atom("H1", md.element.hydrogen, hoh)
    wh2 = top_clean.add_atom("H2", md.element.hydrogen, hoh)
    top_clean.add_bond(wo, wh1)
    top_clean.add_bond(wo, wh2)

    xyz_clean = np.array(
        [
            [
                [0.000, 0.00, 0.0],
                [0.145, 0.00, 0.0],
                [0.290, 0.00, 0.0],
                [0.423, 0.00, 0.0],
                [0.568, 0.00, 0.0],
                [0.713, 0.00, 0.0],
                [1.100, 0.00, 0.0],  # > 3.8 A from protein -> non-covalent ligand
                [1.225, 0.00, 0.0],
                [1.225, 0.18, 0.0],  # ZN coordinating LIG.O1 at 1.8 A (metals ignored)
                [1.225, -0.17, 0.0],  # close HOH (waters ignored)
                [1.300, -0.22, 0.0],
                [1.150, -0.22, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    v_clean = MolView.from_mdtraj(md.Trajectory(xyz_clean, top_clean), preload=True)
    try:
        assert "bonds_complete" not in _amtp_header(v_clean._source["model"]["data"])
    finally:
        v_clean.close()

    # 5. Zero-coordinate fixtures stay unaffected (bonds_complete omitted).
    for zero_top in (
        _build_cys_pair(with_hg=False, with_ss_bond=False).topology,
        top_cyc,
        top_gly,
    ):
        v_zero = MolView.from_mdtraj(
            md.Trajectory(
                np.zeros((1, zero_top.n_atoms, 3), dtype=np.float32), zero_top
            ),
            preload=True,
        )
        try:
            assert "bonds_complete" not in _amtp_header(v_zero._source["model"]["data"])
        finally:
            v_zero.close()


def test_many_isolated_lipids_still_detect_covalent_glycan():
    def _build_membrane_with_nag(*, nag_covalent: bool):
        top = md.Topology()
        ch_p = top.add_chain(chain_id="A")
        asn = top.add_residue("ASN", ch_p, resSeq=1)
        cg = top.add_atom("CG", md.element.carbon, asn)
        nd2 = top.add_atom("ND2", md.element.nitrogen, asn)
        top.add_bond(cg, nd2)

        ch_g = top.add_chain(chain_id="B")
        nag = top.add_residue("NAG", ch_g, resSeq=101)
        c1 = top.add_atom("C1", md.element.carbon, nag)
        c2 = top.add_atom("C2", md.element.carbon, nag)
        top.add_bond(c1, c2)

        ch_l = top.add_chain(chain_id="L")
        n_lipids = 250
        for k in range(n_lipids):
            rl = top.add_residue("POPC", ch_l, resSeq=k + 1)
            la = top.add_atom("P", md.element.phosphorus, rl)
            lb = top.add_atom("N", md.element.nitrogen, rl)
            top.add_bond(la, lb)

        xyz = np.zeros((1, top.n_atoms, 3), dtype=np.float32)
        xyz[0, 0] = [0.0, 0.0, 0.0]
        xyz[0, 1] = [0.133, 0.0, 0.0]
        if nag_covalent:
            xyz[0, 2] = [0.275, 0.0, 0.0]  # 0.142 nm from ASN.ND2
            xyz[0, 3] = [0.425, 0.0, 0.0]
        else:
            xyz[0, 2] = [2.0, 0.0, 0.0]
            xyz[0, 3] = [2.15, 0.0, 0.0]
        for k in range(n_lipids):
            bx = 10.0 + (k % 25) * 1.0
            by = 10.0 + (k // 25) * 1.0
            xyz[0, 4 + 2 * k] = [bx, by, 0.0]
            xyz[0, 4 + 2 * k + 1] = [bx + 0.15, by, 0.0]
        return md.Trajectory(xyz, top)

    v_cov = MolView.from_mdtraj(
        _build_membrane_with_nag(nag_covalent=True), preload=True
    )
    try:
        assert _amtp_header(v_cov._source["model"]["data"])["bonds_complete"] is False
    finally:
        v_cov.close()

    v_noncov = MolView.from_mdtraj(
        _build_membrane_with_nag(nag_covalent=False), preload=True
    )
    try:
        assert "bonds_complete" not in _amtp_header(v_noncov._source["model"]["data"])
    finally:
        v_noncov.close()


def test_valid_coords_and_nan_atom_hardening_for_covalent_detection():
    # 1. 64 leading zero-coord atoms OR early NaN at atom 0 must still detect a disulfide at atoms 65-67.
    top = md.Topology()
    ch_w = top.add_chain(chain_id="W")
    for k in range(32):
        rw = top.add_residue("HOH", ch_w, resSeq=k + 1)
        o = top.add_atom("O", md.element.oxygen, rw)
        h = top.add_atom("H1", md.element.hydrogen, rw)
        top.add_bond(o, h)
    ch_p = top.add_chain(chain_id="A")
    c1 = top.add_residue("CYS", ch_p, resSeq=1)
    cb1 = top.add_atom("CB", md.element.carbon, c1)
    sg1 = top.add_atom("SG", md.element.sulfur, c1)
    top.add_bond(cb1, sg1)
    c2 = top.add_residue("CYS", ch_p, resSeq=2)
    cb2 = top.add_atom("CB", md.element.carbon, c2)
    sg2 = top.add_atom("SG", md.element.sulfur, c2)
    top.add_bond(cb2, sg2)

    xyz_zeros = np.zeros((1, top.n_atoms, 3), dtype=np.float32)
    xyz_zeros[0, 64] = [1.0, 0.0, 0.0]
    xyz_zeros[0, 65] = [1.18, 0.0, 0.0]
    xyz_zeros[0, 66] = [1.56, 0.0, 0.0]
    xyz_zeros[0, 67] = [1.385, 0.0, 0.0]  # 0.205 nm from SG1
    v_zeros = MolView.from_mdtraj(md.Trajectory(xyz_zeros, top), preload=True)
    try:
        assert _amtp_header(v_zeros._source["model"]["data"])["bonds_complete"] is False
    finally:
        v_zeros.close()

    xyz_nan0 = xyz_zeros.copy()
    for i in range(64):
        xyz_nan0[0, i] = [i * 0.3, 1.0, 0.0]
    xyz_nan0[0, 0, 0] = np.nan
    v_nan0 = MolView.from_mdtraj(md.Trajectory(xyz_nan0, top), preload=True)
    try:
        assert _amtp_header(v_nan0._source["model"]["data"])["bonds_complete"] is False
    finally:
        v_nan0.close()

    # 2. Single NaN atom inside NAG must not poison NAG's bbox and hide its covalent link to ASN.ND2.
    top_g = md.Topology()
    ch_a = top_g.add_chain(chain_id="A")
    asn = top_g.add_residue("ASN", ch_a, resSeq=1)
    cg = top_g.add_atom("CG", md.element.carbon, asn)
    nd2 = top_g.add_atom("ND2", md.element.nitrogen, asn)
    top_g.add_bond(cg, nd2)
    ch_b = top_g.add_chain(chain_id="B")
    nag = top_g.add_residue("NAG", ch_b, resSeq=101)
    nag_c1 = top_g.add_atom("C1", md.element.carbon, nag)
    nag_c2 = top_g.add_atom("C2", md.element.carbon, nag)
    nag_o6 = top_g.add_atom("O6", md.element.oxygen, nag)
    top_g.add_bond(nag_c1, nag_c2)
    top_g.add_bond(nag_c2, nag_o6)

    xyz_g = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [0.133, 0.0, 0.0],
                [0.275, 0.0, 0.0],  # 0.142 nm from ASN.ND2
                [0.425, 0.0, 0.0],
                [np.nan, 0.0, 0.0],  # disordered NaN atom in NAG
            ]
        ],
        dtype=np.float32,
    )
    v_gnan = MolView.from_mdtraj(md.Trajectory(xyz_g, top_g), preload=True)
    try:
        assert _amtp_header(v_gnan._source["model"]["data"])["bonds_complete"] is False
    finally:
        v_gnan.close()


def test_cyclic_peptide_with_trailing_water_and_ion_on_same_chain():
    for trailing in (("HOH",), ("ZN",), ("HOH", "ZN")):
        top = md.Topology()
        ch = top.add_chain(chain_id="A")
        backbone = []
        for k in range(4):
            rk = top.add_residue("ALA", ch, resSeq=k + 1)
            nk = top.add_atom("N", md.element.nitrogen, rk)
            ck = top.add_atom("C", md.element.carbon, rk)
            top.add_bond(nk, ck)
            backbone.append((nk, ck))
        for k in range(3):
            top.add_bond(backbone[k][1], backbone[k + 1][0])
        for offset, kind in enumerate(trailing, start=100):
            if kind == "HOH":
                rw = top.add_residue("HOH", ch, resSeq=offset)
                wo = top.add_atom("O", md.element.oxygen, rw)
                wh = top.add_atom("H1", md.element.hydrogen, rw)
                top.add_bond(wo, wh)
            else:
                rz = top.add_residue("ZN", ch, resSeq=offset)
                top.add_atom("ZN", md.element.zinc, rz)

        xyz = np.zeros((1, top.n_atoms, 3), dtype=np.float32)
        pts = [
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.38, 0.0, 0.0],
            [0.38, 0.25, 0.0],
            [0.38, 0.38, 0.0],
            [0.13, 0.38, 0.0],
            [0.0, 0.38, 0.0],
            [0.0, 0.133, 0.0],  # 0.133 nm from N0
        ]
        for i, p in enumerate(pts):
            xyz[0, i] = p
        for i in range(8, top.n_atoms):
            xyz[0, i] = [5.0 + i * 0.1, 5.0, 5.0]

        v_miss = MolView.from_mdtraj(md.Trajectory(xyz, top), preload=True)
        try:
            assert (
                _amtp_header(v_miss._source["model"]["data"])["bonds_complete"] is False
            )
        finally:
            v_miss.close()

        top_closed = top.copy()
        top_closed.add_bond(
            top_closed.residue(3).atom("C"), top_closed.residue(0).atom("N")
        )
        v_closed = MolView.from_mdtraj(md.Trajectory(xyz, top_closed), preload=True)
        try:
            assert "bonds_complete" not in _amtp_header(
                v_closed._source["model"]["data"]
            )
        finally:
            v_closed.close()


def test_out_of_order_residues_and_corrupted_gapped_atom_index():
    # 1. Reordered topology._residues must never scramble seq_ids, comp_ids, or chain_ids.
    top_perm = md.Topology()
    ca = top_perm.add_chain(chain_id="A")
    cb = top_perm.add_chain(chain_id="B")
    ra0 = top_perm.add_residue("ALA", ca, resSeq=1)
    aa0 = top_perm.add_atom("CA", md.element.carbon, ra0)
    ra1 = top_perm.add_residue("GLY", ca, resSeq=2)
    aa1 = top_perm.add_atom("CA", md.element.carbon, ra1)
    rb0 = top_perm.add_residue("VAL", cb, resSeq=100)
    top_perm.add_atom("CA", md.element.carbon, rb0)
    top_perm.add_bond(aa0, aa1)
    top_perm._residues = [rb0, ra1, ra0]

    traj_perm = md.Trajectory(
        np.array(
            [[[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [5.0, 0.0, 0.0]]], dtype=np.float32
        ),
        top_perm,
    )
    v_perm = MolView.from_mdtraj(traj_perm, preload=True)
    try:
        decoded = _decode_topology_columns(v_perm._source["model"]["data"])
        assert decoded["seq_ids"] == [1, 2, 100]
        assert decoded["comp_ids"] == ["ALA", "GLY", "VAL"]
        assert decoded["chain_ids"] == ["A", "A", "B"]
    finally:
        v_perm.close()

    # 2. Corrupted gapped atom.index values remap cleanly via object identity instead of IndexError.
    top_gap, _, _ = _make_dipeptide_topology("ALA", 10, "GLY", 20)
    for a in top_gap._atoms:
        a.index += 10
    xyz_gap = np.array(
        [
            [
                [0.000, 0.0, 0.0],
                [0.145, 0.0, 0.0],
                [0.290, 0.0, 0.0],
                [1.090, 0.0, 0.0],  # 0.80 nm bogus missing-loop C-N
                [1.235, 0.0, 0.0],
                [1.380, 0.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    v_gap = MolView.from_mdtraj(md.Trajectory(xyz_gap, top_gap), preload=True)
    try:
        hdr, pairs = _decode_bonds(v_gap._source["model"]["data"])
        assert hdr["bond_count"] == 4
        assert (2, 3) not in pairs
    finally:
        v_gap.close()

    # 3. Corrupted bond referencing a foreign Atom not in topology._atoms raises clean ValueError.
    foreign_top = md.Topology()
    f_ch = foreign_top.add_chain(chain_id="Z")
    f_res = foreign_top.add_residue("ALA", f_ch, resSeq=99)
    f_atom = foreign_top.add_atom("CA", md.element.carbon, f_res)
    f_atom.index = 999

    bad_top = md.Topology()
    b_ch = bad_top.add_chain(chain_id="A")
    b_res = bad_top.add_residue("ALA", b_ch, resSeq=1)
    b_a0 = bad_top.add_atom("N", md.element.nitrogen, b_res)
    bad_top.add_atom("CA", md.element.carbon, b_res)
    bad_top.add_bond(b_a0, f_atom)
    bad_traj = md.Trajectory(
        np.array([[[0.0, 0.0, 0.0], [0.15, 0.0, 0.0]]], dtype=np.float32), bad_top
    )
    with pytest.raises(ValueError, match="outside the trajectory"):
        MolView.from_mdtraj(bad_traj, preload=True)


def test_nucleic_check_avoids_ru_ions_free_nucleobases_and_amber_strand_breaks():
    # 1. Two consecutive 1-atom RU ions (RU 501, RU 502) in the same chain stay complete.
    top_ru = md.Topology()
    ch = top_ru.add_chain(chain_id="A")
    ala1 = top_ru.add_residue("ALA", ch, resSeq=1)
    n1 = top_ru.add_atom("N", md.element.nitrogen, ala1)
    ca1 = top_ru.add_atom("CA", md.element.carbon, ala1)
    top_ru.add_bond(n1, ca1)
    ru1 = top_ru.add_residue("RU", ch, resSeq=501)
    top_ru.add_atom("RU", md.element.ruthenium, ru1)
    ru2 = top_ru.add_residue("RU", ch, resSeq=502)
    top_ru.add_atom("RU", md.element.ruthenium, ru2)
    xyz_ru = np.array(
        [[[0.0, 0.0, 0.0], [0.145, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]]],
        dtype=np.float32,
    )
    v_ru = MolView.from_mdtraj(md.Trajectory(xyz_ru, top_ru), preload=True)
    try:
        assert "bonds_complete" not in _amtp_header(v_ru._source["model"]["data"])
    finally:
        v_ru.close()

    # 2. Consecutive free nucleobase ligands (ADE 501, ADE 502) lacking O3'/P stay complete.
    top_ade = md.Topology()
    ch_a = top_ade.add_chain(chain_id="A")
    ala = top_ade.add_residue("ALA", ch_a, resSeq=1)
    top_ade.add_bond(
        top_ade.add_atom("N", md.element.nitrogen, ala),
        top_ade.add_atom("CA", md.element.carbon, ala),
    )
    for seq in (501, 502):
        ade = top_ade.add_residue("ADE", ch_a, resSeq=seq)
        top_ade.add_bond(
            top_ade.add_atom("N9", md.element.nitrogen, ade),
            top_ade.add_atom("C8", md.element.carbon, ade),
        )
    xyz_ade = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [0.145, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [2.14, 0.0, 0.0],
                [3.0, 0.0, 0.0],
                [3.14, 0.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    v_ade = MolView.from_mdtraj(md.Trajectory(xyz_ade, top_ade), preload=True)
    try:
        assert "bonds_complete" not in _amtp_header(v_ade._source["model"]["data"])
    finally:
        v_ade.close()

    # 3. Single-chain AMBER dsDNA (DA5 1 - DT3 2 | DA5 3 - DT3 4) with 3'->5' strand break
    #    stays complete even if the 5'-terminal DA5 carries a 5'-phosphate P atom.
    top_dna = md.Topology()
    ch_d = top_dna.add_chain(chain_id="A")
    da5_1 = top_dna.add_residue("DA5", ch_d, resSeq=1)
    c4_1 = top_dna.add_atom("C4'", md.element.carbon, da5_1)
    o3_1 = top_dna.add_atom("O3'", md.element.oxygen, da5_1)
    dt3_2 = top_dna.add_residue("DT3", ch_d, resSeq=2)
    p_2 = top_dna.add_atom("P", md.element.phosphorus, dt3_2)
    o3_2 = top_dna.add_atom("O3'", md.element.oxygen, dt3_2)
    da5_3 = top_dna.add_residue("DA5", ch_d, resSeq=3)
    p_3 = top_dna.add_atom("P", md.element.phosphorus, da5_3)
    o3_3 = top_dna.add_atom("O3'", md.element.oxygen, da5_3)
    dt3_4 = top_dna.add_residue("DT3", ch_d, resSeq=4)
    p_4 = top_dna.add_atom("P", md.element.phosphorus, dt3_4)
    o3_4 = top_dna.add_atom("O3'", md.element.oxygen, dt3_4)
    for a, b in [
        (c4_1, o3_1),
        (o3_1, p_2),
        (p_2, o3_2),
        (p_3, o3_3),
        (o3_3, p_4),
        (p_4, o3_4),
    ]:
        top_dna.add_bond(a, b)
    xyz_dna = np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [0.15, 0.0, 0.0],
                [0.31, 0.0, 0.0],
                [0.46, 0.0, 0.0],
                [0.0, 2.0, 0.0],
                [0.15, 2.0, 0.0],
                [0.31, 2.0, 0.0],
                [0.46, 2.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    v_dna = MolView.from_mdtraj(md.Trajectory(xyz_dna, top_dna), preload=True)
    try:
        assert "bonds_complete" not in _amtp_header(v_dna._source["model"]["data"])
    finally:
        v_dna.close()


def test_cys_hg1_and_covalent_check_thresholds_vs_crystallographic_clashes():
    # 1. Reduced CYS pair with CHARMM/GROMACS thiol hydrogen HG1 at SG-SG=2.40 A stays complete.
    top_hg1 = md.Topology()
    ch = top_hg1.add_chain(chain_id="A")
    for seq in (1, 10):
        r = top_hg1.add_residue("CYS", ch, resSeq=seq)
        cb = top_hg1.add_atom("CB", md.element.carbon, r)
        sg = top_hg1.add_atom("SG", md.element.sulfur, r)
        hg1 = top_hg1.add_atom("HG1", md.element.hydrogen, r)
        top_hg1.add_bond(cb, sg)
        top_hg1.add_bond(sg, hg1)
    xyz_hg1 = np.array(
        [
            [
                [-0.18, 0.0, 0.0],
                [0.00, 0.0, 0.0],
                [0.00, 0.13, 0.0],
                [0.42, 0.0, 0.0],
                [0.24, 0.0, 0.0],  # 2.40 A from first SG
                [0.24, -0.13, 0.0],
            ]
        ],
        dtype=np.float32,
    )
    v_hg1 = MolView.from_mdtraj(md.Trajectory(xyz_hg1, top_hg1), preload=True)
    try:
        assert "bonds_complete" not in _amtp_header(v_hg1._source["model"]["data"])
    finally:
        v_hg1.close()

    # 2. Crystallographic partial-occupancy overlaps & unminimized lipid clashes stay complete:
    #    - SO4.O4-GLU.OE1 (1.28 A O-O)
    #    - EOH.C2-SER.OG (1.74 A C-O)
    #    - POPC-POPC (1.85 A C-C)
    #    - Generic non-buffer LIG with 1.28 A O-O, 1.28 A N-N, or 1.74 A C-O (> 1.62 A)
    def _build_two_res_contact(
        r1_name,
        a1_spec,
        r2_name,
        a2_spec,
        dist_nm,
        *,
        same_chain=False,
    ):
        top = md.Topology()
        ch1 = top.add_chain(chain_id="A")
        ch2 = ch1 if same_chain else top.add_chain(chain_id="B")
        res1 = top.add_residue(r1_name, ch1, resSeq=1)
        a1a = top.add_atom(a1_spec[0][0], a1_spec[0][1], res1)
        a1b = top.add_atom(a1_spec[1][0], a1_spec[1][1], res1)
        top.add_bond(a1a, a1b)
        res2 = top.add_residue(r2_name, ch2, resSeq=2)
        a2a = top.add_atom(a2_spec[0][0], a2_spec[0][1], res2)
        a2b = top.add_atom(a2_spec[1][0], a2_spec[1][1], res2)
        top.add_bond(a2a, a2b)
        xyz = np.array(
            [
                [
                    [-0.15, 0.0, 0.0],
                    [0.00, 0.0, 0.0],
                    [dist_nm, 0.0, 0.0],
                    [dist_nm + 0.15, 0.0, 0.0],
                ]
            ],
            dtype=np.float32,
        )
        return md.Trajectory(xyz, top)

    false_positive_cases = [
        (
            "GLU",
            [("CD", md.element.carbon), ("OE1", md.element.oxygen)],
            "SO4",
            [("O4", md.element.oxygen), ("S", md.element.sulfur)],
            0.128,
            False,
        ),
        (
            "SER",
            [("CB", md.element.carbon), ("OG", md.element.oxygen)],
            "EOH",
            [("C2", md.element.carbon), ("C1", md.element.carbon)],
            0.174,
            False,
        ),
        (
            "POPC",
            [("C1", md.element.carbon), ("C2", md.element.carbon)],
            "POPC",
            [("C1", md.element.carbon), ("C2", md.element.carbon)],
            0.185,
            True,
        ),
        (
            "GLU",
            [("CD", md.element.carbon), ("OE1", md.element.oxygen)],
            "LIG",
            [("O1", md.element.oxygen), ("C1", md.element.carbon)],
            0.128,
            False,
        ),
        (
            "LYS",
            [("CE", md.element.carbon), ("NZ", md.element.nitrogen)],
            "LIG",
            [("N1", md.element.nitrogen), ("C1", md.element.carbon)],
            0.128,
            False,
        ),
        (
            "SER",
            [("CB", md.element.carbon), ("OG", md.element.oxygen)],
            "LIG",
            [("C2", md.element.carbon), ("C1", md.element.carbon)],
            0.174,
            False,
        ),
    ]
    for r1n, a1s, r2n, a2s, dist_nm, same_ch in false_positive_cases:
        traj_fp = _build_two_res_contact(
            r1n, a1s, r2n, a2s, dist_nm, same_chain=same_ch
        )
        view_fp = MolView.from_mdtraj(traj_fp, preload=True)
        try:
            assert "bonds_complete" not in _amtp_header(
                view_fp._source["model"]["data"]
            ), f"False positive on {r1n}-{r2n} at {dist_nm} nm"
        finally:
            view_fp.close()

    # 3. Genuine missing covalent links still emit bonds_complete=False:
    #    - NAG.C1-ASN.ND2 (1.45 A C-N <= 1.67 A)
    #    - CYS.SG-LIG.C (1.82 A S-C <= 2.01 A)
    #    - Consecutive same-chain LEU.C-CRO.N1 (1.79 A <= 1.85 A)
    true_positive_cases = [
        (
            "ASN",
            [("CG", md.element.carbon), ("ND2", md.element.nitrogen)],
            "NAG",
            [("C1", md.element.carbon), ("C2", md.element.carbon)],
            0.145,
            False,
        ),
        (
            "CYS",
            [("CB", md.element.carbon), ("SG", md.element.sulfur)],
            "LIG",
            [("C1", md.element.carbon), ("C2", md.element.carbon)],
            0.182,
            False,
        ),
        (
            "LEU",
            [("CA", md.element.carbon), ("C", md.element.carbon)],
            "CRO",
            [("N1", md.element.nitrogen), ("CA1", md.element.carbon)],
            0.179,
            True,
        ),
    ]
    for r1n, a1s, r2n, a2s, dist_nm, same_ch in true_positive_cases:
        traj_tp = _build_two_res_contact(
            r1n, a1s, r2n, a2s, dist_nm, same_chain=same_ch
        )
        view_tp = MolView.from_mdtraj(traj_tp, preload=True)
        try:
            assert (
                _amtp_header(view_tp._source["model"]["data"])["bonds_complete"]
                is False
            ), f"Missed covalent link on {r1n}-{r2n} at {dist_nm} nm"
        finally:
            view_tp.close()


def test_mdtraj_single_atom_force_field_ion_elements():
    ion_cases = [
        ("POT", "POT", md.element.phosphorus, "K"),
        ("K+", "K+", md.element.virtual_site, "K"),
        ("SOD", "SOD", md.element.sulfur, "NA"),
        ("NA+", "NA+", md.element.virtual_site, "NA"),
        ("CLA", "CLA", md.element.carbon, "CL"),
        ("CL-", "CL-", md.element.virtual_site, "CL"),
        ("CAL", "CAL", md.element.carbon, "CA"),
        ("CA2", "CA2", md.element.carbon, "CA"),
        ("CA2+", "CA2+", md.element.virtual_site, "CA"),
        ("CES", "CES", md.element.carbon, "CS"),
        ("LIT", "LIT", md.element.virtual_site, "LI"),
        ("RUB", "RUB", md.element.virtual_site, "RB"),
        ("MG2+", "MG2+", md.element.virtual_site, "MG"),
        ("ZN2+", "ZN2+", md.element.virtual_site, "ZN"),
    ]
    top = md.Topology()
    ch_ions = top.add_chain(chain_id="I")
    for seq, (rname, aname, bad_elem, _expected) in enumerate(ion_cases, start=1):
        res = top.add_residue(rname, ch_ions, resSeq=seq)
        top.add_atom(aname, bad_elem, res)
    # Multi-atom CLA cofactor (e.g. Chlorophyll A) must NOT be overridden to CL.
    ch_chl = top.add_chain(chain_id="C")
    chl = top.add_residue("CLA", ch_chl, resSeq=100)
    top.add_atom("MG", md.element.magnesium, chl)
    top.add_atom("C1A", md.element.carbon, chl)

    xyz = np.zeros((1, top.n_atoms, 3), dtype=np.float32)
    traj = md.Trajectory(xyz, top)
    view = MolView.from_mdtraj(traj, preload=True)
    try:
        decoded = _decode_topology_columns(view._source["model"]["data"])
        expected_elems = [exp for _, _, _, exp in ion_cases] + ["MG", "C"]
        assert decoded["elements"] == expected_elems
    finally:
        view.close()

    # Subsetting to 1 atom of multi-atom CLA still keeps its true element ("MG"), not "CL".
    sub_view = MolView.from_mdtraj(traj, atom_indices=[len(ion_cases)], preload=True)
    try:
        sub_decoded = _decode_topology_columns(sub_view._source["model"]["data"])
        assert sub_decoded["elements"] == ["MG"]
    finally:
        sub_view.close()
