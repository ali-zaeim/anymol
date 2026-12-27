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
