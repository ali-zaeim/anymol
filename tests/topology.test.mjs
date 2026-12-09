import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { packRawTopology, TOPOLOGY_FORMAT } from '../js/codec.ts';
import { compileMolstar, installDomStub } from './helpers.mjs';

installDomStub();

const {
    PluginContext, DefaultPluginSpec, Column, BondType, Model,
    trajectoryFromColumnarTopology, loadTrajectoryStructure, CoordinateBackend,
} = await compileMolstar(`
    export { PluginContext } from 'molstar/lib/mol-plugin/context';
    export { DefaultPluginSpec } from 'molstar/lib/mol-plugin/spec';
    export { Column } from 'molstar/lib/mol-data/db';
    export { BondType } from 'molstar/lib/mol-model/structure/model/types';
    export { Model } from 'molstar/lib/mol-model/structure/model/model';
    export { trajectoryFromColumnarTopology } from './playback/topology.ts';
    export { loadTrajectoryStructure } from './playback/coordinate-model.ts';
    export { CoordinateBackend } from './playback/backends.ts';
`);

const syncCtx = { shouldUpdate: false, update: async () => {} };

test('columnar topology builds entities, generated homodimer chains, deduplicated atom IDs, and element guesses', async () => {
    const bytes = packRawTopology({
        atomCount: 8,
        strings: {
            atom_names: ['C', 'CA', 'H', 'N', 'O'],
            comp_ids: ['ALA', 'HOH'],
            elements: ['', 'O'],
        },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([3, 1, 0, 3, 1, 0, 4, 2]) },
            comp_id: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 0, 0, 1, 1]) },
            element: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 0, 0, 1, 0]) },
            seq_id: { dtype: 'i4', data: new Int32Array([10, 10, 10, 1, 1, 1, -5000, -5000]) },
            residue_index: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 1, 1, 1, 2, 2]) },
        },
    });
    const unaligned = new Uint8Array(bytes.byteLength + 1);
    unaligned.set(bytes, 1);
    const traj = await trajectoryFromColumnarTopology(unaligned.subarray(1), syncCtx);
    assert.equal(traj.frameCount, 1);
    const model = traj.representative;
    assert.equal(model.atomicHierarchy.atoms._rowCount, 8);
    assert.ok(Column.isIdentity(model.atomicHierarchy.atomSourceIndex));
    assert.deepEqual(Array.from(model.atomicHierarchy.chains.auth_asym_id.toArray()), ['A', 'B', 'C']);
    assert.deepEqual(Array.from(model.atomicHierarchy.residues.auth_seq_id.toArray()), [10, 1, -5000]);
    assert.deepEqual(
        Array.from(model.atomicHierarchy.atoms.type_symbol.toArray()),
        ['N', 'C', 'C', 'N', 'C', 'C', 'O', 'H'],
    );

    const dupBytes = packRawTopology({
        atomCount: 4,
        strings: { atom_names: ['CA', 'X'], comp_ids: ['<0>'], elements: ['C'], alt_ids: ['', 'A'] },
        scalars: { seq_id: 1, residue_index: 0 },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([0, 0, 1, 1]) },
            alt_id: { dtype: 'u1', data: new Uint8Array([1, 0, 0, 0]) },
        },
    });
    const dupModel = (await trajectoryFromColumnarTopology(dupBytes, syncCtx)).representative;
    assert.deepEqual(Array.from(dupModel.atomicHierarchy.atoms.auth_atom_id.toArray()), ['CA', 'CA', 'X', 'X']);
    assert.deepEqual(Array.from(dupModel.atomicHierarchy.atoms.label_atom_id.toArray()), ['CA', 'CA', 'X', 'X_1']);
    assert.deepEqual(Array.from(dupModel.atomicHierarchy.atoms.auth_comp_id.toArray()), ['<0>', '<0>', '<0>', '<0>']);

    const scalarResBytes = packRawTopology({
        atomCount: 2,
        strings: { atom_names: ['CA', 'O'], comp_ids: ['ALA', 'HOH'] },
        scalars: { residue_index: 0, seq_id: 1 },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([0, 1]) },
            comp_id: { dtype: 'u1', data: new Uint8Array([0, 1]) },
        },
    });
    const scalarResModel = (await trajectoryFromColumnarTopology(scalarResBytes, syncCtx)).representative;
    assert.equal(scalarResModel.atomicHierarchy.residues._rowCount, 2);
    assert.deepEqual(Array.from(scalarResModel.atomicHierarchy.atoms.type_symbol.toArray()), ['C', 'O']);

    const emptyElemBytes = packRawTopology({
        atomCount: 1,
        strings: { atom_names: ['CA'], comp_ids: ['ALA'], elements: [] },
        scalars: { residue_index: 0, seq_id: 1 },
    });
    await assert.rejects(() => trajectoryFromColumnarTopology(emptyElemBytes, syncCtx), /Invalid string table 'elements'/);

    const badDtype = packRawTopology({
        atomCount: 1,
        strings: { atom_names: ['CA'], comp_ids: ['ALA'], elements: ['C'] },
        scalars: { seq_id: 1, residue_index: 0 },
        columns: { atom_name: { dtype: 'i2', data: new Int16Array([-1]) } },
    });
    await assert.rejects(() => trajectoryFromColumnarTopology(badDtype, syncCtx), /Invalid binary topology column/);

    const badBonds = packRawTopology({
        atomCount: 2,
        bondCount: 1,
        strings: { atom_names: ['C'], comp_ids: ['UNK'], elements: ['C'] },
        scalars: { seq_id: 1, residue_index: 0 },
        columns: {
            bond_atom_a: { dtype: 'u1', data: new Uint8Array([0]) },
            bond_atom_b: { dtype: 'u1', data: new Uint8Array([5]) },
        },
    });
    await assert.rejects(() => trajectoryFromColumnarTopology(badBonds, syncCtx), /out of range/);
});

test('columnar topology loads partial StructConn bonds, exhaustive IndexPairBonds, and non-identity atom ordering', async t => {
    const plugin = new PluginContext(DefaultPluginSpec());
    await plugin.init();
    t.after(() => plugin.dispose());

    const partialBytes = packRawTopology({
        atomCount: 6,
        bondCount: 1,
        strings: {
            atom_names: ['C', 'CA', 'N', 'O', 'ZN'],
            comp_ids: ['ALA', 'GLY', 'ZN'],
            elements: ['C', 'N', 'O', 'ZN'],
            chain_ids: ['A', 'B'],
        },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([2, 1, 0, 3, 4, 2]) },
            comp_id: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 2, 1]) },
            element: { dtype: 'u1', data: new Uint8Array([1, 0, 0, 2, 3, 1]) },
            chain_id: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 1, 0]) },
            seq_id: { dtype: 'i2', data: new Int16Array([1, 1, 1, 1, 9, 2]) },
            residue_index: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 1, 2]) },
            b_factor: { dtype: 'f4', data: new Float32Array([10, 11, 12, 13, 20, 30]) },
            occupancy: { dtype: 'f4', data: new Float32Array([1, 1, 1, 1, 0.5, 0.75]) },
            formal_charge: { dtype: 'i2', data: new Int16Array([0, 0, 0, 0, 2, -1]) },
            bond_atom_a: { dtype: 'u1', data: new Uint8Array([4]) },
            bond_atom_b: { dtype: 'u1', data: new Uint8Array([5]) },
            bond_order: { dtype: 'u1', data: new Uint8Array([15]) },
        },
    });
    const frameCoords = new Float32Array([
        0, 1.45, 2.0, 2.0, 5.2, 3.35,
        0, 0, 1.35, 2.55, 1.35, 1.35,
        0, 0, 0, 0, 0, 0,
    ]);
    const source = {
        kind: 'coordinates',
        model: { data: partialBytes, format: TOPOLOGY_FORMAT, binary: true },
        frame_count: 1,
        atom_count: 6,
        frames_data: new Uint8Array(frameCoords.buffer),
        frames_url: null,
    };
    const backend = new CoordinateBackend({ plugin, source, onReady() {}, onError(e) { throw e; } });
    const loaded = await loadTrajectoryStructure(
        plugin,
        { kind: 'data', data: partialBytes, format: TOPOLOGY_FORMAT },
        () => 0,
        backend,
    );
    assert.ok(loaded);
    const struct = plugin.managers.structure.hierarchy.current.structures[0].cell.obj.data;
    const m = struct.models[0];
    assert.equal(Model.isCoarseGrained(m), false);
    assert.deepEqual(Array.from(m.atomicHierarchy.atomSourceIndex.toArray()), [0, 1, 2, 3, 5, 4]);
    assert.deepEqual(Array.from(m.atomicConformation.B_iso_or_equiv.toArray()), [10, 11, 12, 13, 30, 20]);
    assert.deepEqual(Array.from(m.atomicHierarchy.atoms.pdbx_formal_charge.toArray()), [0, 0, 0, 0, -1, 2]);
    assert.equal(struct.units[0].bonds.edgeCount, 4);
    assert.equal(struct.interUnitBonds.edgeCount, 2);
    const edgeFlag = struct.interUnitBonds.edges[0].props.flag;
    assert.ok(edgeFlag & BondType.Flag.MetallicCoordination);
    assert.ok(edgeFlag & BondType.Flag.Aromatic);

    const exhaustiveBytes = packRawTopology({
        atomCount: 2,
        bondCount: 2,
        strings: { atom_names: ['C1', 'C2'], comp_ids: ['LIG'], elements: ['C'] },
        scalars: { seq_id: 1, residue_index: 0 },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([0, 1]) },
            bond_atom_a: { dtype: 'u1', data: new Uint8Array([0, 0]) },
            bond_atom_b: { dtype: 'u1', data: new Uint8Array([1, 1]) },
            bond_order: { dtype: 'u1', data: new Uint8Array([3, 3]) },
        },
    });
    const exhaustiveModel = (await trajectoryFromColumnarTopology(exhaustiveBytes, syncCtx)).representative;
    assert.ok(exhaustiveModel._dynamicPropertyData.index_pair_bonds);

    await assert.rejects(() => trajectoryFromColumnarTopology(new Uint8Array([1, 2, 3]), syncCtx), /truncated header/);
    await assert.rejects(() => trajectoryFromColumnarTopology(new Uint8Array(12), syncCtx), /Unsupported binary topology/);

    const cofactorBytes = packRawTopology({
        atomCount: 9,
        strings: {
            atom_names: ['N', 'CA', 'C', 'O', "O3'", "C4'", "O2'", "C1'", 'N9'],
            comp_ids: ['ALA', 'NEC'],
            chain_ids: ['A'],
            elements: ['C', 'N', 'O'],
            record_types: ['ATOM', 'HETATM'],
        },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([0, 1, 2, 3, 4, 5, 6, 7, 8]) },
            comp_id: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 1, 1, 1, 1, 1]) },
            element: { dtype: 'u1', data: new Uint8Array([1, 0, 0, 2, 2, 0, 2, 0, 1]) },
            record_type: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 1, 1, 1, 1, 1]) },
            seq_id: { dtype: 'i2', data: new Int16Array([1, 1, 1, 1, 401, 401, 401, 401, 401]) },
            residue_index: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 1, 1, 1, 1, 1]) },
        },
    });
    const cofactorModel = (await trajectoryFromColumnarTopology(cofactorBytes, syncCtx)).representative;
    assert.deepEqual(
        Array.from({ length: cofactorModel.entities.data._rowCount }, (_, i) => cofactorModel.entities.data.type.value(i)),
        ['polymer', 'non-polymer'],
    );

    // Seeking to another uncached frame while loadTrajectoryStructure awaits model creation
    // keeps the pinned initial frame available.
    const streamSource = {
        kind: 'coordinates',
        model: { data: partialBytes, format: TOPOLOGY_FORMAT, binary: true },
        frame_count: 2,
        atom_count: 6,
        frames_data: new Uint8Array(),
        frames_url: null,
    };
    let resolveInitialFrame = null;
    const streamBackend = new CoordinateBackend({
        plugin,
        source: streamSource,
        fetchFrame(frame) {
            return new Promise(resolve => {
                if (frame === 0) resolveInitialFrame = resolve;
            });
        },
        onReady() {},
        onError(e) { throw e; },
    });
    streamBackend.demand(0, false);
    for (let i = 0; i < 10 && !resolveInitialFrame; i++) await Promise.resolve();
    resolveInitialFrame(frameCoords);
    await streamBackend.initialFrame;
    streamBackend.demand(1, false);
    assert.equal(streamBackend.provider.get(0), undefined, 'provider pruned frame 0 on seek');
    const loadedAfterSeek = await loadTrajectoryStructure(
        plugin,
        { kind: 'data', data: partialBytes, format: TOPOLOGY_FORMAT },
        () => 1,
        streamBackend,
    );
    assert.ok(loadedAfterSeek);
    streamBackend.dispose();
});

function countStructureBonds(structure) {
    const srcIdx = structure.models[0].atomicHierarchy.atomSourceIndex;
    const bondSet = new Set();
    for (const unit of structure.units) {
        if (unit.kind !== 0) continue;
        const elements = unit.elements;
        const { a, b, edgeCount } = unit.bonds;
        for (let e = 0; e < a.length && e < edgeCount * 2; e++) {
            const sA = srcIdx.value(elements[a[e]]);
            const sB = srcIdx.value(elements[b[e]]);
            if (sA !== sB) bondSet.add(sA < sB ? `${sA}-${sB}` : `${sB}-${sA}`);
        }
    }
    for (const bond of structure.interUnitBonds.edges) {
        const unitA = structure.unitMap.get(bond.unitA);
        const unitB = structure.unitMap.get(bond.unitB);
        const sA = srcIdx.value(unitA.elements[bond.indexA]);
        const sB = srcIdx.value(unitB.elements[bond.indexB]);
        if (sA !== sB) bondSet.add(sA < sB ? `${sA}-${sB}` : `${sB}-${sA}`);
    }
    return bondSet;
}

function findPython() {
    const repoRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
    const candidates = [
        path.join(repoRoot, '.venv', 'bin', 'python'),
        path.join(repoRoot, '.venv', 'Scripts', 'python.exe'),
        'python3',
        'python',
    ];
    for (const cmd of candidates) {
        if (cmd.includes(path.sep) && !fs.existsSync(cmd)) continue;
        try {
            execFileSync(cmd, ['-c', 'import anymol, MDAnalysisTests, mdtraj'], { stdio: 'ignore' });
            return cmd;
        } catch {
            // Try next candidate.
        }
    }
    return null;
}

test('Python MDAnalysis and MDTraj AMTP topologies load into Mol* with accurate hierarchy and bonds', async t => {
    const pythonCmd = findPython();
    if (!pythonCmd) {
        t.skip('Python with MDAnalysisTests and mdtraj is not available.');
        return;
    }

    const stdout = execFileSync(pythonCmd, ['-c', `
import base64, json, warnings
import MDAnalysis as mda
import mdtraj as md
import numpy as np
from MDAnalysisTests import datafiles as df
from anymol import MolView

warnings.simplefilter("ignore")

def export_view(name, view):
    src = view._source
    out = {
        "name": name,
        "atom_count": src["atom_count"],
        "amtp_b64": base64.b64encode(src["model"]["data"]).decode("ascii"),
        "coords_b64": base64.b64encode(src["frames_data"]).decode("ascii"),
    }
    view.close()
    return out

u_psf = mda.Universe(df.PSF, df.DCD)
v_psf = MolView.from_mdanalysis(u_psf, stop=1, preload=True)

u_mol2 = mda.Universe(df.mol2_ligand)
u_mol2.load_new(np.asarray(u_mol2.atoms.positions, dtype=np.float32)[None, ...])
v_mol2 = MolView.from_mdanalysis(u_mol2, preload=True)

# MDTraj protein + unbonded 2-atom ligand: standard protein bonds exist while ligand has 0 bonds,
# so bonds_complete=False lets Mol* infer the C1-O1 ligand covalent bond (1.25 A)!
top = md.Topology()
chain = top.add_chain()
ala = top.add_residue("ALA", chain, resSeq=1)
for atom_name, elem in [("N", md.element.nitrogen), ("CA", md.element.carbon), ("C", md.element.carbon), ("O", md.element.oxygen), ("CB", md.element.carbon)]:
    top.add_atom(atom_name, elem, ala)
lig = top.add_residue("LIG", chain, resSeq=2)
top.add_atom("C1", md.element.carbon, lig)
top.add_atom("O1", md.element.oxygen, lig)
top.create_standard_bonds()
xyz_nm = np.array([[
    [0.000, 0.000, 0.000],
    [0.145, 0.000, 0.000],
    [0.200, 0.135, 0.000],
    [0.200, 0.258, 0.000],
    [0.195, -0.080, 0.120],
    [0.800, 0.000, 0.000],
    [0.925, 0.000, 0.000],
]], dtype=np.float32)
traj = md.Trajectory(xyz_nm, top)
v_mdt = MolView.from_mdtraj(traj, preload=True)

print(json.dumps([
    {**export_view("mda_psf", v_psf), "expected_residues": int(u_psf.residues.n_residues), "expected_bonds": len(u_psf.atoms.bonds)},
    {**export_view("mda_mol2_reunited", v_mol2), "expected_residues": 17, "expected_bonds": 297},
    {**export_view("mdtraj_partial_bonds", v_mdt), "expected_residues": 2, "expected_bonds": 5},
]))
`], { encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 });

    for (const item of JSON.parse(stdout)) {
        const plugin = new PluginContext(DefaultPluginSpec());
        await plugin.init();
        try {
            const amtpBytes = new Uint8Array(Buffer.from(item.amtp_b64, 'base64'));
            const coordsBytes = new Uint8Array(Buffer.from(item.coords_b64, 'base64'));
            const source = {
                kind: 'coordinates',
                model: { data: amtpBytes, format: TOPOLOGY_FORMAT, binary: true },
                frame_count: 1,
                atom_count: item.atom_count,
                frames_data: coordsBytes,
                frames_url: null,
            };
            const backend = new CoordinateBackend({ plugin, source, onReady() {}, onError(e) { throw e; } });
            await loadTrajectoryStructure(
                plugin,
                { kind: 'data', data: amtpBytes, format: TOPOLOGY_FORMAT },
                () => 0,
                backend,
            );
            const structure = plugin.managers.structure.hierarchy.current.structures[0].cell.obj.data;
            const model = structure.models[0];
            assert.equal(model.atomicHierarchy.atoms._rowCount, item.atom_count, item.name);
            assert.equal(model.atomicHierarchy.residues._rowCount, item.expected_residues, `${item.name}: residues`);
            const bonds = countStructureBonds(structure);
            assert.equal(bonds.size, item.expected_bonds, `${item.name}: bonds (${[...bonds]})`);
        } finally {
            plugin.dispose();
        }
    }
});
