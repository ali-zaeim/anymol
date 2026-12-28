import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { packRawTopology, packTopology, TOPOLOGY_FORMAT } from '../js/codec.ts';
import { compileMolstar, installDomStub } from './helpers.mjs';

installDomStub();

const {
    PluginContext, DefaultPluginSpec, Column, BondType, MoleculeType, SecondaryStructureType, Model,
    IndexPairBonds, StructConn, SecondaryStructureProvider,
    trajectoryFromColumnarTopology, isMetalElement, attachIonWaterStructConn,
    loadTrajectoryStructure, CoordinateBackend, CoordinateFrames,
} = await compileMolstar(`
    export { PluginContext } from 'molstar/lib/mol-plugin/context';
    export { DefaultPluginSpec } from 'molstar/lib/mol-plugin/spec';
    export { Column } from 'molstar/lib/mol-data/db';
    export { BondType, MoleculeType, SecondaryStructureType } from 'molstar/lib/mol-model/structure/model/types';
    export { Model } from 'molstar/lib/mol-model/structure/model/model';
    export { IndexPairBonds } from 'molstar/lib/mol-model-formats/structure/property/bonds/index-pair';
    export { StructConn } from 'molstar/lib/mol-model-formats/structure/property/bonds/struct_conn';
    export { SecondaryStructureProvider } from 'molstar/lib/mol-model-props/computed/secondary-structure';
    export { trajectoryFromColumnarTopology, isMetalElement, attachIonWaterStructConn } from './playback/topology.ts';
    export { loadTrajectoryStructure } from './playback/coordinate-model.ts';
    export { CoordinateBackend } from './playback/backends.ts';
    export { CoordinateFrames } from './playback/trajectory.ts';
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

function decodeAmtpHeader(bytes) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const headerLen = dv.getUint32(8, true);
    return JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + headerLen)));
}

function planarCoords(xyzList) {
    const n = xyzList.length;
    const out = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
        out[i] = xyzList[i][0];
        out[n + i] = xyzList[i][1];
        out[2 * n + i] = xyzList[i][2];
    }
    return out;
}

async function loadStructureFromTopology(amtpBytes, coordsPlanar, atomCount) {
    const plugin = new PluginContext(DefaultPluginSpec());
    await plugin.init();
    const source = {
        kind: 'coordinates',
        model: { data: amtpBytes, format: TOPOLOGY_FORMAT, binary: true },
        frame_count: 1,
        atom_count: atomCount,
        frames_data: new Uint8Array(coordsPlanar.buffer, coordsPlanar.byteOffset, coordsPlanar.byteLength),
        frames_url: null,
    };
    const backend = new CoordinateBackend({ plugin, source, onReady() {}, onError(e) { throw e; } });
    try {
        await loadTrajectoryStructure(
            plugin,
            { kind: 'data', data: amtpBytes, format: TOPOLOGY_FORMAT },
            () => 0,
            backend,
            { skipDefaultPreset: true },
        );
        const structure = plugin.managers.structure.hierarchy.current.structures[0].cell.obj.data;
        return { plugin, backend, structure, model: structure.models[0] };
    } catch (err) {
        backend.dispose();
        plugin.dispose();
        throw err;
    }
}

function collectInterUnitBondFlags(structure) {
    const srcIdx = structure.models[0].atomicHierarchy.atomSourceIndex;
    const map = new Map();
    for (const edge of structure.interUnitBonds.edges) {
        const uA = structure.unitMap.get(edge.unitA);
        const uB = structure.unitMap.get(edge.unitB);
        const sA = srcIdx.value(uA.elements[edge.indexA]);
        const sB = srcIdx.value(uB.elements[edge.indexB]);
        const key = sA < sB ? `${sA}-${sB}` : `${sB}-${sA}`;
        map.set(key, edge.props.flag);
    }
    return map;
}

test('atomicRanges recomputes on frame-0 coordinates for linear gaps vs cyclic peptides', async () => {
    const nRes = 6;
    const nAtoms = nRes * 4;
    const atomNames = [];
    const compIds = [];
    const elements = [];
    const chainIds = [];
    const resIdx = new Uint32Array(nAtoms);
    const linearSeq = new Int32Array(nAtoms);
    const cyclicSeq = new Int32Array(nAtoms);
    const linearAuth = [1, 2, 3, 10, 11, 12];
    const linearXyz = [];
    const cyclicXyz = [];
    const radius = 3.65;

    for (let r = 0; r < nRes; r++) {
        const names = ['N', 'CA', 'C', 'O'];
        const elems = ['N', 'C', 'C', 'O'];
        for (let a = 0; a < 4; a++) {
            const idx = r * 4 + a;
            atomNames.push(names[a]);
            compIds.push('ALA');
            elements.push(elems[a]);
            chainIds.push('A');
            resIdx[idx] = r;
            linearSeq[idx] = linearAuth[r];
            cyclicSeq[idx] = r + 1;
        }
        // Linear: 20 A missing-loop gap between res 3 (C at x=10.07) and res 10 (N at x=30.07), termini ~40.1 A apart.
        const x0 = r < 3 ? r * 3.8 : 30.07 + (r - 3) * 3.8;
        linearXyz.push([x0, 0, 0], [x0 + 1.45, 0, 0], [x0 + 2.47, 0, 0], [x0 + 2.47, 1.23, 0]);

        // Cyclic ring: every peptide bond including C(5)-N(0) is ~1.33 A.
        const th = r * ((2 * Math.PI) / nRes);
        cyclicXyz.push(
            [radius * Math.cos(th), radius * Math.sin(th), 0],
            [radius * Math.cos(th + 0.35), radius * Math.sin(th + 0.35), 0],
            [radius * Math.cos(th + 0.68), radius * Math.sin(th + 0.68), 0],
            [(radius + 1.2) * Math.cos(th + 0.68), (radius + 1.2) * Math.sin(th + 0.68), 0],
        );
    }

    const linearBytes = packTopology({
        atomCount: nAtoms,
        atomNames,
        compIds,
        elements,
        chainIds,
        seqIds: linearSeq,
        residueIndices: resIdx,
    });
    const lin = await loadStructureFromTopology(linearBytes, planarCoords(linearXyz), nAtoms);
    try {
        assert.equal(lin.model.atomicRanges.cyclicPolymerMap.size, 0);
        assert.deepEqual(Array.from(lin.model.atomicRanges.gapRanges), [8, 15]);
        assert.equal(lin.model.atomicRanges.polymerRanges.length, 4);
    } finally {
        lin.backend.dispose();
        lin.plugin.dispose();
    }

    const cyclicBytes = packTopology({
        atomCount: nAtoms,
        atomNames,
        compIds,
        elements,
        chainIds,
        seqIds: cyclicSeq,
        residueIndices: resIdx,
    });
    const cyc = await loadStructureFromTopology(cyclicBytes, planarCoords(cyclicXyz), nAtoms);
    try {
        assert.equal(cyc.model.atomicRanges.cyclicPolymerMap.size, 2);
        assert.equal(cyc.model.atomicRanges.cyclicPolymerMap.get(0), 5);
        assert.equal(cyc.model.atomicRanges.cyclicPolymerMap.get(5), 0);
        assert.equal(cyc.model.atomicRanges.gapRanges.length, 0);
    } finally {
        cyc.backend.dispose();
        cyc.plugin.dispose();
    }
});

test('StructConn.isExhaustive stays false when bonds_complete=false even above 0.95 bond/atom ratio', async () => {
    const pheAtoms = ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ'];
    const pheElems = ['N', 'C', 'C', 'O', 'C', 'C', 'C', 'C', 'C', 'C', 'C'];
    const pheIntra = [
        [0, 1], [1, 2], [2, 3], [1, 4], [4, 5],
        [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [9, 10],
    ];
    const nPhe = 15;
    const ligStart = nPhe * pheAtoms.length;
    const totalAtoms = ligStart + 4;

    const atomNames = [];
    const compIds = [];
    const elements = [];
    const chainIds = [];
    const seqIds = new Int32Array(totalAtoms);
    const resIdx = new Uint32Array(totalAtoms);
    const xyz = [];
    const bondA = [];
    const bondB = [];

    for (let r = 0; r < nPhe; r++) {
        const base = r * pheAtoms.length;
        const x0 = r * 10;
        const localCoords = [
            [x0, 0, 0], [x0 + 1.45, 0, 0], [x0 + 2.47, 0, 0], [x0 + 2.47, 1.23, 0],
            [x0 + 1.95, -1.3, 0], [x0 + 1.95, -2.8, 0], [x0 + 0.7, -3.5, 0], [x0 + 3.2, -3.5, 0],
            [x0 + 0.7, -4.9, 0], [x0 + 3.2, -4.9, 0], [x0 + 1.95, -5.6, 0],
        ];
        for (let a = 0; a < pheAtoms.length; a++) {
            atomNames.push(pheAtoms[a]);
            compIds.push('PHE');
            elements.push(pheElems[a]);
            chainIds.push('A');
            seqIds[base + a] = r + 1;
            resIdx[base + a] = r;
            xyz.push(localCoords[a]);
        }
        for (const [i, j] of pheIntra) {
            bondA.push(base + i);
            bondB.push(base + j);
        }
        if (r + 1 < nPhe) {
            bondA.push(base + 2);
            bondB.push((r + 1) * pheAtoms.length);
        }
    }

    // 4-atom unbonded ligand far from the protein.
    const ligNames = ['C1', 'C2', 'C3', 'O1'];
    const ligElems = ['C', 'C', 'C', 'O'];
    const ligCoords = [[0, 30, 0], [1.5, 30, 0], [3.0, 30, 0], [4.25, 30, 0]];
    for (let a = 0; a < 4; a++) {
        atomNames.push(ligNames[a]);
        compIds.push('LIG');
        elements.push(ligElems[a]);
        chainIds.push('B');
        seqIds[ligStart + a] = 100;
        resIdx[ligStart + a] = nPhe;
        xyz.push(ligCoords[a]);
    }

    assert.ok(bondA.length / totalAtoms > 0.95, 'bond/atom ratio must exceed Mol* 0.95 threshold');

    const bytes = packTopology({
        atomCount: totalAtoms,
        atomNames,
        compIds,
        elements,
        chainIds,
        seqIds,
        residueIndices: resIdx,
        bondAtomA: Uint32Array.from(bondA),
        bondAtomB: Uint32Array.from(bondB),
        bondsComplete: false,
    });
    const loaded = await loadStructureFromTopology(bytes, planarCoords(xyz), totalAtoms);
    try {
        assert.equal(IndexPairBonds.Provider.get(loaded.model), undefined);
        assert.ok(StructConn.Provider.get(loaded.model));
        assert.equal(StructConn.isExhaustive(loaded.model), false);
        const bonds = countStructureBonds(loaded.structure);
        assert.ok(bonds.has(`${ligStart}-${ligStart + 1}`), 'inferred LIG C1-C2 bond');
        assert.ok(bonds.has(`${ligStart + 1}-${ligStart + 2}`), 'inferred LIG C2-C3 bond');
        assert.ok(bonds.has(`${ligStart + 2}-${ligStart + 3}`), 'inferred LIG C3-O1 bond');
    } finally {
        loaded.backend.dispose();
        loaded.plugin.dispose();
    }
});

test('IndexPairBonds preserves inter-unit Metal/Water bonds and AL/TL MetallicCoordination', async () => {
    assert.equal(isMetalElement('AL'), true);
    assert.equal(isMetalElement('TL'), true);

    // CYS (0..5) -- ZN (6, 2.1 A) -- HOH (7..9, 2.0 A) with exhaustive IndexPairBonds.
    const znBytes = packTopology({
        atomCount: 10,
        atomNames: ['N', 'CA', 'C', 'O', 'CB', 'SG', 'ZN', 'O', 'H1', 'H2'],
        compIds: ['CYS', 'CYS', 'CYS', 'CYS', 'CYS', 'CYS', 'ZN', 'HOH', 'HOH', 'HOH'],
        elements: ['N', 'C', 'C', 'O', 'C', 'S', 'ZN', 'O', 'H', 'H'],
        chainIds: ['A', 'A', 'A', 'A', 'A', 'A', 'B', 'C', 'C', 'C'],
        seqIds: new Int32Array([1, 1, 1, 1, 1, 1, 10, 20, 20, 20]),
        residueIndices: new Uint32Array([0, 0, 0, 0, 0, 0, 1, 2, 2, 2]),
        bondAtomA: new Uint32Array([0, 1, 2, 1, 4, 5, 6, 7, 7]),
        bondAtomB: new Uint32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]),
        bondsComplete: true,
    });
    const znCoords = planarCoords([
        [-3.9, 1.3, 0], [-2.5, 1.3, 0], [-2.0, 2.7, 0], [-2.0, 3.9, 0], [-1.8, 0, 0], [0, 0, 0],
        [2.1, 0, 0],
        [4.1, 0, 0], [4.7, 0.75, 0], [4.7, -0.75, 0],
    ]);
    const znLoaded = await loadStructureFromTopology(znBytes, znCoords, 10);
    try {
        assert.ok(IndexPairBonds.Provider.get(znLoaded.model));
        const interFlags = collectInterUnitBondFlags(znLoaded.structure);
        assert.ok(interFlags.has('5-6'), 'CYS SG - ZN inter-unit bond preserved');
        assert.ok(interFlags.has('6-7'), 'ZN - HOH O inter-unit bond preserved');
        assert.ok((interFlags.get('5-6') & BondType.Flag.MetallicCoordination) !== 0);
        assert.ok((interFlags.get('6-7') & BondType.Flag.MetallicCoordination) !== 0);
    } finally {
        znLoaded.backend.dispose();
        znLoaded.plugin.dispose();
    }

    // AL coordination parity (omitted from Mol* atomic/types.js isMetal, matched by isMetalElement).
    const alBytes = packTopology({
        atomCount: 6,
        atomNames: ['C1', 'O1', 'AL', 'O', 'H1', 'H2'],
        compIds: ['LIG', 'LIG', 'AL', 'HOH', 'HOH', 'HOH'],
        elements: ['C', 'O', 'AL', 'O', 'H', 'H'],
        chainIds: ['A', 'A', 'B', 'C', 'C', 'C'],
        seqIds: new Int32Array([1, 1, 2, 3, 3, 3]),
        residueIndices: new Uint32Array([0, 0, 1, 2, 2, 2]),
        bondAtomA: new Uint32Array([0, 1, 2, 3, 3]),
        bondAtomB: new Uint32Array([1, 2, 3, 4, 5]),
        bondsComplete: true,
    });
    const alCoords = planarCoords([
        [-1.25, 0, 0], [0, 0, 0], [1.9, 0, 0], [3.8, 0, 0], [4.4, 0.75, 0], [4.4, -0.75, 0],
    ]);
    const alLoaded = await loadStructureFromTopology(alBytes, alCoords, 6);
    try {
        const interFlags = collectInterUnitBondFlags(alLoaded.structure);
        assert.ok(interFlags.has('1-2'), 'LIG O1 - AL inter-unit bond preserved');
        assert.ok(interFlags.has('2-3'), 'AL - HOH O inter-unit bond preserved');
        assert.ok((interFlags.get('1-2') & BondType.Flag.MetallicCoordination) !== 0);
        assert.ok((interFlags.get('2-3') & BondType.Flag.MetallicCoordination) !== 0);
    } finally {
        alLoaded.backend.dispose();
        alLoaded.plugin.dispose();
    }
});

test('exhaustive topology without bond_order restores standard-residue double bonds', async () => {
    const bytes = packTopology({
        atomCount: 5,
        atomNames: ['N', 'CA', 'C', 'O', 'CB'],
        compIds: ['ALA', 'ALA', 'ALA', 'ALA', 'ALA'],
        elements: ['N', 'C', 'C', 'O', 'C'],
        chainIds: ['A', 'A', 'A', 'A', 'A'],
        seqIds: new Int32Array([1, 1, 1, 1, 1]),
        residueIndices: new Uint32Array([0, 0, 0, 0, 0]),
        bondAtomA: new Uint32Array([0, 1, 2, 1]),
        bondAtomB: new Uint32Array([1, 2, 3, 4]),
        bondsComplete: true,
    });
    assert.equal(decodeAmtpHeader(bytes).columns.bond_order, undefined);

    const coords = planarCoords([
        [0, 0, 0], [1.45, 0, 0], [2.0, 1.35, 0], [2.0, 2.58, 0], [1.95, -0.8, 1.2],
    ]);
    const loaded = await loadStructureFromTopology(bytes, coords, 5);
    try {
        const ipb = IndexPairBonds.Provider.get(loaded.model);
        assert.ok(ipb);
        const coEdgeIdx = ipb.bonds.getEdgeIndex(2, 3);
        const nCaEdgeIdx = ipb.bonds.getEdgeIndex(0, 1);
        assert.ok(coEdgeIdx >= 0 && nCaEdgeIdx >= 0);
        assert.equal(ipb.bonds.edgeProps.order[coEdgeIdx], 2);
        assert.equal(ipb.bonds.edgeProps.order[nCaEdgeIdx], 1);

        const unitBonds = loaded.structure.units[0].bonds;
        const structCoIdx = unitBonds.getEdgeIndex(2, 3);
        assert.ok(structCoIdx >= 0);
        assert.equal(unitBonds.edgeProps.order[structCoIdx], 2);
    } finally {
        loaded.backend.dispose();
        loaded.plugin.dispose();
    }
});

test('entity and component classification covers UNL, formal_charge scalar, DNA, cofactors, OPC water, caps, and microheterogeneity', async () => {
    // 1. Default comp_id (UNL) is non-polymer, NOT Protein.
    const defaultCompBytes = packRawTopology({
        atomCount: 3,
        strings: { atom_names: ['C1', 'C2', 'O1'], elements: ['C', 'O'] },
        scalars: { seq_id: 1, residue_index: 0 },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([0, 1, 2]) },
            element: { dtype: 'u1', data: new Uint8Array([0, 0, 1]) },
        },
    });
    const defaultCompModel = (await trajectoryFromColumnarTopology(defaultCompBytes, syncCtx)).representative;
    assert.equal(defaultCompModel.atomicHierarchy.atoms.label_comp_id.value(0), 'UNL');
    assert.equal(defaultCompModel.entities.data.type.value(0), 'non-polymer');
    assert.notEqual(defaultCompModel.atomicHierarchy.derived.residue.moleculeType[0], MoleculeType.Protein);

    // 2. Constant non-zero formalCharges in JS packTopology round-trips through scalars.formal_charge.
    const chgBytes = packTopology({
        atomCount: 2,
        atomNames: ['MG', 'MG'],
        compIds: ['MG', 'MG'],
        elements: ['MG', 'MG'],
        seqIds: new Int32Array([1, 2]),
        residueIndices: new Uint32Array([0, 1]),
        formalCharges: new Int32Array([2, 2]),
    });
    const chgHeader = decodeAmtpHeader(chgBytes);
    assert.equal(chgHeader.scalars.formal_charge, 2);
    assert.equal(chgHeader.columns.formal_charge, undefined);
    const chgModel = (await trajectoryFromColumnarTopology(chgBytes, syncCtx)).representative;
    assert.deepEqual(Array.from(chgModel.atomicHierarchy.atoms.pdbx_formal_charge.toArray()), [2, 2]);

    // 3. Modified DNA (8OG / AMBER DA5-DG-DC3) stays MoleculeType.DNA (polymer).
    const dnaSpecs = [
        ['DA5', ["C4'", "C3'", "O3'", "C1'", 'N9'], ['C', 'C', 'O', 'C', 'N']],
        ['8OG', ['P', "C4'", "C3'", "O3'", "C1'", 'N9'], ['P', 'C', 'C', 'O', 'C', 'N']],
        ['DG', ['P', "C4'", "C3'", "O3'", "C1'", 'N9'], ['P', 'C', 'C', 'O', 'C', 'N']],
        ['DC3', ['P', "C4'", "C3'", "O3'", "C1'", 'N1'], ['P', 'C', 'C', 'O', 'C', 'N']],
    ];
    const dnaAtomNames = [], dnaCompIds = [], dnaElems = [], dnaChains = [], dnaSeq = [], dnaRes = [];
    dnaSpecs.forEach(([comp, names, elems], r) => {
        names.forEach((nm, i) => {
            dnaAtomNames.push(nm);
            dnaCompIds.push(comp);
            dnaElems.push(elems[i]);
            dnaChains.push('A');
            dnaSeq.push(r + 1);
            dnaRes.push(r);
        });
    });
    const dnaBytes = packTopology({
        atomCount: dnaAtomNames.length,
        atomNames: dnaAtomNames,
        compIds: dnaCompIds,
        elements: dnaElems,
        chainIds: dnaChains,
        seqIds: Int32Array.from(dnaSeq),
        residueIndices: Uint32Array.from(dnaRes),
    });
    const dnaModel = (await trajectoryFromColumnarTopology(dnaBytes, syncCtx)).representative;
    assert.equal(dnaModel.entities.data._rowCount, 1);
    assert.equal(dnaModel.entities.data.type.value(0), 'polymer');
    assert.deepEqual(
        Array.from(dnaModel.atomicHierarchy.derived.residue.moleculeType),
        [MoleculeType.DNA, MoleculeType.DNA, MoleculeType.DNA, MoleculeType.DNA],
    );

    // 4. Ribose & peptide-like cofactors (NEC, ANP, SAM, SAH, consecutive C2E) demote to non-polymer WITHOUT HETATM.
    const cofSpecs = [
        ['ALA', ['N', 'CA', 'C', 'O'], ['N', 'C', 'C', 'O']],
        ['NEC', ["O3'", "C4'", "O2'", "C1'", 'N9'], ['O', 'C', 'O', 'C', 'N']],
        ['ANP', ['PG', "O3'", "C4'", "O2'", "C1'", 'N9'], ['P', 'O', 'C', 'O', 'C', 'N']],
        ['SAM', ['N', 'CA', 'C', 'O', 'SD', "C4'", "O2'", "C1'"], ['N', 'C', 'C', 'O', 'S', 'C', 'O', 'C']],
        ['SAH', ['N', 'CA', 'C', 'O', 'SD', "C4'", "O2'", "C1'"], ['N', 'C', 'C', 'O', 'S', 'C', 'O', 'C']],
        ['C2E', ["C4'", "C3'", "O3'", "O2'", "C1'", 'N9'], ['C', 'C', 'O', 'O', 'C', 'N']],
        ['C2E', ["C4'", "C3'", "O3'", "O2'", "C1'", 'N9'], ['C', 'C', 'O', 'O', 'C', 'N']],
    ];
    const cofAtomNames = [], cofCompIds = [], cofElems = [], cofChains = [], cofSeq = [], cofRes = [];
    cofSpecs.forEach(([comp, names, elems], r) => {
        names.forEach((nm, i) => {
            cofAtomNames.push(nm);
            cofCompIds.push(comp);
            cofElems.push(elems[i]);
            cofChains.push('A');
            cofSeq.push(r + 1);
            cofRes.push(r);
        });
    });
    const cofBytes = packTopology({
        atomCount: cofAtomNames.length,
        atomNames: cofAtomNames,
        compIds: cofCompIds,
        elements: cofElems,
        chainIds: cofChains,
        seqIds: Int32Array.from(cofSeq),
        residueIndices: Uint32Array.from(cofRes),
    });
    assert.equal(decodeAmtpHeader(cofBytes).strings.record_types, undefined);
    const cofModel = (await trajectoryFromColumnarTopology(cofBytes, syncCtx)).representative;
    const cofResTypes = Array.from(cofModel.atomicHierarchy.derived.residue.moleculeType);
    assert.equal(cofResTypes[0], MoleculeType.Protein);
    for (let r = 1; r < cofSpecs.length; r++) {
        assert.equal(cofResTypes[r], MoleculeType.Other, `${cofSpecs[r][0]} should be MoleculeType.Other`);
    }
    const cofEntityTypes = Array.from(
        { length: cofModel.entities.data._rowCount },
        (_, i) => cofModel.entities.data.type.value(i),
    );
    assert.equal(cofEntityTypes[0], 'polymer');
    assert.ok(cofEntityTypes.slice(1).every(t => t === 'non-polymer'));

    // 5. OPC 4-point water is Water (not Lipid).
    const opcBytes = packTopology({
        atomCount: 4,
        atomNames: ['O', 'H1', 'H2', 'EPW'],
        compIds: ['OPC', 'OPC', 'OPC', 'OPC'],
        elements: ['O', 'H', 'H', 'X'],
        seqIds: new Int32Array([1, 1, 1, 1]),
        residueIndices: new Uint32Array([0, 0, 0, 0]),
    });
    const opcModel = (await trajectoryFromColumnarTopology(opcBytes, syncCtx)).representative;
    assert.equal(opcModel.atomicHierarchy.derived.residue.moleculeType[0], MoleculeType.Water);
    assert.equal(opcModel.entities.data.type.value(0), 'water');
    assert.notEqual(opcModel.entities.subtype.value(0), 'lipid');

    // 6. ACE / NH2 / CT3 terminal caps stay in their protein polymer entity & chain.
    const capSpecs = [
        ['A', 0, 'ACE', ['CH3', 'C', 'O'], ['C', 'C', 'O']],
        ['A', 1, 'ALA', ['N', 'CA', 'C', 'O'], ['N', 'C', 'C', 'O']],
        ['A', 2, 'NH2', ['N', 'HN1', 'HN2'], ['N', 'H', 'H']],
        ['B', 1, 'GLY', ['N', 'CA', 'C', 'O'], ['N', 'C', 'C', 'O']],
        ['B', 2, 'CT3', ['C', 'H1', 'H2', 'H3'], ['C', 'H', 'H', 'H']],
    ];
    const capNames = [], capComps = [], capElems = [], capChains = [], capSeq = [], capRes = [];
    capSpecs.forEach(([ch, seq, comp, names, elems], r) => {
        names.forEach((nm, i) => {
            capNames.push(nm);
            capComps.push(comp);
            capElems.push(elems[i]);
            capChains.push(ch);
            capSeq.push(seq);
            capRes.push(r);
        });
    });
    const capBytes = packTopology({
        atomCount: capNames.length,
        atomNames: capNames,
        compIds: capComps,
        elements: capElems,
        chainIds: capChains,
        seqIds: Int32Array.from(capSeq),
        residueIndices: Uint32Array.from(capRes),
    });
    const capModel = (await trajectoryFromColumnarTopology(capBytes, syncCtx)).representative;
    assert.equal(capModel.atomicHierarchy.chains._rowCount, 2);
    assert.deepEqual(Array.from(capModel.atomicHierarchy.chains.label_asym_id.toArray()), ['A', 'B']);
    for (let e = 0; e < capModel.entities.data._rowCount; e++) {
        assert.equal(capModel.entities.data.type.value(e), 'polymer');
    }

    // 7. 1EJG-style microheterogeneity (PRO/SER at same (chain, seqId, insCode) with disjoint alt_id A/B).
    const mhBytes = packTopology({
        atomCount: 8,
        atomNames: ['N', 'CA', 'C', 'O', 'N', 'CA', 'C', 'O'],
        compIds: ['PRO', 'PRO', 'PRO', 'PRO', 'SER', 'SER', 'SER', 'SER'],
        elements: ['N', 'C', 'C', 'O', 'N', 'C', 'C', 'O'],
        chainIds: ['A', 'A', 'A', 'A', 'A', 'A', 'A', 'A'],
        altIds: ['A', 'A', 'A', 'A', 'B', 'B', 'B', 'B'],
        seqIds: new Int32Array([22, 22, 22, 22, 22, 22, 22, 22]),
        residueIndices: new Uint32Array([0, 0, 0, 0, 1, 1, 1, 1]),
    });
    const mhModel = (await trajectoryFromColumnarTopology(mhBytes, syncCtx)).representative;
    assert.equal(mhModel.atomicHierarchy.residues._rowCount, 1);
    assert.ok(mhModel.properties.chemicalComponentMap.has('PRO'));
    assert.ok(mhModel.properties.chemicalComponentMap.has('SER'));
});

test('chain assignment handles CA-only blind spot, interleaved non-polymers, GROMACS seq wrap, and shared auth_asym_id', async () => {
    // 1. 1-atom CA-only polymer alongside bonded multi-atom ligand does NOT trigger IndexPairBonds blind spot.
    const caOnlyBytes = packTopology({
        atomCount: 7,
        atomNames: ['CA', 'CA', 'CA', 'C1', 'C2', 'C3', 'O1'],
        compIds: ['ALA', 'GLY', 'VAL', 'LIG', 'LIG', 'LIG', 'LIG'],
        elements: ['C', 'C', 'C', 'C', 'C', 'C', 'O'],
        chainIds: ['A', 'A', 'A', 'B', 'B', 'B', 'B'],
        seqIds: new Int32Array([1, 2, 3, 10, 10, 10, 10]),
        residueIndices: new Uint32Array([0, 1, 2, 3, 3, 3, 3]),
        bondAtomA: new Uint32Array([3, 4, 5]),
        bondAtomB: new Uint32Array([4, 5, 6]),
    });
    const caOnlyModel = (await trajectoryFromColumnarTopology(caOnlyBytes, syncCtx)).representative;
    assert.equal(IndexPairBonds.Provider.get(caOnlyModel), undefined);
    assert.ok(StructConn.Provider.get(caOnlyModel));

    // 2. Chainless interleaved non-polymer does NOT split continuous polymer chain.
    const interleaveBytes = packTopology({
        atomCount: 9,
        atomNames: ['N', 'CA', 'C', 'O', 'ZN', 'N', 'CA', 'C', 'O'],
        compIds: ['ALA', 'ALA', 'ALA', 'ALA', 'ZN', 'GLY', 'GLY', 'GLY', 'GLY'],
        elements: ['N', 'C', 'C', 'O', 'ZN', 'N', 'C', 'C', 'O'],
        seqIds: new Int32Array([1, 1, 1, 1, 100, 2, 2, 2, 2]),
        residueIndices: new Uint32Array([0, 0, 0, 0, 1, 2, 2, 2, 2]),
    });
    const interleaveModel = (await trajectoryFromColumnarTopology(interleaveBytes, syncCtx)).representative;
    assert.equal(interleaveModel.atomicHierarchy.chains._rowCount, 2, 'only 1 polymer chain + 1 non-polymer chain');
    const ilChains = interleaveModel.atomicHierarchy.chains;
    const ilAsymByComp = new Map();
    for (let r = 0; r < interleaveModel.atomicHierarchy.residues._rowCount; r++) {
        const atomIdx = interleaveModel.atomicHierarchy.residueAtomSegments.offsets[r];
        const comp = interleaveModel.atomicHierarchy.atoms.label_comp_id.value(atomIdx);
        const chainIdx = interleaveModel.atomicHierarchy.chainAtomSegments.index[atomIdx];
        ilAsymByComp.set(comp, {
            label: ilChains.label_asym_id.value(chainIdx),
            auth: ilChains.auth_asym_id.value(chainIdx),
        });
    }
    assert.deepEqual(ilAsymByComp.get('ALA'), ilAsymByComp.get('GLY'), 'ALA and GLY remain in one polymer chain');
    assert.notEqual(ilAsymByComp.get('ALA').label, ilAsymByComp.get('ZN').label, 'ZN stays on a separate chain');

    // 3. GROMACS 99999 -> 0 wrap does NOT split a chainless polymer chain.
    const wrapBytes = packTopology({
        atomCount: 12,
        atomNames: ['N', 'CA', 'C', 'O', 'N', 'CA', 'C', 'O', 'N', 'CA', 'C', 'O'],
        compIds: ['ALA', 'ALA', 'ALA', 'ALA', 'GLY', 'GLY', 'GLY', 'GLY', 'VAL', 'VAL', 'VAL', 'VAL'],
        elements: ['N', 'C', 'C', 'O', 'N', 'C', 'C', 'O', 'N', 'C', 'C', 'O'],
        seqIds: new Int32Array([99999, 99999, 99999, 99999, 0, 0, 0, 0, 1, 1, 1, 1]),
        residueIndices: new Uint32Array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
    });
    const wrapModel = (await trajectoryFromColumnarTopology(wrapBytes, syncCtx)).representative;
    assert.equal(wrapModel.atomicHierarchy.chains._rowCount, 1);

    // 4. Explicit shared auth_asym_id='A' across polymer + ligand + water assigns distinct label_asym_ids.
    const sharedChainBytes = packTopology({
        atomCount: 11,
        atomNames: ['N', 'CA', 'C', 'O', 'N', 'CA', 'C', 'O', 'C1', 'O1', 'O'],
        compIds: ['ALA', 'ALA', 'ALA', 'ALA', 'GLY', 'GLY', 'GLY', 'GLY', 'LIG', 'LIG', 'HOH'],
        elements: ['N', 'C', 'C', 'O', 'N', 'C', 'C', 'O', 'C', 'O', 'O'],
        chainIds: Array(11).fill('A'),
        seqIds: new Int32Array([1, 1, 1, 1, 2, 2, 2, 2, 101, 101, 201]),
        residueIndices: new Uint32Array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3]),
    });
    const sharedModel = (await trajectoryFromColumnarTopology(sharedChainBytes, syncCtx)).representative;
    assert.deepEqual(Array.from(sharedModel.atomicHierarchy.chains.auth_asym_id.toArray()), ['A', 'A', 'A']);
    const labelAsyms = Array.from(sharedModel.atomicHierarchy.chains.label_asym_id.toArray());
    assert.equal(new Set(labelAsyms).size, 3, 'distinct label_asym_ids for polymer, ligand, water');
    assert.equal(sharedModel.properties.structAsymMap.size, 3);
    const polyEntry = sharedModel.properties.structAsymMap.get(labelAsyms[0]);
    assert.ok(polyEntry);
    const polyEntIdx = sharedModel.entities.getEntityIndex(polyEntry.entity_id);
    assert.equal(sharedModel.entities.data.type.value(polyEntIdx), 'polymer');
});

function entityTypeForResidue(model, resOrdinal) {
    const firstAtom = model.atomicHierarchy.residueAtomSegments.offsets[resOrdinal];
    const chainIdx = model.atomicHierarchy.chainAtomSegments.index[firstAtom];
    const entId = model.atomicHierarchy.chains.label_entity_id.value(chainIdx);
    const entIdx = model.entities.getEntityIndex(entId);
    return {
        type: model.entities.data.type.value(entIdx),
        subtype: model.entities.subtype.value(entIdx),
        molType: model.atomicHierarchy.derived.residue.moleculeType[resOrdinal],
    };
}

function packResidueList(residues, extra = {}) {
    const atomNames = [];
    const compIds = [];
    const elements = [];
    const chainIds = [];
    const recordTypes = [];
    const seqIds = [];
    const residueIndices = [];
    const hasChains = residues.some(r => r.chain !== undefined);
    const hasRecTypes = residues.some(r => r.recordType !== undefined);
    residues.forEach((res, rIdx) => {
        for (let i = 0; i < res.atoms.length; i++) {
            atomNames.push(res.atoms[i]);
            compIds.push(res.comp);
            elements.push(res.elements[i]);
            if (hasChains) chainIds.push(res.chain ?? '');
            if (hasRecTypes) recordTypes.push(res.recordType ?? 'ATOM');
            seqIds.push(res.seq);
            residueIndices.push(rIdx);
        }
    });
    return packTopology({
        atomCount: atomNames.length,
        atomNames,
        compIds,
        elements,
        ...(hasChains ? { chainIds } : {}),
        ...(hasRecTypes ? { recordTypes } : {}),
        seqIds: Int32Array.from(seqIds),
        residueIndices: Uint32Array.from(residueIndices),
        ...extra,
    });
}

test('AMBER/CHARMM RNA and pure modified nucleic strands stay polymer while cofactors demote without HETATM', async () => {
    const rnaAtoms = ['P', "O3'", "C4'", "C3'", "O2'", "C1'", 'N9'];
    const rnaElems = ['P', 'O', 'C', 'C', 'O', 'C', 'N'];
    const rna5Atoms = ["O3'", "C4'", "C3'", "O2'", "C1'", 'N9'];
    const rna5Elems = ['O', 'C', 'C', 'O', 'C', 'N'];

    const residues = [
        // AMBER RNA strand
        { chain: 'A', seq: 1, comp: 'RA5', atoms: rna5Atoms, elements: rna5Elems },
        { chain: 'A', seq: 2, comp: 'RG', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'A', seq: 3, comp: 'RC', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'A', seq: 4, comp: 'RU3', atoms: rnaAtoms, elements: rnaElems },
        // CHARMM RNA strand
        { chain: 'B', seq: 1, comp: 'ADE', atoms: rna5Atoms, elements: rna5Elems },
        { chain: 'B', seq: 2, comp: 'GUA', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'B', seq: 3, comp: 'CYT', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'B', seq: 4, comp: 'URA', atoms: rnaAtoms, elements: rnaElems },
        // Pure modified nucleic strand (non-standard comp_ids)
        { chain: 'C', seq: 1, comp: 'OMG', atoms: rna5Atoms, elements: rna5Elems },
        { chain: 'C', seq: 2, comp: 'OMC', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'C', seq: 3, comp: 'OMA', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'C', seq: 4, comp: 'OMU', atoms: rnaAtoms, elements: rnaElems },
        // Known cofactors (even sequence-adjacent on their own chain)
        { chain: 'D', seq: 101, comp: 'ATP', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'D', seq: 102, comp: 'GTP', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'D', seq: 103, comp: 'NAD', atoms: rnaAtoms, elements: rnaElems },
    ];

    const bytes = packResidueList(residues);
    assert.equal(decodeAmtpHeader(bytes).strings.record_types, undefined, 'hasHetatm must be false');
    const model = (await trajectoryFromColumnarTopology(bytes, syncCtx)).representative;

    for (let r = 0; r < 12; r++) {
        const info = entityTypeForResidue(model, r);
        assert.equal(info.type, 'polymer', `${residues[r].comp} should remain polymer`);
        assert.equal(info.molType, MoleculeType.RNA, `${residues[r].comp} should be MoleculeType.RNA`);
    }
    for (let r = 12; r < residues.length; r++) {
        const info = entityTypeForResidue(model, r);
        assert.equal(info.type, 'non-polymer', `${residues[r].comp} cofactor should demote to non-polymer`);
        assert.equal(info.molType, MoleculeType.Other, `${residues[r].comp} should be MoleculeType.Other`);
    }
});

test('segmentResidues fast-path bailout without chain_ids preserves residue and chain segmentation', async () => {
    // Explicit residue_index + seq_id without chain_ids, with duplicate atom name in residue 1
    // forcing bailout from the chainless fast path into the slow path.
    const bytes = packResidueList([
        { seq: 1, comp: 'ALA', atoms: ['N', 'CA', 'C', 'O'], elements: ['N', 'C', 'C', 'O'] },
        { seq: 2, comp: 'ALA', atoms: ['N', 'CA', 'CA', 'C', 'O'], elements: ['N', 'C', 'C', 'C', 'O'] },
        { seq: 3, comp: 'GLY', atoms: ['N', 'CA', 'C', 'O'], elements: ['N', 'C', 'C', 'O'] },
        { seq: 1, comp: 'ALA', atoms: ['N', 'CA', 'C', 'O'], elements: ['N', 'C', 'C', 'O'] },
        { seq: 2, comp: 'VAL', atoms: ['N', 'CA', 'C', 'O'], elements: ['N', 'C', 'C', 'O'] },
    ]);
    assert.equal(decodeAmtpHeader(bytes).strings.chain_ids, undefined, 'topology must omit chain_ids');
    const model = (await trajectoryFromColumnarTopology(bytes, syncCtx)).representative;

    assert.ok(Column.isIdentity(model.atomicHierarchy.atomSourceIndex), 'must not falsely mark non-contiguous residues');
    assert.equal(model.atomicHierarchy.residues._rowCount, 5);
    assert.deepEqual(Array.from(model.atomicHierarchy.residueAtomSegments.offsets), [0, 4, 9, 13, 17, 21]);
    assert.deepEqual(Array.from(model.atomicHierarchy.chains.auth_asym_id.toArray()), ['A', 'B']);
    assert.equal(model.atomicHierarchy.atoms.auth_atom_id.value(6), 'CA');
    assert.equal(model.atomicHierarchy.atoms.label_atom_id.value(6), 'CA_1');
});

test('Pass 2 nucleic propagation enforces sequence adjacency for HETATM nucleotides', async () => {
    const rnaAtoms = ['P', "O3'", "C4'", "C3'", "O2'", "C1'", 'N9'];
    const rnaElems = ['P', 'O', 'C', 'C', 'O', 'C', 'N'];
    const rna5Atoms = ["O3'", "C4'", "C3'", "O2'", "C1'", 'N9'];
    const rna5Elems = ['O', 'C', 'C', 'O', 'C', 'N'];

    const bytes = packResidueList([
        { chain: 'A', seq: 1, comp: 'A', recordType: 'ATOM', atoms: rna5Atoms, elements: rna5Elems },
        { chain: 'A', seq: 2, comp: 'PSU', recordType: 'HETATM', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'A', seq: 3, comp: 'G', recordType: 'ATOM', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'A', seq: 501, comp: 'G2P', recordType: 'HETATM', atoms: rnaAtoms, elements: rnaElems },
    ]);
    const model = (await trajectoryFromColumnarTopology(bytes, syncCtx)).representative;

    // A(1), PSU(2), G(3) form one polymer RNA strand; G2P(501) is sequence-disjoint and demotes.
    for (let r = 0; r < 3; r++) {
        const info = entityTypeForResidue(model, r);
        assert.equal(info.type, 'polymer', `residue ${r} should remain polymer`);
        assert.equal(info.molType, MoleculeType.RNA);
    }
    const g2pInfo = entityTypeForResidue(model, 3);
    assert.equal(g2pInfo.type, 'non-polymer', 'G2P at seq 501 must demote to non-polymer');
    assert.equal(g2pInfo.molType, MoleculeType.Other);
});

test('isExhaustiveTopologyBonds prevents water dilution so unbonded ligands still infer bonds', async () => {
    const nWaters = 20;
    const ligStart = nWaters * 3;
    const totalAtoms = ligStart + 3;
    const atomNames = [];
    const compIds = [];
    const elements = [];
    const chainIds = [];
    const seqIds = new Int32Array(totalAtoms);
    const residueIndices = new Uint32Array(totalAtoms);
    const xyz = [];
    const bondA = [];
    const bondB = [];

    for (let w = 0; w < nWaters; w++) {
        const base = w * 3;
        const x0 = w * 6;
        atomNames.push('O', 'H1', 'H2');
        compIds.push('HOH', 'HOH', 'HOH');
        elements.push('O', 'H', 'H');
        chainIds.push('W', 'W', 'W');
        seqIds.fill(w + 1, base, base + 3);
        residueIndices.fill(w, base, base + 3);
        xyz.push([x0, 0, 0], [x0 + 0.96, 0, 0], [x0 - 0.24, 0.93, 0]);
        bondA.push(base, base);
        bondB.push(base + 1, base + 2);
    }
    // Unbonded 3-atom ligand at covalent distances far from the waters.
    atomNames.push('C1', 'C2', 'O1');
    compIds.push('LIG', 'LIG', 'LIG');
    elements.push('C', 'C', 'O');
    chainIds.push('L', 'L', 'L');
    seqIds.fill(1, ligStart, totalAtoms);
    residueIndices.fill(nWaters, ligStart, totalAtoms);
    xyz.push([0, 30, 0], [1.5, 30, 0], [2.75, 30, 0]);

    // Omit bondsComplete so isExhaustiveTopologyBonds heuristic decides.
    const bytes = packTopology({
        atomCount: totalAtoms,
        atomNames,
        compIds,
        elements,
        chainIds,
        seqIds,
        residueIndices,
        bondAtomA: Uint32Array.from(bondA),
        bondAtomB: Uint32Array.from(bondB),
    });
    const loaded = await loadStructureFromTopology(bytes, planarCoords(xyz), totalAtoms);
    try {
        assert.equal(IndexPairBonds.Provider.get(loaded.model), undefined);
        assert.ok(StructConn.Provider.get(loaded.model));
        assert.equal(StructConn.isExhaustive(loaded.model), false);
        const bonds = countStructureBonds(loaded.structure);
        assert.ok(bonds.has(`${ligStart}-${ligStart + 1}`), 'inferred LIG C1-C2 bond');
        assert.ok(bonds.has(`${ligStart + 1}-${ligStart + 2}`), 'inferred LIG C2-O1 bond');
    } finally {
        loaded.backend.dispose();
        loaded.plugin.dispose();
    }
});

test('directional protein caps and CT3 size scoping avoid false polymer promotion', async () => {
    const protAtoms = ['N', 'CA', 'C', 'O'];
    const protElems = ['N', 'C', 'C', 'O'];
    const ct3CapAtoms = ['N', 'HN', 'CH3', 'HH31', 'HH32', 'HH33'];
    const ct3CapElems = ['N', 'H', 'C', 'H', 'H', 'H'];
    const ct3SugarAtoms = [
        'C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10',
        'O1', 'O2', 'O3', 'O4', 'O5',
    ];
    const ct3SugarElems = [
        'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C',
        'O', 'O', 'O', 'O', 'O',
    ];

    const bytes = packResidueList([
        // ACE after C-terminus must stay non-polymer.
        { chain: 'A', seq: 1, comp: 'ALA', atoms: protAtoms, elements: protElems },
        { chain: 'A', seq: 2, comp: 'GLY', atoms: protAtoms, elements: protElems },
        { chain: 'A', seq: 3, comp: 'ACE', atoms: ['CH3', 'C', 'O'], elements: ['C', 'C', 'O'] },
        // FMT after C-terminus must stay non-polymer.
        { chain: 'B', seq: 1, comp: 'ALA', atoms: protAtoms, elements: protElems },
        { chain: 'B', seq: 2, comp: 'GLY', atoms: protAtoms, elements: protElems },
        { chain: 'B', seq: 3, comp: 'FMT', atoms: ['C', 'O1', 'O2'], elements: ['C', 'O', 'O'] },
        // 6-atom CT3 C-cap on chain C alongside a 15-atom CT3 saccharide on chain D.
        { chain: 'C', seq: 1, comp: 'ALA', atoms: protAtoms, elements: protElems },
        { chain: 'C', seq: 2, comp: 'CT3', atoms: ct3CapAtoms, elements: ct3CapElems },
        { chain: 'D', seq: 10, comp: 'CT3', atoms: ct3SugarAtoms, elements: ct3SugarElems },
    ]);
    const model = (await trajectoryFromColumnarTopology(bytes, syncCtx)).representative;

    assert.equal(entityTypeForResidue(model, 0).type, 'polymer');
    assert.equal(entityTypeForResidue(model, 2).type, 'non-polymer', 'ACE after C-terminus must stay non-polymer');
    assert.equal(entityTypeForResidue(model, 3).type, 'polymer');
    assert.equal(entityTypeForResidue(model, 5).type, 'non-polymer', 'FMT after C-terminus must stay non-polymer');

    assert.equal(entityTypeForResidue(model, 6).type, 'polymer');
    assert.equal(entityTypeForResidue(model, 7).type, 'polymer', '6-atom CT3 C-cap stays in polymer entity');
    const sugarInfo = entityTypeForResidue(model, 8);
    assert.equal(sugarInfo.type, 'branched', '15-atom CT3 saccharide stays branched (not promoted to polymer)');
    assert.equal(sugarInfo.molType, MoleculeType.Saccharide, '15-atom CT3 must remain Saccharide, not Protein');
});

test('attachIonWaterStructConn guards OOB bonds, chain_ids strips NUL bytes, and SOL/SOD reconcile by size', async () => {
    // 1. attachIonWaterStructConn skips out-of-range bond indices safely.
    const ionWaterBytes = packResidueList([
        { chain: 'A', seq: 1, comp: 'ALA', atoms: ['N', 'CA', 'C', 'O'], elements: ['N', 'C', 'C', 'O'] },
        { chain: 'B', seq: 10, comp: 'ZN', atoms: ['ZN'], elements: ['ZN'] },
        { chain: 'C', seq: 20, comp: 'HOH', atoms: ['O', 'H1', 'H2'], elements: ['O', 'H', 'H'] },
    ]);
    const oobModel = (await trajectoryFromColumnarTopology(ionWaterBytes, syncCtx)).representative;
    attachIonWaterStructConn(
        oobModel,
        [-1, 4, 8, 4],
        [4, 99, 5, 5],
        [1, 1, 1, 1],
        [BondType.Flag.MetallicCoordination, BondType.Flag.MetallicCoordination, BondType.Flag.Covalent, BondType.Flag.MetallicCoordination],
        4,
    );
    const sc = StructConn.Provider.get(oobModel);
    assert.ok(sc, 'valid ZN-HOH bond is still attached');
    assert.equal(sc.byAtomIndex.size, 2, 'only valid endpoints (atoms 4 and 5) are indexed');
    assert.ok(sc.byAtomIndex.has(4) && sc.byAtomIndex.has(5));

    const oobOnlyModel = (await trajectoryFromColumnarTopology(ionWaterBytes, syncCtx)).representative;
    attachIonWaterStructConn(oobOnlyModel, [-2, 8], [4, 1], [1, 1], [BondType.Flag.MetallicCoordination, BondType.Flag.Covalent], 2);
    assert.equal(StructConn.Provider.get(oobOnlyModel), undefined, 'all-OOB bonds attach no StructConn');

    // 2. Sanitized chain_ids containing NUL bytes do not corrupt structAsymMap.
    const nulChainBytes = packRawTopology({
        atomCount: 10,
        strings: {
            atom_names: ['N', 'CA', 'C', 'O', 'C1', 'O1'],
            comp_ids: ['ALA', 'GLY', 'LIG'],
            elements: ['N', 'C', 'O'],
            chain_ids: ['A\0B', 'A\0', '\0'],
        },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([0, 1, 2, 3, 0, 1, 2, 3, 4, 5]) },
            comp_id: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2]) },
            element: { dtype: 'u1', data: new Uint8Array([0, 1, 1, 2, 0, 1, 1, 2, 1, 2]) },
            chain_id: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2]) },
            seq_id: { dtype: 'i2', data: new Int16Array([1, 1, 1, 1, 1, 1, 1, 1, 10, 10]) },
            residue_index: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2]) },
        },
    });
    const nulModel = (await trajectoryFromColumnarTopology(nulChainBytes, syncCtx)).representative;
    const labelAsyms = Array.from(nulModel.atomicHierarchy.chains.label_asym_id.toArray());
    assert.ok(labelAsyms.every(id => !id.includes('\0')), 'NUL bytes stripped from label_asym_id');
    assert.equal(nulModel.properties.structAsymMap.size, labelAsyms.length);
    for (const id of labelAsyms) {
        const entry = nulModel.properties.structAsymMap.get(id);
        assert.ok(entry, `structAsymMap contains sanitized chain '${id}'`);
        assert.ok(nulModel.entities.getEntityIndex(entry.entity_id) >= 0);
    }

    // 3. 10-atom SOL reconciles to non-water non-polymer; 1-atom SOD vs 10-atom SOD distinguishes ion vs non-polymer.
    const bigAtoms = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'O1', 'O2'];
    const bigElems = ['C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'O', 'O'];
    const solSodBytes = packResidueList([
        { chain: 'A', seq: 1, comp: 'SOL', atoms: bigAtoms, elements: bigElems },
        { chain: 'B', seq: 2, comp: 'SOD', atoms: ['NA'], elements: ['NA'] },
        { chain: 'C', seq: 3, comp: 'SOD', atoms: bigAtoms, elements: bigElems },
    ]);
    const solSodModel = (await trajectoryFromColumnarTopology(solSodBytes, syncCtx)).representative;
    const solInfo = entityTypeForResidue(solSodModel, 0);
    assert.equal(solInfo.type, 'non-polymer', '10-atom SOL must be non-polymer');
    assert.equal(solInfo.molType, MoleculeType.Other, '10-atom SOL must not be Water');

    const sodIonInfo = entityTypeForResidue(solSodModel, 1);
    assert.equal(sodIonInfo.type, 'non-polymer');
    assert.equal(sodIonInfo.molType, MoleculeType.Ion, '1-atom SOD reconciles to MoleculeType.Ion');

    const sodLigInfo = entityTypeForResidue(solSodModel, 2);
    assert.equal(sodLigInfo.type, 'non-polymer');
    assert.equal(sodLigInfo.molType, MoleculeType.Other, '10-atom SOD reconciles to non-ion MoleculeType.Other');
    assert.equal(
        solSodModel.properties.chemicalComponentMap.get('SOD')?.type,
        'non-polymer',
        'mixed-size SOD keeps chem_comp type non-polymer rather than globally forcing ion',
    );
});

test('codec.ts and trajectory.ts validate column lengths, NaN bond indices, and oversized planar buffers', async () => {
    const base = {
        atomCount: 2,
        atomNames: ['C1', 'C2'],
        compIds: ['LIG', 'LIG'],
        seqIds: new Int32Array([1, 1]),
        residueIndices: new Uint32Array([0, 0]),
    };

    // packTopology rejects mismatched per-atom column lengths (required and optional).
    assert.throws(() => packTopology({ ...base, atomNames: ['C1'] }), /lengths? must match atomCount/);
    assert.throws(() => packTopology({ ...base, chainIds: ['A'] }), /lengths? must match atomCount/);
    assert.throws(() => packTopology({ ...base, elements: ['C'] }), /lengths? must match atomCount/);
    assert.throws(() => packTopology({ ...base, bFactors: new Float32Array([1]) }), /lengths? must match atomCount/);
    assert.throws(() => packTopology({ ...base, occupancies: new Float32Array([1]) }), /lengths? must match atomCount/);
    assert.throws(() => packTopology({ ...base, formalCharges: new Int32Array([0]) }), /lengths? must match atomCount/);

    // packTopology rejects NaN bond indices in both single-bond and multi-bond paths.
    assert.throws(
        () => packTopology({ ...base, bondAtomA: [Number.NaN], bondAtomB: [1] }),
        /Bond atom index out of range/,
    );
    assert.throws(
        () => packTopology({ ...base, bondAtomA: [0, Number.NaN], bondAtomB: [1, 0] }),
        /Bond atom index out of range/,
    );

    // Decoder rejects mismatched per-atom column lengths in AMTP payload.
    const badStrLen = packRawTopology({
        atomCount: 3,
        strings: { atom_names: ['C1', 'C2'], comp_ids: ['LIG'], elements: ['C'] },
        scalars: { seq_id: 1, residue_index: 0 },
        columns: { atom_name: { dtype: 'u1', data: new Uint8Array([0, 1]) } },
    });
    await assert.rejects(() => trajectoryFromColumnarTopology(badStrLen, syncCtx), /Invalid topology column length/);

    const badIntLen = packRawTopology({
        atomCount: 3,
        strings: { atom_names: ['C'], comp_ids: ['LIG'], elements: ['C'] },
        scalars: { residue_index: 0 },
        columns: { seq_id: { dtype: 'i4', data: new Int32Array([1, 2]) } },
    });
    await assert.rejects(() => trajectoryFromColumnarTopology(badIntLen, syncCtx), /Invalid `seq_id` column length/);

    const badFloatLen = packRawTopology({
        atomCount: 3,
        strings: { atom_names: ['C'], comp_ids: ['LIG'], elements: ['C'] },
        scalars: { seq_id: 1, residue_index: 0 },
        columns: { b_factor: { dtype: 'f4', data: new Float32Array([10, 20]) } },
    });
    await assert.rejects(() => trajectoryFromColumnarTopology(badFloatLen, syncCtx), /Invalid `b_factor` column length/);

    // CoordinateFrames slices z strictly to [2*n, 3*n) even when the planar buffer is oversized.
    const n = 4;
    const oversized = Float32Array.from({ length: n * 3 + 9 }, (_, i) => i + 1);
    const frame = new CoordinateFrames(n).get(0, oversized);
    assert.equal(frame.x.length, n);
    assert.equal(frame.y.length, n);
    assert.equal(frame.z.length, n);
    assert.deepEqual(Array.from(frame.x), [1, 2, 3, 4]);
    assert.deepEqual(Array.from(frame.y), [5, 6, 7, 8]);
    assert.deepEqual(Array.from(frame.z), [9, 10, 11, 12]);
});

function buildPeptideBackbone(nRes, phiDeg, psiDeg) {
    const deg = Math.PI / 180;
    const sub = (u, v) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
    const cross = (u, v) => [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const norm = v => {
        const len = Math.hypot(v[0], v[1], v[2]);
        return [v[0] / len, v[1] / len, v[2] / len];
    };
    const place = (a, b, c, length, angleDeg, dihedralDeg) => {
        const bc = norm(sub(c, b));
        const n = norm(cross(norm(sub(b, a)), bc));
        const m = cross(n, bc);
        const th = angleDeg * deg;
        const ph = dihedralDeg * deg;
        const d1 = -Math.cos(th);
        const d2 = Math.sin(th) * Math.cos(ph);
        const d3 = Math.sin(th) * Math.sin(ph);
        return [
            c[0] + length * (d1 * bc[0] + d2 * m[0] + d3 * n[0]),
            c[1] + length * (d1 * bc[1] + d2 * m[1] + d3 * n[1]),
            c[2] + length * (d1 * bc[2] + d2 * m[2] + d3 * n[2]),
        ];
    };
    const xyz = [];
    // Seed residue 0 backbone (N, CA, C).
    let prevC = [-1.329, 0, 0];
    let currN = [0, 0, 0];
    let currCA = [1.458 * Math.cos(58.3 * deg), 1.458 * Math.sin(58.3 * deg), 0];
    for (let r = 0; r < nRes; r++) {
        const currC = place(prevC, currN, currCA, 1.525, 111.2, phiDeg);
        const currO = place(currN, currCA, currC, 1.231, 120.8, psiDeg + 180);
        xyz.push(currN, currCA, currC, currO);
        const nextN = place(currN, currCA, currC, 1.329, 116.2, psiDeg);
        const nextCA = place(currCA, currC, nextN, 1.458, 121.7, 180);
        prevC = currC;
        currN = nextN;
        currCA = nextCA;
    }
    return xyz;
}

test('dynamic secondary structure updates across frames and degenerate frame-0 defers atomicRanges', async t => {
    // 1. Dynamic secondary structure: frame 0 ideal alpha-helix -> frame 1 extended coil.
    const nHelixRes = 12;
    const nHelixAtoms = nHelixRes * 4;
    const helixBytes = packResidueList(
        Array.from({ length: nHelixRes }, (_, r) => ({
            chain: 'A',
            seq: r + 1,
            comp: 'ALA',
            atoms: ['N', 'CA', 'C', 'O'],
            elements: ['N', 'C', 'C', 'O'],
        })),
    );
    const frame0Helix = planarCoords(buildPeptideBackbone(nHelixRes, -57, -47));
    const frame1Coil = planarCoords(buildPeptideBackbone(nHelixRes, -180, 180));
    const twoFrames = new Float32Array(nHelixAtoms * 3 * 2);
    twoFrames.set(frame0Helix, 0);
    twoFrames.set(frame1Coil, nHelixAtoms * 3);

    const ssPlugin = new PluginContext(DefaultPluginSpec());
    await ssPlugin.init();
    t.after(() => ssPlugin.dispose());
    const ssBackend = new CoordinateBackend({
        plugin: ssPlugin,
        source: {
            kind: 'coordinates',
            model: { data: helixBytes, format: TOPOLOGY_FORMAT, binary: true },
            frame_count: 2,
            atom_count: nHelixAtoms,
            frames_data: new Uint8Array(twoFrames.buffer),
            frames_url: null,
        },
        onReady() {},
        onError(e) { throw e; },
    });
    t.after(() => ssBackend.dispose());
    await loadTrajectoryStructure(
        ssPlugin,
        { kind: 'data', data: helixBytes, format: TOPOLOGY_FORMAT },
        () => 0,
        ssBackend,
    );
    const countHelixResidues = () => {
        const structure = ssPlugin.managers.structure.hierarchy.current.structures[0].cell.obj.data;
        const ssMap = SecondaryStructureProvider.get(structure).value;
        assert.ok(ssMap, 'SecondaryStructureProvider value must be attached');
        const unit = structure.units[0];
        const ss = ssMap.get(unit.invariantId);
        assert.ok(ss);
        let helixCount = 0;
        for (let i = 0; i < ss.type.length; i++) {
            if (SecondaryStructureType.is(ss.type[i], SecondaryStructureType.Flag.Helix)) helixCount++;
        }
        return helixCount;
    };
    assert.ok(countHelixResidues() >= 6, 'frame 0 alpha-helix must be classified as helix by DSSP');
    const commitFrame1 = ssBackend.prepare(1);
    assert.ok(commitFrame1);
    await commitFrame1();
    assert.equal(countHelixResidues(), 0, 'frame 1 extended coil must dynamically update to non-helix');

    // 2. All-zero frame 0 on coordinate-free topology defers atomicRanges without spurious cyclic ranges.
    const gapSeq = [1, 2, 3, 10, 11, 12];
    const gapRes = gapSeq.length;
    const gapAtoms = gapRes * 4;
    const gapBytes = packResidueList(
        gapSeq.map(seq => ({
            chain: 'A',
            seq,
            comp: 'ALA',
            atoms: ['N', 'CA', 'C', 'O'],
            elements: ['N', 'C', 'C', 'O'],
        })),
    );
    const linearXyz = [];
    for (let r = 0; r < gapRes; r++) {
        const x0 = r < 3 ? r * 3.8 : 30.07 + (r - 3) * 3.8;
        linearXyz.push([x0, 0, 0], [x0 + 1.45, 0, 0], [x0 + 2.47, 0, 0], [x0 + 2.47, 1.23, 0]);
    }
    const zeroThenLinear = new Float32Array(gapAtoms * 3 * 2);
    // Frame 0 left all zeros; frame 1 gets valid gapped linear coordinates.
    zeroThenLinear.set(planarCoords(linearXyz), gapAtoms * 3);

    const degPlugin = new PluginContext(DefaultPluginSpec());
    await degPlugin.init();
    t.after(() => degPlugin.dispose());
    const degBackend = new CoordinateBackend({
        plugin: degPlugin,
        source: {
            kind: 'coordinates',
            model: { data: gapBytes, format: TOPOLOGY_FORMAT, binary: true },
            frame_count: 2,
            atom_count: gapAtoms,
            frames_data: new Uint8Array(zeroThenLinear.buffer),
            frames_url: null,
        },
        onReady() {},
        onError(e) { throw e; },
    });
    t.after(() => degBackend.dispose());
    await loadTrajectoryStructure(
        degPlugin,
        { kind: 'data', data: gapBytes, format: TOPOLOGY_FORMAT },
        () => 0,
        degBackend,
        { skipDefaultPreset: true },
    );
    const modelAtFrame0 = degPlugin.managers.structure.hierarchy.current.structures[0].cell.obj.data.models[0];
    assert.equal(modelAtFrame0.atomicRanges.cyclicPolymerMap.size, 0, 'all-zero frame 0 must not create spurious cyclic ranges');

    const commitLinear = degBackend.prepare(1);
    assert.ok(commitLinear);
    await commitLinear();
    const modelAtFrame1 = degPlugin.managers.structure.hierarchy.current.structures[0].cell.obj.data.models[0];
    assert.equal(modelAtFrame1.atomicRanges.cyclicPolymerMap.size, 0);
    assert.deepEqual(Array.from(modelAtFrame1.atomicRanges.gapRanges), [8, 15]);
    assert.equal(modelAtFrame1.atomicRanges.polymerRanges.length, 4);
});

test('AMBER/CHARMM DNA & RNA CCD HETATM drugs stay non-polymer while real AMBER G-quadruplex DNA stays polymer', async () => {
    const drugAtoms = ['C1', 'C2', 'C3', 'N1', 'O1'];
    const drugElems = ['C', 'C', 'C', 'N', 'O'];
    const rnaAtoms = ['P', "O3'", "C4'", "C3'", "O2'", "C1'", 'N9'];
    const rnaElems = ['P', 'O', 'C', 'C', 'O', 'C', 'N'];
    const dna5Atoms = ["C4'", "C3'", "O3'", "C1'", 'N9'];
    const dna5Elems = ['C', 'C', 'O', 'C', 'N'];
    const dnaAtoms = ['P', "C4'", "C3'", "O3'", "C1'", 'N9'];
    const dnaElems = ['P', 'C', 'C', 'O', 'C', 'N'];

    // 1. PDB with HETATM drugs colliding with AMBER_CHARMM_DNA_NAMES / AMBER_CHARMM_RNA_NAMES.
    const hetBytes = packResidueList([
        { chain: 'A', seq: 1, comp: 'ALA', recordType: 'ATOM', atoms: ['N', 'CA', 'C', 'O'], elements: ['N', 'C', 'C', 'O'] },
        { chain: 'A', seq: 501, comp: 'DU5', recordType: 'HETATM', atoms: drugAtoms, elements: drugElems },
        { chain: 'A', seq: 502, comp: 'DA5', recordType: 'HETATM', atoms: drugAtoms, elements: drugElems },
        { chain: 'A', seq: 503, comp: 'DA3', recordType: 'HETATM', atoms: drugAtoms, elements: drugElems },
        { chain: 'A', seq: 504, comp: 'DI3', recordType: 'HETATM', atoms: drugAtoms, elements: drugElems },
        { chain: 'A', seq: 505, comp: 'DU3', recordType: 'HETATM', atoms: dna5Atoms, elements: dna5Elems },
        { chain: 'A', seq: 506, comp: 'A5', recordType: 'HETATM', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'A', seq: 507, comp: 'C3', recordType: 'HETATM', atoms: rnaAtoms, elements: rnaElems },
        { chain: 'A', seq: 508, comp: 'G5', recordType: 'HETATM', atoms: rnaAtoms, elements: rnaElems },
    ]);
    const hetModel = (await trajectoryFromColumnarTopology(hetBytes, syncCtx)).representative;
    assert.equal(entityTypeForResidue(hetModel, 0).type, 'polymer');
    for (let r = 1; r <= 8; r++) {
        const info = entityTypeForResidue(hetModel, r);
        assert.equal(info.type, 'non-polymer', `HETATM residue ${r} must stay non-polymer`);
        assert.equal(info.molType, MoleculeType.Other, `HETATM residue ${r} must be MoleculeType.Other`);
    }

    // 2. Real AMBER G-quadruplex DNA (DA5/DG5/DG/DG3/DT3) classifies as DNA polymer (both chainless/no-HETATM and ATOM).
    const gqResidues = [
        { chain: 'A', seq: 1, comp: 'DA5', atoms: dna5Atoms, elements: dna5Elems },
        { chain: 'A', seq: 2, comp: 'DG', atoms: dnaAtoms, elements: dnaElems },
        { chain: 'A', seq: 3, comp: 'DG3', atoms: dnaAtoms, elements: dnaElems },
        { chain: 'B', seq: 1, comp: 'DG5', atoms: dna5Atoms, elements: dna5Elems },
        { chain: 'B', seq: 2, comp: 'DG', atoms: dnaAtoms, elements: dnaElems },
        { chain: 'B', seq: 3, comp: 'DT3', atoms: ['P', "C4'", "C3'", "O3'", "C1'", 'N1'], elements: dnaElems },
    ];
    for (const withHet of [false, true]) {
        const list = withHet
            ? [
                ...gqResidues.map(r => ({ ...r, recordType: 'ATOM' })),
                { chain: 'C', seq: 501, comp: 'DU5', recordType: 'HETATM', atoms: drugAtoms, elements: drugElems },
            ]
            : gqResidues;
        const model = (await trajectoryFromColumnarTopology(packResidueList(list), syncCtx)).representative;
        for (let r = 0; r < gqResidues.length; r++) {
            const info = entityTypeForResidue(model, r);
            assert.equal(info.type, 'polymer', `${gqResidues[r].comp} (withHet=${withHet}) must be polymer`);
            assert.equal(info.molType, MoleculeType.DNA, `${gqResidues[r].comp} (withHet=${withHet}) must be DNA`);
        }
        if (withHet) {
            const du5 = entityTypeForResidue(model, gqResidues.length);
            assert.equal(du5.type, 'non-polymer');
            assert.equal(du5.molType, MoleculeType.Other);
        }
    }
});

test('expanded cofactors demote consecutively without HETATM and 1-atom CA2 classifies as Ion', async () => {
    const riboAtoms = ['P', "O3'", "C4'", "C3'", "O2'", "C1'", 'N9'];
    const riboElems = ['P', 'O', 'C', 'C', 'O', 'C', 'N'];
    const deoxyAtoms = ['P', "O3'", "C4'", "C3'", "C1'", 'N9'];
    const deoxyElems = ['P', 'O', 'C', 'C', 'C', 'N'];

    const cofResidues = [
        { chain: 'A', seq: 1, comp: 'ALA', atoms: ['N', 'CA', 'C', 'O'], elements: ['N', 'C', 'C', 'O'] },
        { chain: 'A', seq: 501, comp: 'PCP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 502, comp: 'PCP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 510, comp: 'IMP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 511, comp: 'IMP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 520, comp: 'DTP', atoms: deoxyAtoms, elements: deoxyElems },
        { chain: 'A', seq: 521, comp: 'DTP', atoms: deoxyAtoms, elements: deoxyElems },
        { chain: 'A', seq: 530, comp: 'GCP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 531, comp: 'GCP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 540, comp: 'AGS', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 541, comp: 'AGS', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 550, comp: 'IDP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 551, comp: 'IDP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 560, comp: 'GSP', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 561, comp: 'UPG', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 562, comp: 'MTA', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 563, comp: 'ADN', atoms: riboAtoms, elements: riboElems },
        { chain: 'A', seq: 564, comp: 'G2P', atoms: riboAtoms, elements: riboElems },
    ];
    const cofBytes = packResidueList(cofResidues);
    assert.equal(decodeAmtpHeader(cofBytes).strings.record_types, undefined, 'hasHetatm must be false');
    const cofModel = (await trajectoryFromColumnarTopology(cofBytes, syncCtx)).representative;
    assert.equal(entityTypeForResidue(cofModel, 0).type, 'polymer');
    for (let r = 1; r < cofResidues.length; r++) {
        const info = entityTypeForResidue(cofModel, r);
        assert.equal(info.type, 'non-polymer', `${cofResidues[r].comp} ${cofResidues[r].seq} must demote to non-polymer`);
        assert.equal(info.molType, MoleculeType.Other, `${cofResidues[r].comp} ${cofResidues[r].seq} must be MoleculeType.Other`);
    }

    // 1-atom CA2 is Ion while multi-atom CA2 ligand stays Other.
    const ca2IonModel = (await trajectoryFromColumnarTopology(
        packResidueList([{ chain: 'I', seq: 1, comp: 'CA2', atoms: ['CA'], elements: ['CA'] }]),
        syncCtx,
    )).representative;
    const ca2Ion = entityTypeForResidue(ca2IonModel, 0);
    assert.equal(ca2Ion.type, 'non-polymer');
    assert.equal(ca2Ion.subtype, 'ion');
    assert.equal(ca2Ion.molType, MoleculeType.Ion);

    const ca2MixedModel = (await trajectoryFromColumnarTopology(
        packResidueList([
            { chain: 'I', seq: 1, comp: 'CA2', atoms: ['CA'], elements: ['CA'] },
            { chain: 'L', seq: 2, comp: 'CA2', atoms: ['C1', 'C2', 'O1'], elements: ['C', 'C', 'O'] },
        ]),
        syncCtx,
    )).representative;
    assert.equal(entityTypeForResidue(ca2MixedModel, 0).molType, MoleculeType.Ion);
    assert.equal(entityTypeForResidue(ca2MixedModel, 1).molType, MoleculeType.Other);
});

test('protein cap heuristics enforce directional adjacency, NMA scoping, and free FMT formate exclusion', async () => {
    const protAtoms = ['N', 'CA', 'C', 'O'];
    const protElems = ['N', 'C', 'C', 'O'];
    const aceAtoms = ['CH3', 'C', 'O'];
    const aceElems = ['C', 'C', 'O'];
    const nmeAtoms = ['N', 'CH3'];
    const nmeElems = ['N', 'C'];

    // 1. Reverse-order ACE 2 before ALA 1 and NME 9 after ALA 10 (chainless) must NOT create orphan polymer chains.
    const revModel = (await trajectoryFromColumnarTopology(
        packResidueList([
            { seq: 2, comp: 'ACE', atoms: aceAtoms, elements: aceElems },
            { seq: 1, comp: 'ALA', atoms: protAtoms, elements: protElems },
            { seq: 2, comp: 'GLY', atoms: protAtoms, elements: protElems },
            { seq: 10, comp: 'VAL', atoms: protAtoms, elements: protElems },
            { seq: 9, comp: 'NME', atoms: nmeAtoms, elements: nmeElems },
        ]),
        syncCtx,
    )).representative;
    assert.equal(entityTypeForResidue(revModel, 0).type, 'non-polymer', 'reverse-order ACE 2 must stay non-polymer');
    assert.equal(entityTypeForResidue(revModel, 1).type, 'polymer');
    assert.equal(entityTypeForResidue(revModel, 2).type, 'polymer');
    assert.equal(entityTypeForResidue(revModel, 3).type, 'polymer');
    assert.equal(entityTypeForResidue(revModel, 4).type, 'non-polymer', 'reverse-order NME 9 must stay non-polymer');
    const revPolyChains = Array.from({ length: revModel.atomicHierarchy.chains._rowCount }, (_, c) => {
        const eIdx = revModel.entities.getEntityIndex(revModel.atomicHierarchy.chains.label_entity_id.value(c));
        return revModel.entities.data.type.value(eIdx) === 'polymer' ? 1 : 0;
    }).reduce((a, b) => a + b, 0);
    assert.equal(revPolyChains, 1, 'no orphan 1-residue polymer chains from reverse-order caps');

    // 2. Scoped NMA promotion: C-cap NMA stays in polymer while free NMA stays non-polymer/Other (NOT Protein).
    const nmaModel = (await trajectoryFromColumnarTopology(
        packResidueList([
            { chain: 'A', seq: 1, comp: 'ALA', atoms: protAtoms, elements: protElems },
            { chain: 'A', seq: 2, comp: 'NMA', atoms: nmeAtoms, elements: nmeElems },
            { chain: 'B', seq: 200, comp: 'NMA', atoms: nmeAtoms, elements: nmeElems },
        ]),
        syncCtx,
    )).representative;
    assert.equal(entityTypeForResidue(nmaModel, 0).type, 'polymer');
    assert.equal(entityTypeForResidue(nmaModel, 1).type, 'polymer', 'C-cap NMA 2 stays in polymer entity');
    const freeNma = entityTypeForResidue(nmaModel, 2);
    assert.equal(freeNma.type, 'non-polymer', 'free NMA stays non-polymer');
    assert.equal(freeNma.molType, MoleculeType.Other, 'free NMA must not globally become MoleculeType.Protein');

    // 3. Free 2-oxygen FMT before ALA 1 stays non-polymer; unbonded HETATM 1-O FMT stays non-polymer;
    //    covalently bonded HETATM 1-O FMT and non-HETATM 1-O FMT promote as N-caps; normal ACE/NME/CT3 still promote.
    const fmtFreeModel = (await trajectoryFromColumnarTopology(
        packResidueList([
            { chain: 'A', seq: 0, comp: 'FMT', atoms: ['C', 'O1', 'O2'], elements: ['C', 'O', 'O'] },
            { chain: 'A', seq: 1, comp: 'ALA', atoms: protAtoms, elements: protElems },
            { chain: 'B', seq: 0, comp: 'FMT', recordType: 'HETATM', atoms: ['C', 'O'], elements: ['C', 'O'] },
            { chain: 'B', seq: 1, comp: 'ALA', recordType: 'ATOM', atoms: protAtoms, elements: protElems },
            { chain: 'C', seq: 0, comp: 'FMT', recordType: 'ATOM', atoms: ['C', 'O', 'H'], elements: ['C', 'O', 'H'] },
            { chain: 'C', seq: 1, comp: 'MET', recordType: 'ATOM', atoms: protAtoms, elements: protElems },
            { chain: 'D', seq: 99999, comp: 'ACE', recordType: 'ATOM', atoms: aceAtoms, elements: aceElems },
            { chain: 'D', seq: 0, comp: 'ALA', recordType: 'ATOM', atoms: protAtoms, elements: protElems },
            { chain: 'D', seq: 1, comp: 'NME', recordType: 'ATOM', atoms: nmeAtoms, elements: nmeElems },
        ]),
        syncCtx,
    )).representative;
    const entityByChainSeqComp = (model, chain, seq, comp) => {
        const { residueAtomSegments, chainAtomSegments, atoms, residues, chains } = model.atomicHierarchy;
        for (let r = 0; r < residues._rowCount; r++) {
            const atomIdx = residueAtomSegments.offsets[r];
            const cIdx = chainAtomSegments.index[atomIdx];
            if (
                chains.auth_asym_id.value(cIdx) === chain
                && residues.auth_seq_id.value(r) === seq
                && atoms.label_comp_id.value(atomIdx) === comp
            ) {
                return entityTypeForResidue(model, r);
            }
        }
        throw new Error(`Residue ${chain}:${comp}:${seq} not found`);
    };
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'A', 0, 'FMT').type, 'non-polymer', '2-oxygen FMT before ALA 1 must stay non-polymer');
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'A', 1, 'ALA').type, 'polymer');
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'B', 0, 'FMT').type, 'non-polymer', 'unbonded HETATM FMT must stay non-polymer');
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'B', 1, 'ALA').type, 'polymer');
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'C', 0, 'FMT').type, 'polymer', 'ATOM 1-oxygen N-formyl FMT promotes to polymer');
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'C', 1, 'MET').type, 'polymer');
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'D', 99999, 'ACE').type, 'polymer', 'GROMACS 99999->0 wrapped ACE promotes to polymer');
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'D', 0, 'ALA').type, 'polymer');
    assert.equal(entityByChainSeqComp(fmtFreeModel, 'D', 1, 'NME').type, 'polymer', 'NME C-cap promotes to polymer');

    // Covalently bonded HETATM 1-oxygen FMT (atom 0 C bonded to atom 2 ALA.N) promotes to polymer.
    const fmtBondedModel = (await trajectoryFromColumnarTopology(
        packResidueList(
            [
                { chain: 'A', seq: 0, comp: 'FMT', recordType: 'HETATM', atoms: ['C', 'O'], elements: ['C', 'O'] },
                { chain: 'A', seq: 1, comp: 'ALA', recordType: 'ATOM', atoms: protAtoms, elements: protElems },
            ],
            { bondAtomA: new Uint32Array([0]), bondAtomB: new Uint32Array([2]) },
        ),
        syncCtx,
    )).representative;
    assert.equal(entityByChainSeqComp(fmtBondedModel, 'A', 0, 'FMT').type, 'polymer', 'covalently bonded HETATM 1-O FMT promotes to polymer');
    assert.equal(entityByChainSeqComp(fmtBondedModel, 'A', 1, 'ALA').type, 'polymer');
});

