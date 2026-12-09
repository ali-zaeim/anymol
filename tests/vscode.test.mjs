import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as esbuild from 'esbuild';
import { decodeCoordinates } from '../js/codec.ts';
import { compileMolstar, installDomStub } from './helpers.mjs';
import {
    basename,
    classifyPath,
    EXTENSION_ONLY_SUFFIXES,
    FORMAT_BY_SUFFIX,
    normalizePdbId,
    parseCssColor,
    rankSiblingCandidates,
    validatePdbIdInput,
} from '../vscode/src/formats.ts';
import { LoopbackFrameServer } from '../vscode/src/frame-server.ts';
import {
    clearTrajectoryIndexCache,
    decodeLammpstrjFrame,
    decodeXtcFrame,
    decodeXtcFrameCompact,
    MAX_IO_CHUNK,
    openDcdStreamer,
    openLammpstrjStreamer,
    openNctrajStreamer,
    openTrrStreamer,
    openXtcStreamer,
    readExact,
    sizeOfInt,
    sizeOfInts,
} from '../vscode/src/streamers.ts';
import { compileGromacsTop } from '../vscode/src/top.ts';
import { loadGromacsTpr } from '../vscode/src/topologies.ts';
import { StreamerWorkerPool } from '../vscode/src/worker-client.ts';

installDomStub();

const { trajectoryFromColumnarTopology } = await compileMolstar(`
    export { trajectoryFromColumnarTopology } from './playback/topology.ts';
`);
const syncCtx = { shouldUpdate: false, update: async () => {} };

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function findPythonWithMda() {
    const venvPy = process.platform === 'win32'
        ? join(repoRoot, '.venv', 'Scripts', 'python.exe')
        : join(repoRoot, '.venv', 'bin', 'python');
    const candidates = [venvPy, 'python3', 'python'];
    for (const cmd of candidates) {
        if (cmd === venvPy && !existsSync(cmd)) continue;
        try {
            execFileSync(cmd, ['-c', 'import MDAnalysis, MDAnalysisTests'], { stdio: 'ignore' });
            return cmd;
        } catch {
            // Try next candidate.
        }
    }
    return null;
}

test('VS Code formats stay in sync with Python sources and extension manifest', async () => {
    const [pythonSources, manifestRaw] = await Promise.all([
        readFile(resolve(repoRoot, 'src/anymol/_sources.py'), 'utf8'),
        readFile(resolve(repoRoot, 'vscode/package.json'), 'utf8'),
    ]);

    const suffixBlock = /_FORMAT_BY_SUFFIX\s*=\s*\{([\s\S]*?)\n\}/.exec(pythonSources);
    assert.ok(suffixBlock, 'Could not locate _FORMAT_BY_SUFFIX in _sources.py');
    const pythonSuffixes = Object.fromEntries(
        [...suffixBlock[1].matchAll(/"(\.[a-z0-9]+)":\s*"([a-z0-9_]+)"/g)]
            .map(([, suffix, format]) => [suffix, format]),
    );

    const binaryBlock = /_BINARY_FORMATS\s*=\s*\{([^}]+)\}/.exec(pythonSources);
    assert.ok(binaryBlock, 'Could not locate _BINARY_FORMATS in _sources.py');
    const pythonBinaries = new Set(
        [...binaryBlock[1].matchAll(/"([a-z0-9_]+)"/g)].map(([, format]) => format),
    );

    assert.deepEqual(
        Object.keys(FORMAT_BY_SUFFIX).sort(),
        Object.keys(pythonSuffixes).sort(),
        'FORMAT_BY_SUFFIX keys must match _FORMAT_BY_SUFFIX in _sources.py',
    );
    for (const [suffix, rule] of Object.entries(FORMAT_BY_SUFFIX)) {
        assert.equal(rule.publicFormat, pythonSuffixes[suffix], `Public format mismatch for ${suffix}`);
        assert.equal(rule.binary, pythonBinaries.has(rule.publicFormat), `Binary flag mismatch for ${suffix}`);
        assert.equal(
            rule.parserFormat,
            rule.publicFormat === 'bcif' ? 'mmcif' : rule.publicFormat,
            `Parser format mismatch for ${suffix}`,
        );
    }

    const allRegisteredSuffixes = [
        ...Object.keys(FORMAT_BY_SUFFIX),
        ...Object.keys(EXTENSION_ONLY_SUFFIXES),
    ].sort();
    const manifest = JSON.parse(manifestRaw);
    const selectors = manifest.contributes.customEditors[0].selector.map(item => item.filenamePattern);
    assert.deepEqual(
        selectors.map(pattern => pattern.slice(1)).sort(),
        allRegisteredSuffixes,
        'customEditors selector must cover FORMAT_BY_SUFFIX + EXTENSION_ONLY_SUFFIXES',
    );

    const previewMenu = manifest.contributes.menus['editor/title']
        .find(entry => entry.command === 'anymol.openPreview');
    const previewRegexBody = /resourceExtname =~ \/(.+)\/i/.exec(previewMenu.when)?.[1];
    assert.ok(previewRegexBody, 'Missing resourceExtname regex on anymol.openPreview');
    const previewRegex = new RegExp(previewRegexBody, 'i');
    for (const [suffix, rule] of Object.entries({ ...FORMAT_BY_SUFFIX, ...EXTENSION_ONLY_SUFFIXES })) {
        assert.equal(
            previewRegex.test(suffix.toUpperCase()),
            !rule.binary,
            `openPreview when-clause mismatch for ${suffix}`,
        );
    }

    const pairMenu = manifest.contributes.menus['explorer/context']
        .find(entry => entry.command === 'anymol.openPair');
    const pairRegexBody = /resourceExtname =~ \/(.+)\/i/.exec(pairMenu.when)?.[1];
    assert.ok(pairRegexBody, 'Missing resourceExtname regex on anymol.openPair');
    const pairRegex = new RegExp(pairRegexBody, 'i');
    for (const suffix of [...allRegisteredSuffixes, '.lammpstrj']) {
        assert.equal(pairRegex.test(suffix), true, `openPair when-clause should match ${suffix}`);
    }
    assert.equal(pairRegex.test('.py'), false);
});

test('path classification, PDB validation, candidate ranking, and CSS color parsing', () => {
    assert.equal(basename('C:\\sim\\run1\\5G53.CIF'), '5G53.CIF');
    assert.deepEqual(classifyPath('/data/5G53.BCIF'), {
        name: '5G53.BCIF',
        stem: '5g53',
        suffix: '.bcif',
        role: 'structure',
        publicFormat: 'bcif',
        format: 'mmcif',
        binary: true,
        text: false,
    });
    assert.deepEqual(classifyPath('/sim/topol.tpr'), {
        name: 'topol.tpr',
        stem: 'topol',
        suffix: '.tpr',
        role: 'structure',
        publicFormat: 'tpr',
        format: 'tpr',
        binary: true,
        text: false,
    });
    assert.equal(classifyPath('/data/dump.lammpstrj'), null);
    assert.equal(classifyPath('/data/dump.lammpstrj', { allowDialogFormats: true })?.format, 'lammpstrj');
    assert.equal(classifyPath('/data/dump.lammpstrj', { allowDialogFormats: true })?.binary, false);
    assert.equal(classifyPath('.gitignore'), null);
    assert.equal(classifyPath('trailing.'), null);

    assert.equal(normalizePdbId(' 5G53 '), '5g53');
    assert.equal(normalizePdbId('PDB_00001QYN'), 'pdb_00001qyn');
    assert.equal(normalizePdbId('1qyn.cif'), null);
    assert.equal(normalizePdbId('../1qyn'), null);
    assert.equal(validatePdbIdInput('5g53'), null);
    assert.match(validatePdbIdInput(''), /Enter a PDB ID/);
    assert.match(validatePdbIdInput('invalid'), /4-character PDB ID/);

    assert.deepEqual(
        rankSiblingCandidates('/sim/adk.xtc', [
            'README.md', 'adk.xtc', 'topol.tpr', 'adk.pdb', 'adk.tpr', 'frame2.gro', 'frame10.gro',
        ], 'model'),
        [
            { name: 'adk.tpr', stemMatch: true, role: 'structure' },
            { name: 'adk.pdb', stemMatch: true, role: 'structure' },
            { name: 'topol.tpr', stemMatch: false, role: 'structure' },
            { name: 'frame2.gro', stemMatch: false, role: 'structure' },
            { name: 'frame10.gro', stemMatch: false, role: 'structure' },
        ],
    );
    assert.deepEqual(
        rankSiblingCandidates('/sim/adk.psf', ['adk.psf', 'equil.xtc', 'adk.xtc', 'dump.lammpstrj'], 'trajectory'),
        [
            { name: 'adk.xtc', stemMatch: true, role: 'trajectory' },
            { name: 'dump.lammpstrj', stemMatch: false, role: 'trajectory' },
            { name: 'equil.xtc', stemMatch: false, role: 'trajectory' },
        ],
    );

    assert.equal(parseCssColor('#1e1e1e'), 0x1e1e1e);
    assert.equal(parseCssColor(' #abc '), 0xaabbcc);
    assert.equal(parseCssColor('#112233cc'), 0x112233);
    assert.equal(parseCssColor('0x0A1B2C'), 0x0a1b2c);
    assert.equal(parseCssColor('rgb(30, 40, 50)'), (30 << 16) | (40 << 8) | 50);
    assert.equal(parseCssColor('rgba(255 128 0 / 0.5)'), (255 << 16) | (128 << 8) | 0);
    assert.equal(parseCssColor('rgb(300, 0, 0)'), null);
    assert.equal(parseCssColor('transparent'), null);
});

test('GROMACS .top compiler expands relative ../ #include, #ifdef/#elif, [ settles ], and solvent fallbacks', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'anymol-top-test-'));
    try {
        const toppar = join(dir, 'toppar');
        const sim = join(dir, 'sim');
        await mkdir(toppar, { recursive: true });
        await mkdir(sim, { recursive: true });

        await writeFile(join(toppar, 'peptide.itp'), [
            '[moleculetype]',
            'Peptide   3 ; nrexcl',
            '[ atoms ]',
            '  1   N   1   ALA    N   1  -0.40',
            '  2  CT   1   ALA   CA   1   0.10',
            '  3   C   1   ALA    C   1   0.30',
            '  4   N   2   GLY    N   2  -0.40',
            '  5  CT   2   GLY   CA   2   0.40',
            '[ bonds ]',
            '  1  2  1   0.145  300000',
            '  2  3  1   0.152  300000',
            '  3  4  1   0.133  400000',
            '[ constraints ]',
            '  4  5  1   0.145',
            '#ifdef POSRES',
            '#include "missing_posre_should_be_skipped.itp"',
            '#endif',
        ].join('\n'));

        await writeFile(join(sim, 'water.itp'), [
            '[ moleculetype ]',
            'WAT  2',
            '[ atoms ]',
            '1  OW  1  WAT  OW   1  -0.834  15.9994',
            '2  HW  1  WAT  HW1  1   0.417   1.008',
            '3  HW  1  WAT  HW2  1   0.417   1.008',
            '#ifdef FLEXIBLE',
            '[ bonds ]',
            '1 2 1',
            '1 3 1',
            '#elif RIGID_ALT',
            '[ settles ]',
            '1  1  0.09572  0.15139',
            '#else',
            '[ settles ]',
            '1  1  0.09572  0.15139',
            '#endif',
        ].join('\n'));

        const topFile = join(sim, 'topol.top');
        await writeFile(topFile, [
            '#include "nonexistent.ff/forcefield.itp"',
            '#include "../toppar/peptide.itp"',
            '#include "water.itp"',
            '[ system ]',
            'Solvated dimer with ions',
            '[molecules]',
            'Peptide   2',
            'WAT       2',
            'SOL       3',
            'NA        1',
            'CL        1',
        ].join('\n'));

        const compiled = await compileGromacsTop(topFile, {
            defines: { RIGID_ALT: '1' },
            expectedAtomCount: 30,
        });
        assert.equal(compiled.atomCount, 30);

        const traj = await trajectoryFromColumnarTopology(compiled.data, syncCtx);
        const model = traj.representative;
        assert.equal(model.atomicHierarchy.atoms._rowCount, 30);
        assert.equal(model.atomicHierarchy.residues._rowCount, 11);
    } finally {
        await rm(dir, { recursive: true, force: true });
    }
});

test('XTC magic 2023 (64-bit frame size) decodes identically to magic 1995', () => {
    const frame = new Uint8Array(56 + 2 * 12);
    const dv = new DataView(frame.buffer);
    dv.setInt32(0, 2023, false);
    dv.setInt32(4, 2, false);
    dv.setInt32(8, 0, false);
    dv.setFloat32(12, 0, false);
    dv.setInt32(52, 2, false);
    const nm = [0.15, 0.25, 0.35, -0.4, 0.5, 1.2];
    nm.forEach((v, idx) => dv.setFloat32(56 + idx * 4, v, false));
    const coords = decodeXtcFrame(frame);
    assert.deepEqual(
        [...coords].map(v => Number(v.toFixed(3))),
        [1.5, -4, 2.5, 5, 3.5, 12],
    );
});

test('random-access streamers (.xtc, .trr, .dcd, .nc) and .tpr loader match MDAnalysis', async t => {
    const python = findPythonWithMda();
    if (!python) {
        t.skip('Python with MDAnalysisTests is not available.');
        return;
    }

    const metaRaw = execFileSync(python, ['-c', `
import base64, json
import numpy as np
import MDAnalysis as mda
from MDAnalysis.tests import datafiles as df

def sample(top, traj):
    u = mda.Universe(top, traj)
    last = len(u.trajectory) - 1
    frames = {}
    for idx in sorted({0, min(2, last), last}):
        u.trajectory[idx]
        planar = np.ascontiguousarray(np.asarray(u.atoms.positions, dtype='<f4').T)
        frames[str(idx)] = base64.b64encode(planar.tobytes()).decode('ascii')
    return {'path': traj, 'top': top, 'n_atoms': int(u.atoms.n_atoms), 'n_frames': int(len(u.trajectory)), 'frames': frames}

u_nc = mda.Universe(df.NCDF, format='NCDF')
last_nc = len(u_nc.trajectory) - 1
u_nc.trajectory[last_nc]
nc_last = base64.b64encode(np.ascontiguousarray(np.asarray(u_nc.atoms.positions, dtype='<f4').T).tobytes()).decode('ascii')

print(json.dumps({
    'xtc': sample(df.TPR, df.XTC),
    'trr': sample(df.TPR, df.TRR),
    'dcd': sample(df.PSF, df.DCD),
    'nc': {'path': df.NCDF, 'n_atoms': int(u_nc.atoms.n_atoms), 'n_frames': int(len(u_nc.trajectory)), 'last_b64': nc_last},
}))
`], { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });

    const meta = JSON.parse(metaRaw);

    for (const [kind, opener] of [
        ['xtc', openXtcStreamer],
        ['trr', openTrrStreamer],
        ['dcd', openDcdStreamer],
    ]) {
        const info = meta[kind];
        const streamer = await opener(info.path);
        try {
            assert.equal(streamer.atomCount, info.n_atoms, `${kind} atomCount`);
            assert.equal(streamer.frameCount, info.n_frames, `${kind} frameCount`);
            for (const [frameStr, expectedB64] of Object.entries(info.frames)) {
                const got = await streamer.readFrame(Number(frameStr));
                const expBytes = Buffer.from(expectedB64, 'base64');
                const expected = new Float32Array(expBytes.buffer, expBytes.byteOffset, expBytes.byteLength / 4);
                assert.equal(got.length, expected.length);
                let maxDiff = 0;
                for (let i = 0; i < got.length; i++) {
                    const diff = Math.abs(got[i] - expected[i]);
                    if (diff > maxDiff) maxDiff = diff;
                }
                assert.ok(maxDiff < 1e-3, `${kind} frame ${frameStr} max coordinate diff ${maxDiff}`);
            }
        } finally {
            await streamer.close();
        }
    }

    const ncStreamer = await openNctrajStreamer(meta.nc.path);
    try {
        assert.equal(ncStreamer.atomCount, meta.nc.n_atoms);
        assert.equal(ncStreamer.frameCount, meta.nc.n_frames);
        const gotLast = await ncStreamer.readFrame(meta.nc.n_frames - 1);
        const expBuf = Buffer.from(meta.nc.last_b64, 'base64');
        const expLast = new Float32Array(expBuf.buffer, expBuf.byteOffset, expBuf.byteLength / 4);
        let maxDiff = 0;
        for (let i = 0; i < gotLast.length; i++) maxDiff = Math.max(maxDiff, Math.abs(gotLast[i] - expLast[i]));
        assert.ok(maxDiff < 1e-4, `NetCDF last frame diff ${maxDiff}`);
    } finally {
        await ncStreamer.close();
    }

    // Compact XTC decoding produces lossless uint16 steps that reconstruct bit-for-bit identical float32s.
    const rawXtc = await readFile(meta.xtc.path);
    const rawXtcDv = new DataView(rawXtc.buffer, rawXtc.byteOffset, rawXtc.byteLength);
    const xtcFrame0Bytes = 92 + Math.ceil(rawXtcDv.getUint32(88, false) / 4) * 4;
    const xtcChunk0 = rawXtc.subarray(0, xtcFrame0Bytes);
    const xtcF32 = decodeXtcFrame(xtcChunk0);
    const xtcCompact = decodeXtcFrameCompact(xtcChunk0);
    assert.equal(xtcCompact.encoding, 'uint16');
    assert.equal(xtcCompact.byteLength, xtcF32.byteLength / 2);
    const xtcRebuilt = decodeCoordinates(
        { encoding: 'uint16', atom_count: meta.xtc.n_atoms, origin: xtcCompact.origin, scale: xtcCompact.scale },
        xtcCompact.data,
    );
    assert.deepEqual(xtcRebuilt, xtcF32);

    const tprLoaded = await loadGromacsTpr(meta.xtc.top, { pythonPath: python });
    assert.equal(tprLoaded.atomCount, meta.xtc.n_atoms);
    assert.equal(tprLoaded.model.format, 'anymol-topology');
    assert.ok(tprLoaded.coordinates instanceof Float32Array);
    assert.equal(tprLoaded.coordinates.length, meta.xtc.n_atoms * 3);
    const tprModel = await trajectoryFromColumnarTopology(tprLoaded.model.data, syncCtx);
    assert.equal(tprModel.representative.atomicHierarchy.atoms._rowCount, meta.xtc.n_atoms);
});

async function loadExtensionWithHarness(harness) {
    globalThis.__anymolVscodeHarness = harness;
    const built = await esbuild.build({
        entryPoints: [resolve(repoRoot, 'vscode/src/extension.ts')],
        bundle: true,
        write: false,
        format: 'cjs',
        platform: 'node',
        target: 'es2022',
        external: ['vscode'],
    });
    const Module = await import('node:module');
    const mod = { exports: {} };
    const baseRequire = Module.createRequire(import.meta.url);
    const customRequire = id => (id === 'vscode' ? globalThis.__anymolVscodeHarness : baseRequire(id));
    const fn = new Function('exports', 'require', 'module', built.outputFiles[0].text);
    fn(mod.exports, customRequire, mod);
    return mod.exports;
}

function createVscodeHarness({
    filesByDir = {},
    config = {},
    remoteConfigOnly = {},
    isTrusted = true,
    workspacePath = '/workspace',
    colorThemeKind = 2,
    extensionRoot = resolve(repoRoot, 'vscode'),
} = {}) {
    class MockUri {
        constructor(scheme, path) {
            this.scheme = scheme;
            this.authority = '';
            this.path = path;
            this.query = '';
            this.fragment = '';
            this.fsPath = path;
        }
        with(change) {
            return new MockUri(change.scheme ?? this.scheme, change.path ?? this.path);
        }
        toString() {
            return `${this.scheme}://${this.path}`;
        }
        static file(path) {
            return new MockUri('file', path);
        }
        static parse(value) {
            const [scheme, rest] = value.split('://');
            return new MockUri(scheme, rest);
        }
        static joinPath(base, ...segments) {
            const clean = [base.path.replace(/\/+$/, ''), ...segments.map(s => s.replace(/^\/+|\/+$/g, ''))]
                .join('/');
            return base.with({ path: clean.startsWith('/') ? clean : `/${clean}` });
        }
    }

    const registeredCommands = new Map();
    const executedCommands = [];
    const contexts = new Map();
    const configListeners = new Set();
    const panels = [];
    let customProvider = null;
    let nextInput = undefined;
    const dialogQueue = [];

    function makePanel(viewType, title) {
        const messageListeners = new Set();
        const viewStateListeners = new Set();
        const disposeListeners = new Set();
        const posted = [];
        const panel = {
            viewType,
            title,
            active: true,
            visible: true,
            posted,
            webview: {
                options: {},
                html: '',
                cspSource: 'https://test.vscode-cdn.net',
                onDidReceiveMessage(cb) {
                    messageListeners.add(cb);
                    return { dispose: () => messageListeners.delete(cb) };
                },
                async postMessage(msg) {
                    posted.push(msg);
                    return true;
                },
                asWebviewUri(uri) {
                    return new MockUri('vscode-webview', uri.path);
                },
            },
            onDidChangeViewState(cb) {
                viewStateListeners.add(cb);
                return { dispose: () => viewStateListeners.delete(cb) };
            },
            onDidDispose(cb) {
                disposeListeners.add(cb);
                return { dispose: () => disposeListeners.delete(cb) };
            },
            emitFromWebview(msg) {
                for (const cb of [...messageListeners]) cb(msg);
            },
            setActive(active) {
                panel.active = active;
                for (const cb of [...viewStateListeners]) cb({ webviewPanel: panel });
            },
            dispose() {
                panel.active = false;
                for (const cb of [...disposeListeners]) cb();
            },
        };
        for (const existing of panels) existing.active = false;
        panels.push(panel);
        return panel;
    }

    return {
        Uri: MockUri,
        ColorThemeKind: { Light: 1, Dark: 2, HighContrast: 3, HighContrastLight: 4 },
        ViewColumn: { Active: -1, Beside: -2, One: 1, Two: 2, Three: 3 },
        FileType: { Unknown: 0, File: 1, Directory: 2, SymbolicLink: 64 },
        extensionRoot,
        workspace: {
            isTrusted,
            workspaceFolders: [{ uri: MockUri.file(workspacePath), name: 'workspace', index: 0 }],
            fs: {
                async readDirectory(uri) {
                    return filesByDir[uri.path] ?? [];
                },
            },
            getConfiguration() {
                return {
                    get(key, fallback) {
                        if (key in remoteConfigOnly) return remoteConfigOnly[key];
                        return key in config ? config[key] : fallback;
                    },
                    inspect(key) {
                        return {
                            // Simulates Remote-SSH/WSL where globalValue is undefined while get() returns remote setting.
                            globalValue: key in config ? config[key] : undefined,
                            workspaceValue: undefined,
                        };
                    },
                };
            },
            onDidChangeConfiguration(cb) {
                configListeners.add(cb);
                return { dispose: () => configListeners.delete(cb) };
            },
            onDidGrantWorkspaceTrust(cb) {
                return { dispose() { void cb; } };
            },
        },
        window: {
            activeColorTheme: { kind: colorThemeKind },
            activeTextEditor: undefined,
            registerCustomEditorProvider(viewType, provider) {
                customProvider = { viewType, provider };
                return { dispose() {} };
            },
            createWebviewPanel(viewType, title) {
                return makePanel(viewType, title);
            },
            async showOpenDialog() {
                const next = dialogQueue.shift();
                return next ? [next] : undefined;
            },
            async showInputBox(options) {
                if (typeof nextInput === 'string' && options?.validateInput) {
                    const problem = await options.validateInput(nextInput);
                    if (problem) return undefined;
                }
                return nextInput;
            },
            async showErrorMessage() { return undefined; },
            async showInformationMessage() { return undefined; },
        },
        commands: {
            registerCommand(id, cb) {
                registeredCommands.set(id, cb);
                return { dispose: () => registeredCommands.delete(id) };
            },
            async executeCommand(id, ...args) {
                executedCommands.push([id, ...args]);
                if (id === 'setContext') contexts.set(args[0], args[1]);
                if (registeredCommands.has(id)) return registeredCommands.get(id)(...args);
                return undefined;
            },
        },
        contexts,
        executedCommands,
        panels,
        makePanel,
        get customProvider() { return customProvider; },
    };
}

test('extension host streams paired trajectories via worker pool, serves postMessage frames, and cleans up', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-ext-stream-'));
    try {
        const topPath = join(tmp, 'sys.top');
        await writeFile(topPath, [
            '[ moleculetype ]',
            'Dimer 1',
            '[ atoms ]',
            '1 C 1 LIG C1 1 0.0',
            '2 O 1 LIG O1 1 0.0',
            '[ bonds ]',
            '1 2 1',
            '[ system ]',
            'Dimer',
            '[ molecules ]',
            'Dimer 1',
        ].join('\n'));

        const xtcPath = join(tmp, 'sys.xtc');
        const singleFrameBytes = 56 + 2 * 12;
        const xtcBytes = new Uint8Array(singleFrameBytes * 2);
        for (let f = 0; f < 2; f++) {
            const dv = new DataView(xtcBytes.buffer, f * singleFrameBytes, singleFrameBytes);
            dv.setInt32(0, 1995, false);
            dv.setInt32(4, 2, false);
            dv.setInt32(8, f, false);
            dv.setFloat32(12, f * 1.0, false);
            dv.setInt32(52, 2, false);
            dv.setFloat32(56, 0.1 + f * 0.2, false);
            dv.setFloat32(68, 0.5 + f * 0.2, false);
        }
        await writeFile(xtcPath, xtcBytes);

        const harness = createVscodeHarness({
            filesByDir: {
                [tmp]: [['sys.top', 1], ['sys.xtc', 1]],
            },
        });
        const ext = await loadExtensionWithHarness(harness);
        const context = {
            subscriptions: [],
            extensionUri: harness.Uri.file(harness.extensionRoot),
        };
        ext.activate(context);

        const xtcUri = harness.Uri.file(xtcPath);
        const doc = harness.customProvider.provider.openCustomDocument(xtcUri, {}, {});
        const panel = harness.makePanel('anymol.viewer', 'sys.xtc');
        await harness.customProvider.provider.resolveCustomEditor(doc, panel, {});
        assert.match(panel.webview.html, /http:\/\/127\.0\.0\.1:\*/);
        panel.emitFromWebview({ type: 'ready' });

        const promptMsg = panel.posted.at(-1);
        assert.equal(promptMsg.prompt.candidates[0].name, 'sys.top');
        assert.equal(promptMsg.config.controls, true);

        panel.emitFromWebview({ type: 'select-candidate', id: promptMsg.prompt.candidates[0].id });
        for (let tries = 0; tries < 50 && panel.posted.at(-1)?.source?.kind !== 'coordinates'; tries++) {
            await new Promise(r => setTimeout(r, 20));
        }
        const streamState = panel.posted.at(-1);
        assert.equal(streamState.source.kind, 'coordinates');
        assert.equal(streamState.source.atomCount, 2);
        assert.equal(streamState.source.frameCount, 2);
        assert.equal(streamState.source.model.format, 'anymol-topology');
        assert.ok(streamState.source.model.data instanceof Uint8Array);
        if (streamState.source.framesUrl) {
            assert.ok(Array.isArray(panel.webview.options.portMapping));
            assert.equal(panel.webview.options.portMapping.length, 1);
            assert.ok(streamState.source.framesUrl.includes(`:${panel.webview.options.portMapping[0].extensionHostPort}/`));
        }

        panel.emitFromWebview({
            type: 'frame-request',
            streamId: streamState.source.streamId,
            requestId: 'req-1',
            frame: 1,
        });
        for (let tries = 0; tries < 50 && panel.posted.at(-1)?.type !== 'frame-reply'; tries++) {
            await new Promise(r => setTimeout(r, 20));
        }
        const reply = panel.posted.at(-1);
        assert.equal(reply.type, 'frame-reply');
        assert.equal(reply.frame, 1);
        assert.ok(reply.data instanceof Uint8Array);
        const decoded = new Float32Array(reply.data.buffer, reply.data.byteOffset, 6);
        assert.ok(Math.abs(decoded[0] - 3.0) < 1e-4);
        assert.ok(Math.abs(decoded[1] - 7.0) < 1e-4);

        await ext.deactivate();
        for (const sub of context.subscriptions) sub.dispose?.();
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('readExact chunks >=2 GiB reads into safe Int32 subarray slices without offset overflow', async () => {
    const calls = [];
    const totalLength = MAX_IO_CHUNK * 2 + 12345;
    const fakeBuffer = {
        byteLength: totalLength,
        subarray(start, end) {
            return { start, end, byteLength: end - start };
        },
    };
    const fakeHandle = {
        async read(view, offset, length, position) {
            assert.equal(offset, 0);
            assert.ok(length > 0 && length <= 0x7fffffff);
            assert.equal(view.byteLength, length);
            calls.push({ start: view.start, length, position });
            return { bytesRead: length };
        },
    };
    const basePosition = 10 * 1024 * 1024 * 1024;
    const got = await readExact(fakeHandle, fakeBuffer, basePosition, totalLength);
    assert.equal(got, totalLength);
    assert.equal(calls.length, 3);
    assert.deepEqual(calls.map(c => c.length), [MAX_IO_CHUNK, MAX_IO_CHUNK, 12345]);
    assert.equal(calls[2].position, basePosition + MAX_IO_CHUNK * 2);
});

test('LAMMPS .lammpstrj streamer decodes scaled, triclinic, and out-of-order MPI atom tables', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-lammps-'));
    try {
        const dumpPath = join(tmp, 'traj.lammpstrj');
        await writeFile(dumpPath, [
            'ITEM: TIMESTEP',
            '0',
            'ITEM: NUMBER OF ATOMS',
            '3',
            'ITEM: BOX BOUNDS pp pp pp',
            '10.0 30.0',
            '0.0 10.0',
            '-5.0 5.0',
            'ITEM: ATOMS id type xs ys zs',
            '3 1 0.5 0.2 0.5',
            '1 1 0.0 0.0 0.0',
            '2 2 1.0 1.0 1.0',
            'ITEM: TIMESTEP',
            '100',
            'ITEM: NUMBER OF ATOMS',
            '3',
            'ITEM: BOX BOUNDS pp pp pp',
            '10.0 30.0',
            '0.0 10.0',
            '-5.0 5.0',
            'ITEM: ATOMS id type xs ys zs',
            '1 1 0.25 0.5 0.5',
            '2 2 0.75 0.5 0.5',
            '3 1 1.00 1.0 1.0',
        ].join('\n'));

        const streamer = await openLammpstrjStreamer(dumpPath);
        try {
            assert.equal(streamer.atomCount, 3);
            assert.equal(streamer.frameCount, 2);
            const f0 = await streamer.readFrame(0);
            assert.deepEqual([...f0].map(v => +v.toFixed(3)), [10, 30, 20, 0, 10, 2, -5, 5, 0]);
            const f1 = await streamer.readFrame(1);
            assert.deepEqual([...f1].map(v => +v.toFixed(3)), [15, 25, 30, 5, 5, 10, 0, 0, 5]);
        } finally {
            await streamer.close();
        }
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('progressive background indexing, worker-thread pool, and compact uint16 HTTP frame server', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-worker-prog-'));
    try {
        clearTrajectoryIndexCache();
        const xtcPath = join(tmp, 'multi.xtc');
        const frameBytes = 56 + 2 * 12;
        const buf = new Uint8Array(frameBytes * 6);
        for (let f = 0; f < 6; f++) {
            const dv = new DataView(buf.buffer, f * frameBytes, frameBytes);
            dv.setInt32(0, 1995, false);
            dv.setInt32(4, 2, false);
            dv.setInt32(8, f, false);
            dv.setFloat32(12, f, false);
            dv.setInt32(52, 2, false);
            dv.setFloat32(56, f * 0.1, false);
            dv.setFloat32(68, f * 0.2, false);
        }
        await writeFile(xtcPath, buf);

        const progressEvents = [];
        const progStreamer = await openXtcStreamer(xtcPath, {
            initialIndexBudgetMs: 0,
            onFrameCount: (count, done) => progressEvents.push([count, done]),
        });
        try {
            assert.ok(progStreamer.frameCount >= 2 && progStreamer.frameCount <= 6);
            const lastCoords = await progStreamer.readFrame(5);
            assert.ok(Math.abs(lastCoords[0] - 5.0) < 1e-4);
            assert.ok(Math.abs(lastCoords[1] - 10.0) < 1e-4);
            assert.equal(await progStreamer.indexingDone, 6);
            assert.equal(progStreamer.frameCount, 6);
            assert.deepEqual(progressEvents.at(-1), [6, true]);
        } finally {
            await progStreamer.close();
        }

        async function requestServer(serverInstance, urlOrPath) {
            if (urlOrPath.startsWith('http://')) {
                try {
                    const res = await fetch(urlOrPath);
                    const ab = await res.arrayBuffer();
                    return {
                        status: res.status,
                        headers: new Map([...res.headers.entries()].map(([k, v]) => [k.toLowerCase(), v])),
                        buffer: ab,
                    };
                } catch (err) {
                    if (err?.cause?.code !== 'EPERM' && err?.cause?.code !== 'EACCES') throw err;
                }
            }
            const pathname = urlOrPath.startsWith('http://') ? new URL(urlOrPath).pathname : urlOrPath;
            return new Promise(resolveRes => {
                const headers = new Map();
                let status = 200;
                const req = { method: 'GET', url: pathname, headers: {}, destroyed: false };
                const res = {
                    writableEnded: false,
                    setHeader(k, v) { headers.set(String(k).toLowerCase(), String(v)); },
                    writeHead(code) { status = code; },
                    end(body) {
                        this.writableEnded = true;
                        const bytes = body ? Uint8Array.from(body) : new Uint8Array(0);
                        resolveRes({ status, headers, buffer: bytes.buffer });
                    },
                };
                serverInstance.handleRequest(req, res);
            });
        }

        const workerScript = resolve(repoRoot, 'vscode/dist/streamer-worker.js');
        assert.ok(existsSync(workerScript), 'vscode/dist/streamer-worker.js must exist');
        const pool = new StreamerWorkerPool(workerScript);
        const server = new LoopbackFrameServer();
        try {
            const workerStreamer = await pool.open(xtcPath, 'xtc');
            assert.ok(workerStreamer);
            assert.equal(workerStreamer.atomCount, 2);
            assert.equal(workerStreamer.frameCount, 6);
            assert.equal(await workerStreamer.indexingDone, 6);

            const { token, framesUrl } = await server.register(workerStreamer);
            const base = framesUrl ?? `/${token}/frames`;
            const res = await requestServer(server, `${base}/4`);
            assert.equal(res.status, 200);
            assert.equal(res.headers.get('x-anymol-frame'), '1');
            const f4 = new Float32Array(res.buffer);
            assert.ok(Math.abs(f4[0] - 4.0) < 1e-4);
            assert.ok(Math.abs(f4[1] - 8.0) < 1e-4);

            const badRes = await requestServer(server, `${base}/99`);
            assert.equal(badRes.status, 500);
            assert.equal(badRes.headers.get('x-anymol-error'), '1');

            const python = findPythonWithMda();
            if (python) {
                const mdaXtc = execFileSync(
                    python,
                    ['-c', 'from MDAnalysis.tests import datafiles as df; print(df.XTC)'],
                    { encoding: 'utf8' },
                ).trim();
                const mdaStreamer = await pool.open(mdaXtc, 'xtc');
                const reg = await server.register(mdaStreamer);
                const mdaBase = reg.framesUrl ?? `/${reg.token}/frames`;
                const cRes = await requestServer(server, `${mdaBase}/0`);
                assert.equal(cRes.status, 200);
                assert.equal(cRes.headers.get('x-anymol-encoding'), 'uint16');
                assert.equal(cRes.buffer.byteLength, mdaStreamer.atomCount * 6);
                const origin = cRes.headers.get('x-anymol-origin').split(',').map(Number);
                const scale = Number(cRes.headers.get('x-anymol-scale'));
                const rebuilt = decodeCoordinates(
                    { encoding: 'uint16', atom_count: mdaStreamer.atomCount, origin, scale },
                    cRes.buffer,
                );
                const refF32 = await mdaStreamer.readFrame(0);
                assert.deepEqual(rebuilt, refF32);
            }
        } finally {
            await server.dispose();
            await pool.dispose();
        }
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('security, Remote-SSH machine settings, parser bounds, and token-gated CORS', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-sec-reg-'));
    try {
        assert.equal(sizeOfInt(0x7fffffff), 31);
        assert.equal(sizeOfInt(0x80000000), 32);
        assert.equal(sizeOfInts(3, [255, 8_454_144, 255]), 39);

        const badBoundsXtc = new Uint8Array(96);
        const badDv = new DataView(badBoundsXtc.buffer);
        badDv.setInt32(0, 1995, false);
        badDv.setInt32(4, 12, false);
        badDv.setInt32(52, 12, false);
        badDv.setFloat32(56, 1000, false);
        badDv.setInt32(60, 10, false);
        badDv.setInt32(84, 9, false);
        assert.throws(() => decodeXtcFrame(badBoundsXtc), /bounds/);

        badDv.setInt32(60, 0, false);
        badDv.setInt32(72, 10, false);
        badDv.setInt32(76, 10, false);
        badDv.setInt32(80, 10, false);
        badDv.setUint32(88, 50, false);
        assert.throws(() => decodeXtcFrame(badBoundsXtc), /Truncated XTC/);

        const triclinicText = [
            'ITEM: TIMESTEP',
            '0',
            'ITEM: NUMBER OF ATOMS',
            '3',
            'ITEM: BOX BOUNDS xy xz yz',
            '0.0 15.0 5.0',
            '0.0 10.0 0.0',
            '0.0 10.0 0.0',
            'ITEM: ATOMS id type xs ys zs',
            '105 1 0.0 0.5 0.0',
            '12  1 1.0 0.0 0.0',
            '42  1 0.5 0.5 0.5',
        ].join('\n');
        const triDecoded = decodeLammpstrjFrame(Buffer.from(triclinicText, 'latin1'));
        assert.deepEqual(
            [...triDecoded.coords].map(v => Number(v.toFixed(3))),
            [10, 7.5, 2.5, 0, 5, 5, 0, 5, 0],
        );

        const badHeaderTop = join(tmp, 'bad.top');
        await writeFile(badHeaderTop, '[remote "super_secret_url"]\n');
        await assert.rejects(
            () => compileGromacsTop(badHeaderTop),
            err => err.message.includes('Invalid section header') && !err.message.includes('super_secret_url'),
        );

        const hugeTop = join(tmp, 'huge.top');
        await writeFile(hugeTop, [
            '[ moleculetype ]',
            'WAT 1',
            '[ atoms ]',
            '1 OW 1 WAT OW 1 0.0',
            '[ molecules ]',
            'WAT 200000000',
        ].join('\n'));
        await assert.rejects(() => compileGromacsTop(hugeTop), /exceeds maximum supported size/);

        const badDcdPath = join(tmp, 'neg.dcd');
        const badDcd = new Uint8Array(256);
        const dcdDv = new DataView(badDcd.buffer);
        dcdDv.setInt32(0, 84, true);
        badDcd.set([0x43, 0x4f, 0x52, 0x44], 4);
        dcdDv.setInt32(48, 1, true);
        dcdDv.setInt32(84, 24, true);
        dcdDv.setInt32(88, 84, true);
        dcdDv.setInt32(92, 4, true);
        dcdDv.setInt32(100, 4, true);
        dcdDv.setInt32(104, 4, true);
        dcdDv.setInt32(108, 1, true);
        dcdDv.setInt32(112, 4, true);
        dcdDv.setInt32(116, -44, true);
        await writeFile(badDcdPath, badDcd);
        await assert.rejects(() => openDcdStreamer(badDcdPath), /Corrupted DCD/);

        const ncPath = join(tmp, 'padded.nc');
        const ncParts = [];
        const pushU32 = v => { const b = Buffer.alloc(4); b.writeUInt32BE(v >>> 0, 0); ncParts.push(b); };
        const pushStr = s => {
            pushU32(s.length);
            const pad = (4 - (s.length % 4)) % 4;
            ncParts.push(Buffer.from(s, 'ascii'), Buffer.alloc(pad));
        };
        ncParts.push(Buffer.from([0x43, 0x44, 0x46, 0x01]));
        pushU32(1);
        pushU32(10); pushU32(3);
        pushStr('frame'); pushU32(0);
        pushStr('atom'); pushU32(2);
        pushStr('spatial'); pushU32(3);
        pushU32(0); pushU32(0);
        pushU32(11); pushU32(1);
        pushStr('coordinates');
        pushU32(3); pushU32(0); pushU32(1); pushU32(2);
        pushU32(0); pushU32(0);
        pushU32(5);
        pushU32(24);
        const headerSoFar = Buffer.concat(ncParts).length + 4;
        pushU32(headerSoFar);
        const frame0 = Buffer.alloc(24);
        frame0.writeFloatBE(1.25, 0);
        ncParts.push(frame0, Buffer.alloc(48));
        await writeFile(ncPath, Buffer.concat(ncParts));

        const ncStream = await openNctrajStreamer(ncPath);
        try {
            assert.equal(ncStream.atomCount, 2);
            assert.equal(ncStream.frameCount, 1);
            await assert.rejects(() => ncStream.readFrame(0.5), RangeError);
            await assert.rejects(() => ncStream.readFrame(Number.NaN), RangeError);
        } finally {
            await ncStream.close();
        }

        // Untrusted workspace blocks .tpr completely.
        const tprFake = join(tmp, 'untrusted.tpr');
        await writeFile(tprFake, Buffer.from('FAKE_TPR'));
        const untrustedHarness = createVscodeHarness({
            isTrusted: false,
            workspacePath: tmp,
            remoteConfigOnly: { pythonPath: '/evil/workspace/python', gmxPath: '/evil/workspace/gmx' },
        });
        const ext = await loadExtensionWithHarness(untrustedHarness);
        const ctx = { subscriptions: [], extensionUri: untrustedHarness.Uri.file(untrustedHarness.extensionRoot) };
        ext.activate(ctx);
        const doc = untrustedHarness.customProvider.provider.openCustomDocument(untrustedHarness.Uri.file(tprFake), {}, {});
        const panel = untrustedHarness.makePanel('anymol.viewer', 'untrusted.tpr');
        await untrustedHarness.customProvider.provider.resolveCustomEditor(doc, panel, {});
        panel.emitFromWebview({ type: 'ready' });
        for (let tries = 0; tries < 30 && !panel.posted.at(-1)?.error; tries++) {
            await new Promise(r => setTimeout(r, 10));
        }
        assert.match(panel.posted.at(-1)?.error ?? '', /disabled in untrusted workspaces/i);
        await ext.deactivate();

        // Trusted Remote-SSH workspace honors remote machine-scoped pythonPath via cfg.get().
        const python = findPythonWithMda();
        if (python) {
            const tprReal = execFileSync(
                python,
                ['-c', 'from MDAnalysis.tests import datafiles as df; print(df.TPR)'],
                { encoding: 'utf8' },
            ).trim();
            const remoteHarness = createVscodeHarness({
                isTrusted: true,
                workspacePath: tmp,
                remoteConfigOnly: { pythonPath: python },
            });
            const remoteExt = await loadExtensionWithHarness(remoteHarness);
            remoteExt.activate({ subscriptions: [], extensionUri: remoteHarness.Uri.file(remoteHarness.extensionRoot) });
            const rDoc = remoteHarness.customProvider.provider.openCustomDocument(remoteHarness.Uri.file(tprReal), {}, {});
            const rPanel = remoteHarness.makePanel('anymol.viewer', 'topol.tpr');
            await remoteHarness.customProvider.provider.resolveCustomEditor(rDoc, rPanel, {});
            rPanel.emitFromWebview({ type: 'ready' });
            for (let tries = 0; tries < 100 && rPanel.posted.at(-1)?.source?.kind !== 'coordinates'; tries++) {
                await new Promise(r => setTimeout(r, 20));
            }
            assert.equal(rPanel.posted.at(-1)?.source?.kind, 'coordinates');
            await remoteExt.deactivate();
        }

        // LoopbackFrameServer token-gates CORS/PNA headers and rejects GET body headers.
        const srv = new LoopbackFrameServer();
        try {
            const dummyStreamer = {
                atomCount: 1,
                frameCount: 1,
                indexingDone: Promise.resolve(1),
                async readFrame() { return new Float32Array([1, 2, 3]); },
                async readCompactFrame() { return { encoding: 'float32', data: new Uint8Array(12), byteLength: 12 }; },
                async close() {},
            };
            const { token } = await srv.register(dummyStreamer);
            const callRaw = (method, url, reqHeaders = {}) => new Promise(resPromise => {
                const outHeaders = new Map();
                let code = 200;
                srv.handleRequest(
                    { method, url, headers: reqHeaders, destroyed: false },
                    {
                        writableEnded: false,
                        setHeader(k, v) { outHeaders.set(k.toLowerCase(), String(v)); },
                        writeHead(c, extra = {}) {
                            code = c;
                            for (const [k, v] of Object.entries(extra)) outHeaders.set(k.toLowerCase(), String(v));
                        },
                        end() { this.writableEnded = true; resPromise({ code, outHeaders }); },
                    },
                );
            });
            const badOpt = await callRaw('OPTIONS', '/wrong-token/frames/0');
            assert.equal(badOpt.code, 404);
            assert.equal(badOpt.outHeaders.has('access-control-allow-origin'), false);
            assert.equal(badOpt.outHeaders.has('access-control-allow-private-network'), false);

            const goodOpt = await callRaw('OPTIONS', `/${token}/frames/0`, { 'access-control-request-headers': 'X-Test' });
            assert.equal(goodOpt.code, 204);
            assert.equal(goodOpt.outHeaders.get('access-control-allow-origin'), '*');
            assert.equal(goodOpt.outHeaders.get('access-control-allow-private-network'), 'true');
            assert.equal(goodOpt.outHeaders.get('access-control-allow-headers'), 'X-Test');

            const smuggle = await callRaw('GET', `/${token}/frames/0`, { 'content-length': '5' });
            assert.equal(smuggle.code, 400);
        } finally {
            await srv.dispose();
        }
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});
