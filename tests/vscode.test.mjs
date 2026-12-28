import { execFileSync } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, join, relative, resolve } from 'node:path';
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
import { loadGromacsTpr, PYTHON_TPR_SNIPPET } from '../vscode/src/topologies.ts';
import { StreamerWorkerPool } from '../vscode/src/worker-client.ts';

installDomStub();

const { trajectoryFromColumnarTopology } = await compileMolstar(`
    export { trajectoryFromColumnarTopology } from './playback/topology.ts';
`);
const syncCtx = { shouldUpdate: false, update: async () => {} };

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function findPythonWithMda({ requireTests = true } = {}) {
    const venvPy = process.platform === 'win32'
        ? join(repoRoot, '.venv', 'Scripts', 'python.exe')
        : join(repoRoot, '.venv', 'bin', 'python');
    const candidates = [venvPy, 'python3', 'python'];
    const probe = requireTests ? 'import MDAnalysis, MDAnalysisTests' : 'import MDAnalysis';
    for (const cmd of candidates) {
        if (cmd === venvPy && !existsSync(cmd)) continue;
        try {
            execFileSync(cmd, ['-c', probe], { stdio: 'ignore' });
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

function decodeAmtpHeader(bytes) {
    const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const headerLen = dv.getUint32(8, true);
    return JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + headerLen)));
}

test('GROMACS .top fixes: divalent ions, duplicate water fallback, intermolecular_interactions, #if/unclosed #include, atomtypes elements, funct 6, and polymer chainIds', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-top-reg-'));
    try {
        await writeFile(join(tmp, 'unclosed.itp'), [
            '[ moleculetype ]',
            'MolIncluded 1',
            '[ atoms ]',
            '1 c_at 1 LIG A1 1 0.0',
            '2 fe_at 1 LIG A2 1 0.0',
            '3 vs_at 1 LIG A3 1 0.0',
            '[ bonds ]',
            '1 2 1',
            '1 3 6 0.5 1000',
            '#ifdef UNCLOSED_IN_INCLUDE',
            '[ atoms ]',
            '4 c_at 1 BAD A4 1 0.0',
        ].join('\n'));

        const edgeTop = join(tmp, 'edge_cases.top');
        await writeFile(edgeTop, [
            '#define USE_ALT 1',
            '[ atomtypes ]',
            'c_at   6  12.011  0.0  A  0.34  0.36',
            'fe_at 26  55.845  0.0  A  0.25  0.10',
            'vs_at  0   0.000  0.0  V  0.00  0.00',
            '#if defined(USE_ALT) && USE_ALT == 1',
            '#include "unclosed.itp"',
            '#else',
            '#include "should_not_be_read.itp"',
            '#endif',
            '#if 0',
            '[ moleculetype ]',
            'DeadMol 1',
            '#endif',
            '[ moleculetype ]',
            'NoBondMol 1',
            '[ atoms ]',
            '1 c_at 1 NB C1 1 0.0',
            '2 c_at 1 NB C2 1 0.0',
            '[ intermolecular_interactions ]',
            '[ bonds ]',
            '1 2 1',
            '1 4 1',
            '[ system ]',
            'Edge Cases',
            '[ molecules ]',
            'MolIncluded 1',
            'NoBondMol   1',
            'MG2+        1',
            'CA2+        1',
            'ZN2+        1',
            'SOL         2',
            'SOL         3',
        ].join('\n'));

        // 3 (MolIncluded) + 2 (NoBondMol) + 3 (MG2+/CA2+/ZN2+) + (2 + 3) * 4 (4-site SOL fallback) = 28 atoms.
        const compiled = await compileGromacsTop(edgeTop, { expectedAtomCount: 28 });
        assert.equal(compiled.atomCount, 28);
        const header = decodeAmtpHeader(compiled.data);
        // 1 covalent bond on MolIncluded (funct 6 skipped, intermolecular_interactions isolated from NoBondMol) + 5*2 water bonds = 11.
        assert.equal(header.bond_count, 11);
        for (const dirty of ['MG2+', 'CA2+', 'ZN2+', 'MG2', 'CA2', 'ZN2']) {
            assert.ok(!header.strings.comp_ids.includes(dirty), `unexpected uncleaned ion ${dirty}`);
        }
        for (const clean of ['MG', 'CA', 'ZN']) {
            assert.ok(header.strings.comp_ids.includes(clean), `expected cleaned ion ${clean}`);
            assert.ok(header.strings.elements.includes(clean), `expected ion element ${clean}`);
        }

        const edgeModel = (await trajectoryFromColumnarTopology(compiled.data, syncCtx)).representative;
        const elemByAtomName = new Map();
        for (let i = 0; i < edgeModel.atomicHierarchy.atoms._rowCount; i++) {
            const an = edgeModel.atomicHierarchy.atoms.auth_atom_id.value(i);
            const el = edgeModel.atomicHierarchy.atoms.type_symbol.value(i);
            elemByAtomName.set(an, el);
        }
        assert.equal(elemByAtomName.get('A1'), 'C');
        assert.equal(elemByAtomName.get('A2'), 'FE');
        assert.equal(elemByAtomName.get('A3'), 'X');

        // Separate polymer [ moleculetype ] entries & multiple copies receive distinct chainIds.
        const polyTop = join(tmp, 'polymers.top');
        await writeFile(polyTop, [
            '[ moleculetype ]',
            'ChainAlpha 3',
            '[ atoms ]',
            '1 N 1 ALA N 1 -0.4',
            '2 C 1 ALA CA 1 0.1',
            '3 C 1 ALA C 1 0.3',
            '4 N 2 GLY N 2 -0.4',
            '5 C 2 GLY CA 2 0.4',
            '[ bonds ]',
            '1 2 1',
            '2 3 1',
            '3 4 1',
            '4 5 1',
            '[ moleculetype ]',
            'ChainBeta 3',
            '[ atoms ]',
            '1 N 1 VAL N 1 -0.4',
            '2 C 1 VAL CA 1 0.1',
            '3 C 1 VAL C 1 0.3',
            '4 N 2 LEU N 2 -0.4',
            '5 C 2 LEU CA 2 0.4',
            '[ bonds ]',
            '1 2 1',
            '2 3 1',
            '3 4 1',
            '4 5 1',
            '[ system ]',
            'Hetero-trimer',
            '[ molecules ]',
            'ChainAlpha 2',
            'ChainBeta  1',
            'NA         1',
        ].join('\n'));

        const polyCompiled = await compileGromacsTop(polyTop);
        assert.equal(polyCompiled.atomCount, 16);
        const polyHeader = decodeAmtpHeader(polyCompiled.data);
        assert.deepEqual(polyHeader.strings.chain_ids, ['', 'A', 'B', 'C']);

        const polyModel = (await trajectoryFromColumnarTopology(polyCompiled.data, syncCtx)).representative;
        const polymerAuthChains = [];
        for (let c = 0; c < polyModel.atomicHierarchy.chains._rowCount; c++) {
            const eIdx = polyModel.entities.getEntityIndex(polyModel.atomicHierarchy.chains.label_entity_id.value(c));
            if (polyModel.entities.data.type.value(eIdx) === 'polymer') {
                polymerAuthChains.push(polyModel.atomicHierarchy.chains.auth_asym_id.value(c));
            }
        }
        assert.deepEqual(polymerAuthChains, ['A', 'B', 'C']);
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('rapid-scrub AbortSignal cancellation on StreamerWorkerPool and LoopbackFrameServer, plus OPTIONS Access-Control-Max-Age', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-abort-reg-'));
    try {
        // 1. LoopbackFrameServer: OPTIONS Access-Control-Max-Age and client-disconnect AbortSignal propagation.
        const srv = new LoopbackFrameServer();
        try {
            let pendingResolve = null;
            let pendingReject = null;
            let lastSignal = null;
            const controlledStreamer = {
                atomCount: 1,
                frameCount: 2,
                indexingDone: Promise.resolve(2),
                async readFrame() { return new Float32Array([1, 2, 3]); },
                readCompactFrame(_frameIndex, signal) {
                    lastSignal = signal;
                    return new Promise((resolvePromise, rejectPromise) => {
                        pendingResolve = resolvePromise;
                        pendingReject = rejectPromise;
                    });
                },
                async close() {},
            };
            const { token } = await srv.register(controlledStreamer);

            const optHeaders = new Map();
            let optCode = 0;
            await new Promise(done => {
                srv.handleRequest(
                    { method: 'OPTIONS', url: `/${token}/frames/0`, headers: {}, destroyed: false },
                    {
                        writableEnded: false,
                        setHeader(k, v) { optHeaders.set(String(k).toLowerCase(), String(v)); },
                        writeHead(c) { optCode = c; },
                        end() { this.writableEnded = true; done(); },
                    },
                );
            });
            assert.equal(optCode, 204);
            assert.equal(optHeaders.get('access-control-max-age'), '86400');

            // Aborting on client disconnect before readCompactFrame resolves suppresses response writes.
            const req1 = new EventEmitter();
            Object.assign(req1, { method: 'GET', url: `/${token}/frames/0`, headers: {}, destroyed: false });
            let ended1 = false;
            srv.handleRequest(req1, {
                writableEnded: false,
                setHeader() {},
                writeHead() {},
                end() { this.writableEnded = true; ended1 = true; },
            });
            assert.ok(lastSignal instanceof AbortSignal);
            assert.equal(lastSignal.aborted, false);
            req1.emit('close');
            assert.equal(lastSignal.aborted, true);
            pendingResolve({ encoding: 'float32', data: new Float32Array([1, 2, 3]), byteLength: 12 });
            await new Promise(r => setImmediate(r));
            assert.equal(ended1, false, 'aborted request must not write response after late resolve');

            // Late rejection after disconnect abort is also ignored cleanly.
            const req2 = new EventEmitter();
            Object.assign(req2, { method: 'GET', url: `/${token}/frames/1`, headers: {}, destroyed: false });
            let ended2 = false;
            srv.handleRequest(req2, {
                writableEnded: false,
                setHeader() {},
                writeHead() {},
                end() { this.writableEnded = true; ended2 = true; },
            });
            req2.emit('close');
            assert.equal(lastSignal.aborted, true);
            pendingReject(new Error('late failure after disconnect'));
            await new Promise(r => setImmediate(r));
            assert.equal(ended2, false, 'aborted request must not write error response after late reject');
        } finally {
            await srv.dispose();
        }

        // 2. StreamerWorkerPool: pre-aborted signal and rapid-scrub cancellation burst.
        const xtcPath = join(tmp, 'scrub.xtc');
        const nFrames = 12;
        const frameBytes = 56 + 2 * 12;
        const xtcBuf = new Uint8Array(frameBytes * nFrames);
        for (let f = 0; f < nFrames; f++) {
            const dv = new DataView(xtcBuf.buffer, f * frameBytes, frameBytes);
            dv.setInt32(0, 1995, false);
            dv.setInt32(4, 2, false);
            dv.setInt32(8, f, false);
            dv.setFloat32(12, f, false);
            dv.setInt32(52, 2, false);
            dv.setFloat32(56, f * 0.1, false);
            dv.setFloat32(68, f * 0.2, false);
        }
        await writeFile(xtcPath, xtcBuf);

        const workerScript = resolve(repoRoot, 'vscode/dist/streamer-worker.js');
        assert.ok(existsSync(workerScript), 'vscode/dist/streamer-worker.js must exist');
        const pool = new StreamerWorkerPool(workerScript);
        try {
            const streamer = await pool.open(xtcPath, 'xtc');
            assert.ok(streamer);
            await streamer.indexingDone;

            const preAborted = new AbortController();
            preAborted.abort();
            await assert.rejects(() => streamer.readCompactFrame(0, preAborted.signal), /aborted/i);

            const controllers = Array.from({ length: 10 }, () => new AbortController());
            const reads = controllers.map((ac, f) => streamer.readCompactFrame(f, ac.signal));
            for (let f = 0; f < 9; f++) controllers[f].abort();
            const settled = await Promise.allSettled(reads);

            for (let f = 0; f < 9; f++) {
                assert.equal(settled[f].status, 'rejected', `scrubbed frame ${f} should reject`);
                assert.match(settled[f].reason.message, /aborted/i);
            }
            assert.equal(settled[9].status, 'fulfilled', 'final target frame 9 should succeed');
            const f9 = settled[9].value.encoding === 'uint16'
                ? decodeCoordinates(
                    {
                        encoding: 'uint16',
                        atom_count: 2,
                        origin: settled[9].value.origin,
                        scale: settled[9].value.scale,
                    },
                    settled[9].value.data,
                )
                : settled[9].value.data;
            assert.ok(Math.abs(f9[0] - 9.0) < 1e-4);
            assert.ok(Math.abs(f9[1] - 18.0) < 1e-4);

            // Subsequent uncancelled read confirms worker queue & activeReads stayed healthy.
            const followUp = await streamer.readCompactFrame(4);
            const f4 = followUp.encoding === 'uint16'
                ? decodeCoordinates(
                    { encoding: 'uint16', atom_count: 2, origin: followUp.origin, scale: followUp.scale },
                    followUp.data,
                )
                : followUp.data;
            assert.ok(Math.abs(f4[0] - 4.0) < 1e-4);
            assert.ok(Math.abs(f4[1] - 8.0) < 1e-4);
        } finally {
            await pool.dispose();
        }
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('loadGromacsTpr surfaces EOFError/parse errors on empty and truncated .tpr files and resolves relative paths', async t => {
    const pythonWithTests = findPythonWithMda({ requireTests: true });
    const python = pythonWithTests ?? findPythonWithMda({ requireTests: false });
    if (!python) {
        t.skip('Python with MDAnalysis is not available.');
        return;
    }

    const tmp = await mkdtemp(join(tmpdir(), 'anymol-tpr-err-'));
    try {
        const emptyTpr = join(tmp, 'empty.tpr');
        await writeFile(emptyTpr, new Uint8Array(0));

        let tprReal = null;
        if (pythonWithTests) {
            tprReal = execFileSync(
                pythonWithTests,
                ['-c', 'from MDAnalysis.tests import datafiles as df; print(df.TPR)'],
                { encoding: 'utf8' },
            ).trim();
        }

        const truncTpr = join(tmp, 'truncated.tpr');
        if (tprReal) {
            const fullBytes = await readFile(tprReal);
            await writeFile(truncTpr, fullBytes.subarray(0, Math.min(256, fullBytes.byteLength)));
        } else {
            await writeFile(truncTpr, Buffer.from([0, 0, 0, 12, ...Buffer.from('VERSION 2020'), 0, 0, 0, 0]));
        }

        // Relative paths must resolve against process.cwd() rather than the Python subprocess cwd (tmpdir).
        const relEmpty = relative(process.cwd(), emptyTpr);
        assert.equal(isAbsolute(relEmpty), false);

        const checks = [
            ...[true, false].flatMap(includeCoordinates => [
                assert.rejects(
                    () => loadGromacsTpr(emptyTpr, { pythonPath: python, includeCoordinates }),
                    err => /Failed to read GROMACS \.tpr file:.*EOFError/i.test(err.message)
                        && !/requires either GROMACS/i.test(err.message),
                ),
                assert.rejects(
                    () => loadGromacsTpr(truncTpr, { pythonPath: python, includeCoordinates }),
                    err => /Failed to read GROMACS \.tpr file:/i.test(err.message)
                        && (!tprReal || /EOFError/i.test(err.message))
                        && !/requires either GROMACS/i.test(err.message),
                ),
            ]),
            assert.rejects(
                () => loadGromacsTpr(relEmpty, { pythonPath: python, includeCoordinates: false }),
                err => /Failed to read GROMACS \.tpr file:.*EOFError/i.test(err.message)
                    && !/FileNotFoundError/i.test(err.message),
            ),
        ];

        if (tprReal) {
            const relReal = relative(process.cwd(), tprReal);
            assert.equal(isAbsolute(relReal), false);
            checks.push(
                loadGromacsTpr(relReal, { pythonPath: python, includeCoordinates: false }).then(loaded => {
                    assert.ok(loaded.atomCount > 0);
                    assert.equal(loaded.model.format, 'anymol-topology');
                }),
            );
        }

        await Promise.all(checks);
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

function buildSyntheticTrrRecord(natoms, coordsNm, { hasCoords = true, hasVel = true, hasForce = false, step = 0 } = {}) {
    const version = Buffer.from('GMX_trn_file', 'ascii');
    const coordBytes = hasCoords ? natoms * 3 * 4 : 0;
    const velBytes = hasVel ? natoms * 3 * 4 : 0;
    const forceBytes = hasForce ? natoms * 3 * 4 : 0;
    const headerBytes = 12 + version.length + 52 + 8; // 84 bytes
    const buf = new Uint8Array(headerBytes + coordBytes + velBytes + forceBytes);
    const dv = new DataView(buf.buffer);
    dv.setInt32(0, 1993, false);
    dv.setInt32(4, 13, false);
    dv.setInt32(8, version.length, false);
    buf.set(version, 12);
    const sizesStart = 12 + version.length;
    dv.setInt32(sizesStart + 28, coordBytes, false);
    dv.setInt32(sizesStart + 32, velBytes, false);
    dv.setInt32(sizesStart + 36, forceBytes, false);
    dv.setInt32(sizesStart + 40, natoms, false);
    dv.setInt32(sizesStart + 44, step, false);
    dv.setFloat32(sizesStart + 52, step * 0.5, false);
    dv.setFloat32(sizesStart + 56, 0, false);

    let off = headerBytes;
    if (hasCoords) {
        for (let i = 0; i < natoms * 3; i++) {
            dv.setFloat32(off + i * 4, coordsNm[i], false);
        }
        off += coordBytes;
    }
    if (hasVel) {
        for (let i = 0; i < natoms * 3; i++) {
            dv.setFloat32(off + i * 4, 99.9, false);
        }
        off += velBytes;
    }
    if (hasForce) {
        for (let i = 0; i < natoms * 3; i++) {
            dv.setFloat32(off + i * 4, -88.8, false);
        }
    }
    return buf;
}

function assertPlanarCoordsMatchNm(got, expectedNm, natoms, label) {
    assert.equal(got.length, natoms * 3, `${label}: length`);
    for (let a = 0; a < natoms; a++) {
        assert.ok(Math.abs(got[a] - expectedNm[a * 3] * 10) < 1e-3, `${label}: atom ${a} x`);
        assert.ok(Math.abs(got[natoms + a] - expectedNm[a * 3 + 1] * 10) < 1e-3, `${label}: atom ${a} y`);
        assert.ok(Math.abs(got[natoms * 2 + a] - expectedNm[a * 3 + 2] * 10) < 1e-3, `${label}: atom ${a} z`);
    }
}

test('openTrrStreamer handles mixed-frequency TRR files via uniform-stride validation (<=64 frames) and lazy fallback (>64 frames)', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-trr-mixed-'));
    try {
        clearTrajectoryIndexCache();
        const natoms = 2;
        const makeCoords = id => [
            id * 0.1 + 0.01, id * 0.2 + 0.02, id * 0.3 + 0.03,
            id * 0.1 + 1.01, id * 0.2 + 1.02, id * 0.3 + 1.03,
        ];

        // 1. Small mixed-frequency TRR (6 records <= 64, total bytes exact multiple of frame 0 stride):
        //    records 0, 1, 4, 5 are 132B (coords+vel), record 2 is 108B (vel-only, omits coords),
        //    record 3 is 156B (coords+vel+force; 108 + 156 = 2 * 132 so fileSize % 132 === 0).
        const smallRecords = [];
        const smallExpected = [];
        for (let r = 0; r < 6; r++) {
            if (r === 2) {
                smallRecords.push(buildSyntheticTrrRecord(natoms, null, { hasCoords: false, hasVel: true, step: r }));
            } else if (r === 3) {
                const c = makeCoords(r);
                smallExpected.push(c);
                smallRecords.push(buildSyntheticTrrRecord(natoms, c, { hasCoords: true, hasVel: true, hasForce: true, step: r }));
            } else {
                const c = makeCoords(r);
                smallExpected.push(c);
                smallRecords.push(buildSyntheticTrrRecord(natoms, c, { hasCoords: true, hasVel: true, step: r }));
            }
        }
        const smallBuf = Buffer.concat(smallRecords);
        assert.equal(smallBuf.byteLength, 6 * 132);
        const smallPath = join(tmp, 'mixed-small.trr');
        await writeFile(smallPath, smallBuf);

        const smallStreamer = await openTrrStreamer(smallPath);
        try {
            assert.equal(smallStreamer.atomCount, natoms);
            assert.equal(await smallStreamer.indexingDone, 5);
            assert.equal(smallStreamer.frameCount, 5);
            for (let f = 0; f < smallExpected.length; f++) {
                const coords = await smallStreamer.readFrame(f);
                assertPlanarCoordsMatchNm(coords, smallExpected[f], natoms, `small frame ${f}`);
            }
            await assert.rejects(() => smallStreamer.readFrame(5), RangeError);
        } finally {
            await smallStreamer.close();
        }

        // 2. Large mixed-frequency TRR (70 records > 64, fileSize === 70 * 132):
        //    sampled open-time offsets (0, 1, 2, 35, 69) all have uniform 132B coord+vel headers,
        //    while record 10 omits coords (108B vel-only) and record 11 has coords+vel+force (156B).
        //    Reading frame 10 must detect the header mismatch and trigger lazy fallback scan cleanly.
        const largeRecords = [];
        const largeExpected = [];
        for (let r = 0; r < 70; r++) {
            if (r === 10) {
                largeRecords.push(buildSyntheticTrrRecord(natoms, null, { hasCoords: false, hasVel: true, step: r }));
            } else if (r === 11) {
                const c = makeCoords(r);
                largeExpected.push(c);
                largeRecords.push(buildSyntheticTrrRecord(natoms, c, { hasCoords: true, hasVel: true, hasForce: true, step: r }));
            } else {
                const c = makeCoords(r);
                largeExpected.push(c);
                largeRecords.push(buildSyntheticTrrRecord(natoms, c, { hasCoords: true, hasVel: true, step: r }));
            }
        }
        const largeBuf = Buffer.concat(largeRecords);
        assert.equal(largeBuf.byteLength, 70 * 132);
        const largePath = join(tmp, 'mixed-large.trr');
        await writeFile(largePath, largeBuf);

        const progressEvents = [];
        const largeStreamer = await openTrrStreamer(largePath, {
            onFrameCount: (count, done) => progressEvents.push([count, done]),
        });
        try {
            assert.equal(largeStreamer.atomCount, natoms);
            assert.equal(largeStreamer.frameCount, 70);

            // Fast-path read before hitting the anomaly.
            assertPlanarCoordsMatchNm(await largeStreamer.readFrame(0), largeExpected[0], natoms, 'large fast frame 0');

            // Reading index 10 hits record 10 (vel-only), triggering lazy fallback scan to 69 coord frames.
            const frame10 = await largeStreamer.readFrame(10);
            assert.equal(largeStreamer.frameCount, 69);
            assert.deepEqual(progressEvents.at(-1), [69, true]);
            assertPlanarCoordsMatchNm(frame10, largeExpected[10], natoms, 'large fallback frame 10');

            // Verify every single coordinate frame reads accurately with zero corruption.
            for (let f = 0; f < largeExpected.length; f++) {
                const coords = await largeStreamer.readFrame(f);
                assertPlanarCoordsMatchNm(coords, largeExpected[f], natoms, `large frame ${f}`);
            }
            await assert.rejects(() => largeStreamer.readFrame(69), RangeError);
        } finally {
            await largeStreamer.close();
        }
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('GROMACS .top mass-to-element guards cover united-atom carbons, HMR hydrogens, Martini S-beads, and atnum=0 positive-mass atoms', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-top-mass-'));
    try {
        const topPath = join(tmp, 'mass_guards.top');
        await writeFile(topPath, [
            '[ atomtypes ]',
            'CH2       14.027   0.0  A  0.39  0.41',
            'CS2       14.027   0.0  A  0.39  0.41',
            'LP2       14.027   0.0  A  0.39  0.41',
            'GEN_UA    14.027   0.0  A  0.39  0.41',
            'H_HMR4     4.032   0.0  A  0.10  0.05',
            'H_HMR3     3.024   0.0  A  0.10  0.05',
            'HE_GAS     4.0026  0.0  A  0.25  0.08',
            'SP1       45.000   0.0  A  0.43  3.00',
            'CG_GEN    45.000   0.0  A  0.43  3.00',
            'Z0_S    0 32.060   0.0  A  0.35  0.80',
            'Z0_ION  0 500.00   0.0  A  0.35  0.80',
            'Z0_OV   0  0.000   0.0  A  0.00  0.00',
            'Z0_VIR  0  0.000   0.0  A  0.00  0.00',
            '[ moleculetype ]',
            'GuardMix 1',
            '[ atoms ]',
            ' 1 CH2     1 LIG U1   1 0.0',
            ' 2 CS2     1 LIG U2   1 0.0',
            ' 3 LP2     1 LIG U3   1 0.0',
            ' 4 GEN_UA  1 LIG C14  1 0.0',
            ' 5 H_HMR4  1 LIG 1HB  1 0.0',
            ' 6 H_HMR3  1 LIG 2HA  1 0.0',
            ' 7 HE_GAS  2 HE  HE   2 0.0',
            ' 8 SP1     3 LIG B1   3 0.0',
            ' 9 CG_GEN  3 LIG R1   3 0.0',
            '10 Z0_S    4 LIG X1   4 0.0',
            '11 Z0_ION  5 CL  CL   5 0.0',
            '12 Z0_OV   6 LIG O1   6 0.0 15.999',
            '13 Z0_VIR  6 LIG V0   6 0.0',
            '[ system ]',
            'Mass Guards',
            '[ molecules ]',
            'GuardMix 1',
        ].join('\n'));

        const compiled = await compileGromacsTop(topPath);
        assert.equal(compiled.atomCount, 13);
        const model = (await trajectoryFromColumnarTopology(compiled.data, syncCtx)).representative;
        const elemByAtom = new Map();
        for (let i = 0; i < model.atomicHierarchy.atoms._rowCount; i++) {
            elemByAtom.set(
                model.atomicHierarchy.atoms.auth_atom_id.value(i),
                model.atomicHierarchy.atoms.type_symbol.value(i),
            );
        }

        // United-atom carbons (~14.027 Da -> C, not N)
        assert.equal(elemByAtom.get('U1'), 'C');
        assert.equal(elemByAtom.get('U2'), 'C');
        assert.equal(elemByAtom.get('U3'), 'C');
        assert.equal(elemByAtom.get('C14'), 'C');

        // HMR heavy hydrogens (3-4 Da -> H, not HE), while genuine helium remains HE
        assert.equal(elemByAtom.get('1HB'), 'H');
        assert.equal(elemByAtom.get('2HA'), 'H');
        assert.equal(elemByAtom.get('HE'), 'HE');

        // Martini S-beads (45 Da -> X, not SC)
        assert.equal(elemByAtom.get('B1'), 'X');
        assert.equal(elemByAtom.get('R1'), 'X');

        // atnum=0 with positive mass + ptype='A' resolves by mass/name instead of 'X'; zero-mass remains 'X'
        assert.equal(elemByAtom.get('X1'), 'S');
        assert.equal(elemByAtom.get('CL'), 'CL');
        assert.equal(elemByAtom.get('O1'), 'O');
        assert.equal(elemByAtom.get('V0'), 'X');
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('GROMACS .top #if preprocessor evaluates arithmetic, hex literals, and chained macro definitions', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-top-if-'));
    try {
        const topPath = join(tmp, 'preproc.top');
        await writeFile(topPath, [
            '#define A 4',
            '#define B A',
            '#define COMBINED (B * 3 + 4)',
            '#define CYC1 CYC2',
            '#define CYC2 CYC1',
            '[ moleculetype ]',
            'PreprocMol 1',
            '[ atoms ]',
            '#if B == 4 && A + B * 2 == 12',
            '1 C 1 LIG CHAIN_OK 1 0.0',
            '#else',
            '1 C 1 LIG CHAIN_BAD 1 0.0',
            '#endif',
            '#if (10 - 3) * 2 / 3 == 4',
            '2 C 1 LIG ARITH_OK 1 0.0',
            '#else',
            '2 C 1 LIG ARITH_BAD 1 0.0',
            '#endif',
            '#if 0x10 == 16 && COMBINED == 0x10 && (0X20 - 0x10) / 0x4 == B',
            '3 C 1 LIG HEX_OK 1 0.0',
            '#else',
            '3 C 1 LIG HEX_BAD 1 0.0',
            '#endif',
            '#if 0x10 == 10',
            '4 C 1 LIG BAD_BRANCH_1 1 0.0',
            '#elif B - A != 0',
            '4 C 1 LIG BAD_BRANCH_2 1 0.0',
            '#elif (B + A) / 2 == 0x4',
            '4 C 1 LIG ELIF_OK 1 0.0',
            '#else',
            '4 C 1 LIG BAD_BRANCH_3 1 0.0',
            '#endif',
            '#if CYC1 == 0',
            '5 C 1 LIG CYCLE_OK 1 0.0',
            '#endif',
            '[ system ]',
            'Preprocessor Expressions',
            '[ molecules ]',
            'PreprocMol 1',
        ].join('\n'));

        const compiled = await compileGromacsTop(topPath);
        assert.equal(compiled.atomCount, 5);
        const header = decodeAmtpHeader(compiled.data);
        assert.deepEqual(
            [...header.strings.atom_names].sort(),
            ['ARITH_OK', 'CHAIN_OK', 'CYCLE_OK', 'ELIF_OK', 'HEX_OK'],
        );
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('StreamerWorkerPool.open() rejects cleanly after dispose() without invoking fallbackOpen', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-pool-disposed-'));
    try {
        const workerScript = resolve(repoRoot, 'vscode/dist/streamer-worker.js');

        // 1. Disposed pool with valid worker script must reject and never invoke fallbackOpen.
        let fallbackCalls = 0;
        const fallbackSpy = async () => {
            fallbackCalls++;
            return null;
        };
        const poolWithScript = new StreamerWorkerPool(workerScript, fallbackSpy);
        await poolWithScript.dispose();
        await assert.rejects(() => poolWithScript.open(join(tmp, 'missing.xtc'), 'xtc'), /disposed/i);
        assert.equal(fallbackCalls, 0);

        // 2. Disposed pool without a valid worker script (would otherwise use fallbackOpen) must still reject.
        const poolFallbackOnly = new StreamerWorkerPool(join(tmp, 'no-such-worker.js'), fallbackSpy);
        await poolFallbackOnly.dispose();
        await assert.rejects(() => poolFallbackOnly.open(join(tmp, 'missing.xtc'), 'xtc'), /disposed/i);
        assert.equal(fallbackCalls, 0);

        // 3. Pool that spawned a live worker, then disposed, must reject subsequent open() without fallbackOpen.
        assert.ok(existsSync(workerScript), 'vscode/dist/streamer-worker.js must exist');
        const xtcPath = join(tmp, 'tiny.xtc');
        const frameBytes = 56 + 2 * 12;
        const xtcBuf = new Uint8Array(frameBytes);
        const dv = new DataView(xtcBuf.buffer);
        dv.setInt32(0, 1995, false);
        dv.setInt32(4, 2, false);
        dv.setInt32(8, 0, false);
        dv.setFloat32(12, 0, false);
        dv.setInt32(52, 2, false);
        await writeFile(xtcPath, xtcBuf);

        const activePool = new StreamerWorkerPool(workerScript, fallbackSpy);
        const opened = await activePool.open(xtcPath, 'xtc');
        assert.ok(opened);
        await opened.close();
        await activePool.dispose();
        await assert.rejects(() => activePool.open(xtcPath, 'xtc'), /disposed/i);
        assert.equal(fallbackCalls, 0);
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('GROMACS .top and .tpr helpers guard HMR-depleted heavy atoms, CHARMM OH2, Tungsten W, and Scandium SC1', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-top-hmr-'));
    try {
        const topPath = join(tmp, 'hmr_and_metals.top');
        await writeFile(topPath, [
            '[ atomtypes ]',
            'N_HMR2   11.991  0.0  A  0.32  0.71',
            'N_HMR4   10.983  0.0  A  0.32  0.71',
            'C_HMR2   11.003  0.0  A  0.34  0.36',
            'C_HMR4    8.987  0.0  A  0.34  0.36',
            'O_HMR3   13.983  0.0  A  0.30  0.88',
            'OW_HMR3  11.967  0.0  A  0.31  0.65',
            'S_HMR2   31.052  0.0  A  0.35  1.05',
            'P_HMR4   28.000  0.0  A  0.37  0.84',
            'B_REAL   10.810  0.0  A  0.34  0.30',
            'BE_REAL   9.0122 0.0  A  0.30  0.20',
            'SI_REAL  28.085  0.0  A  0.38  0.50',
            'CL_REAL  35.450  0.0  A  0.44  0.42',
            'CA_REAL  40.078  0.0  A  0.34  0.40',
            'NA_REAL  22.990  0.0  A  0.24  0.19',
            'W_MET   183.840  0.0  A  0.30  0.50',
            'SC_MET   44.956  0.0  A  0.30  0.50',
            'SC3      44.956  0.0  A  0.30  0.50',
            'P4       72.000  0.0  A  0.47  5.00',
            'SC4      45.000  0.0  A  0.43  2.60',
            '[ moleculetype ]',
            'HmrAndMetals 1',
            '[ atoms ]',
            ' 1 N_HMR2   1 ALA  N    1 0.0',
            ' 2 C_HMR2   1 ALA  CA   1 0.0',
            ' 3 C_HMR4   1 ALA  CB   1 0.0',
            ' 4 N_HMR4   2 ALA  N    2 0.0',
            ' 5 C_HMR4   2 ALA  CA   2 0.0',
            ' 6 O_HMR3   3 SER  OG   3 0.0',
            ' 7 OW_HMR3  4 TIP3 OH2  4 0.0',
            ' 8 S_HMR2   5 CYS  SG   5 0.0',
            ' 9 P_HMR4   6 LIG  P1   6 0.0',
            '10 B_REAL   7 LIG  B    7 0.0',
            '11 BE_REAL  7 LIG  BE   7 0.0',
            '12 SI_REAL  7 LIG  SI1  7 0.0',
            '13 CL_REAL  8 CL   CL   8 0.0',
            '14 CA_REAL  9 CA   CA   9 0.0',
            '15 NA_REAL 10 NA   NA  10 0.0',
            '16 W_MET   11 W    W   11 0.0',
            '17 W_MET   12 PW   W   12 0.0',
            '18 SC_MET  13 SC   SC1 13 0.0',
            '19 SC3     14 LIG  SC1 14 0.0',
            '20 P4      15 W    W   15 0.0',
            '21 P4      16 LEU  SC1 16 0.0',
            '22 SC4     17 PHE  SC1 17 0.0',
            '23 SC4     18 CGM  SC1 18 0.0',
            '[ system ]',
            'HMR and Metals',
            '[ molecules ]',
            'HmrAndMetals 1',
        ].join('\n'));

        const compiled = await compileGromacsTop(topPath);
        assert.equal(compiled.atomCount, 23);
        const model = (await trajectoryFromColumnarTopology(compiled.data, syncCtx)).representative;
        const srcIdx = model.atomicHierarchy.atomSourceIndex;
        const elems = new Array(23);
        for (let i = 0; i < model.atomicHierarchy.atoms._rowCount; i++) {
            elems[srcIdx.value(i)] = model.atomicHierarchy.atoms.type_symbol.value(i);
        }
        assert.deepEqual(elems, [
            'N',  // 1: ALA.N 11.991
            'C',  // 2: ALA.CA 11.003
            'C',  // 3: ALA.CB 8.987
            'N',  // 4: ALA.N 10.983
            'C',  // 5: ALA.CA 8.987
            'O',  // 6: SER.OG 13.983
            'O',  // 7: TIP3.OH2 11.967
            'S',  // 8: CYS.SG 31.052
            'P',  // 9: LIG.P1 28.000
            'B',  // 10: real B 10.810
            'BE', // 11: real BE 9.0122
            'SI', // 12: real SI1 28.085
            'CL', // 13: real CL 35.450
            'CA', // 14: real CA 40.078
            'NA', // 15: real NA 22.990
            'W',  // 16: Tungsten W 183.84 in res W
            'W',  // 17: Tungsten W 183.84 in res PW
            'SC', // 18: Scandium SC1 44.956 in res SC
            'SC', // 19: Scandium SC1 44.956 with type SC3 in res LIG
            'X',  // 20: Martini W 72.0 in res W
            'X',  // 21: Martini LEU.SC1 72.0
            'X',  // 22: Martini PHE.SC1 45.0
            'X',  // 23: Martini CGM.SC1 45.0 with type SC4
        ]);

        // Also verify PYTHON_TPR_SNIPPET's _elem_from_mass_guarded helper matches identically.
        const venvPy = process.platform === 'win32'
            ? join(repoRoot, '.venv', 'Scripts', 'python.exe')
            : join(repoRoot, '.venv', 'bin', 'python');
        const pyCandidates = [venvPy, 'python3', 'python'];
        let pyNumpy = null;
        for (const cmd of pyCandidates) {
            if (cmd === venvPy && !existsSync(cmd)) continue;
            try {
                execFileSync(cmd, ['-c', 'import numpy'], { stdio: 'ignore' });
                pyNumpy = cmd;
                break;
            } catch {
                // Try next candidate.
            }
        }
        if (pyNumpy) {
            const helperCode = PYTHON_TPR_SNIPPET.split('raw_chains = None')[0];
            const probeScript = `${helperCode}
cases = [
    ('N',   'ALA',  'N_HMR2',  11.991, 'N'),
    ('N',   'ALA',  'N_HMR4',  10.983, 'N'),
    ('CA',  'ALA',  'C_HMR2',  11.003, 'C'),
    ('CA',  'ALA',  'C_HMR4',   8.987, 'C'),
    ('CB',  'ALA',  'C_HMR4',   8.987, 'C'),
    ('OG',  'SER',  'O_HMR3',  13.983, 'O'),
    ('OH2', 'TIP3', 'OW_HMR3', 11.967, 'O'),
    ('SG',  'CYS',  'S_HMR2',  31.052, 'S'),
    ('P1',  'LIG',  'P_HMR4',  28.000, 'P'),
    ('B',   'LIG',  'B_REAL',  10.810, 'B'),
    ('BE',  'LIG',  'BE_REAL',  9.0122,'BE'),
    ('SI1', 'LIG',  'SI_REAL', 28.085, 'SI'),
    ('CL',  'CL',   'CL_REAL', 35.450, 'CL'),
    ('CA',  'CA',   'CA_REAL', 40.078, 'CA'),
    ('NA',  'NA',   'NA_REAL', 22.990, 'NA'),
    ('W',   'W',    'W_MET',  183.840, 'W'),
    ('W',   'PW',   'W_MET',  183.840, 'W'),
    ('SC1', 'SC',   'SC_MET',  44.956, 'SC'),
    ('SC1', 'LIG',  'SC3',     44.956, 'SC'),
    ('W',   'W',    'P4',      72.000, 'X'),
    ('W',   'W',    'P4',       0.000, 'X'),
    ('SC1', 'LEU',  'P4',      72.000, 'X'),
    ('SC1', 'PHE',  'SC4',     45.000, 'X'),
    ('SC1', 'CGM',  'SC4',     45.000, 'X'),
]
out = [[nm, res, m, _elem_from_mass_guarded(nm, res, tp, m), exp] for nm, res, tp, m, exp in cases]
print(json.dumps(out))
`;
            const raw = execFileSync(pyNumpy, ['-c', probeScript, 'dummy.tpr', '--no-coords'], { encoding: 'utf8' });
            for (const [nm, res, mass, got, expected] of JSON.parse(raw)) {
                assert.equal(got, expected, `TPR helper mismatch for ${res}.${nm} (mass=${mass})`);
            }
        }
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});

test('GROMACS .top does not split 1-atom RU ions or free ADE nucleobase solutes into per-copy polymer chains', async () => {
    const tmp = await mkdtemp(join(tmpdir(), 'anymol-top-poly-'));
    try {
        const topPath = join(tmp, 'ru_ade.top');
        await writeFile(topPath, [
            '[ atomtypes ]',
            'RU_AT   101.07  0.0  A  0.30  0.50',
            'C_AT     12.011 0.0  A  0.34  0.36',
            'N_AT     14.007 0.0  A  0.32  0.71',
            'O_AT     15.999 0.0  A  0.30  0.88',
            'P_AT     30.974 0.0  A  0.37  0.84',
            '[ moleculetype ]',
            'Peptide 3',
            '[ atoms ]',
            '1 N_AT 1 ALA N  1 -0.4',
            '2 C_AT 1 ALA CA 1  0.1',
            '3 C_AT 1 ALA C  1  0.3',
            '4 N_AT 2 GLY N  2 -0.4',
            '5 C_AT 2 GLY CA 2  0.4',
            '[ bonds ]',
            '1 2 1',
            '2 3 1',
            '3 4 1',
            '4 5 1',
            '[ moleculetype ]',
            'RnaStrand 3',
            '[ atoms ]',
            "1 C_AT 1 ADE C4' 1 0.0",
            "2 O_AT 1 ADE O3' 1 0.0",
            "3 O_AT 1 ADE O2' 1 0.0",
            '4 N_AT 1 ADE N9  1 0.0',
            '5 P_AT 2 URA P   2 0.0',
            "6 C_AT 2 URA C4' 2 0.0",
            "7 O_AT 2 URA O3' 2 0.0",
            "8 O_AT 2 URA O2' 2 0.0",
            '[ bonds ]',
            '1 2 1',
            '1 3 1',
            '1 4 1',
            '2 5 1',
            '5 6 1',
            '6 7 1',
            '6 8 1',
            '[ moleculetype ]',
            'RU 1',
            '[ atoms ]',
            '1 RU_AT 1 RU RU 1 3.0',
            '[ moleculetype ]',
            'ADE 1',
            '[ atoms ]',
            '1 N_AT 1 ADE N9 1 0.0',
            '2 C_AT 1 ADE C8 1 0.0',
            '3 N_AT 1 ADE N7 1 0.0',
            '4 C_AT 1 ADE C5 1 0.0',
            '5 C_AT 1 ADE C6 1 0.0',
            '[ bonds ]',
            '1 2 1',
            '2 3 1',
            '3 4 1',
            '4 5 1',
            '[ system ]',
            'Polymer plus RU ions and free ADE',
            '[ molecules ]',
            'Peptide   1',
            'RnaStrand 1',
            'RU        5',
            'ADE       3',
        ].join('\n'));

        const compiled = await compileGromacsTop(topPath);
        assert.equal(compiled.atomCount, 5 + 8 + 5 + 15);
        const header = decodeAmtpHeader(compiled.data);
        // Only Peptide ('A') and RnaStrand ('B') get polymer chain IDs; RU 5 and free ADE 3 share '' (non-polymer).
        assert.deepEqual(header.strings.chain_ids, ['', 'A', 'B']);

        const model = (await trajectoryFromColumnarTopology(compiled.data, syncCtx)).representative;
        const polymerChains = [];
        for (let c = 0; c < model.atomicHierarchy.chains._rowCount; c++) {
            const eIdx = model.entities.getEntityIndex(model.atomicHierarchy.chains.label_entity_id.value(c));
            if (model.entities.data.type.value(eIdx) === 'polymer') {
                polymerChains.push(model.atomicHierarchy.chains.auth_asym_id.value(c));
            }
        }
        assert.deepEqual(polymerChains, ['A', 'B']);
        // Verify all 5 RU atoms resolved to element 'RU' and are non-polymer.
        let ruCount = 0;
        for (let i = 0; i < model.atomicHierarchy.atoms._rowCount; i++) {
            if (model.atomicHierarchy.atoms.label_comp_id.value(i) === 'RU') {
                assert.equal(model.atomicHierarchy.atoms.type_symbol.value(i), 'RU');
                ruCount++;
            }
        }
        assert.equal(ruCount, 5);
    } finally {
        await rm(tmp, { recursive: true, force: true });
    }
});



