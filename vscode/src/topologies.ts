// Host-side topology loaders for GROMACS .tpr (via Python/MDAnalysis or gmx) and .top (with #include).
import { Buffer } from 'node:buffer';
import { execFile, spawn } from 'node:child_process';
import { constants } from 'node:fs';
import { access, mkdtemp, readFile, rm } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import { delimiter, join, resolve } from 'node:path';
import { promisify } from 'node:util';
import { packTopology } from '../../js/codec.ts';
import { compileGromacsTop } from './top.ts';

const execFileAsync = promisify(execFile);
const MAX_TPR_STDOUT_BYTES = 0x7fff0000;

const PYTHON_TPR_SNIPPET = `
import json, os, struct, sys
cwd = os.path.abspath(os.getcwd())
sys.path[:] = [p for p in sys.path if p not in ('', '.') and os.path.abspath(p) != cwd]
try:
    import numpy as np
    import MDAnalysis as mda
except ImportError:
    sys.exit(2)

want_coords = '--no-coords' not in sys.argv[2:]
try:
    u = mda.Universe(sys.argv[1])
except NotImplementedError:
    sys.exit(3)
atoms = u.atoms
n = len(atoms)

try:
    from anymol._trajectory import AtomIndexMap
    from anymol.mdanalysis import _pack_atomgroup_topology
    packed = _pack_atomgroup_topology(atoms, AtomIndexMap(np.arange(n), n), guessed_bonds=False, b_factors=None)
    payload = bytes(packed["data"])
    mode = 1
except Exception:
    try:
        from MDAnalysis.guesser.default_guesser import DefaultGuesser
        guesser = DefaultGuesser(None)
        u_names, inv_n = np.unique(np.asarray(atoms.names, dtype=str), return_inverse=True)
        g_tab = np.array([str(guesser.guess_atom_element(nm.strip() or 'X')).strip().upper() for nm in u_names.tolist()], dtype=str)
        g_tab = np.where(g_tab == 'DUMMY', 'X', g_tab)
        elems = g_tab[inv_n].tolist()
    except Exception:
        elems = []
    bonds = []
    try:
        bonds = np.asarray(atoms.bonds.to_indices(), dtype=int).tolist()
    except Exception:
        pass
    payload = json.dumps({
        'atom_names': np.asarray(atoms.names, dtype=str).tolist(),
        'comp_ids': np.asarray(atoms.resnames, dtype=str).tolist(),
        'elements': elems,
        'seq_ids': np.asarray(atoms.resids, dtype=int).tolist(),
        'residue_indices': np.asarray(atoms.resindices, dtype=int).tolist(),
        'bonds': bonds,
    }).encode('utf-8')
    mode = 2

coords = b''
if want_coords:
    try:
        pos = np.asarray(u.atoms.positions, dtype='<f4')
        if pos.shape == (n, 3) and np.all(np.isfinite(pos)):
            coords = np.ascontiguousarray(pos.T).tobytes(order='C')
    except Exception:
        coords = b''

sys.stdout.buffer.write(struct.pack('<III', mode, n, len(payload)))
sys.stdout.buffer.write(payload)
if coords:
    sys.stdout.buffer.write(coords)
`;

export interface TprLoadOptions {
    pythonPath?: string;
    vscodePythonPath?: string;
    gmxPath?: string;
    workspaceDirs?: readonly string[];
    includeCoordinates?: boolean;
    trusted?: boolean;
    signal?: AbortSignal;
}

export interface LoadedTpr {
    readonly model: { readonly data: Uint8Array; readonly format: string; readonly binary: boolean };
    readonly atomCount: number;
    readonly coordinates: Float32Array | null;
}

async function isExecutable(filePath: string): Promise<boolean> {
    try {
        await access(filePath, constants.X_OK);
        return true;
    } catch {
        return false;
    }
}

function pythonCandidates(options: TprLoadOptions): string[] {
    const out = new Set<string>();
    const binSubdir = process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python';
    if (options.pythonPath) out.add(options.pythonPath);
    if (options.vscodePythonPath) out.add(options.vscodePythonPath);

    if (options.trusted !== false) {
        for (const ws of options.workspaceDirs ?? []) {
            out.add(join(ws, '.venv', binSubdir));
        }
    }
    if (process.env.VIRTUAL_ENV) out.add(join(process.env.VIRTUAL_ENV, binSubdir));
    if (process.env.CONDA_PREFIX) out.add(join(process.env.CONDA_PREFIX, binSubdir));

    const home = homedir();
    for (const prefix of ['miniforge3', 'mambaforge', 'miniconda3', 'anaconda3']) {
        out.add(join(home, prefix, binSubdir));
    }
    for (const pathDir of (process.env.PATH ?? '').split(delimiter).filter(Boolean)) {
        out.add(join(pathDir, process.platform === 'win32' ? 'python.exe' : 'python3'));
        out.add(join(pathDir, process.platform === 'win32' ? 'python.exe' : 'python'));
    }
    if (process.platform !== 'win32') {
        out.add('/opt/homebrew/bin/python3');
        out.add('/usr/local/bin/python3');
    }
    return [...out];
}

function gmxCandidates(options: TprLoadOptions): string[] {
    const out = new Set<string>();
    if (options.gmxPath) out.add(options.gmxPath);
    if (process.env.CONDA_PREFIX) {
        out.add(join(process.env.CONDA_PREFIX, process.platform === 'win32' ? 'Library/bin/gmx.exe' : 'bin/gmx'));
    }
    for (const pathDir of (process.env.PATH ?? '').split(delimiter).filter(Boolean)) {
        for (const bin of ['gmx', 'gmx_mpi', 'gmx_d']) {
            out.add(join(pathDir, process.platform === 'win32' ? `${bin}.exe` : bin));
        }
    }
    if (process.platform !== 'win32') {
        for (const fixed of [
            '/opt/homebrew/bin/gmx',
            '/usr/local/gromacs/bin/gmx',
            '/usr/local/bin/gmx',
            '/usr/bin/gmx',
        ]) {
            out.add(fixed);
        }
    }
    return [...out];
}

function sanitizedSubprocessEnv(): NodeJS.ProcessEnv {
    const env: NodeJS.ProcessEnv = { ...process.env, PYTHONSAFEPATH: '1', PYTHONNOUSERSITE: '0' };
    delete env.PYTHONPATH;
    delete env.PYTHONSTARTUP;
    return env;
}

function runProcessBinaryStdout(
    cmd: string,
    args: readonly string[],
    timeoutMs: number,
    signal?: AbortSignal,
): Promise<{ code: number | null; stdout: Buffer }> {
    return new Promise((resolvePromise, rejectPromise) => {
        if (signal?.aborted) {
            rejectPromise(new Error('TPR load aborted.'));
            return;
        }
        const child = spawn(cmd, args, {
            stdio: ['ignore', 'pipe', 'ignore'],
            cwd: tmpdir(),
            env: sanitizedSubprocessEnv(),
        });
        const chunks: Buffer[] = [];
        let total = 0;
        let settled = false;
        const onAbort = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            child.kill();
            rejectPromise(new Error('TPR load aborted.'));
        };
        signal?.addEventListener('abort', onAbort, { once: true });
        const finish = (fn: () => void) => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            signal?.removeEventListener('abort', onAbort);
            fn();
        };
        const timer = setTimeout(() => {
            finish(() => {
                child.kill();
                rejectPromise(new Error(`Timed out reading TPR via ${cmd}.`));
            });
        }, timeoutMs);

        child.stdout.on('data', (chunk: Buffer) => {
            total += chunk.byteLength;
            if (total > MAX_TPR_STDOUT_BYTES) {
                finish(() => {
                    child.kill();
                    rejectPromise(new Error('TPR topology output exceeded maximum buffer size.'));
                });
                return;
            }
            chunks.push(chunk);
        });
        child.on('error', err => finish(() => rejectPromise(err)));
        child.on('close', code => finish(() => resolvePromise({ code, stdout: Buffer.concat(chunks, total) })));
    });
}

let cachedMdaPython: string | null = null;

function packJsonTopology(atomCount: number, rawJson: Uint8Array): Uint8Array {
    const parsed = JSON.parse(new TextDecoder().decode(rawJson)) as {
        atom_names: string[];
        comp_ids: string[];
        elements?: string[];
        seq_ids: number[];
        residue_indices: number[];
        bonds?: [number, number][];
    };
    const rawBonds = parsed.bonds ?? [];
    const bondA = new Uint32Array(rawBonds.length);
    const bondB = new Uint32Array(rawBonds.length);
    let kept = 0;
    for (const [a, b] of rawBonds) {
        if (a !== b && a >= 0 && b >= 0 && a < atomCount && b < atomCount) {
            bondA[kept] = a < b ? a : b;
            bondB[kept] = a < b ? b : a;
            kept++;
        }
    }
    return packTopology({
        atomCount,
        atomNames: parsed.atom_names,
        compIds: parsed.comp_ids,
        elements: parsed.elements && parsed.elements.length === atomCount ? parsed.elements : undefined,
        seqIds: Int32Array.from(parsed.seq_ids),
        residueIndices: Uint32Array.from(parsed.residue_indices),
        bondAtomA: kept > 0 ? bondA.subarray(0, kept) : undefined,
        bondAtomB: kept > 0 ? bondB.subarray(0, kept) : undefined,
        bondsComplete: kept > 0 ? true : undefined,
    });
}

async function tryLoadTprViaMda(tprPath: string, options: TprLoadOptions): Promise<LoadedTpr | null> {
    const base = pythonCandidates(options);
    const ordered = new Set<string>();
    if (options.pythonPath) ordered.add(options.pythonPath);
    if (cachedMdaPython) ordered.add(cachedMdaPython);
    for (const candidate of base) ordered.add(candidate);
    const args = options.includeCoordinates === false
        ? ['-c', PYTHON_TPR_SNIPPET, tprPath, '--no-coords']
        : ['-c', PYTHON_TPR_SNIPPET, tprPath];

    for (const python of ordered) {
        if (options.signal?.aborted) throw new Error('TPR load aborted.');
        if (!await isExecutable(python)) continue;
        try {
            const { code, stdout } = await runProcessBinaryStdout(python, args, 60_000, options.signal);
            if (code !== 0 || stdout.byteLength < 12) continue;
            const dv = new DataView(stdout.buffer, stdout.byteOffset, stdout.byteLength);
            const mode = dv.getUint32(0, true);
            const atomCount = dv.getUint32(4, true);
            const payloadLen = dv.getUint32(8, true);
            if (12 + payloadLen > stdout.byteLength || (mode !== 1 && mode !== 2)) continue;
            const payloadSlice = new Uint8Array(
                stdout.buffer.slice(stdout.byteOffset + 12, stdout.byteOffset + 12 + payloadLen),
            );
            const amtp = mode === 1 ? payloadSlice : packJsonTopology(atomCount, payloadSlice);
            const remBytes = stdout.byteLength - (12 + payloadLen);
            let coordinates: Float32Array | null = null;
            if (remBytes === atomCount * 12) {
                coordinates = new Float32Array(
                    stdout.buffer.slice(stdout.byteOffset + 12 + payloadLen, stdout.byteOffset + 12 + payloadLen + remBytes),
                );
            }
            cachedMdaPython = python;
            return {
                model: { data: amtp, format: 'anymol-topology', binary: true },
                atomCount,
                coordinates,
            };
        } catch {
            // Try next Python interpreter.
        }
    }
    return null;
}

async function tryLoadTprViaGmx(tprPath: string, options: TprLoadOptions): Promise<LoadedTpr | null> {
    for (const gmx of gmxCandidates(options)) {
        if (options.signal?.aborted) throw new Error('TPR load aborted.');
        if (!await isExecutable(gmx)) continue;
        const scratch = await mkdtemp(join(tmpdir(), 'anymol-tpr-'));
        try {
            const outGro = resolve(scratch, 'model.gro');
            await execFileAsync(
                gmx,
                ['editconf', '-f', tprPath, '-o', outGro, '-quiet'],
                { timeout: 60_000, cwd: scratch, signal: options.signal },
            );
            const groBytes = await readFile(outGro);
            const head = new TextDecoder().decode(groBytes.subarray(0, Math.min(256, groBytes.byteLength)));
            const secondLine = head.split(/\r?\n/)[1]?.trim() ?? '';
            const atomCount = Number.parseInt(secondLine, 10);
            if (!Number.isFinite(atomCount) || atomCount <= 0) continue;
            return {
                model: { data: new Uint8Array(groBytes), format: 'gro', binary: false },
                atomCount,
                coordinates: null,
            };
        } catch {
            // Try next gmx binary.
        } finally {
            await rm(scratch, { recursive: true, force: true });
        }
    }
    return null;
}

export async function loadGromacsTpr(tprPath: string, options: TprLoadOptions = {}): Promise<LoadedTpr> {
    if (options.trusted === false) {
        throw new Error(
            'Opening GROMACS .tpr files is disabled in untrusted workspaces because it runs external Python or GROMACS tools.',
        );
    }
    const viaMda = await tryLoadTprViaMda(tprPath, options);
    if (viaMda) return viaMda;

    const viaGmx = await tryLoadTprViaGmx(tprPath, options);
    if (viaGmx) return viaGmx;

    throw new Error(
        "Opening GROMACS .tpr files requires either GROMACS ('gmx' on PATH or 'anymol.gmxPath') "
        + "or Python with MDAnalysis ('anymol.pythonPath').",
    );
}

export async function compileStreamingTopology(
    filePath: string,
    publicFormat: 'top' | 'tpr',
    options: TprLoadOptions & { expectedAtomCount?: number } = {},
): Promise<{ data: Uint8Array; format: string; binary: boolean }> {
    if (publicFormat === 'top') {
        const compiled = await compileGromacsTop(filePath, {
            expectedAtomCount: options.expectedAtomCount,
        });
        return { data: compiled.data, format: 'anymol-topology', binary: true };
    }
    const loaded = await loadGromacsTpr(filePath, { ...options, includeCoordinates: false });
    return loaded.model;
}
