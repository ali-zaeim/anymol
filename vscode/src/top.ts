// GROMACS .top / .itp topology preprocessor and AMTP compiler.
import { readFile, realpath, stat } from 'node:fs/promises';
import { delimiter, dirname, isAbsolute, resolve } from 'node:path';
import { packTopology } from '../../js/codec.ts';

const MAX_TOP_FILE_BYTES = 64 * 1024 * 1024;
const MAX_TOP_INCLUDES = 2048;
const MAX_TOP_LINES = 2_000_000;
const MAX_TOP_ATOMS = 25_000_000;
const MAX_TOP_BONDS = 50_000_000;

interface CompoundAtom {
    readonly nr: number;
    readonly resnr: number;
    readonly residu: string;
    readonly atom: string;
}

interface CompoundDef {
    readonly name: string;
    readonly atoms: CompoundAtom[];
    readonly bonds: [number, number][];
    readonly atomIndexByNr: Map<number, number>;
    settlingWater: boolean;
}

const DEFAULT_GMX_TOP_DIRS = [
    '/opt/homebrew/share/gromacs/top',
    '/usr/local/gromacs/share/gromacs/top',
    '/usr/local/share/gromacs/top',
    '/usr/share/gromacs/top',
];

function standardIncludeDirs(topPath: string): string[] {
    const dirs = new Set<string>([resolve(dirname(topPath))]);
    if (process.env.GMXLIB) {
        for (const entry of process.env.GMXLIB.split(delimiter).filter(Boolean)) dirs.add(resolve(entry));
    }
    if (process.env.GMXDATA) {
        dirs.add(resolve(process.env.GMXDATA, 'top'));
    }
    if (process.env.CONDA_PREFIX) {
        dirs.add(resolve(process.env.CONDA_PREFIX, 'share/gromacs/top'));
    }
    for (const dir of DEFAULT_GMX_TOP_DIRS) dirs.add(dir);
    return [...dirs];
}

function makeWaterFallback(name: string, sites: 3 | 4 | 5): CompoundDef {
    const atoms: CompoundAtom[] = [
        { nr: 1, resnr: 1, residu: name, atom: 'OW' },
        { nr: 2, resnr: 1, residu: name, atom: 'HW1' },
        { nr: 3, resnr: 1, residu: name, atom: 'HW2' },
    ];
    if (sites >= 4) atoms.push({ nr: 4, resnr: 1, residu: name, atom: 'MW' });
    if (sites === 5) atoms.push({ nr: 5, resnr: 1, residu: name, atom: 'LP2' });
    return {
        name,
        atoms,
        bonds: [[0, 1], [0, 2]],
        atomIndexByNr: new Map(atoms.map((a, idx) => [a.nr, idx])),
        settlingWater: true,
    };
}

const WATER_NAMES = new Set(['SOL', 'WAT', 'HOH', 'TIP3', 'TIP3P', 'SPC', 'SPCE']);
const WATER4_NAMES = new Set(['TIP4', 'TIP4P', 'TIP4PEW']);
const MONATOMIC_IONS = new Set([
    'NA', 'NA+', 'SOD', 'K', 'K+', 'POT', 'CL', 'CL-', 'CLA',
    'MG', 'MG2+', 'CA', 'CA2+', 'CAL', 'ZN', 'ZN2+',
    'LI', 'LI+', 'RB', 'RB+', 'CS', 'CS+', 'F', 'F-', 'BR', 'BR-', 'I', 'I-',
]);

function fallbackCompound(
    name: string,
    molCount: number,
    remainingAtoms: number | null,
): CompoundDef | null {
    const upper = name.toUpperCase();
    if (WATER4_NAMES.has(upper)) return makeWaterFallback(name, 4);
    if (WATER_NAMES.has(upper)) {
        if (remainingAtoms !== null && molCount > 0) {
            if (remainingAtoms === molCount * 4) return makeWaterFallback(name, 4);
            if (remainingAtoms === molCount * 5) return makeWaterFallback(name, 5);
        }
        return makeWaterFallback(name, 3);
    }
    if (MONATOMIC_IONS.has(upper)) {
        const clean = upper.replace(/[+-]\d*$/, '');
        return {
            name,
            atoms: [{ nr: 1, resnr: 1, residu: clean, atom: clean }],
            bonds: [],
            atomIndexByNr: new Map([[1, 0]]),
            settlingWater: false,
        };
    }
    return null;
}

function logicalLines(content: string): string[] {
    const rawLines = content.split(/\r?\n/);
    const out: string[] = [];
    let pending = '';
    for (const raw of rawLines) {
        const semi = raw.indexOf(';');
        const withoutComment = (semi >= 0 ? raw.slice(0, semi) : raw).trimEnd();
        if (withoutComment.endsWith('\\')) {
            pending += `${withoutComment.slice(0, -1)} `;
            continue;
        }
        const merged = (pending + withoutComment).trim();
        pending = '';
        if (merged) out.push(merged);
    }
    if (pending.trim()) out.push(pending.trim());
    return out;
}

export interface ReadTopOptions {
    readText?: (filePath: string) => Promise<string>;
    fileExists?: (filePath: string) => Promise<boolean>;
    includeDirs?: readonly string[];
    defines?: Readonly<Record<string, string>>;
    expectedAtomCount?: number;
}

async function safeRegularFile(filePath: string): Promise<string | null> {
    try {
        const st = await stat(filePath);
        if (!st.isFile()) return null;
        if (st.size > MAX_TOP_FILE_BYTES) {
            throw new Error(`Topology include file exceeds ${MAX_TOP_FILE_BYTES} bytes.`);
        }
        return await realpath(filePath);
    } catch (error) {
        if (error instanceof Error && error.message.includes('exceeds')) throw error;
        return null;
    }
}

async function resolveIncludePath(
    target: string,
    currentFile: string,
    searchDirs: readonly string[],
    fileExists?: (filePath: string) => Promise<boolean>,
): Promise<string | null> {
    const candidates = isAbsolute(target)
        ? [resolve(target)]
        : [resolve(dirname(currentFile), target), ...searchDirs.map(dir => resolve(dir, target))];
    for (const candidate of candidates) {
        if (fileExists) {
            if (await fileExists(candidate)) return candidate;
            continue;
        }
        const real = await safeRegularFile(candidate);
        if (real) return real;
    }
    return null;
}

export async function compileGromacsTop(
    topPath: string,
    options: ReadTopOptions = {},
): Promise<{ data: Uint8Array; atomCount: number }> {
    const customFs = Boolean(options.readText || options.fileExists);
    const readText = options.readText ?? (async (filePath: string) => {
        const st = await stat(filePath);
        if (!st.isFile()) throw new Error('GROMACS topology path is not a regular file.');
        if (st.size > MAX_TOP_FILE_BYTES) throw new Error('GROMACS topology file exceeds maximum supported size.');
        return readFile(filePath, 'utf8');
    });
    const searchDirs = [
        ...(options.includeDirs ?? []).map(d => resolve(d)),
        ...standardIncludeDirs(topPath),
    ];

    const defines = new Map<string, string>(Object.entries(options.defines ?? {}));
    const condStack: { parentActive: boolean; branchTaken: boolean; active: boolean }[] = [];
    const missingIncludes: string[] = [];
    const expandedLines: string[] = [];
    let includeCount = 0;

    const isActive = () => condStack.length === 0 || condStack[condStack.length - 1].active;

    async function expandFile(filePath: string, activeChain: Set<string>): Promise<void> {
        const canonical = customFs
            ? resolve(filePath)
            : (await realpath(filePath).catch(() => resolve(filePath)));
        if (activeChain.has(canonical)) return;
        if (++includeCount > MAX_TOP_INCLUDES) {
            throw new Error('GROMACS topology exceeded maximum #include count.');
        }
        activeChain.add(canonical);
        const text = await readText(canonical);
        for (const line of logicalLines(text)) {
            if (line.startsWith('#')) {
                const match = /^#\s*(\w+)(?:\s+(.*))?$/.exec(line);
                if (!match) continue;
                const directive = match[1].toLowerCase();
                const rest = (match[2] ?? '').trim();

                if (directive === 'ifdef' || directive === 'ifndef') {
                    const symbol = rest.split(/\s+/)[0] ?? '';
                    const parentActive = isActive();
                    const defined = defines.has(symbol);
                    const cond = directive === 'ifdef' ? defined : !defined;
                    const active = parentActive && cond;
                    condStack.push({ parentActive, branchTaken: active, active });
                    continue;
                }
                if (directive === 'elif') {
                    const top = condStack[condStack.length - 1];
                    if (top) {
                        if (!top.parentActive || top.branchTaken) {
                            top.active = false;
                        } else {
                            const expr = rest.replace(/^defined\s*\(\s*(\w+)\s*\)/, '$1').split(/\s+/)[0] ?? '';
                            const cond = expr.startsWith('!')
                                ? !defines.has(expr.slice(1))
                                : Boolean(expr) && defines.has(expr);
                            top.active = cond;
                            if (cond) top.branchTaken = true;
                        }
                    }
                    continue;
                }
                if (directive === 'else') {
                    const top = condStack[condStack.length - 1];
                    if (top) {
                        top.active = top.parentActive && !top.branchTaken;
                        top.branchTaken = true;
                    }
                    continue;
                }
                if (directive === 'endif') {
                    condStack.pop();
                    continue;
                }
                if (!isActive()) continue;

                if (directive === 'define') {
                    const space = rest.search(/\s/);
                    const key = space < 0 ? rest : rest.slice(0, space);
                    const val = space < 0 ? '1' : rest.slice(space + 1).trim();
                    if (key) defines.set(key, val);
                    continue;
                }
                if (directive === 'undef') {
                    const key = rest.split(/\s+/)[0];
                    if (key) defines.delete(key);
                    continue;
                }
                if (directive === 'include') {
                    const incMatch = /^["<]([^">]+)[">]|^(\S+)/.exec(rest);
                    const target = incMatch?.[1] ?? incMatch?.[2];
                    if (!target) continue;
                    const resolved = await resolveIncludePath(
                        target,
                        canonical,
                        searchDirs,
                        options.fileExists,
                    );
                    if (resolved) {
                        await expandFile(resolved, activeChain);
                    } else {
                        missingIncludes.push(target);
                    }
                    continue;
                }
                continue;
            }
            if (!isActive()) continue;
            if (expandedLines.length >= MAX_TOP_LINES) {
                throw new Error('GROMACS topology exceeded maximum expanded line count.');
            }
            expandedLines.push(line);
        }
        activeChain.delete(canonical);
    }

    await expandFile(topPath, new Set());

    const compounds = new Map<string, CompoundDef>();
    const molecules: { name: string; count: number }[] = [];
    let currentCompound: CompoundDef | null = null;
    let section = '';

    for (const line of expandedLines) {
        if (line.startsWith('*')) continue;
        if (line.startsWith('[')) {
            const header = /^\[\s*([a-zA-Z0-9_]+)\s*\]/.exec(line);
            if (!header) throw new Error('Invalid section header in GROMACS topology.');
            section = header[1].toLowerCase();
            continue;
        }

        const tokens = line.split(/\s+/);
        if (tokens.length === 0) continue;

        if (section === 'moleculetype') {
            const name = tokens[0];
            currentCompound = {
                name,
                atoms: [],
                bonds: [],
                atomIndexByNr: new Map(),
                settlingWater: false,
            };
            compounds.set(name, currentCompound);
            section = 'moleculetype_done';
        } else if (section === 'atoms' && currentCompound) {
            if (tokens.length < 5) continue;
            const nr = Number.parseInt(tokens[0], 10);
            const resnr = Number.parseInt(tokens[2], 10);
            const residu = tokens[3];
            const atom = tokens[4];
            if (!Number.isFinite(nr) || !Number.isFinite(resnr)) continue;
            const localIdx = currentCompound.atoms.length;
            currentCompound.atoms.push({ nr, resnr, residu, atom });
            currentCompound.atomIndexByNr.set(nr, localIdx);
        } else if ((section === 'bonds' || section === 'constraints') && currentCompound) {
            if (tokens.length < 2) continue;
            const ai = currentCompound.atomIndexByNr.get(Number.parseInt(tokens[0], 10));
            const aj = currentCompound.atomIndexByNr.get(Number.parseInt(tokens[1], 10));
            if (ai !== undefined && aj !== undefined && ai !== aj) {
                currentCompound.bonds.push(ai < aj ? [ai, aj] : [aj, ai]);
            }
        } else if (section === 'settles' && currentCompound) {
            const ow = currentCompound.atomIndexByNr.get(Number.parseInt(tokens[0], 10)) ?? 0;
            if (ow + 1 < currentCompound.atoms.length) currentCompound.bonds.push([ow, ow + 1]);
            if (ow + 2 < currentCompound.atoms.length) currentCompound.bonds.push([ow, ow + 2]);
            currentCompound.settlingWater = true;
        } else if (section === 'molecules') {
            if (tokens.length < 2) continue;
            const count = Number.parseInt(tokens[1], 10);
            if (Number.isFinite(count) && count > 0) {
                molecules.push({ name: tokens[0], count });
            }
        }
    }

    if (molecules.length === 0) {
        throw new Error('GROMACS .top file contains no [ molecules ] entries.');
    }

    let knownAtoms = 0;
    let unresolvedWaterIndex = -1;
    for (let i = 0; i < molecules.length; i++) {
        const entry = molecules[i];
        const def = compounds.get(entry.name);
        if (def) {
            knownAtoms += def.atoms.length * entry.count;
        } else if (WATER_NAMES.has(entry.name.toUpperCase()) && unresolvedWaterIndex < 0) {
            unresolvedWaterIndex = i;
        } else {
            const fb = fallbackCompound(entry.name, entry.count, null);
            if (fb) {
                compounds.set(entry.name, fb);
                knownAtoms += fb.atoms.length * entry.count;
            }
        }
    }
    if (unresolvedWaterIndex >= 0) {
        const entry = molecules[unresolvedWaterIndex];
        const remaining = options.expectedAtomCount !== undefined
            ? options.expectedAtomCount - knownAtoms
            : null;
        const fb = fallbackCompound(entry.name, entry.count, remaining)!;
        compounds.set(entry.name, fb);
    }

    let totalAtoms = 0;
    let totalBonds = 0;
    for (const entry of molecules) {
        const def = compounds.get(entry.name);
        if (!def || def.atoms.length === 0) {
            const hint = missingIncludes.length > 0
                ? ` (unresolved #include: ${missingIncludes.join(', ')})`
                : '';
            throw new Error(`Molecule type '${entry.name}' in [ molecules ] is not defined${hint}.`);
        }
        totalAtoms += def.atoms.length * entry.count;
        const impliedTip3Bonds = def.bonds.length === 0 && WATER_NAMES.has(entry.name.toUpperCase()) && def.atoms.length >= 3
            ? 2
            : def.bonds.length;
        totalBonds += impliedTip3Bonds * entry.count;
        if (
            !Number.isSafeInteger(totalAtoms)
            || !Number.isSafeInteger(totalBonds)
            || totalAtoms > MAX_TOP_ATOMS
            || totalBonds > MAX_TOP_BONDS
        ) {
            throw new Error('GROMACS topology atom or bond count exceeds maximum supported size.');
        }
    }

    const atomNames = new Array<string>(totalAtoms);
    const compIds = new Array<string>(totalAtoms);
    const seqIds = new Int32Array(totalAtoms);
    const residueIndices = new Uint32Array(totalAtoms);
    const bondAtomA = new Uint32Array(totalBonds);
    const bondAtomB = new Uint32Array(totalBonds);

    let atomCursor = 0;
    let bondCursor = 0;
    let nextResidueIndex = 0;

    for (const entry of molecules) {
        const def = compounds.get(entry.name)!;
        const nAtoms = def.atoms.length;
        const firstResnr = def.atoms[0].resnr;
        let singleResidue = true;
        for (let a = 1; a < nAtoms; a++) {
            if (def.atoms[a].resnr !== firstResnr) {
                singleResidue = false;
                break;
            }
        }
        const effectiveBonds: [number, number][] = def.bonds.length > 0
            ? def.bonds
            : (WATER_NAMES.has(entry.name.toUpperCase()) && nAtoms >= 3 ? [[0, 1], [0, 2]] : []);

        for (let copy = 0; copy < entry.count; copy++) {
            const baseAtom = atomCursor;
            let prevResnr = Number.NaN;
            let currentResIdx = nextResidueIndex;
            for (let a = 0; a < nAtoms; a++) {
                const atom = def.atoms[a];
                if (a === 0 || atom.resnr !== prevResnr) {
                    currentResIdx = nextResidueIndex++;
                    prevResnr = atom.resnr;
                }
                atomNames[atomCursor] = atom.atom;
                compIds[atomCursor] = atom.residu;
                seqIds[atomCursor] = singleResidue ? atom.resnr + copy : atom.resnr;
                residueIndices[atomCursor] = currentResIdx;
                atomCursor++;
            }
            for (let b = 0; b < effectiveBonds.length; b++) {
                const [lo, hi] = effectiveBonds[b];
                bondAtomA[bondCursor] = baseAtom + lo;
                bondAtomB[bondCursor] = baseAtom + hi;
                bondCursor++;
            }
        }
    }

    const packed = packTopology({
        atomCount: totalAtoms,
        atomNames,
        compIds,
        seqIds,
        residueIndices,
        bondAtomA: bondCursor < totalBonds ? bondAtomA.subarray(0, bondCursor) : bondAtomA,
        bondAtomB: bondCursor < totalBonds ? bondAtomB.subarray(0, bondCursor) : bondAtomB,
        bondsComplete: true,
    });
    return { data: packed, atomCount: totalAtoms };
}
