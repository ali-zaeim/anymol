// GROMACS .top / .itp topology preprocessor and AMTP compiler.
import { readFile, realpath, stat } from 'node:fs/promises';
import { delimiter, dirname, isAbsolute, resolve } from 'node:path';
import { packRawTopology } from '../../js/codec.ts';
import type { DtypeCode } from '../../js/codec.ts';

const MAX_TOP_FILE_BYTES = 64 * 1024 * 1024;
const MAX_TOP_INCLUDES = 2048;
const MAX_TOP_LINES = 2_000_000;
const MAX_TOP_ATOMS = 25_000_000;
const MAX_TOP_BONDS = 50_000_000;
const BOND_KEY_STRIDE = 33_554_432; // > MAX_TOP_ATOMS, exact safe integer keys up to 25M atoms

type UnsignedTypedArray = Uint8Array | Uint16Array | Uint32Array;
type EncodedColumn = {
    readonly dtype: DtypeCode;
    readonly data: Uint8Array | Uint16Array | Uint32Array | Int16Array | Int32Array | Float32Array;
};

interface AtomTypeInfo {
    readonly atnum: number | null;
    readonly mass: number;
    readonly isVirtual: boolean;
}

interface CompoundDef {
    readonly name: string;
    readonly resnrs: number[];
    readonly residu: string[];
    readonly atom: string[];
    readonly atomTypes: string[];
    readonly masses: number[]; // NaN when omitted on [ atoms ] line
    readonly isVirtual: Uint8Array | number[];
    readonly explicitElems: string[]; // non-empty for fallback templates
    readonly bondLo: number[];
    readonly bondHi: number[];
    readonly bondKeys: Set<number>;
    sequentialNr: boolean;
    atomIndexByNr: Map<number, number> | null;
    settlingWater: boolean;
}

const DEFAULT_GMX_TOP_DIRS = [
    '/opt/homebrew/share/gromacs/top',
    '/usr/local/gromacs/share/gromacs/top',
    '/usr/local/share/gromacs/top',
    '/usr/share/gromacs/top',
];

// Periodic table symbols indexed by atomic number Z (1..118).
const ELEMENT_BY_Z: readonly string[] = [
    '',
    'H', 'HE', 'LI', 'BE', 'B', 'C', 'N', 'O', 'F', 'NE',
    'NA', 'MG', 'AL', 'SI', 'P', 'S', 'CL', 'AR', 'K', 'CA',
    'SC', 'TI', 'V', 'CR', 'MN', 'FE', 'CO', 'NI', 'CU', 'ZN',
    'GA', 'GE', 'AS', 'SE', 'BR', 'KR', 'RB', 'SR', 'Y', 'ZR',
    'NB', 'MO', 'TC', 'RU', 'RH', 'PD', 'AG', 'CD', 'IN', 'SN',
    'SB', 'TE', 'I', 'XE', 'CS', 'BA', 'LA', 'CE', 'PR', 'ND',
    'PM', 'SM', 'EU', 'GD', 'TB', 'DY', 'HO', 'ER', 'TM', 'YB',
    'LU', 'HF', 'TA', 'W', 'RE', 'OS', 'IR', 'PT', 'AU', 'HG',
    'TL', 'PB', 'BI', 'PO', 'AT', 'RN', 'FR', 'RA', 'AC', 'TH',
    'PA', 'U', 'NP', 'PU', 'AM', 'CM', 'BK', 'CF', 'ES', 'FM',
    'MD', 'NO', 'LR', 'RF', 'DB', 'SG', 'BH', 'HS', 'MT', 'DS',
    'RG', 'CN', 'NH', 'FL', 'MC', 'LV', 'TS', 'OG',
];

// Standard atomic weights indexed by Z (1..118).
const ATOMIC_MASS_BY_Z = new Float64Array([
    0,
    1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.18,
    22.99, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078,
    44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,
    69.723, 72.63, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224,
    92.906, 95.95, 98, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71,
    121.76, 127.6, 126.9, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91, 144.24,
    145, 150.36, 151.96, 157.25, 158.93, 162.5, 164.93, 167.26, 168.93, 173.05,
    174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59,
    204.38, 207.2, 208.98, 209, 210, 222, 223, 226, 227, 232.04,
    231.04, 238.03, 237, 244, 243, 247, 247, 251, 252, 257,
    258, 259, 266, 267, 268, 269, 270, 277, 278, 281,
    282, 285, 286, 289, 290, 293, 294, 294,
]);

const WATER1_NAMES = new Set(['W']);
const WATER_NAMES = new Set(['SOL', 'WAT', 'HOH', 'TIP3', 'TIP3P', 'SPC', 'SPCE']);
const WATER4_NAMES = new Set(['TIP4', 'TIP4P', 'TIP4PEW', 'OPC']);
const WATER5_NAMES = new Set(['TIP5', 'TIP5P']);
const ALL_WATER_NAMES = new Set([...WATER1_NAMES, ...WATER_NAMES, ...WATER4_NAMES, ...WATER5_NAMES]);

const MONATOMIC_IONS = new Set([
    'NA', 'NA+', 'SOD', 'K', 'K+', 'POT', 'CL', 'CL-', 'CLA',
    'MG', 'MG2+', 'CA', 'CA2+', 'CAL', 'ZN', 'ZN2+',
    'LI', 'LI+', 'LIT', 'RB', 'RB+', 'CS', 'CS+', 'CES', 'F', 'F-', 'BR', 'BR-', 'I', 'I-',
]);

const ION_ELEMENT_MAP: Readonly<Record<string, string>> = {
    NA: 'NA', SOD: 'NA',
    K: 'K', POT: 'K',
    CL: 'CL', CLA: 'CL',
    MG: 'MG',
    CA: 'CA', CAL: 'CA',
    ZN: 'ZN',
    LI: 'LI', LIT: 'LI',
    RB: 'RB',
    CS: 'CS', CES: 'CS',
    F: 'F', BR: 'BR', I: 'I',
};

const POLYMER_RES_NAMES = new Set([
    // Standard 20 amino acids + selenocysteine/pyrrolysine + common MD protonation & termini variants
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    'SEC', 'PYL', 'MSE', 'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP',
    'CYX', 'CYM', 'ASH', 'GLH', 'LYN', 'ARN', 'GLUP', 'ASPP', 'ACE', 'NME', 'NMA',
    // DNA / RNA standard + AMBER/GROMACS/CHARMM termini & full names
    'DA', 'DT', 'DG', 'DC', 'DA5', 'DT5', 'DG5', 'DC5', 'DA3', 'DT3', 'DG3', 'DC3',
    'DADE', 'DTHY', 'DGUA', 'DCYT',
    'A', 'U', 'G', 'C', 'RA', 'RU', 'RG', 'RC',
    'RA5', 'RU5', 'RG5', 'RC5', 'RA3', 'RU3', 'RG3', 'RC3',
    'A5', 'U5', 'G5', 'C5', 'A3', 'U3', 'G3', 'C3',
    'ADE', 'URA', 'GUA', 'CYT', 'THY',
]);

const WATER_OXYGEN_RES_NAMES = new Set([
    ...WATER_NAMES, ...WATER4_NAMES, ...WATER5_NAMES, 'H2O', 'DOD', 'TIP',
]);
const STANDARD_BIO_RES_NAMES = new Set([
    ...POLYMER_RES_NAMES,
    'SEP', 'TPO', 'PTR', 'PCA', 'HYP', 'LSN', 'NH2', 'FOR', 'CT3', 'UNK', 'CRO',
    'DI', 'DU', 'DI5', 'DI3', 'DU5', 'DU3', 'RI', 'RI5', 'RI3', 'I', 'T', 'N', 'DN',
]);
const AMBIGUOUS_NUCLEOBASE_RES_NAMES = new Set([
    'ADE', 'URA', 'GUA', 'CYT', 'THY', 'RU', 'RA', 'RC', 'RG',
]);
const NUCLEIC_BACKBONE_ATOMS = new Set([
    'P', "C4'", 'C4*', "O3'", 'O3*', "C3'", 'C3*', "O5'", 'O5*',
]);
const HMR_TWO_LETTER_SYMBOLS = new Set([
    'CA', 'CL', 'CO', 'CR', 'CS', 'CU', 'CD', 'CE',
    'NA', 'NI', 'NB', 'ND', 'NE',
    'OS',
    'SE', 'SI', 'SR', 'SN', 'SB', 'SC',
    'PB', 'PD', 'PT', 'PR', 'PM', 'PO', 'PU', 'PA',
]);
const VIRTUAL_ATOM_NAME_RE = /^(?:MW|EPW|LP\d*|VS\d*|DUM\d*)$/i;
const UNITED_CARBON_TYPE_RE = /^(?:CH[0-4]r?|CS[12]|CR1|LP[23])$/i;
const MARTINI_SC_NAME_RE = /^SC\d+$/;
const SC_ION_RES_RE = /^SC\d*[+-]\d*$/;
const MARTINI_MASS_BEAD_NAME_RE = /^(?:BB|R\d+|GL\d+|PO4|NC3|NH3|ROH|C\d+[AB]|D\d+[AB]|W)$/;
const MARTINI_BEAD_TYPE_RE = /^(?:[ST]?[PNCQ](?:[0-6][A-Z0-9]*|DA|A|D)|[ST]?X[1-4][A-Z0-9]*)$/i;
const MARTINI_RES_NAMES = new Set([
    'CHOL', 'DPPC', 'DOPC', 'POPC', 'POPE', 'DOPE', 'POPG', 'POPS',
    'DLPC', 'DMPC', 'DSPC', 'W', 'PW',
]);
const MARTINI_SC_RES_NAMES = new Set([...MARTINI_RES_NAMES, ...STANDARD_BIO_RES_NAMES]);

const TOP_LEVEL_SECTIONS = new Set([
    'defaults', 'atomtypes', 'bondtypes', 'pairtypes', 'angletypes',
    'dihedraltypes', 'constrainttypes', 'nonbond_params', 'implicit_genborn_params',
    'cmaptypes', 'system', 'molecules', 'intermolecular_interactions',
]);

const VIRTUAL_SITE_SECTIONS = new Set([
    'virtual_sites1', 'virtual_sites2', 'virtual_sites3', 'virtual_sites4', 'virtual_sitesn',
    'dummies2', 'dummies3', 'dummies4',
]);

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

function makeCompound(name: string): CompoundDef {
    return {
        name,
        resnrs: [],
        residu: [],
        atom: [],
        atomTypes: [],
        masses: [],
        isVirtual: [],
        explicitElems: [],
        bondLo: [],
        bondHi: [],
        bondKeys: new Set(),
        sequentialNr: true,
        atomIndexByNr: null,
        settlingWater: false,
    };
}

function addAtomToCompound(
    c: CompoundDef,
    nr: number,
    resnr: number,
    residu: string,
    atom: string,
    atomType: string,
    mass: number,
    explicitElem = '',
): void {
    const localIdx = c.resnrs.length;
    c.resnrs.push(resnr);
    c.residu.push(residu);
    c.atom.push(atom);
    c.atomTypes.push(atomType);
    c.masses.push(mass);
    (c.isVirtual as number[]).push(0);
    c.explicitElems.push(explicitElem);
    if (c.sequentialNr) {
        if (nr !== localIdx + 1) {
            c.sequentialNr = false;
            const m = new Map<number, number>();
            for (let k = 0; k < localIdx; k++) m.set(k + 1, k);
            m.set(nr, localIdx);
            c.atomIndexByNr = m;
        }
    } else {
        c.atomIndexByNr!.set(nr, localIdx);
    }
}

function lookupAtomIdx(c: CompoundDef, nr: number): number {
    if (c.sequentialNr) {
        const idx = nr - 1;
        return idx >= 0 && idx < c.resnrs.length ? idx : -1;
    }
    const v = c.atomIndexByNr!.get(nr);
    return v === undefined ? -1 : v;
}

function addBondToCompound(c: CompoundDef, ai: number, aj: number): void {
    if (ai < 0 || aj < 0 || ai === aj) return;
    const lo = ai < aj ? ai : aj;
    const hi = ai < aj ? aj : ai;
    const key = lo * BOND_KEY_STRIDE + hi;
    if (!c.bondKeys.has(key)) {
        c.bondKeys.add(key);
        c.bondLo.push(lo);
        c.bondHi.push(hi);
    }
}

function makeWaterFallback(name: string, sites: 1 | 3 | 4 | 5): CompoundDef {
    const c = makeCompound(name);
    if (sites === 1) {
        addAtomToCompound(c, 1, 1, name, 'W', 'W', 72, 'X');
        return c;
    }
    addAtomToCompound(c, 1, 1, name, 'OW', 'OW', 15.9994, 'O');
    addAtomToCompound(c, 2, 1, name, 'HW1', 'HW', 1.008, 'H');
    addAtomToCompound(c, 3, 1, name, 'HW2', 'HW', 1.008, 'H');
    if (sites === 4) {
        const vName = name.toUpperCase() === 'OPC' ? 'EPW' : 'MW';
        addAtomToCompound(c, 4, 1, name, vName, vName, 0, 'X');
    } else if (sites === 5) {
        addAtomToCompound(c, 4, 1, name, 'LP1', 'LP', 0, 'X');
        addAtomToCompound(c, 5, 1, name, 'LP2', 'LP', 0, 'X');
    }
    addBondToCompound(c, 0, 1);
    addBondToCompound(c, 0, 2);
    c.settlingWater = true;
    return c;
}

function fallbackCompound(
    name: string,
    molCount: number,
    remainingAtoms: number | null,
): CompoundDef | null {
    const upper = name.toUpperCase();
    if (WATER1_NAMES.has(upper)) return makeWaterFallback(name, 1);
    if (WATER4_NAMES.has(upper)) return makeWaterFallback(name, 4);
    if (WATER5_NAMES.has(upper)) return makeWaterFallback(name, 5);
    if (WATER_NAMES.has(upper)) {
        if (remainingAtoms !== null && molCount > 0) {
            if (remainingAtoms === molCount * 4) return makeWaterFallback(name, 4);
            if (remainingAtoms === molCount * 5) return makeWaterFallback(name, 5);
        }
        return makeWaterFallback(name, 3);
    }
    if (MONATOMIC_IONS.has(upper)) {
        const clean = upper.replace(/\d*[+-]\d*$/, '');
        const elem = ION_ELEMENT_MAP[clean] ?? clean;
        const c = makeCompound(name);
        addAtomToCompound(c, 1, 1, clean, clean, clean, Number.NaN, elem);
        return c;
    }
    return null;
}

function elementFromMass(mass: number): string {
    if (!Number.isFinite(mass) || mass <= 0) return '';
    let bestZ = 0;
    let bestDiff = Infinity;
    for (let z = 1; z < ATOMIC_MASS_BY_Z.length; z++) {
        const diff = Math.abs(mass - ATOMIC_MASS_BY_Z[z]);
        if (diff < bestDiff) {
            bestDiff = diff;
            bestZ = z;
        }
    }
    const tol = bestZ >= 20 ? 0.35 : 0.2;
    return bestZ > 0 && bestDiff <= tol ? ELEMENT_BY_Z[bestZ] : '';
}

function resolveAtomElement(
    atomName: string,
    residu: string,
    atomType: string,
    explicitMass: number,
    isVirtualFlag: boolean,
    explicitElem: string,
    atomTypes: ReadonlyMap<string, AtomTypeInfo>,
): string {
    if (explicitElem) return explicitElem;
    const typeInfo = atomTypes.get(atomType);
    const mass = Number.isFinite(explicitMass) && explicitMass > 0
        ? explicitMass
        : (typeInfo && Number.isFinite(typeInfo.mass) && typeInfo.mass > 0 ? typeInfo.mass : Number.NaN);
    const hasPositiveMass = Number.isFinite(mass) && mass > 0;
    if (
        isVirtualFlag
        || typeInfo?.isVirtual
        || explicitMass === 0
        || (!hasPositiveMass && (typeInfo?.atnum === 0 || (typeInfo?.atnum === null && typeInfo.mass === 0)))
    ) {
        return 'X';
    }
    if (typeInfo && typeInfo.atnum !== null && typeInfo.atnum >= 1 && typeInfo.atnum < ELEMENT_BY_Z.length) {
        return ELEMENT_BY_Z[typeInfo.atnum];
    }
    const upperAtom = atomName.toUpperCase();
    const upperRes = residu.toUpperCase();
    if (
        VIRTUAL_ATOM_NAME_RE.test(upperAtom)
        || ((upperAtom === 'M' || upperAtom === 'OM') && ALL_WATER_NAMES.has(upperRes))
    ) {
        return 'X';
    }
    const isMartiniBeadMass = hasPositiveMass && (
        Math.abs(mass - 45.0) < 0.03
        || Math.abs(mass - 36.0) < 0.1
        || Math.abs(mass - 54.0) < 0.1
        || Math.abs(mass - 72.0) < 0.1
    );
    const isMartiniWater = upperAtom === 'W'
        && (upperRes === 'W' || upperRes === 'PW')
        && (!hasPositiveMass || (mass >= 32.0 && mass <= 78.0));
    const isMartiniSc = MARTINI_SC_NAME_RE.test(upperAtom)
        && upperRes !== 'SC'
        && !SC_ION_RES_RE.test(upperRes)
        && !(hasPositiveMass && Math.abs(mass - 44.956) < 0.025)
        && (!hasPositiveMass || (mass >= 32.0 && mass <= 78.0))
        && (
            MARTINI_SC_RES_NAMES.has(upperRes)
            || MARTINI_BEAD_TYPE_RE.test(atomType)
        );
    if (
        upperAtom === 'BB'
        || isMartiniWater
        || isMartiniSc
        || (isMartiniBeadMass && (
            MARTINI_MASS_BEAD_NAME_RE.test(upperAtom)
            || MARTINI_RES_NAMES.has(upperRes)
            || MARTINI_BEAD_TYPE_RE.test(atomType)
        ))
    ) {
        return 'X';
    }
    if (hasPositiveMass) {
        if (
            (UNITED_CARBON_TYPE_RE.test(atomType) && mass >= 12.0 && mass <= 16.5)
            || (upperAtom.startsWith('C') && (
                Math.abs(mass - 13.019) < 0.05
                || Math.abs(mass - 14.027) < 0.015
                || Math.abs(mass - 15.035) < 0.05
            ))
        ) {
            return 'C';
        }
        // Guard against HMR / heavy-hydrogen water (e.g. HW/1HB mass 4.032 ~ He, OW/OH2 mass 9.95..13.98).
        if (
            /^\d*H/.test(upperAtom)
            && !(upperAtom === 'HE' && (upperRes === 'HE' || upperRes === 'HEL') && Math.abs(mass - 4.0026) < 0.01)
            && mass >= 1.9
            && mass <= 4.5
        ) {
            return 'H';
        }
        if (
            (upperAtom === 'OW' || upperAtom === 'OH2' || (upperAtom === 'O' && WATER_OXYGEN_RES_NAMES.has(upperRes)))
            && mass >= 8.0 && mass <= 16.5
        ) {
            return 'O';
        }
        // Guard HMR mass-depleted organic heavy atoms (C/N/O/S/P losing 1-3 H mass units).
        const alphaPrefix = /^[A-Z]+/.exec(upperAtom)?.[0] ?? '';
        if (
            alphaPrefix.length > 0
            && (!HMR_TWO_LETTER_SYMBOLS.has(alphaPrefix) || STANDARD_BIO_RES_NAMES.has(upperRes))
        ) {
            const first = alphaPrefix.charCodeAt(0);
            if (first === 67 && mass >= 8.5 && mass <= 12.5) return 'C';       // 'C'
            if (first === 78 && mass >= 10.5 && mass <= 14.5) return 'N';      // 'N'
            if (first === 79 && mass >= 11.5 && mass <= 16.5) return 'O';      // 'O'
            if (first === 83 && mass >= 28.0 && mass <= 32.5) return 'S';      // 'S'
            if (first === 80 && mass >= 27.0 && mass <= 31.5) return 'P';      // 'P'
        }
        const byMass = elementFromMass(mass);
        if (byMass) return byMass;
    }
    const cleanRes = upperRes.replace(/\d*[+-]\d*$/, '');
    const cleanAtom = upperAtom.replace(/\d*[+-]\d*$/, '');
    if (cleanRes === cleanAtom && ION_ELEMENT_MAP[cleanRes]) {
        return ION_ELEMENT_MAP[cleanRes];
    }
    return '';
}

function generatedChainId(index: number): string {
    let n = index;
    let out = '';
    do {
        out = String.fromCharCode(65 + (n % 26)) + out;
        n = Math.floor(n / 26) - 1;
    } while (n >= 0);
    return out;
}

function isPolymerCompound(def: CompoundDef, singleResidue: boolean): boolean {
    const nAtoms = def.resnrs.length;
    if (nAtoms < 2) return false;
    let allFreeNucleobaseRes = true;
    let hasNucleicBackbone = false;
    for (let a = 0; a < nAtoms; a++) {
        if (allFreeNucleobaseRes && !AMBIGUOUS_NUCLEOBASE_RES_NAMES.has(def.residu[a].toUpperCase())) {
            allFreeNucleobaseRes = false;
        }
        if (!hasNucleicBackbone && NUCLEIC_BACKBONE_ATOMS.has(def.atom[a].toUpperCase())) {
            hasNucleicBackbone = true;
        }
        if (!allFreeNucleobaseRes && hasNucleicBackbone) break;
    }
    if (allFreeNucleobaseRes && !hasNucleicBackbone) return false;
    if (!singleResidue) return true;
    const upperRes = def.residu[0].toUpperCase();
    if (POLYMER_RES_NAMES.has(upperRes)) return true;
    if (nAtoms < 3) return false;
    let hasN = false, hasCA = false, hasC = false;
    let hasC3 = false, hasC4 = false, hasO3 = false;
    for (let a = 0; a < nAtoms; a++) {
        const an = def.atom[a].toUpperCase();
        if (an === 'N') hasN = true;
        else if (an === 'CA') hasCA = true;
        else if (an === 'C') hasC = true;
        else if (an === "C3'" || an === 'C3*') hasC3 = true;
        else if (an === "C4'" || an === 'C4*') hasC4 = true;
        else if (an === "O3'" || an === 'O3*') hasO3 = true;
    }
    return (hasN && hasCA && hasC) || (hasC3 && hasC4 && hasO3);
}

const MAX_PREPROCESSOR_MACRO_DEPTH = 8;

function evalPreprocessorValue(
    expr: string,
    defines: ReadonlyMap<string, string>,
    depth: number,
    expanding: Set<string>,
): number {
    const tokens: string[] = [];
    let i = 0;
    const n = expr.length;
    while (i < n) {
        const c = expr[i];
        if (c <= ' ') {
            i++;
            continue;
        }
        const two = expr.slice(i, i + 2);
        if (two === '//') break;
        if (two === '/*') {
            const end = expr.indexOf('*/', i + 2);
            i = end < 0 ? n : end + 2;
            continue;
        }
        if (two === '&&' || two === '||' || two === '==' || two === '!=' || two === '<=' || two === '>=') {
            tokens.push(two);
            i += 2;
            continue;
        }
        if (
            c === '!' || c === '~' || c === '(' || c === ')' || c === '<' || c === '>'
            || c === '+' || c === '-' || c === '*' || c === '/' || c === '%'
        ) {
            tokens.push(c);
            i++;
            continue;
        }
        const start = i;
        while (i < n && /[A-Za-z0-9_]/.test(expr[i])) i++;
        if (i > start) {
            tokens.push(expr.slice(start, i));
        } else {
            i++;
        }
    }

    if (tokens.length === 0) return depth > 0 ? 1 : 0;

    let cur = 0;
    const peek = () => (cur < tokens.length ? tokens[cur] : '');

    function parseOr(): number {
        let left = parseAnd();
        while (peek() === '||') {
            cur++;
            const right = parseAnd();
            left = left !== 0 || right !== 0 ? 1 : 0;
        }
        return left;
    }

    function parseAnd(): number {
        let left = parseEq();
        while (peek() === '&&') {
            cur++;
            const right = parseEq();
            left = left !== 0 && right !== 0 ? 1 : 0;
        }
        return left;
    }

    function parseEq(): number {
        let left = parseRel();
        while (true) {
            const op = peek();
            if (op === '==' || op === '!=') {
                cur++;
                const right = parseRel();
                left = (op === '==' ? left === right : left !== right) ? 1 : 0;
            } else {
                break;
            }
        }
        return left;
    }

    function parseRel(): number {
        let left = parseAdd();
        while (true) {
            const op = peek();
            if (op === '<' || op === '<=' || op === '>' || op === '>=') {
                cur++;
                const right = parseAdd();
                if (op === '<') left = left < right ? 1 : 0;
                else if (op === '<=') left = left <= right ? 1 : 0;
                else if (op === '>') left = left > right ? 1 : 0;
                else left = left >= right ? 1 : 0;
            } else {
                break;
            }
        }
        return left;
    }

    function parseAdd(): number {
        let left = parseMul();
        while (true) {
            const op = peek();
            if (op === '+' || op === '-') {
                cur++;
                const right = parseMul();
                left = op === '+' ? left + right : left - right;
            } else {
                break;
            }
        }
        return left;
    }

    function parseMul(): number {
        let left = parseUnary();
        while (true) {
            const op = peek();
            if (op === '*' || op === '/' || op === '%') {
                cur++;
                const right = parseUnary();
                if (op === '*') left = left * right;
                else if (op === '/') left = right === 0 ? 0 : Math.trunc(left / right);
                else left = right === 0 ? 0 : left % right;
            } else {
                break;
            }
        }
        return left;
    }

    function parseUnary(): number {
        const tok = peek();
        if (tok === '!') {
            cur++;
            return parseUnary() === 0 ? 1 : 0;
        }
        if (tok === '+') {
            cur++;
            return +parseUnary();
        }
        if (tok === '-') {
            cur++;
            return -parseUnary();
        }
        if (tok === '~') {
            cur++;
            return ~parseUnary();
        }
        if (tok === '(') {
            cur++;
            const v = parseOr();
            if (peek() === ')') cur++;
            return v;
        }
        if (tok === 'defined') {
            cur++;
            let sym = '';
            if (peek() === '(') {
                cur++;
                sym = peek();
                if (sym) cur++;
                if (peek() === ')') cur++;
            } else {
                sym = peek();
                if (sym) cur++;
            }
            return sym && defines.has(sym) ? 1 : 0;
        }
        if (!tok) return 0;
        cur++;
        if (/^0[xX][0-9a-fA-F]+[uUlL]*$/.test(tok)) {
            return Number.parseInt(tok.replace(/[uUlL]+$/, ''), 16);
        }
        if (/^\d+[uUlL]*$/.test(tok)) {
            return Number.parseInt(tok.replace(/[uUlL]+$/, ''), 10);
        }
        if (!defines.has(tok) || depth >= MAX_PREPROCESSOR_MACRO_DEPTH || expanding.has(tok)) {
            return 0;
        }
        const val = defines.get(tok)!.trim();
        if (val === '') return 1;
        expanding.add(tok);
        try {
            return evalPreprocessorValue(val, defines, depth + 1, expanding);
        } finally {
            expanding.delete(tok);
        }
    }

    return parseOr();
}

// Recursive-descent C/GROMACS preprocessor expression evaluator for #if / #elif.
function evalPreprocessorExpr(expr: string, defines: ReadonlyMap<string, string>): boolean {
    return evalPreprocessorValue(expr, defines, 0, new Set()) !== 0;
}

function uintArrayForMax(length: number, maxValue: number): { dtype: 'u1' | 'u2' | 'u4'; data: UnsignedTypedArray } {
    if (maxValue <= 0xff) return { dtype: 'u1', data: new Uint8Array(length) };
    if (maxValue <= 0xffff) return { dtype: 'u2', data: new Uint16Array(length) };
    return { dtype: 'u4', data: new Uint32Array(length) };
}

function cleanStr(s: string, fallback: string): string {
    if (!s) return fallback;
    const t = s.indexOf('\0') >= 0 ? s.replace(/\0/g, '').trim() : s.trim();
    return t || fallback;
}

function parseIntSlice(text: string, start: number, end: number): number {
    let p = start;
    if (p >= end) return Number.NaN;
    let neg = false;
    const c = text.charCodeAt(p);
    if (c === 45) { neg = true; p++; }
    else if (c === 43) { p++; }
    if (p >= end) return Number.NaN;
    let val = 0;
    let any = false;
    while (p < end) {
        const d = text.charCodeAt(p) - 48;
        if (d < 0 || d > 9) break;
        val = val * 10 + d;
        any = true;
        p++;
    }
    return any ? (neg ? -val : val) : Number.NaN;
}

function parseUnsignedIntExact(token: string): number | null {
    if (!token) return null;
    let val = 0;
    for (let i = 0; i < token.length; i++) {
        const d = token.charCodeAt(i) - 48;
        if (d < 0 || d > 9) return null;
        val = val * 10 + d;
    }
    return val;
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

const SEC_NONE = 0;
const SEC_ATOMTYPES = 1;
const SEC_MOLECULETYPE = 2;
const SEC_ATOMS = 3;
const SEC_BONDS = 4;
const SEC_CONSTRAINTS = 5;
const SEC_SETTLES = 6;
const SEC_VSITES = 7;
const SEC_MOLECULES = 8;

interface CompiledCompoundMeta {
    readonly nAtoms: number;
    readonly singleResidue: boolean;
    readonly isPolymer: boolean;
    readonly firstResnr: number;
    readonly resCountPerCopy: number;
    readonly localMinSeq: number;
    readonly localMaxSeq: number;
    readonly localResOffset: Uint32Array;
    readonly resnrs: Int32Array;
    readonly cleanAtomNames: string[];
    readonly cleanCompIds: string[];
    readonly cleanElems: string[];
    atomCodes: Uint32Array | null;
    compCodes: Uint32Array | null;
    elemCodes: Uint32Array | null;
    readonly bondLo: Uint32Array;
    readonly bondHi: Uint32Array;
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
    let includeCount = 0;
    let lineCount = 0;

    const atomTypes = new Map<string, AtomTypeInfo>();
    const compounds = new Map<string, CompoundDef>();
    const compoundsLower = new Map<string, CompoundDef>();
    const molecules: { name: string; count: number }[] = [];
    let currentCompound: CompoundDef | null = null;
    let sectionId = SEC_NONE;

    const isActive = () => condStack.length === 0 || condStack[condStack.length - 1].active;
    const findCompound = (name: string) => compounds.get(name) ?? compoundsLower.get(name.toLowerCase());

    function processSpan(text: string, start: number, end: number): void {
        const c0 = text.charCodeAt(start);
        if (c0 === 42) return; // '*'
        if (c0 === 91) { // '['
            const header = /^\[\s*([a-zA-Z0-9_]+)\s*\]/.exec(text.slice(start, end));
            if (!header) throw new Error('Invalid section header in GROMACS topology.');
            const name = header[1].toLowerCase();
            if (TOP_LEVEL_SECTIONS.has(name)) {
                currentCompound = null;
            }
            if (name === 'atomtypes') sectionId = SEC_ATOMTYPES;
            else if (name === 'moleculetype') sectionId = SEC_MOLECULETYPE;
            else if (name === 'atoms') sectionId = SEC_ATOMS;
            else if (name === 'bonds') sectionId = SEC_BONDS;
            else if (name === 'constraints') sectionId = SEC_CONSTRAINTS;
            else if (name === 'settles') sectionId = SEC_SETTLES;
            else if (VIRTUAL_SITE_SECTIONS.has(name)) sectionId = SEC_VSITES;
            else if (name === 'molecules') sectionId = SEC_MOLECULES;
            else sectionId = SEC_NONE;
            return;
        }
        if (sectionId === SEC_NONE) return;

        if (sectionId === SEC_BONDS || sectionId === SEC_CONSTRAINTS) {
            if (!currentCompound) return;
            let p = start;
            const s1 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const nr1 = parseIntSlice(text, s1, p);
            while (p < end && text.charCodeAt(p) <= 32) p++;
            const s2 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            if (p === s2) return;
            const nr2 = parseIntSlice(text, s2, p);
            if (sectionId === SEC_BONDS) {
                while (p < end && text.charCodeAt(p) <= 32) p++;
                const s3 = p;
                while (p < end && text.charCodeAt(p) > 32) p++;
                if (p > s3 && parseIntSlice(text, s3, p) === 6) {
                    // GROMACS bond function type 6 is a non-bonded harmonic restraint / elastic network spring.
                    return;
                }
            }
            const ai = lookupAtomIdx(currentCompound, nr1);
            const aj = lookupAtomIdx(currentCompound, nr2);
            addBondToCompound(currentCompound, ai, aj);
        } else if (sectionId === SEC_ATOMS) {
            if (!currentCompound) return;
            let p = start;
            // tok 0: nr
            const s0 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const nr = parseIntSlice(text, s0, p);
            // tok 1: atomType
            while (p < end && text.charCodeAt(p) <= 32) p++;
            const s1 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const e1 = p;
            // tok 2: resnr
            while (p < end && text.charCodeAt(p) <= 32) p++;
            const s2 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const resnr = parseIntSlice(text, s2, p);
            // tok 3: residu
            while (p < end && text.charCodeAt(p) <= 32) p++;
            const s3 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const e3 = p;
            // tok 4: atom
            while (p < end && text.charCodeAt(p) <= 32) p++;
            const s4 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const e4 = p;
            if (e4 === s4 || !Number.isFinite(nr) || !Number.isFinite(resnr)) return;
            // optional tok 5 (cgnr), tok 6 (charge), tok 7 (mass)
            let mass = Number.NaN;
            while (p < end && text.charCodeAt(p) <= 32) p++;
            while (p < end && text.charCodeAt(p) > 32) p++; // skip cgnr
            while (p < end && text.charCodeAt(p) <= 32) p++;
            while (p < end && text.charCodeAt(p) > 32) p++; // skip charge
            while (p < end && text.charCodeAt(p) <= 32) p++;
            const s7 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            if (p > s7) {
                const parsedMass = Number(text.slice(s7, p));
                if (Number.isFinite(parsedMass) && parsedMass >= 0) mass = parsedMass;
            }
            addAtomToCompound(
                currentCompound,
                nr,
                resnr,
                text.slice(s3, e3),
                text.slice(s4, e4),
                text.slice(s1, e1),
                mass,
            );
        } else if (sectionId === SEC_ATOMTYPES) {
            const toks = text.slice(start, end).split(/\s+/);
            if (toks.length < 4) return;
            const typeName = toks[0];
            if (!typeName) return;
            let ptypeIdx = -1;
            for (const candidate of [3, 4, 5]) {
                if (candidate < toks.length && toks[candidate].length === 1) {
                    const ch = toks[candidate].toUpperCase();
                    if (ch === 'A' || ch === 'D' || ch === 'V' || ch === 'S' || ch === 'B') {
                        ptypeIdx = candidate;
                        break;
                    }
                }
            }
            if (ptypeIdx < 0) return;
            const ptype = toks[ptypeIdx].toUpperCase();
            const isVirtual = ptype === 'D' || ptype === 'V';
            const mass = Number(toks[ptypeIdx - 2]);
            let atnum: number | null = null;
            if (ptypeIdx === 4) {
                const z = parseUnsignedIntExact(toks[1]);
                if (z !== null && z <= 118) atnum = z;
            } else if (ptypeIdx === 5) {
                const z = parseUnsignedIntExact(toks[2]);
                if (z !== null && z <= 118) atnum = z;
            }
            atomTypes.set(typeName, {
                atnum,
                mass: Number.isFinite(mass) && mass >= 0 ? mass : Number.NaN,
                isVirtual,
            });
        } else if (sectionId === SEC_MOLECULETYPE) {
            let p = start;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const name = text.slice(start, p);
            if (!name) return;
            currentCompound = makeCompound(name);
            compounds.set(name, currentCompound);
            compoundsLower.set(name.toLowerCase(), currentCompound);
            sectionId = SEC_NONE;
        } else if (sectionId === SEC_SETTLES) {
            if (!currentCompound) return;
            let p = start;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const nr = parseIntSlice(text, start, p);
            const idx = lookupAtomIdx(currentCompound, nr);
            const ow = idx >= 0 ? idx : 0;
            if (ow + 1 < currentCompound.resnrs.length) addBondToCompound(currentCompound, ow, ow + 1);
            if (ow + 2 < currentCompound.resnrs.length) addBondToCompound(currentCompound, ow, ow + 2);
            currentCompound.settlingWater = true;
        } else if (sectionId === SEC_VSITES) {
            if (!currentCompound) return;
            let p = start;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const nr = parseIntSlice(text, start, p);
            const idx = lookupAtomIdx(currentCompound, nr);
            if (idx >= 0) currentCompound.isVirtual[idx] = 1;
        } else if (sectionId === SEC_MOLECULES) {
            let p = start;
            while (p < end && text.charCodeAt(p) > 32) p++;
            const molName = text.slice(start, p);
            while (p < end && text.charCodeAt(p) <= 32) p++;
            const s2 = p;
            while (p < end && text.charCodeAt(p) > 32) p++;
            if (p === s2) return;
            const count = parseIntSlice(text, s2, p);
            if (Number.isFinite(count) && count > 0) {
                molecules.push({ name: molName, count });
            }
        }
    }

    async function expandFile(filePath: string, activeChain: Set<string>): Promise<void> {
        const canonical = customFs
            ? resolve(filePath)
            : (await realpath(filePath).catch(() => resolve(filePath)));
        if (activeChain.has(canonical)) return;
        if (++includeCount > MAX_TOP_INCLUDES) {
            throw new Error('GROMACS topology exceeded maximum #include count.');
        }
        activeChain.add(canonical);
        try {
            const text = await readText(canonical);
            const textLen = text.length;
            let pos = 0;
            let pending = '';
            let nextSemi = text.indexOf(';');

            while (pos < textLen) {
                // Skip ignored sections ([pairs], [angles], [dihedrals], [cmap], etc.) directly to the next '[' or '#'.
                if (!pending && sectionId === SEC_NONE && isActive()) {
                    const nextBr = text.indexOf('[', pos);
                    const nextHash = text.indexOf('#', pos);
                    let target = textLen;
                    if (nextBr >= 0 && nextBr < target) target = nextBr;
                    if (nextHash >= 0 && nextHash < target) target = nextHash;
                    if (target > pos) {
                        const prevNl = text.lastIndexOf('\n', target - 1);
                        const jumpPos = prevNl >= pos ? prevNl + 1 : pos;
                        if (jumpPos > pos) {
                            pos = jumpPos;
                            if (nextSemi >= 0 && nextSemi < pos) nextSemi = text.indexOf(';', pos);
                            continue;
                        }
                    }
                }

                let nl = text.indexOf('\n', pos);
                if (nl < 0) nl = textLen;
                let lineEnd = nl > pos && text.charCodeAt(nl - 1) === 13 ? nl - 1 : nl;
                if (nextSemi >= 0 && nextSemi < pos) nextSemi = text.indexOf(';', pos);
                if (nextSemi >= 0 && nextSemi < lineEnd) lineEnd = nextSemi;
                while (lineEnd > pos && text.charCodeAt(lineEnd - 1) <= 32) lineEnd--;
                let lineStart = pos;
                if (!pending) {
                    while (lineStart < lineEnd && text.charCodeAt(lineStart) <= 32) lineStart++;
                }
                pos = nl + 1;

                if (lineEnd > lineStart && text.charCodeAt(lineEnd - 1) === 92) {
                    pending += `${text.slice(lineStart, lineEnd - 1)} `;
                    continue;
                }
                if (!pending && lineStart >= lineEnd) continue;

                if (!pending && text.charCodeAt(lineStart) !== 35) {
                    if (!isActive()) continue;
                    if (++lineCount > MAX_TOP_LINES) {
                        throw new Error('GROMACS topology exceeded maximum expanded line count.');
                    }
                    processSpan(text, lineStart, lineEnd);
                    continue;
                }

                const line = pending ? (pending + text.slice(lineStart, lineEnd)).trim() : text.slice(lineStart, lineEnd);
                pending = '';
                if (!line) continue;

                if (line.charCodeAt(0) === 35) {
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
                    } else if (directive === 'if') {
                        const parentActive = isActive();
                        const cond = parentActive ? evalPreprocessorExpr(rest, defines) : false;
                        const active = parentActive && cond;
                        condStack.push({ parentActive, branchTaken: active, active });
                    } else if (directive === 'elif') {
                        const top = condStack[condStack.length - 1];
                        if (top) {
                            if (!top.parentActive || top.branchTaken) {
                                top.active = false;
                            } else {
                                const cond = evalPreprocessorExpr(rest, defines);
                                top.active = cond;
                                if (cond) top.branchTaken = true;
                            }
                        }
                    } else if (directive === 'else') {
                        const top = condStack[condStack.length - 1];
                        if (top) {
                            top.active = top.parentActive && !top.branchTaken;
                            top.branchTaken = true;
                        }
                    } else if (directive === 'endif') {
                        condStack.pop();
                    } else if (isActive()) {
                        if (directive === 'define') {
                            const space = rest.search(/\s/);
                            const key = space < 0 ? rest : rest.slice(0, space);
                            const val = space < 0 ? '1' : rest.slice(space + 1).trim();
                            if (key) defines.set(key, val);
                        } else if (directive === 'undef') {
                            const key = rest.split(/\s+/)[0];
                            if (key) defines.delete(key);
                        } else if (directive === 'include') {
                            const incMatch = /^["<]([^">]+)[">]|^(\S+)/.exec(rest);
                            const target = incMatch?.[1] ?? incMatch?.[2];
                            if (target) {
                                const resolved = await resolveIncludePath(
                                    target,
                                    canonical,
                                    searchDirs,
                                    options.fileExists,
                                );
                                if (resolved) {
                                    // Isolate unclosed #ifdef/#if in included .itp files from corrupting parent .top.
                                    const savedCondLen = condStack.length;
                                    try {
                                        await expandFile(resolved, activeChain);
                                    } finally {
                                        condStack.length = savedCondLen;
                                    }
                                } else {
                                    missingIncludes.push(target);
                                }
                            }
                        }
                    }
                    continue;
                }
                if (!isActive()) continue;
                if (++lineCount > MAX_TOP_LINES) {
                    throw new Error('GROMACS topology exceeded maximum expanded line count.');
                }
                processSpan(line, 0, line.length);
            }
            if (pending.trim() && isActive()) {
                const p = pending.trim();
                processSpan(p, 0, p.length);
            }
        } finally {
            activeChain.delete(canonical);
        }
    }

    await expandFile(topPath, new Set());

    if (molecules.length === 0) {
        throw new Error('GROMACS .top file contains no [ molecules ] entries.');
    }

    // Resolve known definitions, fixed-site fallbacks, and aggregate ALL unresolved water copies before inferring site count.
    let knownAtoms = 0;
    let unresolvedWaterCount = 0;
    const unresolvedWaterNames = new Set<string>();
    for (let i = 0; i < molecules.length; i++) {
        const entry = molecules[i];
        const def = findCompound(entry.name);
        if (def) {
            knownAtoms += def.resnrs.length * entry.count;
        } else if (WATER_NAMES.has(entry.name.toUpperCase())) {
            unresolvedWaterNames.add(entry.name);
            unresolvedWaterCount += entry.count;
        } else {
            const fb = fallbackCompound(entry.name, entry.count, null);
            if (fb) {
                compounds.set(entry.name, fb);
                compoundsLower.set(entry.name.toLowerCase(), fb);
                knownAtoms += fb.resnrs.length * entry.count;
            }
        }
    }
    if (unresolvedWaterNames.size > 0) {
        const remaining = options.expectedAtomCount !== undefined
            ? options.expectedAtomCount - knownAtoms
            : null;
        for (const waterName of unresolvedWaterNames) {
            const fb = fallbackCompound(waterName, unresolvedWaterCount, remaining)!;
            compounds.set(waterName, fb);
            compoundsLower.set(waterName.toLowerCase(), fb);
        }
    }

    let totalAtoms = 0;
    let totalBonds = 0;
    let totalResidues = 0;
    let minSeqId = 0x7fffffff;
    let maxSeqId = -0x80000000;
    const atomNameSet = new Set<string>();
    const compIdSet = new Set<string>();
    const elemSet = new Set<string>();
    const chainIdSet = new Set<string>();
    const usedCompounds = new Map<CompoundDef, CompiledCompoundMeta>();
    const resolvedEntries: { def: CompoundDef; meta: CompiledCompoundMeta; count: number; chainIds: string[] | null }[] = [];
    let nextChainIndex = 0;

    for (const entry of molecules) {
        const def = findCompound(entry.name);
        if (!def || def.resnrs.length === 0) {
            const hint = missingIncludes.length > 0
                ? ` (unresolved #include: ${missingIncludes.join(', ')})`
                : '';
            throw new Error(`Molecule type '${entry.name}' in [ molecules ] is not defined${hint}.`);
        }
        const nAtoms = def.resnrs.length;
        const impliedWater = def.bondLo.length === 0
            && (WATER_NAMES.has(entry.name.toUpperCase()) || WATER4_NAMES.has(entry.name.toUpperCase()) || WATER5_NAMES.has(entry.name.toUpperCase()))
            && nAtoms >= 3;
        const nBondsDef = impliedWater ? 2 : def.bondLo.length;
        totalAtoms += nAtoms * entry.count;
        totalBonds += nBondsDef * entry.count;
        if (
            !Number.isSafeInteger(totalAtoms)
            || !Number.isSafeInteger(totalBonds)
            || totalAtoms > MAX_TOP_ATOMS
            || totalBonds > MAX_TOP_BONDS
        ) {
            throw new Error('GROMACS topology atom or bond count exceeds maximum supported size.');
        }

        let meta = usedCompounds.get(def);
        if (!meta) {
            const firstResnr = def.resnrs[0];
            let singleResidue = true;
            let resCountPerCopy = 1;
            let prevResnr = firstResnr;
            let localMinSeq = firstResnr;
            let localMaxSeq = firstResnr;
            const localResOffset = new Uint32Array(nAtoms);
            const resnrs = new Int32Array(nAtoms);
            const cleanAtomNames = new Array<string>(nAtoms);
            const cleanCompIds = new Array<string>(nAtoms);
            const cleanElems = new Array<string>(nAtoms);
            for (let a = 0; a < nAtoms; a++) {
                const r = def.resnrs[a];
                resnrs[a] = r;
                if (a > 0 && r !== prevResnr) {
                    singleResidue = false;
                    resCountPerCopy++;
                    prevResnr = r;
                }
                localResOffset[a] = resCountPerCopy - 1;
                if (r < localMinSeq) localMinSeq = r;
                if (r > localMaxSeq) localMaxSeq = r;
                const an = cleanStr(def.atom[a], 'X');
                const ci = cleanStr(def.residu[a], 'UNK');
                const el = resolveAtomElement(
                    an,
                    ci,
                    def.atomTypes[a],
                    def.masses[a],
                    def.isVirtual[a] === 1,
                    def.explicitElems[a],
                    atomTypes,
                );
                cleanAtomNames[a] = an;
                cleanCompIds[a] = ci;
                cleanElems[a] = el;
                atomNameSet.add(an);
                compIdSet.add(ci);
                elemSet.add(el);
            }
            const isPolymer = isPolymerCompound(def, singleResidue);
            const bondLo = impliedWater ? Uint32Array.of(0, 0) : Uint32Array.from(def.bondLo);
            const bondHi = impliedWater ? Uint32Array.of(1, 2) : Uint32Array.from(def.bondHi);
            meta = {
                nAtoms,
                singleResidue,
                isPolymer,
                firstResnr,
                resCountPerCopy,
                localMinSeq,
                localMaxSeq,
                localResOffset,
                resnrs,
                cleanAtomNames,
                cleanCompIds,
                cleanElems,
                atomCodes: null,
                compCodes: null,
                elemCodes: null,
                bondLo,
                bondHi,
            };
            usedCompounds.set(def, meta);
        }

        totalResidues += meta.resCountPerCopy * entry.count;
        if (meta.singleResidue && !meta.isPolymer) {
            if (meta.firstResnr < minSeqId) minSeqId = meta.firstResnr;
            if (meta.firstResnr + entry.count - 1 > maxSeqId) maxSeqId = meta.firstResnr + entry.count - 1;
        } else {
            if (meta.localMinSeq < minSeqId) minSeqId = meta.localMinSeq;
            if (meta.localMaxSeq > maxSeqId) maxSeqId = meta.localMaxSeq;
        }

        let chainIds: string[] | null = null;
        if (meta.isPolymer) {
            chainIds = new Array<string>(entry.count);
            for (let c = 0; c < entry.count; c++) {
                const cid = generatedChainId(nextChainIndex++);
                chainIds[c] = cid;
                chainIdSet.add(cid);
            }
        } else {
            chainIdSet.add('');
        }
        resolvedEntries.push({ def, meta, count: entry.count, chainIds });
    }

    const atomNameTable = [...atomNameSet].sort();
    const compIdTable = [...compIdSet].sort();
    const elemTable = [...elemSet].sort();
    const chainIdTable = [...chainIdSet].sort();

    const atomNameSlot = new Map<string, number>();
    for (let i = 0; i < atomNameTable.length; i++) atomNameSlot.set(atomNameTable[i], i);
    const compIdSlot = new Map<string, number>();
    for (let i = 0; i < compIdTable.length; i++) compIdSlot.set(compIdTable[i], i);
    const elemSlot = new Map<string, number>();
    for (let i = 0; i < elemTable.length; i++) elemSlot.set(elemTable[i], i);
    const chainIdSlot = new Map<string, number>();
    for (let i = 0; i < chainIdTable.length; i++) chainIdSlot.set(chainIdTable[i], i);

    for (const meta of usedCompounds.values()) {
        const ac = new Uint32Array(meta.nAtoms);
        const cc = new Uint32Array(meta.nAtoms);
        const ec = new Uint32Array(meta.nAtoms);
        for (let a = 0; a < meta.nAtoms; a++) {
            ac[a] = atomNameSlot.get(meta.cleanAtomNames[a])!;
            cc[a] = compIdSlot.get(meta.cleanCompIds[a])!;
            ec[a] = elemSlot.get(meta.cleanElems[a])!;
        }
        meta.atomCodes = ac;
        meta.compCodes = cc;
        meta.elemCodes = ec;
    }

    const strings: Record<string, string[]> = {
        atom_names: atomNameTable,
        comp_ids: compIdTable,
        elements: elemTable.length > 0 ? elemTable : [''],
    };
    const scalars: Record<string, number> = {};
    const columns: Record<string, EncodedColumn> = {};

    const atomNameCol = atomNameTable.length > 1 ? uintArrayForMax(totalAtoms, atomNameTable.length - 1) : null;
    if (atomNameCol) columns.atom_name = atomNameCol;
    const atomNameArr = atomNameCol?.data ?? null;

    const compIdCol = compIdTable.length > 1 ? uintArrayForMax(totalAtoms, compIdTable.length - 1) : null;
    if (compIdCol) columns.comp_id = compIdCol;
    const compIdArr = compIdCol?.data ?? null;

    const elemCol = elemTable.length > 1 ? uintArrayForMax(totalAtoms, elemTable.length - 1) : null;
    if (elemCol) columns.element = elemCol;
    const elemArr = elemCol?.data ?? null;

    let chainIdArr: UnsignedTypedArray | null = null;
    if (!(chainIdTable.length === 1 && chainIdTable[0] === '')) {
        strings.chain_ids = chainIdTable;
        if (chainIdTable.length > 1) {
            const chainCol = uintArrayForMax(totalAtoms, chainIdTable.length - 1);
            columns.chain_id = chainCol;
            chainIdArr = chainCol.data;
        }
    }

    let seqIdArr: Int16Array | Int32Array | null = null;
    if (minSeqId === maxSeqId) {
        scalars.seq_id = minSeqId;
    } else if (minSeqId >= -32768 && maxSeqId <= 32767) {
        seqIdArr = new Int16Array(totalAtoms);
        columns.seq_id = { dtype: 'i2', data: seqIdArr };
    } else {
        seqIdArr = new Int32Array(totalAtoms);
        columns.seq_id = { dtype: 'i4', data: seqIdArr };
    }

    const maxResIdx = totalResidues - 1;
    let resIdxArr: UnsignedTypedArray | null = null;
    if (maxResIdx === 0) {
        scalars.residue_index = 0;
    } else {
        const resCol = uintArrayForMax(totalAtoms, maxResIdx);
        columns.residue_index = resCol;
        resIdxArr = resCol.data;
    }

    let bondAArr: UnsignedTypedArray | null = null;
    let bondBArr: UnsignedTypedArray | null = null;
    if (totalBonds > 0) {
        const colA = uintArrayForMax(totalBonds, totalAtoms - 1);
        const colB = uintArrayForMax(totalBonds, totalAtoms - 1);
        columns.bond_atom_a = colA;
        columns.bond_atom_b = colB;
        bondAArr = colA.data;
        bondBArr = colB.data;
    }

    let atomCursor = 0;
    let bondCursor = 0;
    let nextResIdx = 0;
    for (const entry of resolvedEntries) {
        const { meta, count, chainIds } = entry;
        const {
            nAtoms,
            singleResidue,
            isPolymer,
            firstResnr,
            resCountPerCopy,
            localResOffset,
            resnrs,
            bondLo,
            bondHi,
        } = meta;
        const atomCodes = meta.atomCodes!;
        const compCodes = meta.compCodes!;
        const elemCodes = meta.elemCodes!;
        const nBonds = bondLo.length;

        if (singleResidue && !isPolymer && nAtoms === 3 && nBonds === 2) {
            const a0 = atomCodes[0], a1 = atomCodes[1], a2 = atomCodes[2];
            const c0 = compCodes[0], c1 = compCodes[1], c2 = compCodes[2];
            const e0 = elemCodes[0], e1 = elemCodes[1], e2 = elemCodes[2];
            const bl0 = bondLo[0], bh0 = bondHi[0], bl1 = bondLo[1], bh1 = bondHi[1];
            for (let copy = 0; copy < count; copy++) {
                const base = atomCursor;
                const seq = firstResnr + copy;
                const ridx = nextResIdx++;
                if (atomNameArr) { atomNameArr[base] = a0; atomNameArr[base + 1] = a1; atomNameArr[base + 2] = a2; }
                if (compIdArr) { compIdArr[base] = c0; compIdArr[base + 1] = c1; compIdArr[base + 2] = c2; }
                if (elemArr) { elemArr[base] = e0; elemArr[base + 1] = e1; elemArr[base + 2] = e2; }
                if (seqIdArr) { seqIdArr[base] = seq; seqIdArr[base + 1] = seq; seqIdArr[base + 2] = seq; }
                if (resIdxArr) { resIdxArr[base] = ridx; resIdxArr[base + 1] = ridx; resIdxArr[base + 2] = ridx; }
                bondAArr![bondCursor] = base + bl0;
                bondBArr![bondCursor] = base + bh0;
                bondAArr![bondCursor + 1] = base + bl1;
                bondBArr![bondCursor + 1] = base + bh1;
                atomCursor = base + 3;
                bondCursor += 2;
            }
        } else if (singleResidue) {
            for (let copy = 0; copy < count; copy++) {
                const base = atomCursor;
                const seq = isPolymer ? firstResnr : firstResnr + copy;
                const ridx = nextResIdx++;
                if (chainIdArr && chainIds) {
                    const cCode = chainIdSlot.get(chainIds[copy])!;
                    if (cCode !== 0) chainIdArr.fill(cCode, base, base + nAtoms);
                }
                for (let a = 0; a < nAtoms; a++) {
                    const idx = base + a;
                    if (atomNameArr) atomNameArr[idx] = atomCodes[a];
                    if (compIdArr) compIdArr[idx] = compCodes[a];
                    if (elemArr) elemArr[idx] = elemCodes[a];
                    if (seqIdArr) seqIdArr[idx] = seq;
                    if (resIdxArr) resIdxArr[idx] = ridx;
                }
                for (let b = 0; b < nBonds; b++) {
                    bondAArr![bondCursor] = base + bondLo[b];
                    bondBArr![bondCursor] = base + bondHi[b];
                    bondCursor++;
                }
                atomCursor = base + nAtoms;
            }
        } else {
            for (let copy = 0; copy < count; copy++) {
                const base = atomCursor;
                const resBase = nextResIdx;
                nextResIdx += resCountPerCopy;
                if (chainIdArr && chainIds) {
                    const cCode = chainIdSlot.get(chainIds[copy])!;
                    if (cCode !== 0) chainIdArr.fill(cCode, base, base + nAtoms);
                }
                for (let a = 0; a < nAtoms; a++) {
                    const idx = base + a;
                    if (atomNameArr) atomNameArr[idx] = atomCodes[a];
                    if (compIdArr) compIdArr[idx] = compCodes[a];
                    if (elemArr) elemArr[idx] = elemCodes[a];
                    if (seqIdArr) seqIdArr[idx] = resnrs[a];
                    if (resIdxArr) resIdxArr[idx] = resBase + localResOffset[a];
                }
                for (let b = 0; b < nBonds; b++) {
                    bondAArr![bondCursor] = base + bondLo[b];
                    bondBArr![bondCursor] = base + bondHi[b];
                    bondCursor++;
                }
                atomCursor = base + nAtoms;
            }
        }
    }

    const packed = packRawTopology({
        atomCount: totalAtoms,
        bondCount: totalBonds,
        bondsComplete: true,
        strings,
        scalars,
        columns,
    });
    return { data: packed, atomCount: totalAtoms };
}
