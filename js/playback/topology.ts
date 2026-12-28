// Binary columnar topology decoding into Mol* BasicData models and bonds.
import { Column, Table } from 'molstar/lib/mol-data/db';
import { sortedCantorPairing } from 'molstar/lib/mol-data/util/hash-functions';
import { mmCIF_Schema } from 'molstar/lib/mol-io/reader/cif/schema/mmcif';
import { IntAdjacencyGraph } from 'molstar/lib/mol-math/graph';
import { createModels } from 'molstar/lib/mol-model-formats/structure/basic/parser';
import { BasicSchema, createBasic } from 'molstar/lib/mol-model-formats/structure/basic/schema';
import { ComponentBuilder } from 'molstar/lib/mol-model-formats/structure/common/component';
import { EntityBuilder } from 'molstar/lib/mol-model-formats/structure/common/entity';
import { getChainId } from 'molstar/lib/mol-model-formats/structure/common/util';
import { IndexPairBonds } from 'molstar/lib/mol-model-formats/structure/property/bonds/index-pair';
import type { IndexPairsProps } from 'molstar/lib/mol-model-formats/structure/property/bonds/index-pair';
import { StructConn } from 'molstar/lib/mol-model-formats/structure/property/bonds/struct_conn';
import { guessElementSymbolString } from 'molstar/lib/mol-model-formats/structure/util';
import type { ModelFormat } from 'molstar/lib/mol-model-formats/format';
import type { ElementIndex, ResidueIndex } from 'molstar/lib/mol-model/structure';
import { Model } from 'molstar/lib/mol-model/structure/model/model';
import { getIntraBondOrderFromTable } from 'molstar/lib/mol-model/structure/model/properties/atomic/bonds';
import { isMetal } from 'molstar/lib/mol-model/structure/model/properties/atomic/types';
import { EntitySubtype } from 'molstar/lib/mol-model/structure/model/properties/common';
import {
    BondType,
    CommonProteinCaps,
    ElementSymbol,
    PolymerNames,
    getMoleculeType,
    isNucleic,
    isPolymer,
    isProtein,
} from 'molstar/lib/mol-model/structure/model/types';
import type { MoleculeType } from 'molstar/lib/mol-model/structure/model/types';
import { PluginStateObject as SO, PluginStateTransform } from 'molstar/lib/mol-plugin-state/objects';
import { Task } from 'molstar/lib/mol-task';
import type { RuntimeContext } from 'molstar/lib/mol-task';

import { AMTP_MAGIC, AMTP_VERSION, TOPOLOGY_FORMAT } from '../codec.ts';
import type { DtypeCode } from '../codec.ts';

export { TOPOLOGY_FORMAT };

const HEADER_BYTES = 12;
const AROMATIC_ORDER = 15;

const MOL_OTHER = getMoleculeType('non-polymer', 'LIG');
const MOL_WATER = getMoleculeType('non-polymer', 'HOH');
const MOL_ION = getMoleculeType('non-polymer', 'NA');
const MOL_PROTEIN = getMoleculeType('peptide linking', 'ALA');
const MOL_RNA = getMoleculeType('rna linking', 'A');
const MOL_DNA = getMoleculeType('dna linking', 'DA');

type NumericArray = Uint8Array | Uint16Array | Uint32Array | Int16Array | Int32Array | Float32Array;
type UintColumnArray = Uint8Array | Uint16Array | Uint32Array;
type IntColumnArray = Uint8Array | Uint16Array | Uint32Array | Int16Array | Int32Array;

interface ColumnSpec {
    dtype: DtypeCode;
    offset: number;
    byte_length: number;
}

interface TopologyHeader {
    atom_count: number;
    bond_count: number;
    bonds_complete?: boolean;
    strings: Record<string, string[] | undefined>;
    scalars?: Record<string, number | undefined>;
    columns: Record<string, ColumnSpec | undefined>;
}

interface StringColumnData {
    col: Column<string>;
    table: string[];
    codes: UintColumnArray | null;
    canon: Uint32Array | null;
}

interface IntColumnData {
    col: Column<number>;
    arr: IntColumnArray | null;
    scalar: number;
}

const UNSIGNED_INT_DTYPES: readonly DtypeCode[] = ['u1', 'u2', 'u4'];
const INT_DTYPES: readonly DtypeCode[] = ['u1', 'u2', 'u4', 'i2', 'i4'];
const FLOAT_DTYPES: readonly DtypeCode[] = ['f4'];

const AMBER_CHARMM_DNA_NAMES = new Set([
    'DA5', 'DA3', 'DT5', 'DT3', 'DG5', 'DG3', 'DC5', 'DC3',
    'DADE', 'DTHY', 'DGUA', 'DCYT', 'DI5', 'DI3', 'DU5', 'DU3',
]);

const AMBER_CHARMM_RNA_NAMES = new Set([
    'RA', 'RG', 'RC', 'RU', 'RA5', 'RA3', 'RG5', 'RG3', 'RC5', 'RC3', 'RU5', 'RU3',
    'ADE', 'GUA', 'CYT', 'URA', 'A5', 'A3', 'G5', 'G3', 'C5', 'C3', 'U5', 'U3',
    'RI', 'RI5', 'RI3',
]);

const KNOWN_COFACTOR_NAMES = new Set([
    'NEC', 'SAM', 'SAH', 'NAD', 'NAP', 'NDP', 'NAI', 'NHD', 'NDO', 'NAJ',
    'FAD', 'FMN', 'FDA', 'COA', 'ACO', 'CAA',
    'ANP', 'GNP', 'ACP', 'PCP', 'GCP', 'APC', 'GPC', 'AGS', 'GSP',
    'AMP', 'ADP', 'ATP', 'GMP', 'GDP', 'GTP',
    'UMP', 'UDP', 'UTP', 'CMP', 'CDP', 'CTP', 'TMP', 'TDP', 'TTP',
    'IMP', 'IDP', 'ITP', 'XMP', 'XDP', 'XTP',
    'DTP', 'DCT', 'DCP', 'DGT', 'DAT', 'DUP', 'DUT', 'DUD', 'DUM',
    'DAD', 'DGD', 'DCD', 'DTD', 'DMP',
    'UPG', 'MTA', 'ADN', 'URD', 'GUO', 'CYD', 'INO', 'THM',
    'G2P', 'A2P', 'C2P', 'U2P', 'C5P', 'PCG', '5GP', '3GP', '2GP',
    'G4P', 'G5P', 'PPGPP', 'AP4', 'AP5', 'GP4', 'UP4', 'CP4', 'APR', 'AR6',
    'C2E', 'CDG', 'C2G', 'NEA', 'AD9', '3AD', 'SFG',
]);

const EXTRA_WATER_NAMES = new Set([
    'TIP3P', 'TIP4P', 'TIP4PEW', 'TIP5', 'TIP5P', 'SPCE', 'OPC', 'OPC3', 'SWM4',
    'WAT', 'SOL',
]);

const EXTRA_ION_NAMES = new Set([
    'NA+', 'CL-', 'K+', 'CA2+', 'CA2', 'MG2+', 'ZN2+', 'CS+', 'LI+', 'LIT',
    'SOD', 'CLA', 'POT', 'CAL', 'CES',
]);

const PROTEIN_N_CAP_NAMES = new Set(['ACE', 'FOR', 'FMT']);
const PROTEIN_C_CAP_NAMES = new Set(['NH2', 'NME', 'NMA']);

/** Match Mol*'s `bonds/common.js` `MetalsSet` (including AL and TL omitted by `atomic/types.js`). */
export function isMetalElement(symbol: string): boolean {
    const sym = ElementSymbol(symbol);
    return isMetal(sym) || sym === 'AL' || sym === 'TL';
}

function sanitizeTopologyString(value: unknown, fallback: string): string {
    if (typeof value !== 'string') {
        throw new Error('Invalid non-string entry in topology string table.');
    }
    const cleaned = value.indexOf('\0') === -1 ? value : value.replace(/\0/g, '');
    return cleaned.length > 0 ? cleaned : fallback;
}

function decodeContainer(bytes: Uint8Array) {
    if (bytes.byteLength < HEADER_BYTES) {
        throw new Error('Invalid binary topology: truncated header.');
    }
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const magic = view.getUint32(0, true);
    const version = view.getUint32(4, true);
    if (magic !== AMTP_MAGIC || version !== AMTP_VERSION) {
        throw new Error(`Unsupported binary topology header (version ${version}).`);
    }
    const headerLength = view.getUint32(8, true);
    const bodyStart = HEADER_BYTES + headerLength;
    if (bodyStart > bytes.byteLength) {
        throw new Error('Invalid binary topology: truncated metadata.');
    }
    const headerText = new TextDecoder().decode(bytes.subarray(HEADER_BYTES, bodyStart));
    const parsed = JSON.parse(headerText) as unknown;
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
        throw new Error('Invalid binary topology header JSON.');
    }
    const header = parsed as TopologyHeader;
    if (
        !header.strings || typeof header.strings !== 'object' || Array.isArray(header.strings)
        || !header.columns || typeof header.columns !== 'object' || Array.isArray(header.columns)
        || !Number.isInteger(header.bond_count) || header.bond_count < 0
    ) {
        throw new Error('Invalid binary topology header structure.');
    }
    const rawBody = bytes.subarray(bodyStart);
    const aligned = rawBody.byteOffset % 4 === 0 ? rawBody : rawBody.slice();

    function readColumn(name: string, allowedDtypes?: readonly DtypeCode[]): NumericArray | null {
        const spec = header.columns[name];
        if (!spec) return null;
        const { dtype, offset, byte_length: byteLength } = spec;
        const stride = dtype === 'u1' ? 1 : (dtype === 'u2' || dtype === 'i2') ? 2 : (dtype === 'u4' || dtype === 'i4' || dtype === 'f4') ? 4 : 0;
        if (
            stride === 0
            || (allowedDtypes && !allowedDtypes.includes(dtype))
            || !Number.isInteger(offset)
            || !Number.isInteger(byteLength)
            || offset < 0
            || byteLength < 0
            || offset % stride !== 0
            || byteLength % stride !== 0
            || offset + byteLength > aligned.byteLength
        ) {
            throw new Error(`Invalid binary topology column '${name}'.`);
        }
        const start = aligned.byteOffset + offset;
        switch (dtype) {
            case 'u1': return new Uint8Array(aligned.buffer, start, byteLength);
            case 'u2': return new Uint16Array(aligned.buffer, start, byteLength / 2);
            case 'u4': return new Uint32Array(aligned.buffer, start, byteLength / 4);
            case 'i2': return new Int16Array(aligned.buffer, start, byteLength / 2);
            case 'i4': return new Int32Array(aligned.buffer, start, byteLength / 4);
            case 'f4': return new Float32Array(aligned.buffer, start, byteLength / 4);
        }
    }

    return { header, readColumn };
}

/**
 * Attach a minimal companion `StructConn` containing ONLY inter-residue Ion/Water/metal bonds
 * so Mol*'s `inter-compute.js` (`ignoreIon`/`ignoreWater` + `hasCommonStructConnRecord`) admits
 * them when `IndexPairBonds` is installed. Passing `entries: []` ensures `StructConn.isExhaustive`
 * stays false.
 */
export function attachIonWaterStructConn(
    model: Model,
    bondA: ArrayLike<number>,
    bondB: ArrayLike<number>,
    orders: ArrayLike<number>,
    flags: ArrayLike<number>,
    bondCount: number,
    isIdentitySource?: boolean,
) {
    if (bondCount <= 0) return;
    const atomCount = model.atomicHierarchy.atoms._rowCount;
    const identity = isIdentitySource ?? Column.isIdentity(model.atomicHierarchy.atomSourceIndex);
    const inv = identity ? null : Model.getInvertedAtomSourceIndex(model).invertedIndex;
    const residueIndex = model.atomicHierarchy.residueAtomSegments.index;
    const { moleculeType } = model.atomicHierarchy.derived.residue;
    const { type_symbol } = model.atomicHierarchy.atoms;
    const entries: StructConn.Entry[] = [];
    for (let i = 0; i < bondCount; i++) {
        const a = bondA[i];
        const b = bondB[i];
        if (a < 0 || a >= atomCount || b < 0 || b >= atomCount || a === b) continue;
        const atomIndexA = (inv ? inv[a] : a) as ElementIndex;
        const atomIndexB = (inv ? inv[b] : b) as ElementIndex;
        const resA = residueIndex[atomIndexA];
        const resB = residueIndex[atomIndexB];
        if (resA === resB) continue;
        const mtA = moleculeType[resA];
        const mtB = moleculeType[resB];
        const flg = flags[i];
        const isIonWaterOrMetal = mtA === MOL_ION
            || mtB === MOL_ION
            || mtA === MOL_WATER
            || mtB === MOL_WATER
            || (flg & BondType.Flag.MetallicCoordination) !== 0
            || isMetalElement(type_symbol.value(atomIndexA))
            || isMetalElement(type_symbol.value(atomIndexB));
        if (!isIonWaterOrMetal) continue;
        entries.push({
            rowIndex: entries.length,
            distance: 0,
            order: orders[i],
            flags: flg as BondType.Flag,
            partnerA: { residueIndex: resA, atomIndex: atomIndexA, symmetry: '1_555' },
            partnerB: { residueIndex: resB, atomIndex: atomIndexB, symmetry: '1_555' },
        });
    }
    if (entries.length > 0) {
        StructConn.Provider.set(model, {
            data: Table.ofPartialColumns(mmCIF_Schema.struct_conn, {}, entries.length),
            byAtomIndex: StructConn.getAtomIndexFromEntries(entries),
            residueCantorPairs: new Set(),
            entries: [],
        });
    }
}

function isExhaustiveTopologyBonds(
    model: Model,
    bondCount: number,
    bondA: ArrayLike<number>,
    bondB: ArrayLike<number>,
    invertedIndex: ArrayLike<number> | null,
): boolean {
    const { offsets: resOffsets, index: atomToRes } = model.atomicHierarchy.residueAtomSegments;
    const resCount = model.atomicHierarchy.residues._rowCount;
    const intraResBonds = new Uint16Array(resCount);
    const anyResBonds = new Uint8Array(resCount);
    if (invertedIndex) {
        for (let i = 0; i < bondCount; i++) {
            const a = bondA[i];
            const b = bondB[i];
            if (a === b) continue;
            const rA = atomToRes[invertedIndex[a]];
            const rB = atomToRes[invertedIndex[b]];
            anyResBonds[rA] = 1;
            anyResBonds[rB] = 1;
            if (rA === rB && intraResBonds[rA] < 65535) intraResBonds[rA]++;
        }
    } else {
        for (let i = 0; i < bondCount; i++) {
            const a = bondA[i];
            const b = bondB[i];
            if (a === b) continue;
            const rA = atomToRes[a];
            const rB = atomToRes[b];
            anyResBonds[rA] = 1;
            anyResBonds[rB] = 1;
            if (rA === rB && intraResBonds[rA] < 65535) intraResBonds[rA]++;
        }
    }

    const { moleculeType } = model.atomicHierarchy.derived.residue;
    let multiAtomRes = 0;
    let bondedMultiAtomRes = 0;
    let nonWaterMultiAtomRes = 0;
    let bondedNonWaterMultiAtomRes = 0;
    let singleAtomPolymerRes = 0;
    let bondedSingleAtomPolymerRes = 0;
    for (let r = 0; r < resCount; r++) {
        const size = resOffsets[r + 1] - resOffsets[r];
        const mt = moleculeType[r];
        if (size >= 2) {
            const isBonded = intraResBonds[r] >= Math.max(1, (size / 3) | 0);
            multiAtomRes++;
            if (isBonded) bondedMultiAtomRes++;
            if (mt !== MOL_WATER) {
                nonWaterMultiAtomRes++;
                if (isBonded) bondedNonWaterMultiAtomRes++;
            }
        } else if (size === 1 && isPolymer(mt)) {
            singleAtomPolymerRes++;
            if (anyResBonds[r]) bondedSingleAtomPolymerRes++;
        }
    }
    if (multiAtomRes > 0) {
        if (bondedMultiAtomRes / multiAtomRes < 0.9) return false;
        if (nonWaterMultiAtomRes > 0) {
            if (nonWaterMultiAtomRes <= 5 && bondedNonWaterMultiAtomRes < nonWaterMultiAtomRes) return false;
            if (bondedNonWaterMultiAtomRes / nonWaterMultiAtomRes < 0.9) return false;
        }
        if (singleAtomPolymerRes > 0 && bondedSingleAtomPolymerRes / singleAtomPolymerRes < 0.9) return false;
        return true;
    }
    return singleAtomPolymerRes > 0 && bondedSingleAtomPolymerRes / singleAtomPolymerRes >= 0.9;
}

function attachTopologyBonds(
    model: Model,
    atomCount: number,
    bondCount: number,
    bondsComplete: boolean | undefined,
    readColumn: (name: string, allowedDtypes?: readonly DtypeCode[]) => NumericArray | null,
    atomResOrdinal: Int32Array,
    atomNameCol: StringColumnData,
    compIdCol: StringColumnData,
    isMetalByElemCode: Uint8Array,
    isHydrogenByElemCode: Uint8Array,
    hasAnyMetal: boolean,
    elemCodes: UintColumnArray | null,
) {
    if (bondCount <= 0) return;
    const bondA = readColumn('bond_atom_a', UNSIGNED_INT_DTYPES) as UintColumnArray | null;
    const bondB = readColumn('bond_atom_b', UNSIGNED_INT_DTYPES) as UintColumnArray | null;
    if (!bondA || !bondB || bondA.length !== bondCount || bondB.length !== bondCount) {
        throw new Error('Invalid binary topology bond columns.');
    }
    const rawOrders = readColumn('bond_order', ['u1']) as Uint8Array | null;
    if (rawOrders && rawOrders.length !== bondCount) {
        throw new Error('Invalid binary topology bond order column.');
    }

    // Standard-residue intra-residue double-bond order restoration when `bond_order` is absent.
    const compTable = compIdCol.table;
    const compCodes = compIdCol.codes;
    const atomNameTable = atomNameCol.table;
    const atomNameCodes = atomNameCol.codes;
    const anLen = atomNameTable.length;
    let compHasStdOrders: Uint8Array | null = null;
    let anyStdComp = false;
    let stdOrderCache: Map<number, number> | null = null;
    if (!rawOrders) {
        compHasStdOrders = new Uint8Array(compTable.length);
        for (let i = 0; i < compTable.length; i++) {
            if (PolymerNames.has(compTable[i])) {
                compHasStdOrders[i] = 1;
                anyStdComp = true;
            }
        }
        if (anyStdComp) stdOrderCache = new Map();
    }

    const lookupStdIntraOrder = (a: number, b: number): number => {
        if (!anyStdComp || atomResOrdinal[a] !== atomResOrdinal[b]) return 1;
        if (elemCodes) {
            if ((isHydrogenByElemCode[elemCodes[a]] | isHydrogenByElemCode[elemCodes[b]]) !== 0) return 1;
        } else if (isHydrogenByElemCode[0] !== 0) {
            return 1;
        }
        const cc = compCodes ? compCodes[a] : 0;
        if (compHasStdOrders![cc] === 0) return 1;
        const anA = atomNameCodes ? atomNameCodes[a] : 0;
        const anB = atomNameCodes ? atomNameCodes[b] : 0;
        const lo = anA < anB ? anA : anB;
        const hi = anA < anB ? anB : anA;
        const key = (cc * anLen + lo) * anLen + hi;
        let ord = stdOrderCache!.get(key);
        if (ord === undefined) {
            const raw = getIntraBondOrderFromTable(compTable[cc], atomNameTable[lo], atomNameTable[hi]);
            ord = raw > 0 ? raw : 1;
            stdOrderCache!.set(key, ord);
        }
        return ord;
    };

    const isIdentitySource = Column.isIdentity(model.atomicHierarchy.atomSourceIndex);
    let invertedIndex: ArrayLike<number> | null = null;
    const getInvertedIndex = () => {
        if (invertedIndex === null && !isIdentitySource) {
            invertedIndex = Model.getInvertedAtomSourceIndex(model).invertedIndex;
        }
        return invertedIndex;
    };

    const covFlag = BondType.Flag.Covalent;
    const metFlag = BondType.Flag.MetallicCoordination;
    const aroFlag = BondType.Flag.Aromatic;
    const constMetal = hasAnyMetal && !elemCodes && isMetalByElemCode[0] === 1;

    const buildIndexPairGraph = () => {
        const offsets = new Int32Array(atomCount + 1);
        let validBondCount = 0;
        for (let i = 0; i < bondCount; i++) {
            const a = bondA[i];
            const b = bondB[i];
            if (a >= atomCount || b >= atomCount) {
                throw new Error('Binary topology bond index out of range.');
            }
            if (a === b) continue;
            offsets[a + 1]++;
            offsets[b + 1]++;
            validBondCount++;
        }
        if (validBondCount === 0) return;
        for (let i = 1; i <= atomCount; i++) offsets[i] += offsets[i - 1];
        const slotCount = offsets[atomCount];
        const cursor = offsets.subarray(0, atomCount).slice();
        const edgeA = new Int32Array(slotCount);
        const edgeB = new Int32Array(slotCount);
        const negOne = new Int8Array(slotCount);
        negOne.fill(-1);

        const orderProp = new Int8Array(slotCount);
        const flagProp = new Uint16Array(slotCount);

        const residueIndex = model.atomicHierarchy.residueAtomSegments.index;
        const { moleculeType } = model.atomicHierarchy.derived.residue;
        const inv = getInvertedIndex();
        const ionWaterEntries: StructConn.Entry[] = [];

        if (!hasAnyMetal && !rawOrders && !anyStdComp) {
            for (let i = 0; i < bondCount; i++) {
                const a = bondA[i];
                const b = bondB[i];
                if (a === b) continue;
                const oa = cursor[a]++;
                const ob = cursor[b]++;
                edgeA[oa] = a;
                edgeB[oa] = b;
                edgeA[ob] = b;
                edgeB[ob] = a;
                if (atomResOrdinal[a] !== atomResOrdinal[b]) {
                    const aiA = (inv ? inv[a] : a) as ElementIndex;
                    const aiB = (inv ? inv[b] : b) as ElementIndex;
                    const rA = residueIndex[aiA];
                    const rB = residueIndex[aiB];
                    const mtA = moleculeType[rA];
                    const mtB = moleculeType[rB];
                    if (
                        mtA === MOL_ION || mtB === MOL_ION
                        || mtA === MOL_WATER || mtB === MOL_WATER
                    ) {
                        ionWaterEntries.push({
                            rowIndex: ionWaterEntries.length,
                            distance: 0,
                            order: 1,
                            flags: covFlag,
                            partnerA: { residueIndex: rA, atomIndex: aiA, symmetry: '1_555' },
                            partnerB: { residueIndex: rB, atomIndex: aiB, symmetry: '1_555' },
                        });
                    }
                }
            }
            orderProp.fill(1);
            flagProp.fill(covFlag);
        } else {
            for (let i = 0; i < bondCount; i++) {
                const a = bondA[i];
                const b = bondB[i];
                if (a === b) continue;
                const oa = cursor[a]++;
                const ob = cursor[b]++;
                edgeA[oa] = a;
                edgeB[oa] = b;
                edgeA[ob] = b;
                edgeB[ob] = a;
                const isMet = hasAnyMetal && (
                    constMetal || (elemCodes !== null && (isMetalByElemCode[elemCodes[a]] | isMetalByElemCode[elemCodes[b]]) !== 0)
                );
                let flag: number = isMet ? metFlag : covFlag;
                let ord: number;
                if (rawOrders) {
                    const enc = rawOrders[i];
                    if (enc === AROMATIC_ORDER) {
                        ord = 1;
                        flag |= aroFlag;
                    } else {
                        ord = enc >= 1 && enc <= 4 ? enc : 1;
                    }
                } else {
                    ord = lookupStdIntraOrder(a, b);
                }
                orderProp[oa] = ord;
                orderProp[ob] = ord;
                flagProp[oa] = flag;
                flagProp[ob] = flag;

                if (atomResOrdinal[a] !== atomResOrdinal[b]) {
                    const aiA = (inv ? inv[a] : a) as ElementIndex;
                    const aiB = (inv ? inv[b] : b) as ElementIndex;
                    const rA = residueIndex[aiA];
                    const rB = residueIndex[aiB];
                    const mtA = moleculeType[rA];
                    const mtB = moleculeType[rB];
                    if (
                        isMet
                        || mtA === MOL_ION || mtB === MOL_ION
                        || mtA === MOL_WATER || mtB === MOL_WATER
                    ) {
                        ionWaterEntries.push({
                            rowIndex: ionWaterEntries.length,
                            distance: 0,
                            order: ord,
                            flags: flag as BondType.Flag,
                            partnerA: { residueIndex: rA, atomIndex: aiA, symmetry: '1_555' },
                            partnerB: { residueIndex: rB, atomIndex: aiB, symmetry: '1_555' },
                        });
                    }
                }
            }
        }

        const graph = IntAdjacencyGraph.create<ElementIndex, IndexPairsProps, undefined>(
            offsets,
            edgeA as unknown as ArrayLike<ElementIndex>,
            edgeB as unknown as ArrayLike<ElementIndex>,
            validBondCount,
            {
                key: negOne,
                operatorA: negOne,
                operatorB: negOne,
                order: orderProp,
                distance: negOne,
                flag: flagProp as unknown as ArrayLike<BondType.Flag>,
            },
        );
        IndexPairBonds.Provider.set(model, {
            bonds: graph,
            maxDistance: Infinity,
            cacheable: true,
            hasOperators: false,
            bySameOperator: new Map(),
        });
        if (ionWaterEntries.length > 0) {
            StructConn.Provider.set(model, {
                data: Table.ofPartialColumns(mmCIF_Schema.struct_conn, {}, ionWaterEntries.length),
                byAtomIndex: StructConn.getAtomIndexFromEntries(ionWaterEntries),
                residueCantorPairs: new Set(),
                entries: [],
            });
        }
    };

    if (bondsComplete === true) {
        buildIndexPairGraph();
        return;
    }

    for (let i = 0; i < bondCount; i++) {
        if (bondA[i] >= atomCount || bondB[i] >= atomCount) {
            throw new Error('Binary topology bond index out of range.');
        }
    }

    const inv = getInvertedIndex();
    if (bondsComplete !== false && isExhaustiveTopologyBonds(model, bondCount, bondA, bondB, inv)) {
        buildIndexPairGraph();
        return;
    }

    const residueIndex = model.atomicHierarchy.residueAtomSegments.index;
    const entries: StructConn.Entry[] = [];
    const residueCantorPairs = new Set<number>();
    for (let i = 0; i < bondCount; i++) {
        const a = bondA[i];
        const b = bondB[i];
        if (a === b) continue;
        const atomIndexA = (inv ? inv[a] : a) as ElementIndex;
        const atomIndexB = (inv ? inv[b] : b) as ElementIndex;
        const resA = residueIndex[atomIndexA];
        const resB = residueIndex[atomIndexB];
        if (resA !== resB) {
            residueCantorPairs.add(sortedCantorPairing(resA, resB));
        }
        const isMet = hasAnyMetal && (
            constMetal || (elemCodes !== null && (isMetalByElemCode[elemCodes[a]] | isMetalByElemCode[elemCodes[b]]) !== 0)
        );
        let flag: number = isMet ? metFlag : covFlag;
        let ord: number;
        if (rawOrders) {
            const enc = rawOrders[i];
            if (enc === AROMATIC_ORDER) {
                ord = 1;
                flag |= aroFlag;
            } else {
                ord = enc >= 1 && enc <= 4 ? enc : 1;
            }
        } else {
            ord = lookupStdIntraOrder(a, b);
        }
        entries.push({
            rowIndex: entries.length,
            distance: 0,
            order: ord,
            flags: flag as BondType.Flag,
            partnerA: { residueIndex: resA, atomIndex: atomIndexA, symmetry: '1_555' },
            partnerB: { residueIndex: resB, atomIndex: atomIndexB, symmetry: '1_555' },
        });
    }
    if (entries.length > 0) {
        StructConn.Provider.set(model, {
            data: Table.ofPartialColumns(mmCIF_Schema.struct_conn, {}, entries.length),
            byAtomIndex: StructConn.getAtomIndexFromEntries(entries),
            residueCantorPairs,
            entries: [],
        });
    }
}

interface ResidueSegmentation {
    atomResOrdinal: Int32Array;
    resFirstAtom: Int32Array;
    hasNonContiguousResidues: boolean;
    hasMicroHet: boolean;
    groupedAtoms: Int32Array | null;
    groupedResOrd: Int32Array | null;
    resGroupOffsets: Int32Array | null;
    label_atom_id: Column<string>;
}

/** Group atoms into residues, merge microheterogeneous altLoc blocks, and disambiguate duplicate atom IDs. */
function segmentResidues(
    atomCount: number,
    hasExplicitResIndex: boolean,
    atomNameCol: StringColumnData,
    compIdCol: StringColumnData,
    chainCol: StringColumnData,
    resIdxCol: IntColumnData,
    seqCol: IntColumnData,
    insCol: StringColumnData,
    altCol: StringColumnData,
): ResidueSegmentation {
    const atomResOrdinal = new Int32Array(atomCount);
    let resCap = Math.min(atomCount, 16384);
    let resFirstAtomBuf = new Int32Array(resCap);
    let resCount = 0;

    const pushResFirst = (i: number) => {
        if (resCount === resCap) {
            resCap *= 2;
            const next = new Int32Array(resCap);
            next.set(resFirstAtomBuf);
            resFirstAtomBuf = next;
        }
        resFirstAtomBuf[resCount] = i;
        return resCount++;
    };

    const chainCodes = chainCol.codes;
    const chainCanon = chainCol.canon;
    const chainTable = chainCol.table;
    const resIdxArr = resIdxCol.arr;
    const resIdxScalar = resIdxCol.scalar;
    const seqIdArr = seqCol.arr;
    const seqIdScalar = seqCol.scalar;
    const insCodes = insCol.codes;
    const insCanon = insCol.canon;
    const insTable = insCol.table;
    const compCodes = compIdCol.codes;
    const compCanon = compIdCol.canon;
    const atomNameCodes = atomNameCol.codes;
    const atomNameCanon = atomNameCol.canon;
    const atomNameTable = atomNameCol.table;
    const altCodes = altCol.codes;
    const altCanon = altCol.canon;
    const altTable = altCol.table;

    const altIsEmpty = new Uint8Array(altTable.length);
    let allAltEmpty = true;
    for (let i = 0; i < altTable.length; i++) {
        if (altTable[i] === '') altIsEmpty[i] = 1;
        else allAltEmpty = false;
    }

    const maxResIdxByChain = hasExplicitResIndex ? new Float64Array(chainTable.length).fill(-Infinity) : null;
    const atomNameSeenGen = new Int32Array(atomNameTable.length);
    let resGen = 0;
    let currR = -1;
    let prevResIdx = -1;
    let prevChainCode = -1;
    let prevSeqId = 0;
    let prevInsCode = -1;
    let prevCompCode = -1;
    let resumeAt = 0;

    // Monomorphic fast path for common MD/PDB/AMTP topologies (explicit residue_index, no alt_id, no ins_code).
    if (
        hasExplicitResIndex
        && allAltEmpty
        && !insCodes
        && !chainCanon
        && !atomNameCanon
        && resIdxArr
        && seqIdArr
        && atomNameCodes
    ) {
        if (chainCodes) {
            for (let i = 0; i < atomCount; i++) {
                const resIdx = resIdxArr[i];
                const ch = chainCodes[i];
                const sq = seqIdArr[i];
                if (i === 0 || resIdx !== prevResIdx || ch !== prevChainCode || sq !== prevSeqId) {
                    if (resIdx > maxResIdxByChain![ch]) {
                        maxResIdxByChain![ch] = resIdx;
                        currR = pushResFirst(i);
                        resGen++;
                        prevResIdx = resIdx;
                        prevChainCode = ch;
                        prevSeqId = sq;
                    } else {
                        resumeAt = i;
                        break;
                    }
                }
                atomResOrdinal[i] = currR;
                const an = atomNameCodes[i];
                if (atomNameSeenGen[an] !== resGen) {
                    atomNameSeenGen[an] = resGen;
                } else {
                    resumeAt = i;
                    break;
                }
                resumeAt = i + 1;
            }
        } else {
            let maxRes = -Infinity;
            prevChainCode = 0;
            for (let i = 0; i < atomCount; i++) {
                const resIdx = resIdxArr[i];
                const sq = seqIdArr[i];
                if (i === 0 || resIdx !== prevResIdx || sq !== prevSeqId) {
                    if (resIdx > maxRes) {
                        maxRes = resIdx;
                        currR = pushResFirst(i);
                        resGen++;
                        prevResIdx = resIdx;
                        prevSeqId = sq;
                    } else {
                        maxResIdxByChain![0] = maxRes;
                        resumeAt = i;
                        break;
                    }
                }
                atomResOrdinal[i] = currR;
                const an = atomNameCodes[i];
                if (atomNameSeenGen[an] !== resGen) {
                    atomNameSeenGen[an] = resGen;
                } else {
                    maxResIdxByChain![0] = maxRes;
                    resumeAt = i;
                    break;
                }
                resumeAt = i + 1;
            }
            if (resumeAt === atomCount) maxResIdxByChain![0] = maxRes;
        }
        if (resumeAt === atomCount) {
            return {
                atomResOrdinal,
                resFirstAtom: resFirstAtomBuf.subarray(0, resCount),
                hasNonContiguousResidues: false,
                hasMicroHet: false,
                groupedAtoms: null,
                groupedResOrd: null,
                resGroupOffsets: null,
                label_atom_id: atomNameCol.col,
            };
        }
    }

    const getChainCode = chainCodes ? (chainCanon ? (i: number) => chainCanon[chainCodes[i]] : (i: number) => chainCodes[i]) : () => 0;
    const getInsCode = insCodes ? (insCanon ? (i: number) => insCanon[insCodes[i]] : (i: number) => insCodes[i]) : () => 0;
    const getCompCode = compCodes ? (compCanon ? (i: number) => compCanon[compCodes[i]] : (i: number) => compCodes[i]) : () => 0;
    const getAtomNameCode = atomNameCodes ? (atomNameCanon ? (i: number) => atomNameCanon[atomNameCodes[i]] : (i: number) => atomNameCodes[i]) : () => 0;
    const getAltCode = altCodes ? (altCanon ? (i: number) => altCanon[altCodes[i]] : (i: number) => altCodes[i]) : () => 0;

    let hasNonContiguousResidues = false;
    let hasMicroHet = false;
    let duplicateAtomIds: string[] | null = null;
    let resByDenseIdx: Int32Array | null = null;
    let seenExplicitRes: Map<string, number> | null = null;
    let currResHasDup = false;
    let singleResAtomCounts: Map<string, number> | null = null;

    const initDenseOrMapLookup = () => {
        resByDenseIdx = new Int32Array(atomCount).fill(-1);
        for (let r = 0; r < resCount; r++) {
            const firstI = resFirstAtomBuf[r];
            const ri = resIdxArr ? resIdxArr[firstI] : resIdxScalar;
            if (ri >= 0 && ri < atomCount && resByDenseIdx[ri] === -1) {
                resByDenseIdx[ri] = r;
            } else {
                if (!seenExplicitRes) seenExplicitRes = new Map();
                const ch = chainTable[getChainCode(firstI)];
                const sq = seqIdArr ? seqIdArr[firstI] : seqIdScalar;
                const ic = insTable[getInsCode(firstI)];
                seenExplicitRes.set(`${ch}\0${ri}\0${sq}\0${ic}`, r);
            }
        }
    };

    const lookupOrRegisterExplicitRes = (i: number, chainCode: number, resIdx: number, seqId: number, insCode: number): number => {
        if (!resByDenseIdx) initDenseOrMapLookup();
        if (resIdx >= 0 && resIdx < atomCount) {
            const candR = resByDenseIdx![resIdx];
            if (candR === -1) {
                const newR = pushResFirst(i);
                resByDenseIdx![resIdx] = newR;
                return -1;
            }
            const firstI = resFirstAtomBuf[candR];
            if (
                getChainCode(firstI) === chainCode
                && (seqIdArr ? seqIdArr[firstI] : seqIdScalar) === seqId
                && getInsCode(firstI) === insCode
            ) {
                return candR;
            }
        }
        if (!seenExplicitRes) seenExplicitRes = new Map();
        const key = `${chainTable[chainCode]}\0${resIdx}\0${seqId}\0${insTable[insCode]}`;
        const existing = seenExplicitRes.get(key);
        if (existing !== undefined) return existing;
        const newR = pushResFirst(i);
        seenExplicitRes.set(key, newR);
        return -1;
    };

    if (resumeAt > 0) prevInsCode = 0;

    for (let i = resumeAt; i < atomCount; i++) {
        const chainCode = getChainCode(i);
        const resIdx = resIdxArr ? resIdxArr[i] : resIdxScalar;
        const seqId = seqIdArr ? seqIdArr[i] : seqIdScalar;
        const insCode = getInsCode(i);
        const compCode = hasExplicitResIndex ? 0 : getCompCode(i);

        if (
            i === 0
            || resIdx !== prevResIdx
            || chainCode !== prevChainCode
            || seqId !== prevSeqId
            || insCode !== prevInsCode
            || (!hasExplicitResIndex && compCode !== prevCompCode)
        ) {
            let mergedMicroHet = false;
            if (
                !allAltEmpty
                && i > 0
                && !hasNonContiguousResidues
                && chainCode === prevChainCode
                && seqId === prevSeqId
                && insCode === prevInsCode
            ) {
                const prevStart = resFirstAtomBuf[currR];
                const prevNonEmptyAlts = new Set<number>();
                for (let j = prevStart; j < i; j++) {
                    const ac = getAltCode(j);
                    if (altIsEmpty[ac] === 0) prevNonEmptyAlts.add(ac);
                }
                if (prevNonEmptyAlts.size > 0) {
                    let allDisjointNonEmpty = true;
                    let blockEnd = i;
                    while (
                        blockEnd < atomCount
                        && (resIdxArr ? resIdxArr[blockEnd] : resIdxScalar) === resIdx
                        && getChainCode(blockEnd) === chainCode
                        && (seqIdArr ? seqIdArr[blockEnd] : seqIdScalar) === seqId
                        && getInsCode(blockEnd) === insCode
                        && (hasExplicitResIndex || getCompCode(blockEnd) === compCode)
                    ) {
                        const ac = getAltCode(blockEnd);
                        if (altIsEmpty[ac] === 1 || prevNonEmptyAlts.has(ac)) {
                            allDisjointNonEmpty = false;
                            break;
                        }
                        blockEnd++;
                    }
                    if (allDisjointNonEmpty && blockEnd > i) {
                        mergedMicroHet = true;
                        hasMicroHet = true;
                        if (hasExplicitResIndex && maxResIdxByChain && resIdx > maxResIdxByChain[chainCode]) {
                            maxResIdxByChain[chainCode] = resIdx;
                        }
                    }
                }
            }

            if (!mergedMicroHet) {
                if (hasExplicitResIndex) {
                    if (!resByDenseIdx && resIdx > maxResIdxByChain![chainCode]) {
                        maxResIdxByChain![chainCode] = resIdx;
                        currR = pushResFirst(i);
                        resGen++;
                        currResHasDup = false;
                    } else {
                        const existingR = lookupOrRegisterExplicitRes(i, chainCode, resIdx, seqId, insCode);
                        if (existingR >= 0) {
                            hasNonContiguousResidues = true;
                            currR = existingR;
                        } else {
                            currR = resCount - 1;
                            resGen++;
                            currResHasDup = false;
                        }
                    }
                } else {
                    currR = pushResFirst(i);
                    resGen++;
                    currResHasDup = false;
                }
            }
            prevResIdx = resIdx;
            prevChainCode = chainCode;
            prevSeqId = seqId;
            prevInsCode = insCode;
            prevCompCode = compCode;
        }
        atomResOrdinal[i] = currR;

        if (!hasNonContiguousResidues) {
            const isEmptyAlt = allAltEmpty || altIsEmpty[altCodes ? altCodes[i] : 0] === 1;
            const anCode = getAtomNameCode(i);
            if (isEmptyAlt) {
                if (!currResHasDup) {
                    if (atomNameSeenGen[anCode] !== resGen) {
                        atomNameSeenGen[anCode] = resGen;
                        if (duplicateAtomIds) duplicateAtomIds[i] = atomNameTable[anCode];
                    } else {
                        currResHasDup = true;
                        if (!singleResAtomCounts) singleResAtomCounts = new Map();
                        else singleResAtomCounts.clear();
                        const rStart = resFirstAtomBuf[currR];
                        for (let j = rStart; j < i; j++) {
                            if (allAltEmpty || altIsEmpty[altCodes ? altCodes[j] : 0] === 1) {
                                const nm = duplicateAtomIds ? duplicateAtomIds[j] : atomNameTable[getAtomNameCode(j)];
                                singleResAtomCounts.set(nm, singleResAtomCounts.get(nm) ?? 0);
                            }
                        }
                        if (!duplicateAtomIds) {
                            duplicateAtomIds = new Array<string>(atomCount);
                            for (let j = 0; j < i; j++) duplicateAtomIds[j] = atomNameTable[getAtomNameCode(j)];
                        }
                        const atomName = atomNameTable[anCode];
                        let nextCount = (singleResAtomCounts.get(atomName) ?? 0) + 1;
                        let candidate = `${atomName}_${nextCount}`;
                        while (singleResAtomCounts.has(candidate)) {
                            nextCount++;
                            candidate = `${atomName}_${nextCount}`;
                        }
                        singleResAtomCounts.set(atomName, nextCount);
                        singleResAtomCounts.set(candidate, 0);
                        duplicateAtomIds[i] = candidate;
                    }
                } else {
                    let atomName = atomNameTable[anCode];
                    if (singleResAtomCounts!.has(atomName)) {
                        let nextCount = singleResAtomCounts!.get(atomName)! + 1;
                        let candidate = `${atomName}_${nextCount}`;
                        while (singleResAtomCounts!.has(candidate)) {
                            nextCount++;
                            candidate = `${atomName}_${nextCount}`;
                        }
                        singleResAtomCounts!.set(atomName, nextCount);
                        singleResAtomCounts!.set(candidate, 0);
                        atomName = candidate;
                    } else {
                        singleResAtomCounts!.set(atomName, 0);
                    }
                    duplicateAtomIds![i] = atomName;
                }
            } else if (duplicateAtomIds) {
                duplicateAtomIds[i] = atomNameTable[anCode];
            }
        }
    }

    let groupedAtoms: Int32Array | null = null;
    let groupedResOrd: Int32Array | null = null;
    let resGroupOffsets: Int32Array | null = null;
    if (hasNonContiguousResidues) {
        const resAtomCounts = new Int32Array(resCount);
        for (let i = 0; i < atomCount; i++) resAtomCounts[atomResOrdinal[i]]++;
        resGroupOffsets = new Int32Array(resCount + 1);
        for (let r = 0; r < resCount; r++) resGroupOffsets[r + 1] = resGroupOffsets[r] + resAtomCounts[r];
        const writeCursor = resGroupOffsets.subarray(0, resCount).slice();
        groupedAtoms = new Int32Array(atomCount);
        groupedResOrd = new Int32Array(atomCount);
        for (let i = 0; i < atomCount; i++) {
            const r = atomResOrdinal[i];
            const pos = writeCursor[r]++;
            groupedAtoms[pos] = i;
            groupedResOrd[pos] = r;
        }
        duplicateAtomIds = null;
        atomNameSeenGen.fill(0);
        for (let r = 0; r < resCount; r++) {
            const gStart = resGroupOffsets[r];
            const gEnd = resGroupOffsets[r + 1];
            const gen = r + 1;
            let rHasDup = false;
            for (let g = gStart; g < gEnd; g++) {
                const srcI = groupedAtoms[g];
                if (!(allAltEmpty || altIsEmpty[altCodes ? altCodes[srcI] : 0] === 1)) continue;
                const anCode = getAtomNameCode(srcI);
                if (!rHasDup) {
                    if (atomNameSeenGen[anCode] !== gen) {
                        atomNameSeenGen[anCode] = gen;
                    } else {
                        rHasDup = true;
                        if (!singleResAtomCounts) singleResAtomCounts = new Map();
                        else singleResAtomCounts.clear();
                        for (let pg = gStart; pg < g; pg++) {
                            const pi = groupedAtoms[pg];
                            if (allAltEmpty || altIsEmpty[altCodes ? altCodes[pi] : 0] === 1) {
                                const nm = atomNameTable[getAtomNameCode(pi)];
                                singleResAtomCounts.set(nm, singleResAtomCounts.get(nm) ?? 0);
                            }
                        }
                        if (!duplicateAtomIds) {
                            duplicateAtomIds = new Array<string>(atomCount);
                            for (let j = 0; j < atomCount; j++) duplicateAtomIds[j] = atomNameTable[getAtomNameCode(j)];
                        }
                        const atomName = atomNameTable[anCode];
                        let nextCount = (singleResAtomCounts.get(atomName) ?? 0) + 1;
                        let candidate = `${atomName}_${nextCount}`;
                        while (singleResAtomCounts.has(candidate)) {
                            nextCount++;
                            candidate = `${atomName}_${nextCount}`;
                        }
                        singleResAtomCounts.set(atomName, nextCount);
                        singleResAtomCounts.set(candidate, 0);
                        duplicateAtomIds[srcI] = candidate;
                    }
                } else {
                    const atomName = atomNameTable[anCode];
                    if (singleResAtomCounts!.has(atomName)) {
                        let nextCount = singleResAtomCounts!.get(atomName)! + 1;
                        let candidate = `${atomName}_${nextCount}`;
                        while (singleResAtomCounts!.has(candidate)) {
                            nextCount++;
                            candidate = `${atomName}_${nextCount}`;
                        }
                        singleResAtomCounts!.set(atomName, nextCount);
                        singleResAtomCounts!.set(candidate, 0);
                        duplicateAtomIds![srcI] = candidate;
                    } else {
                        singleResAtomCounts!.set(atomName, 0);
                    }
                }
            }
        }
    }

    return {
        atomResOrdinal,
        resFirstAtom: resFirstAtomBuf.subarray(0, resCount),
        hasNonContiguousResidues,
        hasMicroHet,
        groupedAtoms,
        groupedResOrd,
        resGroupOffsets,
        label_atom_id: duplicateAtomIds ? Column.ofStringArray(duplicateAtomIds) : atomNameCol.col,
    };
}

/** Infer per-residue MoleculeTypes and build the chemical component table with FF/DNA/cofactor/cap accuracy fixes. */
function inferResidueComponents(
    atomCount: number,
    segmentation: ResidueSegmentation,
    atomNameCol: StringColumnData,
    compIdCol: StringColumnData,
    chainCol: StringColumnData,
    seqCol: IntColumnData,
    insCol: StringColumnData,
    recCol: StringColumnData,
    typeSymbol: Column<string>,
    bondCount: number,
    readColumn: (name: string, allowedDtypes?: readonly DtypeCode[]) => NumericArray | null,
) {
    const {
        atomResOrdinal,
        resFirstAtom,
        hasNonContiguousResidues,
        hasMicroHet,
        groupedAtoms,
        groupedResOrd,
        resGroupOffsets,
    } = segmentation;
    const resCount = resFirstAtom.length;
    let componentBuilder: ComponentBuilder;
    let compStartAtRes: ArrayLike<number>;
    if (!hasNonContiguousResidues) {
        componentBuilder = new ComponentBuilder(Column.ofIntArray(atomResOrdinal), atomNameCol.col);
        compStartAtRes = resFirstAtom;
    } else {
        const anTbl = atomNameCol.table;
        const anCodes = atomNameCol.codes;
        componentBuilder = new ComponentBuilder(
            Column.ofIntArray(groupedResOrd!),
            Column.ofLambda({
                value: row => anTbl[anCodes ? anCodes[groupedAtoms![row]] : 0],
                rowCount: atomCount,
                schema: Column.Schema.str,
                areValuesEqual: (a, b) => atomNameCol.col.areValuesEqual(groupedAtoms![a], groupedAtoms![b]),
            }),
        );
        compStartAtRes = resGroupOffsets!;
    }

    const resAtomCount = (r: number): number => {
        if (!hasNonContiguousResidues) {
            return (r + 1 < resCount ? resFirstAtom[r + 1] : atomCount) - resFirstAtom[r];
        }
        return resGroupOffsets![r + 1] - resGroupOffsets![r];
    };

    const anTable = atomNameCol.table;
    const anCodes = atomNameCol.codes;
    const hasDeoxyriboseBackbone = (r: number): boolean => {
        let hasC4 = false;
        let hasC3 = false;
        let hasO3 = false;
        let hasC1 = false;
        if (!hasNonContiguousResidues) {
            const start = resFirstAtom[r];
            const end = r + 1 < resCount ? resFirstAtom[r + 1] : atomCount;
            for (let i = start; i < end; i++) {
                const nm = anTable[anCodes ? anCodes[i] : 0];
                if (nm === "O2'" || nm === 'O2*' || nm === "F2'" || nm === 'F2*') return false;
                if (nm === "C4'" || nm === 'C4*') hasC4 = true;
                else if (nm === "C3'" || nm === 'C3*') hasC3 = true;
                else if (nm === "O3'" || nm === 'O3*') hasO3 = true;
                else if (nm === "C1'" || nm === 'C1*') hasC1 = true;
            }
        } else {
            const gStart = resGroupOffsets![r];
            const gEnd = resGroupOffsets![r + 1];
            for (let g = gStart; g < gEnd; g++) {
                const i = groupedAtoms![g];
                const nm = anTable[anCodes ? anCodes[i] : 0];
                if (nm === "O2'" || nm === 'O2*' || nm === "F2'" || nm === 'F2*') return false;
                if (nm === "C4'" || nm === 'C4*') hasC4 = true;
                else if (nm === "C3'" || nm === 'C3*') hasC3 = true;
                else if (nm === "O3'" || nm === 'O3*') hasO3 = true;
                else if (nm === "C1'" || nm === 'C1*') hasC1 = true;
            }
        }
        return hasC4 && hasC3 && hasO3 && hasC1;
    };

    const hasDeoxyNucleicBackbone = (r: number): boolean => {
        let hasP = false;
        let hasC4 = false;
        let hasC3 = false;
        let hasO3 = false;
        let hasC1 = false;
        let count = 0;
        if (!hasNonContiguousResidues) {
            const start = resFirstAtom[r];
            const end = r + 1 < resCount ? resFirstAtom[r + 1] : atomCount;
            count = end - start;
            for (let i = start; i < end; i++) {
                const nm = anTable[anCodes ? anCodes[i] : 0];
                if (nm === "O2'" || nm === 'O2*' || nm === "F2'" || nm === 'F2*') return false;
                if (nm === 'P') hasP = true;
                else if (nm === "C4'" || nm === 'C4*') hasC4 = true;
                else if (nm === "C3'" || nm === 'C3*') hasC3 = true;
                else if (nm === "O3'" || nm === 'O3*') hasO3 = true;
                else if (nm === "C1'" || nm === 'C1*') hasC1 = true;
            }
        } else {
            const gStart = resGroupOffsets![r];
            const gEnd = resGroupOffsets![r + 1];
            count = gEnd - gStart;
            for (let g = gStart; g < gEnd; g++) {
                const i = groupedAtoms![g];
                const nm = anTable[anCodes ? anCodes[i] : 0];
                if (nm === "O2'" || nm === 'O2*' || nm === "F2'" || nm === 'F2*') return false;
                if (nm === 'P') hasP = true;
                else if (nm === "C4'" || nm === 'C4*') hasC4 = true;
                else if (nm === "C3'" || nm === 'C3*') hasC3 = true;
                else if (nm === "O3'" || nm === 'O3*') hasO3 = true;
                else if (nm === "C1'" || nm === 'C1*') hasC1 = true;
            }
        }
        if (hasC4 && hasC3 && hasO3 && hasC1) return true;
        const backboneHits = (hasP ? 1 : 0) + (hasC4 ? 1 : 0) + (hasO3 ? 1 : 0);
        return backboneHits >= 2 || (count === 1 && backboneHits === 1);
    };

    const hasAnyNucleicBackboneAtom = (r: number): boolean => {
        if (!hasNonContiguousResidues) {
            const start = resFirstAtom[r];
            const end = r + 1 < resCount ? resFirstAtom[r + 1] : atomCount;
            for (let i = start; i < end; i++) {
                const nm = anTable[anCodes ? anCodes[i] : 0];
                if (
                    nm === 'P'
                    || nm === "C4'" || nm === 'C4*'
                    || nm === "O3'" || nm === 'O3*'
                    || nm === "C3'" || nm === 'C3*'
                    || nm === "O5'" || nm === 'O5*'
                ) return true;
            }
        } else {
            const gStart = resGroupOffsets![r];
            const gEnd = resGroupOffsets![r + 1];
            for (let g = gStart; g < gEnd; g++) {
                const nm = anTable[anCodes ? anCodes[groupedAtoms![g]] : 0];
                if (
                    nm === 'P'
                    || nm === "C4'" || nm === 'C4*'
                    || nm === "O3'" || nm === 'O3*'
                    || nm === "C3'" || nm === 'C3*'
                    || nm === "O5'" || nm === 'O5*'
                ) return true;
            }
        }
        return false;
    };

    const isFreeFormateIon = (r: number): boolean => {
        let hasO1 = false;
        let hasO2 = false;
        let oxygenCount = 0;
        if (!hasNonContiguousResidues) {
            const start = resFirstAtom[r];
            const end = r + 1 < resCount ? resFirstAtom[r + 1] : atomCount;
            for (let i = start; i < end; i++) {
                const nm = anTable[anCodes ? anCodes[i] : 0].toUpperCase();
                if (nm === 'O1') hasO1 = true;
                else if (nm === 'O2') hasO2 = true;
                if (typeSymbol.value(i).toUpperCase() === 'O') oxygenCount++;
            }
        } else {
            const gStart = resGroupOffsets![r];
            const gEnd = resGroupOffsets![r + 1];
            for (let g = gStart; g < gEnd; g++) {
                const i = groupedAtoms![g];
                const nm = anTable[anCodes ? anCodes[i] : 0].toUpperCase();
                if (nm === 'O1') hasO1 = true;
                else if (nm === 'O2') hasO2 = true;
                if (typeSymbol.value(i).toUpperCase() === 'O') oxygenCount++;
            }
        }
        return (hasO1 && hasO2) || oxygenCount >= 2;
    };

    let fmtBondedToNext: Set<number> | null = null;
    const hasCovalentBondToNext = (r: number): boolean => {
        if (bondCount <= 0) return false;
        if (!fmtBondedToNext) {
            fmtBondedToNext = new Set();
            const bondA = readColumn('bond_atom_a', UNSIGNED_INT_DTYPES) as UintColumnArray | null;
            const bondB = readColumn('bond_atom_b', UNSIGNED_INT_DTYPES) as UintColumnArray | null;
            if (bondA && bondB && bondA.length === bondCount && bondB.length === bondCount) {
                for (let i = 0; i < bondCount; i++) {
                    const a = bondA[i];
                    const b = bondB[i];
                    if (a >= atomCount || b >= atomCount || a === b) continue;
                    const rA = atomResOrdinal[a];
                    const rB = atomResOrdinal[b];
                    if (rA + 1 !== rB && rB + 1 !== rA) continue;
                    if (isMetalElement(typeSymbol.value(a)) || isMetalElement(typeSymbol.value(b))) continue;
                    fmtBondedToNext.add(rA < rB ? rA : rB);
                }
            }
        }
        return fmtBondedToNext.has(r);
    };

    const hasHetatm = recCol.table.includes('HETATM');
    const recCodes = recCol.codes;
    const recIsHetatm = new Uint8Array(recCol.table.length);
    if (hasHetatm) {
        for (let i = 0; i < recCol.table.length; i++) {
            if (recCol.table[i] === 'HETATM') recIsHetatm[i] = 1;
        }
    }

    const compCodes = compIdCol.codes;
    const compTable = compIdCol.table;
    const compUpperTable = compTable.map(c => c.toUpperCase());
    const compCodeToMolType = new Int16Array(compTable.length).fill(-1);
    // Size-dependent overrides (e.g. 4-atom OPC water vs 130-atom OPC lipid, single-atom FF ions) cannot be memoized blindly across sizes.
    const compNeedsSizeCheck = new Uint8Array(compTable.length);
    for (let i = 0; i < compTable.length; i++) {
        const u = compUpperTable[i];
        if (EXTRA_WATER_NAMES.has(u) || EXTRA_ION_NAMES.has(u) || u === 'CT3') {
            compNeedsSizeCheck[i] = 1;
        }
    }

    const promotedDnaComps = new Set<string>();
    const promotedRnaComps = new Set<string>();
    const promotedProteinComps = new Set<string>();
    const largeCt3CompIds = new Set<string>();
    const waterCompIds = new Set<string>();
    const nonWaterCompIds = new Set<string>();
    const ionCompIds = new Set<string>();
    const nonIonCompIds = new Set<string>();
    const demotedNonPolymers = new Set<string>();
    const genuinePolymerComps = new Set<string>();

    const resMolTypes = new Uint8Array(resCount);
    let hasDemotableNucleic = false;
    let hasAnyKnownCofactor = false;
    let hasAnyProtein = false;
    let hasCapCroOrSingleOther = false;

    for (let r = 0; r < resCount; r++) {
        const start = resFirstAtom[r];
        const cc = compCodes ? compCodes[start] : 0;
        const compId = compTable[cc];
        const upper = compUpperTable[cc];
        const isHet = hasHetatm && recIsHetatm[recCodes ? recCodes[start] : 0] === 1;
        let mt = compCodeToMolType[cc];
        if (mt === -1) {
            mt = getMoleculeType(componentBuilder.add(compId, compStartAtRes[r]).type, compId);
            if (mt === MOL_OTHER && !KNOWN_COFACTOR_NAMES.has(upper) && !AMBER_CHARMM_DNA_NAMES.has(upper)) {
                if (hasDeoxyriboseBackbone(r)) {
                    mt = MOL_DNA;
                    promotedDnaComps.add(compId);
                }
            }
            compCodeToMolType[cc] = mt;
        }
        if (mt === MOL_OTHER && AMBER_CHARMM_DNA_NAMES.has(upper) && !KNOWN_COFACTOR_NAMES.has(upper)) {
            if (!isHet && hasDeoxyNucleicBackbone(r)) {
                mt = MOL_DNA;
                promotedDnaComps.add(compId);
            }
        } else if (isNucleic(mt) && AMBER_CHARMM_RNA_NAMES.has(upper) && !hasAnyNucleicBackboneAtom(r)) {
            mt = resAtomCount(r) === 1 && upper === 'RU' ? MOL_ION : MOL_OTHER;
        }

        if (compNeedsSizeCheck[cc] === 1) {
            const size = resAtomCount(r);
            if (EXTRA_WATER_NAMES.has(upper)) {
                if (size <= 5) {
                    mt = MOL_WATER;
                    waterCompIds.add(compId);
                } else {
                    if (mt === MOL_WATER) mt = MOL_OTHER;
                    nonWaterCompIds.add(compId);
                }
            } else if (EXTRA_ION_NAMES.has(upper)) {
                if (size === 1) {
                    mt = MOL_ION;
                    ionCompIds.add(compId);
                } else {
                    if (mt === MOL_ION || mt === 0) mt = MOL_OTHER;
                    nonIonCompIds.add(compId);
                }
            } else if (upper === 'CT3') {
                if (size <= 6) {
                    hasCapCroOrSingleOther = true;
                } else {
                    largeCt3CompIds.add(compId);
                }
            }
        }

        resMolTypes[r] = mt;
        if (KNOWN_COFACTOR_NAMES.has(upper) && !PolymerNames.has(upper)) hasAnyKnownCofactor = true;
        const isAmberNucleic = !isHet && (AMBER_CHARMM_DNA_NAMES.has(upper) || AMBER_CHARMM_RNA_NAMES.has(upper));
        if (isNucleic(mt) && !PolymerNames.has(upper) && !isAmberNucleic) {
            hasDemotableNucleic = true;
        }
        if (isProtein(mt)) hasAnyProtein = true;
        if (
            !hasCapCroOrSingleOther
            && (
                PROTEIN_N_CAP_NAMES.has(upper)
                || PROTEIN_C_CAP_NAMES.has(upper)
                || upper === 'CRO'
                || (mt === MOL_OTHER && resAtomCount(r) === 1)
            )
        ) {
            hasCapCroOrSingleOther = true;
        }
    }

    // Register every distinct comp_id present inside microheterogeneous residues (e.g. PRO + SER in 1EJG).
    if (hasMicroHet && compCodes) {
        for (let i = 0; i < atomCount; i++) {
            const cc = compCodes[i];
            if (compCodeToMolType[cc] === -1) {
                const compId = compTable[cc];
                const mt = getMoleculeType(componentBuilder.add(compId, compStartAtRes[atomResOrdinal[i]]).type, compId);
                compCodeToMolType[cc] = mt;
            }
        }
    }

    // 1. Always demote known ribose/nucleotide/peptide cofactors (with or without HETATM).
    if (hasAnyKnownCofactor) {
        for (let r = 0; r < resCount; r++) {
            const cc = compCodes ? compCodes[resFirstAtom[r]] : 0;
            const upper = compUpperTable[cc];
            if (KNOWN_COFACTOR_NAMES.has(upper) && !PolymerNames.has(upper) && isPolymer(resMolTypes[r])) {
                resMolTypes[r] = MOL_OTHER;
                demotedNonPolymers.add(compTable[cc]);
            }
        }
    }

    const chCodes = chainCol.codes;
    const chCanon = chainCol.canon;
    const getCh = chCodes ? (chCanon ? (i: number) => chCanon[chCodes[i]] : (i: number) => chCodes[i]) : () => 0;
    const insCodes = insCol.codes;
    const insCanon = insCol.canon;
    const getIns = insCodes ? (insCanon ? (i: number) => insCanon[insCodes[i]] : (i: number) => insCodes[i]) : () => 0;
    const seqArr = seqCol.arr;
    const seqScalar = seqCol.scalar;
    const isSeqAdj = (r1: number, r2: number): boolean => {
        const s1 = seqArr ? seqArr[resFirstAtom[r1]] : seqScalar;
        const s2 = seqArr ? seqArr[resFirstAtom[r2]] : seqScalar;
        const diff = Math.abs(s1 - s2);
        if (diff === 1) return true;
        if (diff === 0) {
            return !seqArr || getIns(resFirstAtom[r1]) !== getIns(resFirstAtom[r2]);
        }
        return (s1 === 99999 && s2 === 0) || (s2 === 99999 && s1 === 0);
    };

    // 2. Demote non-PolymerNames nucleic residues unless part of a genuine nucleic polymer strand.
    if (hasDemotableNucleic) {
        const wasNucleic = new Uint8Array(resCount);
        const keptNucleic = new Uint8Array(resCount);
        for (let r = 0; r < resCount; r++) {
            if (!isNucleic(resMolTypes[r])) continue;
            wasNucleic[r] = 1;
            const start = resFirstAtom[r];
            const cc = compCodes ? compCodes[start] : 0;
            const upper = compUpperTable[cc];
            const isHet = hasHetatm && recIsHetatm[recCodes ? recCodes[start] : 0] === 1;
            if (
                PolymerNames.has(upper)
                || (!isHet && (AMBER_CHARMM_DNA_NAMES.has(upper) || AMBER_CHARMM_RNA_NAMES.has(upper)))
                || (hasHetatm && !isHet && !KNOWN_COFACTOR_NAMES.has(upper))
            ) {
                keptNucleic[r] = 1;
            }
        }
        // Without HETATM records (e.g. MDTraj/GRO/PRMTOP), preserve contiguous runs of >= 2
        // sequence-adjacent non-cofactor nucleic residues on the same chain (e.g. pure modified
        // RNA/DNA strands like OMG-OMC-OMA-OMU or 5MC-8OG-5MC-8OG) while still demoting isolated
        // nucleic-like ligands.
        if (!hasHetatm) {
            for (let r = 1; r < resCount; r++) {
                if (
                    wasNucleic[r - 1] === 1
                    && wasNucleic[r] === 1
                    && getCh(resFirstAtom[r - 1]) === getCh(resFirstAtom[r])
                    && isSeqAdj(r - 1, r)
                ) {
                    keptNucleic[r - 1] = 1;
                    keptNucleic[r] = 1;
                }
            }
        }
        for (let r = 1; r < resCount; r++) {
            if (
                wasNucleic[r] === 1
                && keptNucleic[r] === 0
                && keptNucleic[r - 1] === 1
                && getCh(resFirstAtom[r - 1]) === getCh(resFirstAtom[r])
                && isSeqAdj(r - 1, r)
            ) {
                keptNucleic[r] = 1;
            }
        }
        for (let r = resCount - 2; r >= 0; r--) {
            if (
                wasNucleic[r] === 1
                && keptNucleic[r] === 0
                && keptNucleic[r + 1] === 1
                && getCh(resFirstAtom[r + 1]) === getCh(resFirstAtom[r])
                && isSeqAdj(r, r + 1)
            ) {
                keptNucleic[r] = 1;
            }
        }
        for (let r = 0; r < resCount; r++) {
            if (wasNucleic[r] === 0) continue;
            const cc = compCodes ? compCodes[resFirstAtom[r]] : 0;
            const compId = compTable[cc];
            if (keptNucleic[r] === 1) {
                genuinePolymerComps.add(compId);
            } else {
                resMolTypes[r] = MOL_OTHER;
                demotedNonPolymers.add(compId);
            }
        }
    }

    // 3. Demote isolated HETATM protein-like ligands (e.g. 0G6, free PCA, etc.).
    if (hasHetatm && hasAnyProtein) {
        const wasProtein = new Uint8Array(resCount);
        let anyHetProtein = false;
        for (let r = 0; r < resCount; r++) {
            if (isProtein(resMolTypes[r])) {
                wasProtein[r] = 1;
                const start = resFirstAtom[r];
                if (recIsHetatm[recCodes ? recCodes[start] : 0] === 1) anyHetProtein = true;
            }
        }
        if (anyHetProtein) {
            for (let r = 0; r < resCount; r++) {
                if (wasProtein[r] === 0) continue;
                const start = resFirstAtom[r];
                const cc = compCodes ? compCodes[start] : 0;
                const compId = compTable[cc];
                const upper = compUpperTable[cc];
                const isHet = recIsHetatm[recCodes ? recCodes[start] : 0] === 1;
                if (!isHet || (PolymerNames.has(upper) && upper !== 'PCA')) {
                    genuinePolymerComps.add(compId);
                    continue;
                }
                const ch = getCh(start);
                const sq = seqArr ? seqArr[start] : seqScalar;
                const prevSame = r > 0 && wasProtein[r - 1] === 1 && getCh(resFirstAtom[r - 1]) === ch;
                const nextSame = r + 1 < resCount && wasProtein[r + 1] === 1 && getCh(resFirstAtom[r + 1]) === ch;
                const prevSeqAdj = prevSame && Math.abs(sq - (seqArr ? seqArr[resFirstAtom[r - 1]] : seqScalar)) <= 1;
                const nextSeqAdj = nextSame && Math.abs(sq - (seqArr ? seqArr[resFirstAtom[r + 1]] : seqScalar)) <= 1;
                if ((prevSame && nextSame) || prevSeqAdj || nextSeqAdj) {
                    genuinePolymerComps.add(compId);
                } else {
                    resMolTypes[r] = MOL_OTHER;
                    if (!PolymerNames.has(upper)) demotedNonPolymers.add(compId);
                }
            }
        }
    }

    // 4. Promote adjacent protein terminal caps (N-term ACE/FOR/FMT, C-term NH2/NME/NMA/CT3), flanked CRO, and flanked 1-atom CA/P CG residues.
    if (hasCapCroOrSingleOther) {
        const origMolTypes = resMolTypes.slice();
        const unpromotedCapComps = new Set<string>();
        for (let r = 0; r < resCount; r++) {
            const start = resFirstAtom[r];
            const cc = compCodes ? compCodes[start] : 0;
            const compId = compTable[cc];
            const upper = compUpperTable[cc];
            const mt = origMolTypes[r];
            const ch = getCh(start);

            const isNCap = PROTEIN_N_CAP_NAMES.has(upper);
            const isSmallCt3 = upper === 'CT3' && resAtomCount(r) <= 6;
            const isCCap = PROTEIN_C_CAP_NAMES.has(upper) || isSmallCt3;
            if (isNCap || isCCap) {
                const sq = seqArr ? seqArr[start] : seqScalar;
                let promote = false;
                if (isNCap && r + 1 < resCount) {
                    const nextStart = resFirstAtom[r + 1];
                    if (isProtein(origMolTypes[r + 1]) && getCh(nextStart) === ch) {
                        const nextSq = seqArr ? seqArr[nextStart] : seqScalar;
                        const nCapSeqOk = nextSq - sq === 0 || nextSq - sq === 1 || (sq === 99999 && nextSq === 0);
                        if (upper === 'FMT') {
                            const isHet = hasHetatm && recIsHetatm[recCodes ? recCodes[start] : 0] === 1;
                            promote = nCapSeqOk && !isFreeFormateIon(r) && (!isHet || hasCovalentBondToNext(r));
                        } else {
                            promote = nCapSeqOk;
                        }
                    }
                } else if (isCCap && r > 0) {
                    const prevStart = resFirstAtom[r - 1];
                    if (isProtein(origMolTypes[r - 1]) && getCh(prevStart) === ch) {
                        const prevSq = seqArr ? seqArr[prevStart] : seqScalar;
                        promote = sq - prevSq === 0 || sq - prevSq === 1 || (prevSq === 99999 && sq === 0);
                    }
                }
                if (promote) {
                    resMolTypes[r] = MOL_PROTEIN;
                    // CommonProteinCaps (ACE, NH2, NME, FOR, FMT) stay 'non-polymer' in chem_comp so
                    // Mol* derives 'polypeptide(L)' from the first amino acid while grouping them in the polymer entity.
                    // For CT3 and NMA, skip global chem_comp promotion if any non-promoted occurrence also exists.
                    if (!CommonProteinCaps.has(upper) && !(isSmallCt3 && largeCt3CompIds.has(compId))) {
                        promotedProteinComps.add(compId);
                    }
                } else if (upper === 'NMA' || upper === 'CT3') {
                    unpromotedCapComps.add(compId);
                }
                continue;
            }

            if (upper === 'CRO' && mt === MOL_OTHER) {
                const prevProt = r > 0 && isProtein(origMolTypes[r - 1]) && getCh(resFirstAtom[r - 1]) === ch;
                const nextProt = r + 1 < resCount && isProtein(origMolTypes[r + 1]) && getCh(resFirstAtom[r + 1]) === ch;
                if (prevProt && nextProt) {
                    resMolTypes[r] = MOL_PROTEIN;
                    promotedProteinComps.add(compId);
                }
                continue;
            }

            if (mt === MOL_OTHER && resAtomCount(r) === 1) {
                const an = anTable[anCodes ? anCodes[start] : 0];
                if (an === 'CA') {
                    let left = r - 1;
                    while (
                        left >= 0
                        && origMolTypes[left] === MOL_OTHER
                        && resAtomCount(left) === 1
                        && getCh(resFirstAtom[left]) === ch
                        && anTable[anCodes ? anCodes[resFirstAtom[left]] : 0] === 'CA'
                    ) left--;
                    let right = r + 1;
                    while (
                        right < resCount
                        && origMolTypes[right] === MOL_OTHER
                        && resAtomCount(right) === 1
                        && getCh(resFirstAtom[right]) === ch
                        && anTable[anCodes ? anCodes[resFirstAtom[right]] : 0] === 'CA'
                    ) right++;
                    if (
                        left >= 0 && right < resCount
                        && getCh(resFirstAtom[left]) === ch && getCh(resFirstAtom[right]) === ch
                        && isProtein(origMolTypes[left]) && isProtein(origMolTypes[right])
                    ) {
                        resMolTypes[r] = MOL_PROTEIN;
                        promotedProteinComps.add(compId);
                    }
                } else if (an === 'P') {
                    let left = r - 1;
                    while (
                        left >= 0
                        && origMolTypes[left] === MOL_OTHER
                        && resAtomCount(left) === 1
                        && getCh(resFirstAtom[left]) === ch
                        && anTable[anCodes ? anCodes[resFirstAtom[left]] : 0] === 'P'
                    ) left--;
                    let right = r + 1;
                    while (
                        right < resCount
                        && origMolTypes[right] === MOL_OTHER
                        && resAtomCount(right) === 1
                        && getCh(resFirstAtom[right]) === ch
                        && anTable[anCodes ? anCodes[resFirstAtom[right]] : 0] === 'P'
                    ) right++;
                    if (
                        left >= 0 && right < resCount
                        && getCh(resFirstAtom[left]) === ch && getCh(resFirstAtom[right]) === ch
                        && isNucleic(origMolTypes[left]) && isNucleic(origMolTypes[right])
                    ) {
                        resMolTypes[r] = MOL_RNA;
                        promotedRnaComps.add(compId);
                    }
                }
            }
        }
        for (const cid of unpromotedCapComps) promotedProteinComps.delete(cid);
    }

    for (const compId of genuinePolymerComps) demotedNonPolymers.delete(compId);

    const chemCompTypeOverride = new Map<string, string>();
    for (const cid of promotedDnaComps) {
        if (!demotedNonPolymers.has(cid)) chemCompTypeOverride.set(cid, 'dna linking');
    }
    for (const cid of promotedRnaComps) {
        if (!demotedNonPolymers.has(cid)) chemCompTypeOverride.set(cid, 'rna linking');
    }
    for (const cid of promotedProteinComps) {
        chemCompTypeOverride.set(cid, 'peptide linking');
    }
    for (const cid of waterCompIds) {
        if (!nonWaterCompIds.has(cid)) chemCompTypeOverride.set(cid, 'non-polymer');
    }
    for (const cid of ionCompIds) {
        if (!nonIonCompIds.has(cid)) chemCompTypeOverride.set(cid, 'ion');
        else chemCompTypeOverride.set(cid, 'non-polymer');
    }
    for (const cid of demotedNonPolymers) {
        chemCompTypeOverride.set(cid, 'non-polymer');
    }

    let chemCompTable = componentBuilder.getChemCompTable();
    if (chemCompTypeOverride.size > 0) {
        const overriddenTypes = new Array<string>(chemCompTable._rowCount);
        for (let i = 0; i < chemCompTable._rowCount; i++) {
            const cid = chemCompTable.id.value(i);
            overriddenTypes[i] = chemCompTypeOverride.get(cid) ?? chemCompTable.type.value(i);
        }
        chemCompTable = Table.ofPartialColumns(BasicSchema.chem_comp, {
            id: chemCompTable.id,
            name: chemCompTable.name,
            type: Column.ofStringAliasArray(overriddenTypes) as typeof chemCompTable.type,
            mon_nstd_flag: chemCompTable.mon_nstd_flag,
        }, chemCompTable._rowCount);
    }

    return {
        resMolTypes,
        chemCompTable,
        waterCompIds,
        nonWaterCompIds,
        ionCompIds,
    };
}

/** Assign per-atom chain/asym IDs, entity IDs, and sequential label_seq_id columns. */
function assignChainsAndEntities(
    atomCount: number,
    atomResOrdinal: Int32Array,
    resFirstAtom: Int32Array,
    resMolTypes: Uint8Array,
    explicitChainNames: string[],
    chainCol: StringColumnData,
    resIdxCol: IntColumnData,
    seqCol: IntColumnData,
    insCol: StringColumnData,
    compIdCol: StringColumnData,
    hasNonContiguousResidues: boolean,
) {
    const entityBuilder = new EntityBuilder();
    const usedChainIds = new Set(explicitChainNames.filter(Boolean));
    let autoChainIndex = 0;
    const nextGeneratedChain = () => {
        let candidate = getChainId(autoChainIndex++);
        while (usedChainIds.has(candidate)) candidate = getChainId(autoChainIndex++);
        usedChainIds.add(candidate);
        return candidate;
    };

    const resCount = resFirstAtom.length;
    const resEntityId = new Array<string>(resCount);
    const resAuthAsym = new Array<string>(resCount);
    const resLabelAsym = new Array<string>(resCount);
    const resLabelSeqId = new Int32Array(resCount);
    const resIsPolymer = !hasNonContiguousResidues ? new Uint8Array(resCount) : null;

    const chainCodes = chainCol.codes;
    const chainTable = chainCol.table;
    const resIdxArr = resIdxCol.arr;
    const resIdxScalar = resIdxCol.scalar;
    const seqIdArr = seqCol.arr;
    const seqIdScalar = seqCol.scalar;
    const insCodes = insCol.codes;
    const insTable = insCol.table;
    const compCodes = compIdCol.codes;
    const compTable = compIdCol.table;

    let currentPolymerAutoChain = '';
    let nonPolymerAutoChain = '';
    let lastPolymerKind = 0;
    let lastPolymerResIdx = -1;
    let lastPolymerSeqId = 0;
    let lastPolymerInsCode = '';

    const entityChainSeqCounts = new Map<string, Map<string, number>>();
    const claimedLabelAsym = new Map<string, string>();
    const explicitPolymerAsym = new Map<string, string>();
    const explicitNonPolyAsym = new Map<string, Map<string, string>>();
    const autoNonPolyLabelAsym = new Map<string, string>();

    let cachedWaterEntityId = '';
    let prevEntityId = '';
    let prevLabelAsym = '';
    let prevSeqCount = 0;
    let prevSeqBucketMap: Map<string, number> | null = null;
    let prevCompCodeForEnt = -1;
    let prevMolTypeForEnt = -1;
    let prevLabelAsymForEnt = '';
    let prevEntVal = '';

    const getEntityCached = (compCode: number, moleculeType: MoleculeType, labelAsym: string): string => {
        if (moleculeType === MOL_WATER && cachedWaterEntityId !== '') {
            return cachedWaterEntityId;
        }
        if (compCode === prevCompCodeForEnt && moleculeType === prevMolTypeForEnt && labelAsym === prevLabelAsymForEnt) {
            return prevEntVal;
        }
        const entityId = entityBuilder.getEntityId(compTable[compCode], moleculeType, labelAsym);
        if (moleculeType === MOL_WATER) cachedWaterEntityId = entityId;
        prevCompCodeForEnt = compCode;
        prevMolTypeForEnt = moleculeType;
        prevLabelAsymForEnt = labelAsym;
        prevEntVal = entityId;
        return entityId;
    };

    for (let r = 0; r < resCount; r++) {
        const start = resFirstAtom[r];
        const rawChain = chainTable[chainCodes ? chainCodes[start] : 0];
        const compCode = compCodes ? compCodes[start] : 0;
        const moleculeType = resMolTypes[r] as MoleculeType;
        const poly = isPolymer(moleculeType);
        const polymerKind = !poly ? 0 : isProtein(moleculeType) ? 1 : isNucleic(moleculeType) ? 2 : 3;

        let authAsym = rawChain;
        let labelAsym = rawChain;
        let entityId: string;

        if (rawChain !== '') {
            if (polymerKind !== 0) {
                currentPolymerAutoChain = '';
                const polyKey = `${rawChain}\0${polymerKind}`;
                let assigned = explicitPolymerAsym.get(polyKey);
                if (assigned === undefined) {
                    assigned = !claimedLabelAsym.has(rawChain) ? rawChain : nextGeneratedChain();
                    claimedLabelAsym.set(assigned, polyKey);
                    explicitPolymerAsym.set(polyKey, assigned);
                }
                labelAsym = assigned;
                entityId = getEntityCached(compCode, moleculeType, labelAsym);
            } else {
                // Non-polymer/water entities sharing an explicit auth_asym_id get distinct label_asym_ids
                // so model.properties.structAsymMap never overwrites polymer chains.
                entityId = getEntityCached(compCode, moleculeType, rawChain);
                let entMap = explicitNonPolyAsym.get(rawChain);
                if (!entMap) {
                    entMap = new Map();
                    explicitNonPolyAsym.set(rawChain, entMap);
                }
                let assigned = entMap.get(entityId);
                if (assigned === undefined) {
                    const ownerKey = `nonpoly\0${entityId}`;
                    const existingOwner = claimedLabelAsym.get(rawChain);
                    if (existingOwner === undefined || existingOwner === ownerKey) {
                        assigned = rawChain;
                    } else {
                        assigned = nextGeneratedChain();
                    }
                    claimedLabelAsym.set(assigned, ownerKey);
                    entMap.set(entityId, assigned);
                }
                labelAsym = assigned;
            }
        } else if (polymerKind !== 0) {
            const resIdx = resIdxArr ? resIdxArr[start] : resIdxScalar;
            const seqId = seqIdArr ? seqIdArr[start] : seqIdScalar;
            const insCode = insTable[insCodes ? insCodes[start] : 0];
            const isGromacsWrap = lastPolymerSeqId === 99999 && seqId === 0;
            const seqReset = lastPolymerResIdx !== -1
                && resIdx !== lastPolymerResIdx
                && !isGromacsWrap
                && (seqId < lastPolymerSeqId || (seqId === lastPolymerSeqId && insCode === lastPolymerInsCode));
            if (currentPolymerAutoChain === '' || polymerKind !== lastPolymerKind || seqReset) {
                currentPolymerAutoChain = nextGeneratedChain();
            }
            authAsym = currentPolymerAutoChain;
            labelAsym = currentPolymerAutoChain;
            lastPolymerKind = polymerKind;
            lastPolymerResIdx = resIdx;
            lastPolymerSeqId = seqId;
            lastPolymerInsCode = insCode;
            entityId = getEntityCached(compCode, moleculeType, labelAsym);
        } else {
            if (nonPolymerAutoChain === '') nonPolymerAutoChain = nextGeneratedChain();
            authAsym = nonPolymerAutoChain;
            entityId = getEntityCached(compCode, moleculeType, nonPolymerAutoChain);
            let assigned = autoNonPolyLabelAsym.get(entityId);
            if (assigned === undefined) {
                assigned = autoNonPolyLabelAsym.size === 0 ? nonPolymerAutoChain : nextGeneratedChain();
                autoNonPolyLabelAsym.set(entityId, assigned);
            }
            labelAsym = assigned;
        }

        let labelSeqId: number;
        if (entityId === prevEntityId && labelAsym === prevLabelAsym) {
            labelSeqId = ++prevSeqCount;
        } else {
            if (prevSeqBucketMap !== null) prevSeqBucketMap.set(prevLabelAsym, prevSeqCount);
            let sub = entityChainSeqCounts.get(entityId);
            if (!sub) {
                sub = new Map();
                entityChainSeqCounts.set(entityId, sub);
            }
            labelSeqId = (sub.get(labelAsym) ?? 0) + 1;
            sub.set(labelAsym, labelSeqId);
            prevEntityId = entityId;
            prevLabelAsym = labelAsym;
            prevSeqCount = labelSeqId;
            prevSeqBucketMap = sub;
        }

        resEntityId[r] = entityId;
        resAuthAsym[r] = authAsym;
        resLabelAsym[r] = labelAsym;
        resLabelSeqId[r] = labelSeqId;
        if (resIsPolymer) resIsPolymer[r] = poly ? 1 : 0;
    }

    return {
        entityBuilder,
        auth_asym_id: Column.ofLambda({
            value: row => resAuthAsym[atomResOrdinal[row]],
            rowCount: atomCount,
            schema: Column.Schema.str,
            areValuesEqual: (a, b) => {
                const ra = atomResOrdinal[a];
                const rb = atomResOrdinal[b];
                return ra === rb || resAuthAsym[ra] === resAuthAsym[rb];
            },
        }),
        label_asym_id: Column.ofLambda({
            value: row => resLabelAsym[atomResOrdinal[row]],
            rowCount: atomCount,
            schema: Column.Schema.str,
            areValuesEqual: (a, b) => {
                const ra = atomResOrdinal[a];
                const rb = atomResOrdinal[b];
                return ra === rb || resLabelAsym[ra] === resLabelAsym[rb];
            },
        }),
        label_entity_id: Column.ofLambda({
            value: row => resEntityId[atomResOrdinal[row]],
            rowCount: atomCount,
            schema: Column.Schema.str,
            areValuesEqual: (a, b) => {
                const ra = atomResOrdinal[a];
                const rb = atomResOrdinal[b];
                return ra === rb || resEntityId[ra] === resEntityId[rb];
            },
        }),
        label_seq_id: Column.ofLambda({
            value: row => resLabelSeqId[atomResOrdinal[row]],
            valueKind: resIsPolymer
                ? row => resIsPolymer[atomResOrdinal[row]] === 1 ? Column.ValueKind.Present : Column.ValueKind.NotPresent
                : undefined,
            rowCount: atomCount,
            schema: Column.Schema.int,
            areValuesEqual: (a, b) => {
                const ra = atomResOrdinal[a];
                const rb = atomResOrdinal[b];
                return ra === rb || resLabelSeqId[ra] === resLabelSeqId[rb];
            },
        }),
    };
}

/** Reconcile per-model Water/Ion derived MoleculeType & entity subtypes for FF names (e.g. OPC, TIP4P, NA+, SOD). */
function reconcileModelWaterAndIonTypes(
    model: Model,
    waterCompIds: Set<string>,
    nonWaterCompIds: Set<string>,
    ionCompIds: Set<string>,
) {
    const entityCount = model.entities.data._rowCount;
    const entityTypes = model.entities.data.type;
    const entitySubtypes = model.entities.subtype;

    let needsSubtypePatch = false;
    let hasWaterEntity = false;
    let hasIonEntity = false;
    for (let e = 0; e < entityCount; e++) {
        const et = entityTypes.value(e);
        const st = entitySubtypes.value(e);
        if (et === 'water') {
            hasWaterEntity = true;
            if (st !== 'other') needsSubtypePatch = true;
        } else if (st === 'ion') {
            hasIonEntity = true;
        }
    }

    if (needsSubtypePatch) {
        const patchedSubtypes = new Array<EntitySubtype>(entityCount);
        for (let e = 0; e < entityCount; e++) {
            patchedSubtypes[e] = entityTypes.value(e) === 'water' ? 'other' : entitySubtypes.value(e);
        }
        (model.entities as { subtype: Column<EntitySubtype> }).subtype = Column.ofArray({
            array: patchedSubtypes,
            schema: EntitySubtype,
        });
    }

    const doWater = waterCompIds.size > 0 && hasWaterEntity;
    const doNonWater = nonWaterCompIds.size > 0;
    const doIon = ionCompIds.size > 0 || hasIonEntity;
    if (doWater || doNonWater || doIon) {
        const { chainAtomSegments, residueAtomSegments, chains, atoms } = model.atomicHierarchy;
        const derivedMolType = model.atomicHierarchy.derived.residue.moleculeType as unknown as Uint8Array;
        const chainCount = chainAtomSegments.count;
        const chainOffsets = chainAtomSegments.offsets;
        const resOffsets = residueAtomSegments.offsets;
        const atomToRes = residueAtomSegments.index;
        const compIdCol = atoms.label_comp_id;
        for (let c = 0; c < chainCount; c++) {
            const eI = model.entities.getEntityIndex(chains.label_entity_id.value(c));
            const et = entityTypes.value(eI);
            const st = model.entities.subtype.value(eI);
            const firstAtom = chainOffsets[c];
            const lastAtom = chainOffsets[c + 1];
            if (firstAtom >= lastAtom) continue;

            if (et === 'water') {
                if (!doWater) continue;
                const rStart = atomToRes[firstAtom] as ResidueIndex;
                const rEnd = atomToRes[lastAtom - 1] as ResidueIndex;
                for (let r = rStart; r <= rEnd; r++) {
                    if (resOffsets[r + 1] - resOffsets[r] <= 5) {
                        derivedMolType[r] = MOL_WATER;
                    }
                }
            } else if (et === 'non-polymer') {
                const checkIon = doIon && (st === 'ion' || ionCompIds.size > 0);
                if (!doNonWater && !checkIon) continue;
                const rStart = atomToRes[firstAtom] as ResidueIndex;
                const rEnd = atomToRes[lastAtom - 1] as ResidueIndex;
                for (let r = rStart; r <= rEnd; r++) {
                    const rAtom = resOffsets[r];
                    const size = resOffsets[r + 1] - rAtom;
                    if (doNonWater && derivedMolType[r] === MOL_WATER && size > 5 && nonWaterCompIds.has(compIdCol.value(rAtom))) {
                        derivedMolType[r] = MOL_OTHER;
                    } else if (checkIon) {
                        if (size === 1 && (st === 'ion' || ionCompIds.has(compIdCol.value(rAtom)))) {
                            derivedMolType[r] = MOL_ION;
                        } else if (st === 'ion' && size > 1 && (derivedMolType[r] === MOL_ION || derivedMolType[r] === 0)) {
                            derivedMolType[r] = MOL_OTHER;
                        }
                    }
                }
            }
        }
    }
}

export async function trajectoryFromColumnarTopology(bytes: Uint8Array, ctx: RuntimeContext) {
    const { header, readColumn } = decodeContainer(bytes);
    const atomCount = header.atom_count;
    if (!Number.isInteger(atomCount) || atomCount <= 0) {
        throw new Error('Binary topology must contain at least one atom.');
    }
    const scalars = header.scalars || {};

    function readStringCol(tableKey: string, colKey: string, fallback: string): StringColumnData {
        const rawTable = header.strings[tableKey];
        if (rawTable !== undefined && (!Array.isArray(rawTable) || rawTable.length === 0)) {
            throw new Error(`Invalid string table '${tableKey}'.`);
        }
        const table = rawTable
            ? rawTable.map(entry => sanitizeTopologyString(entry, fallback))
            : [fallback];
        const codes = readColumn(colKey, UNSIGNED_INT_DTYPES) as UintColumnArray | null;
        if (!codes) {
            const val = table[0] ?? fallback;
            return {
                col: Column.ofConst(val, atomCount, Column.Schema.str),
                table: [val],
                codes: null,
                canon: null,
            };
        }
        if (codes.length !== atomCount) throw new Error(`Invalid topology column length for '${colKey}'.`);
        const tLen = table.length;
        if (!(codes instanceof Uint8Array && tLen >= 256) && !(codes instanceof Uint16Array && tLen >= 65536)) {
            for (let i = 0; i < atomCount; i++) {
                if (codes[i] >= tLen) throw new Error(`Invalid string index in '${colKey}'.`);
            }
        }
        let canon: Uint32Array | null = null;
        if (tLen > 1) {
            const seen = new Map<string, number>();
            let hasDup = false;
            for (let i = 0; i < tLen; i++) {
                if (seen.has(table[i])) {
                    hasDup = true;
                    break;
                }
                seen.set(table[i], i);
            }
            if (hasDup) {
                canon = new Uint32Array(tLen);
                seen.clear();
                for (let i = 0; i < tLen; i++) {
                    let c = seen.get(table[i]);
                    if (c === undefined) {
                        c = i;
                        seen.set(table[i], i);
                    }
                    canon[i] = c;
                }
            }
        }
        const col = Column.ofLambda({
            value: row => table[codes[row]],
            rowCount: atomCount,
            schema: Column.Schema.str,
            areValuesEqual: canon
                ? (rowA, rowB) => canon[codes[rowA]] === canon[codes[rowB]]
                : (rowA, rowB) => codes[rowA] === codes[rowB],
        });
        return { col, table, codes, canon };
    }

    function readIntCol(colKey: string, fallback: number): IntColumnData {
        const arr = readColumn(colKey, INT_DTYPES) as IntColumnArray | null;
        if (arr && arr.length !== atomCount) throw new Error(`Invalid \`${colKey}\` column length.`);
        if (!arr && !Number.isInteger(fallback)) throw new Error(`Invalid scalar fallback for '${colKey}'.`);
        return {
            col: arr ? Column.ofIntArray(arr) : Column.ofConst(fallback, atomCount, Column.Schema.int),
            arr,
            scalar: fallback,
        };
    }

    function floatColumn(colKey: string, fallback: number): Column<number> {
        const arr = readColumn(colKey, FLOAT_DTYPES) as Float32Array | null;
        if (arr && arr.length !== atomCount) throw new Error(`Invalid \`${colKey}\` column length.`);
        return arr ? Column.ofFloatArray(arr) : Column.ofConst(fallback, atomCount, Column.Schema.float);
    }

    const atomNameCol = readStringCol('atom_names', 'atom_name', 'X');
    const compIdCol = readStringCol('comp_ids', 'comp_id', 'UNL');
    const chainCol = readStringCol('chain_ids', 'chain_id', '');
    const altCol = readStringCol('alt_ids', 'alt_id', '');
    const insCol = readStringCol('ins_codes', 'ins_code', '');
    const recCol = readStringCol('record_types', 'record_type', 'ATOM');
    const elemCol = readStringCol('elements', 'element', '');
    const seqCol = readIntCol('seq_id', scalars.seq_id ?? 1);
    const hasExplicitResIndex = Boolean(header.columns.residue_index);
    const resIdxCol = readIntCol('residue_index', scalars.residue_index ?? 0);

    const rawElemTable = header.strings.elements;
    const allElementsKnown = Array.isArray(rawElemTable)
        && rawElemTable.length > 0
        && rawElemTable.every(symbol => typeof symbol === 'string' && sanitizeTopologyString(symbol, '').length > 0);

    let type_symbol: Column<string>;
    let isMetalByElemCode: Uint8Array;
    let isHydrogenByElemCode: Uint8Array;
    let hasAnyMetal = false;
    let elemCodesForBonds: UintColumnArray | null;

    if (allElementsKnown) {
        type_symbol = elemCol.col;
        const eTbl = elemCol.table;
        isMetalByElemCode = new Uint8Array(eTbl.length);
        isHydrogenByElemCode = new Uint8Array(eTbl.length);
        for (let i = 0; i < eTbl.length; i++) {
            const sym = ElementSymbol(eTbl[i]);
            if (isMetalElement(sym)) {
                isMetalByElemCode[i] = 1;
                hasAnyMetal = true;
            } else if (sym === 'H' || sym === 'D' || sym === 'T') {
                isHydrogenByElemCode[i] = 1;
            }
        }
        elemCodesForBonds = elemCol.codes;
    } else {
        const eCodes = elemCol.codes;
        const eTbl = elemCol.table;
        const aCodes = atomNameCol.codes;
        const aTbl = atomNameCol.table;
        const cCodes = compIdCol.codes;
        const cTbl = compIdCol.table;
        const cLen = cTbl.length;
        const guessCache = new Map<number, number>();
        const symToCode = new Map<string, number>();
        const gTbl: string[] = [];
        const rawToOut = new Int32Array(eTbl.length).fill(-1);
        for (let i = 0; i < eTbl.length; i++) {
            if (eTbl[i].length > 0) {
                let id = symToCode.get(eTbl[i]);
                if (id === undefined) {
                    id = gTbl.length;
                    symToCode.set(eTbl[i], id);
                    gTbl.push(eTbl[i]);
                }
                rawToOut[i] = id;
            }
        }
        let outCodes: UintColumnArray = new Uint8Array(atomCount);
        let cap = 256;
        for (let i = 0; i < atomCount; i++) {
            let outId = rawToOut[eCodes ? eCodes[i] : 0];
            if (outId === -1) {
                const ac = aCodes ? aCodes[i] : 0;
                const cc = cCodes ? cCodes[i] : 0;
                const pk = ac * cLen + cc;
                const cached = guessCache.get(pk);
                if (cached !== undefined) {
                    outId = cached;
                } else {
                    const guessed = guessElementSymbolString(aTbl[ac], cTbl[cc]);
                    let existing = symToCode.get(guessed);
                    if (existing === undefined) {
                        existing = gTbl.length;
                        if (existing === cap) {
                            const next = cap === 256 ? new Uint16Array(atomCount) : new Uint32Array(atomCount);
                            next.set(outCodes.subarray(0, i));
                            outCodes = next;
                            cap = cap === 256 ? 65536 : 0x100000000;
                        }
                        symToCode.set(guessed, existing);
                        gTbl.push(guessed);
                    }
                    outId = existing;
                    guessCache.set(pk, outId);
                }
            }
            outCodes[i] = outId;
        }
        type_symbol = Column.ofLambda({
            value: row => gTbl[outCodes[row]],
            rowCount: atomCount,
            schema: Column.Schema.str,
            areValuesEqual: (rowA, rowB) => outCodes[rowA] === outCodes[rowB],
        });
        isMetalByElemCode = new Uint8Array(gTbl.length);
        isHydrogenByElemCode = new Uint8Array(gTbl.length);
        for (let i = 0; i < gTbl.length; i++) {
            const sym = ElementSymbol(gTbl[i]);
            if (isMetalElement(sym)) {
                isMetalByElemCode[i] = 1;
                hasAnyMetal = true;
            } else if (sym === 'H' || sym === 'D' || sym === 'T') {
                isHydrogenByElemCode[i] = 1;
            }
        }
        elemCodesForBonds = outCodes;
    }

    const segmentation = segmentResidues(
        atomCount, hasExplicitResIndex, atomNameCol, compIdCol, chainCol,
        resIdxCol, seqCol, insCol, altCol,
    );
    const { resMolTypes, chemCompTable, waterCompIds, nonWaterCompIds, ionCompIds } = inferResidueComponents(
        atomCount, segmentation, atomNameCol, compIdCol, chainCol, seqCol, insCol, recCol,
        type_symbol, header.bond_count, readColumn,
    );
    const { entityBuilder, auth_asym_id, label_asym_id, label_seq_id, label_entity_id } = assignChainsAndEntities(
        atomCount, segmentation.atomResOrdinal, segmentation.resFirstAtom, resMolTypes,
        chainCol.table, chainCol, resIdxCol, seqCol, insCol, compIdCol,
        segmentation.hasNonContiguousResidues,
    );

    // Omit Cartn_x/y/z so xyzDefined === false on the coordinate-free base model (matches Mol* psf/prmtop/top).
    const atom_site = Table.ofPartialColumns(BasicSchema.atom_site, {
        auth_asym_id,
        auth_atom_id: atomNameCol.col,
        auth_comp_id: compIdCol.col,
        auth_seq_id: seqCol.col,
        B_iso_or_equiv: floatColumn('b_factor', 0),
        group_PDB: recCol.col as Column<'ATOM' | 'HETATM'>,
        id: Column.range(1, atomCount),
        label_alt_id: altCol.col,
        label_asym_id,
        label_atom_id: segmentation.label_atom_id,
        label_comp_id: compIdCol.col,
        label_seq_id,
        label_entity_id,
        occupancy: floatColumn('occupancy', 1),
        type_symbol,
        pdbx_PDB_ins_code: insCol.col,
        pdbx_formal_charge: readIntCol('formal_charge', scalars.formal_charge ?? 0).col,
        pdbx_PDB_model_num: Column.ofConst(1, atomCount, Column.Schema.int),
    }, atomCount);

    const basic = createBasic({
        entity: entityBuilder.getEntityTable(),
        chem_comp: chemCompTable,
        atom_site,
    });
    const format: ModelFormat = { kind: TOPOLOGY_FORMAT, name: 'Anymol Topology', data: header };
    const models = await createModels(basic, format, ctx);
    if (models.frameCount > 0) {
        reconcileModelWaterAndIonTypes(models.representative, waterCompIds, nonWaterCompIds, ionCompIds);
        if (header.bond_count > 0) {
            attachTopologyBonds(
                models.representative,
                atomCount,
                header.bond_count,
                header.bonds_complete,
                readColumn,
                segmentation.atomResOrdinal,
                atomNameCol,
                compIdCol,
                isMetalByElemCode,
                isHydrogenByElemCode,
                hasAnyMetal,
                elemCodesForBonds,
            );
        }
    }
    return models;
}

export const TrajectoryFromColumnarTopology = PluginStateTransform.BuiltIn({
    name: TOPOLOGY_FORMAT,
    display: { name: 'Topology', description: 'Create a trajectory topology from packed binary columns.' },
    from: SO.Data.Binary,
    to: SO.Molecule.Trajectory,
})({
    apply({ a }) {
        return Task.create('Create Topology Model', async ctx => {
            const trajectory = await trajectoryFromColumnarTopology(a.data, ctx);
            return new SO.Molecule.Trajectory(trajectory, { label: a.label || 'Topology' });
        });
    },
});
