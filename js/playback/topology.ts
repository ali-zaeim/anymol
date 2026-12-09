// Binary columnar topology decoding into Mol* BasicData models and bonds.
import { Column, Table } from 'molstar/lib/mol-data/db';
import { sortedCantorPairing } from 'molstar/lib/mol-data/util/hash-functions';
import { mmCIF_Schema } from 'molstar/lib/mol-io/reader/cif/schema/mmcif';
import { createModels } from 'molstar/lib/mol-model-formats/structure/basic/parser';
import { BasicSchema, createBasic } from 'molstar/lib/mol-model-formats/structure/basic/schema';
import { ComponentBuilder } from 'molstar/lib/mol-model-formats/structure/common/component';
import { EntityBuilder } from 'molstar/lib/mol-model-formats/structure/common/entity';
import { getChainId } from 'molstar/lib/mol-model-formats/structure/common/util';
import { IndexPairBonds } from 'molstar/lib/mol-model-formats/structure/property/bonds/index-pair';
import { StructConn } from 'molstar/lib/mol-model-formats/structure/property/bonds/struct_conn';
import { guessElementSymbolString } from 'molstar/lib/mol-model-formats/structure/util';
import type { ModelFormat } from 'molstar/lib/mol-model-formats/format';
import { Model } from 'molstar/lib/mol-model/structure/model/model';
import { isMetal } from 'molstar/lib/mol-model/structure/model/properties/atomic/types';
import { BondType, ElementSymbol, PolymerNames, getMoleculeType, isNucleic, isPolymer, isProtein } from 'molstar/lib/mol-model/structure/model/types';
import type { MoleculeType } from 'molstar/lib/mol-model/structure/model/types';
import { PluginStateObject as SO, PluginStateTransform } from 'molstar/lib/mol-plugin-state/objects';
import { Task } from 'molstar/lib/mol-task';
import type { RuntimeContext } from 'molstar/lib/mol-task';

import { AMTP_MAGIC, AMTP_VERSION, TOPOLOGY_FORMAT } from '../codec.ts';
import type { DtypeCode } from '../codec.ts';

export { TOPOLOGY_FORMAT };

const HEADER_BYTES = 12;
const AROMATIC_ORDER = 15;

type NumericArray = Uint8Array | Uint16Array | Uint32Array | Int16Array | Int32Array | Float32Array;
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

const UNSIGNED_INT_DTYPES: readonly DtypeCode[] = ['u1', 'u2', 'u4'];
const INT_DTYPES: readonly DtypeCode[] = ['u1', 'u2', 'u4', 'i2', 'i4'];
const FLOAT_DTYPES: readonly DtypeCode[] = ['f4'];

function sanitizeTopologyString(value: unknown, fallback: string): string {
    if (typeof value !== 'string') {
        throw new Error('Invalid non-string entry in topology string table.');
    }
    const cleaned = value.replace(/\0/g, '');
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

type PolymerKind = 'none' | 'protein' | 'nucleic' | 'other';

function getPolymerKind(moleculeType: MoleculeType): PolymerKind {
    if (!isPolymer(moleculeType)) return 'none';
    if (isProtein(moleculeType)) return 'protein';
    if (isNucleic(moleculeType)) return 'nucleic';
    return 'other';
}

function isExhaustiveTopologyBonds(
    model: Model,
    bondCount: number,
    bondA: ArrayLike<number>,
    bondB: ArrayLike<number>,
    invertedIndex: ArrayLike<number>,
): boolean {
    const { offsets: resOffsets, index: atomToRes } = model.atomicHierarchy.residueAtomSegments;
    const resCount = model.atomicHierarchy.residues._rowCount;
    const intraResBonds = new Uint16Array(resCount);
    const anyResBonds = new Uint8Array(resCount);
    for (let i = 0; i < bondCount; i++) {
        const rA = atomToRes[invertedIndex[bondA[i]]];
        const rB = atomToRes[invertedIndex[bondB[i]]];
        anyResBonds[rA] = 1;
        anyResBonds[rB] = 1;
        if (rA === rB && intraResBonds[rA] < 65535) {
            intraResBonds[rA]++;
        }
    }

    let multiAtomRes = 0;
    let bondedMultiAtomRes = 0;
    for (let r = 0; r < resCount; r++) {
        const size = resOffsets[r + 1] - resOffsets[r];
        if (size >= 2) {
            multiAtomRes++;
            if (intraResBonds[r] >= Math.max(1, Math.floor(size / 3))) {
                bondedMultiAtomRes++;
            }
        }
    }
    if (multiAtomRes > 0) {
        return bondedMultiAtomRes / multiAtomRes >= 0.9;
    }

    const { moleculeType } = model.atomicHierarchy.derived.residue;
    let polymerRes = 0;
    let bondedPolymerRes = 0;
    for (let r = 0; r < resCount; r++) {
        if (isPolymer(moleculeType[r])) {
            polymerRes++;
            if (anyResBonds[r]) bondedPolymerRes++;
        }
    }
    return polymerRes > 0 && bondedPolymerRes / polymerRes >= 0.9;
}

function setIndexPairBonds(
    model: Model,
    atomCount: number,
    bondA: Uint8Array | Uint16Array | Uint32Array,
    bondB: Uint8Array | Uint16Array | Uint32Array,
    orders: Int8Array,
    flags: Uint16Array,
) {
    const pairBonds = IndexPairBonds.fromData({
        pairs: {
            indexA: Column.ofIntArray(bondA),
            indexB: Column.ofIntArray(bondB),
            order: Column.ofIntArray(orders),
            flag: Column.ofArray({
                array: flags as unknown as ArrayLike<BondType.Flag>,
                schema: Column.Schema.Aliased<BondType.Flag>(Column.Schema.int),
            }),
        },
        count: atomCount,
    }, { maxDistance: Infinity });
    IndexPairBonds.Provider.set(model, pairBonds);
}

function attachTopologyBonds(
    model: Model,
    atomCount: number,
    bondCount: number,
    bondsComplete: boolean | undefined,
    readColumn: (name: string, allowedDtypes?: readonly DtypeCode[]) => NumericArray | null,
    elementAtSourceIndex: (sourceIndex: number) => string,
) {
    if (bondCount <= 0) return;
    const bondA = readColumn('bond_atom_a', UNSIGNED_INT_DTYPES) as Uint8Array | Uint16Array | Uint32Array | null;
    const bondB = readColumn('bond_atom_b', UNSIGNED_INT_DTYPES) as Uint8Array | Uint16Array | Uint32Array | null;
    if (!bondA || !bondB || bondA.length !== bondCount || bondB.length !== bondCount) {
        throw new Error('Invalid binary topology bond columns.');
    }
    const rawOrders = readColumn('bond_order', ['u1']) as Uint8Array | null;
    if (rawOrders && rawOrders.length !== bondCount) {
        throw new Error('Invalid binary topology bond order column.');
    }

    const orders = new Int8Array(bondCount);
    const flags = new Uint16Array(bondCount);
    for (let i = 0; i < bondCount; i++) {
        const a = bondA[i];
        const b = bondB[i];
        if (a >= atomCount || b >= atomCount) {
            throw new Error('Binary topology bond index out of range.');
        }
        let flag = (isMetal(ElementSymbol(elementAtSourceIndex(a))) || isMetal(ElementSymbol(elementAtSourceIndex(b))))
            ? BondType.Flag.MetallicCoordination
            : BondType.Flag.Covalent;
        const encoded = rawOrders ? rawOrders[i] : 1;
        if (encoded === AROMATIC_ORDER) {
            orders[i] = 1;
            flag |= BondType.Flag.Aromatic;
        } else {
            orders[i] = encoded >= 1 && encoded <= 4 ? encoded : 1;
        }
        flags[i] = flag;
    }

    if (bondsComplete === true) {
        setIndexPairBonds(model, atomCount, bondA, bondB, orders, flags);
        return;
    }

    const { invertedIndex } = Model.getInvertedAtomSourceIndex(model);
    if (bondsComplete !== false && isExhaustiveTopologyBonds(model, bondCount, bondA, bondB, invertedIndex)) {
        setIndexPairBonds(model, atomCount, bondA, bondB, orders, flags);
        return;
    }

    const residueIndex = model.atomicHierarchy.residueAtomSegments.index;
    const entries: StructConn.Entry[] = new Array(bondCount);
    const residueCantorPairs = new Set<number>();
    for (let i = 0; i < bondCount; i++) {
        const atomIndexA = invertedIndex[bondA[i]];
        const atomIndexB = invertedIndex[bondB[i]];
        const resA = residueIndex[atomIndexA];
        const resB = residueIndex[atomIndexB];
        if (resA !== resB) {
            residueCantorPairs.add(sortedCantorPairing(resA, resB));
        }
        entries[i] = {
            rowIndex: i,
            distance: 0,
            order: orders[i],
            flags: flags[i],
            partnerA: { residueIndex: resA, atomIndex: atomIndexA, symmetry: '1_555' },
            partnerB: { residueIndex: resB, atomIndex: atomIndexB, symmetry: '1_555' },
        };
    }
    StructConn.Provider.set(model, {
        data: Table.ofPartialColumns(mmCIF_Schema.struct_conn, {}, bondCount),
        byAtomIndex: StructConn.getAtomIndexFromEntries(entries),
        residueCantorPairs,
        entries,
    });
}

interface ResidueSegmentation {
    atomResOrdinal: Int32Array;
    resFirstAtom: number[];
    hasNonContiguousResidues: boolean;
    label_atom_id: Column<string>;
}

/** Group atoms into residues and disambiguate duplicate intra-residue atom names without altLoc. */
function segmentResidues(
    atomCount: number,
    hasExplicitResIndex: boolean,
    auth_atom_id: Column<string>,
    auth_comp_id: Column<string>,
    explicitChain: Column<string>,
    residueIndexColumn: Column<number>,
    auth_seq_id: Column<number>,
    pdbx_PDB_ins_code: Column<string>,
    label_alt_id: Column<string>,
): ResidueSegmentation {
    const atomResOrdinal = new Int32Array(atomCount);
    const resFirstAtom: number[] = [];
    let hasNonContiguousResidues = false;
    let duplicateAtomIds: string[] | null = null;

    const seenExplicitRes = hasExplicitResIndex ? new Map<string, number>() : null;
    const singleResAtomCounts = new Map<string, number>();
    let perResAtomCounts: Map<number, Map<string, number>> | null = null;
    let currR = -1;
    let prevResIdx = -1;
    let prevRawChain = '';
    let prevSeqId = 0;
    let prevInsCode = '';
    let prevCompId = '';

    for (let i = 0; i < atomCount; i++) {
        const rawChain = explicitChain.value(i);
        const resIdx = residueIndexColumn.value(i);
        const seqId = auth_seq_id.value(i);
        const insCode = pdbx_PDB_ins_code.value(i);
        const compId = auth_comp_id.value(i);
        if (
            i === 0
            || resIdx !== prevResIdx
            || rawChain !== prevRawChain
            || seqId !== prevSeqId
            || insCode !== prevInsCode
            || (!hasExplicitResIndex && compId !== prevCompId)
        ) {
            const resKey = seenExplicitRes ? `${rawChain}\0${resIdx}\0${seqId}\0${insCode}` : '';
            const existingR = seenExplicitRes?.get(resKey);
            if (existingR !== undefined) {
                if (!hasNonContiguousResidues) {
                    hasNonContiguousResidues = true;
                    perResAtomCounts = new Map();
                    for (let prevI = 0; prevI < i; prevI++) {
                        const rOrd = atomResOrdinal[prevI];
                        let m = perResAtomCounts.get(rOrd);
                        if (!m) {
                            m = new Map();
                            perResAtomCounts.set(rOrd, m);
                        }
                        const prevAlt = label_alt_id.value(prevI);
                        if (prevAlt === '') {
                            const prevLabel = duplicateAtomIds ? duplicateAtomIds[prevI] : auth_atom_id.value(prevI);
                            m.set(prevLabel, m.get(prevLabel) ?? 0);
                        }
                    }
                }
                currR = existingR;
            } else {
                currR = resFirstAtom.length;
                resFirstAtom.push(i);
                seenExplicitRes?.set(resKey, currR);
                if (perResAtomCounts) perResAtomCounts.set(currR, new Map());
                else singleResAtomCounts.clear();
            }
            prevResIdx = resIdx;
            prevRawChain = rawChain;
            prevSeqId = seqId;
            prevInsCode = insCode;
            prevCompId = compId;
        }
        atomResOrdinal[i] = currR;

        const activeCounts = perResAtomCounts ? perResAtomCounts.get(currR)! : singleResAtomCounts;
        let atomName = auth_atom_id.value(i);
        const altId = label_alt_id.value(i);
        if (altId === '') {
            if (activeCounts.has(atomName)) {
                let nextCount = activeCounts.get(atomName)! + 1;
                let candidate = `${atomName}_${nextCount}`;
                while (activeCounts.has(candidate)) {
                    nextCount++;
                    candidate = `${atomName}_${nextCount}`;
                }
                activeCounts.set(atomName, nextCount);
                activeCounts.set(candidate, 0);
                if (!duplicateAtomIds) {
                    duplicateAtomIds = new Array<string>(atomCount);
                    for (let j = 0; j < i; j++) duplicateAtomIds[j] = auth_atom_id.value(j);
                }
                atomName = candidate;
            } else {
                activeCounts.set(atomName, 0);
            }
        }
        if (duplicateAtomIds) duplicateAtomIds[i] = atomName;
    }

    return {
        atomResOrdinal,
        resFirstAtom,
        hasNonContiguousResidues,
        label_atom_id: duplicateAtomIds ? Column.ofStringArray(duplicateAtomIds) : auth_atom_id,
    };
}

/** Infer per-residue MoleculeTypes and build the chemical component table, demoting isolated ribose HETATMs. */
function inferResidueComponents(
    atomCount: number,
    segmentation: ResidueSegmentation,
    auth_atom_id: Column<string>,
    auth_comp_id: Column<string>,
    explicitChain: Column<string>,
    group_PDB: Column<'ATOM' | 'HETATM'>,
    hasHetatm: boolean,
) {
    const { atomResOrdinal, resFirstAtom, hasNonContiguousResidues } = segmentation;
    const resCount = resFirstAtom.length;
    let componentBuilder: ComponentBuilder;
    let compStartAtRes: ArrayLike<number>;
    if (!hasNonContiguousResidues) {
        componentBuilder = new ComponentBuilder(Column.ofIntArray(atomResOrdinal), auth_atom_id);
        compStartAtRes = resFirstAtom;
    } else {
        // Group split residue blocks (e.g. MOL2 files listing all hydrogens before heavy atoms)
        // so ComponentBuilder sees every atom of each residue when inferring polymer types.
        const resAtomCounts = new Int32Array(resCount);
        for (let i = 0; i < atomCount; i++) resAtomCounts[atomResOrdinal[i]]++;
        const resGroupOffsets = new Int32Array(resCount);
        for (let r = 1; r < resCount; r++) resGroupOffsets[r] = resGroupOffsets[r - 1] + resAtomCounts[r - 1];
        const writeCursor = resGroupOffsets.slice();
        const groupedAtoms = new Int32Array(atomCount);
        const groupedResOrd = new Int32Array(atomCount);
        for (let i = 0; i < atomCount; i++) {
            const r = atomResOrdinal[i];
            const pos = writeCursor[r]++;
            groupedAtoms[pos] = i;
            groupedResOrd[pos] = r;
        }
        componentBuilder = new ComponentBuilder(
            Column.ofIntArray(groupedResOrd),
            Column.ofLambda({
                value: row => auth_atom_id.value(groupedAtoms[row]),
                rowCount: atomCount,
                schema: Column.Schema.str,
                areValuesEqual: (a, b) => auth_atom_id.areValuesEqual(groupedAtoms[a], groupedAtoms[b]),
            }),
        );
        compStartAtRes = resGroupOffsets;
    }

    const resMolTypes = new Array<MoleculeType>(resCount);
    for (let r = 0; r < resCount; r++) {
        const compId = auth_comp_id.value(resFirstAtom[r]);
        resMolTypes[r] = getMoleculeType(componentBuilder.add(compId, compStartAtRes[r]).type, compId);
    }

    // Isolated HETATM ribose cofactors/ligands (e.g. NEC, SAM, SAH, NAD, FAD, COA)
    // match Mol*'s RNA sugar-atom heuristic despite not sitting in a nucleic strand.
    const demotedNonPolymers = new Set<string>();
    if (hasHetatm) {
        const genuineNucleicComps = new Set<string>();
        const nonPolymerType = getMoleculeType('non-polymer', 'LIG');
        const wasNucleic = resMolTypes.map(mt => isNucleic(mt));
        for (let r = 0; r < resCount; r++) {
            if (!wasNucleic[r]) continue;
            const start = resFirstAtom[r];
            const compId = auth_comp_id.value(start);
            if (group_PDB.value(start) !== 'HETATM' || PolymerNames.has(compId)) {
                genuineNucleicComps.add(compId);
                continue;
            }
            const chain = explicitChain.value(start);
            const prevSameChainNucleic = r > 0
                && explicitChain.value(resFirstAtom[r - 1]) === chain
                && wasNucleic[r - 1];
            const nextSameChainNucleic = r + 1 < resCount
                && explicitChain.value(resFirstAtom[r + 1]) === chain
                && wasNucleic[r + 1];
            if (prevSameChainNucleic || nextSameChainNucleic) {
                genuineNucleicComps.add(compId);
            } else {
                resMolTypes[r] = nonPolymerType;
                demotedNonPolymers.add(compId);
            }
        }
        for (const compId of genuineNucleicComps) demotedNonPolymers.delete(compId);
    }

    let chemCompTable = componentBuilder.getChemCompTable();
    if (demotedNonPolymers.size > 0) {
        const overriddenTypes = new Array(chemCompTable._rowCount);
        for (let i = 0; i < chemCompTable._rowCount; i++) {
            const cid = chemCompTable.id.value(i);
            overriddenTypes[i] = demotedNonPolymers.has(cid) ? 'non-polymer' : chemCompTable.type.value(i);
        }
        chemCompTable = Table.ofPartialColumns(BasicSchema.chem_comp, {
            id: chemCompTable.id,
            name: chemCompTable.name,
            type: Column.ofStringAliasArray(overriddenTypes),
            mon_nstd_flag: chemCompTable.mon_nstd_flag,
        }, chemCompTable._rowCount);
    }

    return { resMolTypes, chemCompTable };
}

/** Assign per-atom chain/asym IDs, entity IDs, and sequential label_seq_id columns. */
function assignChainsAndEntities(
    atomCount: number,
    atomResOrdinal: Int32Array,
    resFirstAtom: number[],
    resMolTypes: MoleculeType[],
    explicitChainNames: string[],
    explicitChain: Column<string>,
    residueIndexColumn: Column<number>,
    auth_seq_id: Column<number>,
    pdbx_PDB_ins_code: Column<string>,
    auth_comp_id: Column<string>,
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

    let currentPolymerAutoChain = '';
    let nonPolymerAutoChain = '';
    const entityChainSeqCounts = new Map<string, number>();
    const explicitChainPolymerKinds = new Map<string, PolymerKind>();
    const explicitChainAltAsym = new Map<string, string>();
    let prevResIdx = -1;
    let prevRawChain = '';
    let prevSeqId = 0;
    let prevInsCode = '';
    let prevPolymerKind: PolymerKind = 'none';

    for (let r = 0; r < resCount; r++) {
        const start = resFirstAtom[r];
        const rawChain = explicitChain.value(start);
        const resIdx = residueIndexColumn.value(start);
        const seqId = auth_seq_id.value(start);
        const insCode = pdbx_PDB_ins_code.value(start);
        const compId = auth_comp_id.value(start);
        const moleculeType = resMolTypes[r];
        const polymerKind = getPolymerKind(moleculeType);

        let authAsym = rawChain;
        let labelAsym = rawChain;
        if (rawChain !== '') {
            if (polymerKind !== 'none') {
                const existingKind = explicitChainPolymerKinds.get(rawChain);
                if (!existingKind) {
                    explicitChainPolymerKinds.set(rawChain, polymerKind);
                } else if (existingKind !== polymerKind) {
                    const altKey = `${rawChain}\0${polymerKind}`;
                    let alt = explicitChainAltAsym.get(altKey);
                    if (!alt) {
                        alt = nextGeneratedChain();
                        explicitChainAltAsym.set(altKey, alt);
                    }
                    labelAsym = alt;
                }
            }
        } else if (polymerKind !== 'none') {
            const seqReset = resIdx !== prevResIdx && (
                seqId < prevSeqId || (seqId === prevSeqId && insCode === prevInsCode)
            );
            const startNewPolymerChain = currentPolymerAutoChain === ''
                || prevRawChain !== ''
                || polymerKind !== prevPolymerKind
                || seqReset;
            if (startNewPolymerChain) currentPolymerAutoChain = nextGeneratedChain();
            authAsym = currentPolymerAutoChain;
            labelAsym = currentPolymerAutoChain;
        } else {
            if (nonPolymerAutoChain === '') nonPolymerAutoChain = nextGeneratedChain();
            authAsym = nonPolymerAutoChain;
            labelAsym = nonPolymerAutoChain;
        }

        const entityId = entityBuilder.getEntityId(compId, moleculeType, labelAsym);
        const seqBucketKey = `${entityId}\0${labelAsym}`;
        const labelSeqId = (entityChainSeqCounts.get(seqBucketKey) ?? 0) + 1;
        entityChainSeqCounts.set(seqBucketKey, labelSeqId);

        resEntityId[r] = entityId;
        resAuthAsym[r] = authAsym;
        resLabelAsym[r] = labelAsym;
        resLabelSeqId[r] = labelSeqId;

        prevResIdx = resIdx;
        prevRawChain = rawChain;
        prevSeqId = seqId;
        prevInsCode = insCode;
        prevPolymerKind = polymerKind;
    }

    const entityIds = new Array<string>(atomCount);
    const authAsymIds = new Array<string>(atomCount);
    const labelAsymIds = new Array<string>(atomCount);
    const labelSeqIds = new Int32Array(atomCount);
    for (let i = 0; i < atomCount; i++) {
        const r = atomResOrdinal[i];
        entityIds[i] = resEntityId[r];
        authAsymIds[i] = resAuthAsym[r];
        labelAsymIds[i] = resLabelAsym[r];
        labelSeqIds[i] = resLabelSeqId[r];
    }

    return {
        entityBuilder,
        auth_asym_id: Column.ofStringArray(authAsymIds),
        label_asym_id: Column.ofStringArray(labelAsymIds),
        label_seq_id: Column.ofIntArray(labelSeqIds),
        label_entity_id: Column.ofStringArray(entityIds),
    };
}

export async function trajectoryFromColumnarTopology(bytes: Uint8Array, ctx: RuntimeContext) {
    const { header, readColumn } = decodeContainer(bytes);
    const atomCount = header.atom_count;
    if (!Number.isInteger(atomCount) || atomCount <= 0) {
        throw new Error('Binary topology must contain at least one atom.');
    }
    const scalars = header.scalars || {};

    function stringColumn(tableKey: string, colKey: string, fallback: string): Column<string> {
        const rawTable = header.strings[tableKey];
        if (rawTable !== undefined && (!Array.isArray(rawTable) || rawTable.length === 0)) {
            throw new Error(`Invalid string table '${tableKey}'.`);
        }
        const table = rawTable
            ? rawTable.map(entry => sanitizeTopologyString(entry, fallback))
            : [fallback];
        const codes = readColumn(colKey, UNSIGNED_INT_DTYPES) as Uint8Array | Uint16Array | Uint32Array | null;
        if (!codes) return Column.ofConst(table[0] ?? fallback, atomCount, Column.Schema.str);
        if (codes.length !== atomCount) throw new Error(`Invalid topology column length for '${colKey}'.`);
        for (let i = 0; i < codes.length; i++) {
            if (codes[i] >= table.length) throw new Error(`Invalid string index in '${colKey}'.`);
        }
        return Column.ofLambda({
            value: row => table[codes[row]],
            rowCount: atomCount,
            schema: Column.Schema.str,
            areValuesEqual: (rowA, rowB) => codes[rowA] === codes[rowB],
        });
    }

    function intColumn(colKey: string, fallback: number): Column<number> {
        const arr = readColumn(colKey, INT_DTYPES) as IntColumnArray | null;
        if (arr && arr.length !== atomCount) throw new Error(`Invalid \`${colKey}\` column length.`);
        if (!arr && !Number.isInteger(fallback)) throw new Error(`Invalid scalar fallback for '${colKey}'.`);
        return arr ? Column.ofIntArray(arr) : Column.ofConst(fallback, atomCount, Column.Schema.int);
    }

    function floatColumn(colKey: string, fallback: number): Column<number> {
        const arr = readColumn(colKey, FLOAT_DTYPES) as Float32Array | null;
        if (arr && arr.length !== atomCount) throw new Error(`Invalid \`${colKey}\` column length.`);
        return arr ? Column.ofFloatArray(arr) : Column.ofConst(fallback, atomCount, Column.Schema.float);
    }

    const auth_atom_id = stringColumn('atom_names', 'atom_name', 'X');
    const auth_comp_id = stringColumn('comp_ids', 'comp_id', 'UNK');
    const explicitChain = stringColumn('chain_ids', 'chain_id', '');
    const label_alt_id = stringColumn('alt_ids', 'alt_id', '');
    const pdbx_PDB_ins_code = stringColumn('ins_codes', 'ins_code', '');
    const group_PDB = stringColumn('record_types', 'record_type', 'ATOM') as Column<'ATOM' | 'HETATM'>;
    const rawElement = stringColumn('elements', 'element', '');
    const auth_seq_id = intColumn('seq_id', scalars.seq_id ?? 1);
    const hasExplicitResIndex = Boolean(header.columns.residue_index);
    const residueIndexColumn = intColumn('residue_index', scalars.residue_index ?? 0);

    const elemTable = header.strings.elements;
    const allElementsKnown = Array.isArray(elemTable)
        && elemTable.length > 0
        && elemTable.every(symbol => typeof symbol === 'string' && sanitizeTopologyString(symbol, '').length > 0);
    const type_symbol = allElementsKnown ? rawElement : Column.ofStringArray(
        Array.from({ length: atomCount }, (_, i) =>
            rawElement.value(i) || guessElementSymbolString(auth_atom_id.value(i), auth_comp_id.value(i))),
    );

    const segmentation = segmentResidues(
        atomCount, hasExplicitResIndex, auth_atom_id, auth_comp_id, explicitChain,
        residueIndexColumn, auth_seq_id, pdbx_PDB_ins_code, label_alt_id,
    );
    const { resMolTypes, chemCompTable } = inferResidueComponents(
        atomCount, segmentation, auth_atom_id, auth_comp_id,
        explicitChain, group_PDB, (header.strings.record_types || []).includes('HETATM'),
    );
    const { entityBuilder, auth_asym_id, label_asym_id, label_seq_id, label_entity_id } = assignChainsAndEntities(
        atomCount, segmentation.atomResOrdinal, segmentation.resFirstAtom, resMolTypes,
        header.strings.chain_ids || [], explicitChain, residueIndexColumn,
        auth_seq_id, pdbx_PDB_ins_code, auth_comp_id,
    );

    const zeroCoord = Column.ofConst(0, atomCount, Column.Schema.coord);
    const atom_site = Table.ofPartialColumns(BasicSchema.atom_site, {
        auth_asym_id,
        auth_atom_id,
        auth_comp_id,
        auth_seq_id,
        B_iso_or_equiv: floatColumn('b_factor', 0),
        Cartn_x: zeroCoord,
        Cartn_y: zeroCoord,
        Cartn_z: zeroCoord,
        group_PDB,
        id: Column.range(1, atomCount),
        label_alt_id,
        label_asym_id,
        label_atom_id: segmentation.label_atom_id,
        label_comp_id: auth_comp_id,
        label_seq_id,
        label_entity_id,
        occupancy: floatColumn('occupancy', 1),
        type_symbol,
        pdbx_PDB_ins_code,
        pdbx_formal_charge: intColumn('formal_charge', 0),
        pdbx_PDB_model_num: Column.ofConst(1, atomCount, Column.Schema.int),
    }, atomCount);

    const basic = createBasic({
        entity: entityBuilder.getEntityTable(),
        chem_comp: chemCompTable,
        atom_site,
    });
    const format: ModelFormat = { kind: TOPOLOGY_FORMAT, name: 'Anymol Topology', data: header };
    const models = await createModels(basic, format, ctx);
    if (models.frameCount > 0 && header.bond_count > 0) {
        attachTopologyBonds(
            models.representative,
            atomCount,
            header.bond_count,
            header.bonds_complete,
            readColumn,
            index => type_symbol.value(index),
        );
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
