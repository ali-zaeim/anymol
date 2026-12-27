// Pure binary codecs and file-format metadata shared across browser, Node workers, and tests.

export type Bytes = ArrayBuffer | ArrayBufferView | (ArrayLike<number> & { byteLength?: undefined });

export type FrameEncoding =
    | { encoding?: 'float32'; atom_count: number }
    | { encoding: 'uint16'; atom_count: number; origin: [number, number, number]; scale: number };

export type FileRole = 'structure' | 'topology' | 'trajectory';

export interface FormatRule {
    readonly role: FileRole;
    readonly publicFormat: string;
    readonly parserFormat: string;
    readonly binary: boolean;
}

function rule(role: FileRole, publicFormat: string, binary = false): FormatRule {
    return {
        role,
        publicFormat,
        parserFormat: publicFormat === 'bcif' ? 'mmcif' : publicFormat,
        binary,
    };
}

export const FORMAT_BY_SUFFIX: Readonly<Record<string, FormatRule>> = {
    '.pdb': rule('structure', 'pdb'),
    '.ent': rule('structure', 'pdb'),
    '.pdbqt': rule('structure', 'pdbqt'),
    '.pqr': rule('structure', 'pqr'),
    '.cif': rule('structure', 'mmcif'),
    '.mmcif': rule('structure', 'mmcif'),
    '.mcif': rule('structure', 'mmcif'),
    '.bcif': rule('structure', 'bcif', true),
    '.gro': rule('structure', 'gro'),
    '.xyz': rule('structure', 'xyz'),
    '.mol': rule('structure', 'mol'),
    '.sdf': rule('structure', 'sdf'),
    '.sd': rule('structure', 'sdf'),
    '.mol2': rule('structure', 'mol2'),
    '.psf': rule('topology', 'psf'),
    '.prmtop': rule('topology', 'prmtop'),
    '.parm7': rule('topology', 'prmtop'),
    '.top': rule('topology', 'top'),
    '.dcd': rule('trajectory', 'dcd', true),
    '.xtc': rule('trajectory', 'xtc', true),
    '.trr': rule('trajectory', 'trr', true),
    '.nc': rule('trajectory', 'nctraj', true),
    '.nctraj': rule('trajectory', 'nctraj', true),
};

export function toUint8Array(value: Bytes): Uint8Array {
    if (value instanceof Uint8Array) return value;
    if (value instanceof ArrayBuffer) return new Uint8Array(value);
    if (ArrayBuffer.isView(value)) {
        return new Uint8Array(value.buffer, value.byteOffset, value.byteLength);
    }
    return new Uint8Array(value);
}

export function hasBytes(value: Bytes | undefined): boolean {
    return !!value && toUint8Array(value).byteLength > 0;
}

export function bytesToFloat32Array(value: Bytes): Float32Array {
    const bytes = toUint8Array(value);
    if (bytes.byteLength % Float32Array.BYTES_PER_ELEMENT !== 0) {
        throw new Error(`Coordinate byte length ${bytes.byteLength} is not float32-aligned.`);
    }
    const start = bytes.byteOffset;
    if (start % Float32Array.BYTES_PER_ELEMENT === 0) {
        return new Float32Array(bytes.buffer, start, bytes.byteLength / Float32Array.BYTES_PER_ELEMENT);
    }
    return new Float32Array(bytes.buffer.slice(start, start + bytes.byteLength));
}

const MAX_SAFE_ORIGIN = 2 ** 53 - 65536;

export function decodeCoordinates(content: FrameEncoding, value: Bytes, target?: Float32Array): Float32Array {
    if (content.encoding !== 'uint16') {
        const coords = bytesToFloat32Array(value);
        if (target && target.length === coords.length) {
            target.set(coords);
            return target;
        }
        return coords;
    }
    const rawBytes = toUint8Array(value);
    const count = content.atom_count;
    const { origin, scale } = content;
    if (
        !Number.isInteger(count)
        || count < 0
        || rawBytes.byteLength !== count * 6
        || !Array.isArray(origin)
        || origin.length !== 3
        || !Number.isFinite(origin[0]) || Math.abs(origin[0]) > MAX_SAFE_ORIGIN
        || !Number.isFinite(origin[1]) || Math.abs(origin[1]) > MAX_SAFE_ORIGIN
        || !Number.isFinite(origin[2]) || Math.abs(origin[2]) > MAX_SAFE_ORIGIN
        || typeof scale !== 'number'
        || !Number.isFinite(scale)
        || scale <= 0
    ) {
        throw new Error('Invalid quantized coordinate frame.');
    }
    const bytes = rawBytes.byteOffset % Uint16Array.BYTES_PER_ELEMENT === 0 ? rawBytes : rawBytes.slice();
    const steps = new Uint16Array(bytes.buffer, bytes.byteOffset, count * 3);
    const coordinates = (target && target.length === count * 3) ? target : new Float32Array(count * 3);
    const b0 = origin[0];
    const b1 = origin[1];
    const b2 = origin[2];
    const n2 = count * 2;
    const n3 = count * 3;
    let i = 0;
    const end0 = count - (count & 3);
    for (; i < end0; i += 4) {
        coordinates[i] = (b0 + steps[i]) * scale;
        coordinates[i + 1] = (b0 + steps[i + 1]) * scale;
        coordinates[i + 2] = (b0 + steps[i + 2]) * scale;
        coordinates[i + 3] = (b0 + steps[i + 3]) * scale;
    }
    for (; i < count; i++) coordinates[i] = (b0 + steps[i]) * scale;
    i = count;
    const end1 = n2 - ((n2 - count) & 3);
    for (; i < end1; i += 4) {
        coordinates[i] = (b1 + steps[i]) * scale;
        coordinates[i + 1] = (b1 + steps[i + 1]) * scale;
        coordinates[i + 2] = (b1 + steps[i + 2]) * scale;
        coordinates[i + 3] = (b1 + steps[i + 3]) * scale;
    }
    for (; i < n2; i++) coordinates[i] = (b1 + steps[i]) * scale;
    i = n2;
    const end2 = n3 - ((n3 - n2) & 3);
    for (; i < end2; i += 4) {
        coordinates[i] = (b2 + steps[i]) * scale;
        coordinates[i + 1] = (b2 + steps[i + 1]) * scale;
        coordinates[i + 2] = (b2 + steps[i + 2]) * scale;
        coordinates[i + 3] = (b2 + steps[i + 3]) * scale;
    }
    for (; i < n3; i++) coordinates[i] = (b2 + steps[i]) * scale;
    return coordinates;
}

// --- AMTP v1 binary columnar topology encoder ---

export const TOPOLOGY_FORMAT = 'anymol-topology';
export const AMTP_MAGIC = 0x50544d41; // "AMTP" little-endian
export const AMTP_VERSION = 1;

export type DtypeCode = 'u1' | 'u2' | 'u4' | 'i2' | 'i4' | 'f4';
type TypedColumn = Uint8Array | Uint16Array | Uint32Array | Int16Array | Int32Array | Float32Array;

interface EncodedColumn {
    readonly dtype: DtypeCode;
    readonly data: TypedColumn;
}

function uintArrayForMax(length: number, maxValue: number): EncodedColumn {
    if (maxValue <= 0xff) return { dtype: 'u1', data: new Uint8Array(length) };
    if (maxValue <= 0xffff) return { dtype: 'u2', data: new Uint16Array(length) };
    return { dtype: 'u4', data: new Uint32Array(length) };
}

function normalizeElementSymbol(cleaned: string): string {
    const upper = cleaned.toUpperCase();
    return (upper === 'DUMMY' || upper === 'VS') ? 'X' : upper;
}

function uppercaseString(cleaned: string): string {
    return cleaned.toUpperCase();
}

function encodeStringColumn(
    values: readonly string[],
    fallback: string,
    transform?: (cleaned: string) => string,
): { table: string[]; column: EncodedColumn | null } {
    const n = values.length;
    if (n === 0) return { table: [fallback], column: null };
    const rawToCode = new Map<string | undefined, number>();
    const cleanedToCode = new Map<string, number>();
    const unique: string[] = [];
    let codes: Uint8Array | Uint16Array | Uint32Array = new Uint8Array(n);
    let maxCap = 256;
    let prevRaw: string | undefined;
    let prevCode = 0;

    for (let i = 0; i < n; i++) {
        const raw = values[i];
        if (i > 0 && raw === prevRaw) {
            codes[i] = prevCode;
            continue;
        }
        let code = rawToCode.get(raw);
        if (code === undefined) {
            let cleaned = raw ?? '';
            if (cleaned.indexOf('\0') !== -1) cleaned = cleaned.replace(/\0/g, '');
            cleaned = cleaned.trim();
            if (cleaned.length > 0 && transform) cleaned = transform(cleaned);
            if (cleaned.length === 0) cleaned = fallback;
            code = cleanedToCode.get(cleaned);
            if (code === undefined) {
                code = unique.length;
                if (code === maxCap) {
                    const next = maxCap === 256 ? new Uint16Array(n) : new Uint32Array(n);
                    next.set(codes.subarray(0, i));
                    codes = next;
                    maxCap = maxCap === 256 ? 65536 : 0x100000000;
                }
                cleanedToCode.set(cleaned, code);
                unique.push(cleaned);
            }
            rawToCode.set(raw, code);
        }
        codes[i] = code;
        prevRaw = raw;
        prevCode = code;
    }
    if (unique.length <= 1) {
        return { table: unique.length === 1 ? unique : [fallback], column: null };
    }
    let isSorted = true;
    for (let i = 1; i < unique.length; i++) {
        if (unique[i - 1] > unique[i]) {
            isSorted = false;
            break;
        }
    }
    const dtype: DtypeCode = maxCap === 256 ? 'u1' : maxCap === 65536 ? 'u2' : 'u4';
    if (isSorted) {
        return { table: unique, column: { dtype, data: codes } };
    }
    const sorted = [...unique].sort();
    const remap = maxCap === 256
        ? new Uint8Array(unique.length)
        : maxCap === 65536
            ? new Uint16Array(unique.length)
            : new Uint32Array(unique.length);
    const sortedSlot = new Map<string, number>();
    for (let i = 0; i < sorted.length; i++) sortedSlot.set(sorted[i], i);
    for (let i = 0; i < unique.length; i++) remap[i] = sortedSlot.get(unique[i])!;
    for (let i = 0; i < n; i++) codes[i] = remap[codes[i]];
    return { table: sorted, column: { dtype, data: codes } };
}

function encodeSignedIntColumn(values: Int32Array): { scalar?: number; column: EncodedColumn | null } {
    const n = values.length;
    if (n === 0) return { column: null };
    let min = values[0];
    let max = values[0];
    for (let i = 1; i < n; i++) {
        const v = values[i];
        if (v < min) min = v;
        else if (v > max) max = v;
    }
    if (min === max) return { scalar: min, column: null };
    if (min >= -32768 && max <= 32767) {
        const data = new Int16Array(n);
        data.set(values);
        return { column: { dtype: 'i2', data } };
    }
    return { column: { dtype: 'i4', data: values } };
}

function encodeUnsignedIntColumn(values: Uint32Array): { scalar?: number; column: EncodedColumn | null } {
    const n = values.length;
    if (n === 0) return { column: null };
    let min = values[0];
    let max = values[0];
    for (let i = 1; i < n; i++) {
        const v = values[i];
        if (v < min) min = v;
        else if (v > max) max = v;
    }
    if (min === max) return { scalar: min, column: null };
    if (max <= 0xff) {
        const data = new Uint8Array(n);
        data.set(values);
        return { column: { dtype: 'u1', data } };
    }
    if (max <= 0xffff) {
        const data = new Uint16Array(n);
        data.set(values);
        return { column: { dtype: 'u2', data } };
    }
    return { column: { dtype: 'u4', data: values } };
}

function encodeFloatColumnWithDefault(values: Float32Array, defaultValue: number): EncodedColumn | null {
    const n = values.length;
    let hasNonFinite = false;
    let hasNonDefault = false;
    for (let i = 0; i < n; i++) {
        const v = values[i];
        if (!Number.isFinite(v)) {
            hasNonFinite = true;
        } else if (v !== defaultValue) {
            hasNonDefault = true;
        }
    }
    if (!hasNonDefault) return null;
    if (!hasNonFinite) return { dtype: 'f4', data: values };
    const clean = new Float32Array(n);
    for (let i = 0; i < n; i++) {
        const v = values[i];
        clean[i] = Number.isFinite(v) ? v : defaultValue;
    }
    return { dtype: 'f4', data: clean };
}

function hasNotVal(arr: ArrayLike<number>, value: number): boolean {
    for (let i = 0, n = arr.length; i < n; i++) {
        if (arr[i] !== value) return true;
    }
    return false;
}

function bondOrderRank(order: number): number {
    if (order === 15) return 5;
    return order >= 2 && order <= 4 ? order : 1;
}

function normalizeBondOrder(order: number): number {
    if (order === 15) return 15;
    return order >= 1 && order <= 4 ? order : 1;
}

export interface TopologyInput {
    readonly atomCount: number;
    readonly atomNames: readonly string[];
    readonly compIds: readonly string[];
    readonly seqIds: Int32Array;
    readonly residueIndices: Uint32Array;
    readonly chainIds?: readonly string[];
    readonly elements?: readonly string[];
    readonly altIds?: readonly string[];
    readonly insCodes?: readonly string[];
    readonly recordTypes?: readonly string[];
    readonly occupancies?: Float32Array;
    readonly bFactors?: Float32Array;
    readonly formalCharges?: Int32Array;
    readonly bondAtomA?: Uint32Array;
    readonly bondAtomB?: Uint32Array;
    readonly bondOrders?: Uint8Array;
    readonly bondsComplete?: boolean;
}

export function packRawTopology(options: {
    atomCount: number;
    bondCount?: number;
    bondsComplete?: boolean;
    strings?: Record<string, string[]>;
    scalars?: Record<string, number>;
    columns?: Record<string, EncodedColumn>;
}): Uint8Array {
    const {
        atomCount,
        bondCount = 0,
        bondsComplete,
        strings = {},
        scalars = {},
        columns = {},
    } = options;
    const chunks: Uint8Array[] = [];
    const columnSpecs: Record<string, { dtype: DtypeCode; offset: number; byte_length: number }> = {};
    let bodyLength = 0;
    for (const [name, { dtype, data }] of Object.entries(columns)) {
        const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        columnSpecs[name] = { dtype, offset: bodyLength, byte_length: bytes.byteLength };
        chunks.push(bytes);
        const pad = (-bytes.byteLength) & 3;
        if (pad) chunks.push(new Uint8Array(pad));
        bodyLength += bytes.byteLength + pad;
    }

    const headerObj: Record<string, unknown> = {
        atom_count: atomCount,
        bond_count: bondCount,
        strings,
        scalars,
        columns: columnSpecs,
    };
    if (bondsComplete !== undefined) headerObj.bonds_complete = bondsComplete;

    let headerBytes: Uint8Array = new TextEncoder().encode(JSON.stringify(headerObj));
    const headerPad = (-headerBytes.byteLength) & 3;
    if (headerPad) {
        const padded = new Uint8Array(headerBytes.byteLength + headerPad);
        padded.set(headerBytes);
        padded.fill(0x20, headerBytes.byteLength);
        headerBytes = padded;
    }

    const prefix = new Uint8Array(12);
    const dv = new DataView(prefix.buffer);
    dv.setUint32(0, AMTP_MAGIC, true);
    dv.setUint32(4, AMTP_VERSION, true);
    dv.setUint32(8, headerBytes.byteLength, true);

    const out = new Uint8Array(12 + headerBytes.byteLength + bodyLength);
    let offset = 0;
    for (const part of [prefix, headerBytes, ...chunks]) {
        out.set(part, offset);
        offset += part.byteLength;
    }
    return out;
}

export function packTopology(input: TopologyInput): Uint8Array {
    const { atomCount } = input;
    if (!Number.isInteger(atomCount) || atomCount <= 0) {
        throw new Error('Topology must contain at least one atom.');
    }
    if (
        input.atomNames.length !== atomCount
        || input.compIds.length !== atomCount
        || input.seqIds.length !== atomCount
        || input.residueIndices.length !== atomCount
    ) {
        throw new Error('Topology column lengths must match atomCount.');
    }

    const strings: Record<string, string[]> = {};
    const scalars: Record<string, number> = {};
    const columns: Record<string, EncodedColumn> = {};

    const addOptionalStrings = (
        tableKey: string,
        colKey: string,
        values: readonly string[] | undefined,
        fallback: string,
        omitDefault?: string,
        transform?: (cleaned: string) => string,
    ) => {
        if (!values) {
            if (omitDefault === undefined) strings[tableKey] = [fallback];
            return;
        }
        if (values.length !== atomCount) {
            throw new Error(`Topology column '${colKey}' length must match atomCount.`);
        }
        const encoded = encodeStringColumn(values, fallback, transform);
        if (omitDefault !== undefined && !encoded.column && encoded.table[0] === omitDefault) return;
        strings[tableKey] = encoded.table;
        if (encoded.column) columns[colKey] = encoded.column;
    };

    addOptionalStrings('atom_names', 'atom_name', input.atomNames, 'X');
    addOptionalStrings('comp_ids', 'comp_id', input.compIds, 'UNL');
    addOptionalStrings('elements', 'element', input.elements, '', undefined, normalizeElementSymbol);
    addOptionalStrings('chain_ids', 'chain_id', input.chainIds, '', '');
    addOptionalStrings('alt_ids', 'alt_id', input.altIds, '', '');
    addOptionalStrings('ins_codes', 'ins_code', input.insCodes, '', '');
    addOptionalStrings('record_types', 'record_type', input.recordTypes, 'ATOM', 'ATOM', uppercaseString);

    const seq = encodeSignedIntColumn(input.seqIds);
    if (seq.column) columns.seq_id = seq.column;
    else if (seq.scalar !== undefined) scalars.seq_id = seq.scalar;

    const resIdx = encodeUnsignedIntColumn(input.residueIndices);
    if (resIdx.column) columns.residue_index = resIdx.column;
    else if (resIdx.scalar !== undefined) scalars.residue_index = resIdx.scalar;

    if (input.occupancies) {
        if (input.occupancies.length !== atomCount) {
            throw new Error("Topology column 'occupancy' length must match atomCount.");
        }
        const occCol = encodeFloatColumnWithDefault(input.occupancies, 1);
        if (occCol) columns.occupancy = occCol;
    }
    if (input.bFactors) {
        if (input.bFactors.length !== atomCount) {
            throw new Error("Topology column 'b_factor' length must match atomCount.");
        }
        const bCol = encodeFloatColumnWithDefault(input.bFactors, 0);
        if (bCol) columns.b_factor = bCol;
    }
    if (input.formalCharges) {
        if (input.formalCharges.length !== atomCount) {
            throw new Error("Topology column 'formal_charge' length must match atomCount.");
        }
        const chg = encodeSignedIntColumn(input.formalCharges);
        if (chg.column) columns.formal_charge = chg.column;
        else if (chg.scalar !== undefined && chg.scalar !== 0) scalars.formal_charge = chg.scalar;
    }

    let bondCount = 0;
    if (input.bondAtomA && input.bondAtomB) {
        const rawA = input.bondAtomA;
        const rawB = input.bondAtomB;
        const rawCount = rawA.length;
        if (rawB.length !== rawCount) {
            throw new Error('Bond atom arrays must have the same length.');
        }
        const rawOrders = input.bondOrders;
        if (rawOrders && rawOrders.length !== rawCount) {
            throw new Error('Bond order array length must match bond count.');
        }
        if (rawCount > 0) {
            let outA: Uint32Array | null = null;
            let outB: Uint32Array | null = null;
            let outOrders: Uint8Array | null = null;
            let outLen = 0;

            if (rawCount === 1) {
                const a = rawA[0];
                const b = rawB[0];
                if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || a >= atomCount || b < 0 || b >= atomCount) {
                    throw new Error('Bond atom index out of range.');
                }
                if (a !== b) {
                    outLen = 1;
                    if (rawOrders) {
                        const norm = normalizeBondOrder(rawOrders[0]);
                        if (norm !== rawOrders[0]) {
                            outOrders = new Uint8Array([norm]);
                        }
                    }
                }
            } else {
                let cap = 16;
                const targetCap = rawCount * 2;
                while (cap < targetCap && cap < 0x40000000) cap <<= 1;
                const mask = cap - 1;
                const keysLo = new Uint32Array(cap);
                const keysHi = new Uint32Array(cap);
                const slotIdx = new Int32Array(cap);

                for (let i = 0; i < rawCount; i++) {
                    const a = rawA[i];
                    const b = rawB[i];
                    if (!Number.isInteger(a) || !Number.isInteger(b) || a < 0 || a >= atomCount || b < 0 || b >= atomCount) {
                        throw new Error('Bond atom index out of range.');
                    }
                    if (a === b) {
                        if (!outA) {
                            outA = new Uint32Array(rawCount);
                            outB = new Uint32Array(rawCount);
                            outA.set(rawA.subarray(0, outLen));
                            outB.set(rawB.subarray(0, outLen));
                            if (rawOrders && !outOrders) {
                                outOrders = new Uint8Array(rawCount);
                                outOrders.set(rawOrders.subarray(0, outLen));
                            }
                        }
                        continue;
                    }
                    const lo = a < b ? a : b;
                    const hi = a < b ? b : a;
                    let h = (Math.imul(lo, 0x9e3779b1) ^ Math.imul(hi, 0x85ebca6b)) & mask;
                    let existing = -1;
                    while (slotIdx[h] !== 0) {
                        if (keysLo[h] === lo && keysHi[h] === hi) {
                            existing = slotIdx[h] - 1;
                            break;
                        }
                        h = (h + 1) & mask;
                    }
                    if (existing >= 0) {
                        if (!outA) {
                            outA = new Uint32Array(rawCount);
                            outB = new Uint32Array(rawCount);
                            outA.set(rawA.subarray(0, outLen));
                            outB.set(rawB.subarray(0, outLen));
                            if (rawOrders && !outOrders) {
                                outOrders = new Uint8Array(rawCount);
                                outOrders.set(rawOrders.subarray(0, outLen));
                            }
                        }
                        if (outOrders && rawOrders) {
                            const cand = normalizeBondOrder(rawOrders[i]);
                            if (bondOrderRank(cand) > bondOrderRank(outOrders[existing])) {
                                outOrders[existing] = cand;
                            }
                        }
                        continue;
                    }
                    keysLo[h] = lo;
                    keysHi[h] = hi;
                    slotIdx[h] = outLen + 1;
                    if (outA && outB) {
                        outA[outLen] = a;
                        outB[outLen] = b;
                        if (outOrders && rawOrders) {
                            outOrders[outLen] = normalizeBondOrder(rawOrders[i]);
                        }
                    } else if (rawOrders) {
                        const rawOrd = rawOrders[i];
                        const norm = normalizeBondOrder(rawOrd);
                        if (outOrders) {
                            outOrders[outLen] = norm;
                        } else if (norm !== rawOrd) {
                            outOrders = new Uint8Array(rawCount);
                            outOrders.set(rawOrders.subarray(0, outLen));
                            outOrders[outLen] = norm;
                        }
                    }
                    outLen++;
                }
            }

            bondCount = outLen;
            if (bondCount > 0) {
                const finalA = outA ? outA.subarray(0, bondCount) : rawA;
                const finalB = outB ? outB.subarray(0, bondCount) : rawB;
                const finalOrders = outOrders ? outOrders.subarray(0, bondCount) : rawOrders;
                const maxAtom = atomCount - 1;
                if (maxAtom > 0xffff) {
                    columns.bond_atom_a = { dtype: 'u4', data: finalA };
                    columns.bond_atom_b = { dtype: 'u4', data: finalB };
                } else {
                    const colA = uintArrayForMax(bondCount, maxAtom);
                    const colB = uintArrayForMax(bondCount, maxAtom);
                    (colA.data as Uint8Array | Uint16Array | Uint32Array).set(finalA);
                    (colB.data as Uint8Array | Uint16Array | Uint32Array).set(finalB);
                    columns.bond_atom_a = colA;
                    columns.bond_atom_b = colB;
                }
                if (finalOrders && hasNotVal(finalOrders, 1)) {
                    columns.bond_order = { dtype: 'u1', data: finalOrders };
                }
            }
        }
    }

    return packRawTopology({
        atomCount,
        bondCount,
        bondsComplete: input.bondsComplete,
        strings,
        scalars,
        columns,
    });
}

