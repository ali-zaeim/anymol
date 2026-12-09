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

export function decodeCoordinates(content: FrameEncoding, value: Bytes): Float32Array {
    if (content.encoding !== 'uint16') return bytesToFloat32Array(value);
    let bytes = toUint8Array(value);
    const count = content.atom_count;
    const { origin, scale } = content;
    if (
        !Number.isInteger(count)
        || count < 0
        || bytes.byteLength !== count * 6
        || !Array.isArray(origin)
        || origin.length !== 3
        || !origin.every(v => Number.isFinite(v) && Math.abs(v) <= MAX_SAFE_ORIGIN)
        || typeof scale !== 'number'
        || !Number.isFinite(scale)
        || scale <= 0
    ) {
        throw new Error('Invalid quantized coordinate frame.');
    }
    if (bytes.byteOffset % Uint16Array.BYTES_PER_ELEMENT !== 0) bytes = bytes.slice();
    const steps = new Uint16Array(bytes.buffer, bytes.byteOffset, count * 3);
    const coordinates = new Float32Array(count * 3);
    for (let axis = 0; axis < 3; axis++) {
        const base = origin[axis];
        for (let i = axis * count, end = i + count; i < end; i++) {
            coordinates[i] = (base + steps[i]) * scale;
        }
    }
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

function encodeStringColumn(
    values: readonly string[],
    fallback: string,
): { table: string[]; column: EncodedColumn | null } {
    const indexByValue = new Map<string, number>();
    const unique: string[] = [];
    const rawCodes = new Uint32Array(values.length);
    for (let i = 0; i < values.length; i++) {
        const cleaned = (values[i] ?? '').replace(/\0/g, '').trim() || fallback;
        let code = indexByValue.get(cleaned);
        if (code === undefined) {
            code = unique.length;
            indexByValue.set(cleaned, code);
            unique.push(cleaned);
        }
        rawCodes[i] = code;
    }
    if (unique.length <= 1) {
        return { table: unique.length === 1 ? unique : [fallback], column: null };
    }
    const sorted = [...unique].sort();
    const remap = new Uint32Array(unique.length);
    const sortedSlot = new Map<string, number>();
    for (let i = 0; i < sorted.length; i++) sortedSlot.set(sorted[i], i);
    for (let i = 0; i < unique.length; i++) remap[i] = sortedSlot.get(unique[i])!;

    const out = uintArrayForMax(values.length, sorted.length - 1);
    const target = out.data as Uint8Array | Uint16Array | Uint32Array;
    for (let i = 0; i < values.length; i++) {
        target[i] = remap[rawCodes[i]];
    }
    return { table: sorted, column: out };
}

function encodeSignedIntColumn(values: Int32Array): { scalar?: number; column: EncodedColumn | null } {
    if (values.length === 0) return { column: null };
    let min = values[0];
    let max = values[0];
    for (let i = 1; i < values.length; i++) {
        const v = values[i];
        if (v < min) min = v;
        if (v > max) max = v;
    }
    if (min === max) return { scalar: min, column: null };
    if (min >= -32768 && max <= 32767) {
        const data = new Int16Array(values.length);
        for (let i = 0; i < values.length; i++) data[i] = values[i];
        return { column: { dtype: 'i2', data } };
    }
    return { column: { dtype: 'i4', data: values } };
}

function encodeUnsignedIntColumn(values: Uint32Array): { scalar?: number; column: EncodedColumn | null } {
    if (values.length === 0) return { column: null };
    let min = values[0];
    let max = values[0];
    for (let i = 1; i < values.length; i++) {
        const v = values[i];
        if (v < min) min = v;
        if (v > max) max = v;
    }
    if (min === max) return { scalar: min, column: null };
    const out = uintArrayForMax(values.length, max);
    const target = out.data as Uint8Array | Uint16Array | Uint32Array;
    for (let i = 0; i < values.length; i++) target[i] = values[i];
    return { column: out };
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

    const strings: Record<string, string[]> = {};
    const scalars: Record<string, number> = {};
    const columns: Record<string, EncodedColumn> = {};

    const addOptionalStrings = (
        tableKey: string,
        colKey: string,
        values: readonly string[] | undefined,
        fallback: string,
        omitDefault?: string,
    ) => {
        if (!values) {
            if (omitDefault === undefined) strings[tableKey] = [fallback];
            return;
        }
        const encoded = encodeStringColumn(values, fallback);
        if (omitDefault !== undefined && !encoded.column && encoded.table[0] === omitDefault) return;
        strings[tableKey] = encoded.table;
        if (encoded.column) columns[colKey] = encoded.column;
    };

    addOptionalStrings('atom_names', 'atom_name', input.atomNames, 'X');
    addOptionalStrings('comp_ids', 'comp_id', input.compIds, 'UNK');
    addOptionalStrings('elements', 'element', input.elements, '');
    addOptionalStrings('chain_ids', 'chain_id', input.chainIds, '', '');
    addOptionalStrings('alt_ids', 'alt_id', input.altIds, '', '');
    addOptionalStrings('ins_codes', 'ins_code', input.insCodes, '', '');
    addOptionalStrings('record_types', 'record_type', input.recordTypes, 'ATOM', 'ATOM');

    const seq = encodeSignedIntColumn(input.seqIds);
    if (seq.column) columns.seq_id = seq.column;
    else if (seq.scalar !== undefined) scalars.seq_id = seq.scalar;

    const resIdx = encodeUnsignedIntColumn(input.residueIndices);
    if (resIdx.column) columns.residue_index = resIdx.column;
    else if (resIdx.scalar !== undefined) scalars.residue_index = resIdx.scalar;

    if (input.occupancies && input.occupancies.some(v => v !== 1)) {
        columns.occupancy = { dtype: 'f4', data: input.occupancies };
    }
    if (input.bFactors && input.bFactors.some(v => v !== 0)) {
        columns.b_factor = { dtype: 'f4', data: input.bFactors };
    }
    if (input.formalCharges) {
        const chg = encodeSignedIntColumn(input.formalCharges);
        if (chg.column) columns.formal_charge = chg.column;
    }

    let bondCount = 0;
    if (input.bondAtomA && input.bondAtomB && input.bondAtomA.length > 0) {
        bondCount = input.bondAtomA.length;
        const maxAtom = atomCount - 1;
        const colA = uintArrayForMax(bondCount, maxAtom);
        const colB = uintArrayForMax(bondCount, maxAtom);
        (colA.data as Uint8Array | Uint16Array | Uint32Array).set(input.bondAtomA);
        (colB.data as Uint8Array | Uint16Array | Uint32Array).set(input.bondAtomB);
        columns.bond_atom_a = colA;
        columns.bond_atom_b = colB;
        if (input.bondOrders && input.bondOrders.some(order => order !== 1)) {
            columns.bond_order = { dtype: 'u1', data: input.bondOrders };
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
