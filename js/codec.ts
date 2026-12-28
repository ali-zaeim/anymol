// Pure binary codecs and file-format metadata shared across browser, Node workers, and tests.

import { Cell } from 'molstar/lib/mol-math/geometry/spacegroup/cell.js';
import { Vec3 } from 'molstar/lib/mol-math/linear-algebra.js';
import { degToRad } from 'molstar/lib/mol-math/misc.js';

export type Bytes = ArrayBuffer | ArrayBufferView | (ArrayLike<number> & { byteLength?: undefined });

export type CellParams = [number, number, number, number, number, number];

export type FrameEncoding =
    | { encoding?: 'float32'; atom_count: number; cell?: CellParams }
    | { encoding: 'uint16'; atom_count: number; origin: [number, number, number]; scale: number; cell?: CellParams }
    | { encoding: 'xtc'; atom_count: number; cell?: CellParams };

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

// --- Pure TypedArray GROMACS XTC single-frame decoder (magic 1995 & 2023) ---

const HOST_LITTLE_ENDIAN = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1;
const TWO_POW_32 = 4294967296;
const MAX_XTC_ATOMS = 100_000_000;
const MAX_XTC_SCRATCH_BYTES = 64 * 1024 * 1024;

export const XTC_MAGIC_1995 = 1995;
export const XTC_MAGIC_2023 = 2023;
export const XTC_FIRST_IDX = 9;
export const XTC_MAGIC_INTS = new Uint32Array([
    0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64,
    80, 101, 128, 161, 203, 256, 322, 406, 512, 645, 812, 1024, 1290,
    1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192, 10321, 13003,
    16384, 20642, 26007, 32768, 41285, 52015, 65536, 82570, 104031,
    131072, 165140, 208063, 262144, 330280, 416127, 524287, 660561,
    832255, 1048576, 1321122, 1664510, 2097152, 2642245, 3329021,
    4194304, 5284491, 6658042, 8388607, 10568983, 13316085, 16777216,
]);

export const XTC_INV_UP = new Float64Array(XTC_MAGIC_INTS.length);
{
    const buf = new ArrayBuffer(8);
    const f64 = new Float64Array(buf);
    const u64 = new BigUint64Array(buf);
    for (let i = XTC_FIRST_IDX; i < XTC_MAGIC_INTS.length; i++) {
        const d = XTC_MAGIC_INTS[i];
        f64[0] = 1.0 / d;
        if ((d & (d - 1)) !== 0) u64[0] = u64[0] + 1n;
        XTC_INV_UP[i] = f64[0];
    }
}

const XTC_RUN_STEPS = new Uint8Array(32);
const XTC_IS_SMALLER_LUT = new Int8Array(32);
for (let r = 0; r < 32; r++) {
    const rem = r % 3;
    XTC_RUN_STEPS[r] = (r - rem) / 3;
    XTC_IS_SMALLER_LUT[r] = rem - 1;
}

export function sizeOfInt(size: number): number {
    let num = 1;
    let numOfBits = 0;
    while (size >= num && numOfBits < 32) {
        numOfBits++;
        num *= 2;
    }
    return numOfBits;
}

export function sizeOfInts(numOfInts: number, sizes: readonly number[]): number {
    const tmpBytes = new Uint8Array(32);
    let numOfBytes = 1;
    let numOfBits = 0;
    tmpBytes[0] = 1;
    for (let i = 0; i < numOfInts; i++) {
        let bytecnt = 0;
        let tmp = 0;
        for (bytecnt = 0; bytecnt < numOfBytes; bytecnt++) {
            tmp += tmpBytes[bytecnt] * sizes[i];
            tmpBytes[bytecnt] = tmp & 0xff;
            tmp = Math.floor(tmp / 256);
        }
        while (tmp !== 0) {
            if (bytecnt >= tmpBytes.length) {
                throw new Error('Corrupted XTC compressed integer sizes.');
            }
            tmpBytes[bytecnt++] = tmp & 0xff;
            tmp = Math.floor(tmp / 256);
        }
        numOfBytes = bytecnt;
    }
    let num = 1;
    numOfBytes--;
    while (tmpBytes[numOfBytes] >= num) {
        numOfBits++;
        num *= 2;
    }
    return numOfBits + numOfBytes * 8;
}

function readWordBits(u32: Uint32Array, bitPos: number, nBits: number): number {
    const wi = bitPos >>> 5;
    const bo = bitPos & 31;
    const w = bo === 0 ? u32[wi] : ((u32[wi] << bo) | (u32[wi + 1] >>> (32 - bo)));
    return (w >>> (32 - nBits)) >>> 0;
}

function rearrangeLe32(raw: number, nBits: number): number {
    if (nBits <= 8) return raw;
    if (nBits <= 16) {
        const k = nBits - 8;
        return ((raw >>> k) | ((raw & ((1 << k) - 1)) << 8)) >>> 0;
    }
    if (nBits <= 24) {
        const k = nBits - 16;
        return ((raw >>> (k + 8)) | (((raw >>> k) & 0xff) << 8) | ((raw & ((1 << k) - 1)) << 16)) >>> 0;
    }
    const k = nBits - 24;
    return (
        (raw >>> (k + 16))
        | (((raw >>> (k + 8)) & 0xff) << 8)
        | (((raw >>> k) & 0xff) << 16)
        | ((raw & ((1 << k) - 1)) << 24)
    ) >>> 0;
}

function swap32Words(u32: Uint32Array): void {
    for (let i = 0, n = u32.length; i < n; i++) {
        const w = u32[i];
        u32[i] = ((w >>> 24) | ((w >>> 8) & 0xff00) | ((w << 8) & 0xff0000) | (w << 24)) >>> 0;
    }
}

export type ParsedXtcHeader =
    | {
        readonly compressed: false;
        readonly magic: number;
        readonly natoms: number;
    }
    | {
        readonly compressed: true;
        readonly magic: number;
        readonly natoms: number;
        readonly headerBytes: number;
        readonly minx: number;
        readonly miny: number;
        readonly minz: number;
        readonly sizeX: number;
        readonly sizeY: number;
        readonly sizeZ: number;
        readonly smallidx: number;
        readonly bytecnt: number;
        readonly scaleAngstrom: number;
        readonly bitsize: number;
        readonly bitsizeX: number;
        readonly bitsizeY: number;
        readonly bitsizeZ: number;
    };

export function parseXtcFrameHeader(
    chunk: Uint8Array,
    validByteLength = chunk.byteLength,
    expectedAtomCount?: number,
): ParsedXtcHeader {
    if (validByteLength < 56) {
        throw new Error('Truncated XTC frame header.');
    }
    const dv = new DataView(chunk.buffer, chunk.byteOffset, validByteLength);
    const magic = dv.getInt32(0, false);
    if (magic !== XTC_MAGIC_1995 && magic !== XTC_MAGIC_2023) {
        throw new Error(`Invalid XTC frame magic: ${magic}.`);
    }
    const natoms = dv.getInt32(4, false);
    if (natoms <= 0 || natoms > MAX_XTC_ATOMS) {
        throw new Error(`Invalid XTC atom count: ${natoms}.`);
    }
    if (expectedAtomCount !== undefined && natoms !== expectedAtomCount) {
        throw new Error(`XTC frame atom count mismatch (expected ${expectedAtomCount}, got ${natoms}).`);
    }

    if (natoms <= 9) {
        if (validByteLength < 56 + natoms * 12) {
            throw new Error('Truncated XTC uncompressed frame.');
        }
        const lsize = dv.getInt32(52, false);
        if (lsize !== natoms) {
            throw new Error(`Mismatched XTC uncompressed atom count (${lsize} vs ${natoms}).`);
        }
        return { compressed: false, magic, natoms };
    }

    const headerBytes = magic === XTC_MAGIC_2023 ? 96 : 92;
    if (validByteLength < headerBytes) {
        throw new Error('Truncated XTC compressed frame header.');
    }
    const lsize = dv.getInt32(52, false);
    if (lsize !== natoms) {
        throw new Error(`Mismatched XTC compressed atom count (${lsize} vs ${natoms}).`);
    }
    const precision = dv.getFloat32(56, false);
    if (
        !Number.isFinite(precision)
        || precision <= 0
        || !Number.isFinite(1 / precision)
        || !Number.isFinite(Math.fround(10.0 / precision))
    ) {
        throw new Error(`Invalid XTC precision: ${precision}.`);
    }
    const minx = dv.getInt32(60, false);
    const miny = dv.getInt32(64, false);
    const minz = dv.getInt32(68, false);
    const maxx = dv.getInt32(72, false);
    const maxy = dv.getInt32(76, false);
    const maxz = dv.getInt32(80, false);
    if (maxx < minx || maxy < miny || maxz < minz) {
        throw new Error('Invalid XTC coordinate bounds (max < min).');
    }
    const smallidx = dv.getInt32(84, false);
    if (smallidx < 0 || smallidx >= XTC_MAGIC_INTS.length || XTC_MAGIC_INTS[smallidx] === 0) {
        throw new Error(`Invalid XTC smallidx: ${smallidx}.`);
    }
    const bytecnt = magic === XTC_MAGIC_2023
        ? Number(dv.getBigUint64(88, false))
        : dv.getUint32(88, false);
    if (!Number.isSafeInteger(bytecnt) || bytecnt < 0 || headerBytes + bytecnt > validByteLength) {
        throw new Error('Truncated XTC compressed bitstream.');
    }

    const sizeX = maxx - minx + 1;
    const sizeY = maxy - miny + 1;
    const sizeZ = maxz - minz + 1;
    const scaleAngstrom = 10.0 / precision;

    let bitsizeX = 0;
    let bitsizeY = 0;
    let bitsizeZ = 0;
    let bitsize = 0;
    if (sizeX > 0xffffff || sizeY > 0xffffff || sizeZ > 0xffffff) {
        bitsizeX = sizeOfInt(sizeX);
        bitsizeY = sizeOfInt(sizeY);
        bitsizeZ = sizeOfInt(sizeZ);
    } else {
        bitsize = sizeOfInts(3, [sizeX, sizeY, sizeZ]);
    }

    return {
        compressed: true,
        magic,
        natoms,
        headerBytes,
        minx,
        miny,
        minz,
        sizeX,
        sizeY,
        sizeZ,
        smallidx,
        bytecnt,
        scaleAngstrom,
        bitsize,
        bitsizeX,
        bitsizeY,
        bitsizeZ,
    };
}

export function decodeXtcLoopCompactWord(
    u32: Uint32Array,
    bytecnt: number,
    natoms: number,
    minx: number,
    miny: number,
    minz: number,
    sizeY: number,
    sizeZ: number,
    bitsize: number,
    bitsizeX: number,
    bitsizeY: number,
    bitsizeZ: number,
    smallidx: number,
    u16Out: Uint16Array,
): number {
    const natoms2 = natoms * 2;
    let bitPos = 0;
    const totalBits = bytecnt * 8;
    let tmpIdx = smallidx - 1;
    if (XTC_FIRST_IDX > tmpIdx) tmpIdx = XTC_FIRST_IDX;
    let smaller = XTC_MAGIC_INTS[tmpIdx] >>> 1;
    let smallnum = XTC_MAGIC_INTS[smallidx] >>> 1;
    let sizeSmall = XTC_MAGIC_INTS[smallidx];
    let invSmall = XTC_INV_UP[smallidx];
    const bsLow = bitsize > 32 ? bitsize - 32 : 0;
    const bsLowShift = 32 - bsLow;
    let intBytes: Uint8Array | null = null;

    let c0 = 0, c1 = 0, c2 = 0;
    let p0 = 0, p1 = 0, p2 = 0;
    let lfp = 0;
    let runSteps = 0;
    let i = 0;
    let oob = 0;

    while (i < natoms) {
        if (bitsize > 32 && bitsize <= 53) {
            const wi = bitPos >>> 5;
            const bo = bitPos & 31;
            const w0 = (bo === 0 ? u32[wi] : ((u32[wi] << bo) | (u32[wi + 1] >>> (32 - bo)))) >>> 0;
            bitPos += 32;
            const lo = ((w0 >>> 24) | ((w0 >>> 8) & 0xff00) | ((w0 << 8) & 0xff0000) | (w0 << 24)) >>> 0;
            const wi2 = bitPos >>> 5;
            const bo2 = bitPos & 31;
            const w1 = bo2 === 0 ? u32[wi2] : ((u32[wi2] << bo2) | (u32[wi2 + 1] >>> (32 - bo2)));
            const hi = rearrangeLe32((w1 >>> bsLowShift) >>> 0, bsLow);
            bitPos += bsLow;
            const val = hi * TWO_POW_32 + lo;
            const q2 = Math.floor(val / sizeZ);
            c2 = val - q2 * sizeZ;
            const q1 = Math.floor(q2 / sizeY);
            c1 = q2 - q1 * sizeY;
            c0 = q1;
        } else if (bitsize > 0 && bitsize <= 32) {
            const wi = bitPos >>> 5;
            const bo = bitPos & 31;
            const w = bo === 0 ? u32[wi] : ((u32[wi] << bo) | (u32[wi + 1] >>> (32 - bo)));
            const val = rearrangeLe32((w >>> (32 - bitsize)) >>> 0, bitsize);
            bitPos += bitsize;
            const q2 = (val / sizeZ) >>> 0;
            c2 = val - q2 * sizeZ;
            const q1 = (q2 / sizeY) >>> 0;
            c1 = q2 - q1 * sizeY;
            c0 = q1;
        } else if (bitsize === 0) {
            if (bitPos + bitsizeX + bitsizeY + bitsizeZ > totalBits) {
                throw new Error('Truncated XTC compressed bitstream.');
            }
            c0 = readWordBits(u32, bitPos, bitsizeX);
            bitPos += bitsizeX;
            c1 = readWordBits(u32, bitPos, bitsizeY);
            bitPos += bitsizeY;
            c2 = readWordBits(u32, bitPos, bitsizeZ);
            bitPos += bitsizeZ;
        } else {
            if (bitPos + bitsize > totalBits) {
                throw new Error('Truncated XTC compressed bitstream.');
            }
            intBytes ??= new Uint8Array(16);
            let rem = bitsize;
            let nBytes = 0;
            while (rem > 8) {
                intBytes[nBytes++] = readWordBits(u32, bitPos, 8);
                bitPos += 8;
                rem -= 8;
            }
            if (rem > 0) {
                intBytes[nBytes++] = readWordBits(u32, bitPos, rem);
                bitPos += rem;
            }
            let num = 0;
            for (let j = nBytes - 1; j >= 0; j--) {
                num = num * 256 + intBytes[j];
                const t = Math.floor(num / sizeZ);
                intBytes[j] = t;
                num -= t * sizeZ;
            }
            c2 = num;
            num = 0;
            for (let j = nBytes - 1; j >= 0; j--) {
                num = num * 256 + intBytes[j];
                const t = Math.floor(num / sizeY);
                intBytes[j] = t;
                num -= t * sizeY;
            }
            c1 = num;
            c0 = (intBytes[0] | (intBytes[1] << 8) | (intBytes[2] << 16) | (intBytes[3] << 24)) >>> 0;
        }
        if (bitPos > totalBits) throw new Error('Truncated XTC compressed bitstream.');

        i++;
        c0 += minx;
        c1 += miny;
        c2 += minz;
        p0 = c0;
        p1 = c1;
        p2 = c2;

        const fwi = bitPos >>> 5;
        const fbo = bitPos & 31;
        const fw = fbo === 0 ? u32[fwi] : ((u32[fwi] << fbo) | (u32[fwi + 1] >>> (32 - fbo)));
        let isSmaller = 0;
        if ((fw & 0x80000000) !== 0) {
            bitPos += 6;
            const bits5 = (fw >>> 26) & 0x1f;
            runSteps = XTC_RUN_STEPS[bits5];
            isSmaller = XTC_IS_SMALLER_LUT[bits5];
        } else {
            bitPos += 1;
        }
        if (bitPos > totalBits) throw new Error('Truncated XTC compressed bitstream.');

        if (runSteps > 0) {
            if (lfp + 1 + runSteps > natoms) {
                throw new Error('Corrupted XTC run length exceeds atom count.');
            }
            if (bitPos + runSteps * smallidx > totalBits) {
                throw new Error('Truncated XTC compressed bitstream.');
            }
            if (smallidx <= 32) {
                const shift32 = 32 - smallidx;
                for (let k = 0; k < runSteps; k++) {
                    const swi = bitPos >>> 5;
                    const sbo = bitPos & 31;
                    const sw = sbo === 0 ? u32[swi] : ((u32[swi] << sbo) | (u32[swi + 1] >>> (32 - sbo)));
                    const raw = (sw >>> shift32) >>> 0;
                    bitPos += smallidx;
                    let val: number;
                    if (smallidx <= 16) {
                        if (smallidx <= 8) {
                            val = raw;
                        } else {
                            const r = smallidx - 8;
                            val = ((raw >>> r) | ((raw & ((1 << r) - 1)) << 8)) >>> 0;
                        }
                    } else if (smallidx <= 24) {
                        const r = smallidx - 16;
                        val = ((raw >>> (r + 8)) | (((raw >>> r) & 0xff) << 8) | ((raw & ((1 << r) - 1)) << 16)) >>> 0;
                    } else {
                        const r = smallidx - 24;
                        val = (
                            (raw >>> (r + 16))
                            | (((raw >>> (r + 8)) & 0xff) << 8)
                            | (((raw >>> r) & 0xff) << 16)
                            | ((raw & ((1 << r) - 1)) << 24)
                        ) >>> 0;
                    }
                    const q2 = (val * invSmall) >>> 0;
                    c2 = val - q2 * sizeSmall;
                    const q1 = (q2 * invSmall) >>> 0;
                    c1 = q2 - q1 * sizeSmall;
                    c0 = q1;
                    i++;
                    c0 += p0 - smallnum;
                    c1 += p1 - smallnum;
                    c2 += p2 - smallnum;
                    if (k === 0) {
                        let tmp = c0; c0 = p0; p0 = tmp;
                        tmp = c1; c1 = p1; p1 = tmp;
                        tmp = c2; c2 = p2; p2 = tmp;
                        const sx = p0 - minx, sy = p1 - miny, sz = p2 - minz;
                        oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                        u16Out[lfp] = sx;
                        u16Out[lfp + natoms] = sy;
                        u16Out[lfp + natoms2] = sz;
                        lfp++;
                    } else {
                        p0 = c0;
                        p1 = c1;
                        p2 = c2;
                    }
                    const sx = c0 - minx, sy = c1 - miny, sz = c2 - minz;
                    oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                    u16Out[lfp] = sx;
                    u16Out[lfp + natoms] = sy;
                    u16Out[lfp + natoms2] = sz;
                    lfp++;
                }
            } else if (smallidx <= 53) {
                const rem = smallidx - 32;
                const remShift = 32 - rem;
                for (let k = 0; k < runSteps; k++) {
                    const swi = bitPos >>> 5;
                    const sbo = bitPos & 31;
                    const w0 = (sbo === 0 ? u32[swi] : ((u32[swi] << sbo) | (u32[swi + 1] >>> (32 - sbo)))) >>> 0;
                    bitPos += 32;
                    const lo = ((w0 >>> 24) | ((w0 >>> 8) & 0xff00) | ((w0 << 8) & 0xff0000) | (w0 << 24)) >>> 0;
                    const swi2 = bitPos >>> 5;
                    const sbo2 = bitPos & 31;
                    const w1 = sbo2 === 0 ? u32[swi2] : ((u32[swi2] << sbo2) | (u32[swi2 + 1] >>> (32 - sbo2)));
                    const hi = rearrangeLe32((w1 >>> remShift) >>> 0, rem);
                    bitPos += rem;
                    const val = hi * TWO_POW_32 + lo;
                    const q2 = Math.floor(val / sizeSmall);
                    c2 = val - q2 * sizeSmall;
                    const q1 = Math.floor(q2 / sizeSmall);
                    c1 = q2 - q1 * sizeSmall;
                    c0 = q1;
                    i++;
                    c0 += p0 - smallnum;
                    c1 += p1 - smallnum;
                    c2 += p2 - smallnum;
                    if (k === 0) {
                        let tmp = c0; c0 = p0; p0 = tmp;
                        tmp = c1; c1 = p1; p1 = tmp;
                        tmp = c2; c2 = p2; p2 = tmp;
                        const sx = p0 - minx, sy = p1 - miny, sz = p2 - minz;
                        oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                        u16Out[lfp] = sx;
                        u16Out[lfp + natoms] = sy;
                        u16Out[lfp + natoms2] = sz;
                        lfp++;
                    } else {
                        p0 = c0;
                        p1 = c1;
                        p2 = c2;
                    }
                    const sx = c0 - minx, sy = c1 - miny, sz = c2 - minz;
                    oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                    u16Out[lfp] = sx;
                    u16Out[lfp + natoms] = sy;
                    u16Out[lfp + natoms2] = sz;
                    lfp++;
                }
            } else {
                intBytes ??= new Uint8Array(16);
                for (let k = 0; k < runSteps; k++) {
                    let rem = smallidx;
                    let nBytes = 0;
                    while (rem > 8) {
                        intBytes[nBytes++] = readWordBits(u32, bitPos, 8);
                        bitPos += 8;
                        rem -= 8;
                    }
                    if (rem > 0) {
                        intBytes[nBytes++] = readWordBits(u32, bitPos, rem);
                        bitPos += rem;
                    }
                    let num = 0;
                    for (let j = nBytes - 1; j >= 0; j--) {
                        num = num * 256 + intBytes[j];
                        const t = Math.floor(num / sizeSmall);
                        intBytes[j] = t;
                        num -= t * sizeSmall;
                    }
                    c2 = num;
                    num = 0;
                    for (let j = nBytes - 1; j >= 0; j--) {
                        num = num * 256 + intBytes[j];
                        const t = Math.floor(num / sizeSmall);
                        intBytes[j] = t;
                        num -= t * sizeSmall;
                    }
                    c1 = num;
                    c0 = (intBytes[0] | (intBytes[1] << 8) | (intBytes[2] << 16) | (intBytes[3] << 24)) >>> 0;
                    i++;
                    c0 += p0 - smallnum;
                    c1 += p1 - smallnum;
                    c2 += p2 - smallnum;
                    if (k === 0) {
                        let tmp = c0; c0 = p0; p0 = tmp;
                        tmp = c1; c1 = p1; p1 = tmp;
                        tmp = c2; c2 = p2; p2 = tmp;
                        const sx = p0 - minx, sy = p1 - miny, sz = p2 - minz;
                        oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                        u16Out[lfp] = sx;
                        u16Out[lfp + natoms] = sy;
                        u16Out[lfp + natoms2] = sz;
                        lfp++;
                    } else {
                        p0 = c0;
                        p1 = c1;
                        p2 = c2;
                    }
                    const sx = c0 - minx, sy = c1 - miny, sz = c2 - minz;
                    oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                    u16Out[lfp] = sx;
                    u16Out[lfp + natoms] = sy;
                    u16Out[lfp + natoms2] = sz;
                    lfp++;
                }
            }
        } else {
            if (lfp >= natoms) {
                throw new Error('Corrupted XTC atom count.');
            }
            const sx = c0 - minx, sy = c1 - miny, sz = c2 - minz;
            oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
            u16Out[lfp] = sx;
            u16Out[lfp + natoms] = sy;
            u16Out[lfp + natoms2] = sz;
            lfp++;
        }

        if (isSmaller !== 0) {
            smallidx += isSmaller;
            if (smallidx < XTC_FIRST_IDX || smallidx >= XTC_MAGIC_INTS.length || !XTC_MAGIC_INTS[smallidx]) {
                throw new Error('Corrupted XTC compressed block.');
            }
            if (isSmaller < 0) {
                smallnum = smaller;
                smaller = smallidx > XTC_FIRST_IDX ? (XTC_MAGIC_INTS[smallidx - 1] >>> 1) : 0;
            } else {
                smaller = smallnum;
                smallnum = XTC_MAGIC_INTS[smallidx] >>> 1;
            }
            sizeSmall = XTC_MAGIC_INTS[smallidx];
            invSmall = XTC_INV_UP[smallidx];
        }
    }

    if (lfp !== natoms) {
        throw new Error('Corrupted XTC frame decoded incomplete atom count.');
    }
    if (bitPos > totalBits) {
        throw new Error('Truncated XTC compressed bitstream.');
    }
    return oob;
}

export function decodeXtcLoopFloat32Word(
    u32: Uint32Array,
    bytecnt: number,
    natoms: number,
    minx: number,
    miny: number,
    minz: number,
    sizeY: number,
    sizeZ: number,
    bitsize: number,
    bitsizeX: number,
    bitsizeY: number,
    bitsizeZ: number,
    smallidx: number,
    scaleAngstrom: number,
    f32Out: Float32Array,
): void {
    const natoms2 = natoms * 2;
    let bitPos = 0;
    const totalBits = bytecnt * 8;
    let tmpIdx = smallidx - 1;
    if (XTC_FIRST_IDX > tmpIdx) tmpIdx = XTC_FIRST_IDX;
    let smaller = XTC_MAGIC_INTS[tmpIdx] >>> 1;
    let smallnum = XTC_MAGIC_INTS[smallidx] >>> 1;
    let sizeSmall = XTC_MAGIC_INTS[smallidx];
    let invSmall = XTC_INV_UP[smallidx];
    const bsLow = bitsize > 32 ? bitsize - 32 : 0;
    const bsLowShift = 32 - bsLow;
    let intBytes: Uint8Array | null = null;

    let c0 = 0, c1 = 0, c2 = 0;
    let p0 = 0, p1 = 0, p2 = 0;
    let lfp = 0;
    let runSteps = 0;
    let i = 0;

    while (i < natoms) {
        if (bitsize > 32 && bitsize <= 53) {
            const wi = bitPos >>> 5;
            const bo = bitPos & 31;
            const w0 = (bo === 0 ? u32[wi] : ((u32[wi] << bo) | (u32[wi + 1] >>> (32 - bo)))) >>> 0;
            bitPos += 32;
            const lo = ((w0 >>> 24) | ((w0 >>> 8) & 0xff00) | ((w0 << 8) & 0xff0000) | (w0 << 24)) >>> 0;
            const wi2 = bitPos >>> 5;
            const bo2 = bitPos & 31;
            const w1 = bo2 === 0 ? u32[wi2] : ((u32[wi2] << bo2) | (u32[wi2 + 1] >>> (32 - bo2)));
            const hi = rearrangeLe32((w1 >>> bsLowShift) >>> 0, bsLow);
            bitPos += bsLow;
            const val = hi * TWO_POW_32 + lo;
            const q2 = Math.floor(val / sizeZ);
            c2 = val - q2 * sizeZ;
            const q1 = Math.floor(q2 / sizeY);
            c1 = q2 - q1 * sizeY;
            c0 = q1;
        } else if (bitsize > 0 && bitsize <= 32) {
            const wi = bitPos >>> 5;
            const bo = bitPos & 31;
            const w = bo === 0 ? u32[wi] : ((u32[wi] << bo) | (u32[wi + 1] >>> (32 - bo)));
            const val = rearrangeLe32((w >>> (32 - bitsize)) >>> 0, bitsize);
            bitPos += bitsize;
            const q2 = (val / sizeZ) >>> 0;
            c2 = val - q2 * sizeZ;
            const q1 = (q2 / sizeY) >>> 0;
            c1 = q2 - q1 * sizeY;
            c0 = q1;
        } else if (bitsize === 0) {
            if (bitPos + bitsizeX + bitsizeY + bitsizeZ > totalBits) {
                throw new Error('Truncated XTC compressed bitstream.');
            }
            c0 = readWordBits(u32, bitPos, bitsizeX);
            bitPos += bitsizeX;
            c1 = readWordBits(u32, bitPos, bitsizeY);
            bitPos += bitsizeY;
            c2 = readWordBits(u32, bitPos, bitsizeZ);
            bitPos += bitsizeZ;
        } else {
            if (bitPos + bitsize > totalBits) {
                throw new Error('Truncated XTC compressed bitstream.');
            }
            intBytes ??= new Uint8Array(16);
            let rem = bitsize;
            let nBytes = 0;
            while (rem > 8) {
                intBytes[nBytes++] = readWordBits(u32, bitPos, 8);
                bitPos += 8;
                rem -= 8;
            }
            if (rem > 0) {
                intBytes[nBytes++] = readWordBits(u32, bitPos, rem);
                bitPos += rem;
            }
            let num = 0;
            for (let j = nBytes - 1; j >= 0; j--) {
                num = num * 256 + intBytes[j];
                const t = Math.floor(num / sizeZ);
                intBytes[j] = t;
                num -= t * sizeZ;
            }
            c2 = num;
            num = 0;
            for (let j = nBytes - 1; j >= 0; j--) {
                num = num * 256 + intBytes[j];
                const t = Math.floor(num / sizeY);
                intBytes[j] = t;
                num -= t * sizeY;
            }
            c1 = num;
            c0 = (intBytes[0] | (intBytes[1] << 8) | (intBytes[2] << 16) | (intBytes[3] << 24)) >>> 0;
        }
        if (bitPos > totalBits) throw new Error('Truncated XTC compressed bitstream.');

        i++;
        c0 += minx;
        c1 += miny;
        c2 += minz;
        p0 = c0;
        p1 = c1;
        p2 = c2;

        const fwi = bitPos >>> 5;
        const fbo = bitPos & 31;
        const fw = fbo === 0 ? u32[fwi] : ((u32[fwi] << fbo) | (u32[fwi + 1] >>> (32 - fbo)));
        let isSmaller = 0;
        if ((fw & 0x80000000) !== 0) {
            bitPos += 6;
            const bits5 = (fw >>> 26) & 0x1f;
            runSteps = XTC_RUN_STEPS[bits5];
            isSmaller = XTC_IS_SMALLER_LUT[bits5];
        } else {
            bitPos += 1;
        }
        if (bitPos > totalBits) throw new Error('Truncated XTC compressed bitstream.');

        if (runSteps > 0) {
            if (lfp + 1 + runSteps > natoms) {
                throw new Error('Corrupted XTC run length exceeds atom count.');
            }
            if (bitPos + runSteps * smallidx > totalBits) {
                throw new Error('Truncated XTC compressed bitstream.');
            }
            if (smallidx <= 32) {
                const shift32 = 32 - smallidx;
                for (let k = 0; k < runSteps; k++) {
                    const swi = bitPos >>> 5;
                    const sbo = bitPos & 31;
                    const sw = sbo === 0 ? u32[swi] : ((u32[swi] << sbo) | (u32[swi + 1] >>> (32 - sbo)));
                    const raw = (sw >>> shift32) >>> 0;
                    bitPos += smallidx;
                    let val: number;
                    if (smallidx <= 16) {
                        if (smallidx <= 8) {
                            val = raw;
                        } else {
                            const r = smallidx - 8;
                            val = ((raw >>> r) | ((raw & ((1 << r) - 1)) << 8)) >>> 0;
                        }
                    } else if (smallidx <= 24) {
                        const r = smallidx - 16;
                        val = ((raw >>> (r + 8)) | (((raw >>> r) & 0xff) << 8) | ((raw & ((1 << r) - 1)) << 16)) >>> 0;
                    } else {
                        const r = smallidx - 24;
                        val = (
                            (raw >>> (r + 16))
                            | (((raw >>> (r + 8)) & 0xff) << 8)
                            | (((raw >>> r) & 0xff) << 16)
                            | ((raw & ((1 << r) - 1)) << 24)
                        ) >>> 0;
                    }
                    const q2 = (val * invSmall) >>> 0;
                    c2 = val - q2 * sizeSmall;
                    const q1 = (q2 * invSmall) >>> 0;
                    c1 = q2 - q1 * sizeSmall;
                    c0 = q1;
                    i++;
                    c0 += p0 - smallnum;
                    c1 += p1 - smallnum;
                    c2 += p2 - smallnum;
                    if (k === 0) {
                        let tmp = c0; c0 = p0; p0 = tmp;
                        tmp = c1; c1 = p1; p1 = tmp;
                        tmp = c2; c2 = p2; p2 = tmp;
                        f32Out[lfp] = p0 * scaleAngstrom;
                        f32Out[lfp + natoms] = p1 * scaleAngstrom;
                        f32Out[lfp + natoms2] = p2 * scaleAngstrom;
                        lfp++;
                    } else {
                        p0 = c0;
                        p1 = c1;
                        p2 = c2;
                    }
                    f32Out[lfp] = c0 * scaleAngstrom;
                    f32Out[lfp + natoms] = c1 * scaleAngstrom;
                    f32Out[lfp + natoms2] = c2 * scaleAngstrom;
                    lfp++;
                }
            } else if (smallidx <= 53) {
                const rem = smallidx - 32;
                const remShift = 32 - rem;
                for (let k = 0; k < runSteps; k++) {
                    const swi = bitPos >>> 5;
                    const sbo = bitPos & 31;
                    const w0 = (sbo === 0 ? u32[swi] : ((u32[swi] << sbo) | (u32[swi + 1] >>> (32 - sbo)))) >>> 0;
                    bitPos += 32;
                    const lo = ((w0 >>> 24) | ((w0 >>> 8) & 0xff00) | ((w0 << 8) & 0xff0000) | (w0 << 24)) >>> 0;
                    const swi2 = bitPos >>> 5;
                    const sbo2 = bitPos & 31;
                    const w1 = sbo2 === 0 ? u32[swi2] : ((u32[swi2] << sbo2) | (u32[swi2 + 1] >>> (32 - sbo2)));
                    const hi = rearrangeLe32((w1 >>> remShift) >>> 0, rem);
                    bitPos += rem;
                    const val = hi * TWO_POW_32 + lo;
                    const q2 = Math.floor(val / sizeSmall);
                    c2 = val - q2 * sizeSmall;
                    const q1 = Math.floor(q2 / sizeSmall);
                    c1 = q2 - q1 * sizeSmall;
                    c0 = q1;
                    i++;
                    c0 += p0 - smallnum;
                    c1 += p1 - smallnum;
                    c2 += p2 - smallnum;
                    if (k === 0) {
                        let tmp = c0; c0 = p0; p0 = tmp;
                        tmp = c1; c1 = p1; p1 = tmp;
                        tmp = c2; c2 = p2; p2 = tmp;
                        f32Out[lfp] = p0 * scaleAngstrom;
                        f32Out[lfp + natoms] = p1 * scaleAngstrom;
                        f32Out[lfp + natoms2] = p2 * scaleAngstrom;
                        lfp++;
                    } else {
                        p0 = c0;
                        p1 = c1;
                        p2 = c2;
                    }
                    f32Out[lfp] = c0 * scaleAngstrom;
                    f32Out[lfp + natoms] = c1 * scaleAngstrom;
                    f32Out[lfp + natoms2] = c2 * scaleAngstrom;
                    lfp++;
                }
            } else {
                intBytes ??= new Uint8Array(16);
                for (let k = 0; k < runSteps; k++) {
                    let rem = smallidx;
                    let nBytes = 0;
                    while (rem > 8) {
                        intBytes[nBytes++] = readWordBits(u32, bitPos, 8);
                        bitPos += 8;
                        rem -= 8;
                    }
                    if (rem > 0) {
                        intBytes[nBytes++] = readWordBits(u32, bitPos, rem);
                        bitPos += rem;
                    }
                    let num = 0;
                    for (let j = nBytes - 1; j >= 0; j--) {
                        num = num * 256 + intBytes[j];
                        const t = Math.floor(num / sizeSmall);
                        intBytes[j] = t;
                        num -= t * sizeSmall;
                    }
                    c2 = num;
                    num = 0;
                    for (let j = nBytes - 1; j >= 0; j--) {
                        num = num * 256 + intBytes[j];
                        const t = Math.floor(num / sizeSmall);
                        intBytes[j] = t;
                        num -= t * sizeSmall;
                    }
                    c1 = num;
                    c0 = (intBytes[0] | (intBytes[1] << 8) | (intBytes[2] << 16) | (intBytes[3] << 24)) >>> 0;
                    i++;
                    c0 += p0 - smallnum;
                    c1 += p1 - smallnum;
                    c2 += p2 - smallnum;
                    if (k === 0) {
                        let tmp = c0; c0 = p0; p0 = tmp;
                        tmp = c1; c1 = p1; p1 = tmp;
                        tmp = c2; c2 = p2; p2 = tmp;
                        f32Out[lfp] = p0 * scaleAngstrom;
                        f32Out[lfp + natoms] = p1 * scaleAngstrom;
                        f32Out[lfp + natoms2] = p2 * scaleAngstrom;
                        lfp++;
                    } else {
                        p0 = c0;
                        p1 = c1;
                        p2 = c2;
                    }
                    f32Out[lfp] = c0 * scaleAngstrom;
                    f32Out[lfp + natoms] = c1 * scaleAngstrom;
                    f32Out[lfp + natoms2] = c2 * scaleAngstrom;
                    lfp++;
                }
            }
        } else {
            if (lfp >= natoms) {
                throw new Error('Corrupted XTC atom count.');
            }
            f32Out[lfp] = c0 * scaleAngstrom;
            f32Out[lfp + natoms] = c1 * scaleAngstrom;
            f32Out[lfp + natoms2] = c2 * scaleAngstrom;
            lfp++;
        }

        if (isSmaller !== 0) {
            smallidx += isSmaller;
            if (smallidx < XTC_FIRST_IDX || smallidx >= XTC_MAGIC_INTS.length || !XTC_MAGIC_INTS[smallidx]) {
                throw new Error('Corrupted XTC compressed block.');
            }
            if (isSmaller < 0) {
                smallnum = smaller;
                smaller = smallidx > XTC_FIRST_IDX ? (XTC_MAGIC_INTS[smallidx - 1] >>> 1) : 0;
            } else {
                smaller = smallnum;
                smallnum = XTC_MAGIC_INTS[smallidx] >>> 1;
            }
            sizeSmall = XTC_MAGIC_INTS[smallidx];
            invSmall = XTC_INV_UP[smallidx];
        }
    }

    if (lfp !== natoms) {
        throw new Error('Corrupted XTC frame decoded incomplete atom count.');
    }
    if (bitPos > totalBits) {
        throw new Error('Truncated XTC compressed bitstream.');
    }
}

let xtcWordScratch: Uint8Array | null = null;

export function decodeXtcFrame(value: Bytes, target?: Float32Array, expectedAtomCount?: number): Float32Array {
    const chunk = toUint8Array(value);
    const hdr = parseXtcFrameHeader(chunk, chunk.byteLength, expectedAtomCount);
    const { natoms } = hdr;
    const out = target && target.length === natoms * 3 ? target : new Float32Array(natoms * 3);
    if (!hdr.compressed) {
        const dv = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
        const xOut = out.subarray(0, natoms);
        const yOut = out.subarray(natoms, natoms * 2);
        const zOut = out.subarray(natoms * 2, natoms * 3);
        let offset = 56;
        for (let i = 0; i < natoms; i++) {
            xOut[i] = dv.getFloat32(offset, false) * 10;
            yOut[i] = dv.getFloat32(offset + 4, false) * 10;
            zOut[i] = dv.getFloat32(offset + 8, false) * 10;
            offset += 12;
        }
        return out;
    }

    const paddedBytes = ((hdr.bytecnt + 3) & ~3) + 8;
    let workBuf: Uint8Array;
    if (paddedBytes <= MAX_XTC_SCRATCH_BYTES) {
        if (!xtcWordScratch || xtcWordScratch.byteLength < paddedBytes) {
            xtcWordScratch = new Uint8Array(paddedBytes);
        }
        workBuf = xtcWordScratch;
    } else {
        workBuf = new Uint8Array(paddedBytes);
    }
    workBuf.set(chunk.subarray(hdr.headerBytes, hdr.headerBytes + hdr.bytecnt), 0);
    workBuf.fill(0, hdr.bytecnt, paddedBytes);
    const u32 = new Uint32Array(workBuf.buffer, workBuf.byteOffset, paddedBytes >>> 2);
    if (HOST_LITTLE_ENDIAN) swap32Words(u32);

    decodeXtcLoopFloat32Word(
        u32,
        hdr.bytecnt,
        natoms,
        hdr.minx,
        hdr.miny,
        hdr.minz,
        hdr.sizeY,
        hdr.sizeZ,
        hdr.bitsize,
        hdr.bitsizeX,
        hdr.bitsizeY,
        hdr.bitsizeZ,
        hdr.smallidx,
        hdr.scaleAngstrom,
        out,
    );
    return out;
}

const MAX_SAFE_ORIGIN = 2 ** 53 - 65536;
const RAD_TO_DEG = 180 / Math.PI;
const COORDINATES_CELL = new WeakMap<Float32Array, CellParams>();

function validateCellParams(
    a: number,
    b: number,
    c: number,
    alpha: number,
    beta: number,
    gamma: number,
): CellParams | undefined {
    if (
        !Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)
        || !Number.isFinite(alpha) || !Number.isFinite(beta) || !Number.isFinite(gamma)
    ) {
        return undefined;
    }
    if (a <= 0 || b <= 0 || c <= 0) return undefined;
    if (alpha <= 0 || alpha >= 180 || beta <= 0 || beta >= 180 || gamma <= 0 || gamma >= 180) {
        return undefined;
    }
    const ca = Math.cos(degToRad(alpha));
    const cb = Math.cos(degToRad(beta));
    const cg = Math.cos(degToRad(gamma));
    const volSq = 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg;
    if (!Number.isFinite(volSq) || volSq <= 1e-12) return undefined;
    return [a, b, c, alpha, beta, gamma];
}

export function parseCellParams(value: unknown): CellParams | undefined {
    if (!Array.isArray(value) || value.length !== 6) return undefined;
    for (let i = 0; i < 6; i++) {
        if (typeof value[i] !== 'number') return undefined;
    }
    return validateCellParams(value[0], value[1], value[2], value[3], value[4], value[5]);
}

export function parseCellHeader(value: string | null | undefined): CellParams | undefined {
    if (!value) return undefined;
    const parts = value.split(',');
    if (parts.length !== 6) return undefined;
    const nums = new Array<number>(6);
    for (let i = 0; i < 6; i++) {
        const trimmed = parts[i].trim();
        if (!trimmed) return undefined;
        nums[i] = Number(trimmed);
    }
    return validateCellParams(nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]);
}

export function parseXtcCell(value: Bytes): CellParams | undefined {
    const chunk = toUint8Array(value);
    if (chunk.byteLength < 56) return undefined;
    const dv = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    const magic = dv.getInt32(0, false);
    if (magic !== XTC_MAGIC_1995 && magic !== XTC_MAGIC_2023) return undefined;
    const ax = dv.getFloat32(16, false) * 10;
    const ay = dv.getFloat32(20, false) * 10;
    const az = dv.getFloat32(24, false) * 10;
    const bx = dv.getFloat32(28, false) * 10;
    const by = dv.getFloat32(32, false) * 10;
    const bz = dv.getFloat32(36, false) * 10;
    const cx = dv.getFloat32(40, false) * 10;
    const cy = dv.getFloat32(44, false) * 10;
    const cz = dv.getFloat32(48, false) * 10;
    if (
        !Number.isFinite(ax) || !Number.isFinite(ay) || !Number.isFinite(az)
        || !Number.isFinite(bx) || !Number.isFinite(by) || !Number.isFinite(bz)
        || !Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(cz)
    ) {
        return undefined;
    }
    const a = Math.hypot(ax, ay, az);
    const b = Math.hypot(bx, by, bz);
    const c = Math.hypot(cx, cy, cz);
    if (!(a > 0) || !(b > 0) || !(c > 0) || !Number.isFinite(a) || !Number.isFinite(b) || !Number.isFinite(c)) {
        return undefined;
    }
    const det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
    if (!Number.isFinite(det) || Math.abs(det) <= 1e-6) return undefined;
    const clamp = (v: number) => (v < -1 ? -1 : v > 1 ? 1 : v);
    const alpha = Math.acos(clamp((bx * cx + by * cy + bz * cz) / (b * c))) * RAD_TO_DEG;
    const beta = Math.acos(clamp((ax * cx + ay * cy + az * cz) / (a * c))) * RAD_TO_DEG;
    const gamma = Math.acos(clamp((ax * bx + ay * by + az * bz) / (a * b))) * RAD_TO_DEG;
    return validateCellParams(a, b, c, alpha, beta, gamma);
}

export function cellFromParams(params: CellParams | undefined): Cell | undefined {
    if (!params) return undefined;
    const checked = validateCellParams(params[0], params[1], params[2], params[3], params[4], params[5]);
    if (!checked) return undefined;
    return Cell.create(
        Vec3.create(checked[0], checked[1], checked[2]),
        Vec3.create(degToRad(checked[3]), degToRad(checked[4]), degToRad(checked[5])),
    );
}

export function attachCoordinatesCell(coordinates: Float32Array, cell: CellParams | undefined): Float32Array {
    if (cell) COORDINATES_CELL.set(coordinates, cell);
    else COORDINATES_CELL.delete(coordinates);
    return coordinates;
}

export function getCoordinatesCell(coordinates: Float32Array): CellParams | undefined {
    return COORDINATES_CELL.get(coordinates);
}

export function decodeCoordinates(content: FrameEncoding, value: Bytes, target?: Float32Array): Float32Array {
    if (content.encoding === 'xtc') {
        const count = content.atom_count;
        if (!Number.isInteger(count) || count <= 0) {
            throw new Error('Invalid XTC coordinate frame atom count.');
        }
        const out = decodeXtcFrame(value, target, count);
        return attachCoordinatesCell(out, parseXtcCell(value) ?? parseCellParams(content.cell));
    }
    if (content.encoding !== 'uint16') {
        const coords = bytesToFloat32Array(value);
        let out: Float32Array;
        if (target && target.length === coords.length) {
            target.set(coords);
            out = target;
        } else {
            out = coords;
        }
        return attachCoordinatesCell(out, parseCellParams(content.cell));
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
    return attachCoordinatesCell(coordinates, parseCellParams(content.cell));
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

