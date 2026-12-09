// 64-bit random-access trajectory streamers for .xtc, .trr, .dcd, .nc/.nctraj, and .lammpstrj files.
import { Buffer } from 'node:buffer';
import { open } from 'node:fs/promises';
import type { FileHandle } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';

export const MAX_IO_CHUNK = 0x7fff0000;

const MAX_RETAINED_SCRATCH_BYTES = 64 * 1024 * 1024;
const DEFAULT_INITIAL_INDEX_BUDGET_MS = 120;
const PROGRESS_NOTIFY_INTERVAL_MS = 200;
const HEADER_SCAN_WINDOW_BYTES = 64 * 1024;
const LAMMPS_SCAN_CHUNK_BYTES = 1024 * 1024;
const MAX_SAFE_ORIGIN = 2 ** 53 - 65536;
const MAX_TRAJECTORY_ATOMS = 100_000_000;
const MAX_NETCDF_HEADER_BYTES = 16 * 1024 * 1024;
const HOST_LITTLE_ENDIAN = new Uint8Array(Uint16Array.of(1).buffer)[0] === 1;
const TWO_POW_32 = 4294967296;

function assertValidFrameIndex(kind: string, frameIndex: number, frameCount: number): void {
    if (!Number.isSafeInteger(frameIndex) || frameIndex < 0 || frameIndex >= frameCount) {
        throw new RangeError(`${kind} frame ${frameIndex} out of range [0, ${frameCount}).`);
    }
}

export type EncodedFrame =
    | {
        readonly encoding: 'float32';
        readonly data: Float32Array;
        readonly byteLength: number;
    }
    | {
        readonly encoding: 'uint16';
        readonly data: Uint16Array;
        readonly byteLength: number;
        readonly origin: [number, number, number];
        readonly scale: number;
    };

export interface StreamerOptions {
    initialIndexBudgetMs?: number;
    onFrameCount?: (frameCount: number, done: boolean) => void;
}

export interface TrajectoryStreamer {
    readonly atomCount: number;
    readonly frameCount: number;
    readonly indexingDone: Promise<number>;
    readFrame(frameIndex: number): Promise<Float32Array>;
    readCompactFrame(frameIndex: number): Promise<EncodedFrame>;
    close(): Promise<void>;
}

function asFloat32Encoded(readFrame: (frameIndex: number) => Promise<Float32Array>) {
    return async (frameIndex: number): Promise<EncodedFrame> => {
        const data = await readFrame(frameIndex);
        return { encoding: 'float32', data, byteLength: data.byteLength };
    };
}

export async function readExact(
    handle: FileHandle,
    buffer: Uint8Array,
    position: number,
    length = buffer.byteLength,
): Promise<number> {
    let total = 0;
    while (total < length) {
        const step = Math.min(MAX_IO_CHUNK, length - total);
        const view = buffer.subarray(total, total + step);
        const { bytesRead } = await handle.read(view, 0, step, position + total);
        if (bytesRead === 0) break;
        total += bytesRead;
    }
    return total;
}

// ---------------------------------------------------------------------------
// Growable typed arrays, scratch pool, LRU index cache, and progressive index
// ---------------------------------------------------------------------------

class GrowableFloat64 {
    private buf: Float64Array;
    length = 0;
    constructor(initialCapacity = 1024) {
        this.buf = new Float64Array(initialCapacity);
    }
    push(value: number): void {
        if (this.length === this.buf.length) {
            const next = new Float64Array(this.buf.length * 2);
            next.set(this.buf);
            this.buf = next;
        }
        this.buf[this.length++] = value;
    }
    at(index: number): number {
        return this.buf[index];
    }
    seal(): Float64Array {
        return this.buf.slice(0, this.length);
    }
}

class GrowableUint32 {
    private buf: Uint32Array;
    length = 0;
    constructor(initialCapacity = 1024) {
        this.buf = new Uint32Array(initialCapacity);
    }
    push(value: number): void {
        if (this.length === this.buf.length) {
            const next = new Uint32Array(this.buf.length * 2);
            next.set(this.buf);
            this.buf = next;
        }
        this.buf[this.length++] = value;
    }
    at(index: number): number {
        return this.buf[index];
    }
    seal(): Uint32Array {
        return this.buf.slice(0, this.length);
    }
}

function createScratchPool() {
    let saved: Uint8Array | null = null;
    let inUse = false;
    return {
        acquire(byteLength: number) {
            if (!inUse && byteLength <= MAX_RETAINED_SCRATCH_BYTES) {
                inUse = true;
                if (!saved || saved.byteLength < byteLength) {
                    saved = new Uint8Array(byteLength);
                }
                return {
                    buf: saved.subarray(0, byteLength),
                    release() {
                        inUse = false;
                    },
                };
            }
            return { buf: new Uint8Array(byteLength), release() {} };
        },
    };
}

type CachedIndexEntry =
    | {
        kind: 'xtc';
        size: number;
        mtimeMs: number;
        atomCount: number;
        offsets: Float64Array;
        byteLengths: Float64Array;
    }
    | {
        kind: 'trr';
        size: number;
        mtimeMs: number;
        atomCount: number;
        coordOffsets: Float64Array;
        coordBytes: Uint32Array;
        doubleMask: Uint8Array;
    }
    | {
        kind: 'lammpstrj';
        size: number;
        mtimeMs: number;
        atomCount: number;
        offsets: Float64Array;
        byteLengths: Float64Array;
    };

const MAX_INDEX_CACHE_ENTRIES = 32;
const indexCache = new Map<string, CachedIndexEntry>();

function getCachedIndex<K extends CachedIndexEntry['kind']>(
    filePath: string,
    kind: K,
    size: number,
    mtimeMs: number,
): Extract<CachedIndexEntry, { kind: K }> | null {
    const hit = indexCache.get(filePath);
    if (!hit || hit.kind !== kind || hit.size !== size || hit.mtimeMs !== mtimeMs) {
        if (hit) indexCache.delete(filePath);
        return null;
    }
    indexCache.delete(filePath);
    indexCache.set(filePath, hit);
    return hit as Extract<CachedIndexEntry, { kind: K }>;
}

function setCachedIndex(filePath: string, entry: CachedIndexEntry): void {
    indexCache.delete(filePath);
    indexCache.set(filePath, entry);
    if (indexCache.size > MAX_INDEX_CACHE_ENTRIES) {
        const oldest = indexCache.keys().next().value;
        if (oldest !== undefined) indexCache.delete(oldest);
    }
}

export function clearTrajectoryIndexCache(): void {
    indexCache.clear();
}

interface ProgressiveIndexConfig {
    kindLabel: string;
    emptyError: string;
    budgetMs: number;
    count: () => number;
    hasMore: () => boolean;
    step: () => Promise<boolean>;
    onComplete: () => void;
    onFrameCount?: (frameCount: number, done: boolean) => void;
    handle: FileHandle;
}

async function createProgressiveScan(cfg: ProgressiveIndexConfig) {
    let closed = false;
    let scanFinished = false;
    const waiters = new Set<() => void>();
    const wakeWaiters = () => {
        for (const fn of [...waiters]) fn();
    };

    const startAt = performance.now();
    while (!closed && await cfg.step()) {
        if (cfg.count() >= 2 && performance.now() - startAt >= cfg.budgetMs && cfg.hasMore()) {
            break;
        }
    }
    if (cfg.count() === 0) {
        throw new Error(cfg.emptyError);
    }

    const startBackground = (): Promise<number> => {
        if (!cfg.hasMore()) {
            scanFinished = true;
            cfg.onComplete();
            return Promise.resolve(cfg.count());
        }
        return (async () => {
            let lastNotify = performance.now();
            try {
                while (!closed && await cfg.step()) {
                    wakeWaiters();
                    const now = performance.now();
                    if (cfg.onFrameCount && now - lastNotify >= PROGRESS_NOTIFY_INTERVAL_MS) {
                        lastNotify = now;
                        cfg.onFrameCount(cfg.count(), false);
                    }
                }
            } catch {
                // Keep frames indexed before any trailing truncated block.
            }
            scanFinished = true;
            wakeWaiters();
            if (!closed) {
                cfg.onComplete();
                cfg.onFrameCount?.(cfg.count(), true);
            }
            return cfg.count();
        })();
    };

    return {
        isClosed: () => closed,
        startBackground,
        async ensureFrame(frameIndex: number): Promise<void> {
            if (closed) throw new Error('Trajectory stream is closed.');
            if (!Number.isSafeInteger(frameIndex) || frameIndex < 0) {
                throw new RangeError(`${cfg.kindLabel} frame ${frameIndex} out of range [0, ${cfg.count()}).`);
            }
            while (!closed && !scanFinished && frameIndex >= cfg.count()) {
                await new Promise<void>(resolve => {
                    const check = () => {
                        if (closed || scanFinished || frameIndex < cfg.count()) {
                            waiters.delete(check);
                            resolve();
                        }
                    };
                    waiters.add(check);
                });
            }
            if (closed) throw new Error('Trajectory stream is closed.');
            assertValidFrameIndex(cfg.kindLabel, frameIndex, cfg.count());
        },
        async close(indexingDone: Promise<number>): Promise<void> {
            if (closed) return;
            closed = true;
            wakeWaiters();
            await indexingDone.catch(() => {});
            await cfg.handle.close();
        },
    };
}

// ---------------------------------------------------------------------------
// XTC (classic magic 1995 and GROMACS 2023+ magic 2023)
// ---------------------------------------------------------------------------

const XTC_MAGIC_1995 = 1995;
const XTC_MAGIC_2023 = 2023;
const XTC_FIRST_IDX = 9;
const XTC_MAGIC_INTS = new Uint32Array([
    0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 10, 12, 16, 20, 25, 32, 40, 50, 64,
    80, 101, 128, 161, 203, 256, 322, 406, 512, 645, 812, 1024, 1290,
    1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192, 10321, 13003,
    16384, 20642, 26007, 32768, 41285, 52015, 65536, 82570, 104031,
    131072, 165140, 208063, 262144, 330280, 416127, 524287, 660561,
    832255, 1048576, 1321122, 1664510, 2097152, 2642245, 3329021,
    4194304, 5284491, 6658042, 8388607, 10568983, 13316085, 16777216,
]);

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

function decodeXtcInternal(
    chunk: Uint8Array,
    allowCompact: boolean,
    outBuf?: Float32Array,
): EncodedFrame {
    if (chunk.byteLength < 56) {
        throw new Error('Truncated XTC frame header.');
    }
    const dv = new DataView(chunk.buffer, chunk.byteOffset, chunk.byteLength);
    const magic = dv.getInt32(0, false);
    if (magic !== XTC_MAGIC_1995 && magic !== XTC_MAGIC_2023) {
        throw new Error(`Invalid XTC frame magic: ${magic}.`);
    }
    const natoms = dv.getInt32(4, false);
    if (natoms <= 0 || natoms > MAX_TRAJECTORY_ATOMS) {
        throw new Error(`Invalid XTC atom count: ${natoms}.`);
    }

    if (natoms <= 9) {
        if (chunk.byteLength < 56 + natoms * 12) {
            throw new Error('Truncated XTC uncompressed frame.');
        }
        const out = outBuf && outBuf.length === natoms * 3 ? outBuf : new Float32Array(natoms * 3);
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
        return { encoding: 'float32', data: out, byteLength: out.byteLength };
    }

    const headerBytes = magic === XTC_MAGIC_2023 ? 96 : 92;
    if (chunk.byteLength < headerBytes) {
        throw new Error('Truncated XTC compressed frame header.');
    }
    const lsize = dv.getInt32(52, false);
    if (lsize !== natoms) {
        throw new Error(`Mismatched XTC compressed atom count (${lsize} vs ${natoms}).`);
    }
    const precision = dv.getFloat32(56, false);
    if (!Number.isFinite(precision) || precision <= 0) {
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
    let smallidx = dv.getInt32(84, false);
    if (smallidx < 0 || smallidx >= XTC_MAGIC_INTS.length || XTC_MAGIC_INTS[smallidx] === 0) {
        throw new Error(`Invalid XTC smallidx: ${smallidx}.`);
    }
    const bytecnt = magic === XTC_MAGIC_2023
        ? Number(dv.getBigUint64(88, false))
        : dv.getUint32(88, false);
    if (!Number.isSafeInteger(bytecnt) || bytecnt < 0 || headerBytes + bytecnt > chunk.byteLength) {
        throw new Error('Truncated XTC compressed bitstream.');
    }

    const sizeX = maxx - minx + 1;
    const sizeY = maxy - miny + 1;
    const sizeZ = maxz - minz + 1;
    const scaleAngstrom = 10.0 / precision;

    const useCompact = allowCompact
        && sizeX <= 65536
        && sizeY <= 65536
        && sizeZ <= 65536
        && Math.abs(minx) <= MAX_SAFE_ORIGIN
        && Math.abs(miny) <= MAX_SAFE_ORIGIN
        && Math.abs(minz) <= MAX_SAFE_ORIGIN
        && Number.isFinite(scaleAngstrom)
        && scaleAngstrom > 0;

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

    let tmpIdx = smallidx - 1;
    if (XTC_FIRST_IDX > tmpIdx) tmpIdx = XTC_FIRST_IDX;
    let smaller = (XTC_MAGIC_INTS[tmpIdx] / 2) | 0;
    let smallnum = (XTC_MAGIC_INTS[smallidx] / 2) | 0;
    let sizeSmall = XTC_MAGIC_INTS[smallidx];

    let byteCursor = headerBytes;
    const byteEnd = headerBytes + bytecnt;
    let lastBB0 = 0;
    let lastBB1 = 0;
    const intBytes = new Uint8Array(16);

    const nextByte = (): number => {
        if (byteCursor >= byteEnd) {
            throw new Error('Truncated XTC compressed bitstream.');
        }
        return chunk[byteCursor++];
    };

    const readBits = (nBits: number): number => {
        let rem = nBits;
        const mask = rem === 32 ? 0xffffffff : (1 << rem) - 1;
        let num = 0;
        while (rem >= 8) {
            lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
            num |= (lastBB1 >>> lastBB0) << (rem - 8);
            rem -= 8;
        }
        if (rem > 0) {
            if (lastBB0 < rem) {
                lastBB0 += 8;
                lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
            }
            lastBB0 -= rem;
            num |= (lastBB1 >>> lastBB0) & ((1 << rem) - 1);
        }
        return (num & mask) >>> 0;
    };

    const u16Out = useCompact ? new Uint16Array(natoms * 3) : null;
    const f32Out = useCompact
        ? null
        : (outBuf && outBuf.length === natoms * 3 ? outBuf : new Float32Array(natoms * 3));
    const xOut = (u16Out ?? f32Out!).subarray(0, natoms);
    const yOut = (u16Out ?? f32Out!).subarray(natoms, natoms * 2);
    const zOut = (u16Out ?? f32Out!).subarray(natoms * 2, natoms * 3);

    let c0 = 0, c1 = 0, c2 = 0;
    let p0 = 0, p1 = 0, p2 = 0;
    let lfp = 0;
    let run = 0;
    let i = 0;
    let oob = 0;

    while (i < lsize) {
        if (bitsize === 0) {
            c0 = readBits(bitsizeX);
            c1 = readBits(bitsizeY);
            c2 = readBits(bitsizeZ);
        } else if (bitsize <= 32) {
            let rem = bitsize;
            let shift = 0;
            let val = 0;
            while (rem > 8) {
                lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                val = (val | (((lastBB1 >>> lastBB0) & 0xff) << shift)) >>> 0;
                shift += 8;
                rem -= 8;
            }
            val = (val | (readBits(rem) << shift)) >>> 0;
            const q2 = (val / sizeZ) >>> 0;
            c2 = val - q2 * sizeZ;
            const q1 = (q2 / sizeY) >>> 0;
            c1 = q2 - q1 * sizeY;
            c0 = q1;
        } else if (bitsize <= 53) {
            let rem = bitsize;
            let lo = 0;
            let nBytes = 0;
            while (rem > 8 && nBytes < 4) {
                lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                lo = (lo | (((lastBB1 >>> lastBB0) & 0xff) << (nBytes * 8))) >>> 0;
                nBytes++;
                rem -= 8;
            }
            let hi = 0;
            let hiShift = 0;
            while (rem > 8) {
                lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                hi |= ((lastBB1 >>> lastBB0) & 0xff) << hiShift;
                hiShift += 8;
                rem -= 8;
            }
            const top = readBits(rem);
            if (nBytes < 4) lo = (lo | (top << (nBytes * 8))) >>> 0;
            else hi |= top << hiShift;
            const val = hi * TWO_POW_32 + lo;
            const q2 = Math.floor(val / sizeZ);
            c2 = val - q2 * sizeZ;
            const q1 = Math.floor(q2 / sizeY);
            c1 = q2 - q1 * sizeY;
            c0 = q1;
        } else {
            let rem = bitsize;
            let nBytes = 0;
            while (rem > 8) {
                lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                intBytes[nBytes++] = (lastBB1 >>> lastBB0) & 0xff;
                rem -= 8;
            }
            if (rem > 0) intBytes[nBytes++] = readBits(rem);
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
        i++;
        c0 += minx;
        c1 += miny;
        c2 += minz;
        p0 = c0;
        p1 = c1;
        p2 = c2;

        if (lastBB0 < 1) {
            lastBB0 += 8;
            lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
        }
        lastBB0 -= 1;
        const flag = (lastBB1 >>> lastBB0) & 1;

        let isSmaller = 0;
        if (flag === 1) {
            if (lastBB0 < 5) {
                lastBB0 += 8;
                lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
            }
            lastBB0 -= 5;
            run = (lastBB1 >>> lastBB0) & 0x1f;
            isSmaller = run % 3;
            run -= isSmaller;
            isSmaller--;
        }

        if (run > 0) {
            if (lfp + 1 + run / 3 > natoms) {
                throw new Error('Corrupted XTC run length exceeds atom count.');
            }
            for (let k = 0; k < run; k += 3) {
                if (smallidx <= 32) {
                    let rem = smallidx;
                    let shift = 0;
                    let val = 0;
                    while (rem > 8) {
                        lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                        val = (val | (((lastBB1 >>> lastBB0) & 0xff) << shift)) >>> 0;
                        shift += 8;
                        rem -= 8;
                    }
                    if (lastBB0 < rem) {
                        lastBB0 += 8;
                        lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                    }
                    lastBB0 -= rem;
                    val = (val | (((lastBB1 >>> lastBB0) & ((1 << rem) - 1)) << shift)) >>> 0;
                    const q2 = (val / sizeSmall) >>> 0;
                    c2 = val - q2 * sizeSmall;
                    const q1 = (q2 / sizeSmall) >>> 0;
                    c1 = q2 - q1 * sizeSmall;
                    c0 = q1;
                } else if (smallidx <= 53) {
                    let rem = smallidx;
                    let lo = 0;
                    for (let b = 0; b < 4; b++) {
                        lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                        lo = (lo | (((lastBB1 >>> lastBB0) & 0xff) << (b * 8))) >>> 0;
                        rem -= 8;
                    }
                    let hi = 0;
                    let hiShift = 0;
                    while (rem > 8) {
                        lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                        hi |= ((lastBB1 >>> lastBB0) & 0xff) << hiShift;
                        hiShift += 8;
                        rem -= 8;
                    }
                    hi |= readBits(rem) << hiShift;
                    const val = hi * TWO_POW_32 + lo;
                    const q2 = Math.floor(val / sizeSmall);
                    c2 = val - q2 * sizeSmall;
                    const q1 = Math.floor(q2 / sizeSmall);
                    c1 = q2 - q1 * sizeSmall;
                    c0 = q1;
                } else {
                    let rem = smallidx;
                    let nBytes = 0;
                    while (rem > 8) {
                        lastBB1 = ((lastBB1 << 8) | nextByte()) >>> 0;
                        intBytes[nBytes++] = (lastBB1 >>> lastBB0) & 0xff;
                        rem -= 8;
                    }
                    if (rem > 0) intBytes[nBytes++] = readBits(rem);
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
                }
                i++;
                c0 += p0 - smallnum;
                c1 += p1 - smallnum;
                c2 += p2 - smallnum;
                if (k === 0) {
                    let tmp = c0; c0 = p0; p0 = tmp;
                    tmp = c1; c1 = p1; p1 = tmp;
                    tmp = c2; c2 = p2; p2 = tmp;
                    if (useCompact) {
                        const sx = p0 - minx, sy = p1 - miny, sz = p2 - minz;
                        oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                        xOut[lfp] = sx;
                        yOut[lfp] = sy;
                        zOut[lfp] = sz;
                    } else {
                        xOut[lfp] = p0 * scaleAngstrom;
                        yOut[lfp] = p1 * scaleAngstrom;
                        zOut[lfp] = p2 * scaleAngstrom;
                    }
                    lfp++;
                } else {
                    p0 = c0;
                    p1 = c1;
                    p2 = c2;
                }
                if (useCompact) {
                    const sx = c0 - minx, sy = c1 - miny, sz = c2 - minz;
                    oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                    xOut[lfp] = sx;
                    yOut[lfp] = sy;
                    zOut[lfp] = sz;
                } else {
                    xOut[lfp] = c0 * scaleAngstrom;
                    yOut[lfp] = c1 * scaleAngstrom;
                    zOut[lfp] = c2 * scaleAngstrom;
                }
                lfp++;
            }
        } else {
            if (lfp >= natoms) {
                throw new Error('Corrupted XTC atom count.');
            }
            if (useCompact) {
                const sx = c0 - minx, sy = c1 - miny, sz = c2 - minz;
                oob |= sx | sy | sz | (65535 - sx) | (65535 - sy) | (65535 - sz);
                xOut[lfp] = sx;
                yOut[lfp] = sy;
                zOut[lfp] = sz;
            } else {
                xOut[lfp] = c0 * scaleAngstrom;
                yOut[lfp] = c1 * scaleAngstrom;
                zOut[lfp] = c2 * scaleAngstrom;
            }
            lfp++;
        }

        smallidx += isSmaller;
        if (smallidx < XTC_FIRST_IDX || smallidx >= XTC_MAGIC_INTS.length || !XTC_MAGIC_INTS[smallidx]) {
            throw new Error('Corrupted XTC compressed block.');
        }
        if (isSmaller < 0) {
            smallnum = smaller;
            smaller = smallidx > XTC_FIRST_IDX ? (XTC_MAGIC_INTS[smallidx - 1] / 2) | 0 : 0;
        } else if (isSmaller > 0) {
            smaller = smallnum;
            smallnum = (XTC_MAGIC_INTS[smallidx] / 2) | 0;
        }
        sizeSmall = XTC_MAGIC_INTS[smallidx];
    }

    if (lfp !== natoms) {
        throw new Error('Corrupted XTC frame decoded incomplete atom count.');
    }
    if (useCompact) {
        if (oob < 0) {
            return decodeXtcInternal(chunk, false, outBuf);
        }
        return {
            encoding: 'uint16',
            data: u16Out!,
            byteLength: u16Out!.byteLength,
            origin: [minx, miny, minz],
            scale: scaleAngstrom,
        };
    }
    return { encoding: 'float32', data: f32Out!, byteLength: f32Out!.byteLength };
}

export function decodeXtcFrame(chunk: Uint8Array, outBuf?: Float32Array): Float32Array {
    return (decodeXtcInternal(chunk, false, outBuf) as { data: Float32Array }).data;
}

export function decodeXtcFrameCompact(chunk: Uint8Array): EncodedFrame {
    return decodeXtcInternal(chunk, true);
}

export async function openXtcStreamer(
    filePath: string,
    options: StreamerOptions = {},
): Promise<TrajectoryStreamer> {
    const handle = await open(filePath, 'r');
    try {
        const stats = await handle.stat();
        const fileSize = stats.size;
        const mtimeMs = stats.mtimeMs;
        const scratch = createScratchPool();

        const cached = getCachedIndex(filePath, 'xtc', fileSize, mtimeMs);
        if (cached) {
            let closed = false;
            const readRawChunk = async (frameIndex: number) => {
                if (closed) throw new Error('Trajectory stream is closed.');
                assertValidFrameIndex('XTC', frameIndex, cached.offsets.length);
                const len = cached.byteLengths[frameIndex];
                const slot = scratch.acquire(len);
                try {
                    const got = await readExact(handle, slot.buf, cached.offsets[frameIndex], len);
                    if (got < len) throw new Error(`Unexpected EOF reading XTC frame ${frameIndex}.`);
                    return slot;
                } catch (err) {
                    slot.release();
                    throw err;
                }
            };
            return {
                atomCount: cached.atomCount,
                frameCount: cached.offsets.length,
                indexingDone: Promise.resolve(cached.offsets.length),
                async readFrame(frameIndex: number): Promise<Float32Array> {
                    const slot = await readRawChunk(frameIndex);
                    try {
                        return decodeXtcFrame(slot.buf);
                    } finally {
                        slot.release();
                    }
                },
                async readCompactFrame(frameIndex: number): Promise<EncodedFrame> {
                    const slot = await readRawChunk(frameIndex);
                    try {
                        return decodeXtcFrameCompact(slot.buf);
                    } finally {
                        slot.release();
                    }
                },
                async close(): Promise<void> {
                    if (closed) return;
                    closed = true;
                    await handle.close();
                },
            };
        }

        const windowBuf = new Uint8Array(Math.min(HEADER_SCAN_WINDOW_BYTES, Math.max(96, fileSize)));
        const windowDv = new DataView(windowBuf.buffer);
        let winStart = -1;
        let winLen = 0;
        const offsets = new GrowableFloat64();
        const byteLengths = new GrowableFloat64();
        let atomCount = 0;
        let offset = 0;

        const scan = await createProgressiveScan({
            kindLabel: 'XTC',
            emptyError: 'XTC trajectory contains no complete frames.',
            budgetMs: options.initialIndexBudgetMs ?? DEFAULT_INITIAL_INDEX_BUDGET_MS,
            count: () => offsets.length,
            hasMore: () => offset + 56 <= fileSize,
            onFrameCount: options.onFrameCount,
            handle,
            onComplete: () => {
                setCachedIndex(filePath, {
                    kind: 'xtc',
                    size: fileSize,
                    mtimeMs,
                    atomCount,
                    offsets: offsets.seal(),
                    byteLengths: byteLengths.seal(),
                });
            },
            step: async () => {
                if (offset + 56 > fileSize) return false;
                const needBytes = Math.min(96, fileSize - offset);
                if (winStart < 0 || offset < winStart || offset + needBytes > winStart + winLen) {
                    const toRead = Math.min(windowBuf.byteLength, fileSize - offset);
                    winLen = await readExact(handle, windowBuf, offset, toRead);
                    winStart = offset;
                }
                const rel = offset - winStart;
                const avail = winLen - rel;
                if (avail < 56) return false;
                const magic = windowDv.getInt32(rel, false);
                if (magic !== XTC_MAGIC_1995 && magic !== XTC_MAGIC_2023) {
                    if (offsets.length === 0) throw new Error(`Not a valid GROMACS XTC file (magic ${magic}).`);
                    return false;
                }
                const natoms = windowDv.getInt32(rel + 4, false);
                if (natoms <= 0 || natoms > MAX_TRAJECTORY_ATOMS) {
                    if (offsets.length === 0) throw new Error('XTC file contains zero or invalid atom count.');
                    return false;
                }
                if (atomCount === 0) atomCount = natoms;
                else if (natoms !== atomCount) {
                    throw new Error(`Inconsistent atom count across XTC frames (${atomCount} vs ${natoms}).`);
                }
                let frameBytes: number;
                if (natoms <= 9) {
                    frameBytes = 56 + natoms * 12;
                } else {
                    const headerBytes = magic === XTC_MAGIC_2023 ? 96 : 92;
                    if (avail < headerBytes) return false;
                    const bytecnt = magic === XTC_MAGIC_2023
                        ? Number(windowDv.getBigUint64(rel + 88, false))
                        : windowDv.getUint32(rel + 88, false);
                    if (!Number.isSafeInteger(bytecnt) || bytecnt < 0) return false;
                    frameBytes = headerBytes + Math.ceil(bytecnt / 4) * 4;
                }
                if (offset + frameBytes > fileSize) return false;
                offsets.push(offset);
                byteLengths.push(frameBytes);
                offset += frameBytes;
                return true;
            },
        });

        const indexingDone = scan.startBackground();
        const readRawChunk = async (frameIndex: number) => {
            await scan.ensureFrame(frameIndex);
            const len = byteLengths.at(frameIndex);
            const slot = scratch.acquire(len);
            try {
                const got = await readExact(handle, slot.buf, offsets.at(frameIndex), len);
                if (got < len) throw new Error(`Unexpected EOF reading XTC frame ${frameIndex}.`);
                return slot;
            } catch (err) {
                slot.release();
                throw err;
            }
        };

        return {
            atomCount,
            get frameCount() {
                return offsets.length;
            },
            indexingDone,
            async readFrame(frameIndex: number): Promise<Float32Array> {
                const slot = await readRawChunk(frameIndex);
                try {
                    return decodeXtcFrame(slot.buf);
                } finally {
                    slot.release();
                }
            },
            async readCompactFrame(frameIndex: number): Promise<EncodedFrame> {
                const slot = await readRawChunk(frameIndex);
                try {
                    return decodeXtcFrameCompact(slot.buf);
                } finally {
                    slot.release();
                }
            },
            close: () => scan.close(indexingDone),
        };
    } catch (error) {
        await handle.close();
        throw error;
    }
}

// ---------------------------------------------------------------------------
// TRR (single and double precision, with O(1) uniform-stride fast path)
// ---------------------------------------------------------------------------

const TRR_MAGIC = 1993;

interface ParsedTrrHeader {
    readonly coordOffsetInFrame: number;
    readonly coordBytes: number;
    readonly frameStride: number;
    readonly natoms: number;
    readonly doublePrecision: boolean;
}

function parseTrrHeaderAt(dv: DataView, base: number, avail: number): ParsedTrrHeader | null {
    if (avail < 64) return null;
    const magic = dv.getInt32(base, false);
    if (magic !== TRR_MAGIC) return null;
    const versionSize = dv.getInt32(base + 8, false);
    if (versionSize < 0 || versionSize > 256) return null;
    const paddedVersion = Math.ceil(versionSize / 4) * 4;
    const sizesStart = 12 + paddedVersion;
    if (sizesStart + 52 > avail) return null;

    const irSize = dv.getInt32(base + sizesStart, false);
    const eSize = dv.getInt32(base + sizesStart + 4, false);
    const boxSize = dv.getInt32(base + sizesStart + 8, false);
    const virSize = dv.getInt32(base + sizesStart + 12, false);
    const presSize = dv.getInt32(base + sizesStart + 16, false);
    const topSize = dv.getInt32(base + sizesStart + 20, false);
    const symSize = dv.getInt32(base + sizesStart + 24, false);
    const coordSize = dv.getInt32(base + sizesStart + 28, false);
    const velocitySize = dv.getInt32(base + sizesStart + 32, false);
    const forceSize = dv.getInt32(base + sizesStart + 36, false);
    const natoms = dv.getInt32(base + sizesStart + 40, false);
    if (natoms <= 0 || natoms > MAX_TRAJECTORY_ATOMS) return null;
    if (
        irSize < 0 || eSize < 0 || boxSize < 0 || virSize < 0 || presSize < 0
        || topSize < 0 || symSize < 0 || coordSize < 0 || velocitySize < 0 || forceSize < 0
    ) {
        throw new Error('Corrupted TRR header with negative section size.');
    }

    const floatSize = coordSize > 0
        ? coordSize / (natoms * 3)
        : boxSize > 0
            ? boxSize / 9
            : velocitySize > 0
                ? velocitySize / (natoms * 3)
                : forceSize > 0
                    ? forceSize / (natoms * 3)
                    : 4;
    if (floatSize !== 4 && floatSize !== 8) {
        throw new Error(`Unsupported TRR floating-point byte width: ${floatSize}.`);
    }
    if (coordSize !== 0 && coordSize !== natoms * 3 * floatSize) {
        throw new Error(`Corrupted TRR coordinate block size (${coordSize} bytes for ${natoms} atoms).`);
    }
    if (velocitySize !== 0 && velocitySize !== natoms * 3 * floatSize) {
        throw new Error(`Corrupted TRR velocity block size (${velocitySize} bytes for ${natoms} atoms).`);
    }
    if (forceSize !== 0 && forceSize !== natoms * 3 * floatSize) {
        throw new Error(`Corrupted TRR force block size (${forceSize} bytes for ${natoms} atoms).`);
    }

    const afterHeader = sizesStart + 52 + 2 * floatSize + irSize + eSize;
    const coordOffsetInFrame = afterHeader + boxSize + virSize + presSize + topSize + symSize;
    const frameStride = coordOffsetInFrame + coordSize + velocitySize + forceSize;
    if (!Number.isSafeInteger(frameStride) || frameStride <= 0) return null;
    return {
        coordOffsetInFrame,
        coordBytes: coordSize,
        frameStride,
        natoms,
        doublePrecision: floatSize === 8,
    };
}

function decodeBigEndianPlanar(
    raw: Uint8Array,
    atomCount: number,
    doublePrecision: boolean,
    scale: number,
): Float32Array {
    const out = new Float32Array(atomCount * 3);
    const xOut = out.subarray(0, atomCount);
    const yOut = out.subarray(atomCount, atomCount * 2);
    const zOut = out.subarray(atomCount * 2, atomCount * 3);

    if (HOST_LITTLE_ENDIAN && raw.byteOffset % (doublePrecision ? 8 : 4) === 0) {
        const nodeBuf = Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength);
        if (doublePrecision) {
            nodeBuf.swap64();
            const f64 = new Float64Array(raw.buffer, raw.byteOffset, atomCount * 3);
            let p = 0;
            for (let i = 0; i < atomCount; i++) {
                xOut[i] = f64[p] * scale;
                yOut[i] = f64[p + 1] * scale;
                zOut[i] = f64[p + 2] * scale;
                p += 3;
            }
        } else {
            nodeBuf.swap32();
            const f32 = new Float32Array(raw.buffer, raw.byteOffset, atomCount * 3);
            let p = 0;
            for (let i = 0; i < atomCount; i++) {
                xOut[i] = f32[p] * scale;
                yOut[i] = f32[p + 1] * scale;
                zOut[i] = f32[p + 2] * scale;
                p += 3;
            }
        }
        return out;
    }

    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    if (doublePrecision) {
        let p = 0;
        for (let i = 0; i < atomCount; i++) {
            xOut[i] = dv.getFloat64(p, false) * scale;
            yOut[i] = dv.getFloat64(p + 8, false) * scale;
            zOut[i] = dv.getFloat64(p + 16, false) * scale;
            p += 24;
        }
    } else {
        let p = 0;
        for (let i = 0; i < atomCount; i++) {
            xOut[i] = dv.getFloat32(p, false) * scale;
            yOut[i] = dv.getFloat32(p + 4, false) * scale;
            zOut[i] = dv.getFloat32(p + 8, false) * scale;
            p += 12;
        }
    }
    return out;
}

export async function openTrrStreamer(
    filePath: string,
    options: StreamerOptions = {},
): Promise<TrajectoryStreamer> {
    const handle = await open(filePath, 'r');
    try {
        const stats = await handle.stat();
        const fileSize = stats.size;
        const mtimeMs = stats.mtimeMs;
        const scratch = createScratchPool();

        const probe = new Uint8Array(256);
        const probeDv = new DataView(probe.buffer);
        const firstRead = await readExact(handle, probe, 0, Math.min(256, fileSize));
        if (firstRead < 64) throw new Error('TRR trajectory contains no coordinate frames.');
        const firstMagic = probeDv.getInt32(0, false);
        if (firstMagic !== TRR_MAGIC) {
            throw new Error(`Not a valid GROMACS TRR file (magic ${firstMagic}).`);
        }
        const firstHdr = parseTrrHeaderAt(probeDv, 0, firstRead);
        if (firstHdr && firstHdr.coordBytes > 0 && fileSize >= firstHdr.frameStride && fileSize % firstHdr.frameStride === 0) {
            const totalFrames = fileSize / firstHdr.frameStride;
            let uniform = true;
            if (totalFrames >= 2) {
                const checkOffsets = totalFrames === 2
                    ? [firstHdr.frameStride]
                    : [firstHdr.frameStride, (totalFrames - 1) * firstHdr.frameStride];
                for (const checkPos of checkOffsets) {
                    const got = await readExact(handle, probe, checkPos, Math.min(256, fileSize - checkPos));
                    const hdr = parseTrrHeaderAt(probeDv, 0, got);
                    if (
                        !hdr
                        || hdr.natoms !== firstHdr.natoms
                        || hdr.coordBytes !== firstHdr.coordBytes
                        || hdr.coordOffsetInFrame !== firstHdr.coordOffsetInFrame
                        || hdr.frameStride !== firstHdr.frameStride
                        || hdr.doublePrecision !== firstHdr.doublePrecision
                    ) {
                        uniform = false;
                        break;
                    }
                }
            }
            if (uniform) {
                let closed = false;
                const { natoms: atomCount, frameStride, coordOffsetInFrame, coordBytes, doublePrecision } = firstHdr;
                const readFrame = async (frameIndex: number): Promise<Float32Array> => {
                    if (closed) throw new Error('Trajectory stream is closed.');
                    assertValidFrameIndex('TRR', frameIndex, totalFrames);
                    const slot = scratch.acquire(coordBytes);
                    try {
                        const pos = frameIndex * frameStride + coordOffsetInFrame;
                        const got = await readExact(handle, slot.buf, pos, coordBytes);
                        if (got < coordBytes) throw new Error(`Unexpected EOF reading TRR frame ${frameIndex}.`);
                        return decodeBigEndianPlanar(slot.buf, atomCount, doublePrecision, 10);
                    } finally {
                        slot.release();
                    }
                };
                return {
                    atomCount,
                    frameCount: totalFrames,
                    indexingDone: Promise.resolve(totalFrames),
                    readFrame,
                    readCompactFrame: asFloat32Encoded(readFrame),
                    async close(): Promise<void> {
                        if (closed) return;
                        closed = true;
                        await handle.close();
                    },
                };
            }
        }

        const cached = getCachedIndex(filePath, 'trr', fileSize, mtimeMs);
        if (cached) {
            let closed = false;
            const readFrame = async (frameIndex: number): Promise<Float32Array> => {
                if (closed) throw new Error('Trajectory stream is closed.');
                assertValidFrameIndex('TRR', frameIndex, cached.coordOffsets.length);
                const bytes = cached.coordBytes[frameIndex];
                const slot = scratch.acquire(bytes);
                try {
                    const got = await readExact(handle, slot.buf, cached.coordOffsets[frameIndex], bytes);
                    if (got < bytes) throw new Error(`Unexpected EOF reading TRR frame ${frameIndex}.`);
                    return decodeBigEndianPlanar(slot.buf, cached.atomCount, cached.doubleMask[frameIndex] === 1, 10);
                } finally {
                    slot.release();
                }
            };
            return {
                atomCount: cached.atomCount,
                frameCount: cached.coordOffsets.length,
                indexingDone: Promise.resolve(cached.coordOffsets.length),
                readFrame,
                readCompactFrame: asFloat32Encoded(readFrame),
                async close(): Promise<void> {
                    if (closed) return;
                    closed = true;
                    await handle.close();
                },
            };
        }

        const coordOffsets = new GrowableFloat64();
        const coordBytesArr = new GrowableUint32();
        const doubleFlags: number[] = [];
        let atomCount = 0;
        let offset = 0;

        const scan = await createProgressiveScan({
            kindLabel: 'TRR',
            emptyError: 'TRR trajectory contains no coordinate frames.',
            budgetMs: options.initialIndexBudgetMs ?? DEFAULT_INITIAL_INDEX_BUDGET_MS,
            count: () => coordOffsets.length,
            hasMore: () => offset + 64 <= fileSize,
            onFrameCount: options.onFrameCount,
            handle,
            onComplete: () => {
                setCachedIndex(filePath, {
                    kind: 'trr',
                    size: fileSize,
                    mtimeMs,
                    atomCount,
                    coordOffsets: coordOffsets.seal(),
                    coordBytes: coordBytesArr.seal(),
                    doubleMask: Uint8Array.from(doubleFlags),
                });
            },
            step: async () => {
                if (offset + 64 > fileSize) return false;
                const read = await readExact(handle, probe, offset, Math.min(256, fileSize - offset));
                if (read < 64) return false;
                const magic = probeDv.getInt32(0, false);
                if (magic !== TRR_MAGIC) {
                    if (coordOffsets.length === 0) throw new Error(`Not a valid GROMACS TRR file (magic ${magic}).`);
                    return false;
                }
                const hdr = parseTrrHeaderAt(probeDv, 0, read);
                if (!hdr) return false;
                const nextOffset = offset + hdr.frameStride;
                if (nextOffset > fileSize) return false;
                if (hdr.coordBytes > 0) {
                    if (atomCount === 0) atomCount = hdr.natoms;
                    else if (hdr.natoms !== atomCount) {
                        throw new Error(`Inconsistent atom count across TRR frames (${atomCount} vs ${hdr.natoms}).`);
                    }
                    coordOffsets.push(offset + hdr.coordOffsetInFrame);
                    coordBytesArr.push(hdr.coordBytes);
                    doubleFlags.push(hdr.doublePrecision ? 1 : 0);
                }
                offset = nextOffset;
                return true;
            },
        });

        const indexingDone = scan.startBackground();
        const readFrame = async (frameIndex: number): Promise<Float32Array> => {
            await scan.ensureFrame(frameIndex);
            const bytes = coordBytesArr.at(frameIndex);
            const slot = scratch.acquire(bytes);
            try {
                const got = await readExact(handle, slot.buf, coordOffsets.at(frameIndex), bytes);
                if (got < bytes) throw new Error(`Unexpected EOF reading TRR frame ${frameIndex}.`);
                return decodeBigEndianPlanar(slot.buf, atomCount, doubleFlags[frameIndex] === 1, 10);
            } finally {
                slot.release();
            }
        };

        return {
            atomCount,
            get frameCount() {
                return coordOffsets.length;
            },
            indexingDone,
            readFrame,
            readCompactFrame: asFloat32Encoded(readFrame),
            close: () => scan.close(indexingDone),
        };
    } catch (error) {
        await handle.close();
        throw error;
    }
}

// ---------------------------------------------------------------------------
// DCD (O(1) random-access seek across arbitrary file sizes)
// ---------------------------------------------------------------------------

export async function openDcdStreamer(filePath: string): Promise<TrajectoryStreamer> {
    const handle = await open(filePath, 'r');
    try {
        const { size: fileSize } = await handle.stat();
        const scratch = createScratchPool();
        const headProbe = new Uint8Array(Math.min(4096, fileSize));
        const read = await readExact(handle, headProbe, 0, headProbe.byteLength);
        if (read < 104) throw new Error('DCD file is truncated.');
        const dv = new DataView(headProbe.buffer);

        let littleEndian: boolean;
        if (dv.getInt32(0, true) === 84) littleEndian = true;
        else if (dv.getInt32(0, false) === 84) littleEndian = false;
        else throw new Error('Invalid DCD header record length.');

        const magic = String.fromCharCode(headProbe[4], headProbe[5], headProbe[6], headProbe[7]);
        if (magic !== 'CORD') throw new Error(`Unsupported DCD magic '${magic}'.`);
        if (dv.getInt32(88, littleEndian) !== 84) throw new Error('Corrupted DCD header block.');

        const namnf = dv.getInt32(40, littleEndian);
        if (namnf < 0) throw new Error('Corrupted DCD header (negative fixed-atom count).');
        if (namnf > 0) throw new Error('DCD trajectories with fixed atoms (NAMNF > 0) are not supported.');

        const isCharmm = dv.getInt32(84, littleEndian) !== 0;
        const extraBlock = isCharmm && dv.getInt32(48, littleEndian) !== 0;
        const fourDims = isCharmm && dv.getInt32(52, littleEndian) === 1;

        const titleLen = dv.getInt32(92, littleEndian);
        if (titleLen < 0 || titleLen > 16 * 1024 * 1024) {
            throw new Error(`Invalid DCD title block length: ${titleLen}.`);
        }
        const natomPos = 100 + titleLen;
        let natomBuf = headProbe;
        let natomDv = dv;
        let localNatomPos = natomPos;
        if (natomPos + 12 > read) {
            natomBuf = new Uint8Array(24);
            const got = await readExact(handle, natomBuf, natomPos - 4, 16);
            if (got < 16) throw new Error('Truncated DCD atom-count block.');
            natomDv = new DataView(natomBuf.buffer);
            if (natomDv.getInt32(0, littleEndian) !== titleLen) {
                throw new Error('Corrupted DCD title block framing.');
            }
            localNatomPos = 4;
        } else if (dv.getInt32(96 + titleLen, littleEndian) !== titleLen) {
            throw new Error('Corrupted DCD title block framing.');
        }
        if (
            natomDv.getInt32(localNatomPos, littleEndian) !== 4
            || natomDv.getInt32(localNatomPos + 8, littleEndian) !== 4
        ) {
            throw new Error('Invalid DCD atom-count block.');
        }
        const atomCount = natomDv.getInt32(localNatomPos + 4, littleEndian);
        if (atomCount <= 0 || atomCount > MAX_TRAJECTORY_ATOMS) {
            throw new Error('DCD trajectory contains zero or invalid atom count.');
        }

        const firstFrameOffset = natomPos + 12;
        const markerBuf = new Uint8Array(8);
        const markerDv = new DataView(markerBuf.buffer);

        let extraBytes = 0;
        if (extraBlock) {
            const got = await readExact(handle, markerBuf, firstFrameOffset, 4);
            if (got < 4) throw new Error('DCD trajectory contains no frames.');
            const extraLen = markerDv.getInt32(0, littleEndian);
            if (extraLen < 0 || extraLen > 1024 * 1024) {
                throw new Error(`Corrupted DCD unit-cell block length: ${extraLen}.`);
            }
            extraBytes = 4 + extraLen + 4;
        }

        const axisBlockBytes = 4 + atomCount * 4 + 4;
        const coordSlabBytes = axisBlockBytes * 3;
        let fourDimBytes = 0;
        if (fourDims) {
            const got = await readExact(handle, markerBuf, firstFrameOffset + extraBytes + coordSlabBytes, 4);
            if (got < 4) throw new Error('Truncated DCD 4D coordinate block.');
            const fourDimLen = markerDv.getInt32(0, littleEndian);
            if (fourDimLen < 0 || fourDimLen > MAX_TRAJECTORY_ATOMS * 4) {
                throw new Error(`Corrupted DCD 4D block length: ${fourDimLen}.`);
            }
            fourDimBytes = 4 + fourDimLen + 4;
        }

        const frameStride = extraBytes + coordSlabBytes + fourDimBytes;
        if (!Number.isSafeInteger(frameStride) || frameStride <= 0 || fileSize < firstFrameOffset) {
            throw new Error('DCD trajectory contains no complete frames.');
        }
        const frameCount = Math.floor((fileSize - firstFrameOffset) / frameStride);
        if (frameCount <= 0) throw new Error('DCD trajectory contains no complete frames.');

        let closed = false;
        const readFrame = async (frameIndex: number): Promise<Float32Array> => {
            if (closed) throw new Error('Trajectory stream is closed.');
            assertValidFrameIndex('DCD', frameIndex, frameCount);
            const slabOffset = firstFrameOffset + frameIndex * frameStride + extraBytes;
            const slot = scratch.acquire(coordSlabBytes);
            try {
                const raw = slot.buf;
                const got = await readExact(handle, raw, slabOffset, coordSlabBytes);
                if (got < coordSlabBytes) throw new Error(`Unexpected EOF reading DCD frame ${frameIndex}.`);

                const slabDv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
                const expectedMarker = atomCount * 4;
                const out = new Float32Array(atomCount * 3);
                for (let axis = 0; axis < 3; axis++) {
                    const blockStart = axis * axisBlockBytes;
                    if (
                        slabDv.getInt32(blockStart, littleEndian) !== expectedMarker
                        || slabDv.getInt32(blockStart + 4 + expectedMarker, littleEndian) !== expectedMarker
                    ) {
                        throw new Error(`Corrupted DCD coordinate block at frame ${frameIndex}.`);
                    }
                    const dataStart = blockStart + 4;
                    if (littleEndian === HOST_LITTLE_ENDIAN) {
                        if ((raw.byteOffset + dataStart) % 4 === 0) {
                            const view = new Float32Array(raw.buffer, raw.byteOffset + dataStart, atomCount);
                            out.set(view, axis * atomCount);
                        } else {
                            const dstBytes = new Uint8Array(out.buffer, axis * atomCount * 4, atomCount * 4);
                            dstBytes.set(raw.subarray(dataStart, dataStart + atomCount * 4));
                        }
                    } else {
                        const dstBytes = new Uint8Array(out.buffer, axis * atomCount * 4, atomCount * 4);
                        dstBytes.set(raw.subarray(dataStart, dataStart + atomCount * 4));
                        Buffer.from(dstBytes.buffer, dstBytes.byteOffset, dstBytes.byteLength).swap32();
                    }
                }
                return out;
            } finally {
                slot.release();
            }
        };

        return {
            atomCount,
            frameCount,
            indexingDone: Promise.resolve(frameCount),
            readFrame,
            readCompactFrame: asFloat32Encoded(readFrame),
            async close(): Promise<void> {
                if (closed) return;
                closed = true;
                await handle.close();
            },
        };
    } catch (error) {
        await handle.close();
        throw error;
    }
}

// ---------------------------------------------------------------------------
// AMBER NetCDF (.nc / .nctraj, v1 classic and v2 64-bit offset)
// ---------------------------------------------------------------------------

class NetcdfHeaderNeedMore extends Error {}

interface ParsedNetcdfHeader {
    readonly atomCount: number;
    readonly frameCount: number;
    readonly coordOffset: number;
    readonly coordBytes: number;
    readonly stride: number;
    readonly elemBytes: 4 | 8;
}

async function parseNetcdfHeader(handle: FileHandle, fileSize: number): Promise<ParsedNetcdfHeader> {
    if (fileSize < 16) throw new Error('NetCDF file is truncated.');
    let windowSize = Math.min(65536, fileSize);

    while (true) {
        const headerBytes = new Uint8Array(windowSize);
        const read = await readExact(handle, headerBytes, 0, headerBytes.byteLength);
        if (read < 16) throw new Error('NetCDF file is truncated.');
        if (
            headerBytes[0] !== 0x43
            || headerBytes[1] !== 0x44
            || headerBytes[2] !== 0x46
            || (headerBytes[3] !== 1 && headerBytes[3] !== 2)
        ) {
            throw new Error('Not a valid NetCDF v3 trajectory (expected CDF\\x01 or CDF\\x02).');
        }
        try {
            const version = headerBytes[3];
            const dv = new DataView(headerBytes.buffer, 0, read);
            const decoder = new TextDecoder();
            let pos = 4;
            const requireBytes = (n: number) => {
                if (!Number.isSafeInteger(n) || n < 0 || pos + n > read) {
                    throw new NetcdfHeaderNeedMore();
                }
            };
            const align4 = () => {
                if (pos % 4 !== 0) {
                    const pad = 4 - (pos % 4);
                    requireBytes(pad);
                    pos += pad;
                }
            };
            const u32 = () => {
                requireBytes(4);
                const v = dv.getUint32(pos, false);
                pos += 4;
                return v;
            };
            const readStr = () => {
                const len = u32();
                requireBytes(len);
                const text = decoder.decode(headerBytes.subarray(pos, pos + len));
                pos += len;
                align4();
                return text;
            };
            const typeBytes = (t: number) => {
                if (t === 1 || t === 2) return 1;
                if (t === 3) return 2;
                if (t === 4 || t === 5) return 4;
                if (t === 6) return 8;
                throw new Error(`Unsupported NetCDF data type: ${t}.`);
            };
            const skipAttrs = () => {
                const tag = u32();
                const count = u32();
                if (tag === 0) return;
                for (let i = 0; i < count; i++) {
                    readStr();
                    const type = u32();
                    const n = u32();
                    const bytes = n * typeBytes(type);
                    requireBytes(bytes);
                    pos += bytes;
                    align4();
                }
            };

            const headerRecords = u32();
            const dimTag = u32();
            const dimCount = u32();
            const dims: { name: string; size: number }[] = [];
            let recordDimId = -1;
            if (dimTag !== 0) {
                if (dimCount > 65536) throw new Error('NetCDF dimension count exceeds safety limit.');
                for (let i = 0; i < dimCount; i++) {
                    const name = readStr();
                    const size = u32();
                    if (size === 0) recordDimId = i;
                    dims.push({ name, size });
                }
            }
            skipAttrs();

            const varTag = u32();
            const varCount = u32();
            if (varTag === 0 || varCount === 0) throw new Error('NetCDF trajectory contains no variables.');
            if (varCount > 65536) throw new Error('NetCDF variable count exceeds safety limit.');

            let recordStep = 0;
            let coordVar: { offset: number; size: number; type: number; dims: number[]; record: boolean } | null = null;
            for (let i = 0; i < varCount; i++) {
                const name = readStr();
                const ndim = u32();
                if (ndim > 64) throw new Error('NetCDF variable rank exceeds safety limit.');
                const varDims: number[] = [];
                for (let d = 0; d < ndim; d++) varDims.push(u32());
                skipAttrs();
                const type = u32();
                const varSize = u32();
                let varOffset: number;
                if (version === 2) {
                    requireBytes(8);
                    varOffset = Number(dv.getBigUint64(pos, false));
                    pos += 8;
                } else {
                    varOffset = u32();
                }
                const isRecord = varDims.length > 0 && varDims[0] === recordDimId;
                if (isRecord) recordStep += varSize;
                if (name === 'coordinates') {
                    coordVar = { offset: varOffset, size: varSize, type, dims: varDims, record: isRecord };
                }
            }

            if (!coordVar || (coordVar.type !== 5 && coordVar.type !== 6)) {
                throw new Error("NetCDF trajectory is missing float 'coordinates' variable.");
            }
            const expectedRank = coordVar.record ? 3 : 2;
            if (coordVar.dims.length !== expectedRank) {
                throw new Error(`NetCDF 'coordinates' variable must have rank ${expectedRank} (got ${coordVar.dims.length}).`);
            }
            const atomDimIdx = coordVar.record ? coordVar.dims[1] : coordVar.dims[0];
            const spatialDimIdx = coordVar.record ? coordVar.dims[2] : coordVar.dims[1];
            const atomCount = dims[atomDimIdx]?.size ?? 0;
            if (atomCount <= 0 || atomCount > MAX_TRAJECTORY_ATOMS) {
                throw new Error('NetCDF trajectory contains zero or invalid atom count.');
            }
            const spatialCount = dims[spatialDimIdx]?.size ?? 0;
            if (spatialCount !== 3) {
                throw new Error(`NetCDF 'coordinates' spatial dimension must be 3 (got ${spatialCount}).`);
            }
            if (!Number.isSafeInteger(coordVar.offset) || coordVar.offset < pos || coordVar.offset > fileSize) {
                throw new Error('Corrupted NetCDF coordinates data offset.');
            }

            const elemBytes: 4 | 8 = coordVar.type === 6 ? 8 : 4;
            const coordBytes = atomCount * 3 * elemBytes;
            const stride = coordVar.record ? Math.max(recordStep, coordBytes) : coordBytes;
            const computedFrames = fileSize >= coordVar.offset + coordBytes
                ? Math.floor((fileSize - coordVar.offset + (stride - coordBytes)) / stride)
                : 0;
            const frameCount = coordVar.record
                ? (headerRecords === 0xffffffff ? computedFrames : Math.min(computedFrames, headerRecords))
                : (computedFrames >= 1 ? 1 : 0);

            return {
                atomCount,
                frameCount,
                coordOffset: coordVar.offset,
                coordBytes,
                stride,
                elemBytes,
            };
        } catch (err) {
            if (err instanceof NetcdfHeaderNeedMore) {
                if (read < fileSize && windowSize < MAX_NETCDF_HEADER_BYTES) {
                    windowSize = Math.min(fileSize, MAX_NETCDF_HEADER_BYTES, windowSize * 4);
                    continue;
                }
                throw new Error('NetCDF header is truncated or exceeds maximum supported size (16 MiB).');
            }
            throw err;
        }
    }
}

export async function openNctrajStreamer(filePath: string): Promise<TrajectoryStreamer> {
    const handle = await open(filePath, 'r');
    try {
        const { size: fileSize } = await handle.stat();
        const scratch = createScratchPool();
        const { atomCount, frameCount, coordOffset, coordBytes, stride, elemBytes } = await parseNetcdfHeader(handle, fileSize);
        if (frameCount <= 0) throw new Error('NetCDF trajectory contains no complete frames.');

        let closed = false;
        const readFrame = async (frameIndex: number): Promise<Float32Array> => {
            if (closed) throw new Error('Trajectory stream is closed.');
            assertValidFrameIndex('NetCDF', frameIndex, frameCount);
            const frameOffset = coordOffset + frameIndex * stride;
            const slot = scratch.acquire(coordBytes);
            try {
                const got = await readExact(handle, slot.buf, frameOffset, coordBytes);
                if (got < coordBytes) throw new Error(`Unexpected EOF reading NetCDF frame ${frameIndex}.`);
                return decodeBigEndianPlanar(slot.buf, atomCount, elemBytes === 8, 1);
            } finally {
                slot.release();
            }
        };

        return {
            atomCount,
            frameCount,
            indexingDone: Promise.resolve(frameCount),
            readFrame,
            readCompactFrame: asFloat32Encoded(readFrame),
            async close(): Promise<void> {
                if (closed) return;
                closed = true;
                await handle.close();
            },
        };
    } catch (error) {
        await handle.close();
        throw error;
    }
}

// ---------------------------------------------------------------------------
// LAMMPS dump text trajectories (.lammpstrj)
// ---------------------------------------------------------------------------

const TIMESTEP_NEEDLE = Buffer.from('ITEM: TIMESTEP');

export function decodeLammpstrjFrame(chunk: Uint8Array, expectedAtoms?: number): { atomCount: number; coords: Float32Array } {
    const text = Buffer.from(chunk.buffer, chunk.byteOffset, chunk.byteLength).toString('latin1');
    const len = text.length;
    let pos = 0;
    const nextLine = (): string | null => {
        if (pos >= len) return null;
        const nl = text.indexOf('\n', pos);
        if (nl < 0) {
            const line = text.slice(pos).replace(/\r$/, '');
            pos = len;
            return line;
        }
        const line = text.charCodeAt(nl - 1) === 13 ? text.slice(pos, nl - 1) : text.slice(pos, nl);
        pos = nl + 1;
        return line;
    };

    let atomCount = 0;
    let boxLoX = 0, boxLoY = 0, boxLoZ = 0;
    let boxLenX = 1, boxLenY = 1, boxLenZ = 1;
    let boxXY = 0, boxXZ = 0, boxYZ = 0;
    let atomsCols: string[] | null = null;

    while (pos < len) {
        const line = nextLine();
        if (line === null) break;
        const trimmed = line.trim();
        if (trimmed.startsWith('ITEM: NUMBER OF ATOMS')) {
            const countLine = nextLine();
            atomCount = Number.parseInt(countLine?.trim() ?? '', 10);
        } else if (trimmed.startsWith('ITEM: BOX BOUNDS')) {
            const headerParts = trimmed.slice('ITEM: BOX BOUNDS'.length).trim().split(/\s+/).filter(Boolean);
            const triclinic = headerParts.length >= 3 && headerParts[0] === 'xy' && headerParts[1] === 'xz' && headerParts[2] === 'yz';
            const bx = (nextLine()?.trim() ?? '').split(/\s+/).map(Number);
            const by = (nextLine()?.trim() ?? '').split(/\s+/).map(Number);
            const bz = (nextLine()?.trim() ?? '').split(/\s+/).map(Number);
            if (triclinic && bx.length >= 3 && by.length >= 3 && bz.length >= 3) {
                boxXY = bx[2] || 0;
                boxXZ = by[2] || 0;
                boxYZ = bz[2] || 0;
                const xlo = bx[0] - Math.min(0, boxXY, boxXZ, boxXY + boxXZ);
                const xhi = bx[1] - Math.max(0, boxXY, boxXZ, boxXY + boxXZ);
                const ylo = by[0] - Math.min(0, boxYZ);
                const yhi = by[1] - Math.max(0, boxYZ);
                boxLoX = xlo; boxLenX = xhi - xlo;
                boxLoY = ylo; boxLenY = yhi - ylo;
                boxLoZ = bz[0]; boxLenZ = bz[1] - bz[0];
            } else {
                boxXY = 0; boxXZ = 0; boxYZ = 0;
                boxLoX = bx[0] || 0; boxLenX = (bx[1] || 0) - boxLoX;
                boxLoY = by[0] || 0; boxLenY = (by[1] || 0) - boxLoY;
                boxLoZ = bz[0] || 0; boxLenZ = (bz[1] || 0) - boxLoZ;
            }
        } else if (trimmed.startsWith('ITEM: ATOMS')) {
            atomsCols = trimmed.slice('ITEM: ATOMS'.length).trim().split(/\s+/).filter(Boolean);
            break;
        }
    }

    if (atomCount <= 0 || atomCount > MAX_TRAJECTORY_ATOMS || !atomsCols) {
        throw new Error('Invalid or incomplete LAMMPS trajectory frame.');
    }
    if (expectedAtoms !== undefined && atomCount !== expectedAtoms) {
        throw new Error(`Inconsistent atom count across LAMMPS frames (${expectedAtoms} vs ${atomCount}).`);
    }

    const idCol = atomsCols.indexOf('id');
    const xCol = atomsCols.findIndex(c => c === 'x' || c === 'xu' || c === 'xs' || c === 'xsu');
    const yCol = atomsCols.findIndex(c => c === 'y' || c === 'yu' || c === 'ys' || c === 'ysu');
    const zCol = atomsCols.findIndex(c => c === 'z' || c === 'zu' || c === 'zs' || c === 'zsu');
    if (xCol < 0 || yCol < 0 || zCol < 0) {
        throw new Error('LAMMPS frame is missing x/y/z coordinate columns.');
    }
    const maxCol = Math.max(idCol, xCol, yCol, zCol);
    const xScaled = atomsCols[xCol].includes('s');
    const yScaled = atomsCols[yCol].includes('s');
    const zScaled = atomsCols[zCol].includes('s');

    const rawX = new Float32Array(atomCount);
    const rawY = new Float32Array(atomCount);
    const rawZ = new Float32Array(atomCount);
    const rawIds = idCol >= 0 ? new Float64Array(atomCount) : null;
    let order: Int32Array | null = null;
    let seen: Uint8Array | null = null;
    let validCanonical = idCol >= 0;
    let duplicateOrInvalidId = false;

    for (let row = 0; row < atomCount; row++) {
        const line = nextLine();
        if (line === null) throw new Error(`Truncated LAMMPS atom table at row ${row}.`);
        let cursor = 0;
        const lineLen = line.length;
        let idVal = NaN;
        let xVal = 0, yVal = 0, zVal = 0;
        for (let col = 0; col <= maxCol; col++) {
            while (cursor < lineLen && line.charCodeAt(cursor) <= 32) cursor++;
            const start = cursor;
            while (cursor < lineLen && line.charCodeAt(cursor) > 32) cursor++;
            if (start === cursor) throw new Error(`Missing column ${col} on LAMMPS atom row ${row}.`);
            if (col === idCol || col === xCol || col === yCol || col === zCol) {
                const num = Number(line.slice(start, cursor));
                if (col === idCol) idVal = num;
                if (col === xCol) xVal = num;
                if (col === yCol) yVal = num;
                if (col === zCol) zVal = num;
            }
        }
        if (!Number.isFinite(xVal) || !Number.isFinite(yVal) || !Number.isFinite(zVal)) {
            throw new Error(`Invalid coordinate value on LAMMPS atom row ${row}.`);
        }

        const zs = zScaled ? zVal : (boxLenZ !== 0 ? (zVal - boxLoZ) / boxLenZ : 0);
        const zCart = zScaled ? zVal * boxLenZ + boxLoZ : zVal;
        const ys = yScaled ? yVal : (boxLenY !== 0 ? (yVal - boxLoY - zs * boxYZ) / boxLenY : 0);
        const yCart = yScaled ? yVal * boxLenY + zs * boxYZ + boxLoY : yVal;
        const xCart = xScaled ? xVal * boxLenX + ys * boxXY + zs * boxXZ + boxLoX : xVal;

        rawX[row] = xCart;
        rawY[row] = yCart;
        rawZ[row] = zCart;

        if (rawIds) {
            rawIds[row] = idVal;
            if (!Number.isSafeInteger(idVal)) {
                duplicateOrInvalidId = true;
                validCanonical = false;
                order = null;
                seen = null;
            }
        }

        if (validCanonical) {
            const dst = idVal - 1;
            if (dst < 0 || dst >= atomCount) {
                validCanonical = false;
                order = null;
                seen = null;
            } else if (!order) {
                if (dst !== row) {
                    if (dst < row) {
                        duplicateOrInvalidId = true;
                        validCanonical = false;
                    } else {
                        order = new Int32Array(atomCount);
                        seen = new Uint8Array(atomCount);
                        for (let k = 0; k < row; k++) {
                            order[k] = k;
                            seen[k] = 1;
                        }
                        seen[dst] = 1;
                        order[row] = dst;
                    }
                }
            } else if (seen![dst]) {
                duplicateOrInvalidId = true;
                validCanonical = false;
                order = null;
                seen = null;
            } else {
                seen![dst] = 1;
                order[row] = dst;
            }
        }
    }

    const out = new Float32Array(atomCount * 3);
    const xOut = out.subarray(0, atomCount);
    const yOut = out.subarray(atomCount, atomCount * 2);
    const zOut = out.subarray(atomCount * 2, atomCount * 3);
    if (order && validCanonical) {
        for (let j = 0; j < atomCount; j++) {
            const dst = order[j];
            xOut[dst] = rawX[j];
            yOut[dst] = rawY[j];
            zOut[dst] = rawZ[j];
        }
    } else if (rawIds && !validCanonical && !duplicateOrInvalidId) {
        const perm = new Int32Array(atomCount);
        for (let k = 0; k < atomCount; k++) perm[k] = k;
        perm.sort((a, b) => rawIds[a] - rawIds[b]);
        let unique = true;
        for (let k = 1; k < atomCount; k++) {
            if (rawIds[perm[k]] === rawIds[perm[k - 1]]) {
                unique = false;
                break;
            }
        }
        if (unique) {
            for (let rank = 0; rank < atomCount; rank++) {
                const src = perm[rank];
                xOut[rank] = rawX[src];
                yOut[rank] = rawY[src];
                zOut[rank] = rawZ[src];
            }
        } else {
            xOut.set(rawX);
            yOut.set(rawY);
            zOut.set(rawZ);
        }
    } else {
        xOut.set(rawX);
        yOut.set(rawY);
        zOut.set(rawZ);
    }
    return { atomCount, coords: out };
}

function parseLammpstrjAtomCountFromHeader(buf: Uint8Array, len: number): number {
    const head = Buffer.from(buf.buffer, buf.byteOffset, Math.min(len, 4096)).toString('latin1');
    const match = /ITEM:\s*NUMBER OF ATOMS[^\n]*\n\s*(\d+)/.exec(head);
    return match ? Number.parseInt(match[1], 10) : 0;
}

export async function openLammpstrjStreamer(
    filePath: string,
    options: StreamerOptions = {},
): Promise<TrajectoryStreamer> {
    const handle = await open(filePath, 'r');
    try {
        const stats = await handle.stat();
        const fileSize = stats.size;
        const mtimeMs = stats.mtimeMs;
        if (fileSize <= 0) throw new Error('LAMMPS trajectory is empty.');
        const scratch = createScratchPool();

        const cached = getCachedIndex(filePath, 'lammpstrj', fileSize, mtimeMs);
        if (cached) {
            let closed = false;
            const readFrame = async (frameIndex: number): Promise<Float32Array> => {
                if (closed) throw new Error('Trajectory stream is closed.');
                assertValidFrameIndex('LAMMPS', frameIndex, cached.offsets.length);
                const len = cached.byteLengths[frameIndex];
                const slot = scratch.acquire(len);
                try {
                    const got = await readExact(handle, slot.buf, cached.offsets[frameIndex], len);
                    if (got < len) throw new Error(`Unexpected EOF reading LAMMPS frame ${frameIndex}.`);
                    return decodeLammpstrjFrame(slot.buf, cached.atomCount).coords;
                } finally {
                    slot.release();
                }
            };
            return {
                atomCount: cached.atomCount,
                frameCount: cached.offsets.length,
                indexingDone: Promise.resolve(cached.offsets.length),
                readFrame,
                readCompactFrame: asFloat32Encoded(readFrame),
                async close(): Promise<void> {
                    if (closed) return;
                    closed = true;
                    await handle.close();
                },
            };
        }

        const scanBuf = Buffer.allocUnsafe(Math.min(LAMMPS_SCAN_CHUNK_BYTES, fileSize));
        const offsets = new GrowableFloat64();
        const byteLengths = new GrowableFloat64();
        let pendingFrameStart = -1;
        let atomCount = 0;
        let scanPos = 0;
        const overlap = TIMESTEP_NEEDLE.length + 2;

        const scan = await createProgressiveScan({
            kindLabel: 'LAMMPS',
            emptyError: 'LAMMPS trajectory contains no complete frames.',
            budgetMs: options.initialIndexBudgetMs ?? DEFAULT_INITIAL_INDEX_BUDGET_MS,
            count: () => offsets.length,
            hasMore: () => scanPos < fileSize,
            onFrameCount: options.onFrameCount,
            handle,
            onComplete: () => {
                setCachedIndex(filePath, {
                    kind: 'lammpstrj',
                    size: fileSize,
                    mtimeMs,
                    atomCount,
                    offsets: offsets.seal(),
                    byteLengths: byteLengths.seal(),
                });
            },
            step: async () => {
                if (scanPos >= fileSize) return false;
                const toRead = Math.min(scanBuf.byteLength, fileSize - scanPos);
                const got = await readExact(handle, scanBuf, scanPos, toRead);
                if (got <= 0) {
                    scanPos = fileSize;
                    return false;
                }
                if (scanPos === 0 && atomCount === 0) {
                    atomCount = parseLammpstrjAtomCountFromHeader(scanBuf, got);
                }

                const slice = scanBuf.subarray(0, got);
                let idx = 0;
                while (idx < got) {
                    const found = slice.indexOf(TIMESTEP_NEEDLE, idx);
                    if (found < 0) break;
                    const atLineStart = (scanPos === 0 && found === 0)
                        || (found > 0 && (slice[found - 1] === 10 || slice[found - 1] === 13));
                    if (atLineStart) {
                        const absStart = scanPos + found;
                        if (pendingFrameStart >= 0 && absStart > pendingFrameStart) {
                            offsets.push(pendingFrameStart);
                            byteLengths.push(absStart - pendingFrameStart);
                        }
                        pendingFrameStart = absStart;
                    }
                    idx = found + TIMESTEP_NEEDLE.length;
                }

                if (scanPos + got >= fileSize) {
                    if (pendingFrameStart >= 0 && fileSize > pendingFrameStart) {
                        offsets.push(pendingFrameStart);
                        byteLengths.push(fileSize - pendingFrameStart);
                        pendingFrameStart = -1;
                    }
                    scanPos = fileSize;
                    return false;
                }
                scanPos += Math.max(1, got - overlap);
                return true;
            },
        });

        if (atomCount <= 0) {
            const firstLen = byteLengths.at(0);
            const firstBuf = new Uint8Array(firstLen);
            const got = await readExact(handle, firstBuf, offsets.at(0), firstLen);
            atomCount = decodeLammpstrjFrame(firstBuf.subarray(0, got)).atomCount;
        }

        const indexingDone = scan.startBackground();
        const readFrame = async (frameIndex: number): Promise<Float32Array> => {
            await scan.ensureFrame(frameIndex);
            const len = byteLengths.at(frameIndex);
            const slot = scratch.acquire(len);
            try {
                const got = await readExact(handle, slot.buf, offsets.at(frameIndex), len);
                if (got < len) throw new Error(`Unexpected EOF reading LAMMPS frame ${frameIndex}.`);
                return decodeLammpstrjFrame(slot.buf, atomCount).coords;
            } finally {
                slot.release();
            }
        };

        return {
            atomCount,
            get frameCount() {
                return offsets.length;
            },
            indexingDone,
            readFrame,
            readCompactFrame: asFloat32Encoded(readFrame),
            close: () => scan.close(indexingDone),
        };
    } catch (error) {
        await handle.close();
        throw error;
    }
}

export async function openBinaryTrajectoryStreamer(
    filePath: string,
    format: string,
    options: StreamerOptions = {},
): Promise<TrajectoryStreamer | null> {
    switch (format.toLowerCase()) {
        case 'xtc':
            return openXtcStreamer(filePath, options);
        case 'trr':
            return openTrrStreamer(filePath, options);
        case 'dcd':
            return openDcdStreamer(filePath);
        case 'nctraj':
            return openNctrajStreamer(filePath);
        case 'lammpstrj':
            return openLammpstrjStreamer(filePath, options);
        default:
            return null;
    }
}
