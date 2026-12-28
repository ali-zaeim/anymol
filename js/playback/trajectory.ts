import type { Cell } from 'molstar/lib/mol-math/geometry/spacegroup/cell.js';
import type { Frame, Time } from 'molstar/lib/mol-model/structure/coordinates/coordinates';
import { cellFromParams, getCoordinatesCell } from '../codec.ts';

export interface CoordinateFrame extends Frame {
    time: Time;
    x: Float32Array;
    y: Float32Array;
    z: Float32Array;
    cell?: Cell;
}

export type DeferredCoordinates = Float32Array | (() => Float32Array);

export interface CoordinateProviderOptions {
    frameCount: number;
    atomCount: number;
    request: (frame: number, signal: AbortSignal) => Promise<DeferredCoordinates>;
    onReady: (frame: number, coordinates: Float32Array) => void;
    onError: (error: unknown, frame: number, demand: boolean) => void;
}

interface PendingRequest {
    controller: AbortController;
    speculative: boolean;
}

/** Streams coordinate frames with one-frame lookahead and zero retention of shown frames. */
export class CoordinateProvider {
    frameCount: number;
    readonly atomCount: number;
    private readonly request: CoordinateProviderOptions['request'];
    private readonly onReady: CoordinateProviderOptions['onReady'];
    private readonly onError: CoordinateProviderOptions['onError'];
    frames = new Map<number, Float32Array>();
    pending = new Map<number, PendingRequest>();
    demandFrame = -1;
    ready = false;
    playing = false;
    loop = false;
    failed = new Set<number>();
    disposed = false;

    constructor({ frameCount, atomCount, request, onReady, onError }: CoordinateProviderOptions) {
        this.frameCount = frameCount;
        this.atomCount = atomCount;
        this.request = request;
        this.onReady = onReady;
        this.onError = onError;
    }

    get(index: number) {
        return this.frames.get(index);
    }

    get aheadFrame() {
        if (!this.playing || this.demandFrame < 0 || this.frameCount <= 1) return -1;
        const next = this.demandFrame + 1;
        return next < this.frameCount ? next : this.loop ? 0 : -1;
    }

    private checkFrame(index: number, coordinates: Float32Array) {
        if (coordinates.length !== this.atomCount * 3) {
            throw new Error(`Invalid trajectory frame ${index}.`);
        }
        return coordinates;
    }

    demand(index: number, { retry = false, applied = false }: { retry?: boolean; applied?: boolean } = {}) {
        if (this.disposed) return false;
        if (index !== this.demandFrame) this.failed.clear();
        if (retry) this.failed.delete(index);
        const hit = applied || this.frames.has(index);
        this.ready = hit;
        this.demandFrame = index;
        const pending = this.pending.get(index);
        if (pending) pending.speculative = false;
        this.trim();
        this.pump();
        return hit;
    }

    release(index: number) {
        if (index !== this.aheadFrame) this.frames.delete(index);
    }

    prefetch(playing: boolean, loop: boolean) {
        this.playing = playing;
        this.loop = loop;
        this.trim();
        this.pump();
    }

    wanted(index: number) {
        return index >= 0 && (index === this.demandFrame || index === this.aheadFrame);
    }

    trim() {
        for (const index of this.frames.keys()) {
            if (!this.wanted(index)) this.frames.delete(index);
        }
    }

    pump() {
        if (this.disposed) return;
        const ahead = this.aheadFrame;
        const targets = this.ready ? [ahead] : [this.demandFrame, ahead];
        let hasSpeculative = false;
        for (const r of this.pending.values()) {
            if (r.speculative) hasSpeculative = true;
        }
        for (const index of targets) {
            if (
                index < 0
                || this.pending.size >= 2
                || this.frames.has(index)
                || this.pending.has(index)
                || this.failed.has(index)
            ) {
                continue;
            }
            const speculative = index !== this.demandFrame;
            if (speculative && hasSpeculative) continue;
            const entry: PendingRequest = { controller: new AbortController(), speculative };
            this.pending.set(index, entry);
            if (speculative) hasSpeculative = true;
            Promise.resolve()
                .then(() => this.request(index, entry.controller.signal))
                .then(
                    result => this.settle(index, entry, result, undefined),
                    error => this.settle(index, entry, undefined, error ?? new Error('Frame request failed.')),
                );
        }
    }

    private settle(
        index: number,
        entry: PendingRequest,
        result: DeferredCoordinates | undefined,
        error: unknown,
    ) {
        if (this.disposed || this.pending.get(index) !== entry) return;
        this.pending.delete(index);
        if (!this.wanted(index)) {
            this.pump();
            return;
        }
        try {
            if (error !== undefined) throw error;
            const raw = typeof result === 'function' ? result() : result!;
            const coordinates = this.checkFrame(index, raw);
            this.frames.set(index, coordinates);
            this.trim();
            if (index === this.demandFrame) {
                this.ready = true;
                this.onReady(index, coordinates);
            }
        } catch (err) {
            this.failed.add(index);
            this.onError(err, index, index === this.demandFrame);
        }
        this.pump();
    }

    dispose() {
        this.disposed = true;
        for (const entry of this.pending.values()) entry.controller.abort();
        this.pending.clear();
        this.frames.clear();
        this.failed.clear();
    }
}

/** Double-buffered planar coordinate frames in Mol*'s atom order. */
export class CoordinateFrames {
    readonly atomCount: number;
    readonly ordering: ArrayLike<number> | undefined;
    private readonly runs: Int32Array | null = null;
    banks: CoordinateFrame[] = [];
    active: CoordinateFrame | null = null;

    constructor(atomCount: number, ordering?: ArrayLike<number>) {
        this.atomCount = atomCount;
        this.ordering = ordering;
        if (ordering && atomCount > 0) {
            let runCount = 1;
            for (let i = 1; i < atomCount; i++) {
                if (ordering[i] !== ordering[i - 1] + 1) runCount++;
            }
            if (atomCount / runCount >= 64) {
                const runs = new Int32Array(runCount * 3);
                let dst = 0;
                let src = ordering[0];
                let w = 0;
                for (let i = 1; i < atomCount; i++) {
                    if (ordering[i] !== ordering[i - 1] + 1) {
                        runs[w++] = dst;
                        runs[w++] = src;
                        runs[w++] = i - dst;
                        dst = i;
                        src = ordering[i];
                    }
                }
                runs[w++] = dst;
                runs[w++] = src;
                runs[w++] = atomCount - dst;
                this.runs = runs;
            }
        }
    }

    get(index: number, coordinates: Float32Array, cell?: Cell): CoordinateFrame {
        const n = this.atomCount;
        const frameCell = cell ?? cellFromParams(getCoordinatesCell(coordinates));
        if (!this.ordering) {
            return {
                elementCount: n,
                time: { value: index, unit: 'step' },
                x: coordinates.subarray(0, n),
                y: coordinates.subarray(n, 2 * n),
                z: coordinates.subarray(2 * n, 3 * n),
                ...(frameCell ? { cell: frameCell } : {}),
                xyzOrdering: { isIdentity: true, frozen: true },
            };
        }
        const bankIndex = this.active === this.banks[0] ? 1 : 0;
        let frame = this.banks[bankIndex];
        if (!frame) {
            const buffer = new Float32Array(n * 3);
            frame = this.banks[bankIndex] = {
                elementCount: n,
                time: { value: index, unit: 'step' },
                x: buffer.subarray(0, n),
                y: buffer.subarray(n, n * 2),
                z: buffer.subarray(n * 2, n * 3),
                xyzOrdering: { isIdentity: false, index: this.ordering, frozen: true },
            };
        } else {
            frame.time = { value: index, unit: 'step' };
        }
        if (frameCell) frame.cell = frameCell;
        else delete frame.cell;
        const fx = frame.x;
        const fy = frame.y;
        const fz = frame.z;
        const n2 = n * 2;
        if (this.runs) {
            const runs = this.runs;
            for (let r = 0, rl = runs.length; r < rl; r += 3) {
                const dst = runs[r];
                const src = runs[r + 1];
                const len = runs[r + 2];
                fx.set(coordinates.subarray(src, src + len), dst);
                fy.set(coordinates.subarray(n + src, n + src + len), dst);
                fz.set(coordinates.subarray(n2 + src, n2 + src + len), dst);
            }
        } else if (n >= 65536) {
            const ord = this.ordering;
            const srcX = coordinates.subarray(0, n);
            const srcY = coordinates.subarray(n, n2);
            const srcZ = coordinates.subarray(n2, n * 3);
            for (let i = 0; i < n; i++) fx[i] = srcX[ord[i]];
            for (let i = 0; i < n; i++) fy[i] = srcY[ord[i]];
            for (let i = 0; i < n; i++) fz[i] = srcZ[ord[i]];
        } else {
            const ord = this.ordering;
            for (let i = 0; i < n; i++) {
                const source = ord[i];
                fx[i] = coordinates[source];
                fy[i] = coordinates[n + source];
                fz[i] = coordinates[n2 + source];
            }
        }
        return frame;
    }

    activate(frame: CoordinateFrame) {
        this.active = frame;
    }
}

type Timer = ReturnType<typeof setTimeout>;

/** Completion-aware playback timer avoiding interval quantization and catch-up bursts. */
export class SequentialPlayback {
    readonly advance: () => void;
    readonly now: () => number;
    readonly setTimer: (fn: () => void, delay: number) => Timer;
    readonly clearTimer: (id: Timer) => void;
    timer: Timer | null = null;
    startedAt: number | null = null;

    constructor({
        advance,
        now = () => performance.now(),
        setTimer = (fn, delay) => setTimeout(fn, delay),
        clearTimer = id => clearTimeout(id),
    }: {
        advance: () => void;
        now?: () => number;
        setTimer?: (fn: () => void, delay: number) => Timer;
        clearTimer?: (id: Timer) => void;
    }) {
        this.advance = advance;
        this.now = now;
        this.setTimer = setTimer;
        this.clearTimer = clearTimer;
    }

    requested() {
        this.startedAt = this.now();
        this.cancel();
    }

    schedule(interval: number) {
        this.cancel();
        if (this.startedAt === null) this.startedAt = this.now();
        this.timer = this.setTimer(() => {
            this.timer = null;
            this.startedAt = this.now();
            this.advance();
        }, Math.max(0, this.startedAt + interval - this.now()));
    }

    cancel() {
        if (this.timer !== null) this.clearTimer(this.timer);
        this.timer = null;
    }

    pause() {
        this.cancel();
        this.startedAt = null;
    }
}
