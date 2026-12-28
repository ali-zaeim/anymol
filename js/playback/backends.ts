import type { PluginStateObject } from 'molstar/lib/mol-plugin-state/objects';
import type { ModelWithCoordinates } from 'molstar/lib/mol-plugin-state/transforms/model';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { StateObjectSelector } from 'molstar/lib/mol-state';
import { CoordinateProvider } from './trajectory.ts';
import type { CoordinateFrame, CoordinateFrames, DeferredCoordinates } from './trajectory.ts';
import {
    attachCoordinatesCell,
    cellFromParams,
    getCoordinatesCell,
    parseCellHeader,
} from '../codec.ts';
import type { CoordinatesSource, FrameFetcher } from '../types.ts';
import { bytesToFloat32Array, decodeCoordinates, hasBytes, withServedFetch } from '../utils.ts';

abstract class Backend {
    readonly plugin: PluginContext;
    frameCount: number;
    appliedFrame = -1;
    renderedFrame = -1;
    disposed = false;
    cancelDraw: (() => void) | null = null;

    constructor(plugin: PluginContext, frameCount: number) {
        this.plugin = plugin;
        this.frameCount = frameCount;
    }

    abstract get ready(): boolean;
    abstract demand(frame: number, retry?: boolean): boolean;
    prefetch(_playing: boolean, _loop: boolean) {}
    shows(frame: number) {
        return this.appliedFrame === frame;
    }
    abstract prepare(frame: number): (() => Promise<boolean>) | null;

    dispose() {
        if (this.disposed) return;
        this.disposed = true;
        this.release();
        this.cancelDraw?.();
    }

    protected release() {}
}

interface LoadingCoordinates {
    kind: 'loading';
    coordinates: CoordinateFrames | null;
}

export interface ReadyCoordinates {
    kind: 'ready';
    coordinates: CoordinateFrames;
    coordinateModel: StateObjectSelector<PluginStateObject.Molecule.Model, ModelWithCoordinates>;
    highlights: { update(): void; dispose(): void };
}

type HttpFetchResult =
    | { kind: 'frame'; decode: () => Float32Array }
    | { kind: 'error'; error: string };

async function fetchServedFrame(
    framesUrl: string,
    frame: number,
    atomCount: number,
    aborts: Set<AbortController>,
    signal: AbortSignal,
): Promise<HttpFetchResult | null> {
    return withServedFetch(`${framesUrl}/${frame}`, async response => {
        if (response.headers.get('x-anymol-error') === '1') {
            return { kind: 'error', error: await response.text() };
        }
        if (!response.ok || response.headers.get('x-anymol-frame') !== '1') return null;
        const buffer = await response.arrayBuffer();
        const encoding = response.headers.get('x-anymol-encoding');
        const cell = parseCellHeader(response.headers.get('x-anymol-cell'));
        if (encoding === 'xtc') {
            return {
                kind: 'frame',
                decode: () => decodeCoordinates({ encoding: 'xtc', atom_count: atomCount, cell }, buffer),
            };
        }
        if (encoding === 'uint16') {
            const parts = (response.headers.get('x-anymol-origin') ?? '').split(',').map(Number);
            const scale = Number(response.headers.get('x-anymol-scale'));
            if (parts.length !== 3 || !parts.every(Number.isFinite) || !(scale > 0) || !Number.isFinite(scale)) {
                return { kind: 'error', error: 'Invalid quantized coordinate headers.' };
            }
            const origin: [number, number, number] = [parts[0], parts[1], parts[2]];
            return {
                kind: 'frame',
                decode: () => decodeCoordinates({ encoding: 'uint16', atom_count: atomCount, origin, scale, cell }, buffer),
            };
        }
        return { kind: 'frame', decode: () => attachCoordinatesCell(bytesToFloat32Array(buffer), cell) };
    }, aborts, signal);
}

export class CoordinateBackend extends Backend {
    readonly kind = 'coordinates';
    readonly source: CoordinatesSource;
    readonly provider: CoordinateProvider | null;
    private preloaded: Float32Array | null;
    private framesUrl: string | null;
    private fallbackFetch?: (frame: number, signal: AbortSignal) => Promise<DeferredCoordinates>;
    private aborts = new Set<AbortController>();
    private firstReady: { frame: number; coordinates: Float32Array } | null = null;
    private committingFrame = -1;
    private initialSettled = false;
    private resolveInitial!: (value?: { error: unknown }) => void;
    readonly initialFrame: Promise<{ error: unknown } | undefined>;
    render: LoadingCoordinates | ReadyCoordinates = { kind: 'loading', coordinates: null };

    constructor({
        plugin,
        source,
        fetchFrame,
        onReady,
        onError,
    }: {
        plugin: PluginContext;
        source: CoordinatesSource;
        fetchFrame?: FrameFetcher | ((frame: number, signal: AbortSignal) => Promise<DeferredCoordinates>);
        onReady: (frame: number) => void;
        onError: (error: unknown, frame: number, demand: boolean) => void;
    }) {
        super(plugin, source.frame_count);
        this.source = source;
        this.framesUrl = source.frames_url || null;
        this.fallbackFetch = fetchFrame;
        this.initialFrame = new Promise(resolve => {
            this.resolveInitial = resolve;
        });

        if (hasBytes(source.frames_data)) {
            const coordinates = bytesToFloat32Array(source.frames_data);
            if (coordinates.length !== source.frame_count * source.atom_count * 3) {
                throw new Error('Invalid preloaded trajectory coordinates.');
            }
            this.preloaded = coordinates;
            this.provider = null;
            this.settleInitial();
            return;
        }

        this.preloaded = null;
        this.provider = new CoordinateProvider({
            frameCount: source.frame_count,
            atomCount: source.atom_count,
            request: (frame, signal) => this.requestFrame(frame, signal),
            onReady: (frame, coordinates) => {
                if (this.appliedFrame < 0 && !this.firstReady) {
                    this.firstReady = { frame, coordinates };
                }
                this.settleInitial();
                onReady(frame);
            },
            onError: (error, frame, demand) => {
                if (demand) this.settleInitial({ error });
                onError(error, frame, demand);
            },
        });
    }

    private settleInitial(value?: { error: unknown }) {
        if (this.initialSettled) return;
        this.initialSettled = true;
        this.resolveInitial(value);
    }

    override get ready() {
        return this.render.kind === 'ready';
    }

    setFrameCount(frameCount: number) {
        this.frameCount = frameCount;
        if (this.provider) this.provider.frameCount = frameCount;
    }

    override demand(frame: number, retry = false) {
        if (!this.provider) {
            this.settleInitial();
            return true;
        }
        const applied = this.committingFrame < 0 && this.appliedFrame === frame;
        const hit = this.provider.demand(frame, { retry, applied });
        if (hit) this.settleInitial();
        return hit;
    }

    override prefetch(playing: boolean, loop: boolean) {
        this.provider?.prefetch(playing, loop);
    }

    private async requestFrame(frame: number, signal: AbortSignal): Promise<DeferredCoordinates> {
        if (this.framesUrl) {
            const result = await fetchServedFrame(this.framesUrl, frame, this.source.atom_count, this.aborts, signal);
            if (result) {
                if (result.kind === 'error') throw new Error(result.error);
                return result.decode;
            }
            if (signal.aborted || this.disposed) throw new Error('Trajectory frame fetch aborted.');
            this.framesUrl = null;
            this.aborts.forEach(controller => controller.abort());
            this.aborts.clear();
        }
        if (!this.fallbackFetch) {
            throw new Error('Trajectory stream is unreachable.');
        }
        return this.fallbackFetch(frame, signal);
    }

    initialFrameIndex(requestedFrame: number): number {
        if (this.preloaded) return requestedFrame;
        if (this.provider?.get(requestedFrame)) return requestedFrame;
        return this.firstReady?.frame ?? requestedFrame;
    }

    frameAt(frame: number) {
        if (frame < 0 || !this.render.coordinates) return null;
        if (this.preloaded) {
            const size = this.source.atom_count * 3;
            return this.render.coordinates.get(frame, this.preloaded.subarray(frame * size, (frame + 1) * size));
        }
        const coordinates = this.provider?.get(frame)
            ?? (this.firstReady?.frame === frame ? this.firstReady.coordinates : undefined);
        if (!coordinates) return null;
        return this.render.coordinates.get(frame, coordinates, cellFromParams(getCoordinatesCell(coordinates)));
    }

    commitFrame(frame: number, atomicCoordinateFrame: CoordinateFrame) {
        this.render.coordinates?.activate(atomicCoordinateFrame);
        this.appliedFrame = frame;
        this.firstReady = null;
        this.provider?.release(frame);
    }

    override prepare(frame: number) {
        const render = this.render;
        if (render.kind !== 'ready') return null;
        const atomicCoordinateFrame = this.frameAt(frame);
        if (!atomicCoordinateFrame) return null;
        return async () => {
            this.committingFrame = frame;
            try {
                await this.plugin.build().to(render.coordinateModel)
                    .update({ frameIndex: frame, frameCount: this.frameCount, atomicCoordinateFrame })
                    .commit({ doNotLogTiming: true, revertOnError: true });
            } finally {
                this.committingFrame = -1;
            }
            if (this.disposed) return false;
            render.highlights.update();
            this.commitFrame(frame, atomicCoordinateFrame);
            return true;
        };
    }

    protected override release() {
        this.settleInitial();
        this.aborts.forEach(controller => controller.abort());
        this.aborts.clear();
        this.provider?.dispose();
        this.preloaded = null;
        this.firstReady = null;
        if (this.render.kind === 'ready') this.render.highlights.dispose();
    }
}

function trajectoryFrameCount(plugin: PluginContext, model: StateObjectSelector<PluginStateObject.Molecule.Model>) {
    const trajectory = plugin.state.data.cells.get(model.cell!.transform.parent)!.obj as PluginStateObject.Molecule.Trajectory;
    return trajectory.data.frameCount;
}

export class NativeBackend extends Backend {
    readonly kind = 'native';
    readonly trajectoryModel: StateObjectSelector<PluginStateObject.Molecule.Model>;

    constructor(plugin: PluginContext, trajectoryModel: StateObjectSelector<PluginStateObject.Molecule.Model>) {
        super(plugin, trajectoryFrameCount(plugin, trajectoryModel));
        this.trajectoryModel = trajectoryModel;
        this.appliedFrame = trajectoryModel.cell!.transform.params.modelIndex;
    }

    override get ready() {
        return true;
    }

    override demand() {
        return true;
    }

    override prepare(frame: number) {
        return async () => {
            await this.plugin.build().to(this.trajectoryModel).update({ modelIndex: frame })
                .commit({ doNotLogTiming: true, revertOnError: true });
            if (this.disposed) return false;
            this.appliedFrame = frame;
            return true;
        };
    }
}

export type FrameBackend = CoordinateBackend | NativeBackend;
