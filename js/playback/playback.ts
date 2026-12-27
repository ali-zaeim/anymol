import type { PluginStateObject } from 'molstar/lib/mol-plugin-state/objects';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { StateObjectSelector } from 'molstar/lib/mol-state';
import { CoordinateBackend, NativeBackend } from './backends.ts';
import type { FrameBackend } from './backends.ts';
import type { ControlActions, TrajectoryControls } from './controls.ts';
import { SequentialPlayback } from './trajectory.ts';
import type { DeferredCoordinates } from './trajectory.ts';
import type { CoordinatesSource, FrameFetcher, Source } from '../types.ts';
import { errorMessage } from '../utils.ts';
import type { StateEdits } from '../utils.ts';

export interface PlaybackPatch {
    frame?: number;
    displayedFrame?: number;
    playing?: boolean;
    intervalMs?: number;
    loop?: boolean;
    nativeFrameCount?: number;
}

export interface PlaybackInput {
    frame?: number;
    playing?: boolean;
    intervalMs?: number;
    loop?: boolean;
    showControls?: boolean;
}

export class TrajectoryPlayback {
    readonly controls: TrajectoryControls;
    readonly edit: StateEdits;
    readonly actions: ControlActions;
    backend: FrameBackend | null = null;
    disposed = false;
    frame = 0;
    displayedFrame = -1;
    playing = false;
    intervalMs = 1000 / 30;
    loop = false;
    showControls = true;
    private sourceKind: Source['kind'] = 'empty';
    private coordinateFrameCount = 0;
    private nativeFrameCount = 0;
    private readyToApply = new Set<number>();
    private currentApply = Promise.resolve();
    private applyRunning = false;
    private applyPending = false;
    private readonly onStateChange?: (patch: PlaybackPatch, immediate: boolean) => void;
    private readonly onError?: (payload: { stage: string; error: string; frame?: number }) => void;
    readonly clock = new SequentialPlayback({ advance: () => this.advance() });

    constructor({
        controls,
        edit,
        onStateChange,
        onError,
    }: {
        controls: TrajectoryControls;
        edit: StateEdits;
        onStateChange?: (patch: PlaybackPatch, immediate: boolean) => void;
        onError?: (payload: { stage: string; error: string; frame?: number }) => void;
    }) {
        this.controls = controls;
        this.edit = edit;
        this.onStateChange = onStateChange;
        this.onError = onError;
        this.actions = {
            seek: frame => {
                if (this.canSeek()) this.seek(frame);
            },
            step: delta => {
                if (this.canSeek()) this.step(delta);
            },
            play: () => {
                if (this.canPlay()) this.togglePlaying();
            },
            loop: () => this.toggleLoop(),
            speed: interval => this.setIntervalMs(interval),
        };
    }

    get isTrajectory(): boolean {
        return this.sourceKind === 'coordinates' || this.sourceKind === 'native';
    }

    get frameCount(): number {
        if (this.sourceKind === 'coordinates') return this.coordinateFrameCount;
        if (this.sourceKind === 'native') return this.nativeFrameCount;
        return 0;
    }

    clampFrame(value: number): number {
        const count = this.frameCount;
        return count > 0 ? Math.max(0, Math.min(count - 1, value)) : 0;
    }

    private emit(patch: PlaybackPatch, immediate: boolean) {
        if (!this.disposed) this.onStateChange?.(patch, immediate);
    }

    seek(target: number) {
        const clamped = this.clampFrame(target);
        this.playing = false;
        this.frame = clamped;
        this.clock.requested();
        this.emit({ playing: false, frame: clamped }, true);
        if (this.isTrajectory) this.ensureFrame(clamped);
        this.syncTimer();
    }

    step(delta: number) {
        const count = this.frameCount;
        let next = this.clampFrame(this.frame) + delta;
        if (count > 0 && this.loop) {
            next = ((next % count) + count) % count;
        }
        this.seek(next);
    }

    togglePlaying() {
        if (this.playing) {
            this.playing = false;
            this.emit({ playing: false }, true);
            this.syncTimer();
            return;
        }
        const patch: PlaybackPatch = { playing: true };
        const count = this.frameCount;
        if (!this.loop && count > 1 && this.frame >= count - 1) {
            this.frame = 0;
            patch.frame = 0;
        }
        this.playing = true;
        this.emit(patch, true);
        this.ensureFrame(this.frame, true);
        this.syncTimer();
    }

    toggleLoop() {
        this.loop = !this.loop;
        this.emit({ loop: this.loop }, true);
        this.syncTimer();
    }

    setIntervalMs(intervalMs: number) {
        this.intervalMs = intervalMs;
        this.emit({ intervalMs }, true);
        this.syncTimer();
    }

    applyInput(input: PlaybackInput) {
        const frameChanged = input.frame !== undefined && input.frame !== this.frame;
        const wasPlaying = this.playing;
        if (input.showControls !== undefined) this.showControls = input.showControls;
        if (input.intervalMs !== undefined) this.intervalMs = input.intervalMs;
        if (input.loop !== undefined) this.loop = input.loop;
        if (input.frame !== undefined) this.frame = input.frame;
        if (input.playing !== undefined) this.playing = input.playing;

        const emitted: PlaybackPatch = {};
        if (this.playing && !wasPlaying) {
            const count = this.frameCount;
            if (!this.loop && count > 1 && this.frame >= count - 1 && input.frame === undefined) {
                this.frame = 0;
                emitted.frame = 0;
            }
            this.ensureFrame(this.frame, true);
        } else if (frameChanged) {
            this.clock.requested();
            if (this.isTrajectory) this.ensureFrame(this.frame);
        }
        if (Object.keys(emitted).length > 0) this.emit(emitted, true);
        this.syncTimer();
    }

    setFrameCount(frameCount: number) {
        if (this.sourceKind !== 'coordinates' || frameCount <= this.coordinateFrameCount) return;
        this.coordinateFrameCount = frameCount;
        if (this.backend?.kind === 'coordinates') {
            this.backend.setFrameCount(frameCount);
        }
        this.syncControls();
        if (this.playing) this.ensureFrame(this.frame);
    }

    begin(
        plugin: PluginContext,
        source: CoordinatesSource,
        fetchFrame?: FrameFetcher | ((frame: number, signal: AbortSignal) => Promise<DeferredCoordinates>),
    ) {
        this.sourceKind = 'coordinates';
        this.coordinateFrameCount = source.frame_count;
        this.readyToApply.clear();
        const backend: CoordinateBackend = new CoordinateBackend({
            plugin,
            source,
            fetchFrame,
            onReady: frame => {
                if (backend === this.backend) {
                    this.readyToApply.add(frame);
                    if (backend.ready) this.scheduleApply();
                }
            },
            onError: (error, frame, demand) => {
                if (demand) {
                    this.playing = false;
                    this.emit({ playing: false }, true);
                    this.syncTimer();
                }
                this.onError?.({ stage: 'trajectory-frame', frame, error: errorMessage(error) });
            },
        });
        this.backend = backend;
        this.ensureFrame(this.frame);
        return backend;
    }

    native(plugin: PluginContext, trajectoryModel: StateObjectSelector<PluginStateObject.Molecule.Model>) {
        return new NativeBackend(plugin, trajectoryModel);
    }

    activate(sourceKind: Source['kind'], backend: FrameBackend | null) {
        this.sourceKind = sourceKind;
        this.backend = backend;
        if (backend?.kind === 'native') {
            this.nativeFrameCount = backend.frameCount;
            const clamped = this.clampFrame(this.frame);
            const patch: PlaybackPatch = { nativeFrameCount: backend.frameCount };
            if (clamped !== this.frame) {
                this.frame = clamped;
                patch.frame = clamped;
            }
            this.emit(patch, true);
        }
        this.syncControls();
    }

    start() {
        if (!this.backend) return;
        this.ensureFrame(this.frame);
        this.scheduleApply();
    }

    halt() {
        this.backend?.dispose();
        this.clock.pause();
    }

    idle() {
        return this.currentApply;
    }

    async reset() {
        this.applyPending = false;
        this.readyToApply.clear();
        this.backend?.dispose();
        await this.idle();
        this.backend = null;
        this.sourceKind = 'empty';
        this.coordinateFrameCount = 0;
        this.nativeFrameCount = 0;
        this.displayedFrame = -1;
        this.clock.pause();
        this.syncControls();
    }

    dispose() {
        this.disposed = true;
        this.backend?.dispose();
        this.backend = null;
        this.clock.pause();
    }

    private effectiveDisplayedFrame(): number {
        const applied = this.backend?.appliedFrame ?? -1;
        return this.clampFrame(applied >= 0 ? applied : this.frame);
    }

    private controlsVisible(): boolean {
        return this.isTrajectory && this.showControls && this.frameCount > 1;
    }

    syncControls() {
        const visible = this.controlsVisible();
        this.controls.update({
            visible,
            frameCount: this.frameCount,
            displayedFrame: this.effectiveDisplayedFrame(),
            requestedFrame: this.clampFrame(this.frame),
            loop: this.loop,
            ready: visible && !!this.backend?.ready,
            playing: this.playing,
            intervalMs: this.intervalMs,
        });
    }

    private async applyFrame(backend: FrameBackend | null) {
        if (!backend?.ready || backend.disposed) return false;
        const target = this.clampFrame(this.frame);
        if (backend.shows(target)) return false;
        if (backend.kind === 'coordinates' && !this.readyToApply.has(target) && !backend.demand(target)) {
            return false;
        }
        const commit = backend.prepare(target);
        if (!commit) return false;
        const applied = await commit();
        if (applied) this.readyToApply.delete(target);
        return applied;
    }

    async observeDraw(backend: FrameBackend) {
        const canvas = backend.plugin.canvas3d;
        if (!canvas || !backend.ready || backend.disposed) return;
        const didDraw = canvas.didDraw as {
            isStopped?: boolean;
            subscribe(observer: (() => void) | { next(): void; complete(): void }): { unsubscribe(): void };
        };
        const webgl = (canvas as { webgl?: { isContextLost?: boolean } }).webgl;
        if (didDraw.isStopped || webgl?.isContextLost) return;
        await new Promise<void>(resolve => {
            let first = true;
            let settled = false;
            let sub: { unsubscribe(): void } | null = null;
            const finish = () => {
                if (settled) return;
                settled = true;
                sub?.unsubscribe();
                backend.cancelDraw = null;
                resolve();
            };
            const onDraw = () => {
                if (first) {
                    first = false;
                    return;
                }
                finish();
            };
            sub = typeof didDraw.isStopped === 'boolean'
                ? didDraw.subscribe({ next: onDraw, complete: finish })
                : didDraw.subscribe(onDraw);
            if (settled) {
                sub.unsubscribe();
            } else {
                backend.cancelDraw = finish;
                if (backend.ready && !backend.disposed) canvas.requestDraw();
            }
        });
        if (!backend.disposed) backend.renderedFrame = backend.appliedFrame;
    }

    scheduleApply() {
        this.applyPending = true;
        if (this.applyRunning) return this.currentApply;
        this.applyRunning = true;
        this.currentApply = (async () => {
            while (this.applyPending && !this.disposed) {
                this.applyPending = false;
                const backend = this.backend;
                const changed = await this.edit(() => this.applyFrame(backend));
                if (!backend?.ready || backend !== this.backend || backend.disposed) continue;
                if (changed || backend.renderedFrame !== backend.appliedFrame) {
                    await this.observeDraw(backend);
                }
                if (backend !== this.backend || backend.disposed) continue;
                const prevDisplayed = this.displayedFrame;
                this.displayedFrame = backend.renderedFrame;
                if (backend.renderedFrame !== prevDisplayed) {
                    this.emit({ displayedFrame: backend.renderedFrame }, !this.playing);
                }
                this.syncControls();
            }
        })().catch(error => {
            this.playing = false;
            this.emit({ playing: false }, true);
            this.onError?.({ stage: 'trajectory-playback', error: errorMessage(error) });
        }).finally(() => {
            this.applyRunning = false;
            if (this.applyPending && !this.disposed) this.scheduleApply();
            else this.syncTimer();
        });
        return this.currentApply;
    }

    ensureFrame(frameIndex: number, retry = false) {
        const { backend } = this;
        if (!backend || backend.disposed) return;
        const target = this.clampFrame(frameIndex);
        if (backend.demand(target, retry)) {
            this.readyToApply.add(target);
            if (backend.ready) this.scheduleApply();
        }
        backend.prefetch(this.playing, this.loop);
    }

    advance() {
        if (this.disposed || !this.backend?.ready || !this.playing) return;
        const count = this.frameCount;
        let next = this.frame + 1;
        if (next >= count) {
            if (this.loop) next = 0;
            else {
                this.playing = false;
                this.emit({ playing: false }, true);
                this.syncControls();
                return;
            }
        }
        this.frame = next;
        this.clock.requested();
        this.emit({ frame: next }, false);
        this.ensureFrame(next);
        this.syncControls();
    }

    syncTimer() {
        const { backend } = this;
        this.clock.cancel();
        this.syncControls();
        backend?.prefetch(this.playing, this.loop);
        if (!this.playing) {
            this.clock.pause();
            return;
        }
        if (this.disposed || !backend?.ready || this.applyRunning) return;
        if (this.frameCount <= 1) {
            this.playing = false;
            this.emit({ playing: false }, true);
            this.syncControls();
            return;
        }
        if (backend.renderedFrame !== this.clampFrame(this.frame)) return;
        this.clock.schedule(Math.max(0, Number(this.intervalMs) || 0));
    }

    canPlay() {
        return this.controlsVisible();
    }

    canSeek() {
        return this.canPlay() && !!this.backend?.ready;
    }
}
