import { Color } from 'molstar/lib/mol-util/color/color';
import { PluginCommands } from 'molstar/lib/mol-plugin/commands';
import { PluginConfig } from 'molstar/lib/mol-plugin/config';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { LociLabelProvider } from 'molstar/lib/mol-plugin-state/manager/loci-label';
import type { TrajectoryControls } from '../playback/controls.ts';
import { loadTrajectoryStructure } from '../playback/coordinate-model.ts';
import type { CoordinateBackend, FrameBackend } from '../playback/backends.ts';
import { TrajectoryPlayback } from '../playback/playback.ts';
import type { PlaybackInput, PlaybackPatch } from '../playback/playback.ts';
import type { DeferredCoordinates } from '../playback/trajectory.ts';
import {
    applyViewportSettings,
    diffViewportSettings,
    readCanvasBackground,
    readViewportSettings,
    serializeCameraSnapshot,
} from '../scene/camera.ts';
import { RepresentationController } from '../scene/representations.ts';
import { defaultSceneSnapshot, nothingApplied, Scene } from '../scene/scene.ts';
import type { ScenePart, SceneSession } from '../scene/scene.ts';
import { selectionExpression, SelectionScriptError } from '../scene/selections.ts';
import { getStructureSource, loadSource, resolveSourceFiles } from './sources.ts';
import type { FileLoad, ResolvedFile } from './sources.ts';
import type {
    CameraState,
    ColorState,
    CoordinatesSource,
    FileSource,
    FrameFetcher,
    SceneSnapshot,
    ShownReport,
    Source,
    ViewportSettings,
} from '../types.ts';
import { createStateEdits, errorMessage } from '../utils.ts';

const DEFAULT_BACKGROUND = Color(0xFCFBF9);
const CAMERA_SYNC_DEBOUNCE_MS = 100;

class SourceSession implements SceneSession {
    active = true;
    ready = false;
    readonly representations: RepresentationController;
    readonly applied = nothingApplied();
    focusedRevision = 0;
    cameraRevision = 0;
    readonly problems = new Map<ScenePart, string[]>();
    activeColors: Pick<ColorState, 'items' | 'non_selected_color'> | null = null;
    dirtyColors = false;
    selectionError = '';
    representationError = '';
    readonly aborts = new Set<AbortController>();
    private cleanups: (() => void)[] = [];
    private tooltip: LociLabelProvider | null = null;
    readonly plugin: PluginContext;
    readonly source: Source;
    readonly applyViewport: (settings: ViewportSettings) => void;

    constructor(plugin: PluginContext, source: Source, applyViewport: (settings: ViewportSettings) => void) {
        this.plugin = plugin;
        this.source = source;
        this.applyViewport = applyViewport;
        this.representations = new RepresentationController(plugin);
    }

    own(cleanup: () => void) {
        if (this.active) this.cleanups.push(cleanup);
        else cleanup();
    }

    setTooltip(provider: LociLabelProvider | null) {
        if (this.tooltip) this.plugin.managers.lociLabels.removeProvider(this.tooltip);
        this.tooltip = this.active ? provider : null;
        if (this.tooltip) this.plugin.managers.lociLabels.addProvider(this.tooltip);
    }

    cancel() {
        if (!this.active) return;
        this.active = false;
        this.aborts.forEach(controller => controller.abort());
        this.aborts.clear();
        this.setTooltip(null);
        this.cleanups.splice(0).reverse().forEach(cleanup => cleanup());
    }
}

export interface ViewerAppearance {
    showPanels?: boolean;
    controls?: boolean;
    background?: number | 'transparent' | null;
}

export interface LoadCoordinatesOptions {
    skipDefaultPreset?: boolean;
}

export type LoadCoordinatesFn = (
    plugin: PluginContext,
    structureSource: FileLoad,
    getRequestedFrame: () => number,
    backend: CoordinateBackend,
    options?: LoadCoordinatesOptions,
) => Promise<CoordinateBackend | null>;

export interface ViewerOptions {
    controls: TrajectoryControls;
    createPlugin: (showPanels: boolean) => Promise<PluginContext>;
    loadStructure?: typeof loadSource;
    loadCoordinates?: LoadCoordinatesFn;
    onPlaybackChange?: (patch: PlaybackPatch, immediate: boolean) => void;
    onShown?: (report: ShownReport) => void;
    onCameraChange?: (camera: CameraState) => void;
    onViewportChange?: (viewport: ViewportSettings) => void;
    onBackgroundChange?: (background: number | 'transparent' | null) => void;
    onError?: (payload: { stage: string; error: string; frame?: number }) => void;
    onFileRequest?: () => void;
}

export class ViewerController {
    readonly player: TrajectoryPlayback;
    private plugin: PluginContext | null = null;
    private session: SourceSession | null = null;
    private disposed = false;
    private pending = Promise.resolve();
    private queued = 0;
    private loadFailed = false;
    private revision = 0;
    private sceneRevision = 0;
    private source: Source = { kind: 'empty' };
    private fetchFrame?: FrameFetcher | ((frame: number, signal: AbortSignal) => Promise<DeferredCoordinates>);
    private showPanels = false;
    private background: number | 'transparent' | null = null;
    private defaultViewport: ViewportSettings = {};
    private lastCameraJson = '';
    private lastViewportJson = '{}';
    private cameraSyncTimer: ReturnType<typeof setTimeout> | null = null;
    private syncingBackground = false;
    private sceneSnapshot: SceneSnapshot = defaultSceneSnapshot();
    private readonly edit = createStateEdits();
    private readonly scene: Scene;
    private cleanups: (() => void)[] = [];
    private readonly createPlugin: ViewerOptions['createPlugin'];
    private readonly loadStructure: typeof loadSource;
    private readonly loadCoordinates: LoadCoordinatesFn;
    private readonly onShown?: ViewerOptions['onShown'];
    private readonly onCameraChange?: ViewerOptions['onCameraChange'];
    private readonly onViewportChange?: ViewerOptions['onViewportChange'];
    private readonly onBackgroundChange?: ViewerOptions['onBackgroundChange'];
    private readonly onError?: ViewerOptions['onError'];
    private readonly onFileRequest?: ViewerOptions['onFileRequest'];

    constructor({
        controls,
        createPlugin,
        loadStructure = loadSource,
        loadCoordinates = loadTrajectoryStructure,
        onPlaybackChange,
        onShown,
        onCameraChange,
        onViewportChange,
        onBackgroundChange,
        onError,
        onFileRequest,
    }: ViewerOptions) {
        this.createPlugin = createPlugin;
        this.loadStructure = loadStructure;
        this.loadCoordinates = loadCoordinates;
        this.onShown = onShown;
        this.onCameraChange = onCameraChange;
        this.onViewportChange = onViewportChange;
        this.onBackgroundChange = onBackgroundChange;
        this.onError = onError;
        this.onFileRequest = onFileRequest;
        this.scene = new Scene(() => this.sceneSnapshot, this.edit);
        this.player = new TrajectoryPlayback({
            controls,
            edit: this.edit,
            onStateChange: onPlaybackChange,
            onError: payload => this.reportError(payload.stage, payload.error, payload.frame),
        });
    }

    private reportError(stage: string, error: unknown, frame?: number) {
        if (this.disposed) return;
        const text = errorMessage(error);
        if (this.plugin) {
            PluginCommands.Toast.Show(this.plugin, {
                key: 'viewer_error',
                title: 'Error',
                message: () => text,
            });
        }
        this.onError?.({ stage, error: text, ...(frame !== undefined ? { frame } : {}) });
    }

    setAppearance(appearance: ViewerAppearance) {
        if (appearance.showPanels !== undefined && appearance.showPanels !== this.showPanels) {
            this.showPanels = appearance.showPanels;
            (this.plugin?.layout as { updateProps?: (props: { showControls: boolean }) => void } | undefined)
                ?.updateProps?.({ showControls: appearance.showPanels });
        }
        if (appearance.controls !== undefined) {
            this.player.applyInput({ showControls: appearance.controls });
        }
        if (appearance.background !== undefined) {
            this.background = appearance.background;
            this.syncBackground();
        }
    }

    setSceneRevision(sceneRevision: number) {
        this.sceneRevision = sceneRevision;
    }

    setSceneSnapshot(snapshot: SceneSnapshot, sceneRevision = 0) {
        this.sceneSnapshot = snapshot;
        this.sceneRevision = sceneRevision;
    }

    setScene<K extends ScenePart>(part: K, value: SceneSnapshot[K], sceneRevision?: number) {
        this.sceneSnapshot = { ...this.sceneSnapshot, [part]: value };
        if (sceneRevision !== undefined) this.sceneRevision = sceneRevision;
        if (part === 'representations' && this.plugin) {
            PluginCommands.Toast.Hide(this.plugin, { key: 'representation_error' });
        }
        return this.afterLoad(session => this.scene.sync(session));
    }

    applyPlayback(input: PlaybackInput) {
        this.player.applyInput(input);
    }

    setFrameCount(frameCount: number) {
        if (this.source.kind === 'coordinates' && frameCount > this.source.frame_count) {
            this.source = { ...this.source, frame_count: frameCount };
        }
        this.player.setFrameCount(frameCount);
    }

    setSource(
        source: Source,
        options?: { fetchFrame?: FrameFetcher | ((frame: number, signal: AbortSignal) => Promise<DeferredCoordinates>) },
    ) {
        this.source = source;
        this.fetchFrame = options?.fetchFrame;
        return this.scheduleSource();
    }

    private syncBackground() {
        const canvas = this.plugin?.canvas3d;
        if (!canvas?.setProps) return;
        const { background } = this;
        this.syncingBackground = true;
        try {
            if (background === 'transparent') {
                canvas.setProps({ transparentBackground: true, checkeredTransparentBackground: false });
            } else {
                canvas.setProps({
                    transparentBackground: false,
                    renderer: { backgroundColor: background == null ? DEFAULT_BACKGROUND : Color(background) },
                });
            }
        } finally {
            this.syncingBackground = false;
        }
    }

    private applyViewport(settings: ViewportSettings) {
        if (!this.plugin) return;
        applyViewportSettings(this.plugin, this.defaultViewport, settings);
        this.emitViewportIfChanged();
    }

    private emitViewportIfChanged() {
        if (this.disposed || !this.plugin || !this.onViewportChange) return;
        const diff = diffViewportSettings(this.defaultViewport, readViewportSettings(this.plugin));
        const json = JSON.stringify(diff);
        if (json === this.lastViewportJson) return;
        this.lastViewportJson = json;
        this.onViewportChange(diff);
    }

    private clearCameraSyncTimer() {
        if (this.cameraSyncTimer !== null) {
            clearTimeout(this.cameraSyncTimer);
            this.cameraSyncTimer = null;
        }
    }

    private scheduleCameraSync(delayMs = CAMERA_SYNC_DEBOUNCE_MS) {
        if (this.disposed || !this.onCameraChange) return;
        this.clearCameraSyncTimer();
        this.cameraSyncTimer = setTimeout(() => {
            this.cameraSyncTimer = null;
            if (this.disposed || !this.plugin) return;
            const camera = this.plugin.canvas3d?.camera;
            if (!camera?.getSnapshot) return;
            if (camera.transition?.inTransition) {
                this.scheduleCameraSync(50);
                return;
            }
            const serialized = serializeCameraSnapshot(camera.getSnapshot());
            if (!serialized) return;
            const json = JSON.stringify(serialized);
            if (json === this.lastCameraJson) return;
            this.lastCameraJson = json;
            this.onCameraChange?.(serialized);
        }, delayMs);
    }

    private syncFromCanvasSettings() {
        if (this.disposed || !this.plugin) return;
        this.scheduleCameraSync();
        if (!this.syncingBackground) {
            const bg = readCanvasBackground(this.plugin, Number(DEFAULT_BACKGROUND));
            if (bg !== undefined && bg !== this.background) {
                this.background = bg;
                this.onBackgroundChange?.(bg);
            }
        }
        this.emitViewportIfChanged();
    }

    private enqueue(task: () => Promise<void>, stage = 'load-current-source') {
        this.queued++;
        const result = this.pending.then(task);
        this.pending = result.catch(error => this.reportError(stage, error)).finally(() => {
            if (--this.queued === 0) this.reportShown();
        });
        return this.pending;
    }

    private reportShown() {
        if (this.disposed || !this.onShown) return;
        const status = this.loadFailed ? 'error' : this.session?.ready ? 'ready' : null;
        if (!status) return;
        this.onShown({
            revision: this.sceneRevision,
            status,
            selection_error: this.session?.selectionError ?? '',
            representation_error: this.session?.representationError ?? '',
        });
    }

    private invalidate() {
        this.session?.cancel();
        this.player.halt();
        return ++this.revision;
    }

    private scheduleSource() {
        const revision = this.invalidate();
        return this.enqueue(async () => {
            if (this.disposed || revision !== this.revision) return;
            this.loadFailed = false;
            try {
                await this.ensurePlugin(revision);
                if (!this.disposed && revision === this.revision) await this.load(revision);
            } catch (error) {
                this.loadFailed = revision === this.revision;
                throw error;
            }
        });
    }

    private async ensurePlugin(revision: number) {
        if (this.plugin) return;
        const initialShowPanels = this.showPanels;
        const plugin = await this.createPlugin(initialShowPanels);
        if (this.disposed || revision !== this.revision) {
            plugin.dispose();
            return;
        }
        this.plugin = plugin;
        const layout = plugin.layout as unknown as {
            state?: { showControls?: boolean };
            updateProps?: (props: { showControls: boolean }) => void;
        } | undefined;
        if (
            this.showPanels !== initialShowPanels
            || (layout?.state?.showControls !== undefined && layout.state.showControls !== this.showPanels)
        ) {
            layout?.updateProps?.({ showControls: this.showPanels });
        }
        plugin.config?.set(PluginConfig.Viewport.ShowTrajectoryControls, false);
        plugin.config?.set(PluginConfig.Viewport.ShowAnimation, false);
        this.syncBackground();
        this.defaultViewport = readViewportSettings(plugin);
        const cameraChangedSub = plugin.canvas3d?.camera?.changed?.subscribe(() => this.scheduleCameraSync());
        if (cameraChangedSub) this.cleanups.push(() => cameraChangedSub.unsubscribe());
        const cameraStateSub = plugin.canvas3d?.camera?.stateChanged?.subscribe(() => this.scheduleCameraSync());
        if (cameraStateSub) this.cleanups.push(() => cameraStateSub.unsubscribe());
        const settingsSub = plugin.events?.canvas3d?.settingsUpdated?.subscribe(() => this.syncFromCanvasSettings());
        if (settingsSub) this.cleanups.push(() => settingsSub.unsubscribe());
        const ctxSub = plugin.canvas3dContext?.changed?.subscribe(() => this.syncFromCanvasSettings());
        if (ctxSub) this.cleanups.push(() => ctxSub.unsubscribe());
        this.cleanups.push(() => this.clearCameraSyncTimer());
    }

    private afterLoad(task: (session: SourceSession) => Promise<unknown>) {
        const revision = this.revision;
        return this.enqueue(async () => {
            const session = this.session;
            if (this.disposed || revision !== this.revision || !session?.active || !session.ready) return;
            await task(session);
        }, 'viewer-request');
    }

    start() {
        return this.scheduleSource();
    }

    private async load(revision: number) {
        const plugin = this.plugin;
        if (!plugin) return;
        const { player } = this;
        const session = new SourceSession(plugin, this.source, settings => this.applyViewport(settings));
        this.session = session;
        const isCurrent = () => !this.disposed && session.active && revision === this.revision;
        const { source } = session;

        this.onPlaybackChangeInitial();
        await player.reset();
        await this.edit(async () => {});
        if (!isCurrent()) return;
        await plugin.clear();
        if (!isCurrent()) return;

        if (source.kind === 'empty') {
            if (this.sceneSnapshot.viewport?.revision) {
                session.applied.viewport = this.sceneSnapshot.viewport.revision;
                session.applyViewport(this.sceneSnapshot.viewport.settings ?? {});
            }
            session.ready = true;
            return;
        }

        try {
            let trajectory: FrameBackend | null = null;
            if (source.kind === 'coordinates') {
                let resolved: CoordinatesSource<ResolvedFile> | null;
                if ('url' in source.model) {
                    const loaded = await resolveSourceFiles(source, session.aborts);
                    if (!isCurrent()) return;
                    if (!loaded || loaded.kind !== 'coordinates') {
                        this.onFileRequest?.();
                        return;
                    }
                    resolved = loaded;
                } else {
                    resolved = source as CoordinatesSource<FileSource>;
                }
                const backend = player.begin(plugin, source, this.fetchFrame);
                session.own(() => backend.dispose());
                let structure = getStructureSource(resolved);
                resolved = null;
                if (!structure || structure.kind !== 'data') {
                    throw new Error('Coordinate trajectory requires a model file.');
                }
                let skipDefaultPreset = this.sceneSnapshot.representations.revision > 0
                    && !this.sceneSnapshot.representations.keep_defaults;
                if (skipDefaultPreset) {
                    try {
                        for (const spec of this.sceneSnapshot.representations.items) {
                            selectionExpression(spec.selection);
                        }
                    } catch (error) {
                        if (!(error instanceof SelectionScriptError)) throw error;
                        skipDefaultPreset = false;
                    }
                }
                if (skipDefaultPreset) session.representations.markDefaultsRemoved();
                trajectory = skipDefaultPreset
                    ? await this.loadCoordinates(
                        plugin,
                        structure,
                        () => player.clampFrame(player.frame),
                        backend,
                        { skipDefaultPreset: true },
                    )
                    : await this.loadCoordinates(
                        plugin,
                        structure,
                        () => player.clampFrame(player.frame),
                        backend,
                    );
                structure = null;
            } else {
                let loaded = await resolveSourceFiles(source, session.aborts);
                if (!isCurrent()) return;
                if (!loaded || loaded.kind === 'coordinates') {
                    this.onFileRequest?.();
                    return;
                }
                const trajectoryModel = await this.loadStructure(plugin, loaded);
                loaded = null;
                if (trajectoryModel && isCurrent()) {
                    trajectory = player.native(plugin, trajectoryModel);
                    session.own(() => trajectory?.dispose());
                }
            }
            if (!isCurrent()) return;
            player.activate(source.kind, trajectory);
            if (trajectory?.kind === 'native') {
                const targetFrame = player.clampFrame(player.frame);
                if (!trajectory.shows(targetFrame)) {
                    await this.edit(async () => {
                        if (!isCurrent()) return false;
                        const commit = trajectory.prepare(targetFrame);
                        return commit ? commit() : false;
                    });
                }
                if (!isCurrent()) return;
            }
            await this.scene.load(session);
            if (!isCurrent()) return;
            session.ready = true;
            this.scheduleCameraSync();
            player.start();
        } catch (error) {
            if (!isCurrent()) return;
            session.cancel();
            player.halt();
            player.applyInput({ playing: false });
            throw error;
        }
    }

    private onPlaybackChangeInitial() {
        if (this.player.displayedFrame !== -1) {
            this.player.displayedFrame = -1;
        }
    }

    dispose() {
        if (this.disposed) return this.pending;
        this.disposed = true;
        this.invalidate();
        this.player.dispose();
        this.cleanups.splice(0).forEach(cleanup => cleanup());
        return this.enqueue(async () => {
            await this.player.idle();
            await this.edit(async () => {});
            this.plugin?.dispose();
            this.plugin = null;
        });
    }

    idle() {
        return this.pending;
    }
}
