import type { RenderProps } from '@anywidget/types';
import { createTrajectoryControls } from './playback/controls.ts';
import type { DeferredCoordinates } from './playback/trajectory.ts';
import { SCENE_PARTS } from './scene/scene.ts';
import type { ScenePart } from './scene/scene.ts';
import type { FrameEncoding, FrameReply, Model, SceneSnapshot, Traits } from './types.ts';
import { decodeCoordinates, subscribe } from './utils.ts';
import { createPlugin, retargetShadowPointerEvents } from './viewer/plugin.ts';
import { ViewerController } from './viewer/viewer.ts';
import type { ViewerOptions } from './viewer/viewer.ts';

let requestSerial = 0;

function readSceneSnapshot(model: Model): SceneSnapshot {
    return {
        representations: model.get('_representations'),
        colors: model.get('_colors'),
        tooltips: model.get('_tooltips'),
        measurements: model.get('_measurements'),
        interactions: model.get('_interactions'),
        focus: model.get('_focus'),
        camera: model.get('_camera') ?? { revision: 0, seq: 0, snapshot: {}, duration_ms: 0 },
        viewport: model.get('_viewport') ?? { revision: 0, settings: {} },
    };
}

/** Connect an AnyWidget `Model<Traits>` to a framework-agnostic `ViewerController`. */
export function bindModelViewer(
    model: Model,
    options: Pick<ViewerOptions, 'controls' | 'createPlugin' | 'loadStructure' | 'loadCoordinates'>,
) {
    let lastSaveAt = 0;
    let writingModel = false;
    const pendingRequests = new Map<string, {
        resolve: (decode: DeferredCoordinates) => void;
        reject: (error: Error) => void;
    }>();

    function saveChanges(force: boolean) {
        const now = performance.now();
        if (force || now - lastSaveAt >= 250) {
            lastSaveAt = now;
            model.save_changes();
        }
    }

    function writeTraits(update: () => void, immediate = true) {
        writingModel = true;
        try {
            update();
        } finally {
            writingModel = false;
        }
        saveChanges(immediate);
    }

    const fetchCommFrame = (frame: number): Promise<DeferredCoordinates> => {
        const source = model.get('_source');
        const atomCount = source.kind === 'coordinates' ? source.atom_count : 0;
        const id = `trajectory-${++requestSerial}`;
        return new Promise<DeferredCoordinates>((resolve, reject) => {
            pendingRequests.set(id, { resolve, reject });
            try {
                model.send({ type: 'trajectory_frame_request', request_id: id, frame });
            } catch (error) {
                pendingRequests.delete(id);
                reject(error instanceof Error ? error : new Error(String(error)));
            }
        }).then(decode => typeof decode === 'function'
            ? () => {
                const arr = decode();
                if (arr.length !== atomCount * 3) throw new Error(`Invalid trajectory frame ${frame}.`);
                return arr;
            }
            : decode);
    };

    const viewer = new ViewerController({
        ...options,
        onPlaybackChange(patch, immediate) {
            writeTraits(() => {
                if (patch.frame !== undefined) model.set('frame', patch.frame);
                if (patch.displayedFrame !== undefined) model.set('displayed_frame', patch.displayedFrame);
                if (patch.playing !== undefined) model.set('playing', patch.playing);
                if (patch.intervalMs !== undefined) model.set('_playback_interval_ms', patch.intervalMs);
                if (patch.loop !== undefined) model.set('_playback_loop', patch.loop);
                if (patch.nativeFrameCount !== undefined) model.set('_native_frame_count', patch.nativeFrameCount);
            }, immediate);
        },
        onShown(report) {
            writeTraits(() => {
                model.set('_shown', report);
            }, true);
        },
        onCameraChange(camera) {
            writeTraits(() => {
                model.set('camera', camera);
            }, true);
        },
        onViewportChange(viewport) {
            writeTraits(() => {
                model.set('_viewport_state', viewport);
            }, true);
        },
        onBackgroundChange(background) {
            writeTraits(() => {
                model.set('_background', background);
            }, true);
        },
        onError(payload) {
            writeTraits(() => {
                model.set('viewer_error', {
                    ...payload,
                    timestamp: new Date().toISOString(),
                });
            }, true);
        },
        onFileRequest() {
            writeTraits(() => {
                model.set('_file_request', true);
            }, true);
        },
    });

    viewer.setAppearance({
        showPanels: model.get('_show_panels'),
        controls: model.get('_controls'),
        background: model.get('_background'),
    });
    viewer.setSceneSnapshot(readSceneSnapshot(model), model.get('_revision'));
    viewer.applyPlayback({
        frame: model.get('frame'),
        playing: model.get('playing'),
        intervalMs: model.get('_playback_interval_ms'),
        loop: model.get('_playback_loop'),
        showControls: model.get('_controls'),
    });

    const syncCurrentSource = () => {
        pendingRequests.clear();
        viewer.setSceneSnapshot(readSceneSnapshot(model), model.get('_revision'));
        writeTraits(() => {
            model.set('displayed_frame', -1);
        }, true);
        return viewer.setSource(model.get('_source'), { fetchFrame: fetchCommFrame });
    };

    const unsubscribes = [
        subscribe(model, 'msg:custom', (content: FrameReply, buffers: DataView[]) => {
            if (!content || (content.type !== 'trajectory_frame' && content.type !== 'trajectory_frame_error')) {
                return;
            }
            const entry = pendingRequests.get(content.request_id);
            if (!entry) return;
            pendingRequests.delete(content.request_id);
            if (content.type === 'trajectory_frame_error') {
                entry.reject(new Error(content.error));
                return;
            }
            entry.resolve(() => {
                const buffer = buffers?.[0];
                if (!buffer) throw new Error('Missing trajectory frame buffer.');
                return decodeCoordinates(content as FrameEncoding, buffer);
            });
        }),
        subscribe(model, 'change:_source', () => {
            if (!writingModel) void syncCurrentSource();
        }),
        subscribe(model, 'change:_show_panels', () => {
            if (!writingModel) viewer.setAppearance({ showPanels: model.get('_show_panels') });
        }),
        subscribe(model, 'change:_controls', () => {
            if (!writingModel) viewer.setAppearance({ controls: model.get('_controls') });
        }),
        subscribe(model, 'change:_background', () => {
            if (!writingModel) viewer.setAppearance({ background: model.get('_background') });
        }),
        subscribe(model, 'change:frame', () => {
            if (!writingModel) viewer.applyPlayback({ frame: model.get('frame') });
        }),
        subscribe(model, 'change:playing', () => {
            if (!writingModel) viewer.applyPlayback({ playing: model.get('playing') });
        }),
        subscribe(model, 'change:_playback_interval_ms', () => {
            if (!writingModel) viewer.applyPlayback({ intervalMs: model.get('_playback_interval_ms') });
        }),
        subscribe(model, 'change:_playback_loop', () => {
            if (!writingModel) viewer.applyPlayback({ loop: model.get('_playback_loop') });
        }),
        subscribe(model, 'change:_revision', () => {
            if (!writingModel) viewer.setSceneRevision(model.get('_revision'));
        }),
        ...SCENE_PARTS.map((part: ScenePart) => subscribe(model, `change:_${part}`, () => {
            if (!writingModel) {
                void viewer.setScene(part, model.get(`_${part}`), model.get('_revision'));
            }
        })),
    ];

    return {
        viewer,
        start() {
            return syncCurrentSource();
        },
        dispose() {
            pendingRequests.clear();
            unsubscribes.splice(0).forEach(unsubscribe => unsubscribe());
            return viewer.dispose();
        },
    };
}

function render({ model, el }: RenderProps<Traits>) {
    const container = document.createElement('div');
    container.className = 'anymol-viewer';

    function syncSize() {
        const rawHeight = (model.get('_height') || 'auto').trim();
        const rawWidth = (model.get('_width') || '100%').trim();
        container.style.height = '';
        container.style.width = '';
        container.style.height = rawHeight;
        container.style.width = rawWidth;
        const autoHeight = rawHeight.toLowerCase() === 'auto' || container.style.height === '';
        container.classList.toggle('anymol-auto-height', autoHeight);
        container.classList.toggle('anymol-transparent', model.get('_background') === 'transparent');
    }
    syncSize();

    const sizeUnsubs = [
        subscribe(model, 'change:_height', syncSize),
        subscribe(model, 'change:_width', syncSize),
        subscribe(model, 'change:_background', syncSize),
    ];

    const host = document.createElement('div');
    host.className = 'anymol-host';
    container.appendChild(host);
    el.appendChild(container);
    const pointer = retargetShadowPointerEvents(el, host);

    const controls = createTrajectoryControls(container, {
        seek: frame => bound.viewer.player.actions.seek(frame),
        step: delta => bound.viewer.player.actions.step(delta),
        play: () => bound.viewer.player.actions.play(),
        loop: () => bound.viewer.player.actions.loop(),
        speed: interval => bound.viewer.player.actions.speed(interval),
    });

    const bound = bindModelViewer(model, {
        controls,
        createPlugin: showPanels => createPlugin(host, showPanels, { fullscreenTarget: container }),
    });

    let disposed = false;
    void bound.start().then(() => {
        if (!disposed) bound.viewer.player.syncControls();
    });

    return () => {
        disposed = true;
        sizeUnsubs.forEach(unsubscribe => unsubscribe());
        const done = bound.dispose();
        controls.dispose();
        container.remove();
        pointer.dispose();
        return done;
    };
}

export default { render };
