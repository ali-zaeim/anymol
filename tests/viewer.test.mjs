import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compileMolstar, deferred, installDomStub, modelFixture } from './helpers.mjs';

installDomStub();

const {
    bindModelViewer,
    getStructureSource,
    getTrajectorySource,
    CoordinateFrames,
    serializeCameraSnapshot,
    toMolstarCameraSnapshot,
    diffViewportSettings,
    applyViewportSettings,
    DefaultCanvas3DParams,
} = await compileMolstar(`
    export { bindModelViewer } from './molstar.ts';
    export { getStructureSource, getTrajectorySource } from './viewer/sources.ts';
    export { CoordinateFrames } from './playback/trajectory.ts';
    export {
        serializeCameraSnapshot,
        toMolstarCameraSnapshot,
        diffViewportSettings,
        applyViewportSettings,
    } from './scene/camera.ts';
    export { DefaultCanvas3DParams } from 'molstar/lib/mol-canvas3d/canvas3d';
`);

const source = text => ({
    kind: 'structure',
    model: { format: 'pdb', binary: false, data: new TextEncoder().encode(text) },
});
const tick = () => new Promise(resolve => setImmediate(resolve));

function fixture(t, overrides = {}) {
    const model = modelFixture({
        _width: '100%',
        _height: 'auto',
        _source: source('first'),
        _show_panels: false,
        _controls: true,
        _background: null,
        _native_frame_count: 0,
        _file_request: false,
        frame: 0,
        displayed_frame: -1,
        playing: false,
        _playback_loop: false,
        _playback_interval_ms: 1000 / 30,
        _representations: { revision: 0, keep_defaults: false, items: [] },
        _colors: { revision: 0, items: [], non_selected_color: null },
        _tooltips: { revision: 1, items: [{ selection: 'all', text: 'tooltip' }] },
        _measurements: { revision: 0, items: [] },
        _interactions: { revision: 0, items: [] },
        _focus: { revision: 0, seq: 0, selections: 'all' },
        _camera: { revision: 0, seq: 0, snapshot: {}, duration_ms: 0 },
        _viewport: { revision: 0, settings: {} },
        _viewport_state: {},
        camera: {},
        viewer_error: {},
        _revision: 0,
        _shown: {},
    });
    const plugins = [];
    const loads = [];
    const makePlugin = () => {
        const labels = new Set();
        const draws = new Set();
        const subscribe = listeners => callback => {
            listeners.add(callback);
            return { unsubscribe: () => listeners.delete(callback) };
        };
        const plugin = {
            labels,
            clears: 0,
            disposals: 0,
            toasts: [],
            clear: async () => { plugin.clears++; },
            commands: { dispatch: async (_command, toast) => { plugin.toasts.push(toast); } },
            dispose: () => { plugin.disposals++; },
            config: { set() {} },
            layout: { setProps() {}, events: { updated: { next() {} } } },
            managers: {
                structure: { hierarchy: { current: { structures: [] } } },
                camera: { focusLoci() {} },
                lociLabels: { addProvider: p => labels.add(p), removeProvider: p => labels.delete(p) },
            },
            build: () => ({ to: () => ({ update: () => ({ commit: async () => {} }) }) }),
            canvas3d: {
                setProps() {},
                didDraw: { subscribe(callback) { callback(); return subscribe(draws)(callback); } },
                requestDraw() { setImmediate(() => [...draws].forEach(callback => callback())); },
            },
            helpers: {},
        };
        plugins.push(plugin);
        return plugin;
    };
    const bound = bindModelViewer(model, {
        controls: { update() {}, dispose() {} },
        createPlugin: async () => makePlugin(),
        loadStructure: async (_plugin, loaded) => {
            const struct = getStructureSource(loaded);
            if (struct?.kind === 'data') loads.push(struct.data);
            return null;
        },
        ...overrides,
    });
    t.after(() => bound.dispose());
    return { model, plugins, loads, viewer: bound.viewer, start: () => bound.start(), dispose: () => bound.dispose(), makePlugin };
}

test('a newer source cancels a delayed load, skips stale queued sources, and owns fresh subscriptions', async t => {
    const started = deferred();
    const first = deferred();
    t.after(() => first.resolve(null));
    const loads = [];
    const f = fixture(t, {
        loadStructure: async (_plugin, loaded) => {
            const struct = getStructureSource(loaded);
            loads.push(struct.data);
            if (struct.data === 'first') {
                started.resolve();
                return first.promise;
            }
            return null;
        },
    });
    const initial = f.start();
    await started.promise;
    f.model.set('_source', source('skipped'));
    f.model.set('_source', source('latest'));
    first.reject(new Error('obsolete load failed'));
    await initial;
    await f.viewer.idle();
    assert.deepEqual(loads, ['first', 'latest']);
    assert.deepEqual(f.model.get('viewer_error'), {}, 'obsolete failures cannot replace current status');
    const [plugin] = f.plugins;
    assert.equal(plugin.labels.size, 1);
    f.model.set('_source', source('replacement'));
    assert.equal(plugin.labels.size, 0, 'old tooltip providers stop immediately');
    await f.viewer.idle();
    assert.equal(plugin.labels.size, 1, 'saved tooltips are replayed once');
    await f.dispose();
    assert.equal(plugin.disposals, 1);
    assert.equal(plugin.labels.size, 0);
    assert.ok([...f.model.listeners.values()].every(set => set.size === 0));
});

test('source updates during plugin creation eventually load the latest source', async t => {
    const creation = deferred();
    const started = deferred();
    let creates = 0;
    const f = fixture(t, {
        createPlugin: async () => {
            if (++creates === 1) {
                started.resolve();
                return creation.promise;
            }
            return f.makePlugin();
        },
    });
    const initial = f.start();
    await started.promise;
    f.model.set('_source', source('latest'));
    const abandoned = f.makePlugin();
    creation.resolve(abandoned);
    await initial;
    await f.viewer.idle();
    assert.equal(abandoned.disposals, 1);
    assert.deepEqual(f.loads, ['latest']);
    assert.equal(f.plugins[1].labels.size, 1);
});

test('disposing during plugin creation releases the late plugin without loading or leaking listeners', async t => {
    const creation = deferred();
    const started = deferred();
    const f = fixture(t, {
        createPlugin: async () => {
            started.resolve();
            return creation.promise;
        },
    });
    const initial = f.start();
    await started.promise;
    const disposed = f.dispose();
    const plugin = f.makePlugin();
    creation.resolve(plugin);
    await initial;
    await disposed;
    assert.equal(plugin.disposals, 1);
    assert.deepEqual(f.loads, []);
    assert.equal(plugin.labels.size, 0);
    assert.ok([...f.model.listeners.values()].every(set => set.size === 0));
});

test('a failed load reports its error and status, and subsequent source replacement recovers', async t => {
    const f = fixture(t, {
        loadStructure: async (_plugin, loaded) => {
            const struct = getStructureSource(loaded);
            if (struct?.data === 'first') throw new Error('invalid structure');
            return null;
        },
    });
    await f.start();
    assert.equal(f.model.get('viewer_error').error, 'invalid structure');
    assert.equal(f.plugins[0].toasts[0].message(), 'invalid structure');
    assert.deepEqual(f.model.get('_shown'), {
        revision: 0,
        status: 'error',
        selection_error: '',
        representation_error: '',
    });
    assert.equal(f.plugins[0].labels.size, 0);
    f.model.set('_source', source('valid'));
    await f.viewer.idle();
    assert.equal(f.plugins[0].labels.size, 1);
    assert.equal(f.plugins[0].disposals, 0, 'source replacement reuses the plugin');
    assert.deepEqual(f.model.get('_shown'), {
        revision: 0,
        status: 'ready',
        selection_error: '',
        representation_error: '',
    });
    f.model.set('_revision', 1);
    f.model.set('_tooltips', { revision: 2, items: [] });
    await f.viewer.idle();
    assert.deepEqual(f.model.get('_shown'), {
        revision: 1,
        status: 'ready',
        selection_error: '',
        representation_error: '',
    });
});

test('served structure and native files fetch over loopback or request inline bytes on failure', async t => {
    const realFetch = globalThis.fetch;
    t.after(() => { globalThis.fetch = realFetch; });
    globalThis.fetch = async url => {
        if (url.startsWith('http://unreachable/')) throw new TypeError('Failed to fetch');
        if (url.startsWith('http://foreign/')) return new Response('<html>not a molecule</html>', { status: 200 });
        return new Response(url, { headers: { 'x-anymol-file': '1' } });
    };
    const native = host => ({
        kind: 'native',
        model: { url: `http://${host}/model`, format: 'pdb', binary: false },
        coordinates: { url: `http://${host}/frames`, format: 'xtc', binary: true },
    });
    const loads = [];
    const structLoads = [];
    const f = fixture(t, {
        loadStructure: async (_plugin, loaded) => {
            const traj = getTrajectorySource(loaded);
            if (traj) loads.push(traj);
            const struct = getStructureSource(loaded);
            if (struct?.kind === 'data') structLoads.push(struct.data);
            return null;
        },
    });
    f.model.set('_source', native('unreachable'));
    await f.viewer.idle();
    assert.equal(f.model.get('_file_request'), true);
    assert.deepEqual(loads, []);
    assert.deepEqual(f.model.get('_shown'), {});

    f.model.set('_file_request', false);
    f.model.set('_source', native('foreign'));
    await f.viewer.idle();
    assert.equal(f.model.get('_file_request'), true, 'foreign 200 without X-Anymol-File falls back');
    assert.deepEqual(loads, []);

    f.model.set('_file_request', false);
    f.model.set('_source', native('kernel'));
    await f.viewer.idle();
    assert.deepEqual(
        loads.map(({ model, coordinates }) => [model.data, new TextDecoder().decode(coordinates.data)]),
        [['http://kernel/model', 'http://kernel/frames']],
    );

    f.model.set('_source', {
        kind: 'structure',
        model: { url: 'http://kernel/structure.cif', format: 'mmcif', binary: false },
    });
    await f.viewer.idle();
    assert.deepEqual(structLoads, ['http://kernel/structure.cif']);
});

test('source replacement waits for an in-flight frame edit before clearing the plugin', async t => {
    const edit = deferred();
    const editing = deferred();
    t.after(() => edit.resolve());
    const f = fixture(t, {
        loadCoordinates: async (_plugin, _source, getRequestedFrame, backend) => {
            await backend.initialFrame;
            const coordinates = new CoordinateFrames(1);
            backend.render = { kind: 'loading', coordinates };
            const frame = backend.initialFrameIndex(getRequestedFrame());
            backend.commitFrame(frame, backend.frameAt(frame));
            backend.render = {
                kind: 'ready',
                coordinates,
                coordinateModel: { ref: 'coordinates' },
                highlights: { update() {}, dispose() {} },
            };
            return backend;
        },
    });
    f.model.set('_source', {
        kind: 'coordinates',
        model: source('').model,
        frame_count: 2,
        atom_count: 1,
        frames_data: new Uint8Array(new Float32Array(6).buffer),
    });
    await f.start();
    await f.viewer.player.idle();
    const [plugin] = f.plugins;
    plugin.build = () => ({
        to: () => ({
            update: () => ({
                commit: async () => {
                    editing.resolve();
                    await edit.promise;
                },
            }),
        }),
    });
    f.model.set('frame', 1);
    await editing.promise;
    f.model.set('_source', source('replacement'));
    await tick();
    assert.equal(plugin.clears, 1, 'clearing waits until the old frame commit settles');
    edit.resolve();
    await f.viewer.idle();
    assert.equal(plugin.clears, 2);
    assert.equal(f.model.get('displayed_frame'), -1, 'old draw cannot acknowledge a frame of the new source');
    assert.deepEqual(f.loads, ['replacement']);
});

test('camera serialization, viewport diff/merge, and viewer sync work cleanly without clobbering', async t => {
    // Pure helpers: degrees <-> radians and tagged-union diffing.
    const serialized = serializeCameraSnapshot({
        mode: 'orthographic',
        position: Float32Array.from([1, 2, 3]),
        target: Float32Array.from([0, 0, 0]),
        up: Float32Array.from([0, 1, 0]),
        fov: Math.PI / 4,
        radius: 15,
        radiusMax: 40,
        fog: 25,
        clipFar: false,
        minNear: 2,
        minFar: 0,
    });
    assert.deepEqual(serialized, {
        mode: 'orthographic',
        position: [1, 2, 3],
        target: [0, 0, 0],
        up: [0, 1, 0],
        fov: 45,
        radius: 15,
        fog: 25,
        clip_far: false,
        min_near: 2,
        min_far: 0,
    });
    assert.equal(serializeCameraSnapshot({ radius: 0 }), null);
    const back = toMolstarCameraSnapshot(serialized);
    assert.ok(Math.abs(back.fov - Math.PI / 4) < 1e-12);
    assert.deepEqual([...back.position], [1, 2, 3]);

    const baseline = {
        renderer: { exposure: 1, ambientIntensity: 0.4 },
        postprocessing: {
            outline: { name: 'off', params: {} },
            occlusion: { name: 'on', params: { radius: 5, bias: 0.8 } },
        },
        transparency: 'wboit',
    };
    const current = {
        renderer: { exposure: 1.5, ambientIntensity: 0.4 },
        postprocessing: {
            outline: { name: 'on', params: { scale: 2, threshold: 0.33, color: 0, includeTransparent: true } },
            occlusion: { name: 'on', params: { radius: 8, bias: 0.8 } },
        },
        transparency: 'dpoit',
    };
    assert.deepEqual(diffViewportSettings(baseline, current), {
        renderer: { exposure: 1.5 },
        postprocessing: {
            outline: { name: 'on', params: { scale: 2, threshold: 0.33, color: 0, includeTransparent: true } },
            occlusion: { name: 'on', params: { radius: 8 } },
        },
        transparency: 'dpoit',
    });

    // Live viewer sync: camera changes, settingsUpdated viewport/background sync, and set_camera/set_scene restore.
    const events = {
        cameraChanged: new Set(),
        cameraStateChanged: new Set(),
        settingsUpdated: new Set(),
    };
    const emit = set => () => { for (const fn of set) fn(); };
    const sub = set => ({ subscribe: fn => { set.add(fn); return { unsubscribe: () => set.delete(fn) }; } });
    const cameraSnapshots = [];
    const cameraSetStates = [];
    const appliedProps = [];
    let currentCam = {
        mode: 'perspective',
        position: [0, 0, 50],
        target: [0, 0, 0],
        up: [0, 1, 0],
        fov: Math.PI / 4,
        radius: 12,
        radiusMax: 30,
        fog: 50,
        clipFar: true,
        minNear: 5,
        minFar: 0,
    };
    let canvasProps = structuredClone(DefaultCanvas3DParams);
    canvasProps.renderer.backgroundColor = 0xFCFBF9;
    let ctxTransparency = 'wboit';
    const f = fixture(t, {
        createPlugin: async () => {
            const plugin = f.makePlugin();
            plugin.managers.camera.setSnapshot = (snapshot, durationMs) => {
                cameraSnapshots.push({ snapshot, durationMs });
                currentCam = { ...currentCam, ...snapshot };
            };
            plugin.canvas3d.camera = {
                transition: { inTransition: false },
                getSnapshot: () => currentCam,
                setState: (snapshot, durationMs) => {
                    cameraSetStates.push({ snapshot, durationMs });
                    currentCam = { ...currentCam, ...snapshot };
                },
                changed: sub(events.cameraChanged),
                stateChanged: sub(events.cameraStateChanged),
            };
            Object.defineProperty(plugin.canvas3d, 'props', { get: () => canvasProps });
            plugin.canvas3d.setProps = patch => {
                appliedProps.push(patch);
                if (patch.transparentBackground !== undefined) {
                    canvasProps.transparentBackground = patch.transparentBackground;
                }
                if (patch.renderer) {
                    canvasProps.renderer = { ...canvasProps.renderer, ...patch.renderer };
                }
                if (patch.postprocessing) {
                    canvasProps.postprocessing = { ...canvasProps.postprocessing, ...patch.postprocessing };
                }
            };
            plugin.canvas3dContext = {
                get props() { return { transparency: ctxTransparency }; },
                setProps(next) { if (next.transparency) ctxTransparency = next.transparency; },
            };
            plugin.events = {
                canvas3d: {
                    settingsUpdated: {
                        ...sub(events.settingsUpdated),
                        next: emit(events.settingsUpdated),
                    },
                },
            };
            return plugin;
        },
    });
    await f.start();
    // Wait for debounced initial camera sync.
    await new Promise(resolve => setTimeout(resolve, 140));
    assert.equal(f.model.get('camera').mode, 'perspective');
    assert.deepEqual(f.model.get('camera').position, [0, 0, 50]);

    // Simulate user editing outline + background in Mol*'s UI panel.
    canvasProps = {
        ...canvasProps,
        renderer: { ...canvasProps.renderer, backgroundColor: 0x000000, exposure: 1.4 },
        postprocessing: { outline: { name: 'on', params: { scale: 2, threshold: 0.33, color: 0, includeTransparent: true } } },
    };
    emit(events.settingsUpdated)();
    assert.equal(f.model.get('_background'), 0x000000);
    assert.equal(f.model.get('_viewport_state').renderer.exposure, 1.4);
    assert.equal(f.model.get('_viewport_state').postprocessing.outline.name, 'on');

    // Applying a partial camera update merges with current camera snapshot and respects duration_ms.
    f.model.set('_revision', 1);
    f.model.set('_camera', { revision: 1, seq: 1, snapshot: { mode: 'orthographic' }, duration_ms: 0 });
    await f.viewer.idle();
    assert.equal(cameraSnapshots.length, 1);
    assert.equal(cameraSetStates.length, 0);
    assert.equal(cameraSnapshots[0].snapshot.mode, 'orthographic');
    assert.deepEqual(cameraSnapshots[0].snapshot.position, [0, 0, 50]);

    // Animated mode change switches projection mode in-place first so Mol* still animates pose.
    f.model.set('_revision', 2);
    f.model.set('_camera', {
        revision: 2,
        seq: 2,
        snapshot: { mode: 'perspective', position: [10, 20, 30] },
        duration_ms: 400,
    });
    await f.viewer.idle();
    assert.equal(cameraSetStates.length, 1);
    assert.equal(cameraSetStates[0].durationMs, 0);
    assert.equal(cameraSetStates[0].snapshot.mode, 'perspective');
    assert.deepEqual(cameraSetStates[0].snapshot.position, [0, 0, 50]);
    assert.equal(cameraSnapshots.length, 2);
    assert.equal(cameraSnapshots[1].durationMs, 400);
    assert.equal(cameraSnapshots[1].snapshot.mode, 'perspective');
    assert.deepEqual([...cameraSnapshots[1].snapshot.position], [10, 20, 30]);

    // Applying viewport reset `{}` restores baseline without clobbering backgroundColor.
    appliedProps.length = 0;
    f.model.set('_revision', 3);
    f.model.set('_viewport', { revision: 1, settings: {} });
    await f.viewer.idle();
    assert.equal(canvasProps.renderer.backgroundColor, 0x000000, 'viewport apply must not clobber backgroundColor');
    assert.equal(canvasProps.renderer.exposure, 1, 'viewport reset restores baseline exposure');
    assert.equal(canvasProps.postprocessing.outline.name, 'off', 'viewport reset restores baseline outline');
    assert.deepEqual(f.model.get('_viewport_state'), {});
});
