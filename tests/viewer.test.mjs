import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { compileMolstar, deferred, installDomStub, modelFixture } from './helpers.mjs';

installDomStub();

const {
    bindModelViewer,
    getStructureSource,
    getTrajectorySource,
    loadSource,
    loadTrajectoryStructure,
    CoordinateBackend,
    CoordinateFrames,
    decodeCoordinates,
    parseXtcCell,
    cellFromParams,
    packTopology,
    TOPOLOGY_FORMAT,
    Model,
    ModelSymmetry,
    PluginContext,
    DefaultPluginSpec,
    StateTransforms,
    serializeCameraSnapshot,
    toMolstarCameraSnapshot,
    diffViewportSettings,
    applyViewportSettings,
    DefaultCanvas3DParams,
} = await compileMolstar(`
    export { bindModelViewer } from './molstar.ts';
    export { getStructureSource, getTrajectorySource, loadSource } from './viewer/sources.ts';
    export { loadTrajectoryStructure } from './playback/coordinate-model.ts';
    export { CoordinateBackend } from './playback/backends.ts';
    export { CoordinateFrames } from './playback/trajectory.ts';
    export { decodeCoordinates, parseXtcCell, cellFromParams, packTopology, TOPOLOGY_FORMAT } from './codec.ts';
    export { Model } from 'molstar/lib/mol-model/structure';
    export { ModelSymmetry } from 'molstar/lib/mol-model-formats/structure/property/symmetry';
    export { PluginContext } from 'molstar/lib/mol-plugin/context';
    export { DefaultPluginSpec } from 'molstar/lib/mol-plugin/spec';
    export { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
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
            layoutUpdates: [],
            clear: async () => { plugin.clears++; },
            commands: { dispatch: async (_command, toast) => { plugin.toasts.push(toast); } },
            dispose: () => { plugin.disposals++; },
            config: { set() {} },
            layout: {
                setProps() {},
                updateProps(props) { plugin.layoutUpdates.push(props); },
                events: { updated: { next() {} } },
            },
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

const THREE_ATOM_PDB = [
    'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N',
    'ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C',
    'ATOM      3  C   ALA A   1       2.000   1.350   0.000  1.00  0.00           C',
    'END', '',
].join('\n');

const THREE_ATOM_PSF = [
    'PSF',
    '       1 !NTITLE',
    ' REMARKS minimal 3-atom test psf',
    '       3 !NATOM',
    '       1 A    1    ALA  N    NH1   -0.470000       14.0070           0',
    '       2 A    1    ALA  CA   CT1    0.070000       12.0110           0',
    '       3 A    1    ALA  C    C      0.510000       12.0110           0',
    '       2 !NBOND: bonds',
    '       1       2       2       3',
    '',
].join('\n');

function buildDcd(coordsAngstrom) {
    const n = coordsAngstrom.length;
    const bytes = new Uint8Array(196 + 3 * (8 + n * 4));
    const dv = new DataView(bytes.buffer);
    dv.setInt32(0, 84, true);
    bytes.set([0x43, 0x4f, 0x52, 0x44], 4); // 'CORD'
    dv.setInt32(8, 1, true); // NSET = 1
    dv.setInt32(16, 1, true); // NSAVC = 1
    dv.setFloat32(44, 1.0, true); // DELTA
    dv.setInt32(88, 84, true);
    // Title block (84 bytes: 4-byte count + 80-byte title).
    dv.setInt32(92, 84, true);
    dv.setInt32(96, 1, true);
    dv.setInt32(180, 84, true);
    // Natom block.
    dv.setInt32(184, 4, true);
    dv.setInt32(188, n, true);
    dv.setInt32(192, 4, true);
    let pos = 196;
    for (let axis = 0; axis < 3; axis++) {
        dv.setInt32(pos, n * 4, true);
        pos += 4;
        for (let i = 0; i < n; i++) {
            dv.setFloat32(pos, coordsAngstrom[i][axis], true);
            pos += 4;
        }
        dv.setInt32(pos, n * 4, true);
        pos += 4;
    }
    return bytes;
}

function buildTrr(coordsNm) {
    const n = coordsNm.length;
    const bytes = new Uint8Array(108 + n * 12);
    const dv = new DataView(bytes.buffer);
    dv.setInt32(0, 1993, false); // magic
    dv.setInt32(4, 13, false);
    dv.setInt32(8, 0, false); // versionSize
    dv.setInt32(20, 36, false); // boxSize = 9 * 4 => float32
    dv.setInt32(40, n * 12, false); // coordSize
    dv.setInt32(52, n, false); // natoms
    dv.setFloat32(72, 2.0, false);
    dv.setFloat32(88, 2.0, false);
    dv.setFloat32(104, 2.0, false);
    let pos = 108;
    for (let i = 0; i < n; i++) {
        dv.setFloat32(pos, coordsNm[i][0], false);
        dv.setFloat32(pos + 4, coordsNm[i][1], false);
        dv.setFloat32(pos + 8, coordsNm[i][2], false);
        pos += 12;
    }
    return bytes;
}

function buildXtc(coordsNm) {
    const n = coordsNm.length;
    const bytes = new Uint8Array(56 + n * 12);
    const dv = new DataView(bytes.buffer);
    dv.setInt32(0, 1995, false); // magic
    dv.setInt32(4, n, false); // natoms <= 9 => uncompressed
    dv.setFloat32(16, 2.0, false);
    dv.setFloat32(32, 2.0, false);
    dv.setFloat32(48, 2.0, false);
    dv.setInt32(52, n, false); // lsize
    let pos = 56;
    for (let i = 0; i < n; i++) {
        dv.setFloat32(pos, coordsNm[i][0], false);
        dv.setFloat32(pos + 4, coordsNm[i][1], false);
        dv.setFloat32(pos + 8, coordsNm[i][2], false);
        pos += 12;
    }
    return bytes;
}

function slicedViewWithOffset(bytes, offset = 16, tail = 12) {
    const padded = new Uint8Array(offset + bytes.byteLength + tail);
    padded.fill(0xff);
    padded.set(bytes, offset);
    const view = padded.subarray(offset, offset + bytes.byteLength);
    assert.equal(view.byteOffset, offset);
    assert.ok(view.byteLength < view.buffer.byteLength);
    return view;
}

function assertCoordsNear(model, expectedAngstrom, label) {
    const { x, y, z } = model.atomicConformation;
    assert.equal(x.length, expectedAngstrom.length, `${label}: atom count`);
    for (let i = 0; i < expectedAngstrom.length; i++) {
        assert.ok(Number.isFinite(x[i]) && Number.isFinite(y[i]) && Number.isFinite(z[i]), `${label}: finite atom ${i}`);
        assert.ok(Math.abs(x[i] - expectedAngstrom[i][0]) < 1e-4, `${label}: x[${i}]`);
        assert.ok(Math.abs(y[i] - expectedAngstrom[i][1]) < 1e-4, `${label}: y[${i}]`);
        assert.ok(Math.abs(z[i] - expectedAngstrom[i][2]) < 1e-4, `${label}: z[${i}]`);
    }
}

test('ownBinaryData slices non-zero byteOffset views for DCD, TRR, XTC and preserves TRR buffer across reuse', async t => {
    const coordsAngstrom = [
        [1.25, 2.5, 3.75],
        [4.5, 5.25, 6.0],
        [7.75, 8.5, 9.25],
    ];
    const coordsNm = coordsAngstrom.map(([x, y, z]) => [x / 10, y / 10, z / 10]);

    // 1. Loading DCD, TRR, and XTC from non-zero byteOffset sliced views succeeds without error or NaN corruption.
    for (const [format, raw] of [
        ['dcd', buildDcd(coordsAngstrom)],
        ['trr', buildTrr(coordsNm)],
        ['xtc', buildXtc(coordsNm)],
    ]) {
        const plugin = new PluginContext(DefaultPluginSpec());
        await plugin.init();
        t.after(() => plugin.dispose());
        const sliced = slicedViewWithOffset(raw, 16, 12);
        const modelSel = await loadSource(plugin, {
            kind: 'native',
            model: { data: THREE_ATOM_PDB, format: 'pdb', binary: false },
            coordinates: { data: sliced, format, binary: true },
        });
        assert.ok(modelSel?.isOk, `${format} with non-zero byteOffset loaded cleanly`);
        const loadedModel = plugin.managers.structure.hierarchy.current.structures[0].cell.obj.data.models[0];
        assertCoordsNear(loadedModel, coordsAngstrom, `${format} non-zero byteOffset`);
    }

    // 2. Reusing the exact same full-buffer TRR Uint8Array twice neither mutates the buffer nor corrupts coordinates.
    const trrBytes = buildTrr(coordsNm);
    assert.equal(trrBytes.byteOffset, 0);
    assert.equal(trrBytes.byteLength, trrBytes.buffer.byteLength);
    const snapshot = trrBytes.slice();

    for (let pass = 1; pass <= 2; pass++) {
        const plugin = new PluginContext(DefaultPluginSpec());
        await plugin.init();
        t.after(() => plugin.dispose());
        const modelSel = await loadSource(plugin, {
            kind: 'native',
            model: { data: THREE_ATOM_PDB, format: 'pdb', binary: false },
            coordinates: { data: trrBytes, format: 'trr', binary: true },
        });
        assert.ok(modelSel?.isOk, `TRR reuse pass ${pass} loaded cleanly`);
        const loadedModel = plugin.managers.structure.hierarchy.current.structures[0].cell.obj.data.models[0];
        assertCoordsNear(loadedModel, coordsAngstrom, `TRR reuse pass ${pass}`);
        assert.deepEqual(trrBytes, snapshot, `TRR source buffer must remain unmutated after pass ${pass}`);
    }
});

test('loadTrajectory handles uppercase topology and coordinate format names via case-insensitive fallback', async t => {
    const coordsAngstrom = [
        [1.0, 2.0, 3.0],
        [2.5, 2.0, 3.0],
        [3.1, 3.4, 3.0],
    ];
    const coordsNm = coordsAngstrom.map(([x, y, z]) => [x / 10, y / 10, z / 10]);

    for (const [modelData, modelFmt, coordData, coordFmt] of [
        [THREE_ATOM_PSF, 'PSF', buildXtc(coordsNm), 'XTC'],
        [THREE_ATOM_PSF, 'PSF', buildTrr(coordsNm), 'TRR'],
        [THREE_ATOM_PDB, 'pdb', buildDcd(coordsAngstrom), 'DCD'],
    ]) {
        const plugin = new PluginContext(DefaultPluginSpec());
        await plugin.init();
        t.after(() => plugin.dispose());
        const modelSel = await loadSource(plugin, {
            kind: 'native',
            model: { data: modelData, format: modelFmt, binary: false },
            coordinates: { data: coordData, format: coordFmt, binary: true },
        });
        assert.ok(modelSel?.isOk, `${modelFmt}+${coordFmt} loaded via case-insensitive lookup`);
        const loadedModel = plugin.managers.structure.hierarchy.current.structures[0].cell.obj.data.models[0];
        assertCoordsNear(loadedModel, coordsAngstrom, `${modelFmt}+${coordFmt}`);
    }
});

test('invalid initial representation selection script on coordinate trajectory preserves Mol* default preset visuals', async t => {
    const amtpBytes = packTopology({
        atomCount: 8,
        atomNames: ['N', 'CA', 'C', 'O', 'N', 'CA', 'C', 'O'],
        compIds: ['ALA', 'ALA', 'ALA', 'ALA', 'GLY', 'GLY', 'GLY', 'GLY'],
        elements: ['N', 'C', 'C', 'O', 'N', 'C', 'C', 'O'],
        chainIds: Array(8).fill('A'),
        seqIds: new Int32Array([1, 1, 1, 1, 2, 2, 2, 2]),
        residueIndices: new Uint32Array([0, 0, 0, 0, 1, 1, 1, 1]),
    });
    const coords = new Float32Array([
        0, 1.45, 2.0, 1.3, 3.35, 4.0, 5.45, 6.1,
        0, 0, 1.35, 2.35, 1.35, 2.7, 2.7, 1.65,
        0, 0, 0, 0, 0, 0, 0, 0,
    ]);
    const coordSource = {
        kind: 'coordinates',
        model: { data: amtpBytes, format: TOPOLOGY_FORMAT, binary: true },
        frame_count: 1,
        atom_count: 8,
        frames_data: new Uint8Array(coords.buffer),
        frames_url: null,
    };

    let realPlugin = null;
    const model = modelFixture({
        _width: '100%',
        _height: 'auto',
        _source: coordSource,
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
        _representations: {
            revision: 1,
            keep_defaults: false,
            items: [{
                type: 'cartoon',
                selection: [{ vmd: 'name and' }],
                color: null,
                color_theme: null,
                opacity: null,
                params: {},
            }],
        },
        _colors: { revision: 0, items: [], non_selected_color: null },
        _tooltips: { revision: 0, items: [] },
        _measurements: { revision: 0, items: [] },
        _interactions: { revision: 0, items: [] },
        _focus: { revision: 0, seq: 0, selections: 'all' },
        _camera: { revision: 0, seq: 0, snapshot: {}, duration_ms: 0 },
        _viewport: { revision: 0, settings: {} },
        _viewport_state: {},
        camera: {},
        viewer_error: {},
        _revision: 1,
        _shown: {},
    });
    const bound = bindModelViewer(model, {
        controls: { update() {}, dispose() {} },
        createPlugin: async () => {
            const p = new PluginContext(DefaultPluginSpec());
            await p.init();
            realPlugin = p;
            return p;
        },
    });
    t.after(() => bound.dispose());

    await bound.start();
    await bound.viewer.idle();

    assert.ok(realPlugin, 'real PluginContext created');
    const visuals = [...realPlugin.state.data.cells.values()].filter(
        cell => cell.transform.transformer === StateTransforms.Representation.StructureRepresentation3D,
    );
    assert.ok(visuals.length > 0, 'Mol* default preset visuals must be preserved instead of a blank canvas');
    assert.equal(model.get('_shown').status, 'ready');
    assert.match(
        model.get('_shown').selection_error,
        /set_representations: Mol\* cannot translate the vmd selection "name and"/,
    );
});

test('CoordinatesSource resolves ServedFile model over loopback or requests inline bytes on failure, and live _show_panels calls layout.updateProps', async t => {
    const realFetch = globalThis.fetch;
    t.after(() => { globalThis.fetch = realFetch; });

    const fetchedUrls = [];
    globalThis.fetch = async url => {
        fetchedUrls.push(url);
        if (url.startsWith('http://unreachable/')) throw new TypeError('Failed to fetch');
        if (url.startsWith('http://foreign/')) return new Response('not anymol', { status: 200 });
        if (url.endsWith('/file')) {
            return new Response(THREE_ATOM_PDB, {
                status: 200,
                headers: { 'x-anymol-file': '1' },
            });
        }
        return new Response(buildXtc([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]), {
            status: 200,
            headers: { 'x-anymol-frame': '1', 'x-anymol-encoding': 'xtc' },
        });
    };

    const coordLoads = [];
    const f = fixture(t, {
        loadCoordinates: async (_plugin, structureSource, getRequestedFrame, backend) => {
            coordLoads.push(structureSource);
            await backend.initialFrame;
            const coordinates = new CoordinateFrames(3);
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
    const makeCoordSource = host => ({
        kind: 'coordinates',
        model: { url: `http://${host}/tok/file`, format: 'pdb', binary: false },
        frame_count: 2,
        atom_count: 3,
        frames_data: new Uint8Array(),
        frames_url: `http://${host}/tok/frames`,
    });

    // Unreachable and foreign ServedFile models request inline bytes without starting frame fetches.
    for (const host of ['unreachable', 'foreign']) {
        fetchedUrls.length = 0;
        f.model.set('_file_request', false);
        f.model.set('_source', makeCoordSource(host));
        await f.viewer.idle();
        assert.equal(f.model.get('_file_request'), true, `${host} triggers _file_request`);
        assert.deepEqual(coordLoads, [], `${host} does not call loadCoordinates`);
        assert.deepEqual(fetchedUrls, [`http://${host}/tok/file`], `${host} does not start frames_url fetch`);
    }

    // Reachable loopback ServedFile model resolves and streams XTC frames cleanly.
    fetchedUrls.length = 0;
    f.model.set('_file_request', false);
    f.model.set('_source', makeCoordSource('kernel'));
    await f.viewer.idle();
    assert.equal(f.model.get('_file_request'), false);
    assert.equal(coordLoads.length, 1);
    assert.equal(coordLoads[0].kind, 'data');
    assert.equal(coordLoads[0].data, THREE_ATOM_PDB);
    assert.equal(coordLoads[0].format, 'pdb');
    assert.ok(fetchedUrls.includes('http://kernel/tok/file'));
    assert.ok(fetchedUrls.includes('http://kernel/tok/frames/0'));

    // Live _show_panels toggle invokes layout.updateProps (so Mol* React Layout re-renders).
    f.model.set('_show_panels', true);
    f.model.set('_show_panels', false);
    assert.deepEqual(f.plugins[0].layoutUpdates, [
        { showControls: true },
        { showControls: false },
    ]);
});

test('loadTrajectoryStructure handles uppercase structure formats on CoordinatesSource', async t => {
    const coords = new Float32Array([
        1.0, 2.5, 3.1,
        2.0, 2.0, 3.4,
        3.0, 3.0, 3.0,
    ]);
    let realPlugin = null;
    const model = modelFixture({
        _width: '100%',
        _height: 'auto',
        _source: {
            kind: 'coordinates',
            model: { data: new TextEncoder().encode(THREE_ATOM_PDB), format: 'PDB', binary: false },
            frame_count: 1,
            atom_count: 3,
            frames_data: new Uint8Array(coords.buffer),
            frames_url: null,
        },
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
        _tooltips: { revision: 0, items: [] },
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
    const bound = bindModelViewer(model, {
        controls: { update() {}, dispose() {} },
        createPlugin: async () => {
            const p = new PluginContext(DefaultPluginSpec());
            await p.init();
            realPlugin = p;
            return p;
        },
    });
    t.after(() => bound.dispose());

    await bound.start();
    await bound.viewer.idle();
    assert.equal(model.get('_shown').status, 'ready');
    const loadedModel = realPlugin.managers.structure.hierarchy.current.structures[0].cell.obj.data.models[0];
    assertCoordsNear(loadedModel, [[1.0, 2.0, 3.0], [2.5, 2.0, 3.0], [3.1, 3.4, 3.0]], 'uppercase PDB coordinates');
});

test('setAppearance({ showPanels: true }) while createPlugin is pending applies layout.updateProps on resolve', async t => {
    const creation = deferred();
    const started = deferred();
    const seenArgs = [];
    const f = fixture(t, {
        createPlugin: async showPanels => {
            seenArgs.push(showPanels);
            started.resolve();
            return creation.promise;
        },
    });

    const initial = f.start();
    await started.promise;
    assert.deepEqual(seenArgs, [false]);

    f.viewer.setAppearance({ showPanels: true });
    const plugin = f.makePlugin();
    plugin.layout.state = { showControls: false };
    creation.resolve(plugin);
    await initial;
    await f.viewer.idle();

    assert.deepEqual(plugin.layoutUpdates, [{ showControls: true }]);

    f.viewer.setAppearance({ showPanels: false });
    assert.deepEqual(plugin.layoutUpdates, [
        { showControls: true },
        { showControls: false },
    ]);
});

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function findPythonWithMdaTests() {
    const venvPy = process.platform === 'win32'
        ? join(repoRoot, '.venv', 'Scripts', 'python.exe')
        : join(repoRoot, '.venv', 'bin', 'python');
    for (const cmd of [venvPy, 'python3', 'python']) {
        if (cmd === venvPy && !existsSync(cmd)) continue;
        try {
            execFileSync(cmd, ['-c', 'import MDAnalysisTests.datafiles'], { stdio: 'ignore' });
            return cmd;
        } catch {
            // Try next candidate.
        }
    }
    return null;
}

function buildXtcWithBox(coordsNm, boxNm) {
    const raw = buildXtc(coordsNm);
    const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    for (let i = 0; i < 9; i++) dv.setFloat32(16 + i * 4, boxNm[i], false);
    return raw;
}

function splitFirstTwoXtcFrames(buf) {
    const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
    const frameLenAt = off => {
        const magic = dv.getInt32(off, false);
        const natoms = dv.getInt32(off + 4, false);
        if (natoms <= 9) return 56 + natoms * 12;
        const hdrBytes = magic === 2023 ? 96 : 92;
        const bytecnt = magic === 2023 ? Number(dv.getBigUint64(off + 88, false)) : dv.getUint32(off + 88, false);
        return hdrBytes + ((bytecnt + 3) & ~3);
    };
    const len0 = frameLenAt(0);
    const len1 = frameLenAt(len0);
    return [buf.subarray(0, len0), buf.subarray(len0, len0 + len1)];
}

test('loadTrajectoryStructure creates ModelUnitcell3D and updates triclinic ModelSymmetry & Model.getCenter across F0->F1', async t => {
    const RAD_TO_DEG = 180 / Math.PI;
    const assertTriclinicCell = (cell, expectedLen, label) => {
        assert.ok(cell, `${label}: cell exists`);
        for (let i = 0; i < 3; i++) {
            assert.ok(Math.abs(cell.size[i] - expectedLen) < 1e-2, `${label}: axis ${i} (${cell.size[i]} vs ${expectedLen})`);
        }
        assert.ok(Math.abs(cell.anglesInRadians[0] * RAD_TO_DEG - 60) < 1e-2, `${label}: alpha`);
        assert.ok(Math.abs(cell.anglesInRadians[1] * RAD_TO_DEG - 60) < 1e-2, `${label}: beta`);
        assert.ok(Math.abs(cell.anglesInRadians[2] * RAD_TO_DEG - 90) < 1e-2, `${label}: gamma`);
    };

    // 1. Always-on synthetic PSF + triclinic XTC test (verifies unitcell, symmetry update, center update, and preserved IndexPairBonds).
    {
        const plugin = new PluginContext(DefaultPluginSpec());
        await plugin.init();
        t.after(() => plugin.dispose());

        const f0Xtc = buildXtcWithBox(
            [[0.1, 0.2, 0.3], [0.2, 0.2, 0.3], [0.3, 0.3, 0.3]],
            [8.0017004, 0, 0, 0, 8.0017004, 0, 4.0008502, 4.0008502, 5.6580563],
        );
        const f1Xtc = buildXtcWithBox(
            [[10.1, 20.2, 30.3], [10.2, 20.2, 30.3], [10.3, 20.3, 30.3]],
            [8.0130081, 0, 0, 0, 8.0130081, 0, 4.0065041, 4.0065041, 5.6660519],
        );
        const frames = [f0Xtc, f1Xtc];

        const coordSource = {
            kind: 'coordinates',
            model: { data: new TextEncoder().encode(THREE_ATOM_PSF), format: 'psf', binary: false },
            frame_count: 2,
            atom_count: 3,
            frames_data: new Uint8Array(),
            frames_url: null,
        };
        const backend = new CoordinateBackend({
            plugin,
            source: coordSource,
            fetchFrame: async idx => decodeCoordinates({ encoding: 'xtc', atom_count: 3 }, frames[idx]),
            onReady() {},
            onError(err) { throw err; },
        });
        t.after(() => backend.dispose());
        backend.demand(0);

        const loaded = await loadTrajectoryStructure(
            plugin,
            { kind: 'data', data: THREE_ATOM_PSF, format: 'psf', binary: false },
            () => 0,
            backend,
            { skipDefaultPreset: true },
        );
        assert.ok(loaded, 'synthetic PSF+XTC loaded');

        const unitcellCells = () => [...plugin.state.data.cells.values()].filter(
            c => c.transform.transformer === StateTransforms.Representation.ModelUnitcell3D,
        );
        const uc0 = unitcellCells();
        assert.equal(uc0.length, 1, 'ModelUnitcell3D node created');
        assert.equal(uc0[0].state.isHidden, true, 'ModelUnitcell3D starts hidden and toggleable');
        assert.equal(uc0[0].status, 'ok');

        const currentModel = () => plugin.managers.structure.hierarchy.current.structures[0].cell.obj.data.models[0];
        const model0 = currentModel();
        assertTriclinicCell(ModelSymmetry.Provider.get(model0)?.spacegroup.cell, 80.017, 'synthetic F0');
        const center0 = [...Model.getCenter(model0)];
        assert.ok(Math.abs(center0[0] - 2.0) < 1e-3 && Math.abs(center0[1] - 2.5) < 1e-3 && Math.abs(center0[2] - 3.0) < 1e-3);

        // Advance to frame 1.
        backend.demand(1);
        await new Promise(resolve => setTimeout(resolve, 10));
        const commit1 = backend.prepare(1);
        assert.ok(commit1, 'frame 1 ready to commit');
        assert.equal(await commit1(), true);

        const model1 = currentModel();
        assertTriclinicCell(ModelSymmetry.Provider.get(model1)?.spacegroup.cell, 80.1301, 'synthetic F1');
        assertTriclinicCell(unitcellCells()[0].obj.data.sourceData.cell, 80.1301, 'synthetic ModelUnitcell3D F1');
        const center1 = [...Model.getCenter(model1)];
        assert.ok(Math.abs(center1[0] - center0[0]) > 50, `Model.getCenter must update across F0->F1 (${center0} -> ${center1})`);
        assert.ok(Math.abs(center1[0] - 102.0) < 1e-2 && Math.abs(center1[1] - 202.5) < 1e-2 && Math.abs(center1[2] - 303.0) < 1e-2);
    }

    // 2. Real GRO+XTC (MDAnalysisTests.datafiles) when available.
    const py = findPythonWithMdaTests();
    if (!py) return;
    const [groPath, xtcPath] = execFileSync(
        py,
        ['-c', 'from MDAnalysisTests import datafiles as df; print(df.GRO); print(df.XTC)'],
        { encoding: 'utf8' },
    ).trim().split(/\r?\n/);

    const groText = readFileSync(groPath, 'utf8');
    const xtcBuf = readFileSync(xtcPath);
    const [rawF0, rawF1] = splitFirstTwoXtcFrames(new Uint8Array(xtcBuf.buffer, xtcBuf.byteOffset, xtcBuf.byteLength));
    const natoms = new DataView(rawF0.buffer, rawF0.byteOffset, rawF0.byteLength).getInt32(4, false);
    const realFrames = [rawF0, rawF1];

    const plugin = new PluginContext(DefaultPluginSpec());
    await plugin.init();
    t.after(() => plugin.dispose());

    const coordSource = {
        kind: 'coordinates',
        model: { data: new TextEncoder().encode(groText), format: 'gro', binary: false },
        frame_count: 2,
        atom_count: natoms,
        frames_data: new Uint8Array(),
        frames_url: null,
    };
    const backend = new CoordinateBackend({
        plugin,
        source: coordSource,
        fetchFrame: async idx => decodeCoordinates({ encoding: 'xtc', atom_count: natoms }, realFrames[idx]),
        onReady() {},
        onError(err) { throw err; },
    });
    t.after(() => backend.dispose());
    backend.demand(0);

    const loaded = await loadTrajectoryStructure(
        plugin,
        { kind: 'data', data: groText, format: 'gro', binary: false },
        () => 0,
        backend,
        { skipDefaultPreset: true },
    );
    assert.ok(loaded, 'real GRO+XTC loaded');

    const unitcellCells = () => [...plugin.state.data.cells.values()].filter(
        c => c.transform.transformer === StateTransforms.Representation.ModelUnitcell3D,
    );
    assert.equal(unitcellCells().length, 1, 'GRO+XTC creates ModelUnitcell3D');

    const currentModel = () => plugin.managers.structure.hierarchy.current.structures[0].cell.obj.data.models[0];
    const model0 = currentModel();
    assertTriclinicCell(ModelSymmetry.Provider.get(model0)?.spacegroup.cell, 80.017, 'GRO+XTC F0');
    const center0 = [...Model.getCenter(model0)];

    backend.demand(1);
    for (let i = 0; i < 50 && !backend.frameAt(1); i++) {
        await new Promise(resolve => setTimeout(resolve, 10));
    }
    const commit1 = backend.prepare(1);
    assert.ok(commit1, 'GRO+XTC frame 1 ready');
    assert.equal(await commit1(), true);

    const model1 = currentModel();
    assertTriclinicCell(ModelSymmetry.Provider.get(model1)?.spacegroup.cell, 80.1301, 'GRO+XTC F1');
    assertTriclinicCell(unitcellCells()[0].obj.data.sourceData.cell, 80.1301, 'GRO+XTC ModelUnitcell3D F1');
    const center1 = [...Model.getCenter(model1)];
    const centerShift = Math.hypot(center1[0] - center0[0], center1[1] - center0[1], center1[2] - center0[2]);
    assert.ok(centerShift > 1e-4, `GRO+XTC Model.getCenter updates F0->F1 (shift=${centerShift})`);
    assert.ok(parseXtcCell(rawF0) && cellFromParams(parseXtcCell(rawF1)));
});
