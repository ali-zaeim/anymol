import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
    cellFromParams,
    decodeCoordinates,
    decodeXtcFrame,
    getCoordinatesCell,
    parseCellHeader,
    parseXtcCell,
} from '../js/codec.ts';
import { TrajectoryPlayback } from '../js/playback/playback.ts';
import { CoordinateFrames } from '../js/playback/trajectory.ts';
import { deferred } from './helpers.mjs';

const ATOMS = 2;
const FRAMES = 4;
const SIZE = 3 * ATOMS;
const coordinates = Float32Array.from({ length: FRAMES * SIZE }, (_, i) => Math.floor(i / SIZE));

async function until(condition, message) {
    const deadline = Date.now() + 2000;
    while (!condition()) {
        if (Date.now() > deadline) throw new Error(`Timed out: ${message}`);
        await new Promise(resolve => setTimeout(resolve, 1));
    }
}

function fixture({
    preload = false,
    native = false,
    framesUrl = null,
    frameCount = FRAMES,
    frame = 0,
    intervalMs = 1000 / 30,
    loop = false,
    showControls = true,
} = {}) {
    const source = native ? { kind: 'native' } : {
        kind: 'coordinates',
        model: { data: new Uint8Array([1]), format: 'pdb', binary: false },
        frame_count: frameCount,
        atom_count: ATOMS,
        frames_data: preload ? new Uint8Array(coordinates.slice(0, frameCount * SIZE).buffer) : new Uint8Array(),
        frames_url: preload ? null : framesUrl,
    };

    const state = {
        frame,
        displayedFrame: -1,
        playing: false,
        intervalMs,
        loop,
        nativeFrameCount: 0,
    };

    const f = {
        source,
        state,
        autoReply: true,
        sent: [],
        displayed: [],
        applied: [],
        controls: [],
        errors: [],
        immediateSaves: [],
        fetchFrame(frameIdx, signal) {
            return new Promise((resolve, reject) => {
                const req = { frame: frameIdx, signal, resolve, reject };
                f.sent.push(req);
                if (f.autoReply) {
                    setImmediate(() => {
                        if (!signal.aborted) {
                            resolve(coordinates.slice(frameIdx * SIZE, (frameIdx + 1) * SIZE));
                        }
                    });
                }
            });
        },
        respond(req, { error, data } = {}) {
            if (error) req.reject(new Error(error));
            else req.resolve(data ?? coordinates.slice(req.frame * SIZE, (req.frame + 1) * SIZE));
        },
        setInput(input) {
            if (input.frame !== undefined) state.frame = input.frame;
            if (input.playing !== undefined) state.playing = input.playing;
            if (input.intervalMs !== undefined) state.intervalMs = input.intervalMs;
            if (input.loop !== undefined) state.loop = input.loop;
            f.player.applyInput(input);
        },
    };

    const drawListeners = new Set();
    f.nativeModel = { cell: { transform: { parent: 'trajectory', params: { modelIndex: 0 } } } };
    let editing = false;
    f.plugin = {
        build: () => ({
            to: () => ({
                update: ({ frameIndex, modelIndex }) => ({
                    commit: async () => {
                        assert.ok(editing, 'Frame updates must run inside serialized state edits.');
                        f.applied.push(frameIndex ?? modelIndex);
                        if (modelIndex !== undefined) {
                            f.nativeModel.cell.transform.params.modelIndex = modelIndex;
                        }
                    },
                }),
            }),
        }),
        state: {
            data: {
                cells: new Map([['trajectory', { obj: { data: { frameCount } } }]]),
            },
        },
        canvas3d: {
            didDraw: {
                subscribe(callback) {
                    drawListeners.add(callback);
                    callback();
                    return { unsubscribe: () => drawListeners.delete(callback) };
                },
            },
            requestDraw() {
                setImmediate(() => [...drawListeners].forEach(callback => callback()));
            },
        },
    };
    const edit = async update => {
        editing = true;
        try {
            return await update();
        } finally {
            editing = false;
        }
    };

    f.player = new TrajectoryPlayback({
        edit,
        controls: { update: u => f.controls.push(u), dispose() {} },
        onStateChange(patch, immediate) {
            Object.assign(state, patch);
            if (patch.displayedFrame !== undefined) f.displayed.push(patch.displayedFrame);
            if (immediate) f.immediateSaves.push(state.displayedFrame);
        },
        onError(payload) {
            f.errors.push(payload);
        },
    });
    f.player.applyInput({ frame, intervalMs, loop, showControls });
    return f;
}

async function load(f) {
    if (f.source.kind === 'native') {
        const backend = f.player.native(f.plugin, f.nativeModel);
        f.player.activate('native', backend);
        const target = f.player.clampFrame(f.player.frame);
        if (!backend.shows(target)) {
            await f.player.edit(() => backend.prepare(target)());
        }
        f.player.start();
        await until(() => f.state.displayedFrame === target, 'first native frame');
        return backend;
    }
    const backend = f.player.begin(f.plugin, f.source, f.fetchFrame);
    const frameCoordinates = new CoordinateFrames(ATOMS);
    backend.render = { kind: 'loading', coordinates: frameCoordinates };
    const initial = await backend.initialFrame;
    if (initial?.error) throw initial.error;
    const frameIdx = backend.initialFrameIndex(f.player.clampFrame(f.player.frame));
    backend.commitFrame(frameIdx, backend.frameAt(frameIdx));
    backend.render = {
        kind: 'ready',
        coordinates: frameCoordinates,
        coordinateModel: { ref: 'coordinates' },
        highlights: { update() {}, dispose() {} },
    };
    f.player.activate('coordinates', backend);
    f.player.start();
    await until(() => f.state.displayedFrame === frameIdx, 'first coordinate frame');
    return backend;
}

test('a streamed seek keeps the current frame until the requested one is drawn', async () => {
    const f = fixture();
    await load(f);
    f.autoReply = false;
    f.setInput({ frame: 2 });
    await until(() => f.sent.at(-1)?.frame === 2, 'seek request sent');
    assert.equal(f.state.displayedFrame, 0, 'the previous frame stays displayed until drawn');
    f.respond(f.sent.at(-1));
    await until(() => f.state.displayedFrame === 2, 'seek drawn');
    assert.deepEqual(f.applied, [2]);
    assert.equal(f.immediateSaves.at(-1), 2, 'the drawn seek frame is flushed immediately');
    assert.equal(f.controls.at(-1).displayedFrame, 2);
    f.player.dispose();
});

for (const mode of ['preloaded', 'streamed', 'native']) {
    test(`Max playback draws every ${mode} frame and stops at the end`, async () => {
        const f = fixture({ preload: mode === 'preloaded', native: mode === 'native', intervalMs: 0 });
        await load(f);
        assert.equal(f.controls.at(-1).visible, true);
        f.setInput({ playing: true });
        await until(() => !f.state.playing, 'playback to the last frame');
        assert.deepEqual(f.displayed, [0, 1, 2, 3]);
        assert.deepEqual(f.applied, [1, 2, 3]);
        assert.equal(f.state.frame, 3);
        assert.equal(f.immediateSaves.at(-1), 3, 'final frame is flushed immediately');
        if (mode === 'streamed') {
            assert.deepEqual(f.sent.map(r => r.frame), [0, 1, 2, 3]);
            assert.equal(f.player.backend.provider.frames.size, 0, 'no streamed buffers retained after playback');
        } else {
            assert.deepEqual(f.sent, [], `${mode} playback never invokes fetchFrame`);
        }
        if (mode === 'native') assert.equal(f.state.nativeFrameCount, FRAMES);
        f.player.dispose();
    });
}

test('looping playback wraps from the last frame to the first', async () => {
    const f = fixture({ loop: true, intervalMs: 5 });
    await load(f);
    f.setInput({ frame: 2 });
    await until(() => f.state.displayedFrame === 2, 'seek');
    f.setInput({ playing: true });
    await until(() => f.displayed.length >= 5, 'wrapped playback');
    f.setInput({ playing: false });
    assert.deepEqual(f.displayed.slice(0, 5), [0, 2, 3, 0, 1]);
    f.player.dispose();
});

test('controls seek, pause, step, toggle visibility, and wrap only when looping', async () => {
    const f = fixture({ preload: true });
    f.player.syncControls();
    assert.equal(f.controls.at(-1).ready, false, 'controls wait for a loaded trajectory');
    await load(f);
    assert.equal(f.controls.at(-1).ready, true);
    assert.equal(f.controls.at(-1).visible, true);
    assert.equal(f.controls.at(-1).frameCount, FRAMES);
    assert.equal(f.controls.at(-1).displayedFrame, 0);
    assert.equal(f.controls.at(-1).intervalMs, 1000 / 30);

    f.player.applyInput({ showControls: false });
    assert.equal(f.controls.at(-1).visible, false);
    f.player.applyInput({ showControls: true });
    assert.equal(f.controls.at(-1).visible, true);

    f.player.actions.step(-1);
    assert.equal(f.state.frame, 0, 'stepping back from the first frame stays there');
    f.player.actions.play();
    assert.equal(f.state.playing, true);
    f.player.actions.seek(2);
    assert.equal(f.state.playing, false, 'seeking pauses playback');
    assert.equal(f.state.frame, 2);
    f.player.actions.step(5);
    assert.equal(f.state.frame, 3);
    f.player.actions.play();
    assert.equal(f.state.frame, 0, 'playing from the last frame restarts');
    assert.equal(f.state.playing, true);
    f.player.actions.play();
    assert.equal(f.state.playing, false);
    f.player.actions.seek(3);
    f.player.actions.loop();
    f.player.actions.step(1);
    assert.equal(f.state.frame, 0, 'looping wraps forward');
    f.player.actions.step(-1);
    assert.equal(f.state.frame, 3, 'looping wraps backward');
    f.player.actions.speed(50);
    assert.equal(f.controls.at(-1).intervalMs, 50);
    f.player.dispose();
});

test('reset during an outstanding request ignores the late reply', async () => {
    const f = fixture();
    f.autoReply = false;
    const first = f.player.begin(f.plugin, f.source, f.fetchFrame);
    await until(() => f.sent.length === 1, 'initial request sent');
    await f.player.reset();
    assert.equal(f.player.backend, null);
    assert.equal(first.disposed, true);
    assert.equal(await first.initialFrame, undefined, 'waiting load is released');

    const second = f.player.begin(f.plugin, f.source, f.fetchFrame);
    await until(() => f.sent.length === 2, 'second request sent');
    f.respond(f.sent[0]);
    assert.equal(second.provider.frames.size, 0, 'late reply for first backend is ignored');
    f.respond(f.sent[1]);
    await second.initialFrame;
    assert.equal(second.provider.frames.size, 1);
    f.player.dispose();
});

test('failed frame requests and failed frame commits stop playback and report errors', async () => {
    const f = fixture();
    await load(f);
    f.autoReply = false;
    f.setInput({ playing: true });
    await until(() => f.state.frame === 1 && f.sent.some(r => r.frame === 1), 'advance to uncached frame');
    f.respond(f.sent.find(r => r.frame === 1), { error: 'reader failed' });
    await until(() => f.errors.length === 1, 'frame error reported');
    assert.equal(f.state.playing, false);
    assert.equal(f.state.displayedFrame, 0);
    assert.deepEqual(f.errors[0], { stage: 'trajectory-frame', frame: 1, error: 'reader failed' });
    f.player.dispose();

    const badCommit = fixture({ preload: true });
    await load(badCommit);
    badCommit.plugin.build = () => ({
        to: () => ({
            update: () => ({
                commit: async () => { throw new Error("No suitable parent found for 'coordinates'"); },
            }),
        }),
    });
    badCommit.setInput({ playing: true });
    await until(() => badCommit.errors.length === 1, 'commit error reported');
    assert.equal(badCommit.state.playing, false);
    assert.equal(badCommit.state.displayedFrame, 0);
    assert.equal(badCommit.errors[0].stage, 'trajectory-playback');
    badCommit.player.dispose();
});

test('halt, single-frame settle, native initial frame, and preloaded validation', async () => {
    const f = fixture({ preload: true, intervalMs: 30 });
    const backend = await load(f);
    f.setInput({ playing: true });
    await until(() => f.displayed.length === 2, 'playback started');
    f.player.halt();
    await f.player.idle();
    assert.equal(backend.disposed, true);
    await new Promise(resolve => setTimeout(resolve, 80));
    assert.deepEqual(f.displayed, [0, 1], 'no frame is drawn after halting');
    f.player.dispose();

    assert.throws(() => f.player.begin(f.plugin, {
        kind: 'coordinates',
        model: { data: new Uint8Array([1]), format: 'pdb', binary: false },
        frame_count: 2,
        atom_count: ATOMS,
        frames_data: new Uint8Array(new Float32Array(SIZE).buffer),
    }), /Invalid preloaded/);

    const single = fixture({ preload: true, frameCount: 1 });
    await load(single);
    assert.equal(single.controls.at(-1).visible, false, '1-frame trajectory hides playback bar');
    single.setInput({ playing: true });
    await until(() => !single.state.playing, 'single-frame play settles immediately');
    single.player.dispose();

    const nativeInitial = fixture({ native: true, frame: 2, intervalMs: 0 });
    await load(nativeInitial);
    assert.equal(nativeInitial.nativeModel.cell.transform.params.modelIndex, 2);
    nativeInitial.setInput({ frame: 3 });
    await until(() => nativeInitial.state.displayedFrame === 3, 'seek to final frame');
    nativeInitial.displayed.length = 0;
    nativeInitial.setInput({ playing: true });
    await until(() => !nativeInitial.state.playing, 'play from final frame rewinds and finishes');
    assert.deepEqual(nativeInitial.displayed, [0, 1, 2, 3]);
    nativeInitial.player.dispose();
});

test('loopback HTTP streams float32 and uint16 frames, falls back on network failure, and aborts siblings', async t => {
    const realFetch = globalThis.fetch;
    t.after(() => { globalThis.fetch = realFetch; });
    const fetched = [];
    const abortedUrls = [];

    globalThis.fetch = async (url, init) => {
        fetched.push(url);
        const frame = Number(url.split('/').at(-1));
        if (url.startsWith('http://unreachable/')) throw new TypeError('Failed to fetch');
        if (url.startsWith('http://foreign/')) return new Response('not anymol', { status: 200 });
        if (url.startsWith('http://broken/') && frame === 1) {
            return new Response('corrupt frame', { status: 500, headers: { 'x-anymol-error': '1' } });
        }
        if (url.startsWith('http://bad-uint16/')) {
            return new Response(new Uint8Array(16), {
                status: 200,
                headers: {
                    'x-anymol-frame': '1',
                    'x-anymol-encoding': 'uint16',
                    'x-anymol-origin': '0,0,0',
                    'x-anymol-scale': '0',
                },
            });
        }
        if (url.startsWith('http://sibling/')) {
            if (frame === 1) {
                return new Promise((_resolve, reject) => {
                    init.signal.addEventListener('abort', () => {
                        abortedUrls.push(url);
                        reject(new DOMException('Aborted', 'AbortError'));
                    });
                });
            }
            if (frame === 2) throw new TypeError('connection refused');
        }
        if (url.startsWith('http://compact/')) {
            const steps = Uint16Array.from({ length: SIZE }, () => frame * 100);
            return new Response(steps.buffer, {
                status: 200,
                headers: {
                    'x-anymol-frame': '1',
                    'x-anymol-encoding': 'uint16',
                    'x-anymol-origin': '0,0,0',
                    'x-anymol-scale': '0.01',
                },
            });
        }
        const slice = coordinates.slice(frame * SIZE, (frame + 1) * SIZE);
        return new Response(slice.buffer, { status: 200, headers: { 'x-anymol-frame': '1' } });
    };

    const compact = fixture({ framesUrl: 'http://compact/token/frames', frameCount: 2, intervalMs: 0 });
    await load(compact);
    compact.player.setFrameCount(FRAMES);
    compact.setInput({ playing: true });
    await until(() => !compact.state.playing, 'compact uint16 HTTP playback');
    assert.deepEqual(compact.displayed, [0, 1, 2, 3]);
    assert.deepEqual(compact.sent, []);
    compact.player.dispose();
    fetched.length = 0;

    const direct = fixture({ framesUrl: 'http://kernel/token/frames', intervalMs: 0 });
    await load(direct);
    direct.setInput({ playing: true });
    await until(() => !direct.state.playing, 'HTTP playback');
    assert.deepEqual(direct.displayed, [0, 1, 2, 3]);
    assert.deepEqual(direct.sent, []);
    assert.deepEqual(fetched, [0, 1, 2, 3].map(i => `http://kernel/token/frames/${i}`));
    direct.player.dispose();

    for (const host of ['unreachable', 'foreign']) {
        const fallback = fixture({ framesUrl: `http://${host}/token/frames`, intervalMs: 0 });
        await load(fallback);
        fallback.setInput({ playing: true });
        await until(() => !fallback.state.playing, `${host} fallback playback`);
        assert.deepEqual(fallback.displayed, [0, 1, 2, 3]);
        assert.deepEqual(fallback.sent.map(r => r.frame), [0, 1, 2, 3]);
        fallback.player.dispose();
    }

    const broken = fixture({ framesUrl: 'http://broken/token/frames', intervalMs: 0 });
    await load(broken);
    broken.setInput({ playing: true });
    await until(() => !broken.state.playing, 'HTTP error stops playback');
    assert.deepEqual(broken.sent, [], 'reader errors must not retry over fallback transport');
    assert.equal(broken.errors[0]?.error, 'corrupt frame');
    broken.player.dispose();

    const bad = fixture({ framesUrl: 'http://bad-uint16/token/frames' });
    const badBackend = bad.player.begin(bad.plugin, bad.source, bad.fetchFrame);
    const initRes = await badBackend.initialFrame;
    assert.match(initRes?.error?.message ?? '', /Invalid quantized/);
    bad.player.dispose();

    const sibling = fixture({ framesUrl: 'http://sibling/token/frames', intervalMs: 0 });
    await load(sibling);
    sibling.player.backend.demand(1, false);
    sibling.player.backend.prefetch(true, false);
    await until(() => abortedUrls.length === 1, 'sibling HTTP fetch aborted on fallback');
    sibling.player.dispose();
});

test('returning to the displayed frame avoids refetching unless another commit is in flight', async () => {
    const f = fixture();
    await load(f);
    assert.equal(f.sent.length, 1);
    f.autoReply = false;
    f.player.applyInput({ frame: 2 });
    await until(() => f.sent.length === 2, 'seek to frame 2');
    f.player.applyInput({ frame: 0 });
    await new Promise(r => setTimeout(r, 10));
    assert.deepEqual(f.sent.map(r => r.frame), [0, 2], 'already displayed frame 0 is not re-requested');
    f.respond(f.sent[1]);

    const commit1 = deferred();
    const started1 = deferred();
    const originalBuild = f.plugin.build;
    f.plugin.build = () => ({
        to: () => ({
            update: ({ frameIndex }) => ({
                commit: async () => {
                    f.applied.push(frameIndex);
                    if (frameIndex === 1) {
                        started1.resolve();
                        await commit1.promise;
                    }
                },
            }),
        }),
    });
    f.autoReply = true;
    f.player.applyInput({ frame: 1 });
    await started1.promise;
    f.player.applyInput({ frame: 0 });
    await until(() => f.sent.at(-1)?.frame === 0, 'frame 0 fetched because frame 1 is mid-commit');
    f.plugin.build = originalBuild;
    commit1.resolve();
    await until(() => f.applied.at(-1) === 0 && f.state.displayedFrame === 0, 'frame 0 restored');
    f.player.dispose();
});

function buildUncompressedXtcFrame(coordsAngstrom, magic = 1995) {
    const n = coordsAngstrom.length;
    const bytes = new Uint8Array(56 + n * 12);
    const dv = new DataView(bytes.buffer);
    dv.setInt32(0, magic, false);
    dv.setInt32(4, n, false);
    dv.setInt32(52, n, false);
    let pos = 56;
    for (let i = 0; i < n; i++) {
        dv.setFloat32(pos, coordsAngstrom[i][0] / 10, false);
        dv.setFloat32(pos + 4, coordsAngstrom[i][1] / 10, false);
        dv.setFloat32(pos + 8, coordsAngstrom[i][2] / 10, false);
        pos += 12;
    }
    return bytes;
}

function buildCompressedXtcFrame12(magic = 1995, baseX = 100, baseY = 200, baseZ = 300) {
    // 12 atoms with deltas in [0..3]^3 => sizeX=sizeY=sizeZ=4 => bitsize=7, 1 flag bit=0 => 1 byte/atom.
    const natoms = 12;
    const headerBytes = magic === 2023 ? 96 : 92;
    const bytecnt = natoms;
    const bytes = new Uint8Array(headerBytes + bytecnt);
    const dv = new DataView(bytes.buffer);
    dv.setInt32(0, magic, false);
    dv.setInt32(4, natoms, false);
    dv.setInt32(52, natoms, false);
    dv.setFloat32(56, 1000, false); // precision=1000 => scale = 0.01 Angstrom
    dv.setInt32(60, baseX, false);
    dv.setInt32(64, baseY, false);
    dv.setInt32(68, baseZ, false);
    dv.setInt32(72, baseX + 3, false);
    dv.setInt32(76, baseY + 3, false);
    dv.setInt32(80, baseZ + 3, false);
    dv.setInt32(84, 9, false); // smallidx = XTC_FIRST_IDX
    if (magic === 2023) dv.setBigUint64(88, BigInt(bytecnt), false);
    else dv.setUint32(88, bytecnt, false);

    const expected = new Float32Array(natoms * 3);
    for (let i = 0; i < natoms; i++) {
        const dx = i % 4;
        const dy = Math.floor(i / 4) % 4;
        const dz = (i * 3) % 4;
        const val = dx * 16 + dy * 4 + dz;
        bytes[headerBytes + i] = val << 1;
        expected[i] = (baseX + dx) * 0.01;
        expected[natoms + i] = (baseY + dy) * 0.01;
        expected[natoms * 2 + i] = (baseZ + dz) * 0.01;
    }
    return { bytes, expected, natoms };
}

test('decodeCoordinates handles encoding: xtc for magic 1995 & 2023, unaligned views, target reuse, and atom mismatch', () => {
    for (const magic of [1995, 2023]) {
        // Compressed (>9 atoms) path.
        const { bytes, expected, natoms } = buildCompressedXtcFrame12(magic);
        const padded = new Uint8Array(3 + bytes.byteLength + 5);
        padded.fill(0xff);
        padded.set(bytes, 3);
        const unaligned = padded.subarray(3, 3 + bytes.byteLength);
        assert.equal(unaligned.byteOffset, 3);

        const target = new Float32Array(natoms * 3);
        const decoded = decodeCoordinates({ encoding: 'xtc', atom_count: natoms }, unaligned, target);
        assert.strictEqual(decoded, target, `magic ${magic}: reuses matching target Float32Array`);
        for (let i = 0; i < expected.length; i++) {
            assert.ok(Math.abs(decoded[i] - expected[i]) < 1e-5, `magic ${magic} idx ${i}`);
        }

        // Uncompressed (<=9 atoms) path with target reuse.
        const smallRaw = buildUncompressedXtcFrame([[1.5, 2.5, 3.5], [-4.0, 5.0, 12.0]], magic);
        const smallTarget = new Float32Array(6);
        const smallDecoded = decodeCoordinates({ encoding: 'xtc', atom_count: 2 }, smallRaw, smallTarget);
        assert.strictEqual(smallDecoded, smallTarget);
        assert.deepEqual([...smallDecoded].map(v => Number(v.toFixed(3))), [1.5, -4, 2.5, 5, 3.5, 12]);

        // Atom-count mismatch throws before mutating target.
        const guardTarget = Float32Array.from({ length: 15 }, () => 42);
        assert.throws(
            () => decodeCoordinates({ encoding: 'xtc', atom_count: 5 }, bytes, guardTarget),
            /atom count mismatch/,
        );
        assert.deepEqual([...guardTarget], Array(15).fill(42));
    }
});

test('fetchServedFrame decodes X-Anymol-Encoding: xtc HTTP responses without comm fallback', async t => {
    const realFetch = globalThis.fetch;
    t.after(() => { globalThis.fetch = realFetch; });

    const frame0 = buildUncompressedXtcFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 1995);
    const frame1 = buildUncompressedXtcFrame([[7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], 2023);
    const xtcFrames = [frame0, frame1];

    globalThis.fetch = async url => {
        const frame = Number(url.split('/').at(-1));
        return new Response(xtcFrames[frame], {
            status: 200,
            headers: {
                'x-anymol-frame': '1',
                'x-anymol-encoding': 'xtc',
            },
        });
    };

    const f = fixture({ framesUrl: 'http://xtc-kernel/token/frames', frameCount: 2, intervalMs: 0 });
    const captured = [];
    const origBuild = f.plugin.build;
    f.plugin.build = () => ({
        to: () => ({
            update: params => {
                if (params.atomicCoordinateFrame) {
                    captured.push({
                        frame: params.frameIndex,
                        x: [...params.atomicCoordinateFrame.x],
                        y: [...params.atomicCoordinateFrame.y],
                        z: [...params.atomicCoordinateFrame.z],
                    });
                }
                return origBuild().to().update(params);
            },
        }),
    });

    await load(f);
    f.setInput({ playing: true });
    await until(() => !f.state.playing, 'XTC HTTP playback');
    assert.deepEqual(f.displayed, [0, 1]);
    assert.deepEqual(f.sent, [], 'XTC HTTP streaming must not fall back to comm');
    assert.equal(captured.length, 1);
    assert.equal(captured[0].frame, 1);
    assert.deepEqual(captured[0].x.map(v => Number(v.toFixed(3))), [7, 10]);
    assert.deepEqual(captured[0].y.map(v => Number(v.toFixed(3))), [8, 11]);
    assert.deepEqual(captured[0].z.map(v => Number(v.toFixed(3))), [9, 12]);
    f.player.dispose();
});

test('decodeXtcFrame rejects mismatched lsize for natoms <= 9 and subnormal precision', () => {
    for (const magic of [1995, 2023]) {
        const small = buildUncompressedXtcFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], magic);
        const badLsize = new Uint8Array(small);
        new DataView(badLsize.buffer).setInt32(52, 99, false);
        assert.throws(
            () => decodeXtcFrame(badLsize, undefined, 2),
            /Mismatched XTC uncompressed atom count/,
        );

        const { bytes: compressed, natoms } = buildCompressedXtcFrame12(magic);
        const badPrec = new Uint8Array(compressed);
        new DataView(badPrec.buffer).setFloat32(56, 1.4e-45, false);
        assert.throws(
            () => decodeXtcFrame(badPrec, undefined, natoms),
            /Invalid XTC precision/,
        );
    }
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

test('parseXtcCell extracts triclinic boxes on real GRO+XTC and synthetic XTC frames', () => {
    // Synthetic triclinic XTC (magic 1995 & 2023) and zero-box rejection.
    const boxNm0 = [8.0017004, 0, 0, 0, 8.0017004, 0, 4.0008502, 4.0008502, 5.6580563];
    for (const magic of [1995, 2023]) {
        const raw = buildUncompressedXtcFrame([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], magic);
        assert.equal(parseXtcCell(raw), undefined, `magic ${magic}: zero box yields undefined`);
        const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
        for (let i = 0; i < 9; i++) dv.setFloat32(16 + i * 4, boxNm0[i], false);
        const parsed = parseXtcCell(raw);
        assert.ok(parsed, `magic ${magic}: valid triclinic box parsed`);
        for (let i = 0; i < 3; i++) assert.ok(Math.abs(parsed[i] - 80.017) < 1e-3);
        assert.ok(Math.abs(parsed[3] - 60) < 1e-3);
        assert.ok(Math.abs(parsed[4] - 60) < 1e-3);
        assert.ok(Math.abs(parsed[5] - 90) < 1e-3);
    }

    // Real GROMACS GRO+XTC datafile (MDAnalysisTests.datafiles.XTC).
    const py = findPythonWithMdaTests();
    if (!py) return;
    const xtcPath = execFileSync(py, ['-c', 'from MDAnalysisTests import datafiles as df; print(df.XTC)'], {
        encoding: 'utf8',
    }).trim();
    const xtcBytes = readFileSync(xtcPath);
    const [f0, f1] = splitFirstTwoXtcFrames(new Uint8Array(xtcBytes.buffer, xtcBytes.byteOffset, xtcBytes.byteLength));
    const cell0 = parseXtcCell(f0);
    const cell1 = parseXtcCell(f1);
    assert.ok(cell0 && cell1, 'real GRO+XTC frames 0 and 1 parse valid cells');
    for (let i = 0; i < 3; i++) {
        assert.ok(Math.abs(cell0[i] - 80.017) < 1e-3, `F0 axis ${i}: ${cell0[i]}`);
        assert.ok(Math.abs(cell1[i] - 80.1301) < 1e-3, `F1 axis ${i}: ${cell1[i]}`);
    }
    assert.ok(Math.abs(cell0[3] - 60) < 1e-3 && Math.abs(cell0[4] - 60) < 1e-3 && Math.abs(cell0[5] - 90) < 1e-3);
    assert.ok(Math.abs(cell1[3] - 60) < 1e-3 && Math.abs(cell1[4] - 60) < 1e-3 && Math.abs(cell1[5] - 90) < 1e-3);
});

test('parseCellHeader, CoordinateFrames, and HTTP/comm decoding attach per-frame Cell', async t => {
    assert.deepEqual(parseCellHeader('31.979,35.845,36.197,90,90,90'), [31.979, 35.845, 36.197, 90, 90, 90]);
    assert.deepEqual(parseCellHeader(' 80.017, 80.017, 80.017, 60, 60, 90 '), [80.017, 80.017, 80.017, 60, 60, 90]);
    for (const bad of [null, '', '10,10,10', '0,10,10,90,90,90', '10,10,10,180,90,90', '10,10,10,150,150,150', 'NaN,10,10,90,90,90', '10,,10,90,90,90']) {
        assert.equal(parseCellHeader(bad), undefined, `rejects invalid header ${JSON.stringify(bad)}`);
    }

    const cell0 = cellFromParams([80.017, 80.017, 80.017, 60, 60, 90]);
    const cell1 = cellFromParams([80.1301, 80.1301, 80.1301, 60, 60, 90]);
    assert.ok(cell0 && cell1);

    // CoordinateFrames attaches cell for both identity and reordered double-buffered banks,
    // and clears stale cell when a bank is reused by a frame without cell.
    for (const ordering of [undefined, Int32Array.from([1, 0])]) {
        const frames = new CoordinateFrames(2, ordering);
        const f0 = frames.get(0, new Float32Array([1, 2, 3, 4, 5, 6]), cell0);
        assert.equal(f0.cell, cell0);
        frames.activate(f0);
        const f1 = frames.get(1, new Float32Array([7, 8, 9, 10, 11, 12]), cell1);
        assert.equal(f1.cell, cell1);
        frames.activate(f1);
        const f2NoCell = frames.get(2, new Float32Array([1, 1, 1, 2, 2, 2]));
        assert.equal(f2NoCell.cell, undefined, 'reused bank clears cell when absent');
    }

    // Comm decodeCoordinates attaches content.cell for float32/uint16 and box for xtc.
    const f32WithCell = decodeCoordinates(
        { atom_count: 2, cell: [40, 50, 60, 75, 80, 85] },
        new Float32Array([1, 2, 3, 4, 5, 6]),
    );
    assert.deepEqual(getCoordinatesCell(f32WithCell), [40, 50, 60, 75, 80, 85]);
    const frameAuto = new CoordinateFrames(2).get(0, f32WithCell);
    assert.ok(frameAuto.cell);
    assert.ok(Math.abs(frameAuto.cell.size[0] - 40) < 1e-5);

    // HTTP fetchServedFrame propagates X-Anymol-Cell into atomicCoordinateFrame.cell.
    const realFetch = globalThis.fetch;
    t.after(() => { globalThis.fetch = realFetch; });
    const cellHeaders = ['80.017,80.017,80.017,60,60,90', '80.1301,80.1301,80.1301,60,60,90'];
    globalThis.fetch = async url => {
        const frame = Number(url.split('/').at(-1));
        const slice = coordinates.slice(frame * SIZE, (frame + 1) * SIZE);
        return new Response(slice.buffer, {
            status: 200,
            headers: {
                'x-anymol-frame': '1',
                'x-anymol-cell': cellHeaders[frame],
            },
        });
    };
    const f = fixture({ framesUrl: 'http://cell-kernel/token/frames', frameCount: 2, intervalMs: 0 });
    const capturedCells = [];
    const origBuild = f.plugin.build;
    f.plugin.build = () => ({
        to: () => ({
            update: params => {
                if (params.atomicCoordinateFrame) {
                    capturedCells.push({
                        frame: params.frameIndex,
                        cell: params.atomicCoordinateFrame.cell,
                    });
                }
                return origBuild().to().update(params);
            },
        }),
    });
    await load(f);
    f.setInput({ playing: true });
    await until(() => !f.state.playing, 'cell HTTP playback');
    assert.equal(capturedCells.length, 1);
    assert.equal(capturedCells[0].frame, 1);
    assert.ok(capturedCells[0].cell);
    assert.ok(Math.abs(capturedCells[0].cell.size[0] - 80.1301) < 1e-3);
    assert.ok(Math.abs(capturedCells[0].cell.anglesInRadians[0] * (180 / Math.PI) - 60) < 1e-3);
    f.player.dispose();
});
