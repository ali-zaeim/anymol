import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import {
    CoordinateFrames,
    CoordinateProvider,
    SequentialPlayback,
} from '../js/playback/trajectory.ts';

const { Coordinates } = createRequire(import.meta.url)('molstar/lib/commonjs/mol-model/structure/coordinates/coordinates.js');

const flush = async () => {
    for (let i = 0; i < 4; i++) await Promise.resolve();
};

function fixture(frameCount = 100) {
    const sent = [];
    const ready = [];
    const errors = [];
    const provider = new CoordinateProvider({
        atomCount: 3,
        frameCount,
        request(frame, signal) {
            return new Promise((resolve, reject) => {
                sent.push({ frame, signal, resolve, reject });
            });
        },
        onReady: f => ready.push(f),
        onError: (...e) => errors.push(e),
    });
    async function reply(req, { error, coordinates = new Float32Array(9), decode } = {}) {
        if (error) req.reject(new Error(error));
        else req.resolve(decode ?? (() => coordinates));
        await flush();
    }
    return { provider, sent, ready, errors, reply };
}

test('prefetch loads only the next frame and drops shown frames once committed', async () => {
    const { provider, sent, ready, reply } = fixture();
    provider.demand(0);
    provider.prefetch(false, false);
    await flush();
    assert.equal(sent.length, 1);

    provider.prefetch(true, false);
    await flush();
    assert.deepEqual(sent.map(r => r.frame), [0, 1]);

    await reply(sent[1]);
    assert.equal(ready.length, 0, 'prefetch must not change the displayed frame');
    assert.equal(sent.length, 2, 'a prefetch reply must not trigger further lookahead');

    await reply(sent[0]);
    assert.deepEqual(ready, [0]);
    provider.release(0);
    assert.deepEqual([...provider.frames.keys()], [1], 'committed frame is freed immediately');

    for (let index = 1; index <= 4; index++) {
        assert.ok(provider.demand(index));
        await flush();
        assert.equal(sent.at(-1).frame, index + 1);
        provider.release(index);
        assert.equal(provider.frames.size, 0, 'only unconsumed lookahead stays buffered');
        await reply(sent.at(-1));
        assert.deepEqual([...provider.frames.keys()], [index + 1]);
    }
    assert.deepEqual(sent.map(r => r.frame), [0, 1, 2, 3, 4, 5]);

    provider.prefetch(false, false);
    assert.equal(provider.frames.size, 0, 'pausing drops buffered lookahead');
    assert.ok(provider.demand(4, { applied: true }), 'already displayed frame needs no request');
    provider.prefetch(true, false);
    await flush();
    assert.deepEqual(sent.slice(6).map(r => r.frame), [5]);
});

test('rapid seeks prioritize the latest demand while capping pending requests at 2', async () => {
    const { provider, sent, ready, reply } = fixture();
    provider.demand(0);
    provider.prefetch(true, false);
    for (let i = 10; i < 30; i++) provider.demand(i);
    await flush();
    assert.equal(sent.length, 2);
    assert.equal(provider.pending.size, 2);

    await reply(sent[1]);
    assert.equal(sent[2].frame, 29, 'demand must precede new prefetch');
    await reply(sent[0]);
    assert.deepEqual(sent.slice(2).map(r => r.frame), [29, 30]);
    assert.equal(ready.length, 0);

    await reply(sent[2]);
    assert.equal(ready[0], 29);
    assert.ok(provider.pending.size <= 2);
    assert.ok([...provider.pending.values()].filter(r => r.speculative).length <= 1);
});

test('sequential traversal never retains past frames and requests each frame once', async () => {
    const { provider, sent, reply } = fixture(100);
    let answered = 0;
    provider.prefetch(true, false);
    for (let index = 0; index < 100; index++) {
        provider.demand(index);
        await flush();
        while (answered < sent.length) await reply(sent[answered++]);
        assert.ok(provider.get(index), `frame ${index}`);
        provider.release(index);
        assert.deepEqual([...provider.frames.keys()], index < 99 ? [index + 1] : []);
        assert.equal(provider.aheadFrame, index < 99 ? index + 1 : -1);
        assert.equal(provider.pending.size, 0);
    }
    assert.equal(provider.frames.size, 0, 'nothing retained at end of playback');
    assert.equal(sent.length, 100, 'one request per frame during sequential playback');
});

test('pause drops unwanted replies and resume reuses in-flight lookahead', async () => {
    const { provider, sent, reply } = fixture();
    provider.demand(0);
    await flush();
    await reply(sent[0]);
    provider.release(0);
    assert.equal(provider.frames.size, 0);

    provider.prefetch(true, false);
    provider.prefetch(false, false);
    provider.prefetch(true, false);
    await flush();
    assert.equal(sent.length, 2, 'resume reuses the outstanding prefetch');
    assert.equal(provider.pending.size, 1);

    provider.prefetch(false, false);
    await reply(sent[1]);
    assert.equal(provider.get(1), undefined);
    assert.equal(sent.length, 2);

    provider.prefetch(true, false);
    await flush();
    assert.equal(sent.at(-1).frame, 1);
    await reply(sent[2]);
    assert.deepEqual([...provider.frames.keys()], [1]);
});

test('loop lookahead wraps cleanly for short trajectories', async () => {
    for (const count of [1, 2, 3, 4, 5]) {
        const label = `${count} frames`;
        const { provider, sent, reply } = fixture(count);
        provider.demand(count - 1);
        provider.prefetch(true, false);
        await flush();
        assert.equal(sent.length, 1, label);

        provider.prefetch(true, true);
        await flush();
        assert.deepEqual(sent.map(r => r.frame), count > 1 ? [count - 1, 0] : [0], label);
        for (const req of [...sent]) await reply(req);
        assert.equal(provider.pending.size, 0, label);
        if (count > 1) {
            provider.release(0);
            assert.ok(provider.get(0), `lookahead frame 0 preserved for ${label}`);
        }
    }
});

test('dispose aborts in-flight AbortSignals and ignores late settlements', async () => {
    const { provider, sent, reply } = fixture();
    provider.demand(0);
    provider.prefetch(true, false);
    await flush();
    assert.equal(sent.length, 2);
    assert.ok(sent.every(r => !r.signal.aborted));

    provider.dispose();
    assert.ok(sent.every(r => r.signal.aborted), 'dispose aborts all in-flight requests');
    await reply(sent[0]);
    assert.equal(provider.frames.size, 0);
    assert.equal(provider.pending.size, 0);
});

test('errors, malformed frames, speculative failures, and obsolete decodes behave safely', async () => {
    for (const opts of [
        { error: 'reader failed' },
        { coordinates: new Float32Array(18) },
    ]) {
        const { provider, sent, reply, errors } = fixture();
        provider.demand(0);
        await flush();
        await reply(sent[0], opts);
        assert.equal(errors.length, 1);
        assert.equal(errors[0][2], true);
        assert.equal(provider.pending.size, 0);
        provider.demand(0);
        await flush();
        assert.equal(sent.length, 1, 'failed frame is not retried automatically');
        provider.demand(0, { retry: true });
        await flush();
        assert.equal(sent.length, 2, 'explicit retry re-requests failed frame');
    }

    // Speculative failure does not fail demand and retries when demanded.
    const spec = fixture();
    spec.provider.demand(0);
    spec.provider.prefetch(true, false);
    await flush();
    await spec.reply(spec.sent[1], { error: 'prefetch failed' });
    assert.equal(spec.errors[0][2], false);
    spec.provider.demand(1);
    await flush();
    assert.equal(spec.sent.at(-1).frame, 1);

    // Obsolete replies are discarded before invoking their deferred decode closure.
    const obsolete = fixture();
    obsolete.provider.demand(0);
    await flush();
    obsolete.provider.demand(10);
    await flush();
    await obsolete.reply(obsolete.sent[0], {
        decode: () => { throw new Error('must not decode obsolete frame'); },
    });
    assert.equal(obsolete.errors.length, 0);
});

for (const ordering of [undefined, Int32Array.from([2, 0, 1])]) {
    test(`planar frames survive Mol* reordering, revisits, and buffer reuse (${!!ordering})`, () => {
        const input = [10, 20, 30, 11, 21, 31, 12, 22, 32];
        const buffers = [0, 1].map(index => Float32Array.from(input, x => x + index * 100));
        const originals = buffers.map(b => b.slice());
        const pool = new CoordinateFrames(3, ordering);
        const expected = ordering ? [30, 10, 20] : [10, 20, 30];
        let previous;
        for (const index of [0, 1, 0, 1, 0]) {
            const previousValues = previous?.x.slice();
            const frame = pool.get(index, buffers[index]);
            if (previous) assert.deepEqual(previous.x, previousValues, 'active frame was overwritten');
            const conformation = Coordinates.getAtomicConformation(frame, {}, ordering);
            assert.deepEqual([...conformation.x], expected.map(x => x + index * 100));
            assert.equal(conformation.x, frame.x, 'Mol* should not allocate reordered arrays');
            pool.activate(frame);
            previous = frame;
        }
        buffers.forEach((b, i) => assert.deepEqual(b, originals[i]));
        assert.ok(pool.banks.length <= 2);
        const revisited = pool.get(31, originals[0]);
        assert.deepEqual([...revisited.x], expected);
        assert.equal(revisited.time.value, 31, 'frames sharing coordinates keep their own frame times');
    });
}

test('completion-aware scheduling avoids interval quantization and catch-up bursts; Max adds no pacing', () => {
    let now = 0;
    let task = null;
    const frames = [];
    const clock = new SequentialPlayback({
        now: () => now,
        setTimer: (fn, delay) => { task = { fn, at: now + delay }; return 1; },
        clearTimer: () => { task = null; },
        advance: () => frames.push(now),
    });
    clock.requested();
    now = 130; // Rendering took longer than the 100 ms interval.
    clock.schedule(100);
    assert.equal(task.at, 130);
    task.fn();
    clock.requested();
    now = 155;
    clock.schedule(100);
    assert.equal(task.at, 230);
    clock.pause();
    assert.equal(task, null);
    now = 1000;
    clock.schedule(100);
    assert.equal(task.at, 1100);
    clock.pause();
    for (const completedAt of [1020, 1150]) {
        clock.requested();
        assert.equal(task, null, 'no advancement while the frame is pending');
        now = completedAt;
        clock.schedule(0);
        assert.equal(task.at, completedAt, 'Max adds no pacing after rendering');
        const advance = task.fn;
        task = null;
        advance();
    }
    assert.deepEqual(frames, [130, 1020, 1150]);
});
