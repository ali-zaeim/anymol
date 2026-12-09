// Worker thread executing trajectory indexing and per-frame decoding off the Extension Host thread.
import { parentPort } from 'node:worker_threads';
import { openBinaryTrajectoryStreamer } from './streamers.ts';
import type { EncodedFrame, TrajectoryStreamer } from './streamers.ts';

export type WorkerRequest =
    | {
        readonly type: 'open';
        readonly reqId: number;
        readonly streamId: number;
        readonly filePath: string;
        readonly format: string;
        readonly initialIndexBudgetMs?: number;
    }
    | {
        readonly type: 'read-frame';
        readonly reqId: number;
        readonly streamId: number;
        readonly frameIndex: number;
        readonly compact: boolean;
    }
    | {
        readonly type: 'close';
        readonly reqId: number;
        readonly streamId: number;
    };

export type WorkerMessage =
    | {
        readonly type: 'opened';
        readonly reqId: number;
        readonly streamId: number;
        readonly supported: boolean;
        readonly atomCount?: number;
        readonly frameCount?: number;
    }
    | {
        readonly type: 'progress';
        readonly streamId: number;
        readonly frameCount: number;
        readonly done: boolean;
    }
    | {
        readonly type: 'frame';
        readonly reqId: number;
        readonly encoding: 'float32' | 'uint16';
        readonly buffer: ArrayBuffer;
        readonly origin?: [number, number, number];
        readonly scale?: number;
    }
    | {
        readonly type: 'closed';
        readonly reqId: number;
    }
    | {
        readonly type: 'error';
        readonly reqId: number;
        readonly message: string;
        readonly rangeError?: boolean;
    };

function transferableBuffer(view: Float32Array | Uint16Array): ArrayBuffer {
    const buf = view.buffer as ArrayBuffer;
    if (view.byteOffset === 0 && view.byteLength === buf.byteLength) {
        return buf;
    }
    return buf.slice(view.byteOffset, view.byteOffset + view.byteLength);
}

const port = parentPort;
if (port) {
    const streams = new Map<number, TrajectoryStreamer>();

    port.on('message', (msg: WorkerRequest) => {
        if (!msg || typeof msg !== 'object') return;

        if (msg.type === 'open') {
            const { reqId, streamId, filePath, format, initialIndexBudgetMs } = msg;
            let sentDone = false;
            let streamerReady = false;
            let pendingProgress: { frameCount: number; done: boolean } | null = null;
            void openBinaryTrajectoryStreamer(filePath, format, {
                initialIndexBudgetMs,
                onFrameCount(frameCount, done) {
                    if (done) sentDone = true;
                    if (!streamerReady) {
                        pendingProgress = { frameCount, done };
                        return;
                    }
                    if (!streams.has(streamId)) return;
                    const progress: WorkerMessage = { type: 'progress', streamId, frameCount, done };
                    port.postMessage(progress);
                },
            }).then(
                streamer => {
                    if (!streamer) {
                        const reply: WorkerMessage = { type: 'opened', reqId, streamId, supported: false };
                        port.postMessage(reply);
                        return;
                    }
                    streams.set(streamId, streamer);
                    streamerReady = true;
                    const reply: WorkerMessage = {
                        type: 'opened',
                        reqId,
                        streamId,
                        supported: true,
                        atomCount: streamer.atomCount,
                        frameCount: streamer.frameCount,
                    };
                    port.postMessage(reply);
                    if (pendingProgress && streams.has(streamId)) {
                        const progress: WorkerMessage = {
                            type: 'progress',
                            streamId,
                            frameCount: pendingProgress.frameCount,
                            done: pendingProgress.done,
                        };
                        port.postMessage(progress);
                    }
                    void streamer.indexingDone?.then(finalCount => {
                        if (!sentDone && streams.has(streamId)) {
                            sentDone = true;
                            const doneMsg: WorkerMessage = { type: 'progress', streamId, frameCount: finalCount, done: true };
                            port.postMessage(doneMsg);
                        }
                    });
                },
                error => {
                    const reply: WorkerMessage = {
                        type: 'error',
                        reqId,
                        message: (error as Error | undefined)?.message || String(error),
                    };
                    port.postMessage(reply);
                },
            );
            return;
        }

        if (msg.type === 'read-frame') {
            const { reqId, streamId, frameIndex, compact } = msg;
            const streamer = streams.get(streamId);
            if (!streamer) {
                const reply: WorkerMessage = { type: 'error', reqId, message: 'Trajectory stream is closed.' };
                port.postMessage(reply);
                return;
            }
            const readPromise: Promise<EncodedFrame> = compact
                ? streamer.readCompactFrame(frameIndex)
                : streamer.readFrame(frameIndex).then(data => ({
                    encoding: 'float32' as const,
                    data,
                    byteLength: data.byteLength,
                }));

            void readPromise.then(
                encoded => {
                    const buffer = transferableBuffer(encoded.data);
                    const reply: WorkerMessage = encoded.encoding === 'uint16'
                        ? {
                            type: 'frame',
                            reqId,
                            encoding: 'uint16',
                            buffer,
                            origin: encoded.origin,
                            scale: encoded.scale,
                        }
                        : {
                            type: 'frame',
                            reqId,
                            encoding: 'float32',
                            buffer,
                        };
                    port.postMessage(reply, [buffer]);
                },
                error => {
                    const reply: WorkerMessage = {
                        type: 'error',
                        reqId,
                        message: (error as Error | undefined)?.message || String(error),
                        rangeError: error instanceof RangeError,
                    };
                    port.postMessage(reply);
                },
            );
            return;
        }

        if (msg.type === 'close') {
            const { reqId, streamId } = msg;
            const streamer = streams.get(streamId);
            streams.delete(streamId);
            const done = streamer ? streamer.close().catch(() => {}) : Promise.resolve();
            void done.then(() => {
                const reply: WorkerMessage = { type: 'closed', reqId };
                port.postMessage(reply);
            });
        }
    });
}
