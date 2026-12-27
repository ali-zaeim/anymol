// Extension-host client managing a shared worker_threads Worker for trajectory streaming.
import { existsSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker } from 'node:worker_threads';
import { decodeCoordinates } from '../../js/codec.ts';
import type { EncodedFrame, StreamerOptions, TrajectoryStreamer } from './streamers.ts';
import type { WorkerMessage, WorkerRequest } from './streamer-worker.ts';

interface PendingCall {
    resolve: (msg: WorkerMessage) => void;
    reject: (err: Error) => void;
    cleanup?: () => void;
}

interface StreamListener {
    onProgress: (frameCount: number, done: boolean) => void;
    settleIndexing: () => void;
}

export type FallbackStreamerOpener = (
    filePath: string,
    format: string,
    options?: StreamerOptions,
) => Promise<TrajectoryStreamer | null>;

export class StreamerWorkerPool {
    private worker: Worker | null = null;
    private readonly explicitScriptPath: string | null;
    private readonly fallbackOpen: FallbackStreamerOpener | null;
    private resolvedScriptPath: string | null | undefined = undefined;
    private nextReqId = 1;
    private nextStreamId = 1;
    private readonly pending = new Map<number, PendingCall>();
    private readonly listeners = new Map<number, StreamListener>();
    private disposed = false;

    constructor(scriptPath?: string, fallbackOpen?: FallbackStreamerOpener) {
        this.explicitScriptPath = scriptPath ?? null;
        this.fallbackOpen = fallbackOpen ?? null;
    }

    private findWorkerScript(): string | null {
        if (this.resolvedScriptPath !== undefined) return this.resolvedScriptPath;
        const candidates: string[] = [];
        if (this.explicitScriptPath) candidates.push(this.explicitScriptPath);
        if (typeof __dirname === 'string') {
            candidates.push(join(__dirname, 'streamer-worker.js'));
        }
        try {
            const here = dirname(fileURLToPath(import.meta.url));
            candidates.push(join(here, 'streamer-worker.js'));
            candidates.push(resolve(here, '../dist/streamer-worker.js'));
        } catch {
            // Bundled CJS environment without import.meta.url.
        }
        for (const candidate of candidates) {
            if (existsSync(candidate)) {
                this.resolvedScriptPath = candidate;
                return candidate;
            }
        }
        this.resolvedScriptPath = null;
        return null;
    }

    private ensureWorker(): Worker | null {
        if (this.disposed) return null;
        if (this.worker) return this.worker;
        const script = this.findWorkerScript();
        if (!script) return null;
        try {
            const worker = new Worker(script);
            worker.unref();
            worker.on('message', (msg: WorkerMessage) => this.handleMessage(msg));
            worker.on('error', err => this.failAll(err instanceof Error ? err : new Error(String(err))));
            worker.on('exit', code => {
                if (this.worker === worker) {
                    this.worker = null;
                    this.failAll(
                        new Error(
                            code !== 0
                                ? `Trajectory worker exited unexpectedly (code ${code}).`
                                : 'Trajectory worker stopped.',
                        ),
                    );
                }
            });
            this.worker = worker;
            return worker;
        } catch {
            return null;
        }
    }

    private handleMessage(msg: WorkerMessage): void {
        if (!msg || typeof msg !== 'object') return;
        if (msg.type === 'progress') {
            this.listeners.get(msg.streamId)?.onProgress(msg.frameCount, msg.done);
            return;
        }
        const entry = this.pending.get(msg.reqId);
        if (!entry) return;
        this.pending.delete(msg.reqId);
        entry.cleanup?.();
        if (msg.type === 'error') {
            const err = msg.rangeError ? new RangeError(msg.message) : new Error(msg.message);
            entry.reject(err);
            return;
        }
        entry.resolve(msg);
    }

    private failAll(error: Error): void {
        this.worker = null;
        const calls = [...this.pending.values()];
        const activeListeners = [...this.listeners.values()];
        this.pending.clear();
        this.listeners.clear();
        for (const listener of activeListeners) listener.settleIndexing();
        for (const call of calls) {
            call.cleanup?.();
            call.reject(error);
        }
    }

    private call(
        worker: Worker,
        build: (reqId: number) => WorkerRequest,
        signal?: AbortSignal,
    ): Promise<WorkerMessage> {
        if (signal?.aborted) {
            return Promise.reject(new Error('Trajectory frame read aborted.'));
        }
        const reqId = this.nextReqId++;
        const payload = build(reqId);
        return new Promise<WorkerMessage>((resolvePromise, rejectPromise) => {
            let cleanup: (() => void) | undefined;
            if (signal) {
                const onAbort = () => {
                    if (!this.pending.delete(reqId)) return;
                    try {
                        worker.postMessage({ type: 'cancel', reqId } satisfies WorkerRequest);
                    } catch {
                        // Worker may already have exited.
                    }
                    rejectPromise(new Error('Trajectory frame read aborted.'));
                };
                signal.addEventListener('abort', onAbort, { once: true });
                cleanup = () => signal.removeEventListener('abort', onAbort);
            }
            this.pending.set(reqId, { resolve: resolvePromise, reject: rejectPromise, cleanup });
            try {
                worker.postMessage(payload);
            } catch (err) {
                this.pending.delete(reqId);
                cleanup?.();
                rejectPromise(err instanceof Error ? err : new Error(String(err)));
            }
        });
    }

    async open(
        filePath: string,
        format: string,
        options: StreamerOptions = {},
    ): Promise<TrajectoryStreamer | null> {
        if (this.disposed) {
            throw new Error('Trajectory worker disposed.');
        }
        const worker = this.ensureWorker();
        if (!worker) {
            if (this.fallbackOpen) {
                return this.fallbackOpen(filePath, format, options);
            }
            throw new Error('Trajectory worker bundle is unavailable.');
        }

        const streamId = this.nextStreamId++;
        let currentFrameCount = 0;
        let resolveDone!: (count: number) => void;
        let indexingSettled = false;
        const indexingDone = new Promise<number>(resolvePromise => {
            resolveDone = resolvePromise;
        });

        const settleIndexing = () => {
            if (!indexingSettled) {
                indexingSettled = true;
                resolveDone(currentFrameCount);
            }
        };

        this.listeners.set(streamId, {
            onProgress: (frameCount, done) => {
                currentFrameCount = frameCount;
                options.onFrameCount?.(frameCount, done);
                if (done) settleIndexing();
            },
            settleIndexing,
        });

        let opened: WorkerMessage;
        try {
            opened = await this.call(worker, reqId => ({
                type: 'open',
                reqId,
                streamId,
                filePath,
                format,
                initialIndexBudgetMs: options.initialIndexBudgetMs,
            }));
        } catch (err) {
            this.listeners.delete(streamId);
            throw err;
        }

        if (opened.type !== 'opened' || !opened.supported) {
            this.listeners.delete(streamId);
            return null;
        }

        const atomCount = opened.atomCount!;
        if (opened.frameCount! > currentFrameCount) {
            currentFrameCount = opened.frameCount!;
        }

        let closed = false;
        const readWorkerFrame = async (
            frameIndex: number,
            compact: boolean,
            signal?: AbortSignal,
        ): Promise<EncodedFrame> => {
            if (signal?.aborted) throw new Error('Trajectory frame read aborted.');
            if (closed) throw new Error('Trajectory stream is closed.');
            const activeWorker = this.worker;
            if (!activeWorker) throw new Error('Trajectory stream worker is unavailable.');
            const reply = await this.call(
                activeWorker,
                reqId => ({
                    type: 'read-frame',
                    reqId,
                    streamId,
                    frameIndex,
                    compact,
                }),
                signal,
            );
            if (reply.type !== 'frame') throw new Error('Unexpected worker frame reply.');
            if (reply.encoding === 'uint16') {
                const data = new Uint16Array(reply.buffer);
                return {
                    encoding: 'uint16',
                    data,
                    byteLength: data.byteLength,
                    origin: reply.origin!,
                    scale: reply.scale!,
                };
            }
            const data = new Float32Array(reply.buffer);
            return {
                encoding: 'float32',
                data,
                byteLength: data.byteLength,
            };
        };

        return {
            atomCount,
            get frameCount() {
                return currentFrameCount;
            },
            indexingDone,
            async readFrame(frameIndex: number): Promise<Float32Array> {
                const encoded = await readWorkerFrame(frameIndex, false);
                if (encoded.encoding === 'float32') return encoded.data;
                return decodeCoordinates(
                    { encoding: 'uint16', atom_count: atomCount, origin: encoded.origin, scale: encoded.scale },
                    encoded.data,
                );
            },
            async readCompactFrame(frameIndex: number, signal?: AbortSignal): Promise<EncodedFrame> {
                return readWorkerFrame(frameIndex, true, signal);
            },
            close: async (): Promise<void> => {
                if (closed) return;
                closed = true;
                this.listeners.delete(streamId);
                settleIndexing();
                const activeWorker = this.worker;
                if (activeWorker) {
                    await this.call(activeWorker, reqId => ({ type: 'close', reqId, streamId })).catch(() => {});
                }
            },
        };
    }

    async dispose(): Promise<void> {
        if (this.disposed) return;
        this.disposed = true;
        const active = this.worker;
        this.worker = null;
        this.failAll(new Error('Trajectory worker disposed.'));
        if (active) {
            await active.terminate().catch(() => {});
        }
    }
}
