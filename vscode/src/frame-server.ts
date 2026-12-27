// Loopback HTTP server streaming compact uint16 or planar float32 trajectory frames to webviews.
import { Buffer } from 'node:buffer';
import { randomBytes } from 'node:crypto';
import { createServer } from 'node:http';
import type { IncomingMessage, Server, ServerResponse } from 'node:http';
import type { AddressInfo } from 'node:net';
import type { TrajectoryStreamer } from './streamers.ts';

function corsHeaders(res: ServerResponse): void {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Private-Network', 'true');
    res.setHeader(
        'Access-Control-Expose-Headers',
        'X-Anymol-Frame, X-Anymol-Error, X-Anymol-Encoding, X-Anymol-Origin, X-Anymol-Scale',
    );
    res.setHeader('Cache-Control', 'no-store');
}

export class LoopbackFrameServer {
    private server: Server | null = null;
    private boundPort: number | null = null;
    private portPromise: Promise<number | null> | null = null;
    private disposed = false;
    private readonly streams = new Map<string, TrajectoryStreamer>();

    get port(): number | null {
        return this.boundPort;
    }

    handleRequest(req: IncomingMessage, res: ServerResponse): void {
        const rawPath = (req.url ?? '/').split('?')[0];
        const parts = rawPath.split('/');
        const token = parts[1] ?? '';

        if (req.method === 'OPTIONS') {
            if (!token || !this.streams.has(token)) {
                res.writeHead(404, { 'Content-Length': '0' });
                res.end();
                return;
            }
            corsHeaders(res);
            res.setHeader('Access-Control-Allow-Methods', 'GET, OPTIONS');
            res.setHeader('Access-Control-Max-Age', '86400');
            const requested = req.headers?.['access-control-request-headers'];
            if (typeof requested === 'string' && requested) {
                res.setHeader('Access-Control-Allow-Headers', requested);
            }
            res.setHeader('Content-Length', '0');
            res.writeHead(204);
            res.end();
            return;
        }
        if (req.method !== 'GET') {
            res.writeHead(405, { 'Content-Length': '0' });
            res.end();
            return;
        }
        if (req.headers?.['content-length'] !== undefined || req.headers?.['transfer-encoding'] !== undefined) {
            res.writeHead(400, { 'Content-Length': '0', Connection: 'close' });
            res.end();
            return;
        }
        if (parts.length !== 4 || parts[2] !== 'frames') {
            res.writeHead(404, { 'Content-Length': '0' });
            res.end();
            return;
        }

        const streamer = this.streams.get(token);
        if (!streamer) {
            res.writeHead(404, { 'Content-Length': '0' });
            res.end();
            return;
        }
        const frameText = parts[3];
        if (!/^\d+$/.test(frameText)) {
            corsHeaders(res);
            res.writeHead(404, { 'Content-Length': '0' });
            res.end();
            return;
        }
        const frameIndex = Number.parseInt(frameText, 10);
        if (!Number.isSafeInteger(frameIndex)) {
            corsHeaders(res);
            res.writeHead(404, { 'Content-Length': '0' });
            res.end();
            return;
        }
        const closeTarget = typeof res.on === 'function' ? res : req;
        if (res.writableEnded || res.destroyed || (closeTarget === req && req.destroyed)) return;

        const controller = new AbortController();
        const isClosed = () => Boolean(
            controller.signal.aborted
            || res.writableEnded
            || res.destroyed
            || (closeTarget === req && req.destroyed),
        );
        const onClose = () => {
            if (!res.writableEnded) controller.abort();
        };
        if (typeof closeTarget.on === 'function') {
            closeTarget.on('close', onClose);
        }
        const detachClose = () => {
            if (typeof closeTarget.off === 'function') {
                closeTarget.off('close', onClose);
            } else if (typeof closeTarget.removeListener === 'function') {
                closeTarget.removeListener('close', onClose);
            }
        };

        void streamer.readCompactFrame(frameIndex, controller.signal).then(
            encoded => {
                detachClose();
                if (isClosed()) return;
                const bytes = Buffer.from(
                    encoded.data.buffer,
                    encoded.data.byteOffset,
                    encoded.data.byteLength,
                );
                corsHeaders(res);
                res.setHeader('Content-Type', 'application/octet-stream');
                res.setHeader('Content-Length', String(bytes.byteLength));
                res.setHeader('X-Anymol-Frame', '1');
                if (encoded.encoding === 'uint16') {
                    res.setHeader('X-Anymol-Encoding', 'uint16');
                    res.setHeader('X-Anymol-Origin', encoded.origin.join(','));
                    res.setHeader('X-Anymol-Scale', String(encoded.scale));
                }
                res.writeHead(200);
                res.end(bytes);
            },
            error => {
                detachClose();
                if (isClosed()) return;
                const body = Buffer.from((error as Error | undefined)?.message || String(error), 'utf8');
                corsHeaders(res);
                res.setHeader('Content-Type', 'text/plain; charset=utf-8');
                res.setHeader('Content-Length', String(body.byteLength));
                res.setHeader('X-Anymol-Error', '1');
                res.writeHead(500);
                res.end(body);
            },
        );
    }

    ensureListening(): Promise<number | null> {
        if (this.disposed) return Promise.resolve(null);
        if (this.portPromise) return this.portPromise;
        this.portPromise = new Promise(resolve => {
            try {
                const server = createServer((req, res) => this.handleRequest(req, res));
                server.requestTimeout = 10_000;
                server.headersTimeout = 10_000;
                server.keepAliveTimeout = 60_000;
                server.on('connection', socket => {
                    socket.setNoDelay(true);
                });
                server.once('error', () => {
                    this.server = null;
                    this.boundPort = null;
                    this.portPromise = null;
                    resolve(null);
                });
                server.listen(0, '127.0.0.1', () => {
                    if (this.disposed) {
                        server.closeAllConnections?.();
                        server.close();
                        resolve(null);
                        return;
                    }
                    this.server = server;
                    const addr = server.address() as AddressInfo | null;
                    this.boundPort = addr ? addr.port : null;
                    resolve(this.boundPort);
                });
                server.unref();
            } catch {
                this.portPromise = null;
                resolve(null);
            }
        });
        return this.portPromise;
    }

    async register(streamer: TrajectoryStreamer): Promise<{ token: string; port: number | null; framesUrl: string | null }> {
        const token = randomBytes(18).toString('base64url');
        this.streams.set(token, streamer);
        const port = await this.ensureListening();
        const framesUrl = port !== null ? `http://127.0.0.1:${port}/${token}/frames` : null;
        return { token, port, framesUrl };
    }

    get(token: string): TrajectoryStreamer | undefined {
        return this.streams.get(token);
    }

    async release(token: string): Promise<void> {
        const streamer = this.streams.get(token);
        if (!streamer) return;
        this.streams.delete(token);
        await streamer.close().catch(() => {});
    }

    async dispose(): Promise<void> {
        this.disposed = true;
        const pendingListen = this.portPromise;
        this.portPromise = null;
        const entries = [...this.streams.values()];
        this.streams.clear();
        await Promise.all([
            pendingListen?.catch(() => {}) ?? Promise.resolve(),
            ...entries.map(s => s.close().catch(() => {})),
        ]);
        if (this.server) {
            const srv = this.server;
            this.server = null;
            this.boundPort = null;
            srv.closeAllConnections?.();
            await new Promise<void>(done => srv.close(() => done()));
        }
    }
}
