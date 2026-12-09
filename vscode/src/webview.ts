// Webview runtime mounting ViewerController directly inside VS Code.
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { decodeCoordinates, toUint8Array } from '../../js/codec.ts';
import { createTrajectoryControls } from '../../js/playback/controls.ts';
import type { DeferredCoordinates } from '../../js/playback/trajectory.ts';
import type { FileSource, Source } from '../../js/types.ts';
import { errorMessage } from '../../js/utils.ts';
import { createPlugin } from '../../js/viewer/plugin.ts';
import { ViewerController } from '../../js/viewer/viewer.ts';
import { parseCssColor } from './formats.ts';
import type {
    HostFrameReplyMessage,
    HostMessage,
    HostSource,
    PairingPrompt,
    ViewerConfig,
    WebviewFile,
    WebviewMessage,
} from './protocol.ts';

interface VsCodeWebviewApi {
    postMessage(message: WebviewMessage): void;
}

declare const acquireVsCodeApi: (() => VsCodeWebviewApi) | undefined;

export interface WebviewAppOptions {
    createViewerPlugin?: (host: HTMLElement, showPanels: boolean) => Promise<PluginContext>;
    fetchBytes?: (url: string, signal: AbortSignal) => Promise<Uint8Array>;
}

export interface MountedWebviewApp {
    readonly viewer: ViewerController;
    receive(message: HostMessage): Promise<void>;
    syncTheme(): void;
    dispose(): Promise<void>;
}

export function isDarkDocument(doc: Document): boolean {
    const { classList } = doc.body;
    if (classList.contains('vscode-high-contrast-light')) return false;
    return classList.contains('vscode-dark') || classList.contains('vscode-high-contrast');
}

export function resolveThemeBackground(doc: Document): number {
    const rootCss = getComputedStyle(doc.documentElement).getPropertyValue('--vscode-editor-background');
    const fromVar = parseCssColor(rootCss);
    if (fromVar !== null) return fromVar;
    const bodyCss = getComputedStyle(doc.body).backgroundColor;
    const fromBody = parseCssColor(bodyCss);
    if (fromBody !== null) return fromBody;
    return isDarkDocument(doc) ? 0x1e1e1e : 0xffffff;
}

function sourceSignature(source: HostSource): string {
    switch (source.kind) {
        case 'empty':
            return 'empty';
        case 'pdb':
            return `pdb:${source.id}`;
        case 'structure':
            return `structure:${source.model.format}:${source.model.binary}:${source.model.url}`;
        case 'native':
            return `native:${source.model.format}:${source.model.url}|${source.coordinates.format}:${source.coordinates.url}`;
        case 'coordinates':
            return `coordinates:${source.streamId}:${source.model.url}:${source.framesUrl ?? ''}:${source.preloadedFrames?.url ?? ''}`;
    }
}

async function defaultFetchBytes(url: string, signal: AbortSignal): Promise<Uint8Array> {
    const response = await fetch(url, { signal, cache: 'no-store' });
    if (!response.ok) {
        throw new Error(`Failed to read workspace file (HTTP ${response.status}).`);
    }
    return new Uint8Array(await response.arrayBuffer());
}

async function loadWebviewFile(
    file: WebviewFile,
    fetchBytes: (url: string, signal: AbortSignal) => Promise<Uint8Array>,
    signal: AbortSignal,
): Promise<FileSource> {
    if (file.data !== undefined) {
        return { data: toUint8Array(file.data), format: file.format, binary: file.binary };
    }
    const data = await fetchBytes(file.url, signal);
    return { data, format: file.format, binary: file.binary };
}

export function mountWebviewApp(
    root: HTMLElement,
    postMessage: (message: WebviewMessage) => void,
    {
        createViewerPlugin = createPlugin,
        fetchBytes = defaultFetchBytes,
    }: WebviewAppOptions = {},
): MountedWebviewApp {
    const doc = root.ownerDocument;
    const app = doc.createElement('div');
    app.className = 'anymol-vscode-app';

    const viewerContainer = doc.createElement('div');
    viewerContainer.className = 'anymol-viewer';
    const host = doc.createElement('div');
    host.className = 'anymol-host';
    viewerContainer.appendChild(host);

    const overlay = doc.createElement('div');
    overlay.className = 'anymol-vscode-overlay';
    overlay.hidden = true;

    const status = doc.createElement('div');
    status.className = 'anymol-vscode-status';
    status.hidden = true;

    app.append(viewerContainer, overlay, status);
    root.replaceChildren(app);

    let activeStreamId = '';
    let requestSerial = 0;
    const pendingFrameRequests = new Map<string, {
        resolve: (decode: DeferredCoordinates) => void;
        reject: (error: Error) => void;
    }>();

    let config: ViewerConfig = { showPanels: false, controls: true, background: 'theme' };
    let activeSignature = 'empty';
    let currentSourceKind: HostSource['kind'] = 'empty';
    let loadGeneration = 0;
    let activeAbort: AbortController | null = null;
    let disposed = false;

    const controls = createTrajectoryControls(viewerContainer, {
        seek: frame => viewer.player.actions.seek(frame),
        step: delta => viewer.player.actions.step(delta),
        play: () => viewer.player.actions.play(),
        loop: () => viewer.player.actions.loop(),
        speed: interval => viewer.player.actions.speed(interval),
    });

    const viewer = new ViewerController({
        controls,
        createPlugin: showPanels => createViewerPlugin(host, showPanels),
        onError(payload) {
            if (disposed) return;
            if (payload.error && payload.stage === 'load-current-source') {
                setStatus(null);
                renderPrompt(null, payload.error, currentSourceKind === 'coordinates' || currentSourceKind === 'native');
            }
        },
    });

    const fetchIpcFrame = (frame: number): Promise<DeferredCoordinates> => {
        const streamId = activeStreamId;
        if (!streamId) {
            return Promise.reject(new Error('No active trajectory stream.'));
        }
        const requestId = `vscode-frame-${++requestSerial}`;
        return new Promise<DeferredCoordinates>((resolve, reject) => {
            pendingFrameRequests.set(requestId, { resolve, reject });
            try {
                postMessage({ type: 'frame-request', streamId, requestId, frame });
            } catch (err) {
                pendingFrameRequests.delete(requestId);
                reject(err instanceof Error ? err : new Error(String(err)));
            }
        });
    };

    function clearPendingFrames() {
        pendingFrameRequests.clear();
    }

    function syncStylesheets() {
        const dark = isDarkDocument(doc);
        const lightLink = doc.getElementById('anymol-theme-light') as HTMLLinkElement | null;
        const darkLink = doc.getElementById('anymol-theme-dark') as HTMLLinkElement | null;
        if (lightLink && darkLink) {
            lightLink.disabled = dark;
            darkLink.disabled = !dark;
        }
    }

    function syncBackground() {
        const background = config.background === 'molstar'
            ? null
            : typeof config.background === 'number'
                ? config.background
                : resolveThemeBackground(doc);
        viewer.setAppearance({ background });
    }

    function syncTheme() {
        if (disposed) return;
        syncStylesheets();
        syncBackground();
    }

    function setStatus(text: string | null) {
        status.textContent = text ?? '';
        status.hidden = !text;
    }

    function renderPrompt(prompt: PairingPrompt | null, errorText?: string | null, showPairRecovery = false) {
        overlay.replaceChildren();
        if (!prompt && !errorText) {
            overlay.hidden = true;
            return;
        }
        overlay.hidden = false;
        const card = doc.createElement('div');
        card.className = 'anymol-vscode-card';

        const heading = doc.createElement('h2');
        const body = doc.createElement('p');
        card.append(heading, body);

        if (errorText && !prompt) {
            heading.textContent = 'Unable to load view';
            body.textContent = errorText;
            if (showPairRecovery) {
                const actions = doc.createElement('div');
                actions.className = 'anymol-vscode-actions';
                const pickModel = doc.createElement('button');
                pickModel.type = 'button';
                pickModel.className = 'anymol-vscode-btn';
                pickModel.textContent = 'Choose Topology / Structure…';
                pickModel.addEventListener('click', () => postMessage({ type: 'pick-file', missing: 'model' }));

                const pickTraj = doc.createElement('button');
                pickTraj.type = 'button';
                pickTraj.className = 'anymol-vscode-btn';
                pickTraj.textContent = 'Choose Trajectory…';
                pickTraj.addEventListener('click', () => postMessage({ type: 'pick-file', missing: 'trajectory' }));
                actions.append(pickModel, pickTraj);
                card.appendChild(actions);
            }
            overlay.appendChild(card);
            return;
        }

        const activePrompt = prompt!;
        heading.textContent = activePrompt.primaryName;
        body.textContent = activePrompt.missing === 'model'
            ? 'Trajectory files need a topology or structure file with matching atoms.'
            : 'Topology files have no coordinates on their own. Select a trajectory file to play it.';

        const actions = doc.createElement('div');
        actions.className = 'anymol-vscode-actions';

        const hasStemMatch = activePrompt.candidates.some(candidate => candidate.stemMatch);
        for (const candidate of activePrompt.candidates.slice(0, 5)) {
            const button = doc.createElement('button');
            button.type = 'button';
            button.className = candidate.stemMatch ? 'anymol-vscode-btn primary' : 'anymol-vscode-btn';
            button.textContent = `Pair with ${candidate.name}`;
            button.addEventListener('click', () => {
                postMessage({ type: 'select-candidate', id: candidate.id });
            });
            actions.appendChild(button);
        }

        const browse = doc.createElement('button');
        browse.type = 'button';
        browse.className = hasStemMatch ? 'anymol-vscode-btn' : 'anymol-vscode-btn primary';
        browse.textContent = activePrompt.missing === 'model'
            ? 'Choose Topology / Structure…'
            : 'Choose Trajectory…';
        browse.addEventListener('click', () => {
            postMessage({ type: 'pick-file', missing: activePrompt.missing });
        });
        actions.appendChild(browse);

        card.appendChild(actions);
        overlay.appendChild(card);
    }

    function applyConfig(next: ViewerConfig) {
        config = next;
        viewer.setAppearance({ showPanels: next.showPanels, controls: next.controls });
        syncTheme();
    }

    function applyStreamProgress(streamId: string, frameCount: number) {
        if (disposed || streamId !== activeStreamId) return;
        viewer.setFrameCount(frameCount);
    }

    function handleFrameReply(reply: HostFrameReplyMessage) {
        if (disposed || reply.streamId !== activeStreamId) return;
        const entry = pendingFrameRequests.get(reply.requestId);
        if (!entry) return;
        pendingFrameRequests.delete(reply.requestId);
        if (reply.error) {
            entry.reject(new Error(reply.error));
            return;
        }
        if (reply.data === undefined) {
            entry.reject(new Error('Missing trajectory frame payload.'));
            return;
        }
        const bytes = toUint8Array(reply.data);
        const encoding = reply.encoding === 'uint16' && reply.origin && typeof reply.scale === 'number'
            ? { encoding: 'uint16' as const, atom_count: reply.atomCount, origin: reply.origin, scale: reply.scale }
            : { atom_count: reply.atomCount };
        entry.resolve(() => decodeCoordinates(encoding, bytes));
    }

    async function setViewerSource(nextSource: Source) {
        viewer.applyPlayback({ playing: false, frame: 0 });
        await viewer.setSource(nextSource, { fetchFrame: fetchIpcFrame });
        await viewer.idle();
    }

    async function applySource(
        source: HostSource,
        prompt: PairingPrompt | null,
        hostError: string | null,
        hostLoading: string | null,
    ) {
        currentSourceKind = source.kind;
        if (hostLoading) {
            activeAbort?.abort();
            activeAbort = null;
            loadGeneration++;
            activeSignature = 'loading';
            activeStreamId = '';
            clearPendingFrames();
            renderPrompt(null);
            setStatus(hostLoading);
            return;
        }
        if (hostError) {
            activeAbort?.abort();
            activeAbort = null;
            loadGeneration++;
            activeStreamId = '';
            clearPendingFrames();
            activeSignature = `error:${hostError}`;
            setStatus(null);
            renderPrompt(prompt, hostError, true);
            await setViewerSource({ kind: 'empty' });
            return;
        }

        const signature = sourceSignature(source);
        renderPrompt(prompt);
        if (signature === activeSignature) {
            if (source.kind === 'coordinates') {
                applyStreamProgress(source.streamId, source.frameCount);
            }
            return;
        }
        activeSignature = signature;

        activeAbort?.abort();
        const abort = new AbortController();
        activeAbort = abort;
        const generation = ++loadGeneration;
        const isCurrent = () => !disposed && generation === loadGeneration && !abort.signal.aborted;

        if (source.kind === 'empty') {
            activeStreamId = '';
            clearPendingFrames();
            setStatus(null);
            await setViewerSource({ kind: 'empty' });
            return;
        }

        if (source.kind === 'pdb') {
            activeStreamId = '';
            clearPendingFrames();
            setStatus(null);
            await setViewerSource({ kind: 'pdb', id: source.id });
            return;
        }

        try {
            if (source.kind === 'structure') {
                activeStreamId = '';
                clearPendingFrames();
                setStatus(`Loading ${source.model.name}…`);
                const modelFile = await loadWebviewFile(source.model, fetchBytes, abort.signal);
                if (!isCurrent()) return;
                setStatus(null);
                await setViewerSource({ kind: 'structure', model: modelFile });
            } else if (source.kind === 'coordinates') {
                const label = source.trajectoryName
                    ? `${source.model.name} + ${source.trajectoryName}`
                    : source.model.name;
                setStatus(`Loading ${label}…`);
                const [modelFile, preloaded] = await Promise.all([
                    loadWebviewFile(source.model, fetchBytes, abort.signal),
                    source.preloadedFrames
                        ? (source.preloadedFrames.data !== undefined
                            ? Promise.resolve(toUint8Array(source.preloadedFrames.data))
                            : fetchBytes(source.preloadedFrames.url, abort.signal))
                        : Promise.resolve(new Uint8Array()),
                ]);
                if (!isCurrent()) return;
                clearPendingFrames();
                activeStreamId = source.streamId;
                setStatus(null);
                await setViewerSource({
                    kind: 'coordinates',
                    model: modelFile,
                    frame_count: source.frameCount,
                    atom_count: source.atomCount,
                    frames_data: preloaded,
                    frames_url: source.framesUrl,
                });
            } else {
                activeStreamId = '';
                clearPendingFrames();
                setStatus(`Loading ${source.model.name} + ${source.coordinates.name}…`);
                const [modelFile, coordinatesFile] = await Promise.all([
                    loadWebviewFile(source.model, fetchBytes, abort.signal),
                    loadWebviewFile(source.coordinates, fetchBytes, abort.signal),
                ]);
                if (!isCurrent()) return;
                setStatus(null);
                await setViewerSource({ kind: 'native', model: modelFile, coordinates: coordinatesFile });
            }
        } catch (error) {
            if (!isCurrent()) return;
            setStatus(null);
            const message = errorMessage(error);
            renderPrompt(null, message, source.kind === 'coordinates' || source.kind === 'native');
        }
    }

    const observer = new MutationObserver(() => syncTheme());
    observer.observe(doc.documentElement, { attributes: true, attributeFilter: ['style', 'class'] });
    observer.observe(doc.body, { attributes: true, attributeFilter: ['style', 'class'] });
    syncTheme();

    const started = viewer.setSource({ kind: 'empty' }).then(() => viewer.player.syncControls());

    return {
        viewer,
        syncTheme,
        async receive(message: HostMessage) {
            if (disposed) return;
            if (message.type === 'frame-reply') {
                handleFrameReply(message);
                return;
            }
            if (message.type === 'stream-progress') {
                applyStreamProgress(message.streamId, message.frameCount);
                return;
            }
            if (message.type !== 'state') return;
            await started;
            if (disposed) return;
            applyConfig(message.config);
            await applySource(
                message.source,
                message.prompt,
                message.error ?? null,
                message.loading ?? null,
            );
        },
        async dispose() {
            if (disposed) return;
            disposed = true;
            activeAbort?.abort();
            clearPendingFrames();
            observer.disconnect();
            const disposedViewer = viewer.dispose();
            controls.dispose();
            app.remove();
            await disposedViewer;
        },
    };
}

if (typeof document !== 'undefined' && typeof acquireVsCodeApi === 'function') {
    const root = document.getElementById('anymol-vscode-root');
    if (root) {
        const vscode = acquireVsCodeApi();
        const app = mountWebviewApp(root, message => vscode.postMessage(message));
        window.addEventListener('message', (event: MessageEvent<HostMessage>) => {
            if (event.data && typeof event.data === 'object') {
                void app.receive(event.data);
            }
        });
        vscode.postMessage({ type: 'ready' });
    }
}
