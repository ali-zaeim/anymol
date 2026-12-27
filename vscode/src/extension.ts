// VS Code extension entrypoint: custom 3D editor for molecular structures and streamed trajectories.
import { randomBytes } from 'node:crypto';
import * as vscode from 'vscode';
import {
    basename,
    classifyPath,
    MODEL_DIALOG_EXTENSIONS,
    normalizePdbId,
    parseCssColor,
    rankSiblingCandidates,
    TRAJECTORY_DIALOG_EXTENSIONS,
    validatePdbIdInput,
} from './formats.ts';
import type { FileInfo } from './formats.ts';
import { LoopbackFrameServer } from './frame-server.ts';
import type {
    HostFrameReplyMessage,
    HostSource,
    HostStreamProgressMessage,
    PairingCandidate,
    PairingPrompt,
    ViewerConfig,
    WebviewFile,
    WebviewMessage,
} from './protocol.ts';
import { compileStreamingTopology, loadGromacsTpr } from './topologies.ts';
import type { TprLoadOptions } from './topologies.ts';
import { StreamerWorkerPool } from './worker-client.ts';
import type { FallbackStreamerOpener } from './worker-client.ts';

const VIEW_TYPE = 'anymol.viewer';
const UNTRUSTED_TPR_MESSAGE =
    'Opening GROMACS .tpr files is disabled in untrusted workspaces because it runs external Python or GROMACS tools. Trust this workspace to open .tpr files.';

let activeDeactivateCleanup: (() => Promise<void>) | null = null;

function parentUri(uri: vscode.Uri): vscode.Uri {
    const slash = uri.path.lastIndexOf('/');
    const dir = slash <= 0 ? '/' : uri.path.slice(0, slash);
    return uri.with({ path: dir });
}

function isFilesystemRootUri(uri: vscode.Uri): boolean {
    const cleaned = uri.path.replace(/\/+$/, '');
    return cleaned === '' || /^\/[a-zA-Z]:$/.test(cleaned);
}

function isWorkspaceTrusted(): boolean {
    return vscode.workspace.isTrusted !== false;
}

function readMachineSetting(cfg: vscode.WorkspaceConfiguration, key: string): string | undefined {
    if (!isWorkspaceTrusted()) return undefined;
    const value = cfg.get<string>(key, '');
    const trimmed = typeof value === 'string' ? value.trim() : '';
    return trimmed || undefined;
}

function createNonce(): string {
    return randomBytes(18).toString('hex');
}

function escapeHtml(text: string): string {
    return text
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function errorText(error: unknown): string {
    return (error as Error | undefined)?.message || String(error);
}

function inlineWebviewFile(
    data: Uint8Array,
    name: string,
    format: string,
    binary: boolean,
): WebviewFile {
    return {
        url: `anymol-inline://${randomBytes(12).toString('hex')}`,
        name,
        format,
        binary,
        data,
    };
}

function readViewerConfig(): ViewerConfig {
    const cfg = vscode.workspace.getConfiguration('anymol');
    const showPanels = Boolean(cfg.get<boolean>('showPanels', false));
    const controls = Boolean(cfg.get<boolean>('controls', true));
    const rawBg = String(cfg.get<string>('background', 'theme')).trim();
    const lowered = rawBg.toLowerCase();
    let background: ViewerConfig['background'] = 'theme';
    if (lowered === 'molstar' || lowered === 'default') {
        background = 'molstar';
    } else if (lowered !== 'theme' && lowered !== '') {
        background = parseCssColor(rawBg) ?? 'theme';
    }
    return { showPanels, controls, background };
}

function readToolOptions(signal?: AbortSignal): TprLoadOptions {
    const trusted = isWorkspaceTrusted();
    const anymolCfg = vscode.workspace.getConfiguration('anymol');
    const pythonCfg = vscode.workspace.getConfiguration('python');
    const pythonPath = readMachineSetting(anymolCfg, 'pythonPath');
    const gmxPath = readMachineSetting(anymolCfg, 'gmxPath');
    const vscodePythonPath = readMachineSetting(pythonCfg, 'defaultInterpreterPath');
    const workspaceDirs = trusted
        ? (vscode.workspace.workspaceFolders ?? [])
            .filter(folder => folder.uri.scheme === 'file')
            .map(folder => folder.uri.fsPath)
        : [];
    return { pythonPath, vscodePythonPath, gmxPath, workspaceDirs, trusted, signal };
}

function isDarkColorTheme(theme: vscode.ColorTheme): boolean {
    return theme.kind === vscode.ColorThemeKind.Dark
        || theme.kind === vscode.ColorThemeKind.HighContrast;
}

function buildWebviewHtml(webview: vscode.Webview, extensionUri: vscode.Uri, title: string): string {
    const distUri = vscode.Uri.joinPath(extensionUri, 'dist');
    const scriptUri = webview.asWebviewUri(vscode.Uri.joinPath(distUri, 'webview.js'));
    const appCssUri = webview.asWebviewUri(vscode.Uri.joinPath(distUri, 'webview.css'));
    const lightCssUri = webview.asWebviewUri(vscode.Uri.joinPath(distUri, 'molstar-light.css'));
    const darkCssUri = webview.asWebviewUri(vscode.Uri.joinPath(distUri, 'molstar-dark.css'));
    const dark = isDarkColorTheme(vscode.window.activeColorTheme);
    const nonce = createNonce();
    const csp = [
        "default-src 'none'",
        `img-src ${webview.cspSource} https: data: blob:`,
        `style-src ${webview.cspSource} 'unsafe-inline'`,
        `font-src ${webview.cspSource} data:`,
        `script-src 'nonce-${nonce}'`,
        `worker-src ${webview.cspSource} blob:`,
        `connect-src ${webview.cspSource} http://127.0.0.1:* http://localhost:* https: blob:`,
    ].join('; ');

    return `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta http-equiv="Content-Security-Policy" content="${csp}">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>${escapeHtml(title)}</title>
    <link id="anymol-theme-light" rel="stylesheet" href="${lightCssUri}"${dark ? ' disabled' : ''}>
    <link id="anymol-theme-dark" rel="stylesheet" href="${darkCssUri}"${dark ? '' : ' disabled'}>
    <link rel="stylesheet" href="${appCssUri}">
</head>
<body>
    <div id="anymol-vscode-root"></div>
    <script nonce="${nonce}" type="module" src="${scriptUri}"></script>
</body>
</html>`;
}

async function listDirectoryFileNames(dirUri: vscode.Uri): Promise<string[]> {
    try {
        const entries = await vscode.workspace.fs.readDirectory(dirUri);
        return entries
            .filter(([, kind]) => (kind & vscode.FileType.File) !== 0)
            .map(([name]) => name);
    } catch {
        return [];
    }
}

interface CandidateRecord extends PairingCandidate {
    readonly uri: vscode.Uri;
    readonly info: FileInfo;
}

class ViewerSession {
    readonly panel: vscode.WebviewPanel;
    readonly documentUri: vscode.Uri | null;
    readonly primaryInfo: FileInfo | null;
    private readonly extensionUri: vscode.Uri;
    private readonly frameServer: LoopbackFrameServer;
    private readonly streamerPool: StreamerWorkerPool;
    private readonly resourceRoots = new Map<string, vscode.Uri>();
    private mappedPort: number | null = null;
    private modelEntry: { uri: vscode.Uri; info: FileInfo } | null = null;
    private trajectoryEntry: { uri: vscode.Uri; info: FileInfo } | null = null;
    private pdbId: string | null = null;
    private candidates = new Map<string, CandidateRecord>();
    private prompt: PairingPrompt | null = null;
    private resolvedSource: HostSource = { kind: 'empty' };
    private loadingMessage: string | null = null;
    private errorMessage: string | null = null;
    private activeStreamToken: string | null = null;
    private activeBuildAbort: AbortController | null = null;
    private ready = false;
    private revision = 0;
    private buildGeneration = 0;
    private disposed = false;

    constructor(options: {
        panel: vscode.WebviewPanel;
        extensionUri: vscode.Uri;
        frameServer: LoopbackFrameServer;
        streamerPool: StreamerWorkerPool;
        documentUri?: vscode.Uri | null;
        primaryInfo?: FileInfo | null;
    }) {
        this.panel = options.panel;
        this.extensionUri = options.extensionUri;
        this.frameServer = options.frameServer;
        this.streamerPool = options.streamerPool;
        this.documentUri = options.documentUri ?? null;
        this.primaryInfo = options.primaryInfo ?? null;
        this.mappedPort = this.frameServer.port;

        this.addResourceRoot(vscode.Uri.joinPath(this.extensionUri, 'dist'));
        for (const folder of vscode.workspace.workspaceFolders ?? []) {
            this.addResourceRoot(folder.uri);
        }
        if (this.documentUri) {
            const dir = parentUri(this.documentUri);
            this.addResourceRoot(this.documentUri.scheme === 'file' && isFilesystemRootUri(dir) ? this.documentUri : dir);
        }
        this.syncWebviewOptions();
    }

    get canOpenAsText(): boolean {
        return Boolean(this.documentUri && this.primaryInfo?.text);
    }

    get canLoadTrajectory(): boolean {
        return Boolean(this.modelEntry || this.primaryInfo?.role === 'structure' || this.primaryInfo?.role === 'topology');
    }

    get canSelectTopology(): boolean {
        return Boolean(this.trajectoryEntry || this.primaryInfo?.role === 'trajectory');
    }

    defaultDialogFolder(): vscode.Uri | undefined {
        const anchor = this.documentUri ?? this.modelEntry?.uri ?? this.trajectoryEntry?.uri;
        if (anchor) return parentUri(anchor);
        return vscode.workspace.workspaceFolders?.[0]?.uri;
    }

    private addResourceRoot(uri: vscode.Uri): boolean {
        const key = uri.toString();
        if (this.resourceRoots.has(key)) return false;
        this.resourceRoots.set(key, uri);
        return true;
    }

    private ensurePortMapping(port: number | null): void {
        if (port === null || port === this.mappedPort) return;
        this.mappedPort = port;
        this.syncWebviewOptions();
    }

    private syncWebviewOptions(): void {
        this.panel.webview.options = {
            enableScripts: true,
            localResourceRoots: [...this.resourceRoots.values()],
            ...(this.mappedPort !== null
                ? { portMapping: [{ webviewPort: this.mappedPort, extensionHostPort: this.mappedPort }] }
                : {}),
        };
    }

    private toWebviewFile(uri: vscode.Uri, name: string, format: string, binary: boolean): WebviewFile {
        const dir = parentUri(uri);
        const root = uri.scheme === 'file' && isFilesystemRootUri(dir) ? uri : dir;
        if (this.addResourceRoot(root)) {
            this.syncWebviewOptions();
        }
        return {
            url: this.panel.webview.asWebviewUri(uri).toString(),
            name,
            format,
            binary,
        };
    }

    private async releaseActiveResources(): Promise<void> {
        const prevToken = this.activeStreamToken;
        this.activeStreamToken = null;
        if (prevToken) {
            await this.frameServer.release(prevToken);
        }
    }

    async dispose(): Promise<void> {
        if (this.disposed) return;
        this.disposed = true;
        this.buildGeneration++;
        this.activeBuildAbort?.abort();
        this.activeBuildAbort = null;
        await this.releaseActiveResources();
    }

    async refreshTrust(): Promise<void> {
        if (this.disposed) return;
        if (this.modelEntry?.info.publicFormat === 'tpr') {
            await this.rebuildSource();
        }
    }

    async initializeFromDocument(uri: vscode.Uri): Promise<void> {
        const info = this.primaryInfo ?? classifyPath(uri.path, { allowDialogFormats: true });
        if (!info) {
            this.prompt = null;
            this.resolvedSource = { kind: 'empty' };
            this.postState();
            return;
        }
        if (info.role === 'structure') {
            this.modelEntry = { uri, info };
            this.prompt = null;
            await this.rebuildSource();
            return;
        }
        const gen = this.buildGeneration;
        if (info.role === 'topology') {
            this.modelEntry = { uri, info };
            await this.preparePrompt(uri, info, 'trajectory');
            if (this.disposed || gen !== this.buildGeneration) return;
            this.resolvedSource = { kind: 'empty' };
            this.postState();
            return;
        }
        this.trajectoryEntry = { uri, info };
        await this.preparePrompt(uri, info, 'model');
        if (this.disposed || gen !== this.buildGeneration) return;
        this.resolvedSource = { kind: 'empty' };
        this.postState();
    }

    initializeWithPdb(pdbId: string): void {
        this.pdbId = pdbId;
        this.prompt = null;
        this.loadingMessage = null;
        this.errorMessage = null;
        this.resolvedSource = { kind: 'pdb', id: pdbId };
        this.postState();
    }

    async initializeWithPair(
        model: { uri: vscode.Uri; info: FileInfo },
        trajectory: { uri: vscode.Uri; info: FileInfo },
    ): Promise<void> {
        this.modelEntry = model;
        this.trajectoryEntry = trajectory;
        this.prompt = null;
        await this.rebuildSource();
    }

    async setTrajectory(uri: vscode.Uri, info: FileInfo): Promise<void> {
        this.trajectoryEntry = { uri, info };
        this.prompt = null;
        if (!this.documentUri && this.modelEntry) {
            this.panel.title = `${info.name} (${this.modelEntry.info.name})`;
        }
        await this.rebuildSource();
    }

    async setModel(uri: vscode.Uri, info: FileInfo): Promise<void> {
        this.modelEntry = { uri, info };
        this.prompt = null;
        if (!this.documentUri && this.trajectoryEntry) {
            this.panel.title = `${this.trajectoryEntry.info.name} (${info.name})`;
        }
        await this.rebuildSource();
    }

    private notifyStreamProgress(streamToken: string, frameCount: number): void {
        if (this.disposed || streamToken !== this.activeStreamToken) return;
        if (this.resolvedSource.kind === 'coordinates' && frameCount > this.resolvedSource.frameCount) {
            this.resolvedSource = { ...this.resolvedSource, frameCount };
            if (this.ready) {
                const msg: HostStreamProgressMessage = {
                    type: 'stream-progress',
                    streamId: streamToken,
                    frameCount,
                };
                void this.panel.webview.postMessage(msg);
            }
        }
    }

    private async rebuildSource(): Promise<void> {
        const generation = ++this.buildGeneration;
        this.activeBuildAbort?.abort();
        const buildAbort = new AbortController();
        this.activeBuildAbort = buildAbort;
        const isCurrent = () => !this.disposed && generation === this.buildGeneration;

        await this.releaseActiveResources();
        if (!isCurrent()) return;

        this.errorMessage = null;

        if (this.pdbId) {
            this.loadingMessage = null;
            this.resolvedSource = { kind: 'pdb', id: this.pdbId };
            this.postState();
            return;
        }

        if (this.modelEntry && this.trajectoryEntry) {
            const { uri: modelUri, info: modelInfo } = this.modelEntry;
            const { uri: trajUri, info: trajInfo } = this.trajectoryEntry;

            if (modelInfo.publicFormat === 'tpr' && !isWorkspaceTrusted()) {
                this.loadingMessage = null;
                this.errorMessage = UNTRUSTED_TPR_MESSAGE;
                this.resolvedSource = { kind: 'empty' };
                this.postState();
                return;
            }

            this.loadingMessage = `Indexing ${trajInfo.name}…`;
            this.postState();

            try {
                if (modelUri.scheme === 'file' && trajUri.scheme === 'file') {
                    let registeredToken: string | null = null;
                    let pendingProgressCount = 0;

                    const openStreamer = () => this.streamerPool.open(trajUri.fsPath, trajInfo.format, {
                        onFrameCount: frameCount => {
                            if (registeredToken) {
                                this.notifyStreamProgress(registeredToken, frameCount);
                            } else if (frameCount > pendingProgressCount) {
                                pendingProgressCount = frameCount;
                            }
                        },
                    });

                    let streamer: Awaited<ReturnType<StreamerWorkerPool['open']>> = null;
                    let precompiledTpr: { data: Uint8Array; format: string; binary: boolean } | null = null;

                    if (modelInfo.publicFormat === 'tpr') {
                        const pairAbort = new AbortController();
                        const onParentAbort = () => pairAbort.abort();
                        if (buildAbort.signal.aborted) {
                            pairAbort.abort();
                        } else {
                            buildAbort.signal.addEventListener('abort', onParentAbort, { once: true });
                        }
                        const openedRef: { streamer: Awaited<ReturnType<StreamerWorkerPool['open']>> } = { streamer: null };
                        let cleanupLateStreamer = false;
                        let streamerUnsupported = false;
                        try {
                            const streamerPromise = openStreamer().then(
                                s => {
                                    if (cleanupLateStreamer) {
                                        if (s) void s.close().catch(() => {});
                                        return null;
                                    }
                                    openedRef.streamer = s;
                                    if (!s) {
                                        streamerUnsupported = true;
                                        pairAbort.abort();
                                    }
                                    return s;
                                },
                                err => {
                                    pairAbort.abort();
                                    throw err;
                                },
                            );
                            const tprPromise = compileStreamingTopology(
                                modelUri.fsPath,
                                'tpr',
                                readToolOptions(pairAbort.signal),
                            );
                            const [s, compiled] = await Promise.all([streamerPromise, tprPromise]);
                            streamer = s;
                            precompiledTpr = compiled;
                        } catch (err) {
                            cleanupLateStreamer = true;
                            if (openedRef.streamer) await openedRef.streamer.close().catch(() => {});
                            if (streamerUnsupported && !buildAbort.signal.aborted) {
                                streamer = null;
                            } else {
                                throw err;
                            }
                        } finally {
                            buildAbort.signal.removeEventListener('abort', onParentAbort);
                        }
                    } else {
                        streamer = await openStreamer();
                    }

                    if (streamer) {
                        try {
                            if (!isCurrent()) {
                                await streamer.close();
                                return;
                            }
                            let modelWebview: WebviewFile;
                            if (precompiledTpr) {
                                modelWebview = inlineWebviewFile(
                                    precompiledTpr.data,
                                    modelInfo.name,
                                    precompiledTpr.format,
                                    precompiledTpr.binary,
                                );
                            } else if (modelInfo.publicFormat === 'top' || modelInfo.publicFormat === 'tpr') {
                                const compiled = await compileStreamingTopology(
                                    modelUri.fsPath,
                                    modelInfo.publicFormat,
                                    {
                                        ...readToolOptions(buildAbort.signal),
                                        expectedAtomCount: streamer.atomCount,
                                    },
                                );
                                if (!isCurrent()) {
                                    await streamer.close();
                                    return;
                                }
                                modelWebview = inlineWebviewFile(
                                    compiled.data,
                                    modelInfo.name,
                                    compiled.format,
                                    compiled.binary,
                                );
                            } else {
                                modelWebview = this.toWebviewFile(
                                    modelUri,
                                    modelInfo.name,
                                    modelInfo.format,
                                    modelInfo.binary,
                                );
                            }

                            const { token, port, framesUrl } = await this.frameServer.register(streamer);
                            if (!isCurrent()) {
                                await this.frameServer.release(token);
                                return;
                            }
                            this.ensurePortMapping(port);
                            this.activeStreamToken = token;
                            registeredToken = token;
                            const initialFrameCount = Math.max(streamer.frameCount, pendingProgressCount);
                            this.loadingMessage = null;
                            this.resolvedSource = {
                                kind: 'coordinates',
                                streamId: token,
                                model: modelWebview,
                                trajectoryName: trajInfo.name,
                                frameCount: initialFrameCount,
                                atomCount: streamer.atomCount,
                                preloadedFrames: null,
                                framesUrl,
                            };
                            this.postState();
                            return;
                        } catch (err) {
                            await streamer.close().catch(() => {});
                            throw err;
                        }
                    }
                }

                // Fallback for non-local virtual filesystems (e.g. vscode-vfs://).
                let modelWebview: WebviewFile;
                if (modelUri.scheme === 'file' && (modelInfo.publicFormat === 'top' || modelInfo.publicFormat === 'tpr')) {
                    if (modelInfo.publicFormat === 'tpr') {
                        const tpr = await loadGromacsTpr(modelUri.fsPath, readToolOptions(buildAbort.signal));
                        if (!isCurrent()) return;
                        if (tpr.model.format === 'gro') {
                            modelWebview = inlineWebviewFile(tpr.model.data, modelInfo.name, 'gro', false);
                        } else {
                            throw new Error('Virtual trajectories paired with .tpr require GROMACS (gmx) or a local trajectory.');
                        }
                    } else {
                        throw new Error('GROMACS .top topologies require a local .xtc, .trr, .dcd, .nc, or .lammpstrj trajectory.');
                    }
                } else {
                    modelWebview = this.toWebviewFile(modelUri, modelInfo.name, modelInfo.format, modelInfo.binary);
                }
                if (!isCurrent()) return;
                this.loadingMessage = null;
                this.resolvedSource = {
                    kind: 'native',
                    model: modelWebview,
                    coordinates: this.toWebviewFile(trajUri, trajInfo.name, trajInfo.format, trajInfo.binary),
                };
                this.postState();
            } catch (error) {
                if (!isCurrent()) return;
                this.loadingMessage = null;
                this.errorMessage = errorText(error);
                this.resolvedSource = { kind: 'empty' };
                this.postState();
            }
            return;
        }

        if (this.modelEntry && this.modelEntry.info.role === 'structure' && !this.prompt) {
            const { uri, info } = this.modelEntry;
            if (info.publicFormat === 'tpr') {
                if (!isWorkspaceTrusted()) {
                    this.loadingMessage = null;
                    this.errorMessage = UNTRUSTED_TPR_MESSAGE;
                    this.resolvedSource = { kind: 'empty' };
                    this.postState();
                    return;
                }
                if (uri.scheme !== 'file') {
                    this.loadingMessage = null;
                    this.errorMessage = 'GROMACS .tpr files can only be read from a local or remote-host filesystem.';
                    this.resolvedSource = { kind: 'empty' };
                    this.postState();
                    return;
                }
                this.loadingMessage = `Reading ${info.name}…`;
                this.postState();
                try {
                    const loaded = await loadGromacsTpr(uri.fsPath, readToolOptions(buildAbort.signal));
                    if (!isCurrent()) return;
                    const modelFile = inlineWebviewFile(
                        loaded.model.data,
                        info.name,
                        loaded.model.format,
                        loaded.model.binary,
                    );
                    if (loaded.coordinates) {
                        const coordBytes = new Uint8Array(
                            loaded.coordinates.buffer,
                            loaded.coordinates.byteOffset,
                            loaded.coordinates.byteLength,
                        );
                        this.loadingMessage = null;
                        this.resolvedSource = {
                            kind: 'coordinates',
                            streamId: `tpr-${generation}`,
                            model: modelFile,
                            frameCount: 1,
                            atomCount: loaded.atomCount,
                            preloadedFrames: inlineWebviewFile(coordBytes, `${info.name}.coords`, 'float32', true),
                            framesUrl: null,
                        };
                    } else if (loaded.model.format === 'gro') {
                        this.loadingMessage = null;
                        this.resolvedSource = { kind: 'structure', model: modelFile };
                    } else {
                        await this.preparePrompt(uri, info, 'trajectory');
                        if (!isCurrent()) return;
                        this.loadingMessage = null;
                        this.resolvedSource = { kind: 'empty' };
                    }
                    this.postState();
                } catch (error) {
                    if (!isCurrent()) return;
                    this.loadingMessage = null;
                    this.errorMessage = errorText(error);
                    this.resolvedSource = { kind: 'empty' };
                    this.postState();
                }
                return;
            }

            this.loadingMessage = null;
            this.resolvedSource = {
                kind: 'structure',
                model: this.toWebviewFile(uri, info.name, info.format, info.binary),
            };
            this.postState();
            return;
        }

        this.loadingMessage = null;
        this.resolvedSource = { kind: 'empty' };
        this.postState();
    }

    async handleFrameRequest(streamId: string, requestId: string, frame: number): Promise<void> {
        if (this.disposed || streamId !== this.activeStreamToken) return;
        const streamer = this.frameServer.get(streamId);
        if (!streamer) return;
        if (!Number.isSafeInteger(frame) || frame < 0) {
            void this.panel.webview.postMessage({
                type: 'frame-reply',
                streamId,
                requestId,
                frame,
                atomCount: streamer.atomCount,
                error: `Invalid trajectory frame index: ${frame}.`,
            } satisfies HostFrameReplyMessage);
            return;
        }
        try {
            const encoded = await streamer.readCompactFrame(frame);
            if (this.disposed || streamId !== this.activeStreamToken) return;
            const data = new Uint8Array(
                encoded.data.buffer,
                encoded.data.byteOffset,
                encoded.data.byteLength,
            );
            const reply: HostFrameReplyMessage = encoded.encoding === 'uint16'
                ? {
                    type: 'frame-reply',
                    streamId,
                    requestId,
                    frame,
                    atomCount: streamer.atomCount,
                    data,
                    encoding: 'uint16',
                    origin: encoded.origin,
                    scale: encoded.scale,
                }
                : {
                    type: 'frame-reply',
                    streamId,
                    requestId,
                    frame,
                    atomCount: streamer.atomCount,
                    data,
                    encoding: 'float32',
                };
            void this.panel.webview.postMessage(reply);
        } catch (error) {
            if (this.disposed || streamId !== this.activeStreamToken) return;
            const reply: HostFrameReplyMessage = {
                type: 'frame-reply',
                streamId,
                requestId,
                frame,
                atomCount: streamer.atomCount,
                error: errorText(error),
            };
            void this.panel.webview.postMessage(reply);
        }
    }

    private async preparePrompt(
        uri: vscode.Uri,
        info: FileInfo,
        missing: 'model' | 'trajectory',
    ): Promise<void> {
        const dir = parentUri(uri);
        const siblingNames = await listDirectoryFileNames(dir);
        const ranked = rankSiblingCandidates(uri.path, siblingNames, missing);
        this.candidates.clear();
        const promptCandidates: PairingCandidate[] = [];
        for (const [index, candidate] of ranked.entries()) {
            const candidateUri = vscode.Uri.joinPath(dir, candidate.name);
            const candidateInfo = classifyPath(candidate.name, { allowDialogFormats: missing === 'trajectory' });
            if (!candidateInfo) continue;
            const id = `candidate-${index}`;
            this.candidates.set(id, {
                id,
                name: candidate.name,
                stemMatch: candidate.stemMatch,
                uri: candidateUri,
                info: candidateInfo,
            });
            promptCandidates.push({
                id,
                name: candidate.name,
                stemMatch: candidate.stemMatch,
            });
        }
        this.prompt = {
            missing,
            primaryName: info.name,
            candidates: promptCandidates,
        };
    }

    async selectCandidate(id: string): Promise<boolean> {
        const record = this.candidates.get(id);
        if (!record) return false;
        if (record.info.role === 'trajectory') {
            await this.setTrajectory(record.uri, record.info);
        } else {
            await this.setModel(record.uri, record.info);
        }
        return true;
    }

    markReady(): void {
        this.ready = true;
        this.postState();
    }

    postState(): void {
        if (!this.ready || this.disposed) return;
        void this.panel.webview.postMessage({
            type: 'state',
            revision: ++this.revision,
            source: this.resolvedSource,
            prompt: this.prompt,
            error: this.errorMessage,
            loading: this.loadingMessage,
            config: readViewerConfig(),
        });
    }
}

class SessionRegistry {
    private readonly sessions = new Set<ViewerSession>();

    track(session: ViewerSession, onUpdate: () => void): void {
        this.sessions.add(session);
        onUpdate();
        session.panel.onDidChangeViewState(() => onUpdate());
        session.panel.onDidDispose(() => {
            this.sessions.delete(session);
            void session.dispose();
            onUpdate();
        });
    }

    active(): ViewerSession | null {
        for (const session of this.sessions) {
            if (session.panel.active) return session;
        }
        return null;
    }

    broadcastConfig(): void {
        for (const session of this.sessions) {
            session.postState();
        }
    }

    refreshTrustAll(): void {
        for (const session of this.sessions) {
            void session.refreshTrust();
        }
    }

    async disposeAll(): Promise<void> {
        const all = [...this.sessions];
        this.sessions.clear();
        await Promise.all(all.map(s => s.dispose()));
    }
}

async function promptForTrajectoryFile(defaultFolder?: vscode.Uri): Promise<{ uri: vscode.Uri; info: FileInfo } | null> {
    const picked = await vscode.window.showOpenDialog({
        title: 'Select Trajectory File',
        openLabel: 'Load Trajectory',
        canSelectFiles: true,
        canSelectFolders: false,
        canSelectMany: false,
        defaultUri: defaultFolder,
        filters: {
            'Molecular Trajectories': [...TRAJECTORY_DIALOG_EXTENSIONS],
        },
    });
    const uri = picked?.[0];
    if (!uri) return null;
    const info = classifyPath(uri.path, { allowDialogFormats: true });
    if (!info || info.role !== 'trajectory') {
        void vscode.window.showErrorMessage(`Unsupported trajectory file: ${basename(uri.path)}`);
        return null;
    }
    return { uri, info };
}

async function promptForModelFile(defaultFolder?: vscode.Uri): Promise<{ uri: vscode.Uri; info: FileInfo } | null> {
    const picked = await vscode.window.showOpenDialog({
        title: 'Select Topology or Structure File',
        openLabel: 'Select Topology / Structure',
        canSelectFiles: true,
        canSelectFolders: false,
        canSelectMany: false,
        defaultUri: defaultFolder,
        filters: {
            'Topology and Structure Files': [...MODEL_DIALOG_EXTENSIONS],
        },
    });
    const uri = picked?.[0];
    if (!uri) return null;
    const info = classifyPath(uri.path);
    if (!info || (info.role !== 'topology' && info.role !== 'structure')) {
        void vscode.window.showErrorMessage(`Unsupported topology or structure file: ${basename(uri.path)}`);
        return null;
    }
    return { uri, info };
}

export interface ActivateOptions {
    workerScriptPath?: string;
    fallbackStreamerOpener?: FallbackStreamerOpener;
}

export function activate(context: vscode.ExtensionContext, options: ActivateOptions = {}): void {
    const registry = new SessionRegistry();
    const frameServer = new LoopbackFrameServer();
    const defaultWorkerScript = context.extensionUri.scheme === 'file'
        ? vscode.Uri.joinPath(context.extensionUri, 'dist', 'streamer-worker.js').fsPath
        : undefined;
    const streamerPool = new StreamerWorkerPool(
        options.workerScriptPath ?? defaultWorkerScript,
        options.fallbackStreamerOpener,
    );

    function syncContexts() {
        const active = registry.active();
        void vscode.commands.executeCommand('setContext', 'anymol.canOpenAsText', Boolean(active?.canOpenAsText));
        void vscode.commands.executeCommand('setContext', 'anymol.canLoadTrajectory', Boolean(active?.canLoadTrajectory));
        void vscode.commands.executeCommand('setContext', 'anymol.canSelectTopology', Boolean(active?.canSelectTopology));
    }

    syncContexts();

    function wireSessionMessages(session: ViewerSession) {
        session.panel.webview.onDidReceiveMessage((raw: unknown) => {
            if (!raw || typeof raw !== 'object' || !('type' in raw)) return;
            const message = raw as WebviewMessage;
            if (message.type === 'ready') {
                session.markReady();
                return;
            }
            if (message.type === 'select-candidate') {
                void session.selectCandidate(message.id).then(changed => {
                    if (changed) syncContexts();
                });
                return;
            }
            if (message.type === 'frame-request') {
                void session.handleFrameRequest(message.streamId, message.requestId, message.frame);
                return;
            }
            if (message.type === 'pick-file') {
                if (message.missing === 'trajectory') {
                    void pickTrajectoryForSession(session);
                } else {
                    void pickModelForSession(session);
                }
            }
        });
    }

    async function pickTrajectoryForSession(session: ViewerSession): Promise<void> {
        const selected = await promptForTrajectoryFile(session.defaultDialogFolder());
        if (!selected) return;
        await session.setTrajectory(selected.uri, selected.info);
        syncContexts();
    }

    async function pickModelForSession(session: ViewerSession): Promise<void> {
        const selected = await promptForModelFile(session.defaultDialogFolder());
        if (!selected) return;
        await session.setModel(selected.uri, selected.info);
        syncContexts();
    }

    const provider: vscode.CustomReadonlyEditorProvider = {
        openCustomDocument(uri: vscode.Uri): vscode.CustomDocument {
            return { uri, dispose() {} };
        },
        async resolveCustomEditor(
            document: vscode.CustomDocument,
            webviewPanel: vscode.WebviewPanel,
        ): Promise<void> {
            const primaryInfo = classifyPath(document.uri.path, { allowDialogFormats: true });
            const session = new ViewerSession({
                panel: webviewPanel,
                extensionUri: context.extensionUri,
                frameServer,
                streamerPool,
                documentUri: document.uri,
                primaryInfo,
            });
            wireSessionMessages(session);
            registry.track(session, syncContexts);
            webviewPanel.webview.html = buildWebviewHtml(
                webviewPanel.webview,
                context.extensionUri,
                basename(document.uri.path),
            );
            await session.initializeFromDocument(document.uri);
        },
    };

    let cleanupPromise: Promise<void> | null = null;
    const runCleanup = (): Promise<void> => {
        cleanupPromise ??= Promise.all([
            registry.disposeAll(),
            frameServer.dispose(),
            streamerPool.dispose(),
        ]).then(() => {});
        return cleanupPromise;
    };
    activeDeactivateCleanup = runCleanup;

    const trustSub = vscode.workspace.onDidGrantWorkspaceTrust?.(() => {
        registry.refreshTrustAll();
    });
    if (trustSub) context.subscriptions.push(trustSub);

    context.subscriptions.push(
        {
            dispose() {
                return runCleanup();
            },
        },
        vscode.window.registerCustomEditorProvider(VIEW_TYPE, provider, {
            webviewOptions: { retainContextWhenHidden: true },
            supportsMultipleEditorsPerDocument: false,
        }),
        vscode.workspace.onDidChangeConfiguration(event => {
            if (event.affectsConfiguration('anymol')) {
                registry.broadcastConfig();
            }
        }),
        vscode.commands.registerCommand('anymol.openPdb', async () => {
            const input = await vscode.window.showInputBox({
                title: 'Anymol: Open PDB ID',
                prompt: 'Enter a 4-character PDB ID (e.g. 5g53) or extended ID (e.g. pdb_00001qyn)',
                placeHolder: '5g53',
                validateInput: value => validatePdbIdInput(value),
            });
            if (!input) return;
            const id = normalizePdbId(input);
            if (!id) return;

            const title = `PDB ${id.toUpperCase()}`;
            const panel = vscode.window.createWebviewPanel(
                'anymol.pdb',
                title,
                vscode.ViewColumn.Active,
                { enableScripts: true, retainContextWhenHidden: true },
            );
            const session = new ViewerSession({
                panel,
                extensionUri: context.extensionUri,
                frameServer,
                streamerPool,
            });
            wireSessionMessages(session);
            registry.track(session, syncContexts);
            panel.webview.html = buildWebviewHtml(panel.webview, context.extensionUri, title);
            session.initializeWithPdb(id);
        }),
        vscode.commands.registerCommand('anymol.openPair', async (clicked?: vscode.Uri, selected?: vscode.Uri[]) => {
            let modelPick: { uri: vscode.Uri; info: FileInfo } | null = null;
            let trajectoryPick: { uri: vscode.Uri; info: FileInfo } | null = null;

            const pool = selected && selected.length > 0 ? selected : clicked ? [clicked] : [];
            for (const uri of pool) {
                const info = classifyPath(uri.path, { allowDialogFormats: true });
                if (!info) continue;
                if (info.role === 'trajectory' && !trajectoryPick) {
                    trajectoryPick = { uri, info };
                } else if ((info.role === 'topology' || info.role === 'structure') && !modelPick) {
                    modelPick = { uri, info };
                }
            }

            const folder = (modelPick?.uri ?? trajectoryPick?.uri)
                ? parentUri((modelPick?.uri ?? trajectoryPick?.uri)!)
                : vscode.workspace.workspaceFolders?.[0]?.uri;

            if (!modelPick) {
                modelPick = await promptForModelFile(folder);
                if (!modelPick) return;
            }
            if (!trajectoryPick) {
                trajectoryPick = await promptForTrajectoryFile(parentUri(modelPick.uri));
                if (!trajectoryPick) return;
            }

            const title = `${trajectoryPick.info.name} (${modelPick.info.name})`;
            const panel = vscode.window.createWebviewPanel(
                'anymol.pair',
                title,
                vscode.ViewColumn.Active,
                { enableScripts: true, retainContextWhenHidden: true },
            );
            const session = new ViewerSession({
                panel,
                extensionUri: context.extensionUri,
                frameServer,
                streamerPool,
            });
            wireSessionMessages(session);
            registry.track(session, syncContexts);
            panel.webview.html = buildWebviewHtml(panel.webview, context.extensionUri, title);
            await session.initializeWithPair(modelPick, trajectoryPick);
        }),
        vscode.commands.registerCommand('anymol.loadTrajectory', async () => {
            const active = registry.active();
            if (!active || !active.canLoadTrajectory) return;
            await pickTrajectoryForSession(active);
        }),
        vscode.commands.registerCommand('anymol.selectTopology', async () => {
            const active = registry.active();
            if (!active || !active.canSelectTopology) return;
            await pickModelForSession(active);
        }),
        vscode.commands.registerCommand('anymol.openAsText', async () => {
            const uri = registry.active()?.documentUri;
            if (!uri) return;
            await vscode.commands.executeCommand('vscode.openWith', uri, 'default');
        }),
        vscode.commands.registerCommand('anymol.openPreview', async (resource?: vscode.Uri) => {
            const uri = resource ?? vscode.window.activeTextEditor?.document.uri;
            if (!uri) return;
            await vscode.commands.executeCommand('vscode.openWith', uri, VIEW_TYPE);
        }),
    );
}

export async function deactivate(): Promise<void> {
    const cleanup = activeDeactivateCleanup;
    activeDeactivateCleanup = null;
    await cleanup?.();
}
