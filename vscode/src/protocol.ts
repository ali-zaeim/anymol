// Message protocol between the VS Code extension host and viewer webviews.

export interface WebviewFile {
    readonly url: string;
    readonly name: string;
    readonly format: string;
    readonly binary: boolean;
    readonly data?: Uint8Array;
}

export type HostSource =
    | { readonly kind: 'empty' }
    | { readonly kind: 'pdb'; readonly id: string }
    | { readonly kind: 'structure'; readonly model: WebviewFile }
    | { readonly kind: 'native'; readonly model: WebviewFile; readonly coordinates: WebviewFile }
    | {
        readonly kind: 'coordinates';
        readonly streamId: string;
        readonly model: WebviewFile;
        readonly trajectoryName?: string;
        readonly frameCount: number;
        readonly atomCount: number;
        readonly preloadedFrames: WebviewFile | null;
        readonly framesUrl: string | null;
    };

export interface PairingCandidate {
    readonly id: string;
    readonly name: string;
    readonly stemMatch: boolean;
}

export interface PairingPrompt {
    readonly missing: 'model' | 'trajectory';
    readonly primaryName: string;
    readonly candidates: readonly PairingCandidate[];
}

export interface ViewerConfig {
    readonly showPanels: boolean;
    readonly controls: boolean;
    readonly background: 'theme' | 'molstar' | number;
}

export interface HostStateMessage {
    readonly type: 'state';
    readonly revision: number;
    readonly source: HostSource;
    readonly prompt: PairingPrompt | null;
    readonly error: string | null;
    readonly loading: string | null;
    readonly config: ViewerConfig;
}

export interface HostFrameReplyMessage {
    readonly type: 'frame-reply';
    readonly streamId: string;
    readonly requestId: string;
    readonly frame: number;
    readonly atomCount: number;
    readonly data?: Uint8Array;
    readonly encoding?: 'float32' | 'uint16';
    readonly origin?: [number, number, number];
    readonly scale?: number;
    readonly error?: string;
}

export interface HostStreamProgressMessage {
    readonly type: 'stream-progress';
    readonly streamId: string;
    readonly frameCount: number;
}

export type HostMessage = HostStateMessage | HostFrameReplyMessage | HostStreamProgressMessage;

export type WebviewMessage =
    | { readonly type: 'ready' }
    | { readonly type: 'pick-file'; readonly missing: 'model' | 'trajectory' }
    | { readonly type: 'select-candidate'; readonly id: string }
    | {
        readonly type: 'frame-request';
        readonly streamId: string;
        readonly requestId: string;
        readonly frame: number;
    };
