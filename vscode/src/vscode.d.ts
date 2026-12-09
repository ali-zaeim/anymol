// Ambient declarations for the subset of the VS Code Extension API used by Anymol.
declare module 'vscode' {
    export type Thenable<T> = PromiseLike<T>;

    export interface Disposable {
        dispose(): unknown;
    }

    export type Event<T> = (
        listener: (e: T) => unknown,
        thisArgs?: unknown,
        disposables?: Disposable[],
    ) => Disposable;

    export interface CancellationToken {
        readonly isCancellationRequested: boolean;
        readonly onCancellationRequested: Event<unknown>;
    }

    export class Uri {
        readonly scheme: string;
        readonly authority: string;
        readonly path: string;
        readonly query: string;
        readonly fragment: string;
        readonly fsPath: string;
        with(change: {
            scheme?: string;
            authority?: string;
            path?: string;
            query?: string;
            fragment?: string;
        }): Uri;
        toString(skipEncoding?: boolean): string;
        static file(path: string): Uri;
        static parse(value: string, strict?: boolean): Uri;
        static joinPath(base: Uri, ...pathSegments: string[]): Uri;
    }

    export type ColorThemeKindValue = 1 | 2 | 3 | 4;
    export const ColorThemeKind: {
        readonly Light: 1;
        readonly Dark: 2;
        readonly HighContrast: 3;
        readonly HighContrastLight: 4;
    };

    export interface ColorTheme {
        readonly kind: ColorThemeKindValue;
    }

    export type ViewColumnValue = -1 | -2 | 1 | 2 | 3;
    export const ViewColumn: {
        readonly Active: -1;
        readonly Beside: -2;
        readonly One: 1;
        readonly Two: 2;
        readonly Three: 3;
    };

    export type FileTypeValue = 0 | 1 | 2 | 64;
    export const FileType: {
        readonly Unknown: 0;
        readonly File: 1;
        readonly Directory: 2;
        readonly SymbolicLink: 64;
    };

    export interface WebviewPortMapping {
        readonly webviewPort: number;
        readonly extensionHostPort: number;
    }

    export interface WebviewOptions {
        readonly enableScripts?: boolean;
        readonly localResourceRoots?: readonly Uri[];
        readonly portMapping?: readonly WebviewPortMapping[];
    }

    export interface WebviewPanelOptions {
        readonly retainContextWhenHidden?: boolean;
        readonly enableFindWidget?: boolean;
    }

    export interface Webview {
        options: WebviewOptions;
        html: string;
        readonly cspSource: string;
        onDidReceiveMessage: Event<unknown>;
        postMessage(message: unknown): Thenable<boolean>;
        asWebviewUri(localResource: Uri): Uri;
    }

    export interface WebviewPanelOnDidChangeViewStateEvent {
        readonly webviewPanel: WebviewPanel;
    }

    export interface WebviewPanel {
        readonly viewType: string;
        title: string;
        readonly webview: Webview;
        readonly active: boolean;
        readonly visible: boolean;
        readonly viewColumn?: number;
        readonly onDidDispose: Event<void>;
        readonly onDidChangeViewState: Event<WebviewPanelOnDidChangeViewStateEvent>;
        reveal(viewColumn?: number, preserveFocus?: boolean): void;
        dispose(): unknown;
    }

    export interface CustomDocument {
        readonly uri: Uri;
        dispose(): void;
    }

    export interface CustomDocumentOpenContext {
        readonly backupId?: string;
        readonly untitledDocumentData?: Uint8Array;
    }

    export interface CustomReadonlyEditorProvider<T extends CustomDocument = CustomDocument> {
        openCustomDocument(
            uri: Uri,
            openContext: CustomDocumentOpenContext,
            token: CancellationToken,
        ): Thenable<T> | T;
        resolveCustomEditor(
            document: T,
            webviewPanel: WebviewPanel,
            token: CancellationToken,
        ): Thenable<void> | void;
    }

    export interface OpenDialogOptions {
        defaultUri?: Uri;
        openLabel?: string;
        canSelectFiles?: boolean;
        canSelectFolders?: boolean;
        canSelectMany?: boolean;
        filters?: Record<string, string[]>;
        title?: string;
    }

    export interface InputBoxOptions {
        title?: string;
        prompt?: string;
        placeHolder?: string;
        value?: string;
        ignoreFocusOut?: boolean;
        validateInput?(value: string): string | undefined | null | Thenable<string | undefined | null>;
    }

    export interface WorkspaceFolder {
        readonly uri: Uri;
        readonly name: string;
        readonly index: number;
    }

    export interface WorkspaceConfiguration {
        get<T>(section: string): T | undefined;
        get<T>(section: string, defaultValue: T): T;
        inspect?<T>(section: string): {
            key: string;
            defaultValue?: T;
            globalValue?: T;
            globalRemoteValue?: T;
            workspaceValue?: T;
            workspaceFolderValue?: T;
        } | undefined;
    }

    export interface ConfigurationChangeEvent {
        affectsConfiguration(section: string): boolean;
    }

    export interface FileSystem {
        readDirectory(uri: Uri): Thenable<[string, number][]>;
    }

    export interface TextDocument {
        readonly uri: Uri;
    }

    export interface TextEditor {
        readonly document: TextDocument;
    }

    export namespace workspace {
        export const fs: FileSystem;
        export const isTrusted: boolean | undefined;
        export const onDidGrantWorkspaceTrust: Event<void> | undefined;
        export const workspaceFolders: readonly WorkspaceFolder[] | undefined;
        export function getConfiguration(section?: string): WorkspaceConfiguration;
        export const onDidChangeConfiguration: Event<ConfigurationChangeEvent>;
    }

    export namespace window {
        export const activeColorTheme: ColorTheme;
        export const activeTextEditor: TextEditor | undefined;
        export function registerCustomEditorProvider<T extends CustomDocument>(
            viewType: string,
            provider: CustomReadonlyEditorProvider<T>,
            options?: {
                readonly webviewOptions?: WebviewPanelOptions;
                readonly supportsMultipleEditorsPerDocument?: boolean;
            },
        ): Disposable;
        export function createWebviewPanel(
            viewType: string,
            title: string,
            showOptions: number,
            options?: WebviewPanelOptions & WebviewOptions,
        ): WebviewPanel;
        export function showOpenDialog(options?: OpenDialogOptions): Thenable<Uri[] | undefined>;
        export function showInputBox(options?: InputBoxOptions): Thenable<string | undefined>;
        export function showErrorMessage(message: string, ...items: string[]): Thenable<string | undefined>;
        export function showInformationMessage(message: string, ...items: string[]): Thenable<string | undefined>;
    }

    export namespace commands {
        export function registerCommand(
            command: string,
            callback: (...args: any[]) => unknown,
            thisArg?: unknown,
        ): Disposable;
        export function executeCommand<T = unknown>(command: string, ...rest: unknown[]): Thenable<T>;
    }

    export interface ExtensionContext {
        readonly subscriptions: Disposable[];
        readonly extensionUri: Uri;
    }
}
