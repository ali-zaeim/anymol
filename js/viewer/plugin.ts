// Mol* UI construction, fullscreen integration, and pointer handling in notebook shadow roots.
import { createRoot } from 'react-dom/client';
import { PluginConfig } from 'molstar/lib/mol-plugin/config';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { PluginLayoutStateProps } from 'molstar/lib/mol-plugin/layout';
import { createPluginUI } from 'molstar/lib/mol-plugin-ui';
import { DefaultPluginUISpec } from 'molstar/lib/mol-plugin-ui/spec';
import { sanitizeHighlightHtml } from '../scene/tooltips.ts';

type FullscreenDocument = Document & {
    webkitFullscreenEnabled?: boolean;
    webkitFullscreenElement?: Element | null;
    webkitExitFullscreen?: () => Promise<void> | void;
};

type FullscreenElement = HTMLElement & {
    webkitRequestFullscreen?: () => Promise<void> | void;
};

interface EditableLayout {
    state: PluginLayoutStateProps;
    events: { updated: { next(value: undefined): void } };
    setProps(props: Partial<PluginLayoutStateProps>): void;
    updateProps(state: Partial<PluginLayoutStateProps>): void;
}

export interface CreatePluginOptions {
    /** Container element to target with native Fullscreen API instead of Mol*'s fixed-layout expand. */
    fullscreenTarget?: HTMLElement;
}

function canFullscreen(target: HTMLElement | undefined): boolean {
    if (!target) return false;
    const doc = target.ownerDocument as FullscreenDocument;
    const el = target as FullscreenElement;
    const enabled = doc.fullscreenEnabled ?? doc.webkitFullscreenEnabled ?? true;
    return Boolean(enabled && (typeof el.requestFullscreen === 'function' || typeof el.webkitRequestFullscreen === 'function'));
}

function getFullscreenElement(target: HTMLElement): Element | null {
    const root = target.getRootNode();
    if (typeof ShadowRoot !== 'undefined' && root instanceof ShadowRoot && 'fullscreenElement' in root) {
        return root.fullscreenElement;
    }
    const doc = target.ownerDocument as FullscreenDocument;
    return doc.fullscreenElement ?? doc.webkitFullscreenElement ?? null;
}

function isTargetFullscreen(target: HTMLElement): boolean {
    return getFullscreenElement(target) === target;
}

function requestTargetFullscreen(target: HTMLElement): Promise<void> | null {
    const el = target as FullscreenElement;
    if (typeof el.requestFullscreen === 'function') {
        return Promise.resolve(el.requestFullscreen());
    }
    if (typeof el.webkitRequestFullscreen === 'function') {
        el.webkitRequestFullscreen();
        return null;
    }
    return Promise.resolve();
}

function exitTargetFullscreen(target: HTMLElement): Promise<void> | null {
    if (!isTargetFullscreen(target)) return null;
    const doc = target.ownerDocument as FullscreenDocument;
    if (typeof doc.exitFullscreen === 'function') {
        return Promise.resolve(doc.exitFullscreen());
    }
    if (typeof doc.webkitExitFullscreen === 'function') {
        doc.webkitExitFullscreen();
        return null;
    }
    return null;
}

/**
 * Route Mol*'s fullscreen toggle to native Element Fullscreen on `target`.
 *
 * Mol*'s default expand button mutates `document.body.style` and relies on `position: fixed`,
 * which gets clipped or trapped inside notebook cells (marimo, Jupyter), and its fullscreen
 * option fullscreens `document.body` instead of the viewer. Native element fullscreen promotes
 * `target` into the browser's top layer without touching `document.body`, and avoids exiting an
 * ancestor fullscreen (such as marimo's cell fullscreen) when unrelated layout controls toggle.
 */
export function bindElementFullscreen(
    plugin: Pick<PluginContext, 'layout'>,
    target: HTMLElement,
): () => void {
    const layout = plugin.layout as unknown as EditableLayout;
    const doc = target.ownerDocument;
    let disposed = false;

    const syncFullscreenState = () => {
        if (disposed) return;
        const active = isTargetFullscreen(target);
        if (layout.state.expandToFullscreen !== active) {
            layout.setProps({ expandToFullscreen: active });
            layout.events.updated.next(undefined);
        }
    };

    const originalUpdateProps = layout.updateProps.bind(layout);
    layout.updateProps = (state: Partial<PluginLayoutStateProps>) => {
        const requested = state.expandToFullscreen;
        const nextState = { ...state };
        delete nextState.expandToFullscreen;
        delete nextState.isExpanded;

        if (Object.keys(nextState).length > 0) {
            layout.setProps(nextState);
        }

        if (typeof requested === 'boolean') {
            if (requested) {
                layout.setProps({ expandToFullscreen: true });
                if (!isTargetFullscreen(target)) {
                    const pending = requestTargetFullscreen(target);
                    if (pending) {
                        void pending.then(syncFullscreenState, syncFullscreenState);
                    }
                }
            } else {
                layout.setProps({ expandToFullscreen: false });
                const pending = exitTargetFullscreen(target);
                if (pending) {
                    void pending.then(syncFullscreenState, syncFullscreenState);
                }
            }
        }

        layout.events.updated.next(undefined);
    };

    const listenerTargets: EventTarget[] = [doc, target];
    for (const listenerTarget of listenerTargets) {
        listenerTarget.addEventListener('fullscreenchange', syncFullscreenState);
        listenerTarget.addEventListener('webkitfullscreenchange', syncFullscreenState);
    }

    syncFullscreenState();

    return () => {
        disposed = true;
        for (const listenerTarget of listenerTargets) {
            listenerTarget.removeEventListener('fullscreenchange', syncFullscreenState);
            listenerTarget.removeEventListener('webkitfullscreenchange', syncFullscreenState);
        }
        layout.updateProps = originalUpdateProps;
        const pending = exitTargetFullscreen(target);
        if (pending) void pending.catch(() => {});
    };
}

/** Create the Mol* plugin UI in `element`, with its panels shown or hidden. */
export async function createPlugin(
    element: HTMLElement,
    showPanels: boolean,
    options?: CreatePluginOptions,
) {
    let root: ReturnType<typeof createRoot> | null = null;
    const defaultSpec = DefaultPluginUISpec();
    const fullscreenTarget = options?.fullscreenTarget;
    const config = fullscreenTarget
        ? [
            ...(defaultSpec.config ?? []),
            [PluginConfig.Viewport.ShowExpand, false] as [typeof PluginConfig.Viewport.ShowExpand, unknown],
            [
                PluginConfig.Viewport.ShowToggleFullscreen,
                canFullscreen(fullscreenTarget),
            ] as [typeof PluginConfig.Viewport.ShowToggleFullscreen, unknown],
        ]
        : defaultSpec.config;

    const plugin = await createPluginUI({
        target: element,
        render(component, target) {
            root ??= createRoot(target);
            root.render(component);
        },
        spec: {
            ...defaultSpec,
            config,
            layout: {
                initial: {
                    showControls: showPanels,
                    // Mol*'s default, "outside", puts the panels beyond the widget, which clips them.
                    controlsDisplay: 'reactive',
                },
            },
        },
    });
    const lociLabels = plugin.managers?.lociLabels as unknown as { getLabels?: () => string[] } | undefined;
    if (lociLabels && typeof lociLabels.getLabels === 'function') {
        const rawGetLabels = lociLabels.getLabels.bind(lociLabels);
        lociLabels.getLabels = () => rawGetLabels().map(label => sanitizeHighlightHtml(String(label)));
    }
    const unbindFullscreen = fullscreenTarget ? bindElementFullscreen(plugin, fullscreenTarget) : null;
    const dispose = plugin.dispose.bind(plugin);
    plugin.dispose = options => {
        unbindFullscreen?.();
        if (plugin.layout?.state?.isExpanded) {
            plugin.layout.setProps({ isExpanded: false });
        }
        dispose(options);
        root?.unmount();
        root = null;
    };
    return plugin;
}

function inShadowRoot(node: Node) {
    return typeof ShadowRoot !== 'undefined' && node.getRootNode() instanceof ShadowRoot;
}

/** Retarget pointer events when the widget runs inside a shadow root. */
export function retargetShadowPointerEvents(el: HTMLElement, host: HTMLElement) {
    let canvas: HTMLCanvasElement | null = null;
    let listening = false;
    function retarget(event: MouseEvent) {
        if (!inShadowRoot(host)) return;
        if (!canvas?.isConnected) canvas = host.querySelector("canvas");
        if (!canvas) return;
        if (event.composedPath().includes(canvas)) {
            Object.defineProperty(event, "target", {
                get: () => canvas,
                configurable: true,
            });
        }
    }
    function ensureAttached() {
        if (listening || !inShadowRoot(el)) return;
        listening = true;
        window.addEventListener("mousemove", retarget, true);
        window.addEventListener("mouseup", retarget, true);
    }
    ensureAttached();
    host.addEventListener("mouseenter", ensureAttached);
    host.addEventListener("mousedown", ensureAttached);
    return {
        dispose() {
            host.removeEventListener("mouseenter", ensureAttached);
            host.removeEventListener("mousedown", ensureAttached);
            if (listening) {
                listening = false;
                window.removeEventListener("mousemove", retarget, true);
                window.removeEventListener("mouseup", retarget, true);
            }
        },
    };
}
