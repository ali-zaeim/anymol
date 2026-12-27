import { PluginCommands } from 'molstar/lib/mol-plugin/commands';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { LociLabelProvider } from 'molstar/lib/mol-plugin-state/manager/loci-label';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import { applyCameraState } from './camera.ts';
import { applyColoring } from './coloring.ts';
import { replaceMeasurements } from './measurements.ts';
import { applyInteractions } from './noncovalent.ts';
import type { RepresentationController } from './representations.ts';
import { expressionMatchesNoAtoms, resolveAllLoci, selectionExpression, SelectionScriptError } from './selections.ts';
import { createTooltipProvider } from './tooltips.ts';
import type {
    ColorState,
    Measurement,
    MolstarSelection,
    NormalizedSelection,
    SceneSnapshot,
    ViewportSettings,
} from '../types.ts';
import { errorMessage } from '../utils.ts';
import type { StateEdits } from '../utils.ts';

export const SCENE_PARTS = [
    'representations',
    'colors',
    'tooltips',
    'measurements',
    'interactions',
    'focus',
    'viewport',
    'camera',
] as const;
export type ScenePart = typeof SCENE_PARTS[number];
export type StatefulScenePart = Exclude<ScenePart, 'focus' | 'camera'>;

export type Applied = Record<StatefulScenePart, number>;

export function nothingApplied(): Applied {
    return { representations: 0, colors: 0, tooltips: 0, measurements: 0, interactions: 0, viewport: 0 };
}

export function defaultSceneSnapshot(): SceneSnapshot {
    return {
        representations: { revision: 0, keep_defaults: false, items: [] },
        colors: { revision: 0, items: [], non_selected_color: null },
        tooltips: { revision: 0, items: [] },
        measurements: { revision: 0, items: [] },
        interactions: { revision: 0, items: [] },
        focus: { revision: 0, seq: 0, selections: 'all' },
        camera: { revision: 0, seq: 0, snapshot: {}, duration_ms: 0 },
        viewport: { revision: 0, settings: {} },
    };
}

export interface SceneSession {
    readonly plugin: PluginContext;
    readonly active: boolean;
    readonly representations: RepresentationController;
    readonly applied: Applied;
    focusedRevision: number;
    cameraRevision?: number;
    readonly problems: Map<ScenePart, string[]>;
    activeColors: Pick<ColorState, 'items' | 'non_selected_color'> | null;
    dirtyColors: boolean;
    selectionError: string;
    representationError: string;
    setTooltip(provider: LociLabelProvider | null): void;
    applyViewport?(settings: ViewportSettings): void;
}

const METHODS: Record<ScenePart, string> = {
    representations: 'set_representations',
    colors: 'set_colors',
    tooltips: 'set_tooltips',
    measurements: 'set_measurements',
    interactions: 'set_interactions',
    focus: 'focus',
    viewport: 'set_scene',
    camera: 'set_camera',
};

type PassedSelection = [path: string, selection: NormalizedSelection, expression?: Expression | null];

function toastError(plugin: PluginContext, key: 'selection_error' | 'representation_error', message: string) {
    if (message) {
        PluginCommands.Toast.Show(plugin, {
            key,
            title: key === 'selection_error' ? 'Selection' : 'Representations',
            message: () => message,
        });
    } else {
        PluginCommands.Toast.Hide(plugin, { key });
    }
}

function scriptProblems(error: unknown) {
    if (!(error instanceof SelectionScriptError)) throw error;
    return [error.message];
}

function formatUnmatched(path: string, selection: MolstarSelection[]) {
    const text = JSON.stringify(selection.length === 1 ? selection[0] : selection);
    return `${path} matches no atoms: ${text.length > 120 ? `${text.slice(0, 119)}…` : text}`;
}

function unmatched(plugin: PluginContext, selections: PassedSelection[]) {
    return selections.flatMap(([path, selection, expression]) => {
        if (selection === 'all') return [];
        const expr = expression ?? selectionExpression(selection);
        return expressionMatchesNoAtoms(plugin, expr) ? [formatUnmatched(path, selection)] : [];
    });
}

function measurementPath(item: Measurement, index: number, point: number) {
    return item.selections.length === 1
        ? `measurements[${index}]["selection"]`
        : `measurements[${index}]["selection"][${point}]`;
}

export class Scene {
    private readonly getScene: () => SceneSnapshot;
    private readonly edit: StateEdits;

    constructor(getScene: () => SceneSnapshot, edit: StateEdits) {
        this.getScene = getScene;
        this.edit = edit;
    }

    async load(session: SceneSession) {
        session.problems.clear();
        await this.sync(session);
    }

    async sync(session: SceneSession) {
        await this.applyRepresentations(session);
        if (session.dirtyColors) await this.repaintColors(session);
        await this.applyInteractions(session);
        await this.paintColors(session);
        this.applyViewport(session);
        this.applyCameraOrFocus(session);
        await this.applyMeasurements(session);
        this.applyTooltips(session);
    }

    async change(part: ScenePart, session: SceneSession) {
        if (part === 'representations') {
            await this.applyRepresentations(session);
            if (session.dirtyColors) await this.repaintColors(session);
        } else if (part === 'colors') {
            await this.paintColors(session);
        } else if (part === 'tooltips') {
            this.applyTooltips(session);
        } else if (part === 'measurements') {
            await this.applyMeasurements(session);
        } else if (part === 'interactions') {
            await this.applyInteractions(session);
        } else if (part === 'viewport') {
            this.applyViewport(session);
        } else if (part === 'camera') {
            this.applyCamera(session);
        } else {
            this.applyFocus(session);
        }
    }

    private take<K extends StatefulScenePart>(session: SceneSession, key: K): SceneSnapshot[K] | null {
        const value = this.getScene()[key];
        if (!session.active || !value || value.revision === session.applied[key]) return null;
        session.applied[key] = value.revision;
        return value;
    }

    private report(session: SceneSession, part: ScenePart, problems: string[]) {
        if (!session.active) return;
        session.problems.set(part, problems.map(problem => `${METHODS[part]}: ${problem}`));
        const message = [...session.problems.values()].flat().join('\n');
        if (message === session.selectionError) return;
        session.selectionError = message;
        toastError(session.plugin, 'selection_error', message);
    }

    private setRepresentationError(session: SceneSession, message: string) {
        if (!session.active || message === session.representationError) return;
        session.representationError = message;
        toastError(session.plugin, 'representation_error', message);
    }

    private async editScene(session: SceneSession, part: ScenePart, apply: () => Promise<string[]>) {
        await this.edit(async () => {
            if (!session.active) return;
            let problems: string[];
            try {
                problems = await apply();
            } catch (error) {
                problems = scriptProblems(error);
            }
            this.report(session, part, problems);
        });
    }

    private async applyRepresentations(session: SceneSession) {
        const config = this.take(session, 'representations');
        if (!config) return false;
        const isCurrent = () => session.active && this.getScene().representations === config;
        try {
            const emptyIndices: number[] = [];
            const ready = await this.edit(async () => {
                if (!session.active || !session.plugin.managers.structure.hierarchy.current.structures.length) {
                    return false;
                }
                const expressions = config.items.map(spec => selectionExpression(spec.selection));
                const synced = await session.representations.sync(
                    config,
                    () => session.active,
                    expressions,
                    emptyIndices,
                );
                if (synced && session.activeColors) session.dirtyColors = true;
                return synced;
            });
            if (ready && isCurrent()) {
                this.setRepresentationError(session, '');
                this.report(session, 'representations', emptyIndices.flatMap(index => {
                    const sel = config.items[index].selection;
                    return sel === 'all' ? [] : [formatUnmatched(`representations[${index}]["selection"]`, sel)];
                }));
                return true;
            }
        } catch (error) {
            if (isCurrent()) {
                if (error instanceof SelectionScriptError) {
                    this.setRepresentationError(session, '');
                    this.report(session, 'representations', [error.message]);
                } else {
                    this.setRepresentationError(session, errorMessage(error));
                    this.report(session, 'representations', []);
                }
            }
        }
        return false;
    }

    private async paintColors(session: SceneSession) {
        const colors = this.take(session, 'colors');
        if (!colors) return;
        await this.editScene(session, 'colors', async () => {
            const emptyIndices = await applyColoring(session.plugin, colors);
            session.dirtyColors = false;
            session.activeColors = colors.items.length || colors.non_selected_color !== null
                ? { items: colors.items, non_selected_color: colors.non_selected_color }
                : null;
            return emptyIndices.flatMap(index => {
                const sel = colors.items[index].selection;
                return sel === 'all' ? [] : [formatUnmatched(`colors[${index}]["selection"]`, sel)];
            });
        });
    }

    private async repaintColors(session: SceneSession) {
        if (!session.activeColors || this.getScene().colors.revision !== session.applied.colors) {
            session.dirtyColors = false;
            return;
        }
        await this.edit(async () => {
            if (session.active && session.activeColors) {
                await applyColoring(session.plugin, session.activeColors);
                session.dirtyColors = false;
            }
        });
    }

    private applyCameraOrFocus(session: SceneSession) {
        if (!session.active) return;
        const scene = this.getScene();
        const focus = scene.focus;
        const camera = scene.camera;
        const focusPending = Boolean(focus?.revision && focus.revision !== session.focusedRevision);
        const cameraPending = Boolean(
            camera?.revision
            && camera.revision !== (session.cameraRevision ?? 0)
            && Object.keys(camera.snapshot || {}).length > 0,
        );
        if (!focusPending && !cameraPending) return;
        if (focusPending && cameraPending) {
            const focusOrder = focus.seq ?? focus.revision;
            const cameraOrder = camera.seq ?? camera.revision;
            if (cameraOrder >= focusOrder) {
                session.focusedRevision = focus.revision;
                this.applyCamera(session);
            } else {
                session.cameraRevision = camera.revision;
                this.applyFocus(session);
            }
        } else if (cameraPending) {
            this.applyCamera(session);
        } else {
            this.applyFocus(session);
        }
    }

    private applyCamera(session: SceneSession) {
        const camera = this.getScene().camera;
        if (!camera?.revision || camera.revision === (session.cameraRevision ?? 0) || !session.active) return;
        session.cameraRevision = camera.revision;
        if (!camera.snapshot || !Object.keys(camera.snapshot).length) return;
        applyCameraState(session.plugin, camera.snapshot, camera.duration_ms ?? 0);
    }

    private applyViewport(session: SceneSession) {
        const viewport = this.take(session, 'viewport');
        if (!viewport) return;
        session.applyViewport?.(viewport.settings ?? {});
    }

    private applyFocus(session: SceneSession) {
        const focus = this.getScene().focus;
        if (!focus.revision || focus.revision === session.focusedRevision || !session.active) return;
        session.focusedRevision = focus.revision;
        let problems: string[] = [];
        try {
            const { lociList, empty } = resolveAllLoci(session.plugin, focus.selections);
            if (lociList.length) {
                session.plugin.managers.camera.focusLoci(
                    lociList.length === 1 ? lociList[0] : lociList,
                    { durationMs: 250 },
                );
            } else if (empty && focus.selections !== 'all') {
                problems = [formatUnmatched('selection', focus.selections)];
            }
        } catch (error) {
            problems = scriptProblems(error);
        }
        this.report(session, 'focus', problems);
    }

    private async applyMeasurements(session: SceneSession) {
        const measurements = this.take(session, 'measurements');
        if (!measurements) return;
        await this.editScene(session, 'measurements', async () => {
            const problems: string[] = [];
            await replaceMeasurements(
                session.plugin,
                measurements.items,
                () => session.active,
                (index, item, emptyPoints) => {
                    for (const point of emptyPoints) {
                        const sel = item.selections[point];
                        if (sel !== 'all') problems.push(formatUnmatched(measurementPath(item, index, point), sel));
                    }
                },
                error => {
                    problems.push(...scriptProblems(error));
                },
            );
            return problems;
        });
    }

    private async applyInteractions(session: SceneSession) {
        const interactions = this.take(session, 'interactions');
        if (!interactions) return;
        await this.editScene(session, 'interactions', async () => {
            const compiled = await applyInteractions(session.plugin, interactions.items, () => session.active);
            return unmatched(session.plugin, interactions.items.flatMap((item, index): PassedSelection[] => [
                [`interactions[${index}]["selection"]`, item.selection, compiled[index].selection],
                [`interactions[${index}]["partner"]`, item.partner, compiled[index].partner],
            ]));
        });
    }

    private applyTooltips(session: SceneSession) {
        const tooltips = this.take(session, 'tooltips');
        if (!tooltips) return;
        let problems: string[];
        try {
            const expressions = tooltips.items.map(entry => selectionExpression(entry.selection));
            session.setTooltip(createTooltipProvider(tooltips.items, expressions));
            problems = unmatched(session.plugin, tooltips.items.map(
                (entry, index) => [`tooltips[${index}]["selection"]`, entry.selection, expressions[index]],
            ));
        } catch (error) {
            problems = scriptProblems(error);
        }
        this.report(session, 'tooltips', problems);
    }
}
