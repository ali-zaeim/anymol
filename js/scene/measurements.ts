// Python measurement requests as calls to Mol*'s measurement manager.
import { StructureElement } from 'molstar/lib/mol-model/structure/structure/element';
import { MeasurementGroupTag } from 'molstar/lib/mol-plugin-state/manager/structure/measurement';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import { PluginCommands } from 'molstar/lib/mol-plugin/commands';
import { StateSelection, StateTransform } from 'molstar/lib/mol-state';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { StateBuilder, StateTransformer } from 'molstar/lib/mol-state';
import { resolveLoci } from './selections.ts';
import { escapeTooltipHtml } from './tooltips.ts';
import type { Measurement } from '../types.ts';

function sanitizeMeasurementOptions(type: string, rawOptions: Measurement['params']): Measurement['params'] {
    const options: Record<string, any> = { ...rawOptions };
    for (const group of ['labelParams', 'lineParams', 'visualParams'] as const) {
        if (options[group] && typeof options[group] === 'object') {
            options[group] = { ...options[group] };
            if (typeof options[group].unitLabel === 'string') {
                options[group].unitLabel = options[group].unitLabel.replace(/[<>]/g, '');
            }
            if (typeof options[group].tooltip === 'string' && options[group].tooltip.trim() !== '') {
                options[group].tooltip = escapeTooltipHtml(options[group].tooltip);
            }
        }
    }
    if (type === 'label') {
        if (options.visualParams && typeof options.visualParams === 'object'
            && !(typeof options.visualParams.tooltip === 'string' && options.visualParams.tooltip.trim() !== '')) {
            delete options.visualParams.tooltip;
        }
        if (options.labelParams && typeof options.labelParams === 'object'
            && !(typeof options.labelParams.tooltip === 'string' && options.labelParams.tooltip.trim() !== '')) {
            delete options.labelParams.tooltip;
        }
        const rawTooltip = options.visualParams?.tooltip ?? options.labelParams?.tooltip;
        const rawCustom = options.visualParams?.customText ?? options.labelParams?.customText ?? options.customText;
        if (!(typeof rawTooltip === 'string' && rawTooltip.trim() !== '')
            && typeof rawCustom === 'string' && rawCustom.trim() !== '') {
            options.labelParams = { ...options.labelParams, tooltip: escapeTooltipHtml(rawCustom) };
        }
    }
    return options;
}

interface MeasurementSpec {
    count?: number;
    keys: readonly string[];
    withGroupId?: boolean;
    label: string;
    transformer: StateTransformer;
    params(
        options: Measurement['params'],
        defaults: PluginContext['managers']['structure']['measurement']['state']['options'],
    ): Record<string, any> | undefined;
}

const MEASUREMENTS = new Map<string, MeasurementSpec>([
    ['label', {
        count: 1,
        keys: ['a'],
        label: 'Label',
        transformer: StateTransforms.Representation.StructureSelectionsLabel3D,
        params: (options, defaults) => ({
            textColor: defaults.textColor,
            ...options.labelParams,
            ...options.visualParams,
        }),
    }],
    ['distance', {
        count: 2,
        keys: ['a', 'b'],
        withGroupId: true,
        label: 'Distance',
        transformer: StateTransforms.Representation.StructureSelectionsDistance3D,
        params: (options, defaults) => ({
            customText: options.customText || '',
            unitLabel: defaults.distanceUnitLabel,
            textColor: defaults.textColor,
            ...options.lineParams,
            ...options.labelParams,
            ...options.visualParams,
        }),
    }],
    ['angle', {
        count: 3,
        keys: ['a', 'b', 'c'],
        label: 'Angle',
        transformer: StateTransforms.Representation.StructureSelectionsAngle3D,
        params: (options, defaults) => ({
            customText: options.customText || '',
            textColor: defaults.textColor,
            ...options.lineParams,
            ...options.labelParams,
            ...options.visualParams,
        }),
    }],
    ['dihedral', {
        count: 4,
        keys: ['a', 'b', 'c', 'd'],
        label: 'Dihedral',
        transformer: StateTransforms.Representation.StructureSelectionsDihedral3D,
        params: (options, defaults) => ({
            customText: options.customText || '',
            textColor: defaults.textColor,
            ...options.lineParams,
            ...options.labelParams,
            ...options.visualParams,
        }),
    }],
    ['orientation', {
        keys: [],
        label: 'Orientation',
        transformer: StateTransforms.Representation.StructureSelectionsOrientation3D,
        params: options => (options.visualParams && Object.keys(options.visualParams).length > 0
            ? options.visualParams
            : undefined),
    }],
    ['plane', {
        keys: [],
        label: 'Plane',
        transformer: StateTransforms.Representation.StructureSelectionsPlane3D,
        params: options => (options.visualParams && Object.keys(options.visualParams).length > 0
            ? options.visualParams
            : undefined),
    }],
]);

function appendMeasurement(
    plugin: PluginContext,
    getGroup: () => StateBuilder.To<any>,
    measurement: Measurement,
): number[] {
    // Python accepts only these types.
    const spec = MEASUREMENTS.get(measurement.type)!;
    const resolved = measurement.selections.map(selection => resolveLoci(plugin, selection));
    const locis = resolved.map(r => r.loci).filter((loci): loci is StructureElement.Loci => loci !== null);
    const options = sanitizeMeasurementOptions(measurement.type, measurement.params);

    const points = spec.count !== undefined
        ? (locis.length >= spec.count ? locis.slice(0, spec.count) : [])
        : locis;

    if (points.length > 0) {
        const selections: { key: string; groupId?: string; ref: string; bundle: StructureElement.Bundle }[] = [];
        const dependsOn: string[] = [];
        const seen = new Set<string>();
        let valid = true;
        for (let i = 0; i < points.length; i++) {
            const cell = plugin.helpers.substructureParent.get(points[i].structure);
            if (!cell) {
                if (spec.count !== undefined) {
                    valid = false;
                    break;
                }
                continue;
            }
            const ref = cell.transform.ref;
            if (!seen.has(ref)) {
                seen.add(ref);
                dependsOn.push(ref);
            }
            const key = spec.keys[i] ?? `l${i}`;
            selections.push({
                key,
                ...(spec.withGroupId ? { groupId: key } : {}),
                ref,
                bundle: StructureElement.Bundle.fromLoci(points[i]),
            });
        }
        if (valid && selections.length > 0) {
            const defaults = plugin.managers.structure.measurement.state.options;
            const selection = getGroup().apply(
                StateTransforms.Model.MultiStructureSelectionFromBundle,
                { selections, isTransitive: true, label: spec.label },
                { dependsOn, ...(options.selectionTags ? { tags: options.selectionTags } : {}) },
            );
            selection.apply(
                spec.transformer,
                spec.params(options, defaults),
                options.reprTags ? { tags: options.reprTags } : undefined,
            );
        }
    }

    return resolved.flatMap((r, point) => r.empty ? [point] : []);
}

function measurementGroupGetter(plugin: PluginContext, update: StateBuilder.Root) {
    let group: StateBuilder.To<any> | null = null;
    return () => {
        if (group) return group;
        const groupRef = StateSelection.findTagInSubtree(plugin.state.data.tree, StateTransform.RootRef, MeasurementGroupTag);
        group = groupRef
            ? update.to(groupRef)
            : update.toRoot().group(StateTransforms.Misc.CreateGroup, { label: 'Measurements' }, { tags: MeasurementGroupTag });
        return group;
    };
}

/** Add a measurement of the atoms its selections match; returns point indices that matched no atoms. */
export async function addMeasurement(plugin: PluginContext, measurement: Measurement): Promise<number[]> {
    const state = plugin.state.data;
    const update = state.build();
    const emptyPoints = appendMeasurement(plugin, measurementGroupGetter(plugin, update), measurement);
    if (update.editInfo.count) {
        await PluginCommands.State.Update(plugin, { state, tree: update, options: { doNotLogTiming: true } });
    }
    return emptyPoints;
}

/** Replace all measurements inside a single Mol* data transaction and batched state commit. */
export async function replaceMeasurements(
    plugin: PluginContext,
    items: Measurement[],
    isActive: () => boolean,
    onResult: (index: number, item: Measurement, emptyPoints: number[]) => void,
    onError: (error: unknown) => void,
) {
    await plugin.dataTransaction(async () => {
        await clearMeasurements(plugin);
        if (!items.length || !isActive()) return;
        const state = plugin.state.data;
        const update = state.build();
        const getGroup = measurementGroupGetter(plugin, update);
        for (const [index, item] of items.entries()) {
            if (!isActive()) break;
            try {
                const emptyPoints = appendMeasurement(plugin, getGroup, item);
                onResult(index, item, emptyPoints);
            } catch (error) {
                onError(error);
            }
        }
        if (update.editInfo.count && isActive()) {
            await PluginCommands.State.Update(plugin, { state, tree: update, options: { doNotLogTiming: true } });
        }
    }, { rethrowErrors: true });
}

/** Remove Mol*'s measurement group, which holds measurements from Python and the Mol* UI alike. */
export async function clearMeasurements(plugin: PluginContext) {
    const state = plugin.state.data;
    const groupRef = StateSelection.findTagInSubtree(
        state.tree,
        StateTransform.RootRef,
        MeasurementGroupTag,
    );
    if (!groupRef) return;
    await PluginCommands.State.RemoveObject(plugin, {
        state,
        ref: groupRef,
        removeParentGhosts: true,
    });
}
