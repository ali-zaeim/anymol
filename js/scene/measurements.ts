// Python measurement requests as calls to Mol*'s measurement manager.
import { PluginCommands } from 'molstar/lib/mol-plugin/commands';
import { StateSelection, StateTransform } from 'molstar/lib/mol-state';
import { MeasurementGroupTag } from 'molstar/lib/mol-plugin-state/manager/structure/measurement';
import type { StructureElement } from 'molstar/lib/mol-model/structure/structure/element';
import type { StructureMeasurementManager } from 'molstar/lib/mol-plugin-state/manager/structure/measurement';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { StateObjectSelector } from 'molstar/lib/mol-state';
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
        const rawTooltip = options.labelParams?.tooltip ?? options.visualParams?.tooltip;
        const rawCustom = options.labelParams?.customText ?? options.visualParams?.customText ?? options.customText;
        if (!(typeof rawTooltip === 'string' && rawTooltip.trim() !== '')
            && typeof rawCustom === 'string' && rawCustom.trim() !== '') {
            options.labelParams = { ...options.labelParams, tooltip: escapeTooltipHtml(rawCustom) };
        }
    }
    return options;
}

/** Apply `visualParams` to a new measurement, for kinds whose add methods take no options. */
async function updateMeasurementRepresentation(
    plugin: PluginContext, result: { representation?: StateObjectSelector } | undefined,
    visualParams: Record<string, any> | undefined,
) {
    if (!result?.representation) return;
    if (!visualParams || Object.keys(visualParams).length === 0) return;

    const state = plugin.state.data;
    const update = state.build();
    update.to(result.representation).update(old => {
        Object.assign(old, visualParams);
    });
    await update.commit({ doNotLogTiming: true });
}

interface MeasurementKind {
    // The selections the measurement takes; all of them when unset.
    count?: number;
    add(manager: StructureMeasurementManager, selections: StructureElement.Loci[], options: Measurement['params']):
        Promise<{ representation?: StateObjectSelector } | undefined>;
}

const MEASUREMENTS = new Map<string, MeasurementKind>([
    ['label', { count: 1, add: (m, [a], options) => m.addLabel(a, options) }],
    ['distance', { count: 2, add: (m, [a, b], options) => m.addDistance(a, b, options) }],
    ['angle', { count: 3, add: (m, [a, b, c], options) => m.addAngle(a, b, c, options) }],
    ['dihedral', { count: 4, add: (m, [a, b, c, d], options) => m.addDihedral(a, b, c, d, options) }],
    // Orientations and planes take no options; their visual is restyled afterwards.
    ['orientation', { add: (m, selections) => m.addOrientation(selections) }],
    ['plane', { add: (m, selections) => m.addPlane(selections) }],
]);

/** Add a measurement of the atoms its selections match; returns point indices that matched no atoms. */
export async function addMeasurement(plugin: PluginContext, measurement: Measurement): Promise<number[]> {
    const manager = plugin.managers.structure.measurement;

    // Python accepts only these types.
    const kind = MEASUREMENTS.get(measurement.type)!;
    const resolved = measurement.selections.map(selection => resolveLoci(plugin, selection));
    const selections = resolved.map(r => r.loci).filter(loci => loci !== null);
    const options = sanitizeMeasurementOptions(measurement.type, measurement.params);

    if (kind.count !== undefined) {
        if (selections.length >= kind.count) await kind.add(manager, selections.slice(0, kind.count), options);
    } else if (selections.length > 0) {
        const result = await kind.add(manager, selections, options);
        await updateMeasurementRepresentation(plugin, result, options.visualParams);
    }
    return resolved.flatMap((r, point) => r.empty ? [point] : []);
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
