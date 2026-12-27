// Selection coloring.
import { StructureSelection } from 'molstar/lib/mol-model/structure/query/selection';
import { StructureElement } from 'molstar/lib/mol-model/structure/structure/element';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import { Script } from 'molstar/lib/mol-script/script';
import { StateSelection } from 'molstar/lib/mol-state';
import { Overpaint } from 'molstar/lib/mol-theme/overpaint';
import { Color } from 'molstar/lib/mol-util/color/color';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { NoncovalentContacts } from './noncovalent.ts';
import { deleteCells, selectionExpression } from './selections.ts';
import type { ColorState } from '../types.ts';

const OVERPAINT_TAG = 'overpaint-controls';

export async function clearColoring(plugin: PluginContext) {
    await deleteCells(
        plugin.state.data,
        StateTransforms.Representation.OverpaintStructureRepresentation3DFromBundle,
        StateTransforms.Representation.OverpaintStructureRepresentation3DFromScript,
    );
}

/**
 * Apply selection coloring in a single state commit and return item indices
 * that matched no atoms across all loaded structures.
 */
export async function applyColoring(
    plugin: PluginContext,
    colors: Pick<ColorState, 'items' | 'non_selected_color'>,
): Promise<number[]> {
    // Translate selection scripts before any edit, so a rejected one changes nothing.
    const itemExpressions = colors.items.map(entry => selectionExpression(entry.selection));
    const structures = plugin.managers.structure.hierarchy.current.structures;
    if (!structures.length) return [];

    const state = plugin.state.data;
    const update = state.build();
    for (const transformer of [
        StateTransforms.Representation.OverpaintStructureRepresentation3DFromBundle,
        StateTransforms.Representation.OverpaintStructureRepresentation3DFromScript,
    ]) {
        for (const cell of state.select(StateSelection.Generators.ofTransformer(transformer))) {
            update.delete(cell.transform.ref);
        }
    }

    const matchedAny = colors.items.map(entry => entry.selection === 'all');
    for (const structure of structures) {
        const rootData = structure.cell.obj?.data;
        if (!rootData) continue;
        const rootLayers: Overpaint.Layer<StructureElement.Loci>[] = [];
        if (colors.non_selected_color !== null) {
            const allLoci = StructureElement.Loci.all(rootData);
            if (!StructureElement.Loci.isEmpty(allLoci)) {
                rootLayers.push({ loci: allLoci, color: Color(colors.non_selected_color), clear: false });
            }
        }
        for (let i = 0; i < colors.items.length; i++) {
            const entry = colors.items[i];
            if (entry.selection === 'all') {
                const allLoci = StructureElement.Loci.all(rootData);
                if (!StructureElement.Loci.isEmpty(allLoci)) {
                    rootLayers.push({ loci: allLoci, color: Color(entry.color), clear: false });
                }
                continue;
            }
            const sel = Script.getStructureSelection(itemExpressions[i], rootData);
            if (StructureSelection.isEmpty(sel)) continue;
            matchedAny[i] = true;
            const loci = StructureSelection.toLociWithSourceUnits(sel);
            if (StructureElement.Loci.is(loci) && !StructureElement.Loci.isEmpty(loci)) {
                rootLayers.push({ loci, color: Color(entry.color), clear: false });
            }
        }
        if (!rootLayers.length) continue;

        const components = structure.components.filter(
            c => c.cell.transform.transformer.id !== NoncovalentContacts.id,
        );
        if (!components.length) continue;

        const merged = Overpaint.merge(Overpaint('element-loci', rootLayers));
        for (const component of components) {
            for (const repr of component.representations) {
                const reprStruct = repr.cell.obj?.data?.sourceData;
                if (!reprStruct) continue;
                const filtered = Overpaint.filter(merged, reprStruct) as Overpaint<StructureElement.Loci>;
                if (!filtered.layers.length) continue;
                update.to(repr.cell.transform.ref).apply(
                    StateTransforms.Representation.OverpaintStructureRepresentation3DFromBundle,
                    Overpaint.toBundle(filtered),
                    { tags: OVERPAINT_TAG },
                );
            }
        }
    }

    if (update.editInfo.count) await update.commit({ doNotUpdateCurrent: true });

    const emptyIndices: number[] = [];
    for (let i = 0; i < colors.items.length; i++) {
        if (!matchedAny[i] && colors.items[i].selection !== 'all') emptyIndices.push(i);
    }
    return emptyIndices;
}
