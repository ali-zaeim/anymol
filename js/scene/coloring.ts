// Selection coloring.
import { StructureSelection } from 'molstar/lib/mol-model/structure/query/selection';
import { setStructureOverpaint } from 'molstar/lib/mol-plugin-state/helpers/structure-overpaint';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import { Script } from 'molstar/lib/mol-script/script';
import { Color } from 'molstar/lib/mol-util/color/color';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { NoncovalentContacts } from './noncovalent.ts';
import { deleteCells, selectionExpression } from './selections.ts';
import type { ColorState } from '../types.ts';

export async function clearColoring(plugin: PluginContext) {
    await deleteCells(
        plugin.state.data,
        StateTransforms.Representation.OverpaintStructureRepresentation3DFromBundle,
        StateTransforms.Representation.OverpaintStructureRepresentation3DFromScript,
    );
}

export async function applyColoring(plugin: PluginContext, colors: Pick<ColorState, 'items' | 'non_selected_color'>) {
    const itemExpressions = colors.items.map(entry => selectionExpression(entry.selection));
    const structures = plugin.managers.structure.hierarchy.current.structures;
    if (!structures.length) return itemExpressions;

    const layers = [
        ...(colors.non_selected_color === null ? [] : [{
            expression: selectionExpression('all'),
            color: Color(colors.non_selected_color),
        }]),
        ...colors.items.map((entry, index) => ({
            expression: itemExpressions[index],
            color: Color(entry.color),
        })),
    ];
    await clearColoring(plugin);
    for (const { expression, color } of layers) {
        for (const structure of structures) {
            const components = structure.components.filter(
                c => c.cell.transform.transformer.id !== NoncovalentContacts.id,
            );
            if (!components.length) continue;
            await setStructureOverpaint(
                plugin,
                components,
                color,
                async root => StructureSelection.toLociWithSourceUnits(
                    Script.getStructureSelection(expression, root),
                ),
            );
        }
    }
    return itemExpressions;
}
