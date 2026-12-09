import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import { StateSelection } from 'molstar/lib/mol-state';
import { PluginConfig } from 'molstar/lib/mol-plugin/config';
import type { StructureRepresentationBuiltInProps } from 'molstar/lib/mol-plugin-state/helpers/structure-representation-params';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { isDynamicSelection, selectionExpression, structureParent } from './selections.ts';
import type { RepresentationSpec, RepresentationState } from '../types.ts';

// Entries are keyed by list position, so a changed entry updates its Mol* nodes in place.
const COMPONENT_TAG = 'anymol-representation';
const positionTag = (index: number) => `${COMPONENT_TAG}:${index}`;
const VISUAL_TAG = 'anymol-representation-visual';

// Mol* names and parameters, which Python has checked against Mol*'s.
interface RepresentationProps {
    type: string;
    typeParams?: Record<string, any>;
    color?: string;
    colorParams?: Record<string, any>;
    size?: string;
    [key: string]: any;
}

/** Return Mol* representation props for an entry; its color and opacity override `params`. */
export function representationProps(spec: RepresentationSpec) {
    const props: RepresentationProps = { ...spec.params, type: spec.type };
    props.typeParams = { ...props.typeParams };
    if (spec.opacity !== null) props.typeParams.alpha = spec.opacity;
    if (spec.color !== null) {
        props.color = 'uniform';
        props.colorParams = { ...props.colorParams, value: spec.color };
    } else if (spec.color_theme) {
        props.color = spec.color_theme;
    }
    return props;
}

/** Keeps each structure's representations matching the entries Python sets. */
export class RepresentationController {
    readonly plugin: PluginContext;
    // Applied entries by `<structure ref>:<position>`.
    private applied = new Map<string, { serialized: string, ref: string }>();
    private defaultsRemoved = false;
    constructor(plugin: PluginContext) {
        this.plugin = plugin;
    }

    /**
     * Show `config.items`; unless `keep_defaults`, remove Mol* defaults and UI additions too.
     * Resolves to false when there is no structure or `isActive` turns false.
     */
    async sync(config: RepresentationState, isActive = () => true, expressions?: Expression[]) {
        if (!isActive()) return false;
        const plugin = this.plugin;
        const structures = [...plugin.managers.structure.hierarchy.current.structures];
        if (!structures.length) return false;
        const { items } = config;
        // Translate selection scripts before any edit, so a rejected one changes nothing.
        const compiled = expressions ?? items.map(spec => selectionExpression(spec.selection));
        const state = plugin.state.data;
        const positions = new Set(items.map((_, index) => positionTag(index)));
        await plugin.dataTransaction(async () => {
            // Mol* focus visuals hang off selections and measurements off the root, so both stay.
            const remove = state.build();
            for (const cell of state.select(StateSelection.Generators.ofTransformer(StateTransforms.Model.StructureComponent))) {
                const tags = cell.transform.tags || [];
                if (tags.some(tag => positions.has(tag))) continue;
                if (!config.keep_defaults || tags.includes(COMPONENT_TAG)) remove.delete(cell.transform.ref);
            }
            if (!config.keep_defaults) {
                // Representations applied to a structure itself, outside any component.
                for (const structure of structures) {
                    for (const { cell } of structure.genericRepresentations || []) remove.delete(cell.transform.ref);
                }
            }
            if (remove.editInfo.count && isActive()) await remove.commit();
            if (!config.keep_defaults) {
                this.defaultsRemoved = true;
            } else if (this.defaultsRemoved && isActive()) {
                const preset = plugin.config?.get(PluginConfig.Structure.DefaultRepresentationPreset) || 'auto';
                for (const structure of structures) {
                    if (!isActive()) return;
                    await plugin.builders.structure.representation.applyPreset(structureParent(structure), preset);
                }
                this.defaultsRemoved = false;
            }
            for (const structure of structures) {
                const parent = structureParent(structure);
                for (const [index, spec] of items.entries()) {
                    if (!isActive()) return;
                    const key = `${parent.transform.ref}:${index}`;
                    const serialized = JSON.stringify(spec);
                    const previous = this.applied.get(key);
                    if (previous?.serialized === serialized && state.cells.has(previous.ref)) continue;
                    const dynamic = isDynamicSelection(spec.selection);
                    const tag = positionTag(index);
                    const keyTag = `structure-component-${tag}`;
                    const update = state.build().to(parent).applyOrUpdateTagged(
                        keyTag,
                        StateTransforms.Model.StructureComponent,
                        { type: { name: 'expression', params: compiled[index] }, nullIfEmpty: !dynamic, label: spec.type },
                        { tags: [COMPONENT_TAG, tag, keyTag] },
                    );
                    await update.commit();
                    const component = update.selector;
                    if (!dynamic && (!component.isOk || !component.cell?.obj?.data?.elementCount)) {
                        if (component.ref && state.cells.has(component.ref)) {
                            await state.build().delete(component.ref).commit();
                        }
                        this.applied.delete(key);
                        continue;
                    }
                    if (!component.isOk || !isActive()) continue;
                    const representation = await plugin.builders.structure.representation.addRepresentation(
                        component, representationProps(spec) as StructureRepresentationBuiltInProps, { tag: VISUAL_TAG },
                    );
                    if (!isActive()) return;
                    if (!representation?.isOk) throw new Error(`Could not create representation: ${spec.type}`);
                    this.applied.set(key, { serialized, ref: representation.ref });
                }
            }
        }, { rethrowErrors: true });
        return isActive();
    }
}
