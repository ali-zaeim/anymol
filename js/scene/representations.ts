import { ModelSymmetry } from 'molstar/lib/mol-model-formats/structure/property/symmetry';
import { StructureSelection } from 'molstar/lib/mol-model/structure/query/selection';
import { StructureElement } from 'molstar/lib/mol-model/structure/structure/element';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import { StateObject, StateSelection, StateTransform, StateTree } from 'molstar/lib/mol-state';
import { PluginConfig } from 'molstar/lib/mol-plugin/config';
import { Script } from 'molstar/lib/mol-script/script';
import type { StructureRepresentationBuiltInProps } from 'molstar/lib/mol-plugin-state/helpers/structure-representation-params';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { StateObjectSelector, StateTransformer } from 'molstar/lib/mol-state';
import { TOPOLOGY_FORMAT } from '../codec.ts';
import { isDynamicSelection, selectionExpression, structureParent } from './selections.ts';
import type { RepresentationSpec, RepresentationState } from '../types.ts';

// Entries are keyed by list position, so a changed entry updates its Mol* nodes in place.
const COMPONENT_TAG = 'anymol-representation';
const positionTag = (index: number) => `${COMPONENT_TAG}:${index}`;
const VISUAL_TAG = 'anymol-representation-visual';
const MAX_BUNDLE_SINGLETONS = 5000;

// Mol* names and parameters, which Python has checked against Mol*'s.
interface RepresentationProps {
    type: string;
    typeParams?: Record<string, any>;
    color?: string;
    colorParams?: Record<string, any>;
    size?: string;
    [key: string]: any;
}

function deepEqual(a: unknown, b: unknown): boolean {
    if (a === b) return true;
    if (a === null || b === null || typeof a !== 'object' || typeof b !== 'object') return false;
    if (Array.isArray(a)) {
        if (!Array.isArray(b) || a.length !== b.length) return false;
        for (let i = 0; i < a.length; i++) {
            if (!deepEqual(a[i], b[i])) return false;
        }
        return true;
    }
    if (Array.isArray(b)) return false;
    const objA = a as Record<string, unknown>;
    const objB = b as Record<string, unknown>;
    let countA = 0;
    for (const key of Object.keys(objA)) {
        const valA = objA[key];
        if (valA === undefined) continue;
        countA++;
        if (!deepEqual(valA, objB[key])) return false;
    }
    let countB = 0;
    for (const key of Object.keys(objB)) {
        if (objB[key] !== undefined) countB++;
    }
    return countA === countB;
}

function specEqual(a: RepresentationSpec, b: RepresentationSpec): boolean {
    if (a === b) return true;
    return a.type === b.type
        && a.color === b.color
        && a.color_theme === b.color_theme
        && a.opacity === b.opacity
        && deepEqual(a.selection, b.selection)
        && deepEqual(a.params, b.params);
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
    private applied = new Map<string, {
        spec: RepresentationSpec;
        ref: string;
        componentRef: string;
        structureHash: number | undefined;
    }>();
    private defaultsRemoved = false;
    constructor(plugin: PluginContext) {
        this.plugin = plugin;
    }

    /** Record that Mol*'s default representation preset was skipped during structure load. */
    markDefaultsRemoved() {
        this.defaultsRemoved = true;
    }

    /**
     * Show `config.items`; unless `keep_defaults`, remove Mol* defaults and UI additions too.
     * Resolves to false when there is no structure or `isActive` turns false.
     */
    async sync(
        config: RepresentationState,
        isActive = () => true,
        expressions?: Expression[],
        emptyIndices?: number[],
    ) {
        if (!isActive()) return false;
        const plugin = this.plugin;
        const structures = [...plugin.managers.structure.hierarchy.current.structures];
        if (!structures.length) return false;
        const { items } = config;
        // Translate selection scripts before any edit, so a rejected one changes nothing.
        const compiled = expressions ?? items.map(spec => selectionExpression(spec.selection));
        const state = plugin.state.data;
        const positions = new Set(items.map((_, index) => positionTag(index)));
        const matchedAny = items.map(spec => spec.selection === 'all');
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
            for (const [key, entry] of this.applied) {
                if (!state.cells.has(entry.ref)) this.applied.delete(key);
            }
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

            type ComponentParams = StateTransformer.Params<typeof StateTransforms.Model.StructureComponent>;
            interface PendingComponent {
                key: string;
                index: number;
                spec: RepresentationSpec;
                dynamic: boolean;
                structureHash: number | undefined;
                selector: StateObjectSelector;
            }
            const compBuild = state.build();
            const pendingComponents: PendingComponent[] = [];
            for (const structure of structures) {
                const parent = structureParent(structure);
                const parentStruct = parent.obj?.data ?? structure.cell.obj?.data;
                const structureHash = parentStruct?.hashCode;
                const applyRoot = StateTree.getDecoratorRoot(state.tree, parent.transform.ref);
                // Only use hash-pinned bundles for fixed-hierarchy coordinate trajectories without
                // BIOMT assemblies so Assembly<->Model switches and differing-hierarchy PDBs never vanish.
                const hasAssemblies = Boolean(
                    parentStruct
                    && parentStruct.models.length > 0
                    && (ModelSymmetry.Provider.get(parentStruct.models[0])?.assemblies.length ?? 0) > 0,
                );
                const isFixedTrajectory = Boolean(
                    parentStruct && !hasAssemblies && (
                        (parentStruct.models.length === 1 && parentStruct.models[0].sourceData.kind === TOPOLOGY_FORMAT)
                        || (
                            state.tree.transforms.has(parent.transform.ref)
                            && StateSelection.findAncestor(
                                state.tree,
                                state.cells,
                                parent.transform.ref,
                                cell => cell.transform.transformer === StateTransforms.Model.ModelWithCoordinates
                                    || cell.transform.transformer.definition.name === 'anymol-model-with-coordinates',
                            )
                        )
                    ),
                );
                for (const [index, spec] of items.entries()) {
                    if (!isActive()) return;
                    const key = `${parent.transform.ref}:${index}`;
                    const previous = this.applied.get(key);
                    const prevVisual = previous ? state.cells.get(previous.ref) : undefined;
                    const prevComp = previous ? state.cells.get(previous.componentRef) : undefined;
                    if (
                        previous
                        && parentStruct
                        && specEqual(previous.spec, spec)
                        && prevVisual?.status === 'ok'
                        && prevComp?.status === 'ok'
                        && prevComp.obj
                        && prevComp.obj !== StateObject.Null
                        && previous.structureHash === parentStruct.hashCode
                    ) {
                        if ((prevComp.obj.data?.elementCount ?? 0) > 0) matchedAny[index] = true;
                        continue;
                    }
                    const dynamic = isDynamicSelection(spec.selection);
                    const tag = positionTag(index);
                    const keyTag = `structure-component-${tag}`;
                    let componentParams: Partial<ComponentParams>;
                    if (spec.selection === 'all') {
                        componentParams = {
                            type: { name: 'static', params: 'all' },
                            nullIfEmpty: false,
                            label: spec.type,
                        };
                    } else if (!dynamic && parentStruct) {
                        const sel = Script.getStructureSelection(compiled[index], parentStruct);
                        if (StructureSelection.isEmpty(sel)) {
                            const children = state.tree.children.get(applyRoot);
                            if (children) {
                                children.forEach(childRef => {
                                    const tr = state.tree.transforms.get(childRef);
                                    if (tr && StateTransform.hasTags(tr, keyTag)) {
                                        compBuild.delete(childRef);
                                    }
                                });
                            }
                            this.applied.delete(key);
                            continue;
                        }
                        matchedAny[index] = true;
                        if (isFixedTrajectory) {
                            const bundle = StructureElement.Bundle.fromSelection(sel);
                            let singletons = 0;
                            for (const element of bundle.elements) singletons += element.set.length;
                            componentParams = singletons <= MAX_BUNDLE_SINGLETONS
                                ? { type: { name: 'bundle', params: bundle }, nullIfEmpty: true, label: spec.type }
                                : { type: { name: 'expression', params: compiled[index] }, nullIfEmpty: true, label: spec.type };
                        } else {
                            componentParams = {
                                type: { name: 'expression', params: compiled[index] },
                                nullIfEmpty: true,
                                label: spec.type,
                            };
                        }
                    } else {
                        componentParams = {
                            type: { name: 'expression', params: compiled[index] },
                            nullIfEmpty: !dynamic,
                            label: spec.type,
                        };
                    }
                    const update = compBuild.to(parent).applyOrUpdateTagged(
                        keyTag,
                        StateTransforms.Model.StructureComponent,
                        componentParams,
                        { tags: [COMPONENT_TAG, tag, keyTag] },
                    );
                    pendingComponents.push({ key, index, spec, dynamic, structureHash, selector: update.selector });
                }
            }
            if (compBuild.editInfo.count && isActive()) await compBuild.commit();
            if (!isActive()) return;

            const reprBuild = state.build();
            const pendingReprs: {
                key: string;
                spec: RepresentationSpec;
                componentRef: string;
                structureHash: number | undefined;
                selector: StateObjectSelector;
            }[] = [];
            for (const { key, index, spec, dynamic, structureHash, selector } of pendingComponents) {
                if (!isActive()) return;
                const elementCount = selector.cell?.obj?.data?.elementCount ?? 0;
                if (!dynamic && (!selector.isOk || !elementCount)) {
                    if (selector.ref && state.cells.has(selector.ref)) {
                        reprBuild.delete(selector.ref);
                    }
                    this.applied.delete(key);
                    continue;
                }
                if (elementCount > 0) matchedAny[index] = true;
                if (!selector.isOk) continue;
                const reprSelector = plugin.builders.structure.representation.buildRepresentation(
                    reprBuild,
                    selector,
                    representationProps(spec) as StructureRepresentationBuiltInProps,
                    { tag: VISUAL_TAG },
                );
                if (!reprSelector) throw new Error(`Could not create representation: ${spec.type}`);
                pendingReprs.push({ key, spec, componentRef: selector.ref, structureHash, selector: reprSelector });
            }
            if (reprBuild.editInfo.count && isActive()) await reprBuild.commit();
            if (!isActive()) return;
            for (const { key, spec, componentRef, structureHash, selector } of pendingReprs) {
                if (!selector.isOk) throw new Error(`Could not create representation: ${spec.type}`);
                this.applied.set(key, { spec, ref: selector.ref, componentRef, structureHash });
            }
        }, { rethrowErrors: true });
        if (isActive() && emptyIndices) {
            for (let i = 0; i < items.length; i++) {
                if (!matchedAny[i] && items[i].selection !== 'all') emptyIndices.push(i);
            }
        }
        return isActive();
    }
}
