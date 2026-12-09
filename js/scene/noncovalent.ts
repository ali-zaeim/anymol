// Non-covalent contacts between a selection and a partner, drawn by Mol*'s interactions
// representation. Mol* draws every contact within a structure, so a transform builds one
// around the selection and flags contacts that do not join it to the partner.
import { SortedArray } from 'molstar/lib/mol-data/int/sorted-array';
import { InteractionsProvider } from 'molstar/lib/mol-model-props/computed/interactions';
import { InteractionFlag } from 'molstar/lib/mol-model-props/computed/interactions/common';
import type { Features } from 'molstar/lib/mol-model-props/computed/interactions/features';
import { InteractionsParams } from 'molstar/lib/mol-model-props/computed/interactions/interactions';
import { InteractionsRepresentationProvider } from 'molstar/lib/mol-model-props/computed/representations/interactions';
import { Queries, QueryContext, Structure, StructureSelection } from 'molstar/lib/mol-model/structure';
import type { Unit } from 'molstar/lib/mol-model/structure';
import { PluginStateObject as SO, PluginStateTransform } from 'molstar/lib/mol-plugin-state/objects';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import { Script } from 'molstar/lib/mol-script/script';
import { StateObject, StateTransformer } from 'molstar/lib/mol-state';
import { Task } from 'molstar/lib/mol-task';
import { ParamDefinition as PD } from 'molstar/lib/mol-util/param-definition';
import { deleteCells, isDynamicSelection, selectionExpression, structureParent } from './selections.ts';
import type { InteractionEntry } from '../types.ts';

type Kinds = InteractionEntry['kinds'];
type Providers = Record<string, { name: string, params: Record<string, any> }>;
const PROVIDERS = InteractionsParams.providers.params as Record<string, PD.Mapped<PD.NamedParams>>;
const DEFAULT_INTERACTIONS_PARAMS = PD.getDefaultValues(InteractionsParams);
const DEFAULT_PROVIDERS: Providers = DEFAULT_INTERACTIONS_PARAMS.providers;
const providerDefaults = (kind: string) =>
    PD.getDefaultValues((PROVIDERS[kind].map('on') as PD.Group<PD.Params>).params);

// Contact distances are measured between feature centers; a ring or charged group's
// center lies up to about 1.5 Å from its atoms on either side of a contact, plus 2 Å
// so covalently bonded polymer neighbor atoms stay inside `as-whole-residues`.
const FEATURE_EXTENT = 5;

/** Return Mol*'s contact providers with only `kinds` on, or its defaults when null. */
function providerProps(kinds: Kinds): Providers {
    if (!kinds) return DEFAULT_PROVIDERS;
    return Object.fromEntries(Object.keys(PROVIDERS).map(kind => [kind, kinds[kind]
        ? { name: 'on', params: { ...providerDefaults(kind), ...kinds[kind] } }
        : { name: 'off', params: {} }]));
}

/** Return how far from the selection an atom can be and still join an enabled contact. */
function contactReach(providers: Providers) {
    let distance = 0;
    for (const { name, params } of Object.values(providers)) {
        if (name === 'on') distance = Math.max(distance, params.distanceMax, params.sulfurDistanceMax ?? 0);
    }
    return distance + FEATURE_EXTENT;
}

/** Whether any atom of a feature is in `selection`; a null selection holds every atom. */
function hasFeature(selection: Structure | null, unit: Unit, features: Features, feature: number) {
    if (!selection) return true;
    const elements = selection.unitMap.get(unit.id)?.elements;
    if (!elements) return false;
    const { members, offsets } = features;
    for (let i = offsets[feature]; i < offsets[feature + 1]; i++) {
        if (SortedArray.has(elements, unit.elements[members[i]])) return true;
    }
    return false;
}

/** Whether two symmetry-equivalent units have the same elements in `selection`. */
function sameElements(selection: Structure | null, a: Unit, b: Unit) {
    if (!selection) return true;
    const elemsA = selection.unitMap.get(a.id)?.elements;
    const elemsB = selection.unitMap.get(b.id)?.elements;
    if (elemsA === elemsB) return true;
    return !!elemsA && !!elemsB && SortedArray.areEqual(elemsA, elemsB);
}

/**
 * Split any symmetry group whose copies differ in `selection` or `partner` membership so
 * Mol*'s shared per-group `unitsContacts` does not leak intra-unit contacts onto other copies.
 */
function unitsForContacts(region: Structure, selection: Structure | null, partner: Structure | null): readonly Unit[] {
    if (!selection) return region.units;
    const splitUnits = new Set<number>();
    for (const { units } of region.unitSymmetryGroups) {
        if (units.length < 2) continue;
        const first = units[0];
        if (units.some(unit => !sameElements(selection, first, unit) || !sameElements(partner, first, unit))) {
            for (const unit of units) splitUnits.add(unit.id);
        }
    }
    if (!splitUnits.size) return region.units;
    let nextInvariantId = Math.max(0, ...region.units.map(u => u.invariantId)) + 1;
    return region.units.map(unit =>
        splitUnits.has(unit.id) ? unit.getCopy(unit.id, nextInvariantId++, unit.chainGroupId) : unit,
    );
}

/** Flag every contact of `structure` that does not join `selection` to `partner` as filtered. */
function keepContactsBetween(structure: Structure, selection: Structure, partner: Structure | null) {
    const { unitsFeatures, unitsContacts, contacts } = InteractionsProvider.get(structure).value!;
    const joins = (unitA: Unit, featureA: number, unitB: Unit, featureB: number) => {
        const featuresA = unitsFeatures.get(unitA.id);
        const featuresB = unitsFeatures.get(unitB.id);
        return (hasFeature(selection, unitA, featuresA, featureA) && hasFeature(partner, unitB, featuresB, featureB))
            || (hasFeature(partner, unitA, featuresA, featureA) && hasFeature(selection, unitB, featuresB, featureB));
    };
    for (const { units } of structure.unitSymmetryGroups) {
        const unit = units[0];
        const unitContacts = unitsContacts.get(unit.id);
        if (!unitContacts) continue;
        const { a, b, edgeProps: { flag } } = unitContacts;
        for (let i = 0; i < a.length; i++) {
            if (!joins(unit, a[i], unit, b[i])) flag[i] = InteractionFlag.Filtered;
        }
    }
    for (const edge of contacts.edges) {
        if (!joins(structure.unitMap.get(edge.unitA), edge.indexA, structure.unitMap.get(edge.unitB), edge.indexB)) {
            edge.props.flag = InteractionFlag.Filtered;
        }
    }
}

/**
 * The atoms around a selection with the contacts that join it to a partner computed, or
 * every contact when both are null. Rebuilt for each frame, as Mol* components are.
 */
export const NoncovalentContacts = PluginStateTransform.BuiltIn({
    name: 'anymol-noncovalent-contacts',
    display: { name: 'Non-covalent contacts' },
    from: SO.Molecule.Structure,
    to: SO.Molecule.Structure,
    params: {
        // All atoms when null.
        selection: PD.Value<Expression | null>(null, { isHidden: true }),
        partner: PD.Value<Expression | null>(null, { isHidden: true }),
        // Mol*'s default kinds when null.
        kinds: PD.Value<Kinds>(null, { isHidden: true }),
        dynamic: PD.Value<boolean>(false, { isHidden: true }),
    },
})({
    apply({ a, params }, plugin: PluginContext) {
        return Task.create('Non-covalent contacts', async runtime => {
            if (!InteractionsProvider.isApplicable(a.data)) return StateObject.Null;
            if (params.kinds && Object.keys(params.kinds).length === 0) return StateObject.Null;
            const select = (expression: Expression) =>
                StructureSelection.unionStructure(Script.getStructureSelection(expression, a.data));
            // Contacts join the two either way round, so an all-atom selection swaps with the partner.
            const [first, second] = params.selection ? [params.selection, params.partner] : [params.partner, null];
            const providers = providerProps(params.kinds);
            let region = a.data;
            let selection: Structure | null = null;
            let partner: Structure | null = null;
            if (first) {
                selection = select(first);
                partner = second ? select(second) : null;
                if (!selection.elementCount || partner?.elementCount === 0) {
                    return params.dynamic
                        ? new SO.Molecule.Structure(Structure.create([]), { label: 'Interactions' })
                        : StateObject.Null;
                }
                // Build spatial surroundings around whichever side matched fewer atoms, keeping
                // neighboring whole residues intact so peptide/polymer bonds are not severed.
                const anchor = second && partner && partner.elementCount < selection.elementCount ? partner : selection;
                const surroundings = Queries.modifiers.includeSurroundings(
                    () => StructureSelection.Singletons(a.data, anchor),
                    { radius: contactReach(providers), wholeResidues: true },
                )(new QueryContext(a.data));
                region = StructureSelection.unionStructure(surroundings);
            }
            // A root of its own (no `parent`): Mol* computes contacts with a root's kinds, here this entry's.
            const structure = Structure.create(unitsForContacts(region, selection, partner), {
                dynamicBonds: a.data.dynamicBonds,
                coordinateSystem: a.data.coordinateSystem,
                interBondsValidUnit: a.data.interBondsValidUnit,
                interBondsValidUnitPair: a.data.interBondsValidUnitPair,
                masterModel: a.data.masterModel,
                representativeModel: a.data.representativeModel,
            });
            await InteractionsProvider.attach({
                runtime, assetManager: plugin.managers.asset, errorContext: plugin.errorContext,
            }, structure, {
                ...DEFAULT_INTERACTIONS_PARAMS,
                providers: providers as typeof DEFAULT_INTERACTIONS_PARAMS.providers,
            }, true);
            if (selection && structure.elementCount > 0) keepContactsBetween(structure, selection, partner);
            return new SO.Molecule.Structure(structure, { label: 'Interactions' });
        });
    },
    update: () => StateTransformer.UpdateResult.Recreate,
    dispose({ b }) {
        b?.data.customPropertyDescriptors.dispose();
    },
});

/** Replace the contacts shown on every structure; a script Mol* rejects changes nothing. */
export async function applyInteractions(plugin: PluginContext, items: InteractionEntry[], isActive: () => boolean) {
    // Translate selection scripts before any edit.
    const params = items.map(({ selection, partner, kinds }) => ({
        selection: selection === 'all' ? null : selectionExpression(selection),
        partner: partner === 'all' ? null : selectionExpression(partner),
        kinds,
        dynamic: isDynamicSelection(selection) || isDynamicSelection(partner),
    }));
    const state = plugin.state.data;
    await plugin.dataTransaction(async () => {
        await deleteCells(state, NoncovalentContacts);
        for (const structure of plugin.managers.structure.hierarchy.current.structures) {
            const parent = structureParent(structure);
            for (const entry of params) {
                if (!isActive()) return;
                const contacts = state.build().to(parent).apply(NoncovalentContacts, entry);
                await contacts.commit();
                // Like an empty component, a selection that matches nothing shows nothing.
                if (!contacts.selector.cell?.obj?.data) {
                    await state.build().delete(contacts.ref).commit();
                    continue;
                }
                await plugin.builders.structure.representation.addRepresentation(contacts.selector, {
                    type: InteractionsRepresentationProvider,
                });
            }
        }
    }, { rethrowErrors: true });
    return params;
}
