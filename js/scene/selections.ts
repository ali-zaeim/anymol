import { OrderedSet } from 'molstar/lib/mol-data/int/ordered-set';
import { SortedArray } from 'molstar/lib/mol-data/int/sorted-array';
import type { Loci } from 'molstar/lib/mol-model/loci';
import { QueryContext, Structure } from 'molstar/lib/mol-model/structure';
import { StructureSelection } from 'molstar/lib/mol-model/structure/query/selection';
import { StructureElement } from 'molstar/lib/mol-model/structure/structure/element';
import type { StructureRef } from 'molstar/lib/mol-plugin-state/manager/structure/hierarchy-state';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { MolScriptBuilder as MS } from 'molstar/lib/mol-script/language/builder';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import { parseMolScript } from 'molstar/lib/mol-script/language/parser';
import { compile } from 'molstar/lib/mol-script/runtime/query/compiler';
import { Script } from 'molstar/lib/mol-script/script';
import { transpileMolScript } from 'molstar/lib/mol-script/script/mol-script/symbols';
import { _transpiler } from 'molstar/lib/mol-script/transpilers/all';
import { StateSelection } from 'molstar/lib/mol-state';
import type { State, StateTransformer } from 'molstar/lib/mol-state';
import type { MolstarSelection, NormalizedSelection } from '../types.ts';
import { errorMessage } from '../utils.ts';

const SCRIPT_KEYS = ['vmd', 'pymol', 'jmol', 'molscript'] as const;
type ScriptKey = typeof SCRIPT_KEYS[number];

export class SelectionScriptError extends Error {}

export function structureParent(structure: StructureRef) {
    return structure.properties?.cell || structure.cell;
}

export async function deleteCells(state: State, ...transformers: StateTransformer[]) {
    const remove = state.build();
    for (const transformer of transformers) {
        for (const cell of state.select(StateSelection.Generators.ofTransformer(transformer))) {
            remove.delete(cell.transform.ref);
        }
    }
    if (remove.editInfo.count) await remove.commit();
}

function isStructureSelection(value: unknown): value is StructureSelection {
    if (!value || typeof value !== 'object') return false;
    const kind = (value as { kind?: unknown }).kind;
    return kind === 'singletons' || kind === 'sequence';
}

const SCRIPT_CACHE_MAX = 128;
const scriptCache = new Map<string, Expression>();
const ATOM_INDEX_COMPRESS_THRESHOLD = 16;
const MAX_INDEX_RANGES = 64;

function scriptExpression(key: ScriptKey, text: string): Expression {
    const cacheKey = `${key}\0${text}`;
    const cached = scriptCache.get(cacheKey);
    if (cached !== undefined) {
        scriptCache.delete(cacheKey);
        scriptCache.set(cacheKey, cached);
        return cached;
    }
    try {
        let expression: Expression;
        if (key === 'molscript') {
            const parsed = parseMolScript(text);
            if (parsed.length === 0) throw new Error('No query');
            if (parsed.length > 1) throw new Error('Expected a single MolScript expression');
            expression = transpileMolScript(parsed[0]);
        } else {
            expression = _transpiler[key](text);
        }
        const compiled = compile(expression);
        if (!isStructureSelection(compiled(new QueryContext(Structure.Empty)))) {
            throw new Error('Expression does not evaluate to an atom selection');
        }
        if (scriptCache.size >= SCRIPT_CACHE_MAX) {
            const oldest = scriptCache.keys().next().value;
            if (oldest !== undefined) scriptCache.delete(oldest);
        }
        scriptCache.set(cacheKey, expression);
        return expression;
    } catch (error) {
        const reason = error instanceof RangeError
            ? 'incomplete or deeply nested expression'
            : errorMessage(error);
        throw new SelectionScriptError(`Mol* cannot translate the ${key} selection ${JSON.stringify(text)}: ${reason}`);
    }
}

export function isDynamicSelection(selection: NormalizedSelection): boolean {
    if (selection === 'all') return false;
    return selection.some(entry =>
        Boolean(entry.within)
        || SCRIPT_KEYS.some(key => entry[key] !== undefined)
        || (entry.exclude !== undefined && isDynamicSelection(entry.exclude)),
    );
}

function atomIndices(entry: MolstarSelection) {
    const value = entry.atom_index;
    if (value === undefined) return null;
    return Array.isArray(value) ? value : [value];
}

function atomIndexTest(indices: number[]): Expression {
    const prop = MS.acp('sourceIndex');
    if (indices.length === 0) return MS.core.set.has([MS.core.type.set([]), prop]);
    if (indices.length === 1) return MS.core.rel.eq([prop, indices[0]]);
    if (indices.length <= ATOM_INDEX_COMPRESS_THRESHOLD) {
        return MS.core.set.has([MS.core.type.set(indices), prop]);
    }
    const sorted = Float64Array.from(indices).sort();
    const ranges: [number, number][] = [];
    const singletons: number[] = [];
    let i = 0;
    while (i < sorted.length) {
        const lo = sorted[i];
        let hi = lo;
        i++;
        if (Number.isInteger(lo)) {
            while (i < sorted.length) {
                const v = sorted[i];
                if (v === hi) {
                    i++;
                    continue;
                }
                if (v === hi + 1) {
                    hi = v;
                    i++;
                    continue;
                }
                break;
            }
        } else {
            while (i < sorted.length && (sorted[i] === lo || (Number.isNaN(lo) && Number.isNaN(sorted[i])))) {
                i++;
            }
        }
        if (hi - lo >= 2) {
            ranges.push([lo, hi]);
        } else {
            singletons.push(lo);
            if (hi !== lo) singletons.push(hi);
        }
    }
    let activeRanges = ranges;
    if (ranges.length > MAX_INDEX_RANGES) {
        ranges.sort((a, b) => (b[1] - b[0]) - (a[1] - a[0]));
        activeRanges = ranges.slice(0, MAX_INDEX_RANGES);
        for (let r = MAX_INDEX_RANGES; r < ranges.length; r++) {
            const [lo, hi] = ranges[r];
            for (let v = lo; v <= hi; v++) singletons.push(v);
        }
    }
    const clauses: Expression[] = activeRanges.map(([lo, hi]) => MS.core.rel.inRange([prop, lo, hi]));
    if (singletons.length === 1) {
        clauses.push(MS.core.rel.eq([prop, singletons[0]]));
    } else if (singletons.length > 1) {
        clauses.push(MS.core.set.has([MS.core.type.set(singletons), prop]));
    }
    return clauses.length === 1 ? clauses[0] : MS.core.logic.or(clauses);
}

export function selectionExpression(selection: NormalizedSelection): Expression {
    if (selection === 'all') return MS.struct.generator.all();
    if (!selection.length) return MS.struct.generator.empty();
    const queries = selection.map(entry => {
        if (!entry || typeof entry !== 'object' || Object.keys(entry).length === 0) {
            throw new SelectionScriptError('Selection dictionary cannot be empty; use "all" to select all atoms.');
        }
        const entityTests: Expression[] = [];
        const chainTests: Expression[] = [];
        const residueTests: Expression[] = [];
        const atomTests: Expression[] = [];
        const combine = (tests: Expression[]) => (tests.length === 1 ? tests[0] : MS.core.logic.and(tests));
        const compare = (
            target: Expression[],
            key: 'chain' | 'resid' | 'resname' | 'atom_name',
            property: Parameters<typeof MS.ammp>[0],
        ) => {
            const value = entry[key];
            if (value !== undefined) {
                target.push(Array.isArray(value)
                    ? (value.length === 1
                        ? MS.core.rel.eq([MS.ammp(property), value[0]])
                        : MS.core.set.has([MS.core.type.set(value), MS.ammp(property)]))
                    : MS.core.rel.eq([MS.ammp(property), value]));
            }
        };
        if (entry.polymer_only) entityTests.push(MS.core.rel.eq([MS.ammp('entityType'), 'polymer']));
        compare(chainTests, 'chain', 'auth_asym_id');
        compare(residueTests, 'resid', 'auth_seq_id');
        if (entry.resid_range) {
            const [start, end] = entry.resid_range;
            if (start != null && end != null) {
                residueTests.push(MS.core.rel.inRange([MS.ammp('auth_seq_id'), start, end]));
            } else {
                if (start != null) residueTests.push(MS.core.rel.gre([MS.ammp('auth_seq_id'), start]));
                if (end != null) residueTests.push(MS.core.rel.lte([MS.ammp('auth_seq_id'), end]));
            }
        }
        compare(atomTests, 'resname', 'label_comp_id');
        compare(atomTests, 'atom_name', 'auth_atom_id');
        const indices = atomIndices(entry);
        if (indices) atomTests.push(atomIndexTest(indices));
        let query = MS.struct.generator.atomGroups({
            ...(entityTests.length ? { 'entity-test': combine(entityTests) } : {}),
            ...(chainTests.length ? { 'chain-test': combine(chainTests) } : {}),
            ...(residueTests.length ? { 'residue-test': combine(residueTests) } : {}),
            ...(atomTests.length ? { 'atom-test': combine(atomTests) } : {}),
        });
        const intersect = (by: Expression) => {
            query = MS.struct.modifier.intersectBy({ 0: MS.struct.modifier.union([query]), by });
        };
        for (const key of SCRIPT_KEYS) {
            const text = entry[key];
            if (text !== undefined) intersect(scriptExpression(key, text));
        }
        if (entry.within) {
            const target = selectionExpression(entry.within.selection);
            const surroundings = MS.struct.modifier.includeSurroundings({
                0: target,
                radius: entry.within.distance,
            });
            intersect(entry.within.include_target === false
                ? MS.struct.modifier.exceptBy({ 0: surroundings, by: target })
                : surroundings);
        }
        if (entry.whole_residues) query = MS.struct.modifier.wholeResidues({ 0: query });
        if (entry.exclude) {
            query = MS.struct.modifier.exceptBy({
                0: MS.struct.modifier.union([query]),
                by: selectionExpression(entry.exclude),
            });
        }
        return query;
    });
    return MS.struct.modifier.union([MS.struct.combinator.merge(queries)]);
}

type LocationTest = (location: StructureElement.Location) => boolean;
type MatchedUnits = Map<number, StructureElement.Set>;
type HierarchyCacheEntry = {
    sourceUnits: readonly { id: number; elements: StructureElement.Set }[];
    units: MatchedUnits;
};

function unitsMatch(
    cached: readonly { id: number; elements: StructureElement.Set }[],
    current: Structure['units'],
): boolean {
    if (cached.length !== current.length) return false;
    for (let i = 0; i < cached.length; i++) {
        if (cached[i].id !== current[i].id) return false;
        if (cached[i].elements !== current[i].elements && !SortedArray.areEqual(cached[i].elements, current[i].elements)) {
            return false;
        }
    }
    return true;
}

export function getFirstLocationFromLoci(loci: Loci) {
    if (!StructureElement.Loci.is(loci) || StructureElement.Loci.isEmpty(loci)) return null;
    const first = loci.elements[0];
    const elementIndex = OrderedSet.getAt(first.indices, 0);
    const element = first.unit.elements[elementIndex];
    if (element === undefined) return null;
    return StructureElement.Location.create(loci.structure, first.unit, element);
}

export function selectionMatcher(
    selection: NormalizedSelection,
    compiledExpression?: Expression | null,
): LocationTest {
    if (selection === 'all') return () => true;
    const expression = compiledExpression ?? selectionExpression(selection);
    const byRoot = new WeakMap<Structure, MatchedUnits>();
    const byHierarchy = isDynamicSelection(selection)
        ? null
        : new WeakMap<object, Map<number, HierarchyCacheEntry[]>>();

    return location => {
        const root = location.structure.root;
        let units = byRoot.get(root);
        if (!units) {
            const hierarchy = byHierarchy && root.models.length === 1 ? root.models[0].atomicHierarchy : null;
            if (hierarchy && byHierarchy) {
                let byHash = byHierarchy.get(hierarchy);
                if (!byHash) {
                    byHash = new Map();
                    byHierarchy.set(hierarchy, byHash);
                }
                const hash = root.hashCode;
                let bucket = byHash.get(hash);
                if (bucket) {
                    for (const entry of bucket) {
                        if (unitsMatch(entry.sourceUnits, root.units)) {
                            units = entry.units;
                            break;
                        }
                    }
                }
                if (!units) {
                    const selected = StructureSelection.unionStructure(Script.getStructureSelection(expression, root)).units;
                    units = new Map(selected.map(unit => [unit.id, unit.elements]));
                    const sourceUnits = root.units.map(unit => ({ id: unit.id, elements: unit.elements }));
                    if (!bucket) {
                        bucket = [];
                        byHash.set(hash, bucket);
                    }
                    bucket.push({ sourceUnits, units });
                }
            } else {
                const selected = StructureSelection.unionStructure(Script.getStructureSelection(expression, root)).units;
                units = new Map(selected.map(unit => [unit.id, unit.elements]));
            }
            byRoot.set(root, units);
        }
        const elements = units.get(location.unit.id);
        return !!elements && SortedArray.has(elements, location.element);
    };
}

function loadedStructures(plugin: PluginContext): Structure[] {
    return plugin.managers.structure.hierarchy.current.structures
        .map(ref => ref.cell.obj?.data)
        .filter((structure): structure is Structure => !!structure);
}

export function expressionMatchesNoAtoms(plugin: PluginContext, expression: Expression) {
    const structures = loadedStructures(plugin);
    if (!structures.length) return false;
    return structures.every(structure => StructureSelection.isEmpty(Script.getStructureSelection(expression, structure)));
}

export function resolveAllLoci(plugin: PluginContext, selection: NormalizedSelection) {
    const expression = selectionExpression(selection);
    const structures = loadedStructures(plugin);
    if (!structures.length) return { lociList: [] as StructureElement.Loci[], empty: false };
    const lociList: StructureElement.Loci[] = [];
    for (const structure of structures) {
        const sel = Script.getStructureSelection(expression, structure);
        if (StructureSelection.isEmpty(sel)) continue;
        const loci = StructureSelection.toLociWithSourceUnits(sel);
        if (StructureElement.Loci.is(loci) && !StructureElement.Loci.isEmpty(loci)) {
            lociList.push(loci);
        }
    }
    return { lociList, empty: lociList.length === 0 && selection !== 'all' };
}

export function resolveLoci(plugin: PluginContext, selection: NormalizedSelection) {
    const { lociList, empty } = resolveAllLoci(plugin, selection);
    return { loci: lociList[0] ?? null, empty };
}
