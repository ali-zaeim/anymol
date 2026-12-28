import { Column } from 'molstar/lib/mol-data/db';
import { IntAdjacencyGraph } from 'molstar/lib/mol-math/graph';
import { EveryLoci, Loci } from 'molstar/lib/mol-model/loci';
import { createModels } from 'molstar/lib/mol-model-formats/structure/basic/parser';
import { IndexPairBonds } from 'molstar/lib/mol-model-formats/structure/property/bonds/index-pair';
import type { IndexPairsProps } from 'molstar/lib/mol-model-formats/structure/property/bonds/index-pair';
import { ModelSymmetry } from 'molstar/lib/mol-model-formats/structure/property/symmetry';
import { Model } from 'molstar/lib/mol-model/structure';
import type { ElementIndex, Structure } from 'molstar/lib/mol-model/structure';
import type { Frame } from 'molstar/lib/mol-model/structure/coordinates/coordinates';
import { getAtomicRanges } from 'molstar/lib/mol-model/structure/model/properties/utils/atomic-ranges';
import { BondType } from 'molstar/lib/mol-model/structure/model/types';
import { PluginStateObject as SO, PluginStateTransform } from 'molstar/lib/mol-plugin-state/objects';
import type { InteractivityManager } from 'molstar/lib/mol-plugin-state/manager/interactivity';
import { PluginConfig } from 'molstar/lib/mol-plugin/config';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { StateTransformer } from 'molstar/lib/mol-state';
import type { StateObjectSelector } from 'molstar/lib/mol-state';
import { Task } from 'molstar/lib/mol-task';
import { MarkerAction } from 'molstar/lib/mol-util/marker-action';
import { ParamDefinition as PD } from 'molstar/lib/mol-util/param-definition';
import type { CoordinateBackend } from './backends.ts';
import { CoordinateFrames } from './trajectory.ts';
import {
    TOPOLOGY_FORMAT,
    TrajectoryFromColumnarTopology,
    attachIonWaterStructConn,
    isMetalElement,
} from './topology.ts';
import { isTopologyFormat, resolveTrajectoryFormat } from '../viewer/sources.ts';
import type { FileLoad, Format } from '../viewer/sources.ts';

export const TrajectoryFromTopology = PluginStateTransform.BuiltIn({
    name: 'anymol-trajectory-from-topology',
    display: { name: 'Topology Trajectory', description: 'Create trajectory model from parsed topology.' },
    from: SO.Molecule.Topology,
    to: SO.Molecule.Trajectory,
})({
    apply({ a }) {
        return Task.create('Create Topology Model', async ctx => {
            const topology = a.data;
            const models = await createModels(topology.basic, topology.sourceData, ctx);
            if (models.frameCount > 0) {
                const model = models.representative;
                const atomCount = model.atomicHierarchy.atoms._rowCount;
                const bondCount = topology.bonds.indexA.rowCount;
                if (bondCount > 0) {
                    const indexA = topology.bonds.indexA.toArray();
                    const indexB = topology.bonds.indexB.toArray();
                    const rawOrder = topology.bonds.order.toArray();
                    const isIdentitySource = Column.isIdentity(model.atomicHierarchy.atomSourceIndex);
                    const inv = isIdentitySource ? null : Model.getInvertedAtomSourceIndex(model).invertedIndex;
                    const { type_symbol } = model.atomicHierarchy.atoms;

                    const offsets = new Int32Array(atomCount + 1);
                    let validBondCount = 0;
                    for (let i = 0; i < bondCount; i++) {
                        const ai = indexA[i];
                        const bi = indexB[i];
                        if (ai === bi || ai < 0 || bi < 0 || ai >= atomCount || bi >= atomCount) continue;
                        offsets[ai + 1]++;
                        offsets[bi + 1]++;
                        validBondCount++;
                    }
                    if (validBondCount > 0) {
                        for (let i = 1; i <= atomCount; i++) offsets[i] += offsets[i - 1];
                        const slotCount = offsets[atomCount];
                        const cursor = offsets.subarray(0, atomCount).slice();
                        const edgeA = new Int32Array(slotCount);
                        const edgeB = new Int32Array(slotCount);
                        const negOne = new Int8Array(slotCount);
                        negOne.fill(-1);
                        const orderProp = new Int8Array(slotCount);
                        const flagProp = new Uint16Array(slotCount);
                        const bondOrders = new Int8Array(bondCount);
                        const bondFlags = new Uint16Array(bondCount);
                        const covFlag = BondType.Flag.Covalent;
                        const metFlag = BondType.Flag.MetallicCoordination;

                        for (let i = 0; i < bondCount; i++) {
                            const ai = indexA[i];
                            const bi = indexB[i];
                            if (ai === bi || ai < 0 || bi < 0 || ai >= atomCount || bi >= atomCount) continue;
                            const oa = cursor[ai]++;
                            const ob = cursor[bi]++;
                            edgeA[oa] = ai;
                            edgeB[oa] = bi;
                            edgeA[ob] = bi;
                            edgeB[ob] = ai;
                            const mA = inv ? inv[ai] : ai;
                            const mB = inv ? inv[bi] : bi;
                            const flag = (isMetalElement(type_symbol.value(mA)) || isMetalElement(type_symbol.value(mB)))
                                ? metFlag
                                : covFlag;
                            const ord = rawOrder[i] >= 1 && rawOrder[i] <= 4 ? rawOrder[i] : 1;
                            orderProp[oa] = ord;
                            orderProp[ob] = ord;
                            flagProp[oa] = flag;
                            flagProp[ob] = flag;
                            bondOrders[i] = ord;
                            bondFlags[i] = flag;
                        }

                        const graph = IntAdjacencyGraph.create<ElementIndex, IndexPairsProps, undefined>(
                            offsets,
                            edgeA as unknown as ArrayLike<ElementIndex>,
                            edgeB as unknown as ArrayLike<ElementIndex>,
                            validBondCount,
                            {
                                key: negOne,
                                operatorA: negOne,
                                operatorB: negOne,
                                order: orderProp,
                                distance: negOne,
                                flag: flagProp as unknown as ArrayLike<BondType.Flag>,
                            },
                        );
                        IndexPairBonds.Provider.set(model, {
                            bonds: graph,
                            maxDistance: Infinity,
                            cacheable: true,
                            hasOperators: false,
                            bySameOperator: new Map(),
                        });
                        attachIonWaterStructConn(model, indexA, indexB, bondOrders, bondFlags, bondCount, isIdentitySource);
                    }
                }
            }
            return new SO.Molecule.Trajectory(models, { label: a.label || 'Topology' });
        });
    },
});

function hasNonDegenerateCoords(
    x: ArrayLike<number>,
    y: ArrayLike<number>,
    z: ArrayLike<number>,
    count: number,
): boolean {
    if (count < 2) return false;
    let firstValid = -1;
    let x0 = 0;
    let y0 = 0;
    let z0 = 0;
    for (let i = 0; i < count; i++) {
        const xi = x[i];
        const yi = y[i];
        const zi = z[i];
        if (!Number.isFinite(xi) || !Number.isFinite(yi) || !Number.isFinite(zi)) continue;
        if (firstValid === -1) {
            firstValid = i;
            x0 = xi;
            y0 = yi;
            z0 = zi;
        } else if (xi !== x0 || yi !== y0 || zi !== z0) {
            return true;
        }
    }
    return false;
}

function applyFrameDynamicProperties(baseModel: Model, model: Model, frame: Frame): void {
    const baseBonds = IndexPairBonds.Provider.get(baseModel);
    if (baseBonds) IndexPairBonds.Provider.set(model, baseBonds);
    const baseSymmetry = ModelSymmetry.Provider.get(baseModel);
    if (frame.cell) {
        ModelSymmetry.Provider.set(model, ModelSymmetry.fromCell(frame.cell.size, frame.cell.anglesInRadians));
    } else if (baseSymmetry) {
        ModelSymmetry.Provider.set(model, baseSymmetry);
    }
}

/**
 * Decorator matching Mol*'s ModelWithCoordinates that initializes `atomicRanges` once
 * on the first non-degenerate coordinate frame for coordinate-free topologies (AMTP/PSF/PRMTOP/TOP),
 * while preserving existing `atomicRanges` when the base model already defines coordinates.
 */
const ModelWithTrajectoryCoordinates = PluginStateTransform.BuiltIn({
    name: 'anymol-model-with-coordinates',
    display: { name: 'Model With Coordinates', description: 'Updates the current model with provided coordinate frame' },
    from: SO.Molecule.Model,
    to: SO.Molecule.Model,
    params: {
        frameIndex: PD.Optional(PD.Numeric(0, undefined, { isHidden: true })),
        frameCount: PD.Optional(PD.Numeric(1, undefined, { isHidden: true })),
        atomicCoordinateFrame: PD.Optional(PD.Value<Frame | undefined>(undefined, { isHidden: true })),
    },
    isDecorator: true,
})({
    apply({ a, params, cache }) {
        const state = cache as { atomicRangesInitialized?: boolean };
        if (!params.atomicCoordinateFrame) {
            state.atomicRangesInitialized = a.data.atomicConformation.xyzDefined;
            return a;
        }
        const conformation = Model.getAtomicConformationFromFrame(a.data, params.atomicCoordinateFrame);
        const model = {
            ...a.data,
            atomicConformation: conformation,
            _dynamicPropertyData: Object.create(null),
        };
        applyFrameDynamicProperties(a.data, model, params.atomicCoordinateFrame);
        if (a.data.atomicConformation.xyzDefined) {
            state.atomicRangesInitialized = true;
        } else if (hasNonDegenerateCoords(conformation.x, conformation.y, conformation.z, conformation.x.length)) {
            (model as { atomicRanges: unknown }).atomicRanges = getAtomicRanges(
                model.atomicHierarchy,
                model.entities,
                conformation,
                model.sequence,
            );
            state.atomicRangesInitialized = true;
        } else {
            state.atomicRangesInitialized = false;
        }
        Model.TrajectoryInfo.set(model, { index: params.frameIndex ?? 0, size: params.frameCount ?? 1 });
        return new SO.Molecule.Model(model, { label: a.label, description: a.description });
    },
    update({ a, b, oldParams, newParams, cache }) {
        const state = cache as { atomicRangesInitialized?: boolean };
        if (oldParams.atomicCoordinateFrame === newParams.atomicCoordinateFrame) {
            return StateTransformer.UpdateResult.Unchanged;
        }
        if (!newParams.atomicCoordinateFrame) {
            b.data = a.data;
            state.atomicRangesInitialized = a.data.atomicConformation.xyzDefined;
        } else {
            const conformation = Model.getAtomicConformationFromFrame(b.data, newParams.atomicCoordinateFrame);
            const model = {
                ...b.data,
                atomicConformation: conformation,
                _dynamicPropertyData: Object.create(null),
            };
            applyFrameDynamicProperties(a.data, model, newParams.atomicCoordinateFrame);
            if (
                !state.atomicRangesInitialized
                && !a.data.atomicConformation.xyzDefined
                && hasNonDegenerateCoords(conformation.x, conformation.y, conformation.z, conformation.x.length)
            ) {
                (model as { atomicRanges: unknown }).atomicRanges = getAtomicRanges(
                    model.atomicHierarchy,
                    model.entities,
                    conformation,
                    model.sequence,
                );
                state.atomicRangesInitialized = true;
            }
            b.data = model;
        }
        Model.TrajectoryInfo.set(b.data, { index: newParams.frameIndex ?? 0, size: newParams.frameCount ?? 1 });
        return StateTransformer.UpdateResult.Updated;
    },
});

/** Preserve hover highlights across in-place trajectory frame updates. */
export function followHighlights(
    plugin: PluginContext,
    structure: StateObjectSelector<SO.Molecule.Structure>,
) {
    const hover = plugin.behaviors.interaction.hover;
    const { lociHighlights } = plugin.managers.interactivity;
    let dropped: InteractivityManager.HoverEvent | null = null;
    let hadHighlights = false;
    const subscription = hover.subscribe(event => {
        dropped = plugin.isBusy ? event : null;
    });
    const toFrame = (loci: Loci, frame: Structure) => {
        const root = (loci as { structure?: Structure }).structure?.root;
        return root && root !== frame && root.models[0]?.id === frame.models[0]?.id
            ? Loci.remap(loci, frame)
            : loci;
    };
    return {
        update() {
            const frame = structure.cell?.obj?.data;
            if (!frame) return;
            const replayed = Boolean(dropped && !plugin.isBusy);
            if (dropped && !plugin.isBusy) {
                hover.next({ ...dropped, current: { ...dropped.current, loci: toFrame(dropped.current.loci, frame) } });
            }
            const prev: InteractivityManager.HoverEvent['current'][] = lociHighlights['prev'];
            if (!replayed && !dropped && prev.length === 0 && !hadHighlights) return;
            const highlights = prev.map(h => ({ ...h, loci: toFrame(h.loci, frame) }));
            lociHighlights.clearHighlights(true);
            plugin.canvas3d?.mark({ loci: EveryLoci }, MarkerAction.RemoveHighlight);
            for (const highlight of highlights) lociHighlights['addHighlight'](highlight);
            hadHighlights = highlights.length > 0;
        },
        dispose: () => subscription.unsubscribe(),
    };
}

export async function loadTrajectoryStructure(
    plugin: PluginContext,
    structureSource: FileLoad,
    getRequestedFrame: () => number,
    backend: CoordinateBackend,
    options?: { skipDefaultPreset?: boolean },
): Promise<CoordinateBackend | null> {
    if (backend.frameCount <= 0) {
        throw new Error('Coordinate trajectory contains no frames.');
    }
    const builder = plugin.builders.structure;
    const data = await plugin.builders.data.rawData({ data: structureSource.data, label: 'Trajectory Topology' });
    if (backend.disposed) return null;

    let trajectory: StateObjectSelector<SO.Molecule.Trajectory>;
    if (structureSource.format === TOPOLOGY_FORMAT) {
        trajectory = await plugin.build().to(data).apply(TrajectoryFromColumnarTopology).commit({ revertOnError: true });
    } else if (isTopologyFormat(structureSource.format)) {
        const provider = plugin.dataFormats.get(structureSource.format.toLowerCase());
        if (!provider) throw new Error(`Unsupported topology format: ${structureSource.format}`);
        const parsed = await provider.parse(plugin, data) as { topology?: StateObjectSelector<SO.Molecule.Topology> };
        if (!parsed?.topology?.isOk) {
            throw new Error(parsed?.topology?.cell?.errorText || `Failed to parse ${structureSource.format} topology.`);
        }
        trajectory = await plugin.build().to(parsed.topology).apply(TrajectoryFromTopology).commit({ revertOnError: true });
    } else {
        trajectory = await builder.parseTrajectory(
            data,
            resolveTrajectoryFormat(plugin, structureSource.format as Format),
        );
    }
    if (backend.disposed) return null;

    const baseModel = await builder.createModel(trajectory);
    const modelData = baseModel?.obj?.data;
    if (!baseModel?.isOk || !modelData) {
        throw new Error('Failed to create trajectory topology model.');
    }
    const atomCount = backend.source.atom_count;
    if (modelData.atomicHierarchy.atoms._rowCount !== atomCount) {
        throw new Error('Topology and trajectory atom counts differ.');
    }
    const sourceIndex = modelData.atomicHierarchy.atomSourceIndex;
    const coordinates = new CoordinateFrames(
        atomCount,
        Column.isIdentity(sourceIndex) ? undefined : sourceIndex.toArray({ array: Int32Array }),
    );
    backend.render = { kind: 'loading', coordinates };

    const initial = await backend.initialFrame;
    if (backend.disposed) return null;
    if (initial?.error) throw initial.error;

    const frameIndex = backend.initialFrameIndex(getRequestedFrame());
    const atomicCoordinateFrame = backend.frameAt(frameIndex);
    if (!atomicCoordinateFrame) throw new Error('Initial trajectory frame is unavailable.');

    const dynamicModel = plugin.build().to(baseModel).insert(
        ModelWithTrajectoryCoordinates,
        { frameIndex, frameCount: backend.frameCount, atomicCoordinateFrame },
    );
    const coordinateModel = await dynamicModel.commit();
    if (!coordinateModel?.isOk) throw new Error('Failed to create trajectory-mode model decorator.');
    backend.commitFrame(frameIndex, atomicCoordinateFrame);
    if (backend.disposed) return null;

    const modelProperties = await builder.insertModelProperties(coordinateModel);
    const structure = await builder.createStructure(modelProperties);
    if (backend.disposed) return null;

    const structureProperties = await builder.insertStructureProperties(structure);
    await builder.tryCreateUnitcell(modelProperties, undefined, { isHidden: true });
    if (!options?.skipDefaultPreset) {
        const preset = plugin.config.get(PluginConfig.Structure.DefaultRepresentationPreset) || 'auto';
        await builder.representation.applyPreset(structureProperties, preset);
    }
    if (backend.disposed) return null;

    backend.render = {
        kind: 'ready',
        coordinates,
        coordinateModel,
        highlights: followHighlights(plugin, structure),
    };
    return backend;
}
