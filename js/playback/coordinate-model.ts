import { Column } from 'molstar/lib/mol-data/db';
import { EveryLoci, Loci } from 'molstar/lib/mol-model/loci';
import { createModels } from 'molstar/lib/mol-model-formats/structure/basic/parser';
import { IndexPairBonds } from 'molstar/lib/mol-model-formats/structure/property/bonds/index-pair';
import type { Structure } from 'molstar/lib/mol-model/structure';
import { PluginStateObject as SO, PluginStateTransform } from 'molstar/lib/mol-plugin-state/objects';
import { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
import type { InteractivityManager } from 'molstar/lib/mol-plugin-state/manager/interactivity';
import { PluginConfig } from 'molstar/lib/mol-plugin/config';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { StateObjectSelector } from 'molstar/lib/mol-state';
import { Task } from 'molstar/lib/mol-task';
import { MarkerAction } from 'molstar/lib/mol-util/marker-action';
import type { CoordinateBackend } from './backends.ts';
import { CoordinateFrames } from './trajectory.ts';
import { TOPOLOGY_FORMAT, TrajectoryFromColumnarTopology } from './topology.ts';
import { isTopologyFormat } from '../viewer/sources.ts';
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
                const pairs = IndexPairBonds.fromData({
                    pairs: topology.bonds,
                    count: model.atomicHierarchy.atoms._rowCount,
                }, { maxDistance: Infinity });
                IndexPairBonds.Provider.set(model, pairs);
            }
            return new SO.Molecule.Trajectory(models, { label: a.label || 'Topology' });
        });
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
            if (dropped && !plugin.isBusy) {
                hover.next({ ...dropped, current: { ...dropped.current, loci: toFrame(dropped.current.loci, frame) } });
            }
            const prev: InteractivityManager.HoverEvent['current'][] = lociHighlights['prev'];
            const highlights = prev.map(h => ({ ...h, loci: toFrame(h.loci, frame) }));
            lociHighlights.clearHighlights(true);
            plugin.canvas3d?.mark({ loci: EveryLoci }, MarkerAction.RemoveHighlight);
            for (const highlight of highlights) lociHighlights['addHighlight'](highlight);
        },
        dispose: () => subscription.unsubscribe(),
    };
}

export async function loadTrajectoryStructure(
    plugin: PluginContext,
    structureSource: FileLoad,
    getRequestedFrame: () => number,
    backend: CoordinateBackend,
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
        trajectory = await builder.parseTrajectory(data, structureSource.format as Format);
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
        StateTransforms.Model.ModelWithCoordinates,
        { frameIndex, frameCount: backend.frameCount, atomicCoordinateFrame },
    );
    const coordinateModel = await dynamicModel.commit();
    if (!coordinateModel?.isOk) throw new Error('Failed to create trajectory-mode model decorator.');
    backend.commitFrame(frameIndex, atomicCoordinateFrame);
    if (backend.disposed) return null;

    const modelProperties = await builder.insertModelProperties(coordinateModel);
    const structure = await builder.createStructure(modelProperties);
    const structureProperties = await builder.insertStructureProperties(structure);
    await builder.tryCreateUnitcell(modelProperties, undefined, { isHidden: true });
    const preset = plugin.config.get(PluginConfig.Structure.DefaultRepresentationPreset) || 'auto';
    await builder.representation.applyPreset(structureProperties, preset);
    if (backend.disposed) return null;

    backend.render = {
        kind: 'ready',
        coordinates,
        coordinateModel,
        highlights: followHighlights(plugin, structure),
    };
    return backend;
}
