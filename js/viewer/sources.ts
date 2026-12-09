import {
    loadPdb,
    loadStructureFromData,
    loadTrajectory,
} from 'molstar/lib/extensions/plugin/loaders';
import type { LoadTrajectoryParams } from 'molstar/lib/extensions/plugin/loaders';
import type { BuiltInTrajectoryFormat } from 'molstar/lib/mol-plugin-state/formats/trajectory';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type {
    Bytes,
    CoordinatesSource,
    FileSource,
    LoadableSource,
    ServedFile,
    Source,
} from '../types.ts';
import { toUint8Array, withServedFetch } from '../utils.ts';

export type FileLoad = ReturnType<typeof fileSource<''>>;
export type Format = BuiltInTrajectoryFormat;

const TOPOLOGY_FORMATS = new Set(['psf', 'prmtop', 'top']);

export function isTopologyFormat(format: string) {
    return typeof format === 'string' && TOPOLOGY_FORMATS.has(format.toLowerCase());
}

export function bytesToData(value: Bytes, isBinary: boolean) {
    const bytes = toUint8Array(value);
    return isBinary ? bytes as Uint8Array<ArrayBuffer> : new TextDecoder().decode(bytes);
}

function fileSource<P extends string = ''>(file: FileSource, prefix = '' as P) {
    return { kind: `${prefix}data` as const, data: bytesToData(file.data, file.binary), format: file.format };
}

async function fetchServedFile(
    file: FileSource | ServedFile,
    aborts?: Set<AbortController>,
): Promise<FileSource | null> {
    if (!('url' in file)) return file;
    return withServedFetch(file.url, async response =>
        response.ok && response.headers.get('x-anymol-file') === '1'
            ? { data: new Uint8Array(await response.arrayBuffer()), format: file.format, binary: file.binary }
            : null,
    aborts);
}

export async function resolveSourceFiles(
    source: Source,
    aborts?: Set<AbortController>,
): Promise<LoadableSource | null> {
    if (source.kind === 'structure') {
        const model = await fetchServedFile(source.model, aborts);
        return model ? { kind: 'structure', model } : null;
    }
    if (source.kind === 'native') {
        const [model, coordinates] = await Promise.all([
            fetchServedFile(source.model, aborts),
            fetchServedFile(source.coordinates, aborts),
        ]);
        return model && coordinates ? { kind: 'native', model, coordinates } : null;
    }
    return source;
}

export function getStructureSource(source: LoadableSource) {
    if (source.kind === 'pdb') return { kind: 'pdb' as const, id: source.id };
    if (source.kind === 'structure' || source.kind === 'coordinates') return fileSource(source.model);
    return null;
}

export function getTrajectorySource(source: LoadableSource): LoadTrajectoryParams | null {
    if (source.kind !== 'native') return null;
    return {
        model: fileSource(source.model, isTopologyFormat(source.model.format) ? 'topology-' : 'model-'),
        coordinates: fileSource(source.coordinates, 'coordinates-'),
    } as LoadTrajectoryParams;
}

function stateTreeError(plugin: PluginContext): string | null {
    const cells = plugin.state?.data?.cells;
    if (!cells) return null;
    for (const cell of cells.values()) {
        if (cell.status === 'error' && cell.errorText) return cell.errorText;
    }
    return null;
}

export async function loadSource(
    plugin: PluginContext,
    source: Exclude<LoadableSource, CoordinatesSource>,
) {
    if (source.kind === 'empty') return null;
    if (source.kind === 'native') {
        const trajectorySource = getTrajectorySource(source)!;
        const { model, coords, preset } = await loadTrajectory(plugin, trajectorySource);
        if (!model?.isOk || !coords?.isOk || !preset) {
            throw new Error(
                model?.cell?.errorText || coords?.cell?.errorText || stateTreeError(plugin) || 'Failed to load trajectory.',
            );
        }
        if (!plugin.managers?.structure?.hierarchy?.current?.structures?.length) {
            throw new Error(stateTreeError(plugin) || 'Trajectory contains no structures or frames.');
        }
        return 'model' in preset ? preset.model : null;
    }
    if (source.kind === 'pdb') {
        await loadPdb(plugin, source.id);
    } else {
        const structureSource = getStructureSource(source)!;
        if (structureSource.kind !== 'data') return null;
        await loadStructureFromData(plugin, structureSource.data as string, structureSource.format as Format);
    }
    if (!plugin.managers?.structure?.hierarchy?.current?.structures?.length) {
        const err = stateTreeError(plugin);
        if (err) throw new Error(err);
    }
    return null;
}
