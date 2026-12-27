import { DownloadStructure, PdbDownloadProvider } from 'molstar/lib/mol-plugin-state/actions/structure';
import { TrajectoryFromModelAndCoordinates } from 'molstar/lib/mol-plugin-state/transforms/model';
import { PluginConfig } from 'molstar/lib/mol-plugin/config';
import type { PresetTrajectoryHierarchy } from 'molstar/lib/mol-plugin-state/builder/structure/hierarchy-preset';
import type { BuiltInCoordinatesFormat } from 'molstar/lib/mol-plugin-state/formats/coordinates';
import type { BuiltInTopologyFormat } from 'molstar/lib/mol-plugin-state/formats/topology';
import type { BuiltInTrajectoryFormat } from 'molstar/lib/mol-plugin-state/formats/trajectory';
import type { PluginStateObject } from 'molstar/lib/mol-plugin-state/objects';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import type { StateObjectSelector } from 'molstar/lib/mol-state';
import type {
    Bytes,
    CoordinatesSource,
    FileSource,
    NativeSource,
    ServedFile,
    Source,
    StructureSource,
} from '../types.ts';
import { toUint8Array, withServedFetch } from '../utils.ts';

export type ResolvedFile = FileSource | { data: string; format: string; binary: false };
export type ResolvedSource =
    | { kind: 'empty' }
    | { kind: 'pdb'; id: string }
    | StructureSource<ResolvedFile>
    | NativeSource<ResolvedFile>
    | CoordinatesSource<ResolvedFile>;

export type FileLoad = ReturnType<typeof fileSource<''>>;
export type Format = BuiltInTrajectoryFormat;

export interface LoadTrajectoryParams {
    model:
        | { kind: 'model-data'; data: string | Uint8Array<ArrayBuffer>; format?: BuiltInTrajectoryFormat }
        | { kind: 'topology-data'; data: string | Uint8Array<ArrayBuffer>; format: BuiltInTopologyFormat };
    coordinates: { kind: 'coordinates-data'; data: string | Uint8Array<ArrayBuffer>; format: BuiltInCoordinatesFormat };
    preset?: keyof PresetTrajectoryHierarchy;
}

const TOPOLOGY_FORMATS = new Set(['psf', 'prmtop', 'top']);

export function isTopologyFormat(format: string) {
    return typeof format === 'string' && TOPOLOGY_FORMATS.has(format.toLowerCase());
}

export function bytesToData(value: Bytes | string, isBinary: boolean) {
    if (typeof value === 'string') return value;
    const bytes = toUint8Array(value);
    return isBinary ? bytes as Uint8Array<ArrayBuffer> : new TextDecoder().decode(bytes);
}

// Mol*'s binary parsers (DCD, TRR, NetCDF) read `data.buffer` from offset 0, so copy any view
// that does not span its entire backing ArrayBuffer before passing it into Mol*.
function ownBinaryData(data: string | Uint8Array<ArrayBuffer>): string | Uint8Array<ArrayBuffer> {
    if (typeof data === 'string') return data;
    return data.byteOffset !== 0 || data.byteLength !== data.buffer.byteLength
        ? data.slice()
        : data;
}

function fileSource<P extends string = ''>(file: ResolvedFile, prefix = '' as P) {
    return {
        kind: `${prefix}data` as const,
        data: ownBinaryData(bytesToData(file.data, file.binary)),
        format: file.format,
    };
}

async function fetchServedFile(
    file: FileSource | ServedFile,
    aborts?: Set<AbortController>,
): Promise<ResolvedFile | null> {
    if (!('url' in file)) return file;
    return withServedFetch<ResolvedFile | null>(file.url, async response => {
        if (!response.ok || response.headers.get('x-anymol-file') !== '1') return null;
        if (!file.binary) {
            return { data: await response.text(), format: file.format, binary: false };
        }
        return { data: new Uint8Array(await response.arrayBuffer()), format: file.format, binary: true };
    }, aborts);
}

export async function resolveSourceFiles(
    source: Source,
    aborts?: Set<AbortController>,
): Promise<ResolvedSource | null> {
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
    if (source.kind === 'coordinates') {
        const model = await fetchServedFile(source.model, aborts);
        return model ? { ...source, model } : null;
    }
    return source;
}

export function getStructureSource(source: ResolvedSource) {
    if (source.kind === 'pdb') return { kind: 'pdb' as const, id: source.id };
    if (source.kind === 'structure' || source.kind === 'coordinates') return fileSource(source.model);
    return null;
}

export function getTrajectorySource(source: ResolvedSource): LoadTrajectoryParams | null {
    if (source.kind !== 'native') return null;
    return {
        model: fileSource(source.model, isTopologyFormat(source.model.format) ? 'topology-' : 'model-'),
        coordinates: fileSource(source.coordinates, 'coordinates-'),
    } as LoadTrajectoryParams;
}

export function resolveTrajectoryFormat(plugin: PluginContext, format: BuiltInTrajectoryFormat): BuiltInTrajectoryFormat {
    try {
        if (plugin.dataFormats.get(format)) return format;
    } catch {
        // Fall through to case-insensitive lookup.
    }
    const lower = format.toLowerCase();
    if (lower !== format) {
        try {
            if (plugin.dataFormats.get(lower)) return lower as BuiltInTrajectoryFormat;
        } catch {
            // Fall through and let Mol* report the original format error.
        }
    }
    return format;
}

async function loadStructureFromData(
    plugin: PluginContext,
    data: string | Uint8Array<ArrayBuffer>,
    format: BuiltInTrajectoryFormat,
) {
    await plugin.initialized;
    const raw = await plugin.builders.data.rawData({ data: ownBinaryData(data) });
    const trajectory = await plugin.builders.structure.parseTrajectory(raw, resolveTrajectoryFormat(plugin, format));
    await plugin.builders.structure.hierarchy.applyPreset(trajectory, 'default');
}

async function loadPdb(plugin: PluginContext, pdb: string) {
    await plugin.initialized;
    const params = DownloadStructure.createDefaultParams(plugin.state.data.root.obj!, plugin);
    const provider = plugin.config.get(PluginConfig.Download.DefaultPdbProvider)!;
    return plugin.runTask(plugin.state.data.applyAction(DownloadStructure, {
        source: {
            name: 'pdb',
            params: {
                provider: {
                    id: pdb,
                    server: {
                        name: provider,
                        params: PdbDownloadProvider[provider].defaultValue as any,
                    },
                },
                options: params.source.params.options,
            },
        },
    }));
}

function getDataFormat(plugin: PluginContext, format: string) {
    try {
        const exact = plugin.dataFormats.get(format);
        if (exact) return exact;
    } catch {
        // Fall through to case-insensitive lookup.
    }
    const lower = format.toLowerCase();
    if (lower === format) return undefined;
    try {
        return plugin.dataFormats.get(lower);
    } catch {
        return undefined;
    }
}

async function loadTrajectory(plugin: PluginContext, params: LoadTrajectoryParams) {
    await plugin.initialized;
    let model: StateObjectSelector<PluginStateObject.Molecule.Model | PluginStateObject.Molecule.Topology> | undefined;
    if (params.model.kind === 'model-data') {
        const data = await plugin.builders.data.rawData({ data: ownBinaryData(params.model.data) });
        const trajectory = await plugin.builders.structure.parseTrajectory(
            data,
            resolveTrajectoryFormat(plugin, params.model.format ?? 'mmcif'),
        );
        model = await plugin.builders.structure.createModel(trajectory);
    } else {
        const data = await plugin.builders.data.rawData({ data: ownBinaryData(params.model.data) });
        const provider = getDataFormat(plugin, params.model.format);
        if (!provider) throw new Error(`Unsupported topology format: ${params.model.format}`);
        const parsed = await provider.parse(plugin, data) as {
            topology?: StateObjectSelector<PluginStateObject.Molecule.Topology>;
        };
        model = parsed?.topology;
    }
    // Mol*'s TRR parser byte-swaps coordinates in place on data.buffer, so always hand it a fresh copy.
    const coordRaw = params.coordinates.format.toLowerCase() === 'trr' && typeof params.coordinates.data !== 'string'
        ? params.coordinates.data.slice()
        : ownBinaryData(params.coordinates.data);
    const coordData = await plugin.builders.data.rawData({ data: coordRaw });
    const coordProvider = getDataFormat(plugin, params.coordinates.format);
    if (!coordProvider) throw new Error(`Unsupported coordinates format: ${params.coordinates.format}`);
    const coords = await coordProvider.parse(plugin, coordData) as StateObjectSelector | undefined;
    if (!model?.isOk || !coords?.isOk) {
        return { model, coords, preset: undefined };
    }
    const trajectory = await plugin.build().toRoot()
        .apply(TrajectoryFromModelAndCoordinates, {
            modelRef: model.ref,
            coordinatesRef: coords.ref,
        }, { dependsOn: [model.ref, coords.ref] })
        .commit();
    const preset = await plugin.builders.structure.hierarchy.applyPreset(trajectory, params.preset ?? 'default');
    return { model, coords, preset };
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
    source: Exclude<ResolvedSource, CoordinatesSource<ResolvedFile>>,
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
        await loadStructureFromData(plugin, structureSource.data, structureSource.format as Format);
    }
    if (!plugin.managers?.structure?.hierarchy?.current?.structures?.length) {
        const err = stateTreeError(plugin);
        if (err) throw new Error(err);
    }
    return null;
}
