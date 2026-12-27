import type { AnyModel } from '@anywidget/types';
import type { Bytes, FrameEncoding } from './codec.ts';

export type { Bytes, FrameEncoding };
export type Model = AnyModel<Traits>;

export type NormalizedSelection = 'all' | MolstarSelection[];

export interface MolstarSelection {
    chain?: string | string[];
    resid?: number | number[];
    resid_range?: [number | null, number | null];
    resname?: string | string[];
    atom_name?: string | string[];
    atom_index?: number | number[];
    polymer_only?: boolean;
    within?: { distance: number; selection: NormalizedSelection; include_target?: boolean };
    whole_residues?: boolean;
    exclude?: NormalizedSelection;
    vmd?: string;
    pymol?: string;
    jmol?: string;
    molscript?: string;
}

export type FileSource = { data: Bytes; format: string; binary: boolean };
export type ServedFile = { url: string; format: string; binary: boolean };

export interface StructureSource<File = FileSource | ServedFile> {
    kind: 'structure';
    model: File;
}

export interface NativeSource<File = FileSource | ServedFile> {
    kind: 'native';
    model: File;
    coordinates: File;
}

export interface CoordinatesSource<File = FileSource | ServedFile> {
    kind: 'coordinates';
    model: File;
    frame_count: number;
    atom_count: number;
    frames_data: Bytes;
    frames_url?: string | null;
}

export type Source =
    | { kind: 'empty' }
    | { kind: 'pdb'; id: string }
    | StructureSource
    | NativeSource
    | CoordinatesSource;

export type LoadableSource =
    | { kind: 'empty' }
    | { kind: 'pdb'; id: string }
    | StructureSource<FileSource>
    | NativeSource<FileSource>
    | CoordinatesSource<FileSource>;

export type FrameFetcher = (frame: number, signal: AbortSignal) => Promise<Float32Array>;

export interface RepresentationSpec {
    type: string;
    selection: NormalizedSelection;
    color: number | null;
    color_theme: string | null;
    opacity: number | null;
    params: Record<string, any>;
}

export interface RepresentationState {
    revision: number;
    keep_defaults: boolean;
    items: RepresentationSpec[];
}

export interface ColorEntry {
    selection: NormalizedSelection;
    color: number;
}

export interface ColorState {
    revision: number;
    items: ColorEntry[];
    non_selected_color: number | null;
}

export interface TooltipEntry {
    selection: NormalizedSelection;
    text: string;
}

export interface TooltipState {
    revision: number;
    items: TooltipEntry[];
}

export interface Measurement {
    type: string;
    selections: NormalizedSelection[];
    params: Record<string, any>;
}

export interface MeasurementState {
    revision: number;
    items: Measurement[];
}

export interface InteractionEntry {
    selection: NormalizedSelection;
    partner: NormalizedSelection;
    kinds: Record<string, Record<string, number | boolean>> | null;
}

export interface InteractionState {
    revision: number;
    items: InteractionEntry[];
}

export interface FocusRequest {
    revision: number;
    seq?: number;
    selections: NormalizedSelection;
}

export type CameraMode = 'perspective' | 'orthographic';

export interface CameraState {
    mode?: CameraMode;
    position?: [number, number, number];
    target?: [number, number, number];
    up?: [number, number, number];
    fov?: number;
    radius?: number;
    fog?: number;
    clip_far?: boolean;
    min_near?: number;
    min_far?: number;
}

export interface CameraRequest {
    revision: number;
    seq?: number;
    snapshot: CameraState;
    duration_ms: number;
}

export type ViewportSettings = Record<string, any>;

export interface ViewportState {
    revision: number;
    settings: ViewportSettings;
}

export interface SceneSnapshot {
    representations: RepresentationState;
    colors: ColorState;
    tooltips: TooltipState;
    measurements: MeasurementState;
    interactions: InteractionState;
    focus: FocusRequest;
    camera: CameraRequest;
    viewport: ViewportState;
}

export interface ShownReport {
    revision: number;
    status: 'ready' | 'error';
    selection_error: string;
    representation_error: string;
}

export interface Traits {
    _width: string;
    _height: string;
    _show_panels: boolean;
    _controls: boolean;
    _background: number | 'transparent' | null;
    _source: Source;
    _native_frame_count: number;
    _file_request: boolean;
    frame: number;
    displayed_frame: number;
    playing: boolean;
    _playback_interval_ms: number;
    _playback_loop: boolean;
    _representations: RepresentationState;
    _colors: ColorState;
    _tooltips: TooltipState;
    _measurements: MeasurementState;
    _interactions: InteractionState;
    _focus: FocusRequest;
    _camera: CameraRequest;
    _viewport: ViewportState;
    _viewport_state: ViewportSettings;
    camera: CameraState | Record<string, never>;
    viewer_error: Record<string, unknown>;
    _revision: number;
    _shown: ShownReport | Record<string, never>;
}

export interface FrameRequest {
    type: 'trajectory_frame_request';
    request_id: string;
    frame: number;
}

interface FrameReplyBase {
    request_id: string;
    frame: number;
}

export type FrameReply =
    | (FrameReplyBase & FrameEncoding & { type: 'trajectory_frame' })
    | (FrameReplyBase & { type: 'trajectory_frame_error'; error: string });
