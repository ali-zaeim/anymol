import type { Camera } from 'molstar/lib/mol-canvas3d/camera';
import { Canvas3DParams } from 'molstar/lib/mol-canvas3d/canvas3d';
import type { PartialCanvas3DProps } from 'molstar/lib/mol-canvas3d/canvas3d';
import { Vec3 } from 'molstar/lib/mol-math/linear-algebra/3d/vec3';
import type { PluginContext } from 'molstar/lib/mol-plugin/context';
import { ParamDefinition as PD } from 'molstar/lib/mol-util/param-definition';
import type { CameraState, ViewportSettings } from '../types.ts';

const RAD_TO_DEG = 180 / Math.PI;
const DEG_TO_RAD = Math.PI / 180;

const VISUAL_CANVAS_KEYS = [
    'renderer',
    'postprocessing',
    'marking',
    'illumination',
    'multiSample',
    'sceneRadiusFactor',
    'dpoitIterations',
] as const;

function isPlainObject(value: unknown): value is Record<string, any> {
    return typeof value === 'object' && value !== null && !Array.isArray(value) && !ArrayBuffer.isView(value);
}

function isTaggedParams(value: unknown): value is { name: string; params: Record<string, any> } {
    return isPlainObject(value) && typeof value.name === 'string' && 'params' in value && isPlainObject(value.params);
}

function cloneJson(value: unknown): any {
    if (value === null || typeof value === 'boolean' || typeof value === 'number' || typeof value === 'string') {
        return value;
    }
    if (ArrayBuffer.isView(value)) {
        return Array.from(value as unknown as ArrayLike<number>, Number);
    }
    if (Array.isArray(value)) {
        return value.map(cloneJson);
    }
    if (isPlainObject(value)) {
        const copy: Record<string, any> = {};
        for (const [key, item] of Object.entries(value)) {
            if (item !== undefined) copy[key] = cloneJson(item);
        }
        return copy;
    }
    return undefined;
}

function deepEqual(a: unknown, b: unknown): boolean {
    if (Object.is(a, b)) return true;
    if (typeof a !== typeof b || a === null || b === null) return false;
    if (Array.isArray(a) && Array.isArray(b)) {
        return a.length === b.length && a.every((item, index) => deepEqual(item, b[index]));
    }
    if (isPlainObject(a) && isPlainObject(b)) {
        const keysA = Object.keys(a);
        const keysB = Object.keys(b);
        return keysA.length === keysB.length && keysA.every(key => key in b && deepEqual(a[key], b[key]));
    }
    return false;
}

function diffValue(baseline: unknown, current: unknown): unknown {
    if (deepEqual(baseline, current)) return undefined;
    if (isTaggedParams(baseline) && isTaggedParams(current)) {
        if (baseline.name !== current.name) return cloneJson(current);
        const diffParams = diffValue(baseline.params, current.params);
        return diffParams === undefined ? undefined : { name: current.name, params: diffParams };
    }
    if (isPlainObject(baseline) && isPlainObject(current)) {
        const diff: Record<string, any> = {};
        for (const [key, value] of Object.entries(current)) {
            if (value === undefined) continue;
            const changed = diffValue(baseline[key], value);
            if (changed !== undefined) diff[key] = changed;
        }
        return Object.keys(diff).length ? diff : undefined;
    }
    return cloneJson(current);
}

function mergeValue(baseline: unknown, override: unknown): any {
    if (override === undefined) return cloneJson(baseline);
    if (isTaggedParams(override)) {
        if (isTaggedParams(baseline) && baseline.name === override.name) {
            return { name: override.name, params: mergeValue(baseline.params, override.params) };
        }
        return cloneJson(override);
    }
    if (isPlainObject(baseline) && isPlainObject(override)) {
        const merged = cloneJson(baseline) as Record<string, any>;
        for (const [key, value] of Object.entries(override)) {
            if (value === undefined) continue;
            merged[key] = key in merged ? mergeValue(merged[key], value) : cloneJson(value);
        }
        return merged;
    }
    return cloneJson(override);
}

function vec3ToTuple(v: ArrayLike<number> | undefined): [number, number, number] | null {
    if (!v || v.length < 3) return null;
    const x = Number(v[0]);
    const y = Number(v[1]);
    const z = Number(v[2]);
    return Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z) ? [x, y, z] : null;
}

/** Serialize a Mol* `Camera.Snapshot` into Anymol's JSON-friendly `CameraState` (fov in degrees). */
export function serializeCameraSnapshot(snapshot: Partial<Camera.Snapshot> | null | undefined): CameraState | null {
    if (!snapshot || typeof snapshot.radius !== 'number' || !(snapshot.radius > 0)) return null;
    const position = vec3ToTuple(snapshot.position);
    const target = vec3ToTuple(snapshot.target);
    const up = vec3ToTuple(snapshot.up);
    if (!position || !target || !up) return null;
    const fovRad = Number(snapshot.fov);
    const fog = Number(snapshot.fog);
    const minNear = Number(snapshot.minNear);
    const minFar = Number(snapshot.minFar);
    if (!Number.isFinite(fovRad) || !Number.isFinite(fog) || !Number.isFinite(minNear) || !Number.isFinite(minFar)) {
        return null;
    }
    return {
        mode: snapshot.mode === 'orthographic' ? 'orthographic' : 'perspective',
        position,
        target,
        up,
        fov: fovRad * RAD_TO_DEG,
        radius: Number(snapshot.radius),
        fog,
        clip_far: Boolean(snapshot.clipFar),
        min_near: minNear,
        min_far: minFar,
    };
}

/** Convert an Anymol `CameraState` (full or partial) into a Mol* `Partial<Camera.Snapshot>`. */
export function toMolstarCameraSnapshot(state: CameraState): Partial<Camera.Snapshot> {
    const out: Partial<Camera.Snapshot> = {};
    if (state.mode !== undefined) out.mode = state.mode;
    if (state.position !== undefined) out.position = Vec3.create(state.position[0], state.position[1], state.position[2]);
    if (state.target !== undefined) out.target = Vec3.create(state.target[0], state.target[1], state.target[2]);
    if (state.up !== undefined) out.up = Vec3.create(state.up[0], state.up[1], state.up[2]);
    if (state.fov !== undefined) out.fov = state.fov * DEG_TO_RAD;
    if (state.radius !== undefined) out.radius = state.radius;
    if (state.fog !== undefined) out.fog = state.fog;
    if (state.clip_far !== undefined) out.clipFar = state.clip_far;
    if (state.min_near !== undefined) out.minNear = state.min_near;
    if (state.min_far !== undefined) out.minFar = state.min_far;
    return out;
}

/** Apply an Anymol `CameraState` to Mol*'s camera, preserving omitted fields when already framed. */
export function applyCameraState(plugin: PluginContext, state: CameraState, durationMs = 0) {
    const patch = toMolstarCameraSnapshot(state);
    if (!Object.keys(patch).length) return;
    const camera = plugin.canvas3d?.camera;
    let snapshot: Partial<Camera.Snapshot> = patch;
    let current: Camera.Snapshot | undefined;
    if (camera?.getSnapshot) {
        const existing = camera.getSnapshot();
        if (existing && existing.radius > 0) {
            current = existing;
            snapshot = { ...existing, ...patch };
        }
    }
    if (durationMs > 0 && current && patch.mode && patch.mode !== current.mode && camera?.setState) {
        // Mol*'s CameraTransitionManager skips animation whenever projection mode changes;
        // switch mode in-place at the current pose first so pose interpolation still animates.
        camera.setState({ ...current, mode: patch.mode }, 0);
    }
    if (plugin.managers?.camera?.setSnapshot) {
        plugin.managers.camera.setSnapshot(snapshot, durationMs);
    } else if (plugin.canvas3d?.requestCameraReset) {
        plugin.canvas3d.requestCameraReset({ snapshot, durationMs });
    }
    plugin.events?.canvas3d?.settingsUpdated?.next(undefined);
    plugin.canvas3d?.requestDraw?.();
}

/** Extract the visual subset of Mol*'s `Canvas3D` and `Canvas3DContext` props (excluding background & camera pose). */
export function readViewportSettings(plugin: PluginContext): ViewportSettings {
    const props = plugin.canvas3d?.props as Record<string, any> | undefined;
    const settings: ViewportSettings = {};
    if (props) {
        for (const key of VISUAL_CANVAS_KEYS) {
            if (props[key] === undefined) continue;
            const cloned = cloneJson(props[key]);
            if (key === 'renderer' && isPlainObject(cloned)) {
                delete cloned.backgroundColor;
            }
            settings[key] = cloned;
        }
        if (isPlainObject(props.camera)) {
            const camVisual: Record<string, any> = {};
            if (props.camera.helper !== undefined) camVisual.helper = cloneJson(props.camera.helper);
            if (props.camera.stereo !== undefined) camVisual.stereo = cloneJson(props.camera.stereo);
            if (Object.keys(camVisual).length) settings.camera = camVisual;
        }
    }
    const transparency = plugin.canvas3dContext?.props?.transparency;
    if (typeof transparency === 'string') {
        settings.transparency = transparency;
    }
    return settings;
}

/** Return only the viewport settings that differ from `baseline`, preserving Mol* `{ name, params }` unions. */
export function diffViewportSettings(baseline: ViewportSettings, current: ViewportSettings): ViewportSettings {
    const diff = diffValue(baseline, current);
    return isPlainObject(diff) ? diff : {};
}

/** Read the effective Anymol background value from Mol*'s `Canvas3D` props. */
export function readCanvasBackground(
    plugin: PluginContext,
    defaultBackground: number,
): number | 'transparent' | null | undefined {
    const props = plugin.canvas3d?.props;
    if (!props) return undefined;
    if (props.transparentBackground) return 'transparent';
    const color = props.renderer?.backgroundColor;
    if (typeof color !== 'number') return undefined;
    return color === defaultBackground ? null : color;
}

/** Reset Mol*'s visual `Canvas3D` settings to `baseline` merged with `override`, without clobbering camera or background. */
export function applyViewportSettings(
    plugin: PluginContext,
    baseline: ViewportSettings,
    override: ViewportSettings,
) {
    const canvas = plugin.canvas3d;
    if (!canvas?.setProps) return;
    const merged = mergeValue(baseline, override) as ViewportSettings;
    const { transparency, ...canvasInput } = merged;

    let normalized: Record<string, any>;
    if (Object.keys(canvasInput).length) {
        try {
            normalized = PD.normalizeParams(Canvas3DParams, canvasInput, 'children') as Record<string, any>;
        } catch {
            normalized = canvasInput;
        }
    } else {
        normalized = {};
    }

    const patch: Record<string, any> = {};
    for (const key of VISUAL_CANVAS_KEYS) {
        if (key in canvasInput && normalized[key] !== undefined) {
            const value = cloneJson(normalized[key]);
            if (key === 'renderer' && isPlainObject(value)) {
                delete value.backgroundColor;
            }
            patch[key] = value;
        }
    }
    if (isPlainObject(canvasInput.camera) && isPlainObject(normalized.camera)) {
        const camPatch: Record<string, any> = {};
        if ('helper' in canvasInput.camera && normalized.camera.helper !== undefined) {
            camPatch.helper = cloneJson(normalized.camera.helper);
        }
        if ('stereo' in canvasInput.camera && normalized.camera.stereo !== undefined) {
            camPatch.stereo = cloneJson(normalized.camera.stereo);
        }
        if (Object.keys(camPatch).length) patch.camera = camPatch;
    }

    if (Object.keys(patch).length) {
        canvas.setProps(patch as PartialCanvas3DProps);
        plugin.events?.canvas3d?.settingsUpdated?.next(undefined);
    }

    if (
        typeof transparency === 'string'
        && plugin.canvas3dContext?.setProps
        && plugin.canvas3dContext.props?.transparency !== transparency
    ) {
        plugin.canvas3dContext.setProps({ transparency: transparency as 'blended' | 'wboit' | 'dpoit' });
    }
}
