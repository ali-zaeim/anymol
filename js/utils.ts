import type { AnyModel } from '@anywidget/types';
import {
    bytesToFloat32Array,
    decodeCoordinates,
    hasBytes,
    toUint8Array,
} from './codec.ts';

export { bytesToFloat32Array, decodeCoordinates, hasBytes, toUint8Array };

const SERVED_FILE_TIMEOUT_MS = 5000;

export function subscribe<T extends Record<string, any>>(
    model: AnyModel<T>,
    name: `change:${keyof T & string}` | 'msg:custom',
    callback: (...args: any[]) => void,
) {
    model.on(name, callback);
    return () => model.off(name, callback);
}

/** Serialize Mol* state-tree mutations so concurrent builders never overwrite snapshots. */
export type StateEdits = <T>(edit: () => Promise<T>) => Promise<T>;

export function createStateEdits(): StateEdits {
    let last: Promise<unknown> = Promise.resolve();
    return edit => {
        const result = last.then(edit);
        last = result.catch(() => {});
        return result;
    };
}

export function errorMessage(error: unknown): string {
    return (error as Error | undefined)?.message || String(error);
}

export async function withServedFetch<T>(
    url: string,
    read: (response: Response) => Promise<T>,
    aborts?: Set<AbortController>,
    externalSignal?: AbortSignal,
): Promise<T | null> {
    if (externalSignal?.aborted) return null;
    const controller = new AbortController();
    const onExternalAbort = () => controller.abort();
    externalSignal?.addEventListener('abort', onExternalAbort, { once: true });
    aborts?.add(controller);
    const timer = setTimeout(() => controller.abort(), SERVED_FILE_TIMEOUT_MS);
    try {
        const response = await fetch(url, { signal: controller.signal, cache: 'no-store' });
        return await read(response);
    } catch {
        return null;
    } finally {
        clearTimeout(timer);
        externalSignal?.removeEventListener('abort', onExternalAbort);
        aborts?.delete(controller);
    }
}
