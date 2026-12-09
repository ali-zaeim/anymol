export { compileMolstar, installDomStub } from '../js/tools/molstar-names.mjs';

// Eventful anywidget model for controller tests, with transport calls retained.
export function modelFixture(initial = {}, { onSet, onSave, onSend } = {}) {
    const values = new Map(Object.entries(initial));
    const listeners = new Map();
    const model = {
        values, listeners, sent: [], saves: 0,
        emit(name, ...args) {
            for (const callback of [...(listeners.get(name) || [])]) callback(...args);
        },
        get: name => values.get(name),
        set(name, value) {
            if (values.get(name) === value) return;
            values.set(name, value);
            onSet?.(name, value);
            model.emit(`change:${name}`);
        },
        on(name, callback) {
            if (!listeners.has(name)) listeners.set(name, new Set());
            listeners.get(name).add(callback);
        },
        off(name, callback) { listeners.get(name)?.delete(callback); },
        send(message) {
            model.sent.push(message);
            onSend?.(message);
        },
        save_changes() {
            model.saves++;
            onSave?.();
        },
    };
    return model;
}

export function deferred() {
    let resolve, reject;
    const promise = new Promise((done, fail) => { resolve = done; reject = fail; });
    return { promise, resolve, reject };
}
