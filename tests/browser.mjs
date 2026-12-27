// Run against real DOM, WebGL and Mol* via browser.html; no network data needed.
import widget from '../src/anymol/static/molstar.js';

const output = document.querySelector('#results');
const host = document.querySelector('#viewer');
const encoder = new TextEncoder();

function packTestTopology({ atomCount, bondCount = 0, strings = {}, scalars = {}, columns = {} }) {
    const chunks = [];
    const columnSpecs = {};
    let bodyLength = 0;
    for (const [name, { dtype, data }] of Object.entries(columns)) {
        const raw = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        columnSpecs[name] = { dtype, offset: bodyLength, byte_length: raw.byteLength };
        chunks.push(raw);
        const pad = (-raw.byteLength) & 3;
        if (pad) chunks.push(new Uint8Array(pad));
        bodyLength += raw.byteLength + pad;
    }
    let headerBytes = encoder.encode(JSON.stringify({
        atom_count: atomCount,
        bond_count: bondCount,
        strings,
        scalars,
        columns: columnSpecs,
    }));
    const headerPad = (-headerBytes.byteLength) & 3;
    if (headerPad) {
        const padded = new Uint8Array(headerBytes.byteLength + headerPad);
        padded.set(headerBytes);
        padded.fill(0x20, headerBytes.byteLength);
        headerBytes = padded;
    }
    const prefix = new Uint8Array(12);
    const dv = new DataView(prefix.buffer);
    dv.setUint32(0, 0x50544d41, true);
    dv.setUint32(4, 1, true);
    dv.setUint32(8, headerBytes.byteLength, true);
    const out = new Uint8Array(12 + headerBytes.byteLength + bodyLength);
    let offset = 0;
    for (const part of [prefix, headerBytes, ...chunks]) {
        out.set(part, offset);
        offset += part.byteLength;
    }
    return out;
}

const pdb = [
    'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N',
    'ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C',
    'ATOM      3  C   ALA A   1       2.000   1.350   0.000  1.00  0.00           C',
    'ATOM      4  N   GLY A   2       3.350   1.350   0.000  1.00  0.00           N',
    'ATOM      5  CA  GLY A   2       4.000   2.700   0.000  1.00  0.00           C',
    'ATOM      6  C   GLY A   2       5.450   2.700   0.000  1.00  0.00           C',
    'END', '',
].join('\n');
const modelSource = { format: 'pdb', binary: false, data: encoder.encode(pdb) };
const topologyModelSource = {
    format: 'anymol-topology',
    binary: true,
    data: packTestTopology({
        atomCount: 6,
        strings: { atom_names: ['C', 'CA', 'N'], comp_ids: ['ALA', 'GLY'], elements: ['C', 'N'], chain_ids: ['A'] },
        columns: {
            atom_name: { dtype: 'u1', data: new Uint8Array([2, 1, 0, 2, 1, 0]) },
            comp_id: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 1, 1, 1]) },
            element: { dtype: 'u1', data: new Uint8Array([1, 0, 0, 1, 0, 0]) },
            seq_id: { dtype: 'i2', data: new Int16Array([1, 1, 1, 2, 2, 2]) },
            residue_index: { dtype: 'u1', data: new Uint8Array([0, 0, 0, 1, 1, 1]) },
        },
    }),
};
const coordinates = Float32Array.from(Array.from({ length: 4 }, (_, frame) => [
    ...[0, 1.45, 2, 3.35, 4, 5.45].map(x => x + frame),
    0, 0, 1.35, 1.35, 2.7, 2.7,
    0, 0, 0, 0, 0, 0,
]).flat());
const bytes = new Uint8Array(coordinates.buffer);
const lammpstrj = [0, 1].map(frame => [
    'ITEM: TIMESTEP', frame, 'ITEM: NUMBER OF ATOMS', 6,
    'ITEM: BOX BOUNDS pp pp pp', '0 10', '0 10', '0 10', 'ITEM: ATOMS id type x y z',
    ...Array.from({ length: 6 }, (_, atom) =>
        `${atom + 1} 1 ${coordinates[frame * 18 + atom]} ${coordinates[frame * 18 + 6 + atom]} 0`),
].join('\n')).join('\n') + '\n';
const coordinateSource = preload => ({
    kind: 'coordinates',
    model: topologyModelSource,
    frame_count: 4,
    atom_count: 6,
    frames_data: preload ? bytes : new Uint8Array(),
});

function assert(value, message) {
    if (!value) throw new Error(message);
}
async function until(condition, message) {
    const start = performance.now();
    while (!condition()) {
        if (performance.now() - start > 15000) throw new Error(`Timed out: ${message}`);
        await new Promise(resolve => setTimeout(resolve, 20));
    }
}
function pointer(canvas, type, clientX, clientY) {
    canvas.dispatchEvent(new MouseEvent(type, { clientX, clientY, bubbles: true, composed: true }));
}
function* scan(canvas) {
    const rect = canvas.getBoundingClientRect();
    for (let row = 0; row < 15; row++) {
        const y = rect.top + rect.height / 2 + (row % 2 ? 1 : -1) * Math.ceil(row / 2) * 8;
        for (let x = rect.left + rect.width * 0.2; x < rect.right - rect.width * 0.2; x += 8) yield [x, y];
    }
}
function* near(x, y) {
    for (let r = 2; r <= 24; r += 2) yield* [[x + r, y], [x, y + r], [x - r, y], [x, y - r]];
}
function molstarPlugin(el) {
    const node = el.querySelector('.msp-plugin');
    const key = Object.keys(node).find(name => name.startsWith('__reactFiber$'));
    for (let fiber = node[key]; fiber; fiber = fiber.return) {
        const plugin = fiber.memoizedProps?.plugin;
        if (plugin) return plugin;
    }
    throw new Error('The Mol* plugin is not in the React tree.');
}
function molstarState(el) {
    return [...molstarPlugin(el).state.data.cells.values()]
        .flatMap(cell => [cell.transform.transformer.id, ...(cell.transform.tags || [])]).join(' ');
}
function toasts(el) {
    return [...el.querySelectorAll('.msp-toast-message')].map(node => node.textContent).join(' ');
}
function hoversAtom(el) {
    return molstarPlugin(el).behaviors.interaction.hover.value.current.loci.kind === 'element-loci';
}
function atomAt(el, [x, y]) {
    const { canvas3d } = molstarPlugin(el);
    const rect = el.querySelector('canvas').getBoundingClientRect();
    const pick = canvas3d.identify([x - rect.left, y - rect.top]);
    return !!pick && canvas3d.getLoci(pick.id).loci.kind === 'element-loci';
}
async function hover(el, points = scan(el.querySelector('canvas'))) {
    const canvas = el.querySelector('canvas');
    const rect = canvas.getBoundingClientRect();
    let point = null;
    for (const candidate of points) {
        if (atomAt(el, candidate)) { point = candidate; break; }
    }
    if (!point) throw new Error('No atom found under the pointer.');
    const [x, y] = point;
    try {
        pointer(canvas, 'mousemove', x, y);
        await until(() => hoversAtom(el), 'atom hover');
        await until(() => el.querySelector('.msp-highlight-info'), 'hover label');
        return { label: el.querySelector('.msp-highlight-info').textContent, x, y };
    } finally {
        pointer(canvas, 'mousemove', rect.left - 10, rect.top - 10);
        await until(() => !hoversAtom(el), 'pointer left');
    }
}
function fixture(size) {
    const values = {
        _source: coordinateSource(true),
        _width: '100%',
        _height: 'auto',
        ...size,
        _show_panels: false,
        _controls: true,
        _native_frame_count: 0,
        _file_request: false,
        _background: null,
        camera: {},
        frame: 0,
        displayed_frame: -1,
        playing: false,
        _playback_loop: false,
        _playback_interval_ms: 1000 / 30,
        viewer_error: {},
        _revision: 0,
        _shown: {},
        _colors: { revision: 0, items: [], non_selected_color: null },
        _tooltips: { revision: 0, items: [] },
        _measurements: { revision: 0, items: [] },
        _interactions: { revision: 0, items: [] },
        _focus: { revision: 0, seq: 0, selections: 'all' },
        _camera: { revision: 0, seq: 0, snapshot: {}, duration_ms: 0 },
        _viewport: { revision: 0, settings: {} },
        _viewport_state: {},
        _representations: {
            revision: 1,
            keep_defaults: false,
            items: [{
                type: 'ball-and-stick',
                selection: 'all',
                color: 0x4488ff,
                color_theme: null,
                opacity: null,
                params: {},
            }],
        },
    };
    const listeners = new Map();
    const sent = [];
    const savedFrames = [];
    const renderedFrames = [];
    const model = {
        get: name => values[name],
        set(name, value) {
            if (values[name] === value) return;
            values[name] = value;
            if (name === 'displayed_frame') renderedFrames.push(value);
            for (const callback of listeners.get(`change:${name}`) || []) callback();
        },
        on(name, callback) {
            if (!listeners.has(name)) listeners.set(name, new Set());
            listeners.get(name).add(callback);
        },
        off(name, callback) { listeners.get(name)?.delete(callback); },
        save_changes() { savedFrames.push(values.displayed_frame); },
        send(request) {
            sent.push(request);
            setTimeout(() => {
                for (const callback of listeners.get('msg:custom') || []) {
                    callback(
                        { ...request, type: 'trajectory_frame', atom_count: 6 },
                        [bytes.subarray(request.frame * 72, (request.frame + 1) * 72)],
                    );
                }
            }, 10);
        },
    };
    return { model, sent, listeners, savedFrames, renderedFrames };
}

async function check(shadow) {
    const { model, sent, listeners, savedFrames, renderedFrames } = fixture(
        shadow ? { _height: '300px', _width: '80%' } : {},
    );
    const root = document.createElement('div');
    host.appendChild(root);
    let el = root;
    if (shadow) {
        const shadowRoot = root.attachShadow({ mode: 'open' });
        const css = document.createElement('link');
        css.rel = 'stylesheet';
        css.href = new URL('../src/anymol/static/molstar.css', import.meta.url).href;
        shadowRoot.appendChild(css);
        el = document.createElement('div');
        shadowRoot.appendChild(el);
        await new Promise((resolve, reject) => { css.onload = resolve; css.onerror = reject; });
    }
    const cleanup = await widget.render({ model, el });
    const rendered = frame => model.get('displayed_frame') === frame;
    const load = source => {
        model.set('displayed_frame', -1);
        model.set('_source', source);
    };
    try {
        await until(() => rendered(0), 'preloaded first frame');
        await until(() => model.get('_shown').status === 'ready', 'display reports ready');
        assert(model.get('displayed_frame') === 0, 'first rendered-frame acknowledgment');
        assert(el.querySelector('canvas'), 'viewer canvas missing');

        const hasTooltips = () => molstarPlugin(el).managers.lociLabels.providers.some(p => p.priority === 200);
        model.set('_tooltips', { revision: 1, items: [{ selection: [{ chain: 'A' }], text: 'tooltip-check' }] });
        await until(hasTooltips, 'tooltips');
        const { label, x, y } = await hover(el);
        assert(label.includes('tooltip-check'), `custom tooltip missing from hover label: ${label}`);
        model.set('_tooltips', { revision: 2, items: [] });
        await until(() => !hasTooltips(), 'clearing tooltips');
        const plain = await hover(el, near(x, y));
        assert(!plain.label.includes('tooltip-check'), `cleared tooltip still shown: ${plain.label}`);

        const container = el.querySelector('.anymol-viewer');
        const size = container.getBoundingClientRect();
        if (!shadow) {
            assert(Math.abs(size.width / size.height - 16 / 9) < 0.01, 'default 16:9 viewer');
            return;
        }
        assert(
            container.style.height === '300px'
                && container.style.width === '80%'
                && !container.classList.contains('anymol-auto-height')
                && size.height === 300,
            'viewer size',
        );
        model.set('_height', 'auto');
        assert(
            container.style.height === 'auto' && container.classList.contains('anymol-auto-height'),
            'restoring auto height',
        );
        model.set('_height', '400');
        assert(
            container.classList.contains('anymol-auto-height') && container.getBoundingClientRect().height > 0,
            'invalid unitless height falls back to 16:9 instead of 0px',
        );
        model.set('_height', '300px');
        assert(
            container.style.height === '300px' && !container.classList.contains('anymol-auto-height'),
            'updating height in place',
        );

        model.set('_background', 0x112233);
        assert(
            !container.classList.contains('anymol-transparent')
                && molstarPlugin(el).canvas3d.props.renderer.backgroundColor === 0x112233
                && !molstarPlugin(el).canvas3d.props.transparentBackground,
            'solid background color',
        );
        model.set('_background', 'transparent');
        assert(
            container.classList.contains('anymol-transparent')
                && molstarPlugin(el).canvas3d.props.transparentBackground,
            'transparent background',
        );
        model.set('_background', null);
        assert(
            !container.classList.contains('anymol-transparent')
                && !molstarPlugin(el).canvas3d.props.transparentBackground,
            'default background restored',
        );

        const target = () => [...molstarPlugin(el).canvas3d.camera.state.target].join();
        const unfocused = target();
        model.set('_focus', { revision: 1, selections: [{ resid: 2 }] });
        await until(() => target() !== unfocused, 'focus');

        const controls = el.querySelector('.anymol-controls');
        const buttons = controls.querySelectorAll('button');
        assert(getComputedStyle(controls).display === 'flex', 'controls CSS missing');
        assert(buttons[0].disabled && !buttons[2].disabled, 'initial frame boundaries');
        const speed = controls.querySelector('select');
        assert(speed.getAttribute('aria-label') === 'FPS', 'FPS label');
        assert(speed.value === String(1000 / 30) && speed.selectedOptions[0].textContent === '30', 'default 30 FPS');
        assert([...speed.options].map(option => option.textContent).join(',') === 'Max,1,2,5,10,15,20,30,60', 'FPS choices');

        const slider = controls.querySelector('input[type="range"]');
        slider.value = '2';
        slider.dispatchEvent(new Event('input'));
        await until(() => rendered(2), 'slider seek');
        assert(model.get('displayed_frame') === 2 && savedFrames.at(-1) === 2, 'seek acknowledgment flushed');

        const frameInput = controls.querySelector('input[type="number"]');
        const counter = () => frameInput.value + frameInput.nextSibling.textContent;
        assert(counter() === '2/3' && slider.getAttribute('aria-valuetext') === 'Frame 2 (3 of 4)', `frame counter: ${counter()}`);
        const typeFrame = value => {
            frameInput.dispatchEvent(new FocusEvent('focus'));
            frameInput.value = value;
            frameInput.dispatchEvent(new Event('input'));
            frameInput.dispatchEvent(new FocusEvent('blur'));
        };
        typeFrame('1');
        await until(() => rendered(1) && counter() === '1/3', 'seek by frame number');
        typeFrame('9');
        await until(() => rendered(3) && counter() === '3/3', 'seek past the last frame');
        typeFrame('-2');
        await until(() => rendered(0) && counter() === '0/3', 'seek before the first frame');
        typeFrame('2');
        await until(() => rendered(2) && counter() === '2/3', 'seek back by frame number');

        model.set('_playback_interval_ms', 75);
        assert(speed.value === '75' && speed.selectedOptions[0].textContent === '13.33', 'custom FPS from Python');
        speed.value = String(1000 / 60);
        speed.dispatchEvent(new Event('change'));
        assert(model.get('_playback_interval_ms') === 1000 / 60, 'FPS selection preserves fractional interval');

        buttons[1].click();
        await until(() => rendered(3) && !model.get('playing'), 'play to end');
        assert(model.get('displayed_frame') === 3 && savedFrames.at(-1) === 3, 'final playback acknowledgment flushed');
        assert(buttons[2].disabled && buttons[1].getAttribute('aria-label') === 'Play', 'end-of-playback controls');

        model.set('frame', 0);
        await until(() => rendered(0), 'rewind for Max');
        renderedFrames.length = 0;
        speed.value = '200';
        speed.dispatchEvent(new Event('change'));
        buttons[1].click();
        const iconChanges = [];
        new MutationObserver(records => iconChanges.push(...records)).observe(
            buttons[1],
            { childList: true, attributes: true, subtree: true, attributeFilter: ['hidden'] },
        );
        speed.value = '0';
        speed.dispatchEvent(new Event('change'));
        assert(model.get('playing') && model.get('_playback_interval_ms') === 0, 'switch to Max while playing');
        await until(() => rendered(3) && !model.get('playing'), 'Max playback to end');
        assert(renderedFrames.join(',') === '1,2,3', 'Max must render every preloaded frame');
        assert(
            iconChanges.every(r => r.type === 'attributes') && iconChanges.length === 2,
            `Play/Pause icon mutated ${iconChanges.length} times during playback`,
        );

        buttons[3].click();
        assert(model.get('_playback_loop') && !buttons[2].disabled, 'loop controls');

        const panel = () => controls.getBoundingClientRect();
        const viewer = controls.parentElement.getBoundingClientRect();
        const handle = controls.querySelector('.anymol-handle');
        const drag = (from, dx, dy) => {
            const { left: dx0, top: dy0 } = from.getBoundingClientRect();
            const options = { pointerId: 1, isPrimary: true, bubbles: true, composed: true };
            for (const [type, moved] of [['pointerdown', 0], ['pointermove', 1], ['pointerup', 1]]) {
                from.dispatchEvent(new PointerEvent(type, { ...options, clientX: dx0 + moved * dx, clientY: dy0 + moved * dy }));
            }
        };
        const inCorner = () => Math.abs(panel().right - viewer.right + 8) < 1 && Math.abs(panel().bottom - viewer.bottom + 8) < 1;
        drag(handle, 1e4, 1e4);
        assert(inCorner(), 'drag panel into the corner');
        drag(buttons[3], -1e4, -1e4);
        drag(slider, -1e4, -1e4);
        assert(inCorner(), 'panel moved without its handle');
        drag(handle, -1e4, -1e4);
        assert(
            Math.abs(panel().left - viewer.left - 8) < 1 && Math.abs(panel().top - viewer.top - 8) < 1,
            'panel did not move back',
        );

        // Toggling `_controls` hides and restores the playback bar cleanly.
        model.set('_controls', false);
        await until(() => controls.hidden, 'hiding controls bar');
        model.set('_controls', true);
        await until(() => !controls.hidden, 'restoring controls bar');
        assert(sent.length === 0, 'preload unexpectedly contacted Python');

        load(coordinateSource(false));
        await until(() => rendered(3), 'stream source replacement');
        assert(sent.length, 'stream made no requests');
        model.set('frame', 0);
        await until(() => rendered(0), 'stream seek to uncached frame');
        assert(model.get('displayed_frame') === 0, 'stream render acknowledgment');
        buttons[3].click();
        renderedFrames.length = 0;
        buttons[1].click();
        await until(() => rendered(3) && !model.get('playing'), 'streamed Max playback');
        assert(renderedFrames.join(',') === '1,2,3', 'Max must render every streamed frame');

        let representationRevision = model.get('_representations').revision;
        const setRepresentations = async items => {
            const rev = model.get('_revision') + 1;
            model.set('_revision', rev);
            model.set('_representations', { revision: ++representationRevision, keep_defaults: false, items });
            await until(() => model.get('_shown').revision === rev, 'representation sync');
        };
        const rep = {
            type: 'ball-and-stick',
            selection: [{ resid: 1 }],
            color: 0xff8800,
            color_theme: null,
            opacity: 0.6,
            params: {},
        };
        await setRepresentations([rep]);
        await setRepresentations([{ ...rep, selection: [{ pymol: 'resn GLY and' }] }]);
        assert(model.get('_shown').selection_error.includes('pymol selection'), 'representation script error reported');
        await until(() => toasts(el).includes('pymol selection "resn GLY and"'), 'representation script toast');
        await setRepresentations([{ ...rep, selection: [{ atom_name: 'CA' }] }]);
        await until(() => !toasts(el), 'script toast hidden once cleared');

        model.set('frame', 2);
        await until(() => rendered(2), 'custom representation follows trajectory');

        const replayRev = model.get('_revision') + 1;
        model.set('_revision', replayRev);
        load(coordinateSource(true));
        model.set('_representations', {
            revision: ++representationRevision,
            keep_defaults: false,
            items: [rep, { ...rep, type: 'line', selection: 'all' }],
        });
        await until(() => rendered(2) && model.get('_shown').revision === replayRev, 'representations replay after load');
        await setRepresentations([rep]);

        const kinds = ['label', 'distance', 'angle', 'dihedral', 'orientation', 'plane'];
        const measured = () => kinds.every(kind => molstarState(el).includes(`structure-selections-${kind}-3d`));
        const items = [];
        for (const [kind, count] of [['label', 1], ['distance', 2], ['angle', 3], ['dihedral', 4], ['orientation', 4], ['plane', 4]]) {
            const atoms = [
                { resid: 1, atom_name: 'N' },
                { resid: 1, atom_name: 'CA' },
                { resid: 1, atom_name: 'C' },
                { resid: 2, atom_name: 'CA' },
            ].slice(0, count);
            const whole = kind === 'orientation' || kind === 'plane';
            const selections = whole ? [atoms] : atoms.map(atom => [atom]);
            items.push({
                type: kind,
                selections,
                params: {
                    customText: 'check',
                    labelParams: { customText: 'check', textColor: 0x123456 },
                    visualParams: { alpha: 0.5, ...(whole ? { color: 0xABCDEF } : {}) },
                },
            });
            model.set('_measurements', { revision: items.length, items: [...items] });
            await until(() => molstarState(el).includes(`structure-selections-${kind}-3d`), `measurement ${kind}`);
        }

        const colors = {
            revision: 1,
            items: [{ selection: [{ resid: 1 }], color: 0x000000 }],
            non_selected_color: 0x00ff00,
        };
        model.set('_colors', colors);
        await until(() => molstarState(el).includes('overpaint'), 'colors');

        const script = [{ vmd: 'resname GLY and' }];
        for (const [name, method, value] of [
            ['_colors', 'set_colors', { ...colors, revision: 2, items: [{ selection: script, color: 0xff0000 }], non_selected_color: null }],
            ['_focus', 'focus', { revision: 2, selections: script }],
            ['_measurements', 'set_measurements', { revision: 7, items: [...items, { type: 'label', selections: [script], params: {} }] }],
            ['_tooltips', 'set_tooltips', { revision: 3, items: [{ selection: script, text: 'script' }] }],
            ['_interactions', 'set_interactions', { revision: 1, items: [{ selection: script, partner: 'all', kinds: null }] }],
        ]) {
            const rev = model.get('_revision') + 1;
            model.set('_revision', rev);
            model.set(name, value);
            await until(
                () => model.get('_shown').revision === rev
                    && model.get('_shown').selection_error.includes(`${method}: Mol* cannot translate the vmd selection`),
                `${name} script error`,
            );
        }
        assert(model.get('_shown').selection_error.split('\n').length === 5, 'every part with a script error is listed');
        await until(() => toasts(el).includes('vmd selection "resname GLY and"'), 'script error toast');

        const state = molstarState(el);
        assert(state.includes('anymol-representation:0'), 'Python representation missing from state');
        assert(!state.includes('anymol-representation:1'), 'removed representation retained in state');
        assert(measured(), 'measurement missing from state');
        assert(state.includes('overpaint'), 'color missing from state');

        const overpaint = [...molstarPlugin(el).state.data.cells.values()]
            .filter(cell => cell.transform.transformer.id.includes('overpaint'))
            .flatMap(cell => cell.transform.params.layers.map(layer => layer.color));
        assert(overpaint.includes(0x000000), `selection color missing from overpaint: ${overpaint}`);

        await setRepresentations([]);
        model.set('_colors', { revision: 3, items: [], non_selected_color: null });
        await until(() => !molstarState(el).includes('overpaint'), 'clearing colors');
        const cleared = molstarState(el);
        assert(!cleared.includes('anymol-representation:0'), 'cleared representation retained');
        assert(cleared.includes('structure-selections-distance-3d'), 'clearing representations removed measurements');
        assert(!model.get('viewer_error')?.error, JSON.stringify(model.get('viewer_error')));

        model.set('_measurements', { revision: 8, items: [items[1]] });
        await until(() => {
            const replaced = molstarState(el);
            return !replaced.includes('structure-selections-label-3d') && replaced.includes('structure-selections-distance-3d');
        }, 'replacing measurements');

        const structRev = model.get('_revision') + 1;
        model.set('_revision', structRev);
        model.set('_source', { kind: 'structure', model: modelSource });
        await until(() => model.get('_shown').revision === structRev, 'structure source');
        assert(molstarState(el).includes('trajectory-from-pdb'), 'structure missing from state');
        const molstarPlayback = () => ['.msp-traj-controls', '.msp-animation-viewport-controls']
            .some(selector => el.querySelector(selector));
        assert(!molstarPlayback() && getComputedStyle(controls).display === 'none', 'structure hides playback controls');

        const modelIndex = () => [...molstarPlugin(el).state.data.cells.values()]
            .filter(cell => cell.transform.transformer.id.endsWith('model-from-trajectory'))
            .at(-1).transform.params.modelIndex;
        const nativeSource = () => ({
            kind: 'native',
            model: modelSource,
            coordinates: { format: 'lammpstrj', binary: false, data: encoder.encode(lammpstrj) },
        });
        model.set('frame', 5);
        load(nativeSource());
        await until(() => rendered(1), 'native trajectory');
        assert(model.get('frame') === 1 && modelIndex() === 1, 'native frame clamped to the last');
        assert(model.get('_native_frame_count') === 2, 'native frame count');
        assert(molstarState(el).includes('trajectory-from-model-and-coordinates'), 'native trajectory missing');
        assert(!molstarPlayback() && getComputedStyle(controls).display === 'flex', 'native trajectory controls');
        renderedFrames.length = 0;
        buttons[1].click();
        await until(() => rendered(1) && !model.get('playing'), 'native playback');
        assert(renderedFrames.join(',') === '0,1' && modelIndex() === 1, `native frames ${renderedFrames}`);

        model.set('_source', { kind: 'empty' });
        await until(() => !molstarState(el).includes('trajectory-from'), 'empty source clears the structure');
        assert(!molstarPlayback() && getComputedStyle(controls).display === 'none', 'empty source hides controls');

        const mismatch = { ...coordinateSource(true), atom_count: 5, frames_data: bytes.subarray(0, 4 * 5 * 12) };
        model.set('_source', mismatch);
        await until(
            () => model.get('viewer_error')?.error === 'Topology and trajectory atom counts differ.',
            'coordinate load error',
        );
        await until(() => toasts(el).includes('Topology and trajectory atom counts differ.'), 'viewer error toast');
        load(coordinateSource(true));
        await until(() => rendered(model.get('frame')), 'recovery after a failed load');
    } finally {
        await cleanup();
        assert([...listeners.values()].every(set => set.size === 0), 'model listeners leaked');
        assert(!el.querySelector('.anymol-viewer'), 'viewer DOM leaked');
        root.remove();
    }
}

async function checkVscodeWebview() {
    const { mountWebviewApp } = await import('../vscode/dist/webview.js');
    const links = [
        Object.assign(document.createElement('link'), {
            rel: 'stylesheet', href: '../vscode/dist/molstar.css',
        }),
        Object.assign(document.createElement('link'), {
            rel: 'stylesheet', href: '../vscode/dist/webview.css',
        }),
    ];
    const linksLoaded = Promise.all(links.map(link => new Promise((resolve, reject) => {
        link.onload = resolve;
        link.onerror = () => reject(new Error(`Failed to load stylesheet: ${link.href}`));
    })));
    document.head.append(...links);
    await linksLoaded;

    const root = document.createElement('div');
    root.style.cssText = 'width: 720px; height: 420px; position: relative;';
    host.appendChild(root);

    const amtpUrl = URL.createObjectURL(new Blob([topologyModelSource.data], { type: 'application/octet-stream' }));
    const posted = [];
    document.documentElement.style.setProperty('--vscode-editor-background', '#1e1e1e');
    document.body.classList.add('vscode-dark');

    const app = mountWebviewApp(root, msg => {
        posted.push(msg);
        if (msg.type === 'frame-request') {
            const slice = bytes.subarray(msg.frame * 72, (msg.frame + 1) * 72);
            void app.receive({
                type: 'frame-reply',
                streamId: msg.streamId,
                requestId: msg.requestId,
                frame: msg.frame,
                atomCount: 6,
                data: slice.slice(),
                encoding: 'float32',
            });
        }
    });
    try {
        await app.receive({
            type: 'state',
            revision: 1,
            source: { kind: 'empty' },
            prompt: {
                missing: 'model',
                primaryName: 'adk.xtc',
                candidates: [{ id: 'c0', name: 'adk.top', stemMatch: true }],
            },
            error: null,
            loading: null,
            config: { showPanels: false, controls: true, background: 'theme' },
        });
        const card = root.querySelector('.anymol-vscode-card');
        assert(card && card.textContent.includes('adk.xtc'), 'pairing prompt rendered');
        const pairBtn = [...card.querySelectorAll('button')].find(btn => btn.textContent === 'Pair with adk.top');
        assert(pairBtn?.classList.contains('primary'), 'stem-matched candidate highlighted');
        pairBtn.click();
        assert(posted.at(-1)?.type === 'select-candidate' && posted.at(-1)?.id === 'c0', 'candidate message posted');

        await app.receive({
            type: 'state',
            revision: 2,
            source: {
                kind: 'coordinates',
                streamId: 's1',
                model: {
                    url: 'anymol-inline://adk-top',
                    name: 'adk.top',
                    format: 'anymol-topology',
                    binary: true,
                    data: topologyModelSource.data,
                },
                trajectoryName: 'adk.xtc',
                frameCount: 2,
                atomCount: 6,
                preloadedFrames: null,
                framesUrl: null,
            },
            prompt: null,
            error: null,
            loading: null,
            config: { showPanels: false, controls: true, background: 'theme' },
        });
        await until(() => app.viewer.player.displayedFrame === 0, 'VS Code webview streamed trajectory frame 0');
        const pluginEl = root.querySelector('.msp-plugin');
        assert(pluginEl, 'Mol* plugin element mounted in VS Code webview');
        assert(
            getComputedStyle(pluginEl).backgroundColor === 'rgb(17, 19, 24)',
            `dark Mol* CSS background expected rgb(17, 19, 24), got ${getComputedStyle(pluginEl).backgroundColor}`,
        );
        assert(molstarPlugin(root).canvas3d.props.renderer.backgroundColor === 0x1e1e1e, 'dark theme background applied');
        assert(root.querySelector('.anymol-vscode-overlay').hidden, 'prompt hidden once paired');
        const controls = root.querySelector('.anymol-controls');
        assert(controls && !controls.hidden, 'Anymol playback bar visible in VS Code webview');
        await app.receive({ type: 'stream-progress', streamId: 's1', frameCount: 4 });
        assert(app.viewer.player.frameCount === 4, 'stream-progress updates trajectory frame count live');
        controls.querySelector('button[aria-label="Next frame"]').click();
        await until(() => app.viewer.player.displayedFrame === 1, 'VS Code webview streamed next frame');
        controls.querySelector('button[aria-label="Next frame"]').click();
        await until(() => app.viewer.player.displayedFrame === 2, 'VS Code webview streamed past initial frameCount');

        document.body.classList.remove('vscode-dark');
        document.body.classList.add('vscode-light');
        document.documentElement.style.setProperty('--vscode-editor-background', '#f5f6f8');
        await until(
            () => molstarPlugin(root).canvas3d.props.renderer.backgroundColor === 0xf5f6f8
                && getComputedStyle(pluginEl).backgroundColor === 'rgb(238, 236, 231)',
            'live VS Code light theme CSS and WebGL switch',
        );
        assert(app.viewer.player.displayedFrame === 2, 'theme switch preserves streamed trajectory frame');

        document.body.classList.remove('vscode-light');
        document.body.classList.add('vscode-high-contrast');
        assert(
            getComputedStyle(pluginEl).backgroundColor === 'rgb(17, 19, 24)',
            'high-contrast dark uses dark Mol* CSS theme',
        );
        document.body.classList.add('vscode-high-contrast-light');
        assert(
            getComputedStyle(pluginEl).backgroundColor === 'rgb(238, 236, 231)',
            'high-contrast light overrides dark Mol* CSS theme',
        );

        await app.receive({
            type: 'state',
            revision: 3,
            source: {
                kind: 'coordinates',
                streamId: 's2',
                model: { url: amtpUrl, name: 'adk.top', format: 'anymol-topology', binary: true },
                trajectoryName: 'wrong.xtc',
                frameCount: 4,
                atomCount: 5,
                preloadedFrames: null,
                framesUrl: null,
            },
            prompt: null,
            error: null,
            loading: null,
            config: { showPanels: false, controls: true, background: 'theme' },
        });
        await until(
            () => !root.querySelector('.anymol-vscode-overlay').hidden
                && root.querySelector('.anymol-vscode-card')?.textContent.includes('Topology and trajectory atom counts differ.'),
            'mismatch error card shown',
        );
    } finally {
        await app.dispose();
        document.body.classList.remove(
            'vscode-dark',
            'vscode-light',
            'vscode-high-contrast',
            'vscode-high-contrast-light',
        );
        document.documentElement.style.removeProperty('--vscode-editor-background');
        URL.revokeObjectURL(amtpUrl);
        links.forEach(link => link.remove());
        assert(!root.querySelector('.anymol-vscode-app'), 'VS Code webview DOM leaked');
        root.remove();
    }
}

async function checkReproducibleScene() {
    const close = (a, b, eps = 1e-3) => Math.abs(a - b) <= eps;
    const vecClose = (a, b, eps = 1e-3) => a.length === 3 && b.length === 3 && a.every((v, i) => close(v, b[i], eps));

    const el1 = document.createElement('div');
    host.appendChild(el1);
    const f1 = fixture({ _width: '480px', _height: '320px' });
    f1.model.set('_source', { kind: 'structure', model: modelSource });
    const cleanup1 = widget.render({ model: f1.model, el: el1 });
    let savedCamera;
    let savedViewport;
    let savedBackground;
    try {
        await until(() => f1.model.get('camera')?.radius > 0, 'initial camera synced to model');
        const plugin1 = molstarPlugin(el1);
        plugin1.canvas3d.setProps({
            renderer: { backgroundColor: 0x102030 },
            postprocessing: {
                outline: {
                    name: 'on',
                    params: { scale: 2, threshold: 0.33, color: 0, includeTransparent: true },
                },
            },
        });
        plugin1.events.canvas3d.settingsUpdated.next(undefined);
        await until(
            () => f1.model.get('_background') === 0x102030
                && f1.model.get('_viewport_state')?.postprocessing?.outline?.name === 'on',
            'Mol* UI viewport and background changes synced to model',
        );

        const targetCamera = {
            mode: 'orthographic',
            position: [12, 18, 30],
            target: [2.5, 1.2, 0],
            up: [0, 1, 0],
            fov: 35,
            radius: 14,
            fog: 20,
            clip_far: false,
            min_near: 2,
            min_far: 0,
        };
        f1.model.set('_revision', 1);
        f1.model.set('_camera', { revision: 1, seq: 1, snapshot: targetCamera, duration_ms: 250 });
        let sawAnimatedTransition = false;
        await until(
            () => {
                if (plugin1.canvas3d.camera.transition.inTransition) sawAnimatedTransition = true;
                return f1.model.get('camera')?.mode === 'orthographic'
                    && vecClose(f1.model.get('camera').position, targetCamera.position)
                    && close(f1.model.get('camera').fog, 20);
            },
            'set_camera animated across mode switch and synced back from real Mol* camera',
        );
        assert(sawAnimatedTransition, 'expected perspective->orthographic camera transition to animate when duration_ms > 0');
        savedCamera = structuredClone(f1.model.get('camera'));
        savedViewport = structuredClone(f1.model.get('_viewport_state'));
        savedBackground = f1.model.get('_background');
    } finally {
        await cleanup1();
        el1.remove();
    }

    // Mount a fresh viewer pre-populated with the captured camera, viewport, and background.
    const el2 = document.createElement('div');
    host.appendChild(el2);
    const f2 = fixture({ _width: '480px', _height: '320px' });
    f2.model.set('_source', { kind: 'structure', model: modelSource });
    f2.model.set('_background', savedBackground);
    f2.model.set('_revision', 1);
    f2.model.set('_viewport', { revision: 1, settings: savedViewport });
    f2.model.set('_camera', { revision: 1, seq: 1, snapshot: savedCamera, duration_ms: 0 });
    const cleanup2 = widget.render({ model: f2.model, el: el2 });
    try {
        await until(
            () => f2.model.get('_shown')?.status === 'ready'
                && f2.model.get('camera')?.mode === 'orthographic'
                && vecClose(f2.model.get('camera').position, savedCamera.position),
            'fresh viewer reproduced exact camera on load',
        );
        const plugin2 = molstarPlugin(el2);
        const snap2 = plugin2.canvas3d.camera.getSnapshot();
        assert(snap2.mode === 'orthographic', `expected orthographic, got ${snap2.mode}`);
        assert(vecClose([...snap2.position], savedCamera.position), 'camera position mismatch');
        assert(vecClose([...snap2.target], savedCamera.target), 'camera target mismatch');
        assert(vecClose([...snap2.up], savedCamera.up), 'camera up mismatch');
        assert(close(snap2.fog, savedCamera.fog), 'camera fog mismatch');
        assert(plugin2.canvas3d.props.renderer.backgroundColor === 0x102030, 'background color not restored');
        assert(plugin2.canvas3d.props.postprocessing.outline.name === 'on', 'outline not restored');
        assert(plugin2.canvas3d.props.postprocessing.outline.params.scale === 2, 'outline scale not restored');

        // Verify Mol*'s fullscreen button targets .anymol-viewer directly (not body/position:fixed)
        // and that toggling controls while an ancestor is fullscreen leaves ancestor fullscreen intact.
        assert(
            !el2.querySelector('button[title="Toggle Expanded Viewport"]'),
            'broken Toggle Expanded Viewport button must be hidden',
        );
        const fsButton = el2.querySelector('button[title="Toggle Full Screen"]');
        assert(fsButton, 'Toggle Full Screen button must be rendered');
        const viewerEl = el2.querySelector('.anymol-viewer');
        let requestedOnViewer = 0;
        let exitedFullscreen = 0;
        const origRequest = viewerEl.requestFullscreen;
        const origExit = document.exitFullscreen;
        const origFsDesc = Object.getOwnPropertyDescriptor(Document.prototype, 'fullscreenElement');
        let fakeFsElement = null;
        try {
            Object.defineProperty(document, 'fullscreenElement', {
                configurable: true,
                get: () => fakeFsElement,
            });
            viewerEl.requestFullscreen = async () => {
                requestedOnViewer += 1;
                fakeFsElement = viewerEl;
                viewerEl.dispatchEvent(new Event('fullscreenchange', { bubbles: true, composed: true }));
            };
            document.exitFullscreen = async () => {
                exitedFullscreen += 1;
                fakeFsElement = null;
                document.dispatchEvent(new Event('fullscreenchange'));
            };
            fsButton.click();
            await until(() => plugin2.layout.state.expandToFullscreen === true, 'fullscreen button entered viewer fullscreen');
            assert(requestedOnViewer === 1, 'requestFullscreen should target .anymol-viewer');
            assert(!document.body.style.position, 'body.style.position must not be mutated');

            fsButton.click();
            await until(() => plugin2.layout.state.expandToFullscreen === false, 'fullscreen button exited viewer fullscreen');
            assert(exitedFullscreen === 1, 'exitFullscreen should be called once');

            // Simulate marimo cell fullscreen (ancestor element) and toggle Mol* controls panel.
            fakeFsElement = host;
            const controlsButton = el2.querySelector('button[title="Toggle Controls Panel"]');
            assert(controlsButton, 'Toggle Controls Panel button must exist');
            controlsButton.click();
            await until(() => plugin2.layout.state.showControls === true, 'controls panel toggled on');
            assert(exitedFullscreen === 1, 'toggling controls panel must not exit ancestor fullscreen');
            controlsButton.click();
            await until(() => plugin2.layout.state.showControls === false, 'controls panel toggled off');
        } finally {
            viewerEl.requestFullscreen = origRequest;
            document.exitFullscreen = origExit;
            if (origFsDesc) Object.defineProperty(document, 'fullscreenElement', origFsDesc);
            else delete document.fullscreenElement;
        }

        // Reset viewport to defaults `{}` and verify outline turns back off without losing camera.
        f2.model.set('_background', null);
        f2.model.set('_revision', 2);
        f2.model.set('_viewport', { revision: 2, settings: {} });
        await until(
            () => plugin2.canvas3d.props.postprocessing.outline.name === 'off'
                && plugin2.canvas3d.props.renderer.backgroundColor === 0xFCFBF9,
            'viewport reset restored defaults',
        );
        assert(vecClose([...plugin2.canvas3d.camera.getSnapshot().position], savedCamera.position), 'viewport reset preserved camera');
    } finally {
        await cleanup2();
        el2.remove();
    }
}

try {
    output.textContent = '';
    await check(false);
    output.textContent += 'PASS: document rendering, tooltips, default size, cleanup\n';
    await check(true);
    output.textContent += 'PASS: shadow root tooltips, focus, playback, controls, sources, representations, measurements, colors, load errors, cleanup\n';
    await checkReproducibleScene();
    output.textContent += 'PASS: reproducible camera, viewport visual settings, and background sync/restore\n';
    await checkVscodeWebview();
    output.textContent += 'PASS: VS Code webview theming, pairing prompt, trajectory playback, mismatch error card, cleanup\n';
    document.title = 'PASS';
} catch (error) {
    output.textContent += `FAIL: ${error.stack || error}`;
    document.title = 'FAIL';
    throw error;
}
