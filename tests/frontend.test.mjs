import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { compileMolstar, modelFixture } from './helpers.mjs';
import { bytesToFloat32Array, createStateEdits, decodeCoordinates, hasBytes } from '../js/utils.ts';

// Compile the widget's helpers with the Mol* modules they use; no network or WebGL is needed.
const {
    bytesToData, getStructureSource, getTrajectorySource,
    getFirstLocationFromLoci, followHighlights, selectionMatcher,
    createTooltipProvider, sanitizeHighlightHtml, bindElementFullscreen,
    parsePDB, trajectoryFromPDB, Model, Structure, StructureElement, OrderedSet, EmptyLoci,
    InteractivityManager, LociLabelManager, LineRepresentation, getLineParams, BehaviorSubject,
} = await compileMolstar(`
    export { bytesToData, getStructureSource, getTrajectorySource } from './viewer/sources.ts';
    export { getFirstLocationFromLoci, selectionMatcher } from './scene/selections.ts';
    export { followHighlights } from './playback/coordinate-model.ts';
    export { createTooltipProvider, sanitizeHighlightHtml } from './scene/tooltips.ts';
    export { bindElementFullscreen } from './viewer/plugin.ts';
    export { parsePDB } from 'molstar/lib/mol-io/reader/pdb/parser';
    export { trajectoryFromPDB } from 'molstar/lib/mol-model-formats/structure/pdb';
    export { Model, Structure, StructureElement } from 'molstar/lib/mol-model/structure';
    export { OrderedSet } from 'molstar/lib/mol-data/int';
    export { EmptyLoci } from 'molstar/lib/mol-model/loci';
    export { InteractivityManager } from 'molstar/lib/mol-plugin-state/manager/interactivity';
    export { LociLabelManager } from 'molstar/lib/mol-plugin-state/manager/loci-label';
    export { LineRepresentation, getLineParams } from 'molstar/lib/mol-repr/structure/representation/line';
    export { BehaviorSubject } from 'rxjs';
`);

test('binary and text payloads preserve typed-array slice boundaries', () => {
    const data = Uint8Array.of(99, 65, 66, 67, 99);
    for (const view of [data.subarray(1, 4), new DataView(data.buffer, 1, 3)]) {
        assert.equal(bytesToData(view, false), 'ABC');
        const binary = bytesToData(view, true);
        assert.deepEqual([...binary], [65, 66, 67]);
        assert.equal(binary.buffer, data.buffer);
    }
    assert.deepEqual([...bytesToData(data.buffer, true)], [...data]);
    assert.equal(bytesToData([65, 66, 67], false), 'ABC', 'JSON byte arrays from notebook state');
    // Preloaded frames count as present in every form the byte helpers read.
    for (const value of [data, new DataView(data.buffer, 1, 3), data.buffer, [65, 66, 67]]) {
        assert.equal(hasBytes(value), true);
    }
    for (const value of [undefined, new Uint8Array(), new DataView(new ArrayBuffer(0)), []]) {
        assert.equal(hasBytes(value), false);
    }
});

test('coordinate decoding shares aligned buffers and copies only misaligned slices', () => {
    const floats = Float32Array.of(99, 1.25, -2.5, 99);
    const aligned = bytesToFloat32Array(new DataView(floats.buffer, 4, 8));
    assert.deepEqual([...aligned], [1.25, -2.5]);
    assert.equal(aligned.buffer, floats.buffer);
    const bytes = new Uint8Array(10);
    bytes.set(new Uint8Array(floats.buffer, 4, 8), 1);
    const unaligned = bytesToFloat32Array(bytes.subarray(1, 9));
    assert.deepEqual([...unaligned], [1.25, -2.5]);
    assert.notEqual(unaligned.buffer, bytes.buffer);
    assert.throws(() => bytesToFloat32Array(bytes.subarray(1, 4)), /float32-aligned/);
});

test('quantized frames decode to float32 coordinates on their grid', () => {
    const content = { encoding: 'uint16', atom_count: 2, origin: [-1234, 125, 0], scale: 0.01 };
    const steps = Uint16Array.of(0, 65535, 0, 250, 1, 2);
    const decoded = decodeCoordinates(content, new Uint8Array(steps.buffer));
    assert.ok(decoded instanceof Float32Array);
    assert.deepEqual([...decoded], [-12.34, 643.01, 1.25, 3.75, 0.01, 0.02].map(Math.fround));
    const bytes = new Uint8Array(13);
    bytes.set(new Uint8Array(steps.buffer), 1);
    assert.deepEqual([...decodeCoordinates(content, bytes.subarray(1))], [...decoded], 'misaligned payload');
    const floats = Float32Array.of(1.5, 2.5, 3.5);
    assert.equal(decodeCoordinates({ atom_count: 1 }, floats).buffer, floats.buffer, 'float32 stays zero-copy');
    assert.throws(() => decodeCoordinates({ ...content, atom_count: 3 }, steps), /Invalid quantized/);
    assert.throws(() => decodeCoordinates({ ...content, scale: 0 }, steps), /Invalid quantized/);
    assert.throws(() => decodeCoordinates({ ...content, scale: NaN }, steps), /Invalid quantized/);
    assert.throws(() => decodeCoordinates({ ...content, origin: [NaN, 0, 0] }, steps), /Invalid quantized/);
    assert.throws(() => decodeCoordinates({ ...content, origin: [2 ** 53, 0, 0] }, steps), /Invalid quantized/);
});

test('state edits run one at a time in request order, past failures', async () => {
    // A Mol* builder made during another edit would commit a tree without that edit.
    const edit = createStateEdits();
    const log = [];
    const step = (name, fail = false) => edit(async () => {
        log.push(`${name} start`);
        await new Promise(resolve => setTimeout(resolve, 2));
        log.push(`${name} end`);
        if (fail) throw new Error(name);
        return name;
    });
    const results = await Promise.allSettled([step('clear', true), step('add'), step('frame')]);
    assert.deepEqual(log, ['clear start', 'clear end', 'add start', 'add end', 'frame start', 'frame end']);
    assert.deepEqual(results.map(result => result.value ?? result.reason.message), ['clear', 'add', 'frame']);
});

test('source descriptors give loader arguments for each source kind', () => {
    assert.equal(getStructureSource({ kind: 'empty' }), null);
    assert.deepEqual(getStructureSource({ kind: 'pdb', id: '1qyn' }), { kind: 'pdb', id: '1qyn' });
    assert.deepEqual(getStructureSource({ kind: 'structure', model: {
        data: new TextEncoder().encode('ATOM\n'), format: 'pdb', binary: false,
    } }), { kind: 'data', data: 'ATOM\n', format: 'pdb' });
    assert.equal(getTrajectorySource({ kind: 'structure' }), null);
    for (const [format, prefix] of [['PSF', 'topology'], ['prmtop', 'topology'], ['pdb', 'model']]) {
        const source = {
            kind: 'native',
            model: { format, binary: false, data: new TextEncoder().encode('topology') },
            coordinates: { format: 'xtc', binary: true, data: Uint8Array.of(1, 2, 3) },
        };
        const { model, coordinates } = getTrajectorySource(source);
        assert.equal(getStructureSource(source), null, format);
        assert.deepEqual(model, { kind: `${prefix}-data`, data: 'topology', format });
        assert.deepEqual({ ...coordinates, data: [...coordinates.data] },
            { kind: 'coordinates-data', data: [1, 2, 3], format: 'xtc' });
    }
});

// `nitrogenX` moves the chain B nitrogen, as another trajectory frame would.
async function pickingFixture(nitrogenX = 10) {
    const pdb = [
        'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N',
        'ATOM      2  CA  ALA A   1       1.000   0.000   0.000  1.00  0.00           C',
        `ATOM      3  N   GLY B   7    ${nitrogenX.toFixed(3).padStart(8)}   2.000   3.000  1.00  0.00           N`,
        'ATOM      4  CA  GLY B   7      11.000   2.000   3.000  1.00  0.00           C',
        'END', '',
    ].join('\n');
    const parsed = await parsePDB(pdb).run();
    assert.equal(parsed.isError, false);
    const structure = Structure.ofModel((await trajectoryFromPDB(parsed.result).run()).representative);
    const unit = structure.units.find(unit => unit.elements[0] === 2);
    assert.ok(unit, 'The second chain must have non-identity element indices.');
    return {
        unit,
        loci: StructureElement.Loci(structure, [{ unit, indices: OrderedSet.ofSingleton(1) }]),
        empty: StructureElement.Loci(structure, []),
    };
}

test('picked unit-local indices resolve to the actual atom', async () => {
    const { unit, loci, empty } = await pickingFixture();
    const location = getFirstLocationFromLoci(loci);
    assert.equal(location.unit, unit);
    assert.equal(location.element, 3);
    assert.equal(getFirstLocationFromLoci(empty), null);
    assert.equal(getFirstLocationFromLoci({ kind: 'empty-loci' }), null);
});

// Two atoms whose frames shift along x, as trajectory playback swaps conformations.
async function trajectoryFixture() {
    const pdb = [
        'ATOM      1  CA  GLY A   1       0.000   0.000   0.000  1.00  0.00           C',
        'ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00  0.00           C',
        'END', '',
    ].join('\n');
    const parsed = await parsePDB(pdb).run();
    const model = (await trajectoryFromPDB(parsed.result).run()).representative;
    const source = Structure.ofModel(model);
    return dx => {
        const { x, y, z } = model.atomicConformation;
        const frame = {
            elementCount: 2, time: { value: dx, unit: 'step' }, xyzOrdering: { isIdentity: true, frozen: true },
            x: Float32Array.from(x, value => value + dx), y: Float32Array.from(y), z: Float32Array.from(z),
        };
        return source.remapModel({ ...model, atomicConformation: Model.getAtomicConformationFromFrame(model, frame) });
    };
}

test('hover highlights clear across frames despite deferred marks and dropped hovers', async () => {
    const frameAt = await trajectoryFixture();
    const structure = { cell: { obj: { data: frameAt(0) } } };
    const representation = LineRepresentation({}, getLineParams);
    await representation.createOrUpdate({ visuals: ['element-point'] }, structure.cell.obj.data).run();
    const highlighted = () => representation.renderObjects[0].values.tMarker.ref.value.array
        .filter(value => value & 1).length;
    // Like Canvas3D, apply marks only at the next render.
    const marks = [];
    const render = () => marks.splice(0).forEach(([{ loci }, action]) => representation.mark(loci, action));
    const plugin = {
        isBusy: false,
        behaviors: {
            interaction: { hover: new BehaviorSubject({ current: { loci: EmptyLoci } }) },
            labels: { highlight: { next() {} } },
        },
        canvas3d: { mark: (loci, action) => marks.push([loci, action]) },
        managers: { structure: { selection: {} } },
    };
    const lociHighlights = new InteractivityManager.LociHighlightManager(plugin);
    plugin.managers.interactivity = { lociHighlights };
    const labels = new LociLabelManager(plugin);
    labels.addProvider({ label: () => 'atom' });
    // Like Mol*'s HighlightLoci behavior, which ignores hovers while the plugin is busy.
    lociHighlights.addProvider((loci, action) => plugin.canvas3d.mark(loci, action));
    plugin.behaviors.interaction.hover.subscribe(({ current }) => {
        if (!plugin.isBusy) lociHighlights.highlightOnly(current);
    });
    const highlights = followHighlights(plugin, structure);
    let dx = 0;
    async function nextFrame() {
        structure.cell.obj.data = frameAt(++dx);
        await representation.createOrUpdate({}, structure.cell.obj.data).run();
        highlights.update();
    }
    const hover = loci => plugin.behaviors.interaction.hover.next({ current: { loci } });
    const atom = () => {
        const frame = structure.cell.obj.data;
        return StructureElement.Loci(frame, [{ unit: frame.units[0], indices: OrderedSet.ofSingleton(0) }]);
    };
    try {
        // Marks queued before a frame commits still apply to the frame that renders.
        hover(atom());
        await nextFrame();
        render();
        assert.equal(highlighted(), 1);
        assert.equal(labels.locis.length, 1);
        hover(EmptyLoci);
        await nextFrame();
        render();
        assert.equal(highlighted(), 0);
        assert.equal(labels.locis.length, 0);
        // A hover ignored during an update is replayed once the frame has committed.
        hover(atom());
        await nextFrame();
        render();
        plugin.isBusy = true;
        hover(EmptyLoci);
        plugin.isBusy = false;
        await nextFrame();
        render();
        assert.equal(highlighted(), 0);
        assert.equal(lociHighlights.prev.length, 0);
        assert.equal(labels.locis.length, 0);
    } finally {
        highlights.dispose();
        representation.destroy();
    }
});

test('tooltips filter selections, escape text, discard blanks and deduplicate labels', async () => {
    const { loci, empty } = await pickingFixture();
    const tooltip = (selection, text) => ({ selection: [selection], text });
    const provider = createTooltipProvider([
        null, { selection: 'all', text: '  ' }, { selection: 'all', text: 123 },
        tooltip({ chain: 'B', resid: 7, polymer_only: true,
            resname: 'GLY', atom_name: 'CA' }, '<b>"A" & \'B\'</b>\nnext'),
        tooltip({ resid_range: [6, 8] }, 'range'),
        tooltip({ resid: 7 }, 'range'),
        // A list matches atoms that any of its selections match.
        { selection: [{ resid: 8 }, { atom_index: [0, 3] }], text: 'source atoms' },
        tooltip({ within: { distance: 1.5, selection: [{ atom_index: 2 }] } }, 'near'),
        tooltip({ atom_index: 2, whole_residues: true }, 'residue'),
        tooltip({ vmd: 'resname GLY and chain B' }, 'script'),
        { selection: [], text: 'empty selection' },
        tooltip({ within: { distance: 1.5, selection: [{ chain: 'A' }] } }, 'wrong neighbour'),
        tooltip({ atom_index: 0, whole_residues: true }, 'other residue'),
        tooltip({ atom_index: 2 }, 'wrong source atom'),
        tooltip({ chain: 'A' }, 'wrong chain'),
        tooltip({ resid: 8 }, 'wrong residue'),
        tooltip({ resid_range: [8, null] }, 'outside range'),
        tooltip({ resid_range: [null, 6] }, 'outside range'),
        tooltip({ resname: 'ALA' }, 'wrong compound'),
        tooltip({ atom_name: 'N' }, 'wrong atom'),
    ]);
    const labels = '&lt;b&gt;&quot;A&quot; &amp; &#39;B&#39;&lt;/b&gt;</br>next</br>range</br>source atoms';
    assert.equal(provider.label(loci), `${labels}</br>near</br>residue</br>script`);
    assert.equal(provider.label(empty), undefined);
    // Distances are measured again on each frame's structure.
    assert.equal(provider.label((await pickingFixture(13)).loci), `${labels}</br>residue</br>script`);
    // Switching between a single-chain assembly and the full model invalidates hierarchy caches.
    const chainBProvider = createTooltipProvider([tooltip({ chain: 'B' }, 'chain-b')]);
    const full = loci.structure;
    const assemblyA = Structure.create([full.units[0]]);
    const assemblyALoci = StructureElement.Loci(assemblyA, [{ unit: assemblyA.units[0], indices: OrderedSet.ofSingleton(0) }]);
    assert.equal(chainBProvider.label(assemblyALoci), undefined);
    assert.equal(chainBProvider.label(loci), 'chain-b');
    const allProvider = createTooltipProvider([{ selection: 'all', text: 'every-atom' }]);
    assert.equal(allProvider.label(loci), 'every-atom');
    assert.equal(createTooltipProvider([{ selection: 'all', text: '' }]), null);
    assert.throws(() => createTooltipProvider([{ selection: [{}], text: 'empty dict' }]), /cannot be empty/);
    assert.equal(
        sanitizeHighlightHtml("<b><0> 1</b> <small style='margin-left: 4px'>[idx <b>1</b>]</small></br><img src=x onerror=alert(1)>"),
        "<b>&lt;0&gt; 1</b> <small style='margin-left: 4px'>[idx <b>1</b>]</small></br>&lt;img src=x onerror=alert(1)&gt;",
    );

    // Equal-length single-unit biological assemblies at different model offsets must not collide in selectionMatcher.
    const parsed = await parsePDB([
        'ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C',
        'ATOM      2  CA  GLY B   2      10.000   0.000   0.000  1.00  0.00           C',
        'END', '',
    ].join('\n')).run();
    const fullStruct = Structure.ofModel((await trajectoryFromPDB(parsed.result).run()).representative);
    const subA = Structure.create([fullStruct.units[0]]);
    const subB = Structure.create([fullStruct.units[1]]);
    const matchChainB = selectionMatcher([{ chain: 'B' }]);
    const locA = StructureElement.Location.create(subA, subA.units[0], subA.units[0].elements[0]);
    const locB = StructureElement.Location.create(subB, subB.units[0], subB.units[0].elements[0]);
    assert.equal(matchChainB(locA), false);
    assert.equal(matchChainB(locB), true);
});

test('bindElementFullscreen routes Mol* fullscreen to viewer container without disturbing ancestor fullscreen', async () => {
    const docListeners = new Map();
    const targetListeners = new Map();
    const listen = map => ({
        addEventListener(type, fn) {
            const set = map.get(type) ?? new Set();
            set.add(fn);
            map.set(type, set);
        },
        removeEventListener(type, fn) {
            map.get(type)?.delete(fn);
        },
        emit(type) {
            for (const fn of map.get(type) ?? []) fn();
        },
    });
    const docEvents = listen(docListeners);
    const targetEvents = listen(targetListeners);
    let fullscreenElement = null;
    let requestCalls = 0;
    let exitCalls = 0;
    let rejectNextRequest = false;
    const doc = {
        get fullscreenElement() { return fullscreenElement; },
        addEventListener: docEvents.addEventListener,
        removeEventListener: docEvents.removeEventListener,
        async exitFullscreen() {
            exitCalls += 1;
            fullscreenElement = null;
            docEvents.emit('fullscreenchange');
        },
    };
    const target = {
        ownerDocument: doc,
        getRootNode: () => doc,
        addEventListener: targetEvents.addEventListener,
        removeEventListener: targetEvents.removeEventListener,
        async requestFullscreen() {
            requestCalls += 1;
            if (rejectNextRequest) {
                rejectNextRequest = false;
                throw new Error('denied');
            }
            fullscreenElement = target;
            targetEvents.emit('fullscreenchange');
            docEvents.emit('fullscreenchange');
        },
    };
    let updatedCount = 0;
    const layout = {
        state: { isExpanded: false, showControls: false, expandToFullscreen: false },
        events: { updated: { next() { updatedCount += 1; } } },
        setProps(props) { this.state = { ...this.state, ...props }; },
        updateProps() { throw new Error('original updateProps should not run while bound'); },
    };

    const unbind = bindElementFullscreen({ layout }, target);

    // Entering fullscreen requests fullscreen on the viewer container, not document.body.
    layout.updateProps({ expandToFullscreen: true });
    await Promise.resolve();
    assert.equal(requestCalls, 1);
    assert.equal(fullscreenElement, target);
    assert.equal(layout.state.expandToFullscreen, true);
    assert.equal(layout.state.isExpanded, false);

    // Pressing Escape clears fullscreenElement and resets Mol* button state.
    fullscreenElement = null;
    docEvents.emit('fullscreenchange');
    assert.equal(layout.state.expandToFullscreen, false);

    // Unrelated layout toggles (e.g. controls panel) while an ancestor (like a marimo cell) is fullscreen
    // must NOT exit the ancestor's fullscreen, and isExpanded is ignored.
    const marimoCell = {};
    fullscreenElement = marimoCell;
    layout.updateProps({ showControls: true, isExpanded: true });
    assert.equal(layout.state.showControls, true);
    assert.equal(layout.state.isExpanded, false);
    assert.equal(exitCalls, 0);
    assert.equal(fullscreenElement, marimoCell);

    // Rejected requestFullscreen resets button state back to false.
    fullscreenElement = null;
    rejectNextRequest = true;
    layout.updateProps({ expandToFullscreen: true });
    await new Promise(resolve => setTimeout(resolve, 0));
    assert.equal(layout.state.expandToFullscreen, false);

    // Disposing while fullscreen exits fullscreen and removes listeners.
    layout.updateProps({ expandToFullscreen: true });
    await Promise.resolve();
    assert.equal(fullscreenElement, target);
    assert.ok(updatedCount > 0);
    unbind();
    await Promise.resolve();
    assert.equal(exitCalls, 1);
    assert.equal(fullscreenElement, null);
    assert.equal(docListeners.get('fullscreenchange')?.size ?? 0, 0);
    assert.equal(targetListeners.get('fullscreenchange')?.size ?? 0, 0);
});

// Load the actual ES module shim generated by src/anymol/_bundle.py (stdlib-only).
function loadGeneratedShimSource() {
    const bundlePath = path.resolve(import.meta.dirname, '..', 'src', 'anymol', '_bundle.py');
    const script = [
        'import importlib.util, json, sys',
        'spec = importlib.util.spec_from_file_location("_bundle", sys.argv[1])',
        'mod = importlib.util.module_from_spec(spec)',
        'spec.loader.exec_module(mod)',
        'print(json.dumps({"hash": mod.bundle_hash(), "esm": mod.shim_esm()}))',
    ].join('; ');
    const out = execFileSync(process.platform === 'win32' ? 'python' : 'python3', ['-c', script, bundlePath], {
        encoding: 'utf8',
    });
    return JSON.parse(out);
}

const GENERATED_SHIM = loadGeneratedShimSource();
let shimImportSerial = 0;

function importShimInstance() {
    const url = `data:text/javascript;base64,${Buffer.from(GENERATED_SHIM.esm).toString('base64')}#shim-${++shimImportSerial}`;
    return import(url).then(mod => mod.default);
}

function createMockContainer() {
    const children = [];
    return {
        children,
        appendChild(node) {
            children.push(node);
            return node;
        },
        querySelector(selector) {
            const match = /^([a-z]+)\[([a-z0-9-]+)="([^"]+)"\]$/i.exec(selector);
            if (!match) return null;
            const [, tag, attr, val] = match;
            return children.find(
                child => child.tagName === tag.toLowerCase() && child.getAttribute(attr) === val,
            ) ?? null;
        },
    };
}

function createMockNode(tagName, ownerDocument, root) {
    const attrs = new Map();
    const container = createMockContainer();
    const node = {
        nodeType: 1,
        tagName: tagName.toLowerCase(),
        ownerDocument,
        style: {},
        textContent: '',
        children: container.children,
        setAttribute(name, value) { attrs.set(name, String(value)); },
        getAttribute(name) { return attrs.get(name) ?? null; },
        appendChild: container.appendChild,
        replaceChildren(...nodes) {
            container.children.splice(0, container.children.length, ...nodes);
            node.textContent = '';
        },
        querySelector: container.querySelector,
        getRootNode: () => root ?? node,
        set innerHTML(_value) {
            throw new Error('Shim must never assign innerHTML');
        },
    };
    return node;
}

function createMockDom() {
    const head = createMockContainer();
    const doc = {
        nodeType: 9,
        head,
        createElement(tag) {
            return createMockNode(tag, doc, doc);
        },
    };
    const createShadowRoot = () => ({ ...createMockContainer(), nodeType: 11 });
    const createHost = (root = doc) => createMockNode('div', doc, root);
    const createDetachedHost = () => createMockNode('div', doc, null);
    return { doc, createShadowRoot, createHost, createDetachedHost };
}

function makePaddedDataView(text, prefixLen = 3, suffixLen = 2) {
    const body = new TextEncoder().encode(text);
    const full = new Uint8Array(prefixLen + body.byteLength + suffixLen);
    full.fill(0xff);
    full.set(body, prefixLen);
    return new DataView(full.buffer, prefixLen, body.byteLength);
}

async function withShimEnv(fn) {
    const key = Symbol.for(`anymol.bundle.${GENERATED_SHIM.hash}`);
    const origBlob = globalThis.Blob;
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;
    const origDocument = globalThis.document;
    const blobBytes = new WeakMap();
    const createdUrls = [];
    const revokedUrls = [];
    const unhandled = [];
    let blobSeq = 0;

    const onUnhandled = err => unhandled.push(err);
    process.on('unhandledRejection', onUnhandled);

    class TrackingBlob extends origBlob {
        constructor(parts = [], options = {}) {
            super(parts, options);
            const chunks = parts.map(part => {
                if (ArrayBuffer.isView(part)) {
                    return Buffer.from(part.buffer, part.byteOffset, part.byteLength);
                }
                if (part instanceof ArrayBuffer) return Buffer.from(part);
                return Buffer.from(String(part));
            });
            blobBytes.set(this, Buffer.concat(chunks));
        }
    }

    const dom = createMockDom();
    delete globalThis[key];
    globalThis.Blob = TrackingBlob;
    globalThis.document = dom.doc;
    URL.createObjectURL = blob => {
        const bytes = blobBytes.get(blob);
        assert.ok(bytes, 'URL.createObjectURL expected a Blob built from JS bytes');
        const url = `data:text/javascript;base64,${bytes.toString('base64')}#blob-${++blobSeq}`;
        createdUrls.push(url);
        return url;
    };
    URL.revokeObjectURL = url => {
        revokedUrls.push(url);
    };

    try {
        await fn({ dom, createdUrls, revokedUrls, key });
        await new Promise(resolve => setTimeout(resolve, 0));
        assert.deepEqual(unhandled, [], 'Unexpected unhandled promise rejections');
    } finally {
        process.off('unhandledRejection', onUnhandled);
        delete globalThis[key];
        globalThis.Blob = origBlob;
        URL.createObjectURL = origCreateObjectURL;
        URL.revokeObjectURL = origRevokeObjectURL;
        if (origDocument === undefined) delete globalThis.document;
        else globalThis.document = origDocument;
    }
}

const FAKE_BUNDLE_JS = `
const moduleToken = Symbol('anymol-bundle');
let renderCount = 0;
export default {
    render(props) {
        renderCount += 1;
        props.el.renderedToken = moduleToken;
        props.el.renderIndex = renderCount;
        return () => { props.el.disposed = true; };
    },
};
`;
const FAKE_BUNDLE_CSS = '.anymol-viewer { width: 100%; }';

test('bundle shim deduplicates 5 concurrent renders, caches module, and injects CSS once per root', async () => {
    assert.equal(GENERATED_SHIM.esm.includes('initialize'), false);
    assert.equal(GENERATED_SHIM.esm.includes('innerHTML'), false);
    assert.ok(GENERATED_SHIM.esm.includes('export default { render };'));

    await withShimEnv(async ({ dom, createdUrls, revokedUrls }) => {
        const shims = await Promise.all(Array.from({ length: 5 }, () => importShimInstance()));
        const shadow1 = dom.createShadowRoot();
        const shadow2 = dom.createShadowRoot();
        const requests = [];
        const models = Array.from({ length: 5 }, (_, i) => {
            const m = modelFixture({}, {
                onSend(msg) {
                    if (msg?.type === 'anymol_bundle_request') requests.push({ model: m, index: i, msg });
                },
            });
            return m;
        });
        const els = [
            dom.createHost(dom.doc),
            dom.createHost(dom.doc),
            dom.createHost(dom.doc),
            dom.createHost(shadow1),
            dom.createHost(shadow1),
        ];

        const renders = shims.map((shim, i) => shim.render({ model: models[i], el: els[i] }));
        assert.equal(requests.length, 1, '5 concurrent renders must send exactly 1 bundle request');
        assert.equal(requests[0].msg.hash, GENERATED_SHIM.hash);
        assert.equal(typeof requests[0].msg.request_id, 'string');
        assert.ok(requests[0].msg.request_id.length > 0 && requests[0].msg.request_id.length <= 128);

        // Deliver sliced DataView buffers (non-zero byteOffset) to verify toUint8 boundary handling.
        requests[0].model.emit(
            'msg:custom',
            { type: 'anymol_bundle', request_id: requests[0].msg.request_id, hash: GENERATED_SHIM.hash },
            [makePaddedDataView(FAKE_BUNDLE_JS, 3, 2), makePaddedDataView(FAKE_BUNDLE_CSS, 5, 4)],
        );

        const cleanups = await Promise.all(renders);
        assert.equal(requests.length, 1);
        assert.equal(createdUrls.length, 1, 'Bundle JS must be imported once');
        assert.deepEqual(revokedUrls, createdUrls, 'Blob URL must be revoked after import');

        const tokens = new Set(els.map(el => el.renderedToken));
        assert.equal(tokens.size, 1, 'All 5 widgets must resolve to the same cached module');
        assert.equal(typeof els[0].renderedToken, 'symbol');
        for (const cleanup of cleanups) assert.equal(typeof cleanup, 'function');

        // CSS injected once into Document head and once into ShadowRoot.
        assert.equal(dom.doc.head.children.length, 1);
        assert.equal(dom.doc.head.children[0].getAttribute('data-anymol-css'), GENERATED_SHIM.hash);
        assert.equal(dom.doc.head.children[0].textContent, FAKE_BUNDLE_CSS);
        assert.equal(shadow1.children.length, 1);
        assert.equal(shadow1.children[0].getAttribute('data-anymol-css'), GENERATED_SHIM.hash);
        assert.equal(shadow1.children[0].textContent, FAKE_BUNDLE_CSS);

        // Warm-cache render in a new ShadowRoot sends 0 requests and injects CSS once into shadow2.
        const shim6 = await importShimInstance();
        const el6 = dom.createHost(shadow2);
        const m6 = modelFixture({}, {
            onSend(msg) { requests.push({ model: m6, index: 5, msg }); },
        });
        await shim6.render({ model: m6, el: el6 });
        assert.equal(requests.length, 1);
        assert.equal(el6.renderedToken, els[0].renderedToken);
        assert.equal(shadow2.children.length, 1);

        // All msg:custom listeners cleaned up.
        for (const m of [...models, m6]) {
            assert.equal(m.listeners.get('msg:custom')?.size ?? 0, 0);
        }
    });
});

test('bundle shim coalesces waiters onto 1 single retry when widget #1 aborts mid-flight', async () => {
    await withShimEnv(async ({ dom, createdUrls, revokedUrls }) => {
        const shims = await Promise.all(Array.from({ length: 5 }, () => importShimInstance()));
        const controllers = Array.from({ length: 5 }, () => new AbortController());
        const requests = [];
        const models = Array.from({ length: 5 }, (_, i) => {
            const m = modelFixture({}, {
                onSend(msg) {
                    if (msg?.type === 'anymol_bundle_request') requests.push({ model: m, index: i, msg });
                },
            });
            return m;
        });
        const els = Array.from({ length: 5 }, () => dom.createHost(dom.doc));

        const renders = shims.map((shim, i) => shim.render({
            model: models[i],
            el: els[i],
            signal: controllers[i].signal,
        }));
        assert.equal(requests.length, 1);
        assert.equal(requests[0].index, 0);

        // Abort widget #1 while its bundle request is in flight.
        controllers[0].abort();
        await new Promise(resolve => setTimeout(resolve, 0));

        // Widgets #2-#5 must coalesce onto exactly 1 retry request (total = 2).
        assert.equal(requests.length, 2, 'Waiters must coalesce onto 1 single retry');
        assert.notEqual(requests[1].index, 0);
        assert.equal(models[0].listeners.get('msg:custom')?.size ?? 0, 0);

        // Fulfill the single retry request.
        requests[1].model.emit(
            'msg:custom',
            { type: 'anymol_bundle', request_id: requests[1].msg.request_id, hash: GENERATED_SHIM.hash },
            [new TextEncoder().encode(FAKE_BUNDLE_JS), new TextEncoder().encode(FAKE_BUNDLE_CSS)],
        );

        const results = await Promise.all(renders);
        assert.equal(requests.length, 2);
        assert.equal(results[0], undefined);
        assert.equal(els[0].renderedToken, undefined, 'Aborted widget #1 must not render');
        assert.equal(els[0].children.length, 0, 'Aborted widget #1 must not show an error box');
        assert.equal(els[0].textContent, '');

        const renderedTokens = new Set(els.slice(1).map(el => el.renderedToken));
        assert.equal(renderedTokens.size, 1, 'Widgets #2-#5 must all succeed with the same cached module');
        assert.equal(typeof els[1].renderedToken, 'symbol');
        assert.equal(createdUrls.length, 1);
        assert.deepEqual(revokedUrls, createdUrls);
        assert.equal(dom.doc.head.children.length, 1);
        for (const m of models) {
            assert.equal(m.listeners.get('msg:custom')?.size ?? 0, 0);
        }
    });

    // A waiter aborting mid-flight must unblock immediately without cancelling the owner's request.
    await withShimEnv(async ({ dom }) => {
        const [shim1, shim2] = await Promise.all([importShimInstance(), importShimInstance()]);
        const c1 = new AbortController();
        const c2 = new AbortController();
        const requests = [];
        const m1 = modelFixture({}, { onSend(msg) { if (msg?.type === 'anymol_bundle_request') requests.push(msg); } });
        const m2 = modelFixture({}, { onSend(msg) { if (msg?.type === 'anymol_bundle_request') requests.push(msg); } });
        const el1 = dom.createHost(dom.doc);
        const el2 = dom.createHost(dom.doc);

        const r1 = shim1.render({ model: m1, el: el1, signal: c1.signal });
        const r2 = shim2.render({ model: m2, el: el2, signal: c2.signal });
        assert.equal(requests.length, 1);

        c2.abort();
        assert.equal(await r2, undefined, 'Aborted waiter must resolve immediately without waiting for owner');
        assert.equal(el2.renderedToken, undefined);

        // Owner completes normally with the original single request.
        m1.emit(
            'msg:custom',
            { type: 'anymol_bundle', request_id: requests[0].request_id, hash: GENERATED_SHIM.hash },
            [new TextEncoder().encode(FAKE_BUNDLE_JS), new TextEncoder().encode(FAKE_BUNDLE_CSS)],
        );
        await r1;
        assert.equal(requests.length, 1);
        assert.equal(typeof el1.renderedToken, 'symbol');
    });
});

test('bundle shim offline and error failures do not retry infinitely and render safe textContent', async () => {
    // Case 1: Bundle error reply with XSS-like string -> 0 retries for owner, plain textContent only.
    await withShimEnv(async ({ dom, key }) => {
        const shim = await importShimInstance();
        const requests = [];
        const model = modelFixture({}, {
            onSend(msg) {
                if (msg?.type === 'anymol_bundle_request') requests.push(msg);
            },
        });
        const el = dom.createHost(dom.doc);

        const done = shim.render({ model, el });
        assert.equal(requests.length, 1);
        const xssMessage = 'Bundle version mismatch: <img src=x onerror=alert(1)>';
        model.emit('msg:custom', {
            type: 'anymol_bundle_error',
            request_id: requests[0].request_id,
            error: xssMessage,
        });

        await done;
        assert.equal(requests.length, 1, 'Owner failure must not retry');
        assert.equal(el.children.length, 1);
        assert.equal(el.children[0].textContent, xssMessage);
        assert.equal(model.listeners.get('msg:custom')?.size ?? 0, 0);
        assert.equal(globalThis[key].inflight, null);
        assert.equal(globalThis[key].resolved, null);
    });

    // Case 2: Offline kernel timeout (15s) -> 0 retries for owner, plain-text offline message.
    await withShimEnv(async ({ dom }) => {
        const origSetTimeout = globalThis.setTimeout;
        const origClearTimeout = globalThis.clearTimeout;
        const timers = new Map();
        let nextTimerId = 1;
        globalThis.setTimeout = (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, { fn, ms });
            return id;
        };
        globalThis.clearTimeout = id => { timers.delete(id); };

        try {
            const shim = await importShimInstance();
            const requests = [];
            const model = modelFixture({}, {
                onSend(msg) {
                    if (msg?.type === 'anymol_bundle_request') requests.push(msg);
                },
            });
            const el = dom.createHost(dom.doc);

            const done = shim.render({ model, el });
            assert.equal(requests.length, 1);
            assert.equal(timers.size, 1);
            const [{ fn, ms }] = [...timers.values()];
            assert.equal(ms, 15000);
            fn();

            await done;
            assert.equal(requests.length, 1, 'Timed-out owner must get 0 retries');
            assert.equal(timers.size, 0);
            assert.equal(el.children.length, 1);
            assert.match(el.children[0].textContent, /no active Python kernel/i);
            assert.equal(model.listeners.get('msg:custom')?.size ?? 0, 0);
        } finally {
            globalThis.setTimeout = origSetTimeout;
            globalThis.clearTimeout = origClearTimeout;
        }
    });

    // Case 3: Multiple concurrent offline widgets bound retries (1 initial + 1 coalesced retry = 2 total).
    await withShimEnv(async ({ dom }) => {
        const origSetTimeout = globalThis.setTimeout;
        const origClearTimeout = globalThis.clearTimeout;
        const timers = new Map();
        let nextTimerId = 1;
        globalThis.setTimeout = (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, { fn, ms });
            return id;
        };
        globalThis.clearTimeout = id => { timers.delete(id); };

        try {
            const shims = await Promise.all(Array.from({ length: 3 }, () => importShimInstance()));
            const requests = [];
            const models = Array.from({ length: 3 }, () => modelFixture({}, {
                onSend(msg) {
                    if (msg?.type === 'anymol_bundle_request') requests.push(msg);
                },
            }));
            const els = Array.from({ length: 3 }, () => dom.createHost(dom.doc));

            const renders = shims.map((shim, i) => shim.render({ model: models[i], el: els[i] }));
            assert.equal(requests.length, 1);
            assert.equal(timers.size, 1);

            // Fire first timeout -> owner finishes with error, waiters coalesce onto 1 retry.
            const [firstTimer] = [...timers.values()];
            firstTimer.fn();
            await new Promise(resolve => origSetTimeout(resolve, 0));
            assert.equal(requests.length, 2);
            assert.equal(timers.size, 1);

            // Fire retry timeout -> all remaining widgets finish with error, no further retries.
            const [retryTimer] = [...timers.values()];
            retryTimer.fn();
            await Promise.all(renders);

            assert.equal(requests.length, 2, 'Concurrent offline failures must stop after 1 bounded retry');
            assert.equal(timers.size, 0);
            for (const el of els) {
                assert.equal(el.children.length, 1);
                assert.match(el.children[0].textContent, /no active Python kernel/i);
            }
            for (const m of models) {
                assert.equal(m.listeners.get('msg:custom')?.size ?? 0, 0);
            }
        } finally {
            globalThis.setTimeout = origSetTimeout;
            globalThis.clearTimeout = origClearTimeout;
        }
    });
});

test('bundle shim injects CSS once into document.head for detached props.el and once into ShadowRoot', async () => {
    await withShimEnv(async ({ dom }) => {
        const shims = await Promise.all(Array.from({ length: 5 }, () => importShimInstance()));
        const shadow = dom.createShadowRoot();
        const requests = [];
        const models = Array.from({ length: 5 }, (_, i) => {
            const m = modelFixture({}, {
                onSend(msg) {
                    if (msg?.type === 'anymol_bundle_request') requests.push({ model: m, index: i, msg });
                },
            });
            return m;
        });
        const detachedEls = [dom.createDetachedHost(), dom.createDetachedHost(), dom.createDetachedHost()];
        const shadowEls = [dom.createHost(shadow), dom.createHost(shadow)];
        for (const el of detachedEls) {
            assert.equal(el.getRootNode(), el);
            assert.equal(el.nodeType, 1);
        }
        assert.equal(shadow.nodeType, 11);

        const els = [...detachedEls, ...shadowEls];
        const renders = shims.map((shim, i) => shim.render({ model: models[i], el: els[i] }));
        assert.equal(requests.length, 1);

        requests[0].model.emit(
            'msg:custom',
            { type: 'anymol_bundle', request_id: requests[0].msg.request_id, hash: GENERATED_SHIM.hash },
            [new TextEncoder().encode(FAKE_BUNDLE_JS), new TextEncoder().encode(FAKE_BUNDLE_CSS)],
        );
        await Promise.all(renders);

        assert.equal(dom.doc.head.children.length, 1, 'Detached elements must inject CSS once into document.head');
        assert.equal(dom.doc.head.children[0].getAttribute('data-anymol-css'), GENERATED_SHIM.hash);
        assert.equal(dom.doc.head.children[0].textContent, FAKE_BUNDLE_CSS);
        for (const el of detachedEls) {
            assert.equal(el.children.filter(c => c.tagName === 'style').length, 0, 'Detached el must not receive inline <style>');
            assert.equal(typeof el.renderedToken, 'symbol');
        }
        assert.equal(shadow.children.length, 1, 'Real ShadowRoot (nodeType === 11) must receive CSS once');
        assert.equal(shadow.children[0].getAttribute('data-anymol-css'), GENERATED_SHIM.hash);
        assert.equal(shadow.children[0].textContent, FAKE_BUNDLE_CSS);
        for (const el of shadowEls) {
            assert.equal(el.children.filter(c => c.tagName === 'style').length, 0);
            assert.equal(el.renderedToken, detachedEls[0].renderedToken);
        }
    });
});

test('bundle shim handles 2+ sequential owner aborts without exhausting retry budget', async () => {
    await withShimEnv(async ({ dom, createdUrls, revokedUrls }) => {
        const shims = await Promise.all(Array.from({ length: 4 }, () => importShimInstance()));
        const controllers = Array.from({ length: 4 }, () => new AbortController());
        const requests = [];
        const models = Array.from({ length: 4 }, (_, i) => {
            const m = modelFixture({}, {
                onSend(msg) {
                    if (msg?.type === 'anymol_bundle_request') requests.push({ model: m, index: i, msg });
                },
            });
            return m;
        });
        const els = Array.from({ length: 4 }, () => dom.createHost(dom.doc));

        const renders = shims.map((shim, i) => shim.render({
            model: models[i],
            el: els[i],
            signal: controllers[i].signal,
        }));
        assert.equal(requests.length, 1);
        assert.equal(requests[0].index, 0);

        // First owner (W0) aborts -> another live widget (W1) takes over.
        controllers[0].abort();
        await new Promise(resolve => setTimeout(resolve, 0));
        assert.equal(requests.length, 2);
        const owner2 = requests[1].index;
        assert.notEqual(owner2, 0);

        // Second owner (W1) also aborts -> remaining live widget (W2) takes over.
        controllers[owner2].abort();
        await new Promise(resolve => setTimeout(resolve, 0));
        assert.equal(requests.length, 3, 'Third live widget must take over after 2 sequential owner aborts');
        const owner3 = requests[2].index;
        assert.notEqual(owner3, 0);
        assert.notEqual(owner3, owner2);

        // Fulfill third owner's request -> all surviving widgets render cleanly with 0 error boxes.
        requests[2].model.emit(
            'msg:custom',
            { type: 'anymol_bundle', request_id: requests[2].msg.request_id, hash: GENERATED_SHIM.hash },
            [new TextEncoder().encode(FAKE_BUNDLE_JS), new TextEncoder().encode(FAKE_BUNDLE_CSS)],
        );

        const results = await Promise.all(renders);
        assert.equal(requests.length, 3);
        assert.equal(createdUrls.length, 1);
        assert.deepEqual(revokedUrls, createdUrls);
        assert.equal(dom.doc.head.children.length, 1);

        const aborted = new Set([0, owner2]);
        const liveTokens = new Set();
        for (let i = 0; i < 4; i++) {
            assert.equal(els[i].children.length, 0, `Widget ${i} must not render an error box`);
            assert.equal(els[i].textContent, '');
            assert.equal(models[i].listeners.get('msg:custom')?.size ?? 0, 0);
            if (aborted.has(i)) {
                assert.equal(results[i], undefined);
                assert.equal(els[i].renderedToken, undefined);
            } else {
                assert.equal(typeof results[i], 'function');
                assert.equal(typeof els[i].renderedToken, 'symbol');
                liveTokens.add(els[i].renderedToken);
            }
        }
        assert.equal(liveTokens.size, 1, 'All surviving widgets must share the single cached module');
    });
});

test('bundle shim clears timeout and msg:custom listener immediately on payload arrival before slow import', async () => {
    // Case 1: Slow import(url) after payload delivery does not time out and renders cleanly.
    await withShimEnv(async ({ dom, createdUrls, revokedUrls }) => {
        const origSetTimeout = globalThis.setTimeout;
        const origClearTimeout = globalThis.clearTimeout;
        const timers = new Map();
        let nextTimerId = 1;
        globalThis.setTimeout = (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, { fn, ms });
            return id;
        };
        globalThis.clearTimeout = id => { timers.delete(id); };

        let releaseImport;
        const gateKey = '__anymolSlowImportGate';
        globalThis[gateKey] = new Promise(resolve => { releaseImport = resolve; });

        try {
            const shim = await importShimInstance();
            const requests = [];
            const model = modelFixture({}, {
                onSend(msg) {
                    if (msg?.type === 'anymol_bundle_request') requests.push(msg);
                },
            });
            const el = dom.createHost(dom.doc);
            const slowJs = `
                await globalThis.${gateKey};
                ${FAKE_BUNDLE_JS}
            `;

            const renderPromise = shim.render({ model, el });
            assert.equal(requests.length, 1);
            assert.equal(timers.size, 1);
            assert.equal(model.listeners.get('msg:custom')?.size ?? 0, 1);

            model.emit(
                'msg:custom',
                { type: 'anymol_bundle', request_id: requests[0].request_id, hash: GENERATED_SHIM.hash },
                [new TextEncoder().encode(slowJs), new TextEncoder().encode(FAKE_BUNDLE_CSS)],
            );

            // Immediately on payload arrival (before import resolves), timer and comm listener are cleared.
            assert.equal(timers.size, 0, 'Timeout timer must be cleared before awaiting import(url)');
            assert.equal(model.listeners.get('msg:custom')?.size ?? 0, 0, 'msg:custom listener must be removed before awaiting import(url)');

            await new Promise(resolve => origSetTimeout(resolve, 10));
            assert.equal(el.renderedToken, undefined, 'import(url) should still be pending on the gate');
            assert.equal(el.children.length, 0);

            releaseImport();
            await renderPromise;

            assert.equal(typeof el.renderedToken, 'symbol');
            assert.equal(el.children.length, 0);
            assert.equal(createdUrls.length, 1);
            assert.deepEqual(revokedUrls, createdUrls);
            assert.equal(dom.doc.head.children.length, 1);
        } finally {
            delete globalThis[gateKey];
            globalThis.setTimeout = origSetTimeout;
            globalThis.clearTimeout = origClearTimeout;
        }
    });

    // Case 2: Signal abort listener remains active while slow import(url) is in flight.
    await withShimEnv(async ({ dom, createdUrls, revokedUrls }) => {
        const origSetTimeout = globalThis.setTimeout;
        const origClearTimeout = globalThis.clearTimeout;
        const timers = new Map();
        let nextTimerId = 1;
        globalThis.setTimeout = (fn, ms) => {
            const id = nextTimerId++;
            timers.set(id, { fn, ms });
            return id;
        };
        globalThis.clearTimeout = id => { timers.delete(id); };

        let releaseImport;
        const gateKey = '__anymolSlowImportAbortGate';
        globalThis[gateKey] = new Promise(resolve => { releaseImport = resolve; });

        try {
            const shim = await importShimInstance();
            const controller = new AbortController();
            const requests = [];
            const model = modelFixture({}, {
                onSend(msg) {
                    if (msg?.type === 'anymol_bundle_request') requests.push(msg);
                },
            });
            const el = dom.createHost(dom.doc);
            const slowJs = `
                await globalThis.${gateKey};
                ${FAKE_BUNDLE_JS}
            `;

            const renderPromise = shim.render({ model, el, signal: controller.signal });
            model.emit(
                'msg:custom',
                { type: 'anymol_bundle', request_id: requests[0].request_id, hash: GENERATED_SHIM.hash },
                [new TextEncoder().encode(slowJs), new TextEncoder().encode(FAKE_BUNDLE_CSS)],
            );
            assert.equal(timers.size, 0);
            assert.equal(model.listeners.get('msg:custom')?.size ?? 0, 0);

            controller.abort();
            assert.equal(await renderPromise, undefined, 'Abort must settle immediately during slow import(url)');
            assert.equal(el.renderedToken, undefined);
            assert.equal(el.children.length, 0);

            releaseImport();
            await new Promise(resolve => origSetTimeout(resolve, 10));
            assert.equal(createdUrls.length, 1);
            assert.deepEqual(revokedUrls, createdUrls);
        } finally {
            delete globalThis[gateKey];
            globalThis.setTimeout = origSetTimeout;
            globalThis.clearTimeout = origClearTimeout;
        }
    });
});
