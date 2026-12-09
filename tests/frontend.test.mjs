import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compileMolstar } from './helpers.mjs';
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
