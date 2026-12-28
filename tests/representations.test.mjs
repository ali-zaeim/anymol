import { test } from 'node:test';
import assert from 'node:assert/strict';
import { compileMolstar, installDomStub } from './helpers.mjs';

installDomStub();

const {
    RepresentationController, PluginContext, DefaultPluginSpec, StateTransforms, StateObject,
    selectionExpression, Script, Structure, StructureSelection, StructureElement, SelectionScriptError,
    applyColoring, clearColoring, addMeasurement, clearMeasurements, NoncovalentContacts, applyInteractions,
    InteractionsProvider, InteractionType, InteractionFlag, Scene, defaultSceneSnapshot,
    nothingApplied, loadTrajectoryStructure, CoordinateBackend,
} = await compileMolstar(`
    export { applyColoring, clearColoring } from './scene/coloring.ts';
    export { addMeasurement, clearMeasurements } from './scene/measurements.ts';
    export { Scene, defaultSceneSnapshot, nothingApplied } from './scene/scene.ts';
    export { NoncovalentContacts, applyInteractions } from './scene/noncovalent.ts';
    export * from './scene/representations.ts';
    export { loadTrajectoryStructure } from './playback/coordinate-model.ts';
    export { CoordinateBackend } from './playback/backends.ts';
    export { InteractionsProvider } from 'molstar/lib/mol-model-props/computed/interactions';
    export { InteractionType, InteractionFlag } from 'molstar/lib/mol-model-props/computed/interactions/common';
    export { selectionExpression, SelectionScriptError } from './scene/selections.ts';
    export { PluginContext } from 'molstar/lib/mol-plugin/context';
    export { DefaultPluginSpec } from 'molstar/lib/mol-plugin/spec';
    export { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
    export { StateObject } from 'molstar/lib/mol-state';
    export { Script } from 'molstar/lib/mol-script/script';
    export { Structure, StructureSelection, StructureElement } from 'molstar/lib/mol-model/structure';
`);

const pdb = [
    'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N',
    'ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C',
    'ATOM      3  C   ALA A   1       2.000   1.350   0.000  1.00  0.00           C',
    'ATOM      4  N   GLY A   2       3.350   1.350   0.000  1.00  0.00           N',
    'ATOM      5  CA  GLY A   2       4.000   2.700   0.000  1.00  0.00           C',
    'ATOM      6  C   GLY A   2       5.450   2.700   0.000  1.00  0.00           C',
    'END', '',
].join('\n');

const saltBridges = [
    'ATOM      1  N   ARG A 283     -70.080  32.915   7.393  1.00  0.00           N',
    'ATOM      2  CA  ARG A 283     -70.398  31.484   7.175  1.00  0.00           C',
    'ATOM      3  C   ARG A 283     -70.091  30.558   8.359  1.00  0.00           C',
    'ATOM      4  O   ARG A 283     -70.810  29.593   8.595  1.00  0.00           O',
    'ATOM      5  CB  ARG A 283     -69.689  30.973   5.901  1.00  0.00           C',
    'ATOM      6  CG  ARG A 283     -69.953  29.524   5.477  1.00  0.00           C',
    'ATOM      7  CD  ARG A 283     -71.433  29.192   5.311  1.00  0.00           C',
    'ATOM      8  NE  ARG A 283     -71.650  27.750   5.159  1.00  0.00           N',
    'ATOM      9  CZ  ARG A 283     -72.767  27.086   5.484  1.00  0.00           C',
    'ATOM     10  NH1 ARG A 283     -73.833  27.706   5.997  1.00  0.00           N',
    'ATOM     11  NH2 ARG A 283     -72.820  25.767   5.294  1.00  0.00           N',
    'ATOM     12  N   ASP B 354     -73.974  21.897   8.034  1.00  0.00           N',
    'ATOM     13  CA  ASP B 354     -72.534  21.612   8.010  1.00  0.00           C',
    'ATOM     14  C   ASP B 354     -71.972  21.419   9.426  1.00  0.00           C',
    'ATOM     15  O   ASP B 354     -71.167  20.519   9.646  1.00  0.00           O',
    'ATOM     16  CB  ASP B 354     -71.733  22.654   7.203  1.00  0.00           C',
    'ATOM     17  CG  ASP B 354     -71.784  24.058   7.790  1.00  0.00           C',
    'ATOM     18  OD1 ASP B 354     -72.896  24.616   7.915  1.00  0.00           O',
    'ATOM     19  OD2 ASP B 354     -70.703  24.615   8.088  1.00  0.00           O',
    'ATOM     20  N   HIS C 357     -70.886  26.001  12.577  1.00  0.00           N',
    'ATOM     21  CA  HIS C 357     -71.473  26.984  13.490  1.00  0.00           C',
    'ATOM     22  C   HIS C 357     -72.875  26.540  13.907  1.00  0.00           C',
    'ATOM     23  O   HIS C 357     -73.502  25.729  13.219  1.00  0.00           O',
    'ATOM     24  CB  HIS C 357     -71.472  28.393  12.857  1.00  0.00           C',
    'ATOM     25  CG  HIS C 357     -72.388  28.557  11.674  1.00  0.00           C',
    'ATOM     26  ND1 HIS C 357     -72.260  27.823  10.514  1.00  0.00           N',
    'ATOM     27  CD2 HIS C 357     -73.415  29.413  11.460  1.00  0.00           C',
    'ATOM     28  CE1 HIS C 357     -73.190  28.192   9.654  1.00  0.00           C',
    'ATOM     29  NE2 HIS C 357     -73.901  29.160  10.202  1.00  0.00           N',
    'END', '',
].join('\n');

async function fixture(t, text = pdb) {
    const plugin = new PluginContext(DefaultPluginSpec());
    await plugin.init();
    t.after(() => plugin.dispose());
    const data = await plugin.builders.data.rawData({ data: text });
    const trajectory = await plugin.builders.structure.parseTrajectory(data, 'pdb');
    const model = await plugin.builders.structure.createModel(trajectory);
    const structure = await plugin.builders.structure.createStructure(model);
    return { plugin, structure, controller: new RepresentationController(plugin) };
}

const spec = (props = {}) => ({
    type: 'ball-and-stick',
    selection: 'all',
    color: null,
    color_theme: null,
    opacity: null,
    params: {},
    ...props,
});

const visuals = plugin => [...plugin.state.data.cells.values()].filter(
    cell => cell.transform.transformer === StateTransforms.Representation.StructureRepresentation3D,
);

function createSession(plugin, representations = new RepresentationController(plugin)) {
    return {
        plugin,
        active: true,
        representations,
        applied: nothingApplied(),
        focusedRevision: 0,
        problems: new Map(),
        activeColors: null,
        dirtyColors: false,
        selectionError: '',
        representationError: '',
        setTooltip() {},
    };
}

test('selection expressions select atoms, inclusive ranges, and unions without duplication', async t => {
    const { structure } = await fixture(t);
    for (const [selection, count] of [
        ['all', 6], [[], 0], [[{ resid: 1 }], 3],
        [[{ resid: 1, atom_name: 'CA' }], 1],
        [[{ chain: 'A', resid_range: [1, 2], polymer_only: true }], 6],
        [[{ resname: 'GLY' }], 3], [[{ chain: 'B' }], 0],
        [[{ resid: 1 }, { atom_name: 'CA' }], 4],
        [[{ atom_index: 4 }], 1], [[{ atom_index: [0, 4, 5] }], 3],
        [[{ resid: 1, atom_index: [1, 4] }], 1],
        [[{ within: { distance: 1.4, selection: [{ atom_index: 2 }] } }], 2],
        [[{ within: { distance: 1.4, selection: [{ atom_index: 2 }], include_target: false } }], 1],
        [[{ resname: 'GLY', within: { distance: 1.4, selection: [{ atom_index: 2 }] } }], 1],
        [[{ resname: 'GLY', within: { distance: 1.4, selection: [{ atom_index: 2 }] }, whole_residues: true }], 3],
        [[{ atom_name: 'CA', whole_residues: true }], 6], [[{ within: { distance: 9, selection: [] } }], 0],
        [[{ chain: ['A', 'B'] }], 6],
        [[{ resid: [1, 2] }], 6],
        [[{ resname: ['ALA', 'UNK'] }], 3],
        [[{ atom_name: ['N', 'CA'] }], 4],
        [[{ resid: 1, exclude: [{ atom_name: 'CA' }] }], 2],
        [[{ exclude: [{ resid: 2 }] }], 3],
        [[{ vmd: 'resname GLY', atom_name: 'CA' }], 1],
    ]) {
        const expression = JSON.parse(JSON.stringify(selectionExpression(selection)));
        const result = Script.getStructureSelection(expression, structure.obj.data);
        assert.equal(StructureSelection.unionStructure(result).elementCount, count);
    }
    const largeIndices = Array.from({ length: 150_000 }, (_, index) => index);
    const largeExpr = selectionExpression([{ atom_index: largeIndices }]);
    assert.equal(StructureSelection.unionStructure(Script.getStructureSelection(largeExpr, structure.obj.data)).elementCount, 6);
    assert.throws(
        () => selectionExpression([{ within: { distance: 1, selection: [{ pymol: 'resn GLY and' }] } }]),
        error => error instanceof SelectionScriptError && error.message.includes('pymol selection "resn GLY and"'),
    );
    assert.throws(
        () => selectionExpression([{ molscript: '(sel.atom.foo)' }]),
        error => error instanceof SelectionScriptError && error.message.includes('molscript selection'),
    );
    assert.throws(
        () => selectionExpression([{ molscript: 'resname ALA' }]),
        error => error instanceof SelectionScriptError && error.message.includes('molscript selection'),
    );
    assert.throws(
        () => selectionExpression([{ molscript: '(+ 1 2)' }]),
        error => error instanceof SelectionScriptError && error.message.includes('molscript selection'),
    );
    assert.throws(() => selectionExpression([{}]), /cannot be empty/);
});

test('real Mol* representations replace or keep defaults and update in place by position', async t => {
    const { plugin, structure, controller } = await fixture(t);
    await plugin.builders.structure.representation.applyPreset(structure, 'auto');
    await plugin.builders.structure.representation.addRepresentation(structure, { type: 'line' });
    const others = visuals(plugin).length;
    assert.ok(others > 1, 'Mol* must create default representations');

    let items = [spec({ selection: [{ resid: 1 }], color: 0x123456, opacity: 0.4 })];
    await controller.sync({ keep_defaults: true, items });
    assert.equal(visuals(plugin).length, others + 1);
    await controller.sync({ keep_defaults: true, items: [] });
    assert.equal(visuals(plugin).length, others, 'keeping defaults still removes dropped entries');
    await controller.sync({ keep_defaults: false, items });
    assert.equal(visuals(plugin).length, 1);
    let repr = visuals(plugin)[0];
    const ref = repr.transform.ref;
    assert.equal(repr.obj.data.sourceData.elementCount, 3);
    assert.equal(repr.params.values.colorTheme.params.value, 0x123456);
    assert.equal(repr.params.values.type.params.alpha, 0.4);

    items = [spec({
        type: 'spacefill',
        selection: [{ atom_name: 'CA' }],
        color_theme: 'element-symbol',
        params: { typeParams: { sizeFactor: 0.7 } },
    })];
    await controller.sync({ items });
    repr = plugin.state.data.cells.get(ref);
    assert.equal(repr.params.values.type.name, 'spacefill');
    assert.equal(repr.obj.data.sourceData.elementCount, 2);
    assert.equal(repr.params.values.colorTheme.name, 'element-symbol');
    assert.equal(repr.params.values.type.params.sizeFactor, 0.7);

    const version = plugin.state.data.cells.get(ref).transform.version;
    await controller.sync({ items });
    await controller.sync({ items: [...items, spec({ type: 'line' })] });
    assert.equal(visuals(plugin).length, 2);
    await controller.sync({ items });
    assert.equal(visuals(plugin).length, 1);
    assert.equal(plugin.state.data.cells.get(ref).transform.version, version);
    await controller.sync({ items: [] });
    assert.equal(visuals(plugin).length, 0);
    assert.equal(plugin.managers.structure.hierarchy.current.structures[0].components.length, 0);
    assert.equal(structure.obj.data.elementCount, 6);

    plugin.managers.structure.focus.setFromLoci(StructureElement.Loci.all(structure.obj.data));
    for (let wait = 0; wait < 100 && !visuals(plugin).length; wait++) {
        await new Promise(resolve => setTimeout(resolve, 10));
    }
    const focus = visuals(plugin).map(cell => cell.transform.ref);
    assert.ok(focus.length > 0, 'Mol* must create focus visuals');
    await controller.sync({ items });
    assert.deepEqual(visuals(plugin).map(cell => cell.transform.ref).filter(r => focus.includes(r)), focus);
});

test('interactions show only contacts that join the selection to its partner', async t => {
    const { plugin, controller } = await fixture(t, saltBridges);
    const contactCells = () => [...plugin.state.data.cells.values()]
        .filter(cell => cell.transform.transformer === NoncovalentContacts);
    const show = entries => applyInteractions(plugin, entries.map(entry => ({
        selection: 'all',
        partner: 'all',
        kinds: null,
        ...entry,
    })), () => true);

    const drawn = () => {
        const structure = contactCells()[0].obj.data;
        const { unitsContacts, contacts } = InteractionsProvider.get(structure).value;
        const found = new Set();
        const add = (type, flag, ...ends) => {
            if (flag !== InteractionFlag.Filtered) found.add(`${InteractionType[type]} ${ends.sort()}`);
        };
        for (const unit of structure.units) {
            const { a, b, edgeProps } = unitsContacts.get(unit.id);
            for (let i = 0; i < a.length; i++) {
                add(edgeProps.type[i], edgeProps.flag[i], `${unit.id}:${a[i]}`, `${unit.id}:${b[i]}`);
            }
        }
        for (const edge of contacts.edges) {
            add(edge.props.type, edge.props.flag, `${edge.unitA}:${edge.indexA}`, `${edge.unitB}:${edge.indexB}`);
        }
        return [...found].map(contact => contact.split(' ')[0]).sort();
    };

    const asp = [{ chain: 'B' }];
    const ionic = { selection: asp, kinds: { ionic: {} } };
    await show([ionic]);
    assert.deepEqual(drawn(), ['Ionic', 'Ionic']);
    assert.equal(visuals(plugin)[0].params.values.type.name, 'interactions');

    await controller.sync({ items: [spec({ selection: asp })] });
    assert.equal(contactCells().length, 1);
    await show([{ ...ionic, partner: [{ chain: 'A' }] }]);
    assert.equal(contactCells().length, 1);
    assert.deepEqual(drawn(), ['Ionic']);

    await show([{ ...ionic, selection: 'all', partner: asp }]);
    assert.deepEqual(drawn(), ['Ionic', 'Ionic']);
    await show([{ ...ionic, kinds: { ionic: { distanceMax: 3 } } }]);
    assert.deepEqual(drawn(), []);
    await assert.rejects(show([{ ...ionic, partner: [{ pymol: 'resn ARG and' }] }]), SelectionScriptError);
    assert.equal(contactCells().length, 1);
    await show([{ ...ionic, selection: [{ chain: 'Z' }] }]);
    assert.equal(contactCells().length, 0);
    assert.equal(visuals(plugin).length, 1);
});

test('clearing colors removes UI overpaint and retains representation color themes', async t => {
    const { plugin, structure, controller } = await fixture(t);
    await controller.sync({ items: [spec({ color: 0x123456 })] });
    const ui = await plugin.builders.structure.representation.addRepresentation(structure, {
        type: 'line',
        color: 'uniform',
        colorParams: { value: 0xff0000, lightness: 2 },
    });
    const overpaint = await plugin.state.data.build().to(ui).apply(
        StateTransforms.Representation.OverpaintStructureRepresentation3DFromBundle,
        {
            layers: [{
                bundle: StructureElement.Bundle.fromLoci(StructureElement.Loci.all(structure.obj.data)),
                color: 0x00ff00,
                clear: false,
            }],
        },
    ).commit();
    const refs = visuals(plugin).map(cell => cell.transform.ref);
    await clearColoring(plugin);
    assert.deepEqual(visuals(plugin).map(cell => cell.transform.ref), refs);
    assert.equal(plugin.state.data.cells.has(overpaint.ref), false);
    assert.ok(visuals(plugin).some(cell => cell.obj.data.repr.theme.color.color({}) === 0x123456));
    assert.equal(structure.obj.data.elementCount, 6);
});

test('untranslatable scripts and empty selections preserve existing visuals cleanly', async t => {
    const { plugin, controller } = await fixture(t);
    await controller.sync({ items: [spec()] });
    await assert.rejects(
        controller.sync({ items: [spec({ type: 'line' }), spec({ selection: [{ vmd: 'name and' }] })] }),
        SelectionScriptError,
    );
    assert.equal(visuals(plugin).length, 1);
    await controller.sync({ items: [spec({ type: 'line' })] });
    assert.equal(visuals(plugin)[0].params.values.type.name, 'line');

    await controller.sync({ items: [spec({ selection: [] })] });
    assert.equal(visuals(plugin).length, 0);
    const config = { items: [spec(), spec({ type: 'line' })] };
    await controller.sync(config);
    await new RepresentationController(plugin).sync(config);
    assert.equal(visuals(plugin).length, 2);
    assert.equal(await controller.sync({ items: [] }, () => false), false);
    assert.equal(visuals(plugin).length, 2);
});

test('Scene tracks per-part selection errors, repaints colors on representation changes, and isolates sessions', async t => {
    const { plugin, controller } = await fixture(t);
    const chainB = [{ chain: 'B' }];
    const first = [{ resid: 1 }];
    const colors = selection => ({ revision: 0, items: [{ selection, color: 0xff0000 }], non_selected_color: null });

    let snapshot = {
        ...defaultSceneSnapshot(),
        representations: { revision: 1, keep_defaults: false, items: [spec(), spec({ selection: chainB })] },
        colors: { ...colors(chainB), revision: 1 },
        tooltips: { revision: 1, items: [{ selection: first, text: 'first' }] },
        measurements: {
            revision: 1,
            items: [
                { type: 'distance', selections: [first, chainB], params: {} },
                { type: 'label', selections: [chainB], params: {} },
            ],
        },
        interactions: { revision: 1, items: [{ selection: first, partner: chainB, kinds: null }] },
        focus: { revision: 1, selections: chainB },
    };

    const session = createSession(plugin, controller);
    const scene = new Scene(() => snapshot, edit => edit());
    await scene.load(session);

    const unmatched = path => `${path} matches no atoms: {"chain":"B"}`;
    const expected = [
        `set_representations: ${unmatched('representations[1]["selection"]')}`,
        `set_interactions: ${unmatched('interactions[0]["partner"]')}`,
        `set_colors: ${unmatched('colors[0]["selection"]')}`,
        `focus: ${unmatched('selection')}`,
        `set_measurements: ${unmatched('measurements[0]["selection"][1]')}`,
        `set_measurements: ${unmatched('measurements[1]["selection"]')}`,
    ];
    assert.deepEqual(session.selectionError.split('\n'), expected);

    snapshot = { ...snapshot, colors: { ...colors([{ vmd: 'name and' }]), revision: 2 } };
    await scene.change('colors', session);
    assert.match(session.selectionError.split('\n')[2], /^set_colors: Mol\* cannot translate the vmd selection "name and"/);

    snapshot = { ...snapshot, colors: { ...colors(first), revision: 3 } };
    await scene.change('colors', session);
    assert.deepEqual(session.selectionError.split('\n'), expected.filter(line => !line.startsWith('set_colors')));

    // Updating representations repaints active selection colors onto newly created visuals.
    const overpainted = () => [...plugin.state.data.cells.values()]
        .filter(cell => cell.transform.transformer.id.includes('overpaint'));
    snapshot = {
        ...snapshot,
        representations: { revision: 2, keep_defaults: false, items: [spec({ type: 'cartoon' }), spec({ type: 'spacefill' })] },
    };
    await scene.change('representations', session);
    assert.equal(visuals(plugin).length, 2);
    assert.equal(overpainted().length, 2);

    // A fresh session with selections='all' starts with clean selectionError.
    snapshot = {
        ...defaultSceneSnapshot(),
        representations: { revision: 1, keep_defaults: false, items: [spec()] },
        focus: { revision: 1, selections: 'all' },
    };
    const session2 = createSession(plugin);
    await scene.load(session2);
    assert.equal(session2.selectionError, '');
});

test('dynamic empty selections, static/dynamic swaps, escaped tooltips, and partner valence', async t => {
    const { plugin, controller } = await fixture(t);

    // Static -> dynamic -> static at the same index leaves no orphan visuals.
    await controller.sync({ items: [spec({ selection: [{ resid: 1 }], type: 'cartoon' })] });
    assert.equal(visuals(plugin).length, 1);
    await controller.sync({
        items: [spec({
            selection: [{ within: { distance: 2.0, selection: [{ atom_index: 0 }] } }],
            type: 'ball-and-stick',
        })],
    });
    assert.equal(visuals(plugin).length, 1);
    await controller.sync({ items: [spec({ selection: [{ resid: 2 }], type: 'line' })] });
    assert.equal(visuals(plugin).length, 1);
    assert.equal(visuals(plugin)[0].params.values.type.name, 'line');

    // Label customText stays raw for 3D SDF text while hover tooltip is HTML-escaped.
    await addMeasurement(plugin, {
        type: 'label',
        selections: [[{ atom_index: 0 }]],
        params: {
            customText: '<img src=x onerror=alert(1)>',
            labelParams: { customText: '<img src=x onerror=alert(1)>' },
            visualParams: { visuals: [] },
        },
    });
    const labelCell = [...plugin.state.data.cells.values()]
        .find(cell => cell.transform.transformer.id.includes('structure-selections-label-3d'));
    assert.ok(labelCell);
    assert.equal(labelCell.params.values.customText, '<img src=x onerror=alert(1)>');
    assert.equal(labelCell.params.values.tooltip, '&lt;img src=x onerror=alert(1)&gt;');

    // Dynamic empty selections stay alive across frames and applyColoring skips NoncovalentContacts.
    const sbEnv = await fixture(t, saltBridges);
    const dynamicEmpty = [{ within: { distance: 0.2, selection: [{ atom_index: 0 }], include_target: false } }];
    await sbEnv.controller.sync({ items: [spec({ selection: dynamicEmpty })] });
    assert.equal(visuals(sbEnv.plugin).length, 1);
    assert.equal(visuals(sbEnv.plugin)[0].obj.data.sourceData.elementCount, 0);

    const asp = [{ chain: 'B' }];
    await sbEnv.controller.sync({
        items: [spec({ selection: asp, color_theme: 'uncertainty', params: { colorParams: { domain: [0, 50] } } })],
    });
    await applyInteractions(sbEnv.plugin, [{ selection: asp, partner: 'all', kinds: { ionic: {} } }], () => true);
    await applyColoring(sbEnv.plugin, { items: [{ selection: asp, color: 0xff0000 }], non_selected_color: 0xcccccc });
    const overpainted = [...sbEnv.plugin.state.data.cells.values()]
        .filter(cell => cell.transform.transformer.id.includes('overpaint'));
    assert.equal(overpainted.length, 1);

    // NoncovalentContacts with explicit partner preserves peptide bonds on neighbor residues.
    const alaProLigand = [
        'ATOM      1  N   ALA A   1      -1.200   1.400   0.000  1.00  0.00           N',
        'ATOM      2  CA  ALA A   1      -1.200   0.000   0.000  1.00  0.00           C',
        'ATOM      3  C   ALA A   1       0.000  -0.700   0.000  1.00  0.00           C',
        'ATOM      4  O   ALA A   1       0.000  -1.930   0.000  1.00  0.00           O',
        'ATOM      5  N   PRO A   2       1.150   0.000   0.000  1.00  0.00           N',
        'ATOM      6  CA  PRO A   2       2.450  -0.650   0.000  1.00  0.00           C',
        'ATOM      7  C   PRO A   2       3.600   0.350   0.000  1.00  0.00           C',
        'ATOM      8  O   PRO A   2       4.750  -0.050   0.000  1.00  0.00           O',
        'ATOM      9  CB  PRO A   2       2.450  -1.550   1.230  1.00  0.00           C',
        'ATOM     10  CG  PRO A   2       1.250  -1.100   2.020  1.00  0.00           C',
        'ATOM     11  CD  PRO A   2       1.050   0.350   1.420  1.00  0.00           C',
        'HETATM   12  O1  LIG B   9       1.150   0.000   2.900  1.00  0.00           O',
        'END', '',
    ].join('\n');
    const proEnv = await fixture(t, alaProLigand);
    const countHbonds = async partner => {
        await applyInteractions(proEnv.plugin, [{
            selection: [{ resname: 'LIG' }],
            partner,
            kinds: { 'hydrogen-bonds': { water: true } },
        }], () => true);
        const cell = [...proEnv.plugin.state.data.cells.values()]
            .find(c => c.transform.transformer === NoncovalentContacts);
        if (!cell) return 0;
        const { contacts } = InteractionsProvider.get(cell.obj.data).value;
        return contacts.edges.filter(e => e.props.flag !== InteractionFlag.Filtered).length;
    };
    assert.equal(await countHbonds([{ resid: 2 }]), await countHbonds('all'));
});

test('RepresentationController restores Mol* defaults when keep_defaults switches back to true', async t => {
    const { plugin, structure, controller } = await fixture(t);
    await plugin.builders.structure.representation.applyPreset(structure, 'auto');
    const initialCount = visuals(plugin).length;
    assert.ok(initialCount > 0, 'preset creates default representations');

    // Replace defaults with a single custom representation.
    await controller.sync({ keep_defaults: false, items: [spec({ type: 'spacefill' })] });
    assert.equal(visuals(plugin).length, 1);

    // Switching back to keep_defaults=true with items=[] removes custom rep and restores Mol* defaults.
    await controller.sync({ keep_defaults: true, items: [] });
    assert.equal(visuals(plugin).length, initialCount);
});

test('NoncovalentContacts handles empty kinds, dynamic empties without Structure.Empty, and asymmetric symmetry mates', async t => {
    const { plugin } = await fixture(t, saltBridges);

    // Empty kinds ({}) short-circuits without creating a NoncovalentContacts cell.
    await applyInteractions(plugin, [{ selection: 'all', partner: 'all', kinds: {} }], () => true);
    const contactCells = () => [...plugin.state.data.cells.values()]
        .filter(c => c.transform.transformer === NoncovalentContacts);
    assert.equal(contactCells().length, 0);

    // Dynamic empty selection creates a fresh empty Structure instead of mutating Structure.Empty.
    const dynamicEmpty = [{ within: { distance: 0.2, selection: [{ atom_index: 0 }], include_target: false } }];
    await applyInteractions(plugin, [{ selection: dynamicEmpty, partner: 'all', kinds: { ionic: {} } }], () => true);
    assert.equal(contactCells().length, 1);
    const emptyData = contactCells()[0].obj.data;
    assert.equal(emptyData.elementCount, 0);
    assert.notEqual(emptyData, Structure.Empty);
    await applyInteractions(plugin, [], () => true);
    assert.equal(contactCells().length, 0);

    // Asymmetric selection across symmetry-equivalent units splits the group so intra-unit
    // contacts are kept only on the selected copy, not leaked onto the other copy.
    const dimericPdb = [
        'REMARK 350 BIOMOLECULE: 1',
        'REMARK 350 APPLY THE FOLLOWING TO CHAINS: A',
        'REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000',
        'REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000',
        'REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000',
        'REMARK 350   BIOMT1   2  1.000000  0.000000  0.000000        0.00000',
        'REMARK 350   BIOMT2   2  0.000000  1.000000  0.000000        0.00000',
        'REMARK 350   BIOMT3   2  0.000000  0.000000  1.000000        6.00000',
        'ATOM      1  N   ASP A   1      -1.200   2.200   0.000  1.00  0.00           N',
        'ATOM      2  CA  ASP A   1       0.000   1.350   0.000  1.00  0.00           C',
        'ATOM      3  C   ASP A   1      -0.300  -0.150   0.000  1.00  0.00           C',
        'ATOM      4  O   ASP A   1      -1.450  -0.550   0.000  1.00  0.00           O',
        'ATOM      5  CB  ASP A   1       1.250   1.700   0.800  1.00  0.00           C',
        'ATOM      6  CG  ASP A   1       2.500   1.100   0.200  1.00  0.00           C',
        'ATOM      7  OD1 ASP A   1       3.550   1.100   0.850  1.00  0.00           O',
        'ATOM      8  OD2 ASP A   1       2.450   0.600  -0.950  1.00  0.00           O',
        'ATOM      9  N   LYS A   2      11.500   1.100   0.850  1.00  0.00           N',
        'ATOM     10  CA  LYS A   2      10.200   1.700   0.850  1.00  0.00           C',
        'ATOM     11  C   LYS A   2      10.200   3.200   0.850  1.00  0.00           C',
        'ATOM     12  O   LYS A   2      11.200   3.900   0.850  1.00  0.00           O',
        'ATOM     13  CB  LYS A   2       9.050   1.100   1.650  1.00  0.00           C',
        'ATOM     14  CG  LYS A   2       8.600   1.700   0.300  1.00  0.00           C',
        'ATOM     15  CD  LYS A   2       7.700   0.800  -0.550  1.00  0.00           C',
        'ATOM     16  CE  LYS A   2       7.450   1.850   0.550  1.00  0.00           C',
        'ATOM     17  NZ  LYS A   2       6.300   1.100   0.850  1.00  0.00           N',
        'END', '',
    ].join('\n');
    const symPlugin = new PluginContext(DefaultPluginSpec());
    await symPlugin.init();
    t.after(() => symPlugin.dispose());
    const data = await symPlugin.builders.data.rawData({ data: dimericPdb });
    const trajectory = await symPlugin.builders.structure.parseTrajectory(data, 'pdb');
    const model = await symPlugin.builders.structure.createModel(trajectory);
    const assembly = await symPlugin.builders.structure.createStructure(model, { name: 'assembly', params: { id: '1' } });
    assert.equal(assembly.obj.data.unitSymmetryGroups.length, 1);
    assert.equal(assembly.obj.data.unitSymmetryGroups[0].units.length, 2);

    // Select only the first copy's Asp1 (via its symmetry operator name) while partner is 'all'.
    const opName = assembly.obj.data.units[0].conformation.operator.name;
    await applyInteractions(symPlugin, [{
        selection: [{ resid: 1, molscript: `(sel.atom.atom-groups :atom-test (= (atom.op-name) ${opName}))` }],
        partner: 'all',
        kinds: { ionic: {} },
    }], () => true);
    const symCell = [...symPlugin.state.data.cells.values()]
        .find(c => c.transform.transformer === NoncovalentContacts);
    assert.ok(symCell);
    const symStruct = symCell.obj.data;
    assert.equal(symStruct.root, symStruct);
    assert.equal(symStruct.coordinateSystem, assembly.obj.data.coordinateSystem);
    assert.equal(symStruct.units.length, 2);
    assert.equal(symStruct.unitSymmetryGroups.length, 2);
    const { unitsContacts } = InteractionsProvider.get(symStruct).value;
    const activePerUnit = symStruct.units.map(u => {
        const uc = unitsContacts.get(u.id);
        let count = 0;
        for (let i = 0; i < uc.a.length; i++) {
            if (uc.a[i] < uc.b[i] && uc.edgeProps.flag[i] !== InteractionFlag.Filtered) count++;
        }
        return count;
    });
    assert.deepEqual(activePerUnit.sort(), [0, 1]);
});

test('microheterogeneity { resname } selection matches alternate comp_ids without leaking', async t => {
    // PDB with PRO (altLoc A) and SER (altLoc B) occupying the same residue slot A:22.
    const microHetPdb = [
        'ATOM      1  N   ALA A  21       0.000   0.000   0.000  1.00  0.00           N',
        'ATOM      2  CA  ALA A  21       1.450   0.000   0.000  1.00  0.00           C',
        'ATOM      3  C   ALA A  21       2.000   1.350   0.000  1.00  0.00           C',
        'ATOM      4  O   ALA A  21       1.300   2.350   0.000  1.00  0.00           O',
        'ATOM      5  N  APRO A  22       3.350   1.350   0.000  0.50  0.00           N',
        'ATOM      6  CA APRO A  22       4.000   2.700   0.000  0.50  0.00           C',
        'ATOM      7  C  APRO A  22       5.450   2.700   0.000  0.50  0.00           C',
        'ATOM      8  O  APRO A  22       6.100   1.650   0.000  0.50  0.00           O',
        'ATOM      9  CB APRO A  22       3.400   3.600   1.100  0.50  0.00           C',
        'ATOM     10  N  BSER A  22       3.350   1.350   0.050  0.50  0.00           N',
        'ATOM     11  CA BSER A  22       4.000   2.700   0.050  0.50  0.00           C',
        'ATOM     12  C  BSER A  22       5.450   2.700   0.050  0.50  0.00           C',
        'ATOM     13  O  BSER A  22       6.100   1.650   0.050  0.50  0.00           O',
        'ATOM     14  CB BSER A  22       3.400   3.600  -1.100  0.50  0.00           C',
        'ATOM     15  OG BSER A  22       2.000   3.600  -1.100  0.50  0.00           O',
        'ATOM     16  N   GLY A  23       6.000   3.900   0.000  1.00  0.00           N',
        'ATOM     17  CA  GLY A  23       7.450   3.900   0.000  1.00  0.00           C',
        'ATOM     18  C   GLY A  23       8.000   5.250   0.000  1.00  0.00           C',
        'ATOM     19  O   GLY A  23       7.300   6.250   0.000  1.00  0.00           O',
        'END', '',
    ].join('\n');

    const microHetCif = [
        'data_microhet',
        'loop_',
        '_atom_site.group_PDB',
        '_atom_site.id',
        '_atom_site.type_symbol',
        '_atom_site.label_atom_id',
        '_atom_site.label_alt_id',
        '_atom_site.label_comp_id',
        '_atom_site.label_asym_id',
        '_atom_site.label_entity_id',
        '_atom_site.label_seq_id',
        '_atom_site.Cartn_x',
        '_atom_site.Cartn_y',
        '_atom_site.Cartn_z',
        '_atom_site.occupancy',
        '_atom_site.B_iso_or_equiv',
        '_atom_site.auth_seq_id',
        '_atom_site.auth_comp_id',
        '_atom_site.auth_asym_id',
        '_atom_site.auth_atom_id',
        '_atom_site.pdbx_PDB_model_num',
        'ATOM 1  N N  . ALA A 1 1 0.00 0.00 0.00 1.0 0.0 21 ALA A N  1',
        'ATOM 2  C CA . ALA A 1 1 1.45 0.00 0.00 1.0 0.0 21 ALA A CA 1',
        'ATOM 3  N N  A PRO A 1 2 3.35 1.35 0.00 0.5 0.0 22 PRO A N  1',
        'ATOM 4  C CA A PRO A 1 2 4.00 2.70 0.00 0.5 0.0 22 PRO A CA 1',
        'ATOM 5  C CB A PRO A 1 2 3.40 3.60 1.10 0.5 0.0 22 PRO A CB 1',
        'ATOM 6  N N  B SER A 1 2 3.35 1.35 0.05 0.5 0.0 22 SER A N  1',
        'ATOM 7  C CA B SER A 1 2 4.00 2.70 0.05 0.5 0.0 22 SER A CA 1',
        'ATOM 8  C CB B SER A 1 2 3.40 3.60 -1.1 0.5 0.0 22 SER A CB 1',
        'ATOM 9  O OG B SER A 1 2 2.00 3.60 -1.1 0.5 0.0 22 SER A OG 1',
        '',
    ].join('\n');

    const selectedCompIds = (structData, selection) => {
        const sel = Script.getStructureSelection(selectionExpression(selection), structData);
        const sub = StructureSelection.unionStructure(sel);
        const comps = [];
        for (const unit of sub.units) {
            const col = unit.model.atomicHierarchy.atoms.label_comp_id;
            for (let i = 0; i < unit.elements.length; i++) comps.push(col.value(unit.elements[i]));
        }
        return comps;
    };

    for (const [format, text, expectedResCount, proCount, serCount] of [
        ['pdb', microHetPdb, 3, 5, 6],
        ['mmcif', microHetCif, 2, 3, 4],
    ]) {
        const plugin = new PluginContext(DefaultPluginSpec());
        await plugin.init();
        t.after(() => plugin.dispose());
        const data = await plugin.builders.data.rawData({ data: text });
        const traj = await plugin.builders.structure.parseTrajectory(data, format);
        const model = await plugin.builders.structure.createModel(traj);
        const structure = await plugin.builders.structure.createStructure(model);
        const sData = structure.obj.data;
        assert.equal(sData.models[0].atomicHierarchy.residues._rowCount, expectedResCount, `${format} merges microhet residue slot`);

        const serComps = selectedCompIds(sData, [{ resname: 'SER' }]);
        assert.equal(serComps.length, serCount, `${format}: { resname: 'SER' } atom count`);
        assert.ok(serComps.every(c => c === 'SER'), `${format}: only SER atoms match { resname: 'SER' }`);

        const proComps = selectedCompIds(sData, [{ resname: 'PRO' }]);
        assert.equal(proComps.length, proCount, `${format}: { resname: 'PRO' } atom count without SER leak`);
        assert.ok(proComps.every(c => c === 'PRO'), `${format}: no SER atoms leak into { resname: 'PRO' }`);

        const bothComps = selectedCompIds(sData, [{ resname: ['PRO', 'SER'] }]);
        assert.equal(bothComps.length, proCount + serCount, `${format}: union of PRO and SER`);
    }
});

test('RepresentationController survives structure hash changes across Assembly->Model and differing-hierarchy multi-model switches', async t => {
    // 1. Assembly -> Model switch on a dimeric PDB keeps representations alive and re-syncs cleanly.
    const dimericPdb = [
        'REMARK 350 BIOMOLECULE: 1',
        'REMARK 350 APPLY THE FOLLOWING TO CHAINS: A',
        'REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000',
        'REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000',
        'REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000',
        'REMARK 350   BIOMT1   2  1.000000  0.000000  0.000000        0.00000',
        'REMARK 350   BIOMT2   2  0.000000  1.000000  0.000000        0.00000',
        'REMARK 350   BIOMT3   2  0.000000  0.000000  1.000000       10.00000',
        'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N',
        'ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C',
        'ATOM      3  C   ALA A   1       2.000   1.350   0.000  1.00  0.00           C',
        'ATOM      4  O   ALA A   1       1.300   2.350   0.000  1.00  0.00           O',
        'ATOM      5  N   GLY A   2       3.350   1.350   0.000  1.00  0.00           N',
        'ATOM      6  CA  GLY A   2       4.000   2.700   0.000  1.00  0.00           C',
        'ATOM      7  C   GLY A   2       5.450   2.700   0.000  1.00  0.00           C',
        'ATOM      8  O   GLY A   2       6.100   1.650   0.000  1.00  0.00           O',
        'END', '',
    ].join('\n');

    const asmPlugin = new PluginContext(DefaultPluginSpec());
    await asmPlugin.init();
    t.after(() => asmPlugin.dispose());
    const asmData = await asmPlugin.builders.data.rawData({ data: dimericPdb });
    const asmTraj = await asmPlugin.builders.structure.parseTrajectory(asmData, 'pdb');
    const asmModel = await asmPlugin.builders.structure.createModel(asmTraj);
    const asmStruct = await asmPlugin.builders.structure.createStructure(asmModel, { name: 'assembly', params: { id: '1' } });
    const asmController = new RepresentationController(asmPlugin);

    const asmItems = [spec({ selection: [{ resid: 1 }], type: 'ball-and-stick' })];
    await asmController.sync({ keep_defaults: false, items: asmItems });
    assert.equal(visuals(asmPlugin).length, 1);
    assert.equal(visuals(asmPlugin)[0].obj.data.sourceData.elementCount, 8, 'assembly selects both copies of ALA 1');
    const hashBefore = asmStruct.cell.obj.data.hashCode;

    // Switch StructureFromModel in place from Assembly -> Model (changes structure hashCode).
    await asmPlugin.build().to(asmStruct).update({ type: { name: 'model', params: {} } }).commit();
    const hashAfter = asmStruct.cell.obj.data.hashCode;
    assert.notEqual(hashAfter, hashBefore, 'Assembly -> Model must change structure hashCode');
    assert.equal(visuals(asmPlugin).length, 1, 'representation must not vanish after Assembly -> Model');
    assert.notEqual(visuals(asmPlugin)[0].obj, StateObject.Null);
    assert.equal(visuals(asmPlugin)[0].obj.data.sourceData.elementCount, 4, 'model selects 1 copy of ALA 1');

    // Re-syncing the same spec (and then an updated spec) works cleanly without wedging.
    await asmController.sync({ keep_defaults: false, items: asmItems });
    assert.equal(visuals(asmPlugin).length, 1);
    assert.equal(visuals(asmPlugin)[0].obj.data.sourceData.elementCount, 4);
    await asmController.sync({ keep_defaults: false, items: [spec({ selection: [{ resid: 2 }], type: 'spacefill' })] });
    assert.equal(visuals(asmPlugin).length, 1);
    assert.equal(visuals(asmPlugin)[0].params.values.type.name, 'spacefill');
    assert.equal(visuals(asmPlugin)[0].obj.data.sourceData.elementCount, 4);

    // 2. Differing-hierarchy multi-model PDB preserves existing visuals and re-syncs cleanly on model switch.
    const multiModelPdb = [
        'MODEL        1',
        'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N',
        'ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C',
        'ATOM      3  C   ALA A   1       2.000   1.350   0.000  1.00  0.00           C',
        'ATOM      4  O   ALA A   1       1.300   2.350   0.000  1.00  0.00           O',
        'ENDMDL',
        'MODEL        2',
        'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N',
        'ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C',
        'ATOM      3  C   ALA A   1       2.000   1.350   0.000  1.00  0.00           C',
        'ATOM      4  O   ALA A   1       1.300   2.350   0.000  1.00  0.00           O',
        'ATOM      5  N   VAL A   2       3.350   1.350   0.000  1.00  0.00           N',
        'ATOM      6  CA  VAL A   2       4.000   2.700   0.000  1.00  0.00           C',
        'ATOM      7  C   VAL A   2       5.450   2.700   0.000  1.00  0.00           C',
        'ATOM      8  O   VAL A   2       6.100   1.650   0.000  1.00  0.00           O',
        'ATOM      9  CB  VAL A   2       3.400   3.600   1.100  1.00  0.00           C',
        'ENDMDL',
        'END', '',
    ].join('\n');

    const mmPlugin = new PluginContext(DefaultPluginSpec());
    await mmPlugin.init();
    t.after(() => mmPlugin.dispose());
    const mmData = await mmPlugin.builders.data.rawData({ data: multiModelPdb });
    const mmTraj = await mmPlugin.builders.structure.parseTrajectory(mmData, 'pdb');
    const mmModel = await mmPlugin.builders.structure.createModel(mmTraj, { modelIndex: 0 });
    await mmPlugin.builders.structure.createStructure(mmModel);
    const mmController = new RepresentationController(mmPlugin);

    const mmItems = [
        spec({ selection: [{ resname: 'ALA' }], type: 'ball-and-stick' }),
        spec({ selection: [{ resname: 'VAL' }], type: 'spacefill' }),
    ];
    await mmController.sync({ keep_defaults: false, items: mmItems });
    assert.equal(visuals(mmPlugin).length, 1, 'Model 1 matches ALA only');

    // Switch to Model 2 (different atom count / hierarchy -> new Structure hashCode).
    await mmPlugin.build().to(mmModel).update({ modelIndex: 1 }).commit();
    assert.equal(visuals(mmPlugin).length, 1, 'existing ALA visual survives differing-hierarchy model switch');
    assert.notEqual(visuals(mmPlugin)[0].obj, StateObject.Null);

    await mmController.sync({ keep_defaults: false, items: mmItems });
    assert.equal(visuals(mmPlugin).length, 2, 're-sync cleanly activates VAL visual on Model 2');
    assert.deepEqual(
        visuals(mmPlugin).map(cell => cell.obj.data.sourceData.elementCount).sort((a, b) => a - b),
        [4, 5],
    );
});

test('label measurement sanitizes XSS customText when visualParams.tooltip is empty or whitespace', async t => {
    const { plugin } = await fixture(t);
    const xssPayload = '<img src=x onerror=alert(1)>';
    const escapedPayload = '&lt;img src=x onerror=alert(1)&gt;';

    const findLabelCell = () => [...plugin.state.data.cells.values()]
        .find(cell => cell.transform.transformer.id.includes('structure-selections-label-3d'));

    for (const tooltip of ['', '   ', '\t\n ']) {
        await clearMeasurements(plugin);
        await addMeasurement(plugin, {
            type: 'label',
            selections: [[{ atom_index: 0 }]],
            params: {
                visualParams: { customText: xssPayload, tooltip, visuals: [] },
            },
        });
        const labelCell = findLabelCell();
        assert.ok(labelCell, `label cell created for tooltip=${JSON.stringify(tooltip)}`);
        assert.equal(labelCell.status, 'ok');
        assert.equal(labelCell.params.values.customText, xssPayload);
        assert.equal(
            labelCell.params.values.tooltip,
            escapedPayload,
            `tooltip=${JSON.stringify(tooltip)} must not overwrite escaped fallback tooltip`,
        );
    }
});

test('coordinate trajectory on PDB with BIOMT assemblies uses expression component and survives Assembly<->Model switch', async t => {
    const dimericPdb = [
        'REMARK 350 BIOMOLECULE: 1',
        'REMARK 350 APPLY THE FOLLOWING TO CHAINS: A',
        'REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000',
        'REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000',
        'REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000',
        'REMARK 350   BIOMT1   2  1.000000  0.000000  0.000000        0.00000',
        'REMARK 350   BIOMT2   2  0.000000  1.000000  0.000000        0.00000',
        'REMARK 350   BIOMT3   2  0.000000  0.000000  1.000000       10.00000',
        'ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N',
        'ATOM      2  CA  ALA A   1       1.450   0.000   0.000  1.00  0.00           C',
        'ATOM      3  C   ALA A   1       2.000   1.350   0.000  1.00  0.00           C',
        'ATOM      4  O   ALA A   1       1.300   2.350   0.000  1.00  0.00           O',
        'ATOM      5  N   GLY A   2       3.350   1.350   0.000  1.00  0.00           N',
        'ATOM      6  CA  GLY A   2       4.000   2.700   0.000  1.00  0.00           C',
        'ATOM      7  C   GLY A   2       5.450   2.700   0.000  1.00  0.00           C',
        'ATOM      8  O   GLY A   2       6.100   1.650   0.000  1.00  0.00           O',
        'END', '',
    ].join('\n');

    const coords2Frames = new Float32Array([
        // Frame 0 (planar X, Y, Z for 8 atoms)
        0, 1.45, 2.0, 1.3, 3.35, 4.0, 5.45, 6.1,
        0, 0, 1.35, 2.35, 1.35, 2.7, 2.7, 1.65,
        0, 0, 0, 0, 0, 0, 0, 0,
        // Frame 1 (shifted by +1 in X)
        1, 2.45, 3.0, 2.3, 4.35, 5.0, 6.45, 7.1,
        0, 0, 1.35, 2.35, 1.35, 2.7, 2.7, 1.65,
        0, 0, 0, 0, 0, 0, 0, 0,
    ]);

    const plugin = new PluginContext(DefaultPluginSpec());
    await plugin.init();
    t.after(() => plugin.dispose());

    const coordSource = {
        kind: 'coordinates',
        model: { data: new TextEncoder().encode(dimericPdb), format: 'pdb', binary: false },
        frame_count: 2,
        atom_count: 8,
        frames_data: new Uint8Array(coords2Frames.buffer),
        frames_url: null,
    };
    const backend = new CoordinateBackend({
        plugin,
        source: coordSource,
        onReady() {},
        onError(err) { throw err; },
    });
    t.after(() => backend.dispose());
    const loaded = await loadTrajectoryStructure(
        plugin,
        { kind: 'data', data: dimericPdb, format: 'pdb', binary: false },
        () => 0,
        backend,
        { skipDefaultPreset: true },
    );
    assert.ok(loaded, 'BIOMT PDB coordinate trajectory loaded');

    const controller = new RepresentationController(plugin);
    await controller.sync({
        keep_defaults: false,
        items: [spec({ selection: [{ resid: 1 }], type: 'ball-and-stick' })],
    });
    const compCells = [...plugin.state.data.cells.values()].filter(
        c => c.transform.transformer === StateTransforms.Model.StructureComponent,
    );
    assert.equal(compCells.length, 1);
    assert.equal(
        compCells[0].transform.params.type.name,
        'expression',
        'BIOMT coordinate trajectory must use expression component instead of hash-pinned bundle',
    );
    assert.equal(visuals(plugin).length, 1);
    assert.equal(visuals(plugin)[0].obj.data.sourceData.elementCount, 8, 'assembly selects both copies of ALA 1');

    // Switch StructureFromModel in place from Assembly -> Model -> Assembly.
    const structCell = [...plugin.state.data.cells.values()].find(
        c => c.transform.transformer === StateTransforms.Model.StructureFromModel,
    );
    assert.ok(structCell);
    await plugin.build().to(structCell.transform.ref).update({ type: { name: 'model', params: {} } }).commit();
    assert.equal(visuals(plugin).length, 1, 'representation survives Assembly -> Model switch');
    assert.notEqual(visuals(plugin)[0].obj, StateObject.Null);
    assert.equal(visuals(plugin)[0].obj.data.sourceData.elementCount, 4, 'model selects single copy of ALA 1');

    await plugin.build().to(structCell.transform.ref).update({ type: { name: 'assembly', params: { id: '1' } } }).commit();
    assert.equal(visuals(plugin).length, 1, 'representation survives Model -> Assembly switch');
    assert.equal(visuals(plugin)[0].obj.data.sourceData.elementCount, 8, 'assembly restores both copies of ALA 1');

    // Pure MD coordinate trajectory without BIOMT assemblies still keeps the fast bundle path.
    const mdPlugin = new PluginContext(DefaultPluginSpec());
    await mdPlugin.init();
    t.after(() => mdPlugin.dispose());
    const mdCoords = new Float32Array([
        0, 1.45, 2.0, 3.35, 4.0, 5.45,
        0, 0, 1.35, 1.35, 2.7, 2.7,
        0, 0, 0, 0, 0, 0,
    ]);
    const mdSource = {
        kind: 'coordinates',
        model: { data: new TextEncoder().encode(pdb), format: 'pdb', binary: false },
        frame_count: 1,
        atom_count: 6,
        frames_data: new Uint8Array(mdCoords.buffer),
        frames_url: null,
    };
    const mdBackend = new CoordinateBackend({
        plugin: mdPlugin,
        source: mdSource,
        onReady() {},
        onError(err) { throw err; },
    });
    t.after(() => mdBackend.dispose());
    await loadTrajectoryStructure(
        mdPlugin,
        { kind: 'data', data: pdb, format: 'pdb', binary: false },
        () => 0,
        mdBackend,
        { skipDefaultPreset: true },
    );
    const mdController = new RepresentationController(mdPlugin);
    await mdController.sync({
        keep_defaults: false,
        items: [spec({ selection: [{ resid: 1 }], type: 'ball-and-stick' })],
    });
    const mdCompCells = [...mdPlugin.state.data.cells.values()].filter(
        c => c.transform.transformer === StateTransforms.Model.StructureComponent,
    );
    assert.equal(mdCompCells.length, 1);
    assert.equal(
        mdCompCells[0].transform.params.type.name,
        'bundle',
        'non-BIOMT coordinate trajectory preserves fast bundle path',
    );
});
