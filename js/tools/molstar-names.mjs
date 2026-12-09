// Write the names Python copies from Mol* to src/anymol/_molstar_names.json, or
// to --outdir=DIR: its color names, for color checks, its interaction criteria, and
// the representations, themes and measurements of its default plugin with their
// option names, for option checks. Run after updating Mol*: node js/tools/molstar-names.mjs
import { writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { build } from 'esbuild';

const root = fileURLToPath(new URL('../..', import.meta.url));
const require = createRequire(import.meta.url);

// Compile widget or Mol* modules for Node scripts and offline tests without a browser.
export async function compileMolstar(contents, { resolveDir = join(root, 'js'), loader = 'ts' } = {}) {
    const bundle = await build({
        stdin: { contents, loader, resolveDir },
        bundle: true, format: 'cjs', platform: 'node', write: false,
        define: { 'process.env.NODE_ENV': '"production"' },
    });
    const module = { exports: {} };
    new Function('require', 'module', 'exports', bundle.outputFiles[0].text)(
        require, module, module.exports);
    return module.exports;
}

// Of the DOM, Mol*'s headless plugin layout needs only this stub.
export function installDomStub() {
    globalThis.document ??= Object.assign(new EventTarget(), { createElement: () => ({ setAttribute() {} }) });
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    const outdir = process.argv.find(arg => arg.startsWith('--outdir='))?.slice(9)
        ?? join(root, 'src/anymol');

    const lists = await compileMolstar(`
        export { ColorNames } from 'molstar/lib/mol-util/color/names';
        export { InteractionsParams } from 'molstar/lib/mol-model-props/computed/interactions/interactions';
        export { ParamDefinition } from 'molstar/lib/mol-util/param-definition';
        export { PluginContext } from 'molstar/lib/mol-plugin/context';
        export { DefaultPluginSpec } from 'molstar/lib/mol-plugin/spec';
        export { StateTransforms } from 'molstar/lib/mol-plugin-state/transforms';
    `, { resolveDir: root });

    // The widget's plugin spec adds only UI to this one, so both register the same
    // representations and themes.
    installDomStub();
    const plugin = new lists.PluginContext(lists.DefaultPluginSpec());
    await plugin.init();
    const { registry, themes } = plugin.representation.structure;

    const sorted = values => [...values].sort();
    const formatNames = category => sorted(
        plugin.dataFormats.list.filter(({ provider }) => provider.category === category).map(({ name }) => name),
    );
    const optionNames = providers => Object.fromEntries(sorted(providers.list.map(({ name }) => name)).map(name => [
        name, sorted(Object.keys(providers.get(name).defaultValues)),
    ]));
    const names = {
        source: `Mol* ${require('molstar/package.json').version}, MIT license; `
            + 'regenerate with node js/tools/molstar-names.mjs',
        // Parser formats by role; "bcif" selects binary mmCIF.
        formats: {
            structure: sorted(['bcif', ...formatNames('Trajectory')]),
            topology: formatNames('Topology'),
            coordinates: formatNames('Coordinates'),
        },
        // CSS color names plus a few X11 ones, as #RRGGBB.
        colors: Object.fromEntries(sorted(Object.keys(lists.ColorNames)).map(name => [
            name, `#${lists.ColorNames[name].toString(16).toUpperCase().padStart(6, '0')}`,
        ])),
        // Each contact kind's criteria and their defaults.
        interaction_criteria: Object.fromEntries(Object.entries(lists.InteractionsParams.providers.params).map(
            ([kind, param]) => [kind, lists.ParamDefinition.getDefaultValues(param.map('on').params)])),
        // Each representation type's options and the themes it uses when none is given.
        representations: Object.fromEntries(sorted(registry.list.map(({ name }) => name)).map(name => {
            const provider = registry.get(name);
            return [name, {
                color_theme: provider.defaultColorTheme.name,
                size_theme: provider.defaultSizeTheme.name,
                params: sorted(Object.keys(provider.defaultValues)),
            }];
        })),
        color_themes: optionNames(themes.colorThemeRegistry),
        size_themes: optionNames(themes.sizeThemeRegistry),
        // The options of each measurement's visual, into which its params groups are merged.
        measurements: Object.fromEntries(
            ['label', 'distance', 'angle', 'dihedral', 'orientation', 'plane'].map(kind => {
                const transform = lists.StateTransforms.Representation[
                    `StructureSelections${kind[0].toUpperCase()}${kind.slice(1)}3D`];
                return [kind, sorted(Object.keys(transform.definition.params(undefined, plugin)))];
            })),
    };
    plugin.dispose();
    await writeFile(join(outdir, '_molstar_names.json'), `${JSON.stringify(names, null, 1)}\n`);
}
