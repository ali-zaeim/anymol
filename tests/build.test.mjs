import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import * as esbuild from 'esbuild';
import React from 'react';
import {
    deduplicateMolstarThemeCss,
    lightweightMarkdownPlugin,
    minifyGlsl,
} from '../js/tools/esbuild-plugins.mjs';

const execFileAsync = promisify(execFile);
const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');

test('generated assets, notices, versions, and VS Code bundles match their sources', async () => {
    const outdir = await mkdtemp(join(tmpdir(), 'anymol-build-'));
    try {
        const cwd = new URL('..', import.meta.url);
        await promisify(execFile)('npm', ['run', 'build', '--', `--outdir=${outdir}`], { cwd });
        await promisify(execFile)(
            process.execPath, ['js/tools/molstar-names.mjs', `--outdir=${outdir}`], { cwd },
        );
        await promisify(execFile)(
            process.execPath, ['js/tools/third-party-notices.mjs', `--outdir=${outdir}`], { cwd },
        );
        for (const [name, command] of [
            ['static/molstar.js', 'npm run build'],
            ['static/molstar.css', 'npm run build'],
            ['_molstar_names.json', 'node js/tools/molstar-names.mjs'],
        ]) {
            const [generated, built] = await Promise.all([
                readFile(join(outdir, name.replace('static/', ''))),
                readFile(new URL(`../src/anymol/${name}`, import.meta.url)),
            ]);
            assert.ok(generated.equals(built), `${name} is stale; run ${command}.`);
        }

        const [generatedNotices, committedNotices] = await Promise.all([
            readFile(join(outdir, 'THIRD_PARTY_NOTICES.md'), 'utf8'),
            readFile(new URL('../THIRD_PARTY_NOTICES.md', import.meta.url), 'utf8'),
        ]);
        assert.equal(
            generatedNotices,
            committedNotices,
            'THIRD_PARTY_NOTICES.md is stale; run node js/tools/third-party-notices.mjs.',
        );
        assert.match(committedNotices, /`rxjs@\d+\.\d+\.\d+` \(Apache-2\.0\)/);
        assert.match(committedNotices, /`molstar@\d+\.\d+\.\d+` \(MIT\)/);

        const [pyInit, rootPkgRaw, vscodePkgRaw] = await Promise.all([
            readFile(new URL('../src/anymol/__init__.py', import.meta.url), 'utf8'),
            readFile(new URL('../package.json', import.meta.url), 'utf8'),
            readFile(new URL('../vscode/package.json', import.meta.url), 'utf8'),
        ]);
        const pyBase = /__version__\s*=\s*"(\d+\.\d+\.\d+)/.exec(pyInit)?.[1];
        const rootPkg = JSON.parse(rootPkgRaw);
        const vscodePkg = JSON.parse(vscodePkgRaw);
        const npmBase = /^(\d+\.\d+\.\d+)/.exec(rootPkg.version)?.[1];
        assert.ok(pyBase, 'Missing __version__ in src/anymol/__init__.py');
        assert.match(vscodePkg.version, /^\d+\.\d+\.\d+$/, 'vscode/package.json version must be strict X.Y.Z for vsce');
        assert.equal(npmBase, pyBase, 'package.json base version must match src/anymol/__init__.py');
        assert.equal(vscodePkg.version, pyBase, 'vscode/package.json version must match src/anymol/__init__.py');

        assert.equal(vscodePkg.capabilities?.untrustedWorkspaces?.supported, 'limited');
        for (const key of ['anymol.pythonPath', 'anymol.gmxPath']) {
            assert.ok(vscodePkg.capabilities.untrustedWorkspaces.restrictedConfigurations.includes(key));
            assert.equal(vscodePkg.contributes.configuration.properties[key].scope, 'machine');
        }

        const vscodeOut = join(outdir, 'vscode');
        await promisify(execFile)(
            process.execPath, ['vscode/build.mjs', `--outdir=${vscodeOut}`], { cwd },
        );
        const distPkg = JSON.parse(await readFile(join(vscodeOut, 'package.json'), 'utf8'));
        assert.equal(distPkg.type, 'commonjs');
        for (const asset of [
            'extension.js',
            'streamer-worker.js',
            'webview.js',
            'webview.css',
            'molstar.css',
        ]) {
            const bytes = await readFile(join(vscodeOut, asset));
            assert.ok(bytes.byteLength > 0, `vscode/${asset} must not be empty.`);
        }
        assert.equal(existsSync(join(vscodeOut, 'molstar-light.css')), false, 'stale molstar-light.css must not exist');
        assert.equal(existsSync(join(vscodeOut, 'molstar-dark.css')), false, 'stale molstar-dark.css must not exist');
    } finally {
        await rm(outdir, { recursive: true, force: true });
    }
});

async function loadLightweightMarkdown() {
    const built = await esbuild.build({
        stdin: {
            contents: `
                export { default as ReactMarkdown } from 'react-markdown';
                export { default as remarkGfm } from 'remark-gfm';
            `,
            resolveDir: repoRoot,
            loader: 'js',
        },
        bundle: true,
        write: false,
        format: 'cjs',
        platform: 'node',
        external: ['react'],
        plugins: [lightweightMarkdownPlugin()],
    });
    const mod = { exports: {} };
    const req = createRequire(import.meta.url);
    new Function('exports', 'require', 'module', built.outputFiles[0].text)(mod.exports, req, mod);
    return mod.exports;
}

test('lightweightMarkdownPlugin: unique sibling keys, linear-time ReDoS resistance, and safe Mol* markdown rendering', async () => {
    const { ReactMarkdown, remarkGfm } = await loadLightweightMarkdown();
    assert.equal(typeof ReactMarkdown, 'function');
    assert.equal(typeof remarkGfm, 'function');
    assert.equal(remarkGfm(), undefined);

    const CustomA = function CustomA(props) { return props; };
    const CustomImg = function CustomImg(props) { return props; };

    const getChildren = (md, components) => {
        const el = ReactMarkdown({ children: md, components });
        assert.ok(React.isValidElement(el), 'expected React element root');
        assert.equal(el.type, React.Fragment);
        return Array.isArray(el.props.children) ? el.props.children : [el.props.children];
    };

    // 1. Unique React sibling keys across multiline markdown (including <br> and inline elements).
    const multiNodes = getChildren(
        [
            'Line 1 `c1` **b1** [link1](https://example.com/1)',
            'Line 2 `c2` **b2** [link2](https://example.com/2)',
            'Line 3 ![alt](https://example.com/pic.png) `c3`',
        ].join('\n'),
        { img: CustomImg },
    );
    const elementChildren = multiNodes.filter(n => React.isValidElement(n));
    assert.ok(elementChildren.length >= 10, `expected >= 10 React element children, got ${elementChildren.length}`);
    const keys = elementChildren.map(el => el.key);
    for (const key of keys) {
        assert.equal(typeof key, 'string');
        assert.ok(key.length > 0);
    }
    assert.equal(new Set(keys).size, keys.length, `duplicate React sibling keys detected: ${keys.join(', ')}`);

    // 2. Linear-time ReDoS resistance on 50,000 unbalanced '[' and '[a](' inputs.
    for (const [label, payload] of [
        ['50k unbalanced [', '['.repeat(50_000)],
        ['50k unbalanced [a](', '[a]('.repeat(50_000)],
        ['50k unclosed url', '[a](' + 'a'.repeat(50_000)],
    ]) {
        const t0 = performance.now();
        const nodes = getChildren(payload);
        const elapsedMs = performance.now() - t0;
        assert.ok(elapsedMs < 200, `${label} took ${elapsedMs.toFixed(1)}ms (expected < 200ms)`);
        assert.equal(nodes.filter(n => React.isValidElement(n)).length, 0);
        assert.equal(nodes.join(''), payload);
    }

    // 3. !command links supported when components.a is provided, blocked otherwise.
    const cmdWithCustom = getChildren('Click [Select ligand](!select-ligand) now', { a: CustomA });
    const cmdLink = cmdWithCustom.find(n => React.isValidElement(n) && n.type === CustomA);
    assert.ok(cmdLink, 'expected CustomA element for !command link');
    assert.equal(cmdLink.props.href, '!select-ligand');
    assert.equal(cmdLink.props.children, 'Select ligand');

    const cmdWithoutCustom = getChildren('Click [Select ligand](!select-ligand) now');
    assert.equal(cmdWithoutCustom.filter(n => React.isValidElement(n)).length, 0);
    assert.equal(cmdWithoutCustom.join(''), 'Click [Select ligand](!select-ligand) now');

    const emptyBang = getChildren('[bad](!)', { a: CustomA });
    assert.equal(emptyBang.filter(n => React.isValidElement(n)).length, 0);

    // 4. ![alt](src) images via components.img, never mangled into !<a ...>.
    const imgWithCustom = getChildren(
        'Fig ![Molecule](https://example.com/mol.png) and ![Snap](!snapshot-1)',
        { a: CustomA, img: CustomImg },
    );
    const imgEls = imgWithCustom.filter(n => React.isValidElement(n) && n.type === CustomImg);
    const strayLinks = imgWithCustom.filter(n => React.isValidElement(n) && (n.type === 'a' || n.type === CustomA));
    assert.equal(strayLinks.length, 0, 'images must never be mangled into links');
    assert.equal(imgEls.length, 2);
    assert.deepEqual(
        imgEls.map(e => ({ alt: e.props.alt, src: e.props.src })),
        [
            { alt: 'Molecule', src: 'https://example.com/mol.png' },
            { alt: 'Snap', src: '!snapshot-1' },
        ],
    );

    const imgWithoutImgComponent = getChildren('See ![Molecule](https://example.com/mol.png)', { a: CustomA });
    assert.equal(imgWithoutImgComponent.filter(n => React.isValidElement(n)).length, 0);
    assert.equal(imgWithoutImgComponent.join(''), 'See Molecule');

    const emptyAltImg = getChildren('A![](https://example.com/mol.png)B', { a: CustomA });
    assert.equal(emptyAltImg.filter(n => React.isValidElement(n)).length, 0);
    assert.equal(emptyAltImg.join(''), 'AB');

    // 5. Balanced single-level parentheses in URLs.
    const wikiUrl = 'https://en.wikipedia.org/wiki/Protein_(nutrient)';
    const wikiNodes = getChildren(`[Protein](${wikiUrl})`);
    assert.equal(wikiNodes.length, 1);
    assert.ok(React.isValidElement(wikiNodes[0]));
    assert.equal(wikiNodes[0].type, 'a');
    assert.equal(wikiNodes[0].props.href, wikiUrl);
    assert.equal(wikiNodes[0].props.target, '_blank');
    assert.equal(wikiNodes[0].props.rel, 'noopener noreferrer');
    assert.equal(wikiNodes[0].props.children, 'Protein');

    // 6. Blocks dangerous schemes (javascript:, data:, vbscript:) and protocol-relative // URLs.
    const dangerousUrls = [
        'javascript:alert(1)',
        'JaVaScRiPt:alert(1)',
        'data:text/html,<script>alert(1)</script>',
        'vbscript:msgbox(1)',
        '//evil.example/phish',
    ];
    for (const badUrl of dangerousUrls) {
        const linkDefault = getChildren(`[click](${badUrl})`);
        assert.equal(
            linkDefault.filter(n => React.isValidElement(n)).length,
            0,
            `default link must block ${badUrl}`,
        );
        const linkCustom = getChildren(`[click](${badUrl})`, { a: CustomA });
        assert.equal(
            linkCustom.filter(n => React.isValidElement(n)).length,
            0,
            `custom link must block ${badUrl}`,
        );
        const imgCustom = getChildren(`![pic](${badUrl})`, { a: CustomA, img: CustomImg });
        assert.equal(
            imgCustom.filter(n => React.isValidElement(n)).length,
            0,
            `custom img must block ${badUrl}`,
        );
    }
});

test('GLSL minifier preserves backslash-continued #define directive mode and spacing across comment lines', () => {
    const input = [
        '#define SCALE_ADD(x, y) \\',
        '    // comment line inside macro continuation',
        '    /* block comment line inside macro continuation */',
        '    ((x) + (y) * 2.0)',
        'float z = a + b * c;',
    ].join('\n');

    const minified = minifyGlsl(input);
    const outLines = minified.split('\n');
    assert.deepEqual(outLines, [
        '#define SCALE_ADD(x, y) \\',
        '((x) + (y) * 2.0)',
        'float z=a+b*c;',
    ]);
});

test('build CLI supports --watch=false and space-separated --outdir, and VS Code webview preserves MolScript transpilers', async () => {
    const [pluginsSrc, vscodeBuildSrc] = await Promise.all([
        readFile(resolve(repoRoot, 'js/tools/esbuild-plugins.mjs'), 'utf8'),
        readFile(resolve(repoRoot, 'vscode/build.mjs'), 'utf8'),
    ]);
    assert.doesNotMatch(pluginsSrc, /mol-script[/\\]transpilers/, 'esbuild-plugins.mjs must not stub mol-script/transpilers');
    assert.doesNotMatch(vscodeBuildSrc, /mol-script[/\\]transpilers/, 'vscode/build.mjs must not stub mol-script/transpilers');

    const outdir = await mkdtemp(join(tmpdir(), 'anymol-cli-build-'));
    try {
        const jsOut = join(outdir, 'js-out');
        const vscodeOut = join(outdir, 'vscode-out');

        await execFileAsync(
            process.execPath,
            ['js/tools/build.mjs', '--watch=false', '--outdir', jsOut],
            { cwd: repoRoot, timeout: 60_000 },
        );
        for (const asset of ['molstar.js', 'molstar.css']) {
            const bytes = await readFile(join(jsOut, asset));
            assert.ok(bytes.byteLength > 0, `js/tools/build.mjs --outdir ${asset} must not be empty`);
        }

        await mkdir(vscodeOut, { recursive: true });
        await Promise.all([
            writeFile(join(vscodeOut, 'molstar-light.css'), '/* stale */'),
            writeFile(join(vscodeOut, 'molstar-dark.css'), '/* stale */'),
        ]);
        await execFileAsync(
            process.execPath,
            ['vscode/build.mjs', '--watch=false', '--outdir', vscodeOut],
            { cwd: repoRoot, timeout: 60_000 },
        );
        const distPkg = JSON.parse(await readFile(join(vscodeOut, 'package.json'), 'utf8'));
        assert.equal(distPkg.type, 'commonjs');
        for (const asset of [
            'extension.js',
            'streamer-worker.js',
            'webview.js',
            'webview.css',
            'molstar.css',
        ]) {
            const bytes = await readFile(join(vscodeOut, asset));
            assert.ok(bytes.byteLength > 0, `vscode/build.mjs --outdir ${asset} must not be empty`);
        }
        assert.equal(existsSync(join(vscodeOut, 'molstar-light.css')), false, 'stale molstar-light.css must be removed');
        assert.equal(existsSync(join(vscodeOut, 'molstar-dark.css')), false, 'stale molstar-dark.css must be removed');

        // Verify MolScript pymol/vmd/jmol transpiler parsers are bundled in webview.js (not stubbed out).
        const webviewJs = await readFile(join(vscodeOut, 'webview.js'), 'utf8');
        assert.ok(webviewJs.includes('pymol') && webviewJs.includes('not supported, value'), 'webview.js missing PyMOL transpiler');
        assert.ok(webviewJs.includes('vmd') && webviewJs.includes('multiplication, division'), 'webview.js missing VMD transpiler');
        assert.ok(webviewJs.includes('jmol') && webviewJs.includes('LIKE|>=|<='), 'webview.js missing Jmol transpiler');

        // Unsupported --watch values fail loudly rather than silently toggling watch mode.
        for (const script of ['js/tools/build.mjs', 'vscode/build.mjs']) {
            await assert.rejects(
                () => execFileAsync(process.execPath, [script, '--watch=invalid', '--outdir', join(outdir, 'bad')], {
                    cwd: repoRoot,
                    timeout: 15_000,
                }),
                err => /Unsupported --watch value/.test(err.stderr || err.message),
            );
        }
    } finally {
        await rm(outdir, { recursive: true, force: true });
    }
});

function parseCustomPropertyBlock(css, selectorPattern, label) {
    const match = selectorPattern.exec(css);
    assert.ok(match, `Missing ${label} custom property block in deduplicated CSS`);
    const vars = new Map();
    for (const line of match[1].split('\n')) {
        const trimmed = line.trim();
        if (!trimmed) continue;
        const colon = trimmed.indexOf(':');
        assert.ok(colon > 0, `Malformed custom property line in ${label}: ${trimmed}`);
        const name = trimmed.slice(0, colon).trim();
        const value = trimmed.slice(colon + 1).trim().replace(/;$/, '').trim();
        assert.doesNotMatch(value, /!important/i, `${label} custom property ${name} must not embed !important`);
        vars.set(name, value);
    }
    return { vars, fullMatch: match[0] };
}

test('deduplicateMolstarThemeCss losslessly reproduces light.css and dark.css and rejects mismatches', async () => {
    const req = createRequire(import.meta.url);
    const [lightCss, darkCss] = await Promise.all([
        readFile(req.resolve('molstar/build/viewer/theme/light.css'), 'utf8'),
        readFile(req.resolve('molstar/build/viewer/theme/dark.css'), 'utf8'),
    ]);

    const deduped = await deduplicateMolstarThemeCss(lightCss, darkCss);
    assert.match(
        deduped,
        /\/\*!\s*normalize\.css\b/,
        'deduplicated Mol* CSS must preserve normalize.css legal banner',
    );
    assert.match(
        deduped,
        /var\(--m\d+\)\s*!important/,
        'deduplicated Mol* CSS must keep !important on declarations referencing custom properties',
    );

    const [expandedNorm, expectedLight, expectedDark] = await Promise.all([
        esbuild.transform(deduped, { loader: 'css', minify: false, legalComments: 'none' }),
        esbuild.transform(lightCss, { loader: 'css', minify: false, legalComments: 'none' }),
        esbuild.transform(darkCss, { loader: 'css', minify: false, legalComments: 'none' }),
    ]);

    const rootBlock = parseCustomPropertyBlock(
        expandedNorm.code,
        /^:root \{\n([\s\S]*?)\n\}\n/,
        ':root',
    );
    const afterRoot = expandedNorm.code.slice(rootBlock.fullMatch.length);
    const darkBlock = parseCustomPropertyBlock(
        afterRoot,
        /^body\.vscode-dark:not\(\.vscode-high-contrast-light\),\nbody\.vscode-high-contrast:not\(\.vscode-high-contrast-light\) \{\n([\s\S]*?)\n\}\n/,
        'dark theme',
    );
    const ruleBody = afterRoot.slice(darkBlock.fullMatch.length);

    assert.ok(rootBlock.vars.size > 0, 'expected non-empty theme custom properties');
    assert.deepEqual([...rootBlock.vars.keys()], [...darkBlock.vars.keys()]);
    for (const [name, lv] of rootBlock.vars) {
        const dv = darkBlock.vars.get(name);
        for (const val of [lv, dv]) {
            assert.doesNotMatch(
                val,
                /\b(?:tint|shade|var)\s*\(/i,
                `Custom property ${name} must not hoist unsafe value: ${val}`,
            );
            assert.doesNotMatch(
                val,
                /^(?:inherit|initial|unset|revert|revert-layer)$/i,
                `Custom property ${name} must not hoist CSS-wide keyword: ${val}`,
            );
        }
    }

    // Separate direct dark override rules (emitted for non-custom-property-safe values like Mol*'s
    // uncompiled SCSS `tint(...)`) and verify both light and dark stylesheets reconstruct 100%.
    const darkOverrideRe =
        /body\.vscode-dark:not\(\.vscode-high-contrast-light\) ([^\n,]+),\nbody\.vscode-high-contrast:not\(\.vscode-high-contrast-light\) \1 \{\n([\s\S]*?)\n\}\n/g;
    const darkOverrides = [];
    const lightBaseBody = ruleBody.replace(darkOverrideRe, (_full, sel, decls) => {
        darkOverrides.push({ sel, decls });
        return '';
    });
    assert.equal(
        darkOverrides.length,
        2,
        `Expected 2 direct dark overrides for Mol* tint() slider rules, got ${darkOverrides.length}`,
    );
    for (const ov of darkOverrides) {
        assert.match(ov.decls, /\btint\(/i);
    }

    const expandVars = (cssText, varMap) => cssText.replace(/var\((--m\d+)\)/g, (full, name) => {
        assert.ok(varMap.has(name), `Reference to undefined custom property ${full}`);
        return varMap.get(name);
    });

    // Apply each direct dark override back onto its matching base rule to verify dark.css 100%.
    let darkAppliedBody = lightBaseBody;
    for (const { sel, decls } of darkOverrides) {
        const escapedSel = sel.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const overrideDecls = new Map();
        for (const line of decls.split('\n')) {
            const m = /^\s*([^:]+):\s*([\s\S]+);$/.exec(line);
            assert.ok(m, `Malformed dark override declaration: ${line}`);
            overrideDecls.set(m[1].trim(), m[2].trim());
        }
        let replaced = false;
        darkAppliedBody = darkAppliedBody.replace(
            new RegExp(`(${escapedSel} \\{\\n)([\\s\\S]*?)(\\n\\}\\n)`),
            (_full, open, body, close) => {
                replaced = true;
                const updated = body
                    .split('\n')
                    .map(line => {
                        const m = /^(\s*)([^:]+):\s*([\s\S]+);$/.exec(line);
                        if (m && overrideDecls.has(m[2].trim())) {
                            return `${m[1]}${m[2].trim()}: ${overrideDecls.get(m[2].trim())};`;
                        }
                        return line;
                    })
                    .join('\n');
                return `${open}${updated}${close}`;
            },
        );
        assert.ok(replaced, `Base rule not found for direct dark override selector: ${sel}`);
    }

    const [reconstructedLight, reconstructedDark] = await Promise.all([
        esbuild.transform(expandVars(lightBaseBody, rootBlock.vars), {
            loader: 'css',
            minify: false,
            legalComments: 'none',
        }),
        esbuild.transform(expandVars(darkAppliedBody, darkBlock.vars), {
            loader: 'css',
            minify: false,
            legalComments: 'none',
        }),
    ]);
    assert.equal(
        reconstructedLight.code,
        expectedLight.code,
        'Expanding :root custom properties must reproduce normalized light.css 100%',
    );
    assert.equal(
        reconstructedDark.code,
        expectedDark.code,
        'Expanding dark theme custom properties + direct dark overrides must reproduce normalized dark.css 100%',
    );

    // Structural mismatches and invalid inputs must fail loudly instead of silently misaligning styles.
    await assert.rejects(
        () => deduplicateMolstarThemeCss('.a { color: #fff; }', '.a { color: #000; } .b { color: #111; }'),
        /rule count mismatch/i,
    );
    await assert.rejects(
        () => deduplicateMolstarThemeCss('.a { color: #fff; }', '.b { color: #000; }'),
        /selector mismatch/i,
    );
    await assert.rejects(
        () => deduplicateMolstarThemeCss('.a { color: #fff; }', '.a { background: #000; }'),
        /property mismatch/i,
    );
    await assert.rejects(
        () => deduplicateMolstarThemeCss('.a { color: #fff; }', '.a { color: #000; opacity: 1; }'),
        /declaration count mismatch/i,
    );
    await assert.rejects(
        () => deduplicateMolstarThemeCss('.a { color: #fff !important; }', '.a { color: #000; }'),
        /!important mismatch/i,
    );
    await assert.rejects(
        () => deduplicateMolstarThemeCss(
            '@media (min-width: 100px) { .a { color: #fff; } }',
            '@media (min-width: 200px) { .a { color: #000; } }',
        ),
        /at-rule prelude mismatch/i,
    );
    await assert.rejects(
        () => deduplicateMolstarThemeCss(
            '@font-face { font-family: A; src: url(light.woff2); }',
            '@font-face { font-family: A; src: url(dark.woff2); }',
        ),
        /Cannot deduplicate differing declarations inside "@font-face"/i,
    );
});

test('deduplicateMolstarThemeCss handles unquoted url(/*), unsafe values, and rejects html/:root diffs', async () => {
    // 1. Unquoted url(...) containing /* and /*notcomment*/ must never be tokenized as CSS comments.
    for (const [lightUrl, darkUrl] of [
        ['https://example.com/a/*b/light.png', 'https://example.com/a/*b/dark.png'],
        ['https://example.com/*notcomment*/light.png', 'https://example.com/*notcomment*/dark.png'],
        ['https://example.com/a\\)b/*c/light.png', 'https://example.com/a\\)b/*c/dark.png'],
    ]) {
        const deduped = await deduplicateMolstarThemeCss(
            `.icon { background-image: url(${lightUrl}); }`,
            `.icon { background-image: url(${darkUrl}); }`,
            { minify: true },
        );
        const parsed = await esbuild.transform(deduped, { loader: 'css', minify: false });
        assert.equal(parsed.warnings.length, 0, `Unexpected esbuild warnings for ${lightUrl}`);
        assert.ok(deduped.includes(`url(${lightUrl})`), `Missing verbatim light URL ${lightUrl}`);
        assert.ok(deduped.includes(`url(${darkUrl})`), `Missing verbatim dark URL ${darkUrl}`);
    }

    // 2. Uncompiled SCSS tint()/shade() must NOT be hoisted to var(--mN); emit direct dark overrides
    //    and preserve enclosing @media / @supports blocks.
    const tintDeduped = await deduplicateMolstarThemeCss(
        '@media (min-width: 600px) { @supports (display: grid) { .slider-dot { border-color: tint(#332b1f, 50%); background: shade(#fff, 10%); color: #111; } } }',
        '@media (min-width: 600px) { @supports (display: grid) { .slider-dot { border-color: tint(#ccd4e0, 50%); background: shade(#000, 10%); color: #eee; } } }',
        { minify: false },
    );
    assert.match(tintDeduped, /:root \{\n  --m0: #111;\n\}/);
    assert.doesNotMatch(tintDeduped, /--m\d+:\s*(?:tint|shade)\(/i);
    assert.match(tintDeduped, /border-color: tint\(#332b1f, 50%\);/);
    assert.match(tintDeduped, /background: shade\(#fff, 10%\);/);
    assert.match(
        tintDeduped,
        /@media \(min-width: 600px\) \{\s*@supports \(display: grid\) \{[\s\S]*body\.vscode-dark:not\(\.vscode-high-contrast-light\) \.slider-dot,\s*body\.vscode-high-contrast:not\(\.vscode-high-contrast-light\) \.slider-dot \{\s*border-color: tint\(#ccd4e0, 50%\);\s*background: shade\(#000, 10%\);\s*\}/,
    );

    // 3. CSS-wide keywords (inherit, initial) and element-scoped var(--local) use direct dark overrides.
    const unsafeKeywordsDeduped = await deduplicateMolstarThemeCss(
        '.a { background-color: inherit; color: initial !important; --local: #fff; border-color: var(--local); } body.app { outline-color: unset; }',
        '.a { background-color: #111; color: #222 !important; --local: #fff; border-color: #000; } body.app { outline-color: #333; }',
        { minify: false },
    );
    assert.doesNotMatch(unsafeKeywordsDeduped, /--m0/);
    assert.match(unsafeKeywordsDeduped, /\.a \{\s*background-color: inherit;\s*color: initial !important;\s*--local: #fff;\s*border-color: var\(--local\);\s*\}/);
    assert.match(
        unsafeKeywordsDeduped,
        /body\.vscode-dark:not\(\.vscode-high-contrast-light\) \.a,\s*body\.vscode-high-contrast:not\(\.vscode-high-contrast-light\) \.a \{\s*background-color: #111;\s*color: #222 !important;\s*border-color: #000;\s*\}/,
    );
    assert.match(
        unsafeKeywordsDeduped,
        /body\.vscode-dark:not\(\.vscode-high-contrast-light\)\.app,\s*body\.vscode-high-contrast:not\(\.vscode-high-contrast-light\)\.app \{\s*outline-color: #333;\s*\}/,
    );

    // 4. Reject differing declarations on html / :root selectors (body.vscode-dark cannot override them).
    for (const [lightSel, darkSel] of [
        ['html { background: #fff; }', 'html { background: #000; }'],
        [':root { color: #fff; }', ':root { color: #000; }'],
        ['.a, html { color: #fff; }', '.a, html { color: #000; }'],
        ['html, .a { color: #fff; }', 'html, .a { color: #000; }'],
        [':is(:root, .a) { color: inherit; }', ':is(:root, .a) { color: #000; }'],
    ]) {
        await assert.rejects(
            () => deduplicateMolstarThemeCss(lightSel, darkSel),
            /root\/html selector/i,
        );
    }

    // Identical :root / html rules with no differing declarations remain valid.
    const identicalRoot = await deduplicateMolstarThemeCss(
        ':root { --keep: 10px; } html { font-size: 14px; } .a { color: #fff; }',
        ':root { --keep: 10px; } html { font-size: 14px; } .a { color: #000; }',
        { minify: false },
    );
    assert.match(identicalRoot, /:root \{\n  --m0: #fff;\n\}/);
    assert.match(identicalRoot, /html \{\n  font-size: 14px;\n\}/);
});



