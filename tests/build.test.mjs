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
import { lightweightMarkdownPlugin } from '../js/tools/esbuild-plugins.mjs';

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
            'molstar-light.css',
            'molstar-dark.css',
        ]) {
            const bytes = await readFile(join(vscodeOut, asset));
            assert.ok(bytes.byteLength > 0, `vscode/${asset} must not be empty.`);
        }
        assert.equal(existsSync(join(vscodeOut, 'molstar.css')), false, 'stale molstar.css must not exist');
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
            writeFile(join(vscodeOut, 'molstar.css'), '/* stale */'),
            writeFile(join(vscodeOut, 'molstar.css.map'), '{}'),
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
            'molstar-light.css',
            'molstar-dark.css',
        ]) {
            const bytes = await readFile(join(vscodeOut, asset));
            assert.ok(bytes.byteLength > 0, `vscode/build.mjs --outdir ${asset} must not be empty`);
        }
        assert.equal(existsSync(join(vscodeOut, 'molstar.css')), false, 'stale molstar.css must be removed');
        assert.equal(existsSync(join(vscodeOut, 'molstar.css.map')), false, 'stale molstar.css.map must be removed');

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
