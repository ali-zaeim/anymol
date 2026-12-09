import { test } from 'node:test';
import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { promisify } from 'node:util';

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
    } finally {
        await rm(outdir, { recursive: true, force: true });
    }
});
