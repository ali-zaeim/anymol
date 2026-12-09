import { copyFile, mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '..');
const args = process.argv.slice(2);
const watch = args.includes('--watch');
const stageLicenses = args.includes('--stage-licenses');
const outdirArg = args.find(arg => arg.startsWith('--outdir='));
const outdir = outdirArg ? resolve(outdirArg.slice('--outdir='.length)) : resolve(here, 'dist');
const sourcemap = args.includes('--sourcemap=inline') || watch ? 'inline' : false;

const hostOptions = {
    entryPoints: [
        resolve(here, 'src/extension.ts'),
        resolve(here, 'src/streamer-worker.ts'),
    ],
    outdir,
    bundle: true,
    minify: !watch,
    sourcemap,
    format: 'cjs',
    platform: 'node',
    target: 'es2022',
    external: ['vscode'],
    logLevel: 'info',
};

const webviewOptions = {
    entryPoints: [
        resolve(here, 'src/webview.ts'),
        resolve(here, 'src/webview.css'),
        resolve(here, 'src/molstar-light.css'),
        resolve(here, 'src/molstar-dark.css'),
    ],
    outdir,
    bundle: true,
    minify: !watch,
    sourcemap,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    logLevel: 'info',
};

await mkdir(outdir, { recursive: true });
await writeFile(resolve(outdir, 'package.json'), '{"type":"commonjs"}\n');

if (stageLicenses) {
    await mkdir(resolve(here, 'licenses'), { recursive: true });
    await Promise.all([
        copyFile(resolve(repoRoot, 'LICENSE'), resolve(here, 'LICENSE')),
        copyFile(resolve(repoRoot, 'THIRD_PARTY_NOTICES.md'), resolve(here, 'THIRD_PARTY_NOTICES.md')),
        copyFile(resolve(repoRoot, 'licenses/LICENSE.molstar'), resolve(here, 'licenses/LICENSE.molstar')),
    ]);
}

if (watch) {
    const [hostCtx, webviewCtx] = await Promise.all([
        esbuild.context(hostOptions),
        esbuild.context(webviewOptions),
    ]);
    await Promise.all([hostCtx.watch(), webviewCtx.watch()]);
} else {
    await Promise.all([
        esbuild.build(hostOptions),
        esbuild.build(webviewOptions),
    ]);
}
