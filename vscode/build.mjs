import { copyFile, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';
import {
    deduplicateMolstarThemeCss,
    glslMinifyPlugin,
    lightweightMarkdownPlugin,
} from '../js/tools/esbuild-plugins.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '..');
const require = createRequire(import.meta.url);
const molstarLightCssPath = require.resolve('molstar/build/viewer/theme/light.css');
const molstarDarkCssPath = require.resolve('molstar/build/viewer/theme/dark.css');
const args = process.argv.slice(2);
let watch = false;
let stageLicenses = false;
let outdir = resolve(here, 'dist');
let sourcemap;

for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--watch' || arg === '--watch=true' || arg === '--watch=forever') {
        watch = true;
    } else if (arg === '--watch=false') {
        watch = false;
    } else if (arg.startsWith('--watch=')) {
        throw new Error(`Unsupported --watch value: ${arg}`);
    } else if (arg === '--stage-licenses') {
        stageLicenses = true;
    } else if (arg === '--outdir') {
        const next = args[++i];
        if (!next) throw new Error('Missing value for --outdir');
        outdir = resolve(next);
    } else if (arg.startsWith('--outdir=')) {
        const value = arg.slice('--outdir='.length);
        if (!value) throw new Error('Missing value for --outdir=');
        outdir = resolve(value);
    } else if (arg === '--sourcemap') {
        sourcemap = true;
    } else if (arg.startsWith('--sourcemap=')) {
        const value = arg.slice('--sourcemap='.length);
        sourcemap = value === 'true' ? true : value === 'false' ? false : value;
    }
}
if (sourcemap === undefined) {
    sourcemap = watch ? 'inline' : false;
}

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
    ],
    outdir,
    bundle: true,
    minify: !watch,
    sourcemap,
    format: 'esm',
    platform: 'browser',
    target: 'es2022',
    logLevel: 'info',
    plugins: [
        glslMinifyPlugin(),
        lightweightMarkdownPlugin(),
    ],
};

async function buildMolstarThemeCss() {
    const [lightCss, darkCss] = await Promise.all([
        readFile(molstarLightCssPath, 'utf8'),
        readFile(molstarDarkCssPath, 'utf8'),
    ]);
    const combinedCss = await deduplicateMolstarThemeCss(lightCss, darkCss, { minify: !watch });
    await Promise.all([
        writeFile(resolve(outdir, 'molstar.css'), combinedCss),
        rm(resolve(outdir, 'molstar-light.css'), { force: true }),
        rm(resolve(outdir, 'molstar-dark.css'), { force: true }),
        rm(resolve(outdir, 'molstar-light.css.map'), { force: true }),
        rm(resolve(outdir, 'molstar-dark.css.map'), { force: true }),
    ]);
}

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
        buildMolstarThemeCss(),
    ]);
    await Promise.all([hostCtx.watch(), webviewCtx.watch()]);
} else {
    await Promise.all([
        esbuild.build(hostOptions),
        esbuild.build(webviewOptions),
        buildMolstarThemeCss(),
    ]);
}
