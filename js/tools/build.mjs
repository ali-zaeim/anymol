import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';
import { glslMinifyPlugin, lightweightMarkdownPlugin } from './esbuild-plugins.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(here, '../..');
const args = process.argv.slice(2);

let watch = false;
let outdir = resolve(repoRoot, 'src/anymol/static');
let sourcemap;

for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--watch' || arg === '--watch=true' || arg === '--watch=forever') {
        watch = true;
    } else if (arg === '--watch=false') {
        watch = false;
    } else if (arg.startsWith('--watch=')) {
        throw new Error(`Unsupported --watch value: ${arg}`);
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

const buildOptions = {
    entryPoints: [
        resolve(repoRoot, 'js/molstar.ts'),
        resolve(repoRoot, 'js/molstar.css'),
    ],
    outdir,
    bundle: true,
    minify: !watch,
    sourcemap,
    format: 'esm',
    platform: 'browser',
    logLevel: 'info',
    plugins: [
        glslMinifyPlugin(),
        lightweightMarkdownPlugin(),
    ],
};

if (watch) {
    const ctx = await esbuild.context(buildOptions);
    await ctx.watch();
} else {
    await esbuild.build(buildOptions);
}
