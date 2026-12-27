// Generate THIRD_PARTY_NOTICES.md from esbuild metafiles for all bundled npm
// packages across the Python/anywidget frontend and the VS Code extension.
// Run after updating dependencies: node js/tools/third-party-notices.mjs
import { existsSync } from 'node:fs';
import { readdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import * as esbuild from 'esbuild';
import {
    glslMinifyPlugin,
    lightweightMarkdownPlugin,
} from './esbuild-plugins.mjs';

const root = fileURLToPath(new URL('../..', import.meta.url));
const require = createRequire(import.meta.url);

async function findPackageRoot(inputRelPath) {
    let dir = dirname(resolve(root, inputRelPath));
    const stopAt = resolve(root, 'node_modules');
    while (dir.startsWith(stopAt) && dir !== stopAt) {
        const pkgPath = join(dir, 'package.json');
        if (existsSync(pkgPath)) {
            try {
                const parsed = JSON.parse(await readFile(pkgPath, 'utf8'));
                if (typeof parsed.name === 'string' && typeof parsed.version === 'string') {
                    return { dir, pkg: parsed };
                }
            } catch {
                // Continue walking upward past malformed or partial marker files.
            }
        }
        const parent = dirname(dir);
        if (parent === dir) break;
        dir = parent;
    }
    throw new Error(`Could not locate npm package.json for bundled input: ${inputRelPath}`);
}

function normalizeLicenseField(pkg) {
    if (typeof pkg.license === 'string' && pkg.license.trim()) {
        return pkg.license.trim();
    }
    if (pkg.license && typeof pkg.license === 'object' && typeof pkg.license.type === 'string') {
        return pkg.license.type.trim();
    }
    if (Array.isArray(pkg.licenses) && pkg.licenses.length > 0) {
        return pkg.licenses.map(item => (typeof item === 'string' ? item : item?.type ?? '')).filter(Boolean).join(' OR ');
    }
    return 'UNKNOWN';
}

function normalizeAuthor(author) {
    if (!author) return '';
    if (typeof author === 'string') return author.trim();
    if (typeof author === 'object' && typeof author.name === 'string') {
        return author.name.trim();
    }
    return '';
}

function normalizeRepository(repo) {
    if (!repo) return '';
    const raw = typeof repo === 'string' ? repo : typeof repo === 'object' ? repo.url ?? '' : '';
    return String(raw)
        .trim()
        .replace(/^git\+/, '')
        .replace(/\.git$/, '')
        .replace(/^git:\/\/github\.com\//, 'https://github.com/');
}

async function readLicenseTexts(pkgDir) {
    const entries = await readdir(pkgDir, { withFileTypes: true });
    const files = entries
        .filter(entry => entry.isFile())
        .map(entry => entry.name)
        .sort((a, b) => a.localeCompare(b));

    const licenseFiles = files.filter(name => /^(licen[cs]e|copying)(\b|\.|[-_])/i.test(name));
    const noticeFiles = files.filter(name => /^notice(\b|\.|[-_])/i.test(name));

    const texts = [];
    for (const fileName of [...licenseFiles, ...noticeFiles]) {
        const raw = await readFile(join(pkgDir, fileName), 'utf8');
        const cleaned = raw.replace(/\r\n/g, '\n').trim();
        if (cleaned) {
            texts.push({ fileName, text: cleaned });
        }
    }
    return texts;
}

export async function generateThirdPartyNotices() {
    const hasVscode = existsSync(join(root, 'vscode/src/extension.ts'));
    const tasks = [
        esbuild.build({
            entryPoints: [
                join(root, 'js/molstar.ts'),
                join(root, 'js/molstar.css'),
            ],
            outdir: join(root, 'dist-meta-widget'),
            bundle: true,
            minify: true,
            write: false,
            metafile: true,
            format: 'esm',
            platform: 'browser',
            plugins: [glslMinifyPlugin(), lightweightMarkdownPlugin()],
            logLevel: 'silent',
        }),
    ];
    if (hasVscode) {
        tasks.push(
            esbuild.build({
                entryPoints: [
                    join(root, 'vscode/src/extension.ts'),
                    join(root, 'vscode/src/streamer-worker.ts'),
                ],
                outdir: join(root, 'dist-meta-vscode-host'),
                bundle: true,
                minify: true,
                write: false,
                metafile: true,
                format: 'cjs',
                platform: 'node',
                target: 'es2022',
                external: ['vscode'],
                logLevel: 'silent',
            }),
            esbuild.build({
                entryPoints: [
                    join(root, 'vscode/src/webview.ts'),
                    join(root, 'vscode/src/webview.css'),
                ],
                outdir: join(root, 'dist-meta-vscode-webview'),
                bundle: true,
                minify: true,
                write: false,
                metafile: true,
                format: 'esm',
                platform: 'browser',
                target: 'es2022',
                plugins: [
                    glslMinifyPlugin(),
                    lightweightMarkdownPlugin(),
                ],
                logLevel: 'silent',
            }),
        );
    }
    const builds = await Promise.all(tasks);

    const extraInputs = hasVscode
        ? [
            require.resolve('molstar/build/viewer/theme/light.css'),
            require.resolve('molstar/build/viewer/theme/dark.css'),
        ]
        : [];

    const packageMap = new Map();
    const inputPaths = [
        ...builds.flatMap(result => Object.keys(result.metafile.inputs)),
        ...extraInputs,
    ];
    for (const inputPath of inputPaths) {
        if (!inputPath.includes('node_modules/') && !inputPath.includes('node_modules\\')) continue;
        const { dir, pkg } = await findPackageRoot(inputPath);
        const key = `${pkg.name}@${pkg.version}`;
        if (!packageMap.has(key)) {
            packageMap.set(key, { dir, pkg });
        }
    }

    const packages = [...packageMap.values()].sort((a, b) =>
        a.pkg.name.localeCompare(b.pkg.name) || a.pkg.version.localeCompare(b.pkg.version),
    );

    const sections = [
        '# Third-party notices',
        '',
        'Anymol (the Python/anywidget package and the Anymol for VS Code extension) bundles',
        'third-party open-source JavaScript and CSS packages into its prebuilt frontend and',
        'extension assets. In addition:',
        '',
        '- `src/anymol/_molstar_names.json` records format, representation, theme, color, and',
        '  interaction option names extracted from Mol* (`licenses/LICENSE.molstar`).',
        '- `vscode/src/streamers.ts` adapts portions of Mol*\'s MIT-licensed XTC, TRR, DCD, and',
        '  LAMMPS trajectory readers for 64-bit random-access disk streaming.',
        '',
        'Regenerate this file after updating JavaScript dependencies with:',
        '',
        '```sh',
        'node js/tools/third-party-notices.mjs',
        '```',
        '',
        '## Bundled npm packages',
        '',
    ];

    for (const { pkg } of packages) {
        const license = normalizeLicenseField(pkg);
        sections.push(`- \`${pkg.name}@${pkg.version}\` (${license})`);
    }

    sections.push('', '---', '');

    for (const { dir, pkg } of packages) {
        const license = normalizeLicenseField(pkg);
        const repo = normalizeRepository(pkg.repository);
        const author = normalizeAuthor(pkg.author);
        const texts = await readLicenseTexts(dir);

        sections.push(`## ${pkg.name} ${pkg.version}`);
        sections.push('');
        sections.push(`- License: ${license}`);
        if (author) sections.push(`- Author: ${author}`);
        if (repo) sections.push(`- Repository: ${repo}`);
        sections.push('');

        if (texts.length > 0) {
            for (const { fileName, text } of texts) {
                sections.push(`### ${fileName}`, '', '```text', text, '```', '');
            }
        } else {
            sections.push(
                `Distributed under the ${license} license as declared in \`${pkg.name}@${pkg.version}/package.json\`.`,
                '',
            );
        }
    }

    return `${sections.join('\n').trimEnd()}\n`;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    let outdir = root;
    const cliArgs = process.argv.slice(2);
    for (let i = 0; i < cliArgs.length; i++) {
        const arg = cliArgs[i];
        if (arg === '--outdir') {
            const next = cliArgs[++i];
            if (!next) throw new Error('Missing value for --outdir');
            outdir = resolve(next);
        } else if (arg.startsWith('--outdir=')) {
            const value = arg.slice('--outdir='.length);
            if (!value) throw new Error('Missing value for --outdir=');
            outdir = resolve(value);
        }
    }
    const content = await generateThirdPartyNotices();
    await writeFile(join(outdir, 'THIRD_PARTY_NOTICES.md'), content);
}
