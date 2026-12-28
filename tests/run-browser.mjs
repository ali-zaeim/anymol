// Run tests/browser.html in a throwaway headless Chrome and report its result.
// Build the widget first (`npm run build`); set CHROME_PATH to choose a browser.
import { execFile, spawn } from 'node:child_process';
import { constants } from 'node:fs';
import { access, mkdtemp, readFile, rm } from 'node:fs/promises';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { delimiter, extname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';

const root = fileURLToPath(new URL('..', import.meta.url));
const TIMEOUT_MS = 180_000;
const TYPES = {
    '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
    '.css': 'text/css', '.json': 'application/json', '.map': 'application/json',
};
const sleep = ms => new Promise(done => setTimeout(done, ms));

function fail(message) {
    console.error(message);
    process.exit(1);
}

async function findChrome() {
    const candidates = process.env.CHROME_PATH ? [process.env.CHROME_PATH]
        : process.platform === 'darwin' ? [
            '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
            '/Applications/Chromium.app/Contents/MacOS/Chromium',
        ] : (process.env.PATH || '').split(delimiter).flatMap(dir =>
            ['google-chrome', 'google-chrome-stable', 'chromium', 'chromium-browser'].map(name => join(dir, name)));
    for (const path of candidates) {
        if (await access(path, constants.X_OK).then(() => true, () => false)) return path;
    }
    fail('Chrome was not found; set CHROME_PATH to a Chrome or Chromium executable.');
}

for (const asset of ['molstar.js', 'molstar.css']) {
    if (!await access(join(root, 'src/anymol/static', asset)).then(() => true, () => false)) {
        fail(`Missing src/anymol/static/${asset}; run \`npm run build\` first.`);
    }
}
const executable = await findChrome();

// Port 0 lets Chrome pick a free DevTools port, avoiding the benchmark browsers.
const profile = await mkdtemp(join(tmpdir(), 'anymol-browser-'));
const vscodeDist = join(root, 'vscode/dist');
let fallbackVscodeDist = null;
if (!await access(join(vscodeDist, 'webview.js')).then(() => true, () => false)) {
    fallbackVscodeDist = join(profile, 'vscode-dist');
    await promisify(execFile)(
        process.execPath, [join(root, 'vscode/build.mjs'), `--outdir=${fallbackVscodeDist}`], { cwd: root },
    );
}

// Serve the checkout so the page loads the built widget exactly as documented.
const server = createServer(async (request, response) => {
    const pathname = decodeURIComponent(new URL(request.url, 'http://host').pathname);
    let path = resolve(root, `.${pathname}`);
    if (fallbackVscodeDist && pathname.startsWith('/vscode/dist/')) {
        const candidate = resolve(fallbackVscodeDist, `.${pathname.slice('/vscode/dist'.length)}`);
        if (candidate.startsWith(fallbackVscodeDist)) path = candidate;
    }
    const allowed = path.startsWith(root) || (fallbackVscodeDist && path.startsWith(fallbackVscodeDist));
    const body = allowed ? await readFile(path).catch(() => null) : null;
    if (!body) return response.writeHead(404).end();
    response.writeHead(200, { 'content-type': TYPES[extname(path)] || 'application/octet-stream' }).end(body);
});
await new Promise(listening => server.listen(0, '127.0.0.1', listening));
const pageUrl = `http://127.0.0.1:${server.address().port}/tests/browser.html`;
const args = [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--no-first-run',
    '--no-default-browser-check', '--window-size=1100,900', 'about:blank',
];
// CI containers commonly lack the user namespaces Chrome's sandbox needs.
if (process.platform === 'linux' && process.env.CI) args.unshift('--no-sandbox');
const chrome = spawn(executable, args, { stdio: ['ignore', 'ignore', 'pipe'] });
let chromeLog = '';
chrome.stderr.on('data', chunk => { chromeLog = (chromeLog + chunk).slice(-4000); });
const exited = new Promise(done => chrome.once('exit', done));

let socket = null;
let passed = false;
try {
    let port = 0;
    for (const deadline = Date.now() + 30_000; !port; await sleep(100)) {
        if (chrome.exitCode !== null || Date.now() > deadline) {
            throw new Error(`Chrome did not start DevTools.\n${chromeLog}`);
        }
        const [value, path] = (await readFile(join(profile, 'DevToolsActivePort'), 'utf8').catch(() => '')).split('\n');
        if (path) port = Number(value);
    }
    const target = await (await fetch(`http://127.0.0.1:${port}/json/new?${pageUrl}`, { method: 'PUT' })).json();

    socket = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((open, error) => { socket.onopen = open; socket.onerror = error; });
    const calls = new Map();
    const problems = [];
    let nextId = 0;
    socket.onmessage = ({ data }) => {
        const message = JSON.parse(data);
        if (message.id) {
            calls.get(message.id)?.(message);
            calls.delete(message.id);
        } else if (message.method === 'Runtime.exceptionThrown') {
            const details = message.params.exceptionDetails;
            problems.push(details.exception?.description || details.text);
        } else if (message.method === 'Runtime.consoleAPICalled' && message.params.type === 'error') {
            problems.push(message.params.args.map(arg => arg.description ?? arg.value).join(' '));
        }
    };
    const send = (method, params = {}) => new Promise((result, error) => {
        const id = ++nextId;
        calls.set(id, message => message.error ? error(new Error(message.error.message)) : result(message.result));
        socket.send(JSON.stringify({ id, method, params }));
    });
    const evaluate = async expression =>
        (await send('Runtime.evaluate', { expression, returnByValue: true })).result.value;
    await send('Runtime.enable');

    // The page sets its title to PASS or FAIL once every check has finished.
    let title = '';
    for (const deadline = Date.now() + TIMEOUT_MS; !/^(PASS|FAIL)/.test(title); title = await evaluate('document.title')) {
        if (Date.now() > deadline) break;
        await sleep(250);
    }
    console.log(await evaluate(`document.querySelector('#results')?.textContent ?? ''`));
    passed = title.startsWith('PASS') && problems.length === 0;
    if (!passed) {
        if (!title.startsWith('FAIL') && !title.startsWith('PASS')) {
            console.error(`Timed out after ${TIMEOUT_MS / 1000} s waiting for ${pageUrl}.`);
        }
        for (const problem of problems) console.error(problem);
    }
} catch (error) {
    console.error(error);
} finally {
    socket?.close();
    chrome.kill();
    if (await Promise.race([exited.then(() => true), sleep(5000).then(() => false)]) === false) {
        chrome.kill('SIGKILL');
        await exited;
    }
    server.closeAllConnections();
    server.close();
    await rm(profile, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }).catch(() => {});
}
process.exitCode = passed ? 0 : 1;
