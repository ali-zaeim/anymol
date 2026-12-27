import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../..');

const GLSL_SHADER_FILTER = /[/\\]node_modules[/\\]molstar[/\\]lib[/\\]mol-gl[/\\]shader[/\\].*\.js$/;

const LIGHTWEIGHT_MARKDOWN_SOURCE = `
import { Fragment, createElement } from 'react';

const SAFE_EXTERNAL_RE = /^https?:\\/\\/[^\\s/]/i;
const SAFE_LINK_RE = /^(?:https?:\\/\\/[^\\s/]|mailto:[^\\s]|#)/i;
const SAFE_IMG_RE = /^(?:https?:\\/\\/[^\\s/]|#)/i;

function isSafeLinkHref(href, hasCustomLink) {
    if (!href) return false;
    if (SAFE_LINK_RE.test(href)) return true;
    return Boolean(hasCustomLink && href.length > 1 && href[0] === '!');
}

function isSafeImgSrc(src, hasCustomImg) {
    if (!src) return false;
    if (SAFE_IMG_RE.test(src)) return true;
    return Boolean(hasCustomImg && src.length > 1 && src[0] === '!');
}

function scanUrl(line, start) {
    let parenDepth = 0;
    const len = line.length;
    for (let k = start; k < len; k++) {
        const code = line.charCodeAt(k);
        if (code <= 0x20 || code === 0x7f || (code >= 0x80 && /\\s/.test(line[k]))) {
            return -1;
        }
        if (code === 0x28) {
            if (parenDepth === 1) return -1;
            parenDepth = 1;
        } else if (code === 0x29) {
            if (parenDepth === 0) return k;
            parenDepth = 0;
        }
    }
    return -1;
}

function renderInline(line, components, keyState, nodes) {
    const len = line.length;
    const LinkComponent = components?.a;
    const ImgComponent = components?.img;
    const CodeComponent = components?.code;
    const StrongComponent = components?.strong;

    let textStart = 0;
    let i = 0;
    let noMoreBacktick = false;
    let noMoreBold = false;
    let cachedCloseBracket = -2;
    let cachedCloseHasParen = false;
    let cachedLastOpen = -1;
    let cachedUrlStart = -1;
    let cachedUrlEnd = -1;

    const flushText = (end) => {
        if (end > textStart) {
            nodes.push(line.slice(textStart, end));
        }
    };

    while (i < len) {
        const code = line.charCodeAt(i);

        if (code === 0x60 && !noMoreBacktick) {
            if (line.charCodeAt(i + 1) === 0x60) {
                i++;
                continue;
            }
            const close = line.indexOf('\`', i + 1);
            if (close === -1) {
                noMoreBacktick = true;
            } else {
                flushText(i);
                nodes.push(
                    createElement(
                        CodeComponent || 'code',
                        { key: 'k' + keyState.next++ },
                        line.slice(i + 1, close),
                    ),
                );
                i = close + 1;
                textStart = i;
                continue;
            }
        }

        if (code === 0x2a && !noMoreBold && line.charCodeAt(i + 1) === 0x2a) {
            if (line.charCodeAt(i + 2) === 0x2a && line.charCodeAt(i + 3) === 0x2a) {
                i++;
                continue;
            }
            const close = line.indexOf('**', i + 2);
            if (close === -1) {
                noMoreBold = true;
            } else if (close > i + 2) {
                flushText(i);
                nodes.push(
                    createElement(
                        StrongComponent || 'strong',
                        { key: 'k' + keyState.next++ },
                        line.slice(i + 2, close),
                    ),
                );
                i = close + 2;
                textStart = i;
                continue;
            }
        }

        const isImage = code === 0x21 && line.charCodeAt(i + 1) === 0x5b;
        if (isImage || code === 0x5b) {
            const openBracket = isImage ? i + 1 : i;
            if (cachedCloseBracket !== -1 && cachedCloseBracket <= openBracket) {
                cachedCloseBracket = line.indexOf(']', openBracket + 1);
                cachedCloseHasParen =
                    cachedCloseBracket !== -1 && line.charCodeAt(cachedCloseBracket + 1) === 0x28;
                cachedLastOpen = cachedCloseHasParen
                    ? line.lastIndexOf('[', cachedCloseBracket - 1)
                    : -1;
            }
            if (cachedCloseHasParen && openBracket === cachedLastOpen) {
                const closeBracket = cachedCloseBracket;
                if (isImage || closeBracket > openBracket + 1) {
                    const urlStart = closeBracket + 2;
                    if (urlStart !== cachedUrlStart) {
                        cachedUrlStart = urlStart;
                        cachedUrlEnd = scanUrl(line, urlStart);
                    }
                    const urlEnd = cachedUrlEnd;
                    if (urlEnd > urlStart) {
                        const url = line.slice(urlStart, urlEnd);
                        const label = line.slice(openBracket + 1, closeBracket);
                        if (isImage) {
                            flushText(i);
                            if (ImgComponent && isSafeImgSrc(url, true)) {
                                nodes.push(
                                    createElement(ImgComponent, {
                                        key: 'k' + keyState.next++,
                                        alt: label,
                                        src: url,
                                    }),
                                );
                            } else if (!ImgComponent && isSafeImgSrc(url, false)) {
                                if (label.length > 0) {
                                    nodes.push(label);
                                }
                            } else {
                                nodes.push(line.slice(i, urlEnd + 1));
                            }
                            i = urlEnd + 1;
                            textStart = i;
                            continue;
                        }
                        if (isSafeLinkHref(url, Boolean(LinkComponent))) {
                            flushText(i);
                            if (LinkComponent) {
                                nodes.push(
                                    createElement(
                                        LinkComponent,
                                        { key: 'k' + keyState.next++, href: url },
                                        label,
                                    ),
                                );
                            } else {
                                const props = SAFE_EXTERNAL_RE.test(url)
                                    ? {
                                        key: 'k' + keyState.next++,
                                        href: url,
                                        target: '_blank',
                                        rel: 'noopener noreferrer',
                                    }
                                    : { key: 'k' + keyState.next++, href: url };
                                nodes.push(createElement('a', props, label));
                            }
                            i = urlEnd + 1;
                            textStart = i;
                            continue;
                        }
                    }
                }
            }
        }

        i++;
    }

    flushText(len);
}

export default function ReactMarkdown({ children, components }) {
    if (typeof children !== 'string' || children.length === 0) return null;
    const lines = children.split(/\\r?\\n/);
    const keyState = { next: 0 };
    const nodes = [];
    for (let index = 0; index < lines.length; index++) {
        if (index > 0) {
            nodes.push(createElement('br', { key: 'k' + keyState.next++ }));
        }
        renderInline(lines[index], components, keyState, nodes);
    }
    return createElement(Fragment, null, nodes);
}
`;

/**
 * Minify GLSL source inside a shader template literal:
 * - Strips block comments and line comments in lexical order so `/*` inside `//`
 *   (or vice versa) is never misparsed; block comments become a single space to
 *   avoid fusing adjacent tokens.
 * - Preserves `#preprocessor` directives (and backslash-continued directive lines)
 *   on their own lines without altering spacing inside directives.
 * - Collapses redundant indentation, blank lines, and spaces around operators while
 *   avoiding token fusion (`+ +`, `- -`, `/ *`, `* /`, `return -`).
 */
export function minifyGlsl(source) {
    const stripped = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, match =>
        match.startsWith('/*') ? ' ' : '',
    );
    const lines = [];
    let inDirective = false;
    for (let line of stripped.split('\n')) {
        line = line.trim();
        if (!line) {
            continue;
        }
        line = line.replace(/[ \t]+/g, ' ');
        const isDirective = inDirective || line.startsWith('#');
        if (!isDirective) {
            line = line.replace(/ *([,;(){}[\]=<>!&|?:]) */g, '$1');
            line = line.replace(/(?<![/]) *\/ *(?![/*])/g, '/');
            line = line.replace(/(?<![/]) *\* *(?![/])/g, '*');
            line = line.replace(/(?<![+])(?<!\breturn) *\+ *(?![+])/g, '+');
            line = line.replace(/(?<![-])(?<!\breturn) *- *(?![-])/g, '-');
        }
        inDirective = isDirective && line.endsWith('\\');
        lines.push(line);
    }
    return lines.join('\n');
}

function transformGlslTemplateLiterals(source) {
    let out = '';
    let i = 0;
    const n = source.length;
    while (i < n) {
        const ch = source[i];
        const next = source[i + 1];
        if (ch === '/' && next === '/') {
            const end = source.indexOf('\n', i + 2);
            const stop = end === -1 ? n : end + 1;
            out += source.slice(i, stop);
            i = stop;
            continue;
        }
        if (ch === '/' && next === '*') {
            const end = source.indexOf('*/', i + 2);
            const stop = end === -1 ? n : end + 2;
            out += source.slice(i, stop);
            i = stop;
            continue;
        }
        if (ch === "'" || ch === '"') {
            const quote = ch;
            let j = i + 1;
            while (j < n && source[j] !== quote) {
                j += source[j] === '\\' ? 2 : 1;
            }
            const stop = j < n ? j + 1 : n;
            out += source.slice(i, stop);
            i = stop;
            continue;
        }
        if (ch === '`') {
            let j = i + 1;
            let hasEscapeOrInterpolation = false;
            while (j < n && source[j] !== '`') {
                if (source[j] === '\\') {
                    hasEscapeOrInterpolation = true;
                    j += 2;
                    continue;
                }
                if (source[j] === '$' && source[j + 1] === '{') {
                    hasEscapeOrInterpolation = true;
                    let depth = 1;
                    j += 2;
                    while (j < n && depth > 0) {
                        if (source[j] === '\\') {
                            j += 2;
                            continue;
                        }
                        if (source[j] === '{') depth++;
                        else if (source[j] === '}') depth--;
                        j++;
                    }
                    continue;
                }
                j++;
            }
            if (j < n) {
                const body = source.slice(i + 1, j);
                out += '`' + (hasEscapeOrInterpolation ? body : minifyGlsl(body)) + '`';
                i = j + 1;
                continue;
            }
        }
        out += ch;
        i++;
    }
    return out;
}

/**
 * Minifies GLSL shader template literals bundled from Mol*'s `mol-gl/shader` modules.
 */
export function glslMinifyPlugin() {
    return {
        name: 'anymol-glsl-minify',
        setup(build) {
            build.onLoad({ filter: GLSL_SHADER_FILTER }, async (args) => {
                const source = await readFile(args.path, 'utf8');
                return {
                    contents: transformGlslTemplateLiterals(source),
                    loader: 'js',
                };
            });
        },
    };
}

/**
 * Replaces `react-markdown` and `remark-gfm` (200+ micromark/mdast/hast/unified modules)
 * with a small linear-time XSS-safe React component rendering plain text, line breaks,
 * inline code, bold text, validated links, and validated images via React elements
 * (never `dangerouslySetInnerHTML`).
 */
export function lightweightMarkdownPlugin() {
    return {
        name: 'anymol-lightweight-markdown',
        setup(build) {
            build.onResolve({ filter: /^(?:react-markdown|remark-gfm)$/ }, (args) => ({
                path: args.path,
                namespace: 'anymol-lightweight-markdown',
                pluginData: { resolveDir: args.resolveDir },
            }));
            build.onLoad({ filter: /.*/, namespace: 'anymol-lightweight-markdown' }, (args) => {
                if (args.path === 'remark-gfm') {
                    return {
                        contents: 'export default function remarkGfm() {}\n',
                        loader: 'js',
                    };
                }
                return {
                    contents: LIGHTWEIGHT_MARKDOWN_SOURCE,
                    loader: 'js',
                    resolveDir: args.pluginData?.resolveDir || repoRoot,
                };
            });
        },
    };
}
