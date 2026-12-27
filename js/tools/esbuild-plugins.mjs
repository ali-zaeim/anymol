import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as esbuild from 'esbuild';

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

const CSS_GROUP_AT_RULES = new Set([
    '@media',
    '@supports',
    '@container',
    '@layer',
    '@document',
    '@-moz-document',
    '@scope',
    '@starting-style',
    '@keyframes',
    '@-webkit-keyframes',
    '@-moz-keyframes',
    '@-o-keyframes',
]);

const DARK_BODY_PREFIXES = [
    'body.vscode-dark:not(.vscode-high-contrast-light)',
    'body.vscode-high-contrast:not(.vscode-high-contrast-light)',
];
const DARK_THEME_SELECTOR = DARK_BODY_PREFIXES.join(', ');

function skipCssComment(css, i) {
    const end = css.indexOf('*/', i + 2);
    if (end === -1) {
        throw new Error('Unterminated CSS comment while deduplicating theme CSS.');
    }
    return end + 2;
}

function skipCssString(css, i) {
    const quote = css[i];
    let j = i + 1;
    const n = css.length;
    while (j < n) {
        if (css[j] === '\\') {
            j += j + 1 < n ? 2 : 1;
            continue;
        }
        if (css[j] === quote) {
            return j + 1;
        }
        j++;
    }
    throw new Error('Unterminated CSS string while deduplicating theme CSS.');
}

function trySkipUnquotedCssUrl(css, i) {
    const ch = css[i];
    if (ch !== 'u' && ch !== 'U') return -1;
    if (i > 0) {
        const prev = css[i - 1];
        if (/[a-zA-Z0-9_-]/.test(prev) || prev === '\\' || prev.charCodeAt(0) >= 0x80) {
            return -1;
        }
    }
    if (css.slice(i, i + 4).toLowerCase() !== 'url(') return -1;
    const n = css.length;
    let j = i + 4;
    while (j < n && /\s/.test(css[j])) {
        j++;
    }
    if (j < n && (css[j] === '"' || css[j] === "'")) {
        return -1;
    }
    while (j < n) {
        if (css[j] === '\\') {
            j += j + 1 < n ? 2 : 1;
            continue;
        }
        if (css[j] === ')') {
            return j + 1;
        }
        j++;
    }
    throw new Error('Unterminated CSS url(...) while deduplicating theme CSS.');
}

function findMatchingCssBrace(css, openIdx) {
    let depth = 1;
    let i = openIdx + 1;
    const n = css.length;
    while (i < n && depth > 0) {
        const ch = css[i];
        if (ch === '/' && css[i + 1] === '*') {
            i = skipCssComment(css, i);
            continue;
        }
        if (ch === '"' || ch === "'") {
            i = skipCssString(css, i);
            continue;
        }
        if (ch === '\\') {
            i += i + 1 < n ? 2 : 1;
            continue;
        }
        const urlEnd = trySkipUnquotedCssUrl(css, i);
        if (urlEnd !== -1) {
            i = urlEnd;
            continue;
        }
        if (ch === '{') depth++;
        else if (ch === '}') depth--;
        i++;
    }
    if (depth !== 0) {
        throw new Error('Unbalanced braces while deduplicating theme CSS.');
    }
    return i - 1;
}

function pushCssSegment(parts, text) {
    if (!text) return;
    if (parts.length > 0) {
        const prev = parts[parts.length - 1];
        if (prev && !/\s$/.test(prev) && !/^\s/.test(text)) {
            parts.push(' ');
        }
    }
    parts.push(text);
}

function splitImportantFlag(rawValue) {
    const trimmed = rawValue.trim();
    const match = /\s*!\s*important$/i.exec(trimmed);
    if (!match) {
        return { value: trimmed, important: false };
    }
    const bangIdx = trimmed.lastIndexOf('!');
    let slashes = 0;
    for (let k = bangIdx - 1; k >= 0 && trimmed[k] === '\\'; k--) {
        slashes++;
    }
    if (slashes % 2 === 1) {
        return { value: trimmed, important: false };
    }
    return {
        value: trimmed.slice(0, match.index).trimEnd(),
        important: true,
    };
}

function parseCssDeclarations(body, legalComments, context) {
    const decls = [];
    let i = 0;
    const n = body.length;
    while (i < n) {
        while (i < n) {
            if (/\s/.test(body[i]) || body[i] === ';') {
                i++;
                continue;
            }
            if (body[i] === '/' && body[i + 1] === '*') {
                const end = skipCssComment(body, i);
                const comment = body.slice(i, end);
                if (comment.startsWith('/*!')) {
                    legalComments.push(comment);
                }
                i = end;
                continue;
            }
            break;
        }
        if (i >= n) break;

        let colonIdx = -1;
        let paren = 0;
        let bracket = 0;
        let brace = 0;
        let chunkStart = i;
        const propParts = [];
        const valueParts = [];

        while (i < n) {
            const ch = body[i];
            if (ch === '/' && body[i + 1] === '*') {
                pushCssSegment(colonIdx === -1 ? propParts : valueParts, body.slice(chunkStart, i));
                const end = skipCssComment(body, i);
                const comment = body.slice(i, end);
                if (comment.startsWith('/*!')) {
                    legalComments.push(comment);
                }
                i = end;
                chunkStart = i;
                continue;
            }
            if (ch === '"' || ch === "'") {
                i = skipCssString(body, i);
                continue;
            }
            if (ch === '\\') {
                i += i + 1 < n ? 2 : 1;
                continue;
            }
            const urlEnd = trySkipUnquotedCssUrl(body, i);
            if (urlEnd !== -1) {
                i = urlEnd;
                continue;
            }
            if (ch === '(') paren++;
            else if (ch === ')') paren = Math.max(0, paren - 1);
            else if (ch === '[') bracket++;
            else if (ch === ']') bracket = Math.max(0, bracket - 1);
            else if (ch === '{') {
                if (colonIdx === -1 && paren === 0 && bracket === 0) {
                    throw new Error(`Unsupported nested block inside ${context}.`);
                }
                brace++;
            } else if (ch === '}') {
                brace = Math.max(0, brace - 1);
            } else if (ch === ':' && colonIdx === -1 && paren === 0 && bracket === 0 && brace === 0) {
                pushCssSegment(propParts, body.slice(chunkStart, i));
                colonIdx = i;
                chunkStart = i + 1;
            } else if (ch === ';' && paren === 0 && bracket === 0 && brace === 0) {
                break;
            }
            i++;
        }

        pushCssSegment(colonIdx === -1 ? propParts : valueParts, body.slice(chunkStart, i));
        if (colonIdx === -1) {
            throw new Error(`Invalid CSS declaration in ${context}: ${propParts.join('').trim()}`);
        }
        const prop = propParts.join('').trim();
        if (!prop) {
            throw new Error(`Empty CSS property name in ${context}.`);
        }
        const { value, important } = splitImportantFlag(valueParts.join(''));
        decls.push({ prop, value, important });
        if (i < n && body[i] === ';') i++;
    }
    return decls;
}

function parseCssRules(css, legalComments, context = 'stylesheet') {
    const nodes = [];
    let i = 0;
    const n = css.length;
    while (i < n) {
        while (i < n) {
            if (/\s/.test(css[i])) {
                i++;
                continue;
            }
            if (css[i] === '/' && css[i + 1] === '*') {
                const end = skipCssComment(css, i);
                const comment = css.slice(i, end);
                if (comment.startsWith('/*!')) {
                    legalComments.push(comment);
                }
                i = end;
                continue;
            }
            break;
        }
        if (i >= n) break;
        if (css[i] === '}') {
            throw new Error(`Unexpected '}' in ${context}.`);
        }

        let paren = 0;
        let bracket = 0;
        let chunkStart = i;
        const preludeParts = [];

        while (i < n) {
            const ch = css[i];
            if (ch === '/' && css[i + 1] === '*') {
                pushCssSegment(preludeParts, css.slice(chunkStart, i));
                const end = skipCssComment(css, i);
                const comment = css.slice(i, end);
                if (comment.startsWith('/*!')) {
                    legalComments.push(comment);
                }
                i = end;
                chunkStart = i;
                continue;
            }
            if (ch === '"' || ch === "'") {
                i = skipCssString(css, i);
                continue;
            }
            if (ch === '\\') {
                i += i + 1 < n ? 2 : 1;
                continue;
            }
            const urlEnd = trySkipUnquotedCssUrl(css, i);
            if (urlEnd !== -1) {
                i = urlEnd;
                continue;
            }
            if (ch === '(') paren++;
            else if (ch === ')') paren = Math.max(0, paren - 1);
            else if (ch === '[') bracket++;
            else if (ch === ']') bracket = Math.max(0, bracket - 1);
            else if ((ch === '{' || ch === ';') && paren === 0 && bracket === 0) {
                break;
            } else if (ch === '}' && paren === 0 && bracket === 0) {
                throw new Error(`Unexpected '}' in ${context}.`);
            }
            i++;
        }

        pushCssSegment(preludeParts, css.slice(chunkStart, i));
        const prelude = preludeParts.join('').trim();
        if (i >= n) {
            throw new Error(`Unexpected end of CSS in ${context}: ${prelude}`);
        }
        if (css[i] === ';') {
            if (!prelude.startsWith('@')) {
                throw new Error(`Unexpected top-level CSS statement in ${context}: ${prelude};`);
            }
            nodes.push({ type: 'at-statement', text: `${prelude};` });
            i++;
            continue;
        }

        const closeIdx = findMatchingCssBrace(css, i);
        const body = css.slice(i + 1, closeIdx);
        i = closeIdx + 1;

        if (prelude.startsWith('@')) {
            const atName = prelude.split(/[\s(]/, 1)[0].toLowerCase();
            if (CSS_GROUP_AT_RULES.has(atName)) {
                nodes.push({
                    type: 'at-group',
                    prelude,
                    children: parseCssRules(body, legalComments, prelude),
                });
            } else {
                nodes.push({
                    type: 'at-decls',
                    prelude,
                    declarations: parseCssDeclarations(body, legalComments, prelude),
                });
            }
        } else {
            nodes.push({
                type: 'rule',
                selector: prelude,
                declarations: parseCssDeclarations(body, legalComments, prelude),
            });
        }
    }
    return nodes;
}

function collectUsedCustomVars(nodes, used) {
    for (const node of nodes) {
        if (node.type === 'at-group') {
            collectUsedCustomVars(node.children, used);
        } else if (node.type === 'rule' || node.type === 'at-decls') {
            for (const decl of node.declarations) {
                if (/^--m\d+$/.test(decl.prop)) {
                    used.add(decl.prop);
                }
                for (const match of decl.value.matchAll(/--m\d+\b/g)) {
                    used.add(match[0]);
                }
            }
        }
    }
}

function selectorTargetsHtmlOrRoot(selector) {
    const stripped = selector.replace(/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'/g, '""');
    return /(?:^|[\s,+>~(|])html(?=$|[\s,.:#[>+~)])/i.test(stripped)
        || /(?<![:\\]):root(?=$|[\s,.:#[>+~)])/i.test(stripped);
}

function isSafeCustomPropertyValue(val) {
    const trimmed = val.trim();
    if (!trimmed) return false;
    if (/^(?:inherit|initial|unset|revert|revert-layer)$/i.test(trimmed)) {
        return false;
    }
    const stripped = trimmed.replace(/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'/g, '""');
    if (/(?<![a-zA-Z0-9_-])(?:var|tint|shade)\s*\(/i.test(stripped)) {
        return false;
    }
    return true;
}

function splitCssSelectorList(selector) {
    const parts = [];
    let paren = 0;
    let bracket = 0;
    let start = 0;
    const n = selector.length;
    for (let i = 0; i < n; i++) {
        const ch = selector[i];
        if (ch === '"' || ch === "'") {
            i = skipCssString(selector, i) - 1;
            continue;
        }
        if (ch === '\\') {
            if (i + 1 < n) i++;
            continue;
        }
        if (ch === '(') paren++;
        else if (ch === ')') paren = Math.max(0, paren - 1);
        else if (ch === '[') bracket++;
        else if (ch === ']') bracket = Math.max(0, bracket - 1);
        else if (ch === ',' && paren === 0 && bracket === 0) {
            const part = selector.slice(start, i).trim();
            if (part) parts.push(part);
            start = i + 1;
        }
    }
    const tail = selector.slice(start).trim();
    if (tail) parts.push(tail);
    return parts;
}

function scopeSelectorForDarkTheme(selector) {
    const scoped = [];
    for (const sel of splitCssSelectorList(selector)) {
        const startsWithBody = /^body(?=$|[\s.#:[>+~])/i.test(sel);
        const rest = startsWithBody ? sel.slice(4) : sel;
        for (const prefix of DARK_BODY_PREFIXES) {
            scoped.push(startsWithBody ? `${prefix}${rest}` : `${prefix} ${sel}`);
        }
    }
    return scoped.join(',\n');
}

function deduplicateCssNodes(lightNodes, darkNodes, context, internVar, inKeyframes = false) {
    if (lightNodes.length !== darkNodes.length) {
        throw new Error(
            `Mol* theme CSS rule count mismatch in ${context}: light has ${lightNodes.length}, dark has ${darkNodes.length}.`,
        );
    }
    const items = [];
    for (let idx = 0; idx < lightNodes.length; idx++) {
        const l = lightNodes[idx];
        const d = darkNodes[idx];
        if (l.type !== d.type) {
            throw new Error(
                `Mol* theme CSS node type mismatch in ${context}[${idx}]: light is ${l.type}, dark is ${d.type}.`,
            );
        }
        if (l.type === 'at-statement') {
            if (l.text !== d.text) {
                throw new Error(
                    `Mol* theme CSS at-rule mismatch in ${context}[${idx}]: "${l.text}" vs "${d.text}".`,
                );
            }
            items.push({ kind: 'statement', text: l.text });
            continue;
        }
        if (l.type === 'at-group') {
            if (l.prelude !== d.prelude) {
                throw new Error(
                    `Mol* theme CSS at-rule prelude mismatch in ${context}[${idx}]: "${l.prelude}" vs "${d.prelude}".`,
                );
            }
            const atName = l.prelude.split(/[\s(]/, 1)[0].toLowerCase();
            const childInKeyframes = inKeyframes || /^@(?:-webkit-|-moz-|-o-)?keyframes$/.test(atName);
            const inner = deduplicateCssNodes(l.children, d.children, l.prelude, internVar, childInKeyframes);
            items.push({
                kind: 'rule',
                text: `${l.prelude} {\n${inner.map(item => item.text).join('\n')}\n}`,
            });
            continue;
        }

        const lightHead = l.type === 'rule' ? l.selector : l.prelude;
        const darkHead = d.type === 'rule' ? d.selector : d.prelude;
        if (lightHead !== darkHead) {
            throw new Error(
                `Mol* theme CSS selector mismatch in ${context}[${idx}]: "${lightHead}" vs "${darkHead}".`,
            );
        }
        if (l.declarations.length !== d.declarations.length) {
            throw new Error(
                `Mol* theme CSS declaration count mismatch in "${lightHead}": light has ${l.declarations.length}, dark has ${d.declarations.length}.`,
            );
        }
        const declLines = [];
        const darkOverrideLines = [];
        const overriddenProps = new Set();
        for (let j = 0; j < l.declarations.length; j++) {
            const ld = l.declarations[j];
            const dd = d.declarations[j];
            if (ld.prop !== dd.prop) {
                throw new Error(
                    `Mol* theme CSS property mismatch in "${lightHead}" at declaration ${j}: "${ld.prop}" vs "${dd.prop}".`,
                );
            }
            if (ld.important !== dd.important) {
                throw new Error(
                    `Mol* theme CSS !important mismatch in "${lightHead}" for property "${ld.prop}".`,
                );
            }
            const suffix = ld.important ? ' !important' : '';
            const propKey = ld.prop.startsWith('--') ? ld.prop : ld.prop.toLowerCase();
            if (ld.value === dd.value) {
                declLines.push(`  ${ld.prop}: ${ld.value}${suffix};`);
                if (overriddenProps.has(propKey)) {
                    darkOverrideLines.push(`  ${dd.prop}: ${dd.value}${suffix};`);
                }
            } else {
                if (l.type === 'at-decls') {
                    throw new Error(
                        `Cannot deduplicate differing declarations inside "${lightHead}" for property "${ld.prop}".`,
                    );
                }
                if (!inKeyframes && selectorTargetsHtmlOrRoot(lightHead)) {
                    throw new Error(
                        `Cannot deduplicate differing declarations on root/html selector "${lightHead}" for property "${ld.prop}" (body.vscode-dark cannot override <html>/:root rules).`,
                    );
                }
                if (!ld.value || !dd.value) {
                    throw new Error(
                        `Cannot deduplicate empty CSS value in "${lightHead}" for property "${ld.prop}".`,
                    );
                }
                if (isSafeCustomPropertyValue(ld.value) && isSafeCustomPropertyValue(dd.value)) {
                    const varName = internVar(ld.value, dd.value);
                    declLines.push(`  ${ld.prop}: var(${varName})${suffix};`);
                    if (overriddenProps.has(propKey)) {
                        darkOverrideLines.push(`  ${dd.prop}: ${dd.value}${suffix};`);
                    }
                } else {
                    if (inKeyframes) {
                        throw new Error(
                            `Cannot deduplicate non-custom-property-safe declaration inside "${context}" ("${lightHead}") for property "${ld.prop}".`,
                        );
                    }
                    declLines.push(`  ${ld.prop}: ${ld.value}${suffix};`);
                    darkOverrideLines.push(`  ${dd.prop}: ${dd.value}${suffix};`);
                    overriddenProps.add(propKey);
                }
            }
        }
        items.push({
            kind: 'rule',
            text: `${lightHead} {\n${declLines.join('\n')}\n}`,
        });
        if (darkOverrideLines.length > 0) {
            items.push({
                kind: 'rule',
                text: `${scopeSelectorForDarkTheme(lightHead)} {\n${darkOverrideLines.join('\n')}\n}`,
            });
        }
    }
    return items;
}

/**
 * Losslessly combines Mol*'s light and dark theme stylesheets into a single stylesheet
 * backed by CSS custom properties (`--m0`, `--m1`, ...) switched via VS Code's
 * `body.vscode-dark` / `body.vscode-high-contrast` classes.
 *
 * Normalizes both inputs with esbuild, verifies identical rule/selector/property
 * structure in lockstep (throwing a build error on any structural mismatch), preserves
 * `/*! ... *\/` license banners, and minifies the resulting stylesheet via esbuild.
 */
export async function deduplicateMolstarThemeCss(lightCss, darkCss, { minify = true } = {}) {
    if (typeof lightCss !== 'string' || typeof darkCss !== 'string') {
        throw new TypeError('deduplicateMolstarThemeCss expects light and dark CSS strings.');
    }

    const [lightNorm, darkNorm] = await Promise.all([
        esbuild.transform(lightCss, { loader: 'css', minify: false, legalComments: 'inline' }),
        esbuild.transform(darkCss, { loader: 'css', minify: false, legalComments: 'inline' }),
    ]);

    const lightLegal = [];
    const darkLegal = [];
    const lightAst = parseCssRules(lightNorm.code, lightLegal, 'light.css');
    const darkAst = parseCssRules(darkNorm.code, darkLegal, 'dark.css');

    const usedVars = new Set();
    collectUsedCustomVars(lightAst, usedVars);
    collectUsedCustomVars(darkAst, usedVars);

    const varByPair = new Map();
    const vars = [];
    let nextVarIndex = 0;
    const internVar = (lightValue, darkValue) => {
        const key = `${lightValue}\0${darkValue}`;
        let name = varByPair.get(key);
        if (!name) {
            do {
                name = `--m${nextVarIndex++}`;
            } while (usedVars.has(name));
            usedVars.add(name);
            varByPair.set(key, name);
            vars.push({ name, light: lightValue, dark: darkValue });
        }
        return name;
    };

    const items = deduplicateCssNodes(lightAst, darkAst, 'stylesheet', internVar);

    const charsetLines = [];
    const leadingAtLines = [];
    const bodyLines = [];
    let sawRule = false;
    for (const item of items) {
        if (!sawRule && item.kind === 'statement') {
            if (/^@charset\b/i.test(item.text)) {
                charsetLines.push(item.text);
            } else {
                leadingAtLines.push(item.text);
            }
        } else {
            sawRule = true;
            bodyLines.push(item.text);
        }
    }

    const legalComments = [...new Set([...lightLegal, ...darkLegal])];
    const sep = minify ? ':' : ': ';
    const themeBlocks = vars.length > 0
        ? [
            `:root {\n${vars.map(v => `  ${v.name}${sep}${v.light};`).join('\n')}\n}`,
            `${DARK_THEME_SELECTOR} {\n${vars.map(v => `  ${v.name}${sep}${v.dark};`).join('\n')}\n}`,
        ]
        : [];

    const combined = [
        ...charsetLines,
        ...legalComments,
        ...leadingAtLines,
        ...themeBlocks,
        ...bodyLines,
    ].join('\n');

    const output = await esbuild.transform(combined, {
        loader: 'css',
        minify,
        legalComments: 'inline',
    });
    return output.code;
}

