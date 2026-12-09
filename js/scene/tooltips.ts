// Hover labels for the tooltip entries Python sends.
import type { LociLabelProvider } from 'molstar/lib/mol-plugin-state/manager/loci-label';
import type { Expression } from 'molstar/lib/mol-script/language/expression';
import { getFirstLocationFromLoci, selectionExpression, selectionMatcher } from './selections.ts';
import type { TooltipEntry } from '../types.ts';

/** Escape text for Mol*'s HTML labels, keeping its line breaks. */
export function escapeTooltipHtml(value: unknown) {
    return String(value)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;')
        .replace(/\r\n|\r|\n/g, '</br>');
}

const SAFE_MOLSTAR_TAG_RE = /^<(?:\/?(?:b|i|sub|sup|small|br)|br\s*\/|small\s+style='margin-left:\s*4px')>$/;

/**
 * Escape any HTML angle brackets in a Mol* highlight label except the exact
 * formatting tags Mol*'s own built-in label formatters emit.
 */
export function sanitizeHighlightHtml(label: string): string {
    if (!label.includes('<') && !label.includes('>')) return label;
    let out = '';
    let i = 0;
    while (i < label.length) {
        const ch = label[i];
        if (ch === '<') {
            const close = label.indexOf('>', i + 1);
            if (close !== -1) {
                const candidate = label.slice(i, close + 1);
                if (SAFE_MOLSTAR_TAG_RE.test(candidate)) {
                    out += candidate;
                    i = close + 1;
                    continue;
                }
            }
            out += '&lt;';
            i++;
        } else if (ch === '>') {
            out += '&gt;';
            i++;
        } else {
            out += ch;
            i++;
        }
    }
    return out;
}

/**
 * Return a label provider showing each distinct text whose selection matches the
 * hovered atom, or null when no entry has text. Throws `SelectionScriptError` for a
 * script Mol* cannot translate.
 */
export function createTooltipProvider(
    tooltips: TooltipEntry[],
    expressions?: (Expression | null)[],
): LociLabelProvider | null {
    const entries = tooltips
        .map((entry, index) => ({
            entry,
            expression: expressions ? expressions[index] : (entry ? selectionExpression(entry.selection) : null),
        }))
        .filter(({ entry }) => entry && typeof entry.text === 'string' && entry.text.trim() !== '')
        .map(({ entry, expression }) => ({
            text: escapeTooltipHtml(entry.text),
            matches: selectionMatcher(entry.selection, expression),
        }));

    if (entries.length === 0) return null;

    return {
        label(loci) {
            const location = getFirstLocationFromLoci(loci);
            if (!location) return;

            const labels = [];
            const seen = new Set();
            for (const entry of entries) {
                if (!entry.matches(location)) continue;
                if (seen.has(entry.text)) continue;
                seen.add(entry.text);
                labels.push(entry.text);
            }

            if (labels.length === 0) return;
            return labels.join('</br>');
        },
        priority: 200,
    };
}
