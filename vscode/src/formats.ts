// File format classification, candidate pairing, PDB ID validation, and CSS color parsing.
import { FORMAT_BY_SUFFIX } from '../../js/codec.ts';
import type { FileRole, FormatRule } from '../../js/codec.ts';

export { FORMAT_BY_SUFFIX };
export type { FileRole, FormatRule };

export const EXTENSION_ONLY_SUFFIXES: Readonly<Record<string, FormatRule>> = {
    '.tpr': { role: 'structure', publicFormat: 'tpr', parserFormat: 'tpr', binary: true },
};

const DIALOG_ONLY_SUFFIXES: Readonly<Record<string, FormatRule>> = {
    '.lammpstrj': { role: 'trajectory', publicFormat: 'lammpstrj', parserFormat: 'lammpstrj', binary: false },
};

export const MODEL_DIALOG_EXTENSIONS = [
    'tpr', 'psf', 'prmtop', 'parm7', 'top',
    'pdb', 'ent', 'cif', 'mmcif', 'mcif', 'bcif',
    'gro', 'mol2', 'sdf', 'sd', 'mol', 'xyz', 'pqr', 'pdbqt',
] as const;

export const TRAJECTORY_DIALOG_EXTENSIONS = [
    'xtc', 'dcd', 'trr', 'nc', 'nctraj', 'lammpstrj',
] as const;

const PDB_ID = /^(?:[0-9][a-z0-9]{3}|pdb_[0-9a-z]{8})$/;

export interface FileInfo {
    readonly name: string;
    readonly stem: string;
    readonly suffix: string;
    readonly role: FileRole;
    readonly publicFormat: string;
    readonly format: string;
    readonly binary: boolean;
    readonly text: boolean;
}

export interface RankedCandidate {
    readonly name: string;
    readonly stemMatch: boolean;
    readonly role: FileRole;
}

export function basename(pathOrName: string): string {
    const slash = Math.max(pathOrName.lastIndexOf('/'), pathOrName.lastIndexOf('\\'));
    return slash >= 0 ? pathOrName.slice(slash + 1) : pathOrName;
}

export function classifyPath(
    pathOrName: string,
    { allowDialogFormats = false }: { allowDialogFormats?: boolean } = {},
): FileInfo | null {
    const name = basename(pathOrName);
    const dot = name.lastIndexOf('.');
    if (dot <= 0 || dot === name.length - 1) return null;
    const suffix = name.slice(dot).toLowerCase();
    const matched = FORMAT_BY_SUFFIX[suffix]
        ?? EXTENSION_ONLY_SUFFIXES[suffix]
        ?? (allowDialogFormats ? DIALOG_ONLY_SUFFIXES[suffix] : undefined);
    if (!matched) return null;
    return {
        name,
        stem: name.slice(0, dot).toLowerCase(),
        suffix,
        role: matched.role,
        publicFormat: matched.publicFormat,
        format: matched.parserFormat,
        binary: matched.binary,
        text: !matched.binary,
    };
}

export function normalizePdbId(input: string): string | null {
    const normalized = input.trim().toLowerCase();
    return PDB_ID.test(normalized) ? normalized : null;
}

export function validatePdbIdInput(input: string): string | null {
    if (!input.trim()) return 'Enter a PDB ID such as 5g53 or pdb_00001qyn.';
    return normalizePdbId(input)
        ? null
        : "Expected a 4-character PDB ID (e.g. '5g53') or extended ID (e.g. 'pdb_00001qyn').";
}

export function rankSiblingCandidates(
    primaryPath: string,
    siblingNames: readonly string[],
    missing: 'model' | 'trajectory',
): RankedCandidate[] {
    const primaryName = basename(primaryPath);
    const dot = primaryName.lastIndexOf('.');
    const primaryStem = (dot > 0 ? primaryName.slice(0, dot) : primaryName).toLowerCase();
    const matches: RankedCandidate[] = [];

    for (const entry of siblingNames) {
        if (entry === primaryName) continue;
        const info = classifyPath(entry, { allowDialogFormats: missing === 'trajectory' });
        if (!info) continue;
        const accepts = missing === 'trajectory'
            ? info.role === 'trajectory'
            : info.role === 'topology' || info.role === 'structure';
        if (!accepts) continue;
        matches.push({
            name: info.name,
            stemMatch: Boolean(primaryStem) && info.stem === primaryStem,
            role: info.role,
        });
    }

    matches.sort((a, b) => {
        if (a.stemMatch !== b.stemMatch) return a.stemMatch ? -1 : 1;
        if (missing === 'model') {
            const rankA = a.name.toLowerCase().endsWith('.tpr') || a.role === 'topology' ? 0 : 1;
            const rankB = b.name.toLowerCase().endsWith('.tpr') || b.role === 'topology' ? 0 : 1;
            if (rankA !== rankB) return rankA - rankB;
        }
        return a.name.localeCompare(b.name, undefined, { numeric: true, sensitivity: 'base' });
    });
    return matches;
}

export function parseCssColor(value: string): number | null {
    const text = value.trim();
    if (!text) return null;
    if (text.startsWith('#')) {
        const hex = text.slice(1);
        if (/^[0-9a-f]{3,4}$/i.test(hex)) {
            const r = parseInt(hex[0] + hex[0], 16);
            const g = parseInt(hex[1] + hex[1], 16);
            const b = parseInt(hex[2] + hex[2], 16);
            return (r << 16) | (g << 8) | b;
        }
        if (/^[0-9a-f]{6}(?:[0-9a-f]{2})?$/i.test(hex)) {
            return parseInt(hex.slice(0, 6), 16);
        }
        return null;
    }
    if (/^0x[0-9a-f]{6}$/i.test(text)) {
        return parseInt(text.slice(2), 16);
    }
    const rgb = /^rgba?\(\s*(\d{1,3})\s*[, ]\s*(\d{1,3})\s*[, ]\s*(\d{1,3})(?:\s*[,/]\s*[\d.]+%?)?\s*\)$/i.exec(text);
    if (rgb) {
        const channels = [Number(rgb[1]), Number(rgb[2]), Number(rgb[3])];
        if (channels.every(channel => channel >= 0 && channel <= 255)) {
            return (channels[0] << 16) | (channels[1] << 8) | channels[2];
        }
    }
    return null;
}
