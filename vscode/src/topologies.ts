// Host-side topology loaders for GROMACS .tpr (via Python/MDAnalysis or gmx) and .top (with #include).
import { Buffer } from 'node:buffer';
import { execFile, spawn } from 'node:child_process';
import { constants } from 'node:fs';
import { access, mkdtemp, readFile, rm } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import { delimiter, join, resolve } from 'node:path';
import { promisify } from 'node:util';
import { packTopology } from '../../js/codec.ts';
import { compileGromacsTop } from './top.ts';

const execFileAsync = promisify(execFile);
const MAX_TPR_STDOUT_BYTES = 0x7fff0000;
const MAX_TPR_STDERR_BYTES = 8192;

export const PYTHON_TPR_SNIPPET = `
import json, os, re, struct, sys
cwd = os.path.abspath(os.getcwd())
sys.path[:] = [p for p in sys.path if p not in ('', '.') and os.path.abspath(p) != cwd]
try:
    import numpy as np
except ImportError:
    sys.exit(2)

want_coords = '--no-coords' not in sys.argv[2:]
tpr_path = sys.argv[1]

_ELEMS = (
    '',
    'H','HE','LI','BE','B','C','N','O','F','NE',
    'NA','MG','AL','SI','P','S','CL','AR','K','CA',
    'SC','TI','V','CR','MN','FE','CO','NI','CU','ZN',
    'GA','GE','AS','SE','BR','KR','RB','SR','Y','ZR',
    'NB','MO','TC','RU','RH','PD','AG','CD','IN','SN',
    'SB','TE','I','XE','CS','BA','LA','CE','PR','ND',
    'PM','SM','EU','GD','TB','DY','HO','ER','TM','YB',
    'LU','HF','TA','W','RE','OS','IR','PT','AU','HG',
    'TL','PB','BI','PO','AT','RN','FR','RA','AC','TH',
    'PA','U','NP','PU','AM','CM','BK','CF','ES','FM',
    'MD','NO','LR','RF','DB','SG','BH','HS','MT','DS',
    'RG','CN','NH','FL','MC','LV','TS','OG',
)
_MASSES = np.array([
    0.0,
    1.008,4.0026,6.94,9.0122,10.81,12.011,14.007,15.999,18.998,20.18,
    22.99,24.305,26.982,28.085,30.974,32.06,35.45,39.948,39.098,40.078,
    44.956,47.867,50.942,51.996,54.938,55.845,58.933,58.693,63.546,65.38,
    69.723,72.63,74.922,78.971,79.904,83.798,85.468,87.62,88.906,91.224,
    92.906,95.95,98.0,101.07,102.91,106.42,107.87,112.41,114.82,118.71,
    121.76,127.6,126.9,131.29,132.91,137.33,138.91,140.12,140.91,144.24,
    145.0,150.36,151.96,157.25,158.93,162.5,164.93,167.26,168.93,173.05,
    174.97,178.49,180.95,183.84,186.21,190.23,192.22,195.08,196.97,200.59,
    204.38,207.2,208.98,209.0,210.0,222.0,223.0,226.0,227.0,232.04,
    231.04,238.03,237.0,244.0,243.0,247.0,247.0,251.0,252.0,257.0,
    258.0,259.0,266.0,267.0,268.0,269.0,270.0,277.0,278.0,281.0,
    282.0,285.0,286.0,289.0,290.0,293.0,294.0,294.0,
], dtype=np.float64)
_VIRTUAL = frozenset(('DUMMY', 'VS'))
_HMR_H_RE = re.compile(r'^[0-9]*H')
_LEADING_ALPHA_RE = re.compile(r'^[A-Z]+')
_UNITED_C_TYPE_RE = re.compile(r'^(?:CH[0-4]R?|CS[12]|CR1|LP[23])$')
_MARTINI_SC_NAME_RE = re.compile(r'^SC[0-9]+$')
_SC_ION_RES_RE = re.compile(r'^SC[0-9]*[+-][0-9]*$')
_MARTINI_BEAD_NAME_RE = re.compile(r'^(?:BB|R[0-9]+|GL[0-9]+|PO4|NC3|NH3|ROH|C[0-9]+[AB]|D[0-9]+[AB]|W)$')
_MARTINI_TYPE_RE = re.compile(r'^(?:[ST]?[PNCQ](?:[0-6][A-Z0-9]*|DA|A|D)|[ST]?X[1-4][A-Z0-9]*)$')
_MARTINI_RES = frozenset((
    'CHOL', 'DPPC', 'DOPC', 'POPC', 'POPE', 'DOPE', 'POPG', 'POPS',
    'DLPC', 'DMPC', 'DSPC', 'W', 'PW',
))
_STANDARD_BIO_RES = frozenset((
    'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
    'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL',
    'SEC', 'PYL', 'MSE', 'HID', 'HIE', 'HIP', 'HSD', 'HSE', 'HSP',
    'CYX', 'CYM', 'ASH', 'GLH', 'LYN', 'ARN', 'GLUP', 'ASPP', 'LSN',
    'SEP', 'TPO', 'PTR', 'PCA', 'HYP', 'ACE', 'NME', 'NMA', 'NH2', 'FOR', 'CT3', 'UNK', 'CRO',
    'DA', 'DT', 'DG', 'DC', 'DI', 'DU',
    'DA5', 'DT5', 'DG5', 'DC5', 'DI5', 'DU5', 'DA3', 'DT3', 'DG3', 'DC3', 'DI3', 'DU3',
    'DADE', 'DTHY', 'DGUA', 'DCYT',
    'A', 'U', 'G', 'C', 'I', 'T', 'N', 'DN',
    'RA', 'RU', 'RG', 'RC', 'RI',
    'RA5', 'RU5', 'RG5', 'RC5', 'RI5', 'RA3', 'RU3', 'RG3', 'RC3', 'RI3',
    'A5', 'U5', 'G5', 'C5', 'A3', 'U3', 'G3', 'C3',
    'ADE', 'URA', 'GUA', 'CYT', 'THY',
))
_MARTINI_SC_RES = _MARTINI_RES | _STANDARD_BIO_RES
_HMR_TWO_LETTER_SYMBOLS = frozenset((
    'CA', 'CL', 'CO', 'CR', 'CS', 'CU', 'CD', 'CE',
    'NA', 'NI', 'NB', 'ND', 'NE',
    'OS',
    'SE', 'SI', 'SR', 'SN', 'SB', 'SC',
    'PB', 'PD', 'PT', 'PR', 'PM', 'PO', 'PU', 'PA',
))
_WATER_RES = frozenset((
    'SOL', 'WAT', 'HOH', 'H2O', 'DOD', 'TIP', 'TIP3', 'TIP3P', 'SPC', 'SPCE',
    'TIP4', 'TIP4P', 'TIP4PEW', 'OPC', 'TIP5', 'TIP5P',
))

def _safe_str_arr(values):
    arr = np.asarray(values)
    if arr.dtype.kind == 'O':
        return np.array([
            '' if v is None else (v.decode('utf-8', 'replace') if isinstance(v, (bytes, bytearray)) else str(v))
            for v in arr.tolist()
        ], dtype=str)
    if arr.dtype.kind == 'S':
        return np.char.decode(arr, 'utf-8', 'replace')
    return np.asarray(arr, dtype=str)

def _clean_str_arr(values):
    u, inv = np.unique(_safe_str_arr(values), return_inverse=True)
    c = np.array([s.replace('\\x00', '').strip() for s in u.tolist()], dtype=str)
    return c[inv]

def _elem_from_mass(m):
    if not np.isfinite(m) or m <= 0.0:
        return ''
    diffs = np.abs(_MASSES[1:] - m)
    z = int(np.argmin(diffs)) + 1
    tol = 0.35 if z >= 20 else 0.2
    return _ELEMS[z] if diffs[z - 1] <= tol else ''

def _elem_from_mass_guarded(nm, res, atype, m):
    if not np.isfinite(m) or m < 0.0:
        return ''
    nm_u = nm.replace('\\x00', '').strip().upper()
    res_u = res.replace('\\x00', '').strip().upper()
    type_u = atype.replace('\\x00', '').strip().upper()
    has_pos_mass = m > 0.0
    is_martini_mass = has_pos_mass and (
        abs(m - 45.0) < 0.03
        or abs(m - 36.0) < 0.1
        or abs(m - 54.0) < 0.1
        or abs(m - 72.0) < 0.1
    )
    is_martini_water = (
        nm_u == 'W'
        and res_u in ('W', 'PW')
        and (not has_pos_mass or 32.0 <= m <= 78.0)
    )
    is_martini_sc = (
        bool(_MARTINI_SC_NAME_RE.match(nm_u))
        and res_u != 'SC'
        and not _SC_ION_RES_RE.match(res_u)
        and not (has_pos_mass and abs(m - 44.956) < 0.025)
        and (not has_pos_mass or 32.0 <= m <= 78.0)
        and (
            res_u in _MARTINI_SC_RES
            or bool(type_u and _MARTINI_TYPE_RE.match(type_u))
        )
    )
    if (
        nm_u == 'BB'
        or is_martini_water
        or is_martini_sc
        or (is_martini_mass and (
            bool(_MARTINI_BEAD_NAME_RE.match(nm_u))
            or res_u in _MARTINI_RES
            or bool(type_u and _MARTINI_TYPE_RE.match(type_u))
        ))
    ):
        return 'X'
    if not has_pos_mass:
        return ''
    if (
        (type_u and _UNITED_C_TYPE_RE.match(type_u) and 12.0 <= m <= 16.5)
        or (nm_u.startswith('C') and (
            abs(m - 13.019) < 0.05
            or abs(m - 14.027) < 0.015
            or abs(m - 15.035) < 0.05
        ))
    ):
        return 'C'
    if (
        _HMR_H_RE.match(nm_u)
        and not (nm_u == 'HE' and res_u in ('HE', 'HEL') and abs(m - 4.0026) < 0.01)
        and m <= 4.5
    ):
        return 'H'
    if (
        (nm_u in ('OW', 'OH2') or (nm_u == 'O' and res_u in _WATER_RES))
        and 8.0 <= m <= 16.5
    ):
        return 'O'
    alpha_m = _LEADING_ALPHA_RE.match(nm_u)
    if alpha_m:
        alpha_prefix = alpha_m.group(0)
        if alpha_prefix not in _HMR_TWO_LETTER_SYMBOLS or res_u in _STANDARD_BIO_RES:
            first = alpha_prefix[0]
            if first == 'C' and 8.5 <= m <= 12.5:
                return 'C'
            if first == 'N' and 10.5 <= m <= 14.5:
                return 'N'
            if first == 'O' and 11.5 <= m <= 16.5:
                return 'O'
            if first == 'S' and 28.0 <= m <= 32.5:
                return 'S'
            if first == 'P' and 27.0 <= m <= 31.5:
                return 'P'
    return _elem_from_mass(m)

def _resolve_elements(n, names, raw_elems, masses, resnames=None, raw_types=None):
    if raw_elems is not None and len(raw_elems) == n:
        u, inv = np.unique(_safe_str_arr(raw_elems), return_inverse=True)
        tab = np.array([
            'X' if s.replace('\\x00', '').strip().upper() in _VIRTUAL else s.replace('\\x00', '').strip().upper()
            for s in u.tolist()
        ], dtype=str)
        elems = tab[inv]
        if np.all(elems != ''):
            return elems
    else:
        elems = np.full(n, '', dtype='<U4')

    missing = elems == ''
    if masses is not None and len(masses) == n:
        m_arr = np.asarray(masses, dtype=np.float64)
        zero_mask = missing & (m_arr == 0.0)
        if np.any(zero_mask):
            if elems.dtype.itemsize < 16:
                elems = elems.astype('<U4')
            elems[zero_mask] = 'X'
            missing = elems == ''
        if np.any(missing):
            miss_idx = np.flatnonzero(missing)
            u_n, inv_n = np.unique(_safe_str_arr(names)[miss_idx], return_inverse=True)
            if resnames is not None and len(resnames) == n:
                u_r, inv_r = np.unique(_safe_str_arr(resnames)[miss_idx], return_inverse=True)
            else:
                u_r = np.array([''], dtype=str)
                inv_r = np.zeros(len(miss_idx), dtype=np.intp)
            if raw_types is not None and len(raw_types) == n:
                u_t, inv_t = np.unique(_safe_str_arr(raw_types)[miss_idx], return_inverse=True)
            else:
                u_t = np.array([''], dtype=str)
                inv_t = np.zeros(len(miss_idx), dtype=np.intp)
            u_m, inv_m = np.unique(m_arr[miss_idx], return_inverse=True)
            sig = np.column_stack((inv_n, inv_r, inv_t, inv_m))
            u_sig, inv_sig = np.unique(sig, axis=0, return_inverse=True)
            u_n_l = u_n.tolist()
            u_r_l = u_r.tolist()
            u_t_l = u_t.tolist()
            u_m_l = u_m.tolist()
            m_tab = np.array([
                _elem_from_mass_guarded(u_n_l[row[0]], u_r_l[row[1]], u_t_l[row[2]], float(u_m_l[row[3]]))
                for row in u_sig.tolist()
            ], dtype='<U4')
            inferred = m_tab[inv_sig.ravel()]
            if np.any(inferred != ''):
                if elems.dtype.itemsize < 16:
                    elems = elems.astype('<U4')
                hit = inferred != ''
                elems[miss_idx[hit]] = inferred[hit]
                missing = elems == ''

    if np.any(missing):
        try:
            try:
                from MDAnalysis.guesser.default_guesser import DefaultGuesser
                _guess_elem = DefaultGuesser(None).guess_atom_element
            except ImportError:
                from MDAnalysis.topology.guessers import guess_atom_element as _guess_elem
            miss_idx = np.flatnonzero(missing)
            u_n, inv_n = np.unique(_safe_str_arr(names)[miss_idx], return_inverse=True)
            g_tab = np.array([
                (lambda sym: 'X' if sym in _VIRTUAL else sym)(
                    str(_guess_elem(nm.strip() or 'X')).strip().upper()
                )
                for nm in u_n.tolist()
            ], dtype='<U4')
            if elems.dtype.itemsize < 16:
                elems = elems.astype('<U4')
            elems[miss_idx] = g_tab[inv_n]
        except Exception:
            pass
    return elems

def _merge_chains(n, raw_chains, raw_segids):
    chains = _clean_str_arr(raw_chains) if raw_chains is not None and len(raw_chains) == n else None
    if chains is not None and np.all(chains != ''):
        return chains
    segids = _clean_str_arr(raw_segids) if raw_segids is not None and len(raw_segids) == n else None
    if segids is not None:
        segids = np.where(segids == 'SYSTEM', '', segids)
    if chains is not None and segids is not None:
        merged = np.where(chains != '', chains, segids)
    else:
        merged = chains if chains is not None else segids
    return merged if merged is not None and np.any(merged != '') else None

def _encode_str_col(values, fallback):
    arr = _safe_str_arr(values)
    uniq, inv = np.unique(arr, return_inverse=True)
    cleaned = [s.replace('\\x00', '').strip() or fallback for s in uniq.tolist()]
    if len(cleaned) <= 1:
        return [cleaned[0] if cleaned else fallback], None
    sorted_u = sorted(set(cleaned))
    if len(sorted_u) <= 1:
        return sorted_u, None
    slot = {s: i for i, s in enumerate(sorted_u)}
    remap = np.array([slot[s] for s in cleaned], dtype=np.uint32)
    codes = remap[inv]
    m = len(sorted_u) - 1
    dt = '<u1' if m <= 0xff else ('<u2' if m <= 0xffff else '<u4')
    code_key = 'u1' if m <= 0xff else ('u2' if m <= 0xffff else 'u4')
    return sorted_u, (code_key, np.ascontiguousarray(codes, dtype=dt))

def _encode_uint_col(arr):
    arr = np.asarray(arr, dtype=np.int64)
    mn, mx = int(arr.min()), int(arr.max())
    if mn == mx:
        return mn, None
    dt = '<u1' if mx <= 0xff else ('<u2' if mx <= 0xffff else '<u4')
    k = 'u1' if mx <= 0xff else ('u2' if mx <= 0xffff else 'u4')
    return None, (k, np.ascontiguousarray(arr, dtype=dt))

def _encode_int_col(arr):
    arr = np.asarray(arr, dtype=np.int64)
    mn, mx = int(arr.min()), int(arr.max())
    if mn == mx:
        return mn, None
    if mn >= -32768 and mx <= 32767:
        return None, ('i2', np.ascontiguousarray(arr, dtype='<i2'))
    return None, ('i4', np.ascontiguousarray(arr, dtype='<i4'))

raw_chains = None
raw_segids = None
raw_elems = None
raw_types = None
masses = None
raw_bonds = np.empty((0, 2), dtype=np.int64)
coords = b''

if not want_coords:
    try:
        from MDAnalysis.topology.TPRParser import TPRParser
    except ImportError:
        sys.exit(2)
    try:
        top = TPRParser(tpr_path).parse()
    except Exception as err:
        sys.stderr.write(f'{type(err).__name__}: {err}\\n')
        sys.exit(3)
    n = int(top.n_atoms)
    names = top.names.values
    a2r = top.tt.atoms2residues(np.arange(n, dtype=np.intp))
    resnames = top.resnames.values[a2r]
    resids = top.resids.values[a2r]
    resindices = a2r
    if hasattr(top, 'elements'):
        raw_elems = top.elements.values
    if hasattr(top, 'types'):
        raw_types = top.types.values
    if hasattr(top, 'masses'):
        masses = top.masses.values
    if hasattr(top, 'chainIDs') and len(top.chainIDs.values) == n:
        raw_chains = top.chainIDs.values
    if hasattr(top, 'segids'):
        r2s = top.tt.residues2segments(a2r)
        raw_segids = top.segids.values[r2s]
    if hasattr(top, 'bonds') and len(top.bonds.values) > 0:
        raw_bonds = np.asarray(top.bonds.values, dtype=np.int64)
else:
    try:
        import MDAnalysis as mda
    except ImportError:
        sys.exit(2)
    try:
        u = mda.Universe(tpr_path)
    except Exception as err:
        sys.stderr.write(f'{type(err).__name__}: {err}\\n')
        sys.exit(3)
    atoms = u.atoms
    n = len(atoms)
    names = atoms.names
    resnames = atoms.resnames
    resids = atoms.resids
    resindices = atoms.resindices
    try:
        raw_elems = atoms.elements
    except Exception:
        raw_elems = None
    try:
        raw_types = atoms.types
    except Exception:
        raw_types = None
    try:
        masses = atoms.masses
    except Exception:
        masses = None
    try:
        raw_chains = atoms.chainIDs
    except Exception:
        raw_chains = None
    try:
        raw_segids = atoms.segids
    except Exception:
        raw_segids = None
    try:
        top_bonds = atoms.bonds
        if len(top_bonds) > 0:
            pairs = np.asarray(top_bonds.to_indices(), dtype=np.int64)
            guessed = getattr(top_bonds, '_guessed', None)
            if guessed is not None:
                mask = ~np.asarray(guessed, dtype=bool)
                pairs = pairs[mask]
            raw_bonds = pairs
    except Exception:
        pass
    try:
        pos = np.asarray(atoms.positions, dtype='<f4')
        if pos.shape == (n, 3) and np.all(np.isfinite(pos)):
            coords = np.ascontiguousarray(pos.T).tobytes(order='C')
    except Exception:
        coords = b''

if n <= 0:
    sys.stderr.write('ValueError: TPR file contains no atoms.\\n')
    sys.exit(3)

elems = _resolve_elements(n, names, raw_elems, masses, resnames, raw_types)
chains = _merge_chains(n, raw_chains, raw_segids)

strings = {}
scalars = {}
columns = {}

t, c = _encode_str_col(names, 'X')
strings['atom_names'] = t
if c: columns['atom_name'] = c

t, c = _encode_str_col(resnames, 'UNL')
strings['comp_ids'] = t
if c: columns['comp_id'] = c

t, c = _encode_str_col(elems, '')
strings['elements'] = t
if c: columns['element'] = c

if chains is not None:
    t, c = _encode_str_col(chains, '')
    if not (c is None and t == ['']):
        strings['chain_ids'] = t
        if c: columns['chain_id'] = c

sc, c = _encode_int_col(resids)
if c: columns['seq_id'] = c
elif sc is not None: scalars['seq_id'] = sc

sc, c = _encode_uint_col(resindices)
if c: columns['residue_index'] = c
elif sc is not None: scalars['residue_index'] = sc

bond_count = 0
if len(raw_bonds) > 0:
    a = raw_bonds[:, 0]
    b = raw_bonds[:, 1]
    valid = (a != b) & (a >= 0) & (b >= 0) & (a < n) & (b < n)
    a, b = a[valid], b[valid]
    if len(a) > 0:
        lo = np.minimum(a, b)
        hi = np.maximum(a, b)
        keys = lo.astype(np.int64) * n + hi.astype(np.int64)
        _, uniq_idx = np.unique(keys, return_index=True)
        if len(uniq_idx) < len(lo):
            uniq_idx.sort()
            lo = lo[uniq_idx]
            hi = hi[uniq_idx]
        bond_count = len(lo)
        mx = n - 1
        dt = '<u1' if mx <= 0xff else ('<u2' if mx <= 0xffff else '<u4')
        k = 'u1' if mx <= 0xff else ('u2' if mx <= 0xffff else 'u4')
        columns['bond_atom_a'] = (k, np.ascontiguousarray(lo, dtype=dt))
        columns['bond_atom_b'] = (k, np.ascontiguousarray(hi, dtype=dt))

chunks = []
col_specs = {}
body_len = 0
for cname, (dt_code, arr) in columns.items():
    raw = arr.tobytes()
    col_specs[cname] = {'dtype': dt_code, 'offset': body_len, 'byte_length': len(raw)}
    chunks.append(raw)
    pad = (-len(raw)) & 3
    if pad: chunks.append(b'\\x00' * pad)
    body_len += len(raw) + pad

hdr_obj = {
    'atom_count': int(n),
    'bond_count': int(bond_count),
    'strings': strings,
    'scalars': scalars,
    'columns': col_specs,
}
if bond_count > 0:
    hdr_obj['bonds_complete'] = True
hdr_bytes = json.dumps(hdr_obj, separators=(',', ':')).encode('utf-8')
hpad = (-len(hdr_bytes)) & 3
if hpad: hdr_bytes += b' ' * hpad

payload = struct.pack('<4sII', b'AMTP', 1, len(hdr_bytes)) + hdr_bytes + b''.join(chunks)
sys.stdout.buffer.write(struct.pack('<III', 1, n, len(payload)))
sys.stdout.buffer.write(payload)
if coords:
    sys.stdout.buffer.write(coords)
`;

export interface TprLoadOptions {
    pythonPath?: string;
    vscodePythonPath?: string;
    gmxPath?: string;
    workspaceDirs?: readonly string[];
    includeCoordinates?: boolean;
    trusted?: boolean;
    signal?: AbortSignal;
}

export interface LoadedTpr {
    readonly model: { readonly data: Uint8Array; readonly format: string; readonly binary: boolean };
    readonly atomCount: number;
    readonly coordinates: Float32Array | null;
}

async function isExecutable(filePath: string): Promise<boolean> {
    try {
        await access(filePath, constants.X_OK);
        return true;
    } catch {
        return false;
    }
}

function pythonCandidates(options: TprLoadOptions): string[] {
    const out = new Set<string>();
    const binSubdir = process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python';
    if (options.pythonPath) out.add(options.pythonPath);
    if (options.vscodePythonPath) out.add(options.vscodePythonPath);

    if (options.trusted !== false) {
        for (const ws of options.workspaceDirs ?? []) {
            out.add(join(ws, '.venv', binSubdir));
        }
    }
    if (process.env.VIRTUAL_ENV) out.add(join(process.env.VIRTUAL_ENV, binSubdir));
    if (process.env.CONDA_PREFIX) out.add(join(process.env.CONDA_PREFIX, binSubdir));

    const home = homedir();
    for (const prefix of ['miniforge3', 'mambaforge', 'miniconda3', 'anaconda3']) {
        out.add(join(home, prefix, binSubdir));
    }
    for (const pathDir of (process.env.PATH ?? '').split(delimiter).filter(Boolean)) {
        out.add(join(pathDir, process.platform === 'win32' ? 'python.exe' : 'python3'));
        out.add(join(pathDir, process.platform === 'win32' ? 'python.exe' : 'python'));
    }
    if (process.platform !== 'win32') {
        out.add('/opt/homebrew/bin/python3');
        out.add('/usr/local/bin/python3');
    }
    return [...out];
}

function gmxCandidates(options: TprLoadOptions): string[] {
    const out = new Set<string>();
    if (options.gmxPath) out.add(options.gmxPath);
    if (process.env.CONDA_PREFIX) {
        out.add(join(process.env.CONDA_PREFIX, process.platform === 'win32' ? 'Library/bin/gmx.exe' : 'bin/gmx'));
    }
    for (const pathDir of (process.env.PATH ?? '').split(delimiter).filter(Boolean)) {
        for (const bin of ['gmx', 'gmx_mpi', 'gmx_d']) {
            out.add(join(pathDir, process.platform === 'win32' ? `${bin}.exe` : bin));
        }
    }
    if (process.platform !== 'win32') {
        for (const fixed of [
            '/opt/homebrew/bin/gmx',
            '/usr/local/gromacs/bin/gmx',
            '/usr/local/bin/gmx',
            '/usr/bin/gmx',
        ]) {
            out.add(fixed);
        }
    }
    return [...out];
}

function sanitizedSubprocessEnv(): NodeJS.ProcessEnv {
    const env: NodeJS.ProcessEnv = { ...process.env, PYTHONSAFEPATH: '1', PYTHONNOUSERSITE: '0' };
    delete env.PYTHONPATH;
    delete env.PYTHONSTARTUP;
    return env;
}

function runProcessBinaryStdout(
    cmd: string,
    args: readonly string[],
    timeoutMs: number,
    signal?: AbortSignal,
): Promise<{ code: number | null; stdout: Buffer; stderr: string }> {
    return new Promise((resolvePromise, rejectPromise) => {
        if (signal?.aborted) {
            rejectPromise(new Error('TPR load aborted.'));
            return;
        }
        const child = spawn(cmd, args, {
            stdio: ['ignore', 'pipe', 'pipe'],
            cwd: tmpdir(),
            env: sanitizedSubprocessEnv(),
        });
        const chunks: Buffer[] = [];
        const errChunks: Buffer[] = [];
        let total = 0;
        let errTotal = 0;
        let settled = false;
        const onAbort = () => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            child.kill();
            rejectPromise(new Error('TPR load aborted.'));
        };
        signal?.addEventListener('abort', onAbort, { once: true });
        const finish = (fn: () => void) => {
            if (settled) return;
            settled = true;
            clearTimeout(timer);
            signal?.removeEventListener('abort', onAbort);
            fn();
        };
        const timer = setTimeout(() => {
            finish(() => {
                child.kill();
                rejectPromise(new Error(`Timed out reading TPR via ${cmd}.`));
            });
        }, timeoutMs);

        child.stdout.on('data', (chunk: Buffer) => {
            total += chunk.byteLength;
            if (total > MAX_TPR_STDOUT_BYTES) {
                finish(() => {
                    child.kill();
                    rejectPromise(new Error('TPR topology output exceeded maximum buffer size.'));
                });
                return;
            }
            chunks.push(chunk);
        });
        child.stderr.on('data', (chunk: Buffer) => {
            if (errTotal >= MAX_TPR_STDERR_BYTES) return;
            const take = Math.min(chunk.byteLength, MAX_TPR_STDERR_BYTES - errTotal);
            errChunks.push(take === chunk.byteLength ? chunk : chunk.subarray(0, take));
            errTotal += take;
        });
        child.on('error', err => finish(() => rejectPromise(err)));
        child.on('close', code => finish(() => resolvePromise({
            code,
            stdout: Buffer.concat(chunks, total),
            stderr: Buffer.concat(errChunks, errTotal).toString('utf8'),
        })));
    });
}

let cachedMdaPython: string | null = null;

function packJsonTopology(atomCount: number, rawJson: Uint8Array): Uint8Array {
    const parsed = JSON.parse(new TextDecoder().decode(rawJson)) as {
        atom_names: string[];
        comp_ids: string[];
        elements?: string[];
        chain_ids?: string[];
        seq_ids: number[];
        residue_indices: number[];
        bonds?: [number, number][];
    };
    const rawBonds = parsed.bonds ?? [];
    const bondA = new Uint32Array(rawBonds.length);
    const bondB = new Uint32Array(rawBonds.length);
    let kept = 0;
    for (const [a, b] of rawBonds) {
        if (a !== b && a >= 0 && b >= 0 && a < atomCount && b < atomCount) {
            bondA[kept] = a < b ? a : b;
            bondB[kept] = a < b ? b : a;
            kept++;
        }
    }
    return packTopology({
        atomCount,
        atomNames: parsed.atom_names,
        compIds: parsed.comp_ids,
        elements: parsed.elements && parsed.elements.length === atomCount ? parsed.elements : undefined,
        chainIds: parsed.chain_ids && parsed.chain_ids.length === atomCount ? parsed.chain_ids : undefined,
        seqIds: Int32Array.from(parsed.seq_ids),
        residueIndices: Uint32Array.from(parsed.residue_indices),
        bondAtomA: kept > 0 ? bondA.subarray(0, kept) : undefined,
        bondAtomB: kept > 0 ? bondB.subarray(0, kept) : undefined,
        bondsComplete: kept > 0 ? true : undefined,
    });
}

async function tryLoadTprViaMda(
    tprPath: string,
    options: TprLoadOptions,
): Promise<{ loaded: LoadedTpr | null; formatError: string | null }> {
    const base = pythonCandidates(options);
    const ordered = new Set<string>();
    if (options.pythonPath) ordered.add(options.pythonPath);
    if (cachedMdaPython) ordered.add(cachedMdaPython);
    for (const candidate of base) ordered.add(candidate);
    const args = options.includeCoordinates === false
        ? ['-c', PYTHON_TPR_SNIPPET, tprPath, '--no-coords']
        : ['-c', PYTHON_TPR_SNIPPET, tprPath];

    let formatError: string | null = null;
    for (const python of ordered) {
        if (options.signal?.aborted) throw new Error('TPR load aborted.');
        if (!await isExecutable(python)) continue;
        try {
            const { code, stdout, stderr } = await runProcessBinaryStdout(python, args, 60_000, options.signal);
            if (code === 3) {
                cachedMdaPython = python;
                const detail = stderr.trim().split(/\r?\n/).filter(Boolean).at(-1)
                    || 'Unsupported or unreadable GROMACS .tpr file.';
                formatError = detail;
                break;
            }
            if (code !== 0 || stdout.byteLength < 12) continue;
            const dv = new DataView(stdout.buffer, stdout.byteOffset, stdout.byteLength);
            const mode = dv.getUint32(0, true);
            const atomCount = dv.getUint32(4, true);
            const payloadLen = dv.getUint32(8, true);
            if (12 + payloadLen > stdout.byteLength || (mode !== 1 && mode !== 2)) continue;
            const payloadSlice = new Uint8Array(
                stdout.buffer.slice(stdout.byteOffset + 12, stdout.byteOffset + 12 + payloadLen),
            );
            const amtp = mode === 1 ? payloadSlice : packJsonTopology(atomCount, payloadSlice);
            const remBytes = stdout.byteLength - (12 + payloadLen);
            let coordinates: Float32Array | null = null;
            if (remBytes === atomCount * 12) {
                coordinates = new Float32Array(
                    stdout.buffer.slice(stdout.byteOffset + 12 + payloadLen, stdout.byteOffset + 12 + payloadLen + remBytes),
                );
            }
            cachedMdaPython = python;
            return {
                loaded: {
                    model: { data: amtp, format: 'anymol-topology', binary: true },
                    atomCount,
                    coordinates,
                },
                formatError: null,
            };
        } catch (err) {
            if (options.signal?.aborted) throw err;
            // Try next Python interpreter.
        }
    }
    return { loaded: null, formatError };
}

async function tryLoadTprViaGmx(tprPath: string, options: TprLoadOptions): Promise<LoadedTpr | null> {
    for (const gmx of gmxCandidates(options)) {
        if (options.signal?.aborted) throw new Error('TPR load aborted.');
        if (!await isExecutable(gmx)) continue;
        const scratch = await mkdtemp(join(tmpdir(), 'anymol-tpr-'));
        try {
            const outGro = resolve(scratch, 'model.gro');
            await execFileAsync(
                gmx,
                ['editconf', '-f', tprPath, '-o', outGro, '-quiet'],
                { timeout: 60_000, cwd: scratch, signal: options.signal },
            );
            const groBytes = await readFile(outGro);
            const head = new TextDecoder().decode(groBytes.subarray(0, Math.min(256, groBytes.byteLength)));
            const secondLine = head.split(/\r?\n/)[1]?.trim() ?? '';
            const atomCount = Number.parseInt(secondLine, 10);
            if (!Number.isFinite(atomCount) || atomCount <= 0) continue;
            return {
                model: { data: new Uint8Array(groBytes), format: 'gro', binary: false },
                atomCount,
                coordinates: null,
            };
        } catch (err) {
            if (options.signal?.aborted) throw err;
            // Try next gmx binary.
        } finally {
            await rm(scratch, { recursive: true, force: true });
        }
    }
    return null;
}

export async function loadGromacsTpr(tprPath: string, options: TprLoadOptions = {}): Promise<LoadedTpr> {
    if (options.trusted === false) {
        throw new Error(
            'Opening GROMACS .tpr files is disabled in untrusted workspaces because it runs external Python or GROMACS tools.',
        );
    }
    const absTprPath = resolve(tprPath);
    const viaMda = await tryLoadTprViaMda(absTprPath, options);
    if (viaMda.loaded) return viaMda.loaded;

    const viaGmx = await tryLoadTprViaGmx(absTprPath, options);
    if (viaGmx) return viaGmx;

    if (viaMda.formatError) {
        throw new Error(`Failed to read GROMACS .tpr file: ${viaMda.formatError}`);
    }

    throw new Error(
        "Opening GROMACS .tpr files requires either GROMACS ('gmx' on PATH or 'anymol.gmxPath') "
        + "or Python with MDAnalysis ('anymol.pythonPath').",
    );
}

export async function compileStreamingTopology(
    filePath: string,
    publicFormat: 'top' | 'tpr',
    options: TprLoadOptions & { expectedAtomCount?: number } = {},
): Promise<{ data: Uint8Array; format: string; binary: boolean }> {
    if (publicFormat === 'top') {
        const compiled = await compileGromacsTop(filePath, {
            expectedAtomCount: options.expectedAtomCount,
        });
        return { data: compiled.data, format: 'anymol-topology', binary: true };
    }
    const loaded = await loadGromacsTpr(filePath, { ...options, includeCoordinates: false });
    return loaded.model;
}
