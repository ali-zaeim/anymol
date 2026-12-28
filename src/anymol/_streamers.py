"""Pure-Python out-of-core random-access trajectory streamers.

Provides zero-dependency stdlib streamers for GROMACS XTC (1995/2023), CHARMM/NAMD DCD,
GROMACS TRR, AMBER NetCDF v3 (with optional NetCDF-4/HDF5 fallback), and LAMMPS dump
trajectories. XTC streams raw single-frame bytes directly to the browser decoder
(zero Python decompression), while DCD/TRR/NetCDF/LAMMPS stream planar float32 frames.
"""

from __future__ import annotations

import array
import atexit
import collections
import math
import os
import pathlib
import stat
import struct
import sys
import threading
import weakref
from typing import Any, NamedTuple, Optional

_fcntl: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

_MAX_ATOMS = 10_000_000
_MAX_INDEX_CACHE = 64
_MAX_NETCDF_HEADER_BYTES = 16 * 1024 * 1024
_HEADER_SCAN_WINDOW_BYTES = 64 * 1024
_LAMMPS_SCAN_CHUNK_BYTES = 1024 * 1024
_TRR_HEADER_PROBE_BYTES = 320
_MAX_FLOAT32 = 3.4028234663852886e38

_HOST_LITTLE_ENDIAN = sys.byteorder == "little"
_HAS_PREAD = hasattr(os, "pread")
_O_NONBLOCK: int = getattr(os, "O_NONBLOCK", 0)
_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_BINARY", 0) | _O_NONBLOCK

_XTC_MAGIC_1995 = 1995
_XTC_MAGIC_2023 = 2023
_XTC_FIRST_IDX = 9
_XTC_MAX_SMALLIDX = 72
_TRR_MAGIC = 1993

_TIMESTEP_NEEDLE = b"ITEM: TIMESTEP"

_CACHE_LOCK = threading.Lock()
_INDEX_CACHE: collections.OrderedDict[tuple[str, str, int, int], Any] = (
    collections.OrderedDict()
)

_LIVE_LOCK = threading.Lock()
_LIVE_STREAMERS: weakref.WeakSet[LocalTrajectoryStreamer] = weakref.WeakSet()


def _try_numpy() -> Any:
    """Return the `numpy` module if available without importing it at module load."""
    if "numpy" in sys.modules:
        return sys.modules["numpy"]
    try:
        import numpy as np_mod
    except ImportError:
        return None
    return np_mod


def _cache_get(key: tuple[str, str, int, int]) -> Any:
    with _CACHE_LOCK:
        value = _INDEX_CACHE.get(key)
        if value is not None:
            _INDEX_CACHE.move_to_end(key)
        return value


def _cache_put(key: tuple[str, str, int, int], value: Any) -> None:
    with _CACHE_LOCK:
        _INDEX_CACHE[key] = value
        _INDEX_CACHE.move_to_end(key)
        while len(_INDEX_CACHE) > _MAX_INDEX_CACHE:
            _INDEX_CACHE.popitem(last=False)


def clear_index_cache() -> None:
    """Clear the bounded in-memory trajectory frame-offset LRU cache."""
    with _CACHE_LOCK:
        _INDEX_CACHE.clear()


def _close_all_live_streamers() -> None:
    with _LIVE_LOCK:
        live = list(_LIVE_STREAMERS)
    for streamer in live:
        try:
            streamer.close()
        except Exception:
            pass


atexit.register(_close_all_live_streamers)


def _open_pread_exact(fd: int, offset: int, length: int) -> bytes:
    """Read up to `length` bytes from `fd` at `offset` during single-threaded open."""
    if length <= 0:
        return b""
    if _HAS_PREAD:
        first = os.pread(fd, length, offset)
        if len(first) == length or not first:
            return first
        out = bytearray(first)
        pos = offset + len(first)
        while len(out) < length:
            chunk = os.pread(fd, length - len(out), pos)
            if not chunk:
                break
            out.extend(chunk)
            pos += len(chunk)
        return bytes(out)
    os.lseek(fd, offset, os.SEEK_SET)
    first = os.read(fd, length)
    if len(first) == length or not first:
        return first
    out = bytearray(first)
    while len(out) < length:
        chunk = os.read(fd, length - len(out))
        if not chunk:
            break
        out.extend(chunk)
    return bytes(out)


def _decode_interleaved_planar_f32(
    raw: bytes | bytearray | memoryview,
    atom_count: int,
    *,
    endian: str,
    double_precision: bool,
    scale: float = 1.0,
    offset: float = 0.0,
) -> bytes | memoryview:
    """Decode interleaved (N, 3) float32/float64 bytes into planar <f4 (3, N) bytes."""
    np = _try_numpy()
    if np is not None:
        dtype = f"{endian}f8" if double_precision else f"{endian}f4"
        arr = np.frombuffer(raw, dtype=dtype).reshape(atom_count, 3)
        out = np.empty((3, atom_count), dtype="<f4")
        if scale == 1.0 and offset == 0.0:
            np.copyto(out, arr.T, casting="unsafe")
        elif offset == 0.0:
            scaled = arr.T.astype(np.float64, copy=False) * float(scale)
            np.copyto(out, scaled, casting="unsafe")
        else:
            scaled = arr.T.astype(np.float64, copy=False) * float(scale) + float(offset)
            np.copyto(out, scaled, casting="unsafe")
        return memoryview(out).cast("B")

    src = array.array("d" if double_precision else "f")
    src.frombytes(raw)
    if (endian == "<") != _HOST_LITTLE_ENDIAN:
        src.byteswap()
    if scale == 1.0 and offset == 0.0:
        if double_precision:
            out_arr = array.array("f", src[0::3])
            out_arr.extend(src[1::3])
            out_arr.extend(src[2::3])
        else:
            out_arr = src[0::3]
            out_arr.extend(src[1::3])
            out_arr.extend(src[2::3])
    elif offset == 0.0:
        mul = float(scale).__mul__
        out_arr = array.array("f", map(mul, src[0::3]))
        out_arr.extend(map(mul, src[1::3]))
        out_arr.extend(map(mul, src[2::3]))
    else:
        s = float(scale)
        b = float(offset)
        out_arr = array.array("f", (v * s + b for v in src[0::3]))
        out_arr.extend(v * s + b for v in src[1::3])
        out_arr.extend(v * s + b for v in src[2::3])
    if not _HOST_LITTLE_ENDIAN:
        out_arr.byteswap()
    return out_arr.tobytes()


def _validate_cell(
    a: float,
    b: float,
    c: float,
    alpha: float,
    beta: float,
    gamma: float,
) -> Optional[tuple[float, float, float, float, float, float]]:
    """Return validated `(a, b, c, alpha_deg, beta_deg, gamma_deg)` or None."""
    if not (
        math.isfinite(a)
        and math.isfinite(b)
        and math.isfinite(c)
        and math.isfinite(alpha)
        and math.isfinite(beta)
        and math.isfinite(gamma)
    ):
        return None
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        return None
    if not (0.0 < alpha < 180.0 and 0.0 < beta < 180.0 and 0.0 < gamma < 180.0):
        return None
    ca = math.cos(math.radians(alpha))
    cb = math.cos(math.radians(beta))
    cg = math.cos(math.radians(gamma))
    vol_sq = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
    if not math.isfinite(vol_sq) or vol_sq <= 1e-12:
        return None
    return (float(a), float(b), float(c), float(alpha), float(beta), float(gamma))


def _box_matrix_to_cell(
    v_a: tuple[float, float, float],
    v_b: tuple[float, float, float],
    v_c: tuple[float, float, float],
) -> Optional[tuple[float, float, float, float, float, float]]:
    """Convert 3 basis vectors in Å to `(a, b, c, alpha_deg, beta_deg, gamma_deg)`."""
    ax, ay, az = v_a
    bx, by, bz = v_b
    cx, cy, cz = v_c
    if not (
        math.isfinite(ax)
        and math.isfinite(ay)
        and math.isfinite(az)
        and math.isfinite(bx)
        and math.isfinite(by)
        and math.isfinite(bz)
        and math.isfinite(cx)
        and math.isfinite(cy)
        and math.isfinite(cz)
    ):
        return None
    a = math.hypot(ax, ay, az)
    b = math.hypot(bx, by, bz)
    c = math.hypot(cx, cy, cz)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return None
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        return None
    det = ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
    if not math.isfinite(det) or abs(det) <= 1e-6:
        return None
    cos_alpha = max(-1.0, min(1.0, (bx * cx + by * cy + bz * cz) / (b * c)))
    cos_beta = max(-1.0, min(1.0, (ax * cx + ay * cy + az * cz) / (a * c)))
    cos_gamma = max(-1.0, min(1.0, (ax * bx + ay * by + az * bz) / (a * b)))
    return _validate_cell(
        a,
        b,
        c,
        math.degrees(math.acos(cos_alpha)),
        math.degrees(math.acos(cos_beta)),
        math.degrees(math.acos(cos_gamma)),
    )


def _format_cell_header(
    cell: Optional[tuple[float, float, float, float, float, float]],
) -> dict[str, str]:
    if cell is None:
        return {}
    a, b, c, alpha, beta, gamma = cell
    return {
        "X-Anymol-Cell": (f"{a:.9g},{b:.9g},{c:.9g},{alpha:.9g},{beta:.9g},{gamma:.9g}")
    }


class LocalTrajectoryStreamer:
    """Base class for out-of-core local trajectory streamers."""

    thread_isolated: bool = True
    lock_free: bool = _HAS_PREAD
    wire_encoding: str = "float32"

    def __init__(self, fd: Optional[int], atom_count: int, frame_count: int) -> None:
        self._fd: int = -1 if fd is None else fd
        self.atom_count = atom_count
        self.frame_count = frame_count
        self._close_lock = threading.Lock()
        self._close_cond = threading.Condition(self._close_lock)
        self._active_reads: int = 0
        self._closing: bool = False
        self._io_lock = threading.Lock()
        with _LIVE_LOCK:
            _LIVE_STREAMERS.add(self)

    def _acquire_fd(self) -> Optional[int]:
        with self._close_lock:
            if self._closing or self._fd < 0:
                return None
            self._active_reads += 1
            return self._fd

    def _release_fd(self) -> None:
        with self._close_lock:
            self._active_reads -= 1
            if self._active_reads == 0:
                self._close_cond.notify_all()

    def _pread_exact_fd(self, fd: int, offset: int, length: int) -> bytes:
        """Read exactly `length` bytes from an acquired `fd` at `offset`."""
        if length == 0:
            return b""
        if _HAS_PREAD:
            first = os.pread(fd, length, offset)
            if len(first) == length:
                return first
            if not first:
                raise EOFError(f"Unexpected EOF reading trajectory at offset {offset}.")
            buf = bytearray(first)
            pos = offset + len(first)
            while len(buf) < length:
                chunk = os.pread(fd, length - len(buf), pos)
                if not chunk:
                    raise EOFError(
                        f"Unexpected EOF reading trajectory at offset {pos}."
                    )
                buf.extend(chunk)
                pos += len(chunk)
            return bytes(buf)

        with self._io_lock:
            os.lseek(fd, offset, os.SEEK_SET)
            first = os.read(fd, length)
            if len(first) == length:
                return first
            if not first:
                raise EOFError(f"Unexpected EOF reading trajectory at offset {offset}.")
            buf = bytearray(first)
            while len(buf) < length:
                chunk = os.read(fd, length - len(buf))
                if not chunk:
                    raise EOFError(
                        f"Unexpected EOF reading trajectory at offset {offset + len(buf)}."
                    )
                buf.extend(chunk)
            return bytes(buf)

    def _pread_exact(self, offset: int, length: int) -> Optional[bytes]:
        """Read exactly `length` bytes at `offset`; return None if closed."""
        fd = self._acquire_fd()
        if fd is None:
            return None
        try:
            return self._pread_exact_fd(fd, offset, length)
        finally:
            self._release_fd()

    def read_wire_frame(
        self, frame: int
    ) -> Optional[tuple[dict[str, str], bytes | bytearray | memoryview]]:
        raise NotImplementedError

    def read(self, frame: int) -> tuple[dict[str, Any], bytes | bytearray | memoryview]:
        """Read a frame for WebSocket comm transport (encoding metadata + payload)."""
        result = self.read_wire_frame(frame)
        if result is None:
            raise RuntimeError("Trajectory stream is closed.")
        headers, payload = result
        meta: dict[str, Any] = {}
        if self.wire_encoding == "xtc":
            meta["encoding"] = "xtc"
        cell_header = headers.get("X-Anymol-Cell")
        if cell_header:
            meta["cell"] = [float(part) for part in cell_header.split(",")]
        return meta, payload

    def close(self) -> None:
        with self._close_lock:
            self._closing = True
            while self._active_reads > 0:
                self._close_cond.wait()
            fd = self._fd
            self._fd = -1
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# XTC streamer (GROMACS magic 1995 & 2023, zero-decompression wire passthrough)
# ---------------------------------------------------------------------------


def _parse_xtc_frame_length(
    buf: bytes | memoryview, rel: int, avail: int
) -> Optional[tuple[int, int]]:
    """Return `(natoms, frame_len)` for an XTC frame header at `rel`, or None if invalid."""
    if avail < 56:
        return None
    magic, natoms = struct.unpack_from(">ii", buf, rel)
    if magic not in (_XTC_MAGIC_1995, _XTC_MAGIC_2023):
        return None
    if natoms <= 0 or natoms > _MAX_ATOMS:
        return None
    lsize = struct.unpack_from(">i", buf, rel + 52)[0]
    if lsize != natoms:
        return None
    if natoms <= 9:
        return natoms, 56 + natoms * 12

    header_bytes = 96 if magic == _XTC_MAGIC_2023 else 92
    if avail < header_bytes:
        return None
    precision, minx, miny, minz, maxx, maxy, maxz, smallidx = struct.unpack_from(
        ">fiiiiiii", buf, rel + 56
    )
    if (
        not math.isfinite(precision)
        or precision <= 0.0
        or not math.isfinite(10.0 / precision)
        or (10.0 / precision) > _MAX_FLOAT32
    ):
        return None
    if maxx < minx or maxy < miny or maxz < minz:
        return None
    if smallidx < _XTC_FIRST_IDX or smallidx > _XTC_MAX_SMALLIDX:
        return None
    if magic == _XTC_MAGIC_2023:
        bytecnt = struct.unpack_from(">Q", buf, rel + 88)[0]
    else:
        bytecnt = struct.unpack_from(">I", buf, rel + 88)[0]
    frame_len = header_bytes + ((bytecnt + 3) & ~3)
    return natoms, frame_len


class _XtcStreamer(LocalTrajectoryStreamer):
    wire_encoding = "xtc"

    def __init__(
        self,
        fd: int,
        atom_count: int,
        offsets: array.array[int],
        lengths: array.array[int],
    ) -> None:
        super().__init__(fd, atom_count, len(offsets))
        self._offsets = offsets
        self._lengths = lengths

    @classmethod
    def open(
        cls, fd: int, resolved: str, file_size: int, mtime_ns: int
    ) -> Optional[_XtcStreamer]:
        if file_size < 56:
            return None
        cache_key = ("xtc", resolved, file_size, mtime_ns)
        cached = _cache_get(cache_key)
        if cached is not None:
            atom_count, offsets, lengths = cached
            return cls(fd, atom_count, offsets, lengths)

        first_hdr = _open_pread_exact(fd, 0, min(96, file_size))
        parsed0 = _parse_xtc_frame_length(first_hdr, 0, len(first_hdr))
        if parsed0 is None:
            return None
        atom_count, frame0_len = parsed0
        if frame0_len > file_size:
            return None

        offsets = array.array("Q", [0])
        lengths = array.array("Q", [frame0_len])
        offset = frame0_len

        use_window = frame0_len <= 32_768 and offset + 56 <= file_size
        win_buf = b""
        win_start = -1
        win_len = 0

        while offset + 56 <= file_size:
            need = min(96, file_size - offset)
            if use_window:
                if (
                    win_start < 0
                    or offset < win_start
                    or offset + need > win_start + win_len
                ):
                    to_read = min(_HEADER_SCAN_WINDOW_BYTES, file_size - offset)
                    win_buf = _open_pread_exact(fd, offset, to_read)
                    win_start = offset
                    win_len = len(win_buf)
                rel = offset - win_start
                avail = win_len - rel
                buf = win_buf
            else:
                buf = _open_pread_exact(fd, offset, need)
                rel = 0
                avail = len(buf)
            parsed = _parse_xtc_frame_length(buf, rel, avail)
            if parsed is None:
                break
            natoms, frame_len = parsed
            if natoms != atom_count:
                return None
            if offset + frame_len > file_size:
                break
            offsets.append(offset)
            lengths.append(frame_len)
            offset += frame_len

        _cache_put(cache_key, (atom_count, offsets, lengths))
        return cls(fd, atom_count, offsets, lengths)

    def read_wire_frame(
        self, frame: int
    ) -> Optional[tuple[dict[str, str], bytes | bytearray | memoryview]]:
        if not 0 <= frame < self.frame_count:
            raise IndexError(f"Trajectory frame {frame} is out of range.")
        raw = self._pread_exact(self._offsets[frame], self._lengths[frame])
        if raw is None:
            return None
        return {"X-Anymol-Encoding": "xtc"}, raw


# ---------------------------------------------------------------------------
# DCD streamer (O(1) header seek, pure stdlib planar float32)
# ---------------------------------------------------------------------------


def _parse_dcd_cell(
    vals: tuple[float, float, float, float, float, float],
) -> Optional[tuple[float, float, float, float, float, float]]:
    """Parse DCD 6-double unitcell block into `(a, b, c, alpha, beta, gamma)`."""
    if not all(math.isfinite(v) for v in vals):
        return None
    c0, c1, c2, c3, c4, c5 = vals
    # CHARMM / NAMD > 2.5 cosine order: [A, cos(gamma), B, cos(beta), cos(alpha), C]
    if -1.0 <= c1 <= 1.0 and -1.0 <= c3 <= 1.0 and -1.0 <= c4 <= 1.0:
        if c0 <= 0.0 or c2 <= 0.0 or c5 <= 0.0:
            return None
        return _validate_cell(
            c0,
            c2,
            c5,
            90.0 - math.degrees(math.asin(c4)),
            90.0 - math.degrees(math.asin(c3)),
            90.0 - math.degrees(math.asin(c1)),
        )
    if min(c0, c1, c2, c3, c4, c5) < 0.0 or max(c1, c3, c4) > 180.0:
        # New CHARMM symmetric box matrix: [Hxx, Hxy, Hyy, Hxz, Hyz, Hzz]
        return _box_matrix_to_cell((c0, c1, c3), (c1, c2, c4), (c3, c4, c5))
    # NAMD 2.5 direct degrees: [A, gamma, B, beta, alpha, C]
    return _validate_cell(c0, c2, c5, c4, c3, c1)


class _DcdStreamer(LocalTrajectoryStreamer):
    wire_encoding = "float32"

    def __init__(
        self,
        fd: int,
        *,
        atom_count: int,
        frame_count: int,
        endian: str,
        first_frame_offset: int,
        extra_bytes: int,
        frame_stride: int,
    ) -> None:
        super().__init__(fd, atom_count, frame_count)
        self._endian = endian
        self._needs_byteswap = (endian == "<") != _HOST_LITTLE_ENDIAN
        self._first_frame_offset = first_frame_offset
        self._extra_bytes = extra_bytes
        self._has_unitcell = extra_bytes == 56
        self._frame_stride = frame_stride
        self._axis_data_bytes = atom_count * 4
        self._axis_block_bytes = 8 + self._axis_data_bytes
        self._coord_slab_bytes = 3 * self._axis_block_bytes
        self._cell_struct = struct.Struct(f"{endian}i6di")
        self._i32_struct = struct.Struct(f"{endian}i")
        self._2i32_struct = struct.Struct(f"{endian}2i")

    @classmethod
    def open(cls, fd: int, file_size: int) -> Optional[_DcdStreamer]:
        if file_size < 104:
            return None
        head = _open_pread_exact(fd, 0, min(4096, file_size))
        if len(head) < 104:
            return None

        if struct.unpack_from("<i", head, 0)[0] == 84:
            endian = "<"
        elif struct.unpack_from(">i", head, 0)[0] == 84:
            endian = ">"
        else:
            return None

        if head[4:8] != b"CORD":
            return None
        if struct.unpack_from(f"{endian}i", head, 88)[0] != 84:
            return None

        namnf = struct.unpack_from(f"{endian}i", head, 40)[0]
        if namnf != 0:
            return None

        is_charmm = struct.unpack_from(f"{endian}i", head, 84)[0] != 0
        extra_block = is_charmm and struct.unpack_from(f"{endian}i", head, 48)[0] != 0
        four_dims = is_charmm and struct.unpack_from(f"{endian}i", head, 52)[0] == 1

        title_len = struct.unpack_from(f"{endian}i", head, 92)[0]
        if title_len < 0 or title_len > 16 * 1024 * 1024:
            return None

        natom_pos = 100 + title_len
        if natom_pos + 12 <= len(head):
            if struct.unpack_from(f"{endian}i", head, 96 + title_len)[0] != title_len:
                return None
            lead, atom_count, trail = struct.unpack_from(f"{endian}3i", head, natom_pos)
        else:
            if natom_pos + 12 > file_size:
                return None
            tail = _open_pread_exact(fd, natom_pos - 4, 16)
            if len(tail) < 16:
                return None
            end_title, lead, atom_count, trail = struct.unpack_from(
                f"{endian}4i", tail, 0
            )
            if end_title != title_len:
                return None

        if lead != 4 or trail != 4 or atom_count <= 0 or atom_count > _MAX_ATOMS:
            return None

        first_frame_offset = natom_pos + 12
        extra_bytes = 0
        if extra_block:
            if first_frame_offset + 8 > file_size:
                return None
            m = _open_pread_exact(fd, first_frame_offset, 4)
            if len(m) < 4:
                return None
            extra_len = struct.unpack_from(f"{endian}i", m, 0)[0]
            if extra_len < 0 or extra_len > 1024 * 1024:
                return None
            extra_bytes = 4 + extra_len + 4
            if first_frame_offset + extra_bytes > file_size:
                return None
            end_m = _open_pread_exact(fd, first_frame_offset + 4 + extra_len, 4)
            if (
                len(end_m) < 4
                or struct.unpack_from(f"{endian}i", end_m, 0)[0] != extra_len
            ):
                return None

        axis_data_bytes = atom_count * 4
        coord_slab_bytes = 3 * (8 + axis_data_bytes)
        if first_frame_offset + extra_bytes + coord_slab_bytes > file_size:
            return None
        first_coord_marker = _open_pread_exact(fd, first_frame_offset + extra_bytes, 4)
        if (
            len(first_coord_marker) < 4
            or struct.unpack_from(f"{endian}i", first_coord_marker, 0)[0]
            != axis_data_bytes
        ):
            return None

        four_dim_bytes = 0
        if four_dims:
            fd_pos = first_frame_offset + extra_bytes + coord_slab_bytes
            if fd_pos + 8 > file_size:
                return None
            m4 = _open_pread_exact(fd, fd_pos, 4)
            if len(m4) < 4:
                return None
            four_dim_len = struct.unpack_from(f"{endian}i", m4, 0)[0]
            if four_dim_len < 0 or four_dim_len > _MAX_ATOMS * 4:
                return None
            four_dim_bytes = 4 + four_dim_len + 4

        frame_stride = extra_bytes + coord_slab_bytes + four_dim_bytes
        if frame_stride <= 0 or file_size < first_frame_offset:
            return None
        frame_count = (file_size - first_frame_offset) // frame_stride
        if frame_count <= 0:
            return None

        return cls(
            fd,
            atom_count=atom_count,
            frame_count=frame_count,
            endian=endian,
            first_frame_offset=first_frame_offset,
            extra_bytes=extra_bytes,
            frame_stride=frame_stride,
        )

    def read_wire_frame(
        self, frame: int
    ) -> Optional[tuple[dict[str, str], bytes | bytearray | memoryview]]:
        if not 0 <= frame < self.frame_count:
            raise IndexError(f"Trajectory frame {frame} is out of range.")
        frame_offset = self._first_frame_offset + frame * self._frame_stride
        if self._has_unitcell:
            slab = self._pread_exact(frame_offset, 56 + self._coord_slab_bytes)
            coord_base = 56
        else:
            slab = self._pread_exact(
                frame_offset + self._extra_bytes, self._coord_slab_bytes
            )
            coord_base = 0
        if slab is None:
            return None

        cell = None
        if self._has_unitcell:
            m_pre, c0, c1, c2, c3, c4, c5, m_post = self._cell_struct.unpack_from(
                slab, 0
            )
            if m_pre != 48 or m_post != 48:
                raise ValueError(f"Corrupted DCD unitcell block at frame {frame}.")
            cell = _parse_dcd_cell((c0, c1, c2, c3, c4, c5))

        mv = memoryview(slab)[coord_base:]
        axis = self._axis_data_bytes
        blk = self._axis_block_bytes
        m0 = self._i32_struct.unpack_from(mv, 0)[0]
        m1, m2 = self._2i32_struct.unpack_from(mv, 4 + axis)
        m3, m4 = self._2i32_struct.unpack_from(mv, blk + 4 + axis)
        m5 = self._i32_struct.unpack_from(mv, 2 * blk + 4 + axis)[0]
        if not (m0 == m1 == m2 == m3 == m4 == m5 == axis):
            raise ValueError(f"Corrupted DCD coordinate block at frame {frame}.")

        out = bytearray(3 * axis)
        out[0:axis] = mv[4 : 4 + axis]
        out[axis : 2 * axis] = mv[blk + 4 : blk + 4 + axis]
        out[2 * axis : 3 * axis] = mv[2 * blk + 4 : 2 * blk + 4 + axis]

        headers = _format_cell_header(cell)
        if self._needs_byteswap:
            arr = array.array("f")
            arr.frombytes(out)
            arr.byteswap()
            return headers, arr.tobytes()
        return headers, out


# ---------------------------------------------------------------------------
# TRR streamer (exact header scan at open + LRU cache + compact uniform mode)
# ---------------------------------------------------------------------------


class _TrrHeader(NamedTuple):
    endian: str
    box_offset_in_frame: int
    box_bytes: int
    coord_offset_in_frame: int
    coord_bytes: int
    frame_stride: int
    natoms: int
    double_precision: bool


class _TrrIndex(NamedTuple):
    box_offsets: array.array[int]
    box_bytes: array.array[int]
    coord_offsets: array.array[int]
    coord_bytes: array.array[int]
    double_flags: bytearray
    little_flags: bytearray


def _parse_trr_box(
    raw_box: bytes | memoryview, *, endian: str, double_precision: bool
) -> Optional[tuple[float, float, float, float, float, float]]:
    b = struct.unpack_from(
        f"{endian}9d" if double_precision else f"{endian}9f", raw_box, 0
    )
    return _box_matrix_to_cell(
        (b[0] * 10.0, b[1] * 10.0, b[2] * 10.0),
        (b[3] * 10.0, b[4] * 10.0, b[5] * 10.0),
        (b[6] * 10.0, b[7] * 10.0, b[8] * 10.0),
    )


def _parse_trr_header(buf: bytes | memoryview, avail: int) -> Optional[_TrrHeader]:
    if avail < 64:
        return None
    if struct.unpack_from(">i", buf, 0)[0] == _TRR_MAGIC:
        endian = ">"
    elif struct.unpack_from("<i", buf, 0)[0] == _TRR_MAGIC:
        endian = "<"
    else:
        return None

    version_size = struct.unpack_from(f"{endian}i", buf, 8)[0]
    if version_size < 0 or version_size > 256:
        return None
    padded_version = (version_size + 3) & ~3
    sizes_start = 12 + padded_version
    if sizes_start + 52 > avail:
        return None

    (
        ir_size,
        e_size,
        box_size,
        vir_size,
        pres_size,
        top_size,
        sym_size,
        coord_size,
        velocity_size,
        force_size,
        natoms,
    ) = struct.unpack_from(f"{endian}11i", buf, sizes_start)

    if natoms <= 0 or natoms > _MAX_ATOMS:
        return None
    if (
        min(
            ir_size,
            e_size,
            box_size,
            vir_size,
            pres_size,
            top_size,
            sym_size,
            coord_size,
            velocity_size,
            force_size,
        )
        < 0
    ):
        return None

    n3 = natoms * 3
    if coord_size > 0:
        if coord_size % n3 != 0:
            return None
        float_size = coord_size // n3
    elif box_size > 0:
        if box_size % 9 != 0:
            return None
        float_size = box_size // 9
    elif velocity_size > 0:
        if velocity_size % n3 != 0:
            return None
        float_size = velocity_size // n3
    elif force_size > 0:
        if force_size % n3 != 0:
            return None
        float_size = force_size // n3
    else:
        float_size = 4

    if float_size not in (4, 8):
        return None
    expected_vec = n3 * float_size
    if coord_size not in (0, expected_vec):
        return None
    if velocity_size not in (0, expected_vec):
        return None
    if force_size not in (0, expected_vec):
        return None

    after_header = sizes_start + 52 + 2 * float_size + ir_size + e_size
    coord_offset_in_frame = (
        after_header + box_size + vir_size + pres_size + top_size + sym_size
    )
    frame_stride = coord_offset_in_frame + coord_size + velocity_size + force_size
    if frame_stride <= 0:
        return None
    return _TrrHeader(
        endian=endian,
        box_offset_in_frame=after_header,
        box_bytes=box_size,
        coord_offset_in_frame=coord_offset_in_frame,
        coord_bytes=coord_size,
        frame_stride=frame_stride,
        natoms=natoms,
        double_precision=float_size == 8,
    )


def _scan_trr_file(
    fd: int, file_size: int
) -> Optional[tuple[int, int, Optional[_TrrHeader], Optional[_TrrIndex]]]:
    """Scan all TRR frame headers to determine exact coordinate frame count and layout."""
    probe0 = _open_pread_exact(fd, 0, min(_TRR_HEADER_PROBE_BYTES, file_size))
    hdr0 = _parse_trr_header(probe0, len(probe0))
    if hdr0 is None or hdr0.frame_stride > file_size:
        return None

    use_window = hdr0.frame_stride <= 32_768
    win_buf = b""
    win_start = -1
    win_len = 0

    is_uniform = hdr0.coord_bytes > 0
    uniform_count = 1 if is_uniform else 0
    atom_count = hdr0.natoms if hdr0.coord_bytes > 0 else 0
    box_offsets = array.array("Q")
    box_bytes = array.array("I")
    coord_offsets = array.array("Q")
    coord_bytes = array.array("I")
    double_flags = bytearray()
    little_flags = bytearray()

    def _materialize_uniform() -> None:
        nonlocal is_uniform
        is_uniform = False
        if uniform_count <= 0:
            return
        dbl = 1 if hdr0.double_precision else 0
        lit = 1 if hdr0.endian == "<" else 0
        stride = hdr0.frame_stride
        b_off = hdr0.box_offset_in_frame
        b_len = hdr0.box_bytes
        c_off = hdr0.coord_offset_in_frame
        c_len = hdr0.coord_bytes
        for idx_i in range(uniform_count):
            base = idx_i * stride
            box_offsets.append(base + b_off)
            box_bytes.append(b_len)
            coord_offsets.append(base + c_off)
            coord_bytes.append(c_len)
        double_flags.extend(bytes([dbl]) * uniform_count)
        little_flags.extend(bytes([lit]) * uniform_count)

    offset = hdr0.frame_stride
    while offset + 64 <= file_size:
        need = min(_TRR_HEADER_PROBE_BYTES, file_size - offset)
        if use_window:
            if (
                win_start < 0
                or offset < win_start
                or offset + need > win_start + win_len
            ):
                to_read = min(_HEADER_SCAN_WINDOW_BYTES, file_size - offset)
                win_buf = _open_pread_exact(fd, offset, to_read)
                win_start = offset
                win_len = len(win_buf)
            rel = offset - win_start
            avail = min(need, win_len - rel)
            if avail < 64:
                break
            hdr = _parse_trr_header(memoryview(win_buf)[rel : rel + avail], avail)
        else:
            probe = _open_pread_exact(fd, offset, need)
            if len(probe) < 64:
                break
            hdr = _parse_trr_header(probe, len(probe))
        if hdr is None:
            break
        next_offset = offset + hdr.frame_stride
        if next_offset > file_size:
            break
        if is_uniform:
            if hdr == hdr0:
                uniform_count += 1
                offset = next_offset
                continue
            _materialize_uniform()
        if hdr.coord_bytes > 0:
            if atom_count == 0:
                atom_count = hdr.natoms
            elif hdr.natoms != atom_count:
                return None
            box_offsets.append(offset + hdr.box_offset_in_frame)
            box_bytes.append(hdr.box_bytes)
            coord_offsets.append(offset + hdr.coord_offset_in_frame)
            coord_bytes.append(hdr.coord_bytes)
            double_flags.append(1 if hdr.double_precision else 0)
            little_flags.append(1 if hdr.endian == "<" else 0)
        offset = next_offset

    if is_uniform:
        if uniform_count <= 0 or atom_count <= 0:
            return None
        return atom_count, uniform_count, hdr0, None
    if not coord_offsets or atom_count <= 0:
        return None
    return (
        atom_count,
        len(coord_offsets),
        None,
        _TrrIndex(
            box_offsets,
            box_bytes,
            coord_offsets,
            coord_bytes,
            double_flags,
            little_flags,
        ),
    )


class _TrrStreamer(LocalTrajectoryStreamer):
    wire_encoding = "float32"

    def __init__(
        self,
        fd: int,
        *,
        atom_count: int,
        frame_count: int,
        uniform: Optional[_TrrHeader] = None,
        index: Optional[_TrrIndex] = None,
    ) -> None:
        super().__init__(fd, atom_count, frame_count)
        self._uniform = uniform
        self._index: Optional[_TrrIndex] = index

    @classmethod
    def open(
        cls, fd: int, resolved: str, file_size: int, mtime_ns: int
    ) -> Optional[_TrrStreamer]:
        if file_size < 64:
            return None
        cache_key = ("trr", resolved, file_size, mtime_ns)
        cached = _cache_get(cache_key)
        if cached is not None:
            atom_count, frame_count, uniform, index = cached
            return cls(
                fd,
                atom_count=atom_count,
                frame_count=frame_count,
                uniform=uniform,
                index=index,
            )

        scanned = _scan_trr_file(fd, file_size)
        if scanned is None:
            return None
        atom_count, frame_count, uniform, index = scanned
        _cache_put(cache_key, scanned)
        return cls(
            fd,
            atom_count=atom_count,
            frame_count=frame_count,
            uniform=uniform,
            index=index,
        )

    def read_wire_frame(
        self, frame: int
    ) -> Optional[tuple[dict[str, str], bytes | bytearray | memoryview]]:
        if not 0 <= frame < self.frame_count:
            raise IndexError(f"Trajectory frame {frame} is out of range.")
        idx = self._index
        if idx is not None:
            box_offset = idx.box_offsets[frame]
            box_len = idx.box_bytes[frame]
            coord_offset = idx.coord_offsets[frame]
            coord_len = idx.coord_bytes[frame]
            endian = "<" if idx.little_flags[frame] else ">"
            double_precision = bool(idx.double_flags[frame])
        else:
            uniform = self._uniform
            assert uniform is not None
            base = frame * uniform.frame_stride
            box_offset = base + uniform.box_offset_in_frame
            box_len = uniform.box_bytes
            coord_offset = base + uniform.coord_offset_in_frame
            coord_len = uniform.coord_bytes
            endian = uniform.endian
            double_precision = uniform.double_precision

        expected_box = 72 if double_precision else 36
        has_box = box_len >= expected_box
        fd = self._acquire_fd()
        if fd is None:
            return None
        try:
            if (
                has_box
                and coord_offset >= box_offset
                and coord_offset - box_offset <= box_len + 4096
            ):
                gap = coord_offset - box_offset
                span = self._pread_exact_fd(fd, box_offset, gap + coord_len)
                mv = memoryview(span)
                raw_box: Optional[bytes | memoryview] = mv[:expected_box]
                raw_coords: bytes | memoryview = mv[gap:]
            else:
                raw_box = (
                    self._pread_exact_fd(fd, box_offset, expected_box)
                    if has_box
                    else None
                )
                raw_coords = self._pread_exact_fd(fd, coord_offset, coord_len)
        finally:
            self._release_fd()

        coords = _decode_interleaved_planar_f32(
            raw_coords,
            self.atom_count,
            endian=endian,
            double_precision=double_precision,
            scale=10.0,
        )
        cell = (
            _parse_trr_box(raw_box, endian=endian, double_precision=double_precision)
            if raw_box is not None
            else None
        )
        return _format_cell_header(cell), coords


# ---------------------------------------------------------------------------
# AMBER NetCDF streamer (v3 CDF\x01 / CDF\x02 + optional HDF5/NetCDF-4 fallback)
# ---------------------------------------------------------------------------


class _NetcdfNeedMore(Exception):
    pass


class _NetcdfCellVar(NamedTuple):
    offset: int
    double_precision: bool
    is_record: bool
    scale_factor: float
    add_offset: float


class _NetcdfHeader(NamedTuple):
    atom_count: int
    frame_count: int
    coord_offset: int
    coord_bytes: int
    stride: int
    double_precision: bool
    scale_factor: float
    add_offset: float
    cell_lengths: Optional[_NetcdfCellVar] = None
    cell_angles: Optional[_NetcdfCellVar] = None


_NC_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 4, 6: 8}
_NC_TYPE_STRUCTS = {1: ">b", 3: ">h", 4: ">i", 5: ">f", 6: ">d"}


def _parse_netcdf_v3_header(fd: int, file_size: int) -> Optional[_NetcdfHeader]:
    if file_size < 16:
        return None
    window = min(65536, file_size)

    while True:
        hdr = _open_pread_exact(fd, 0, window)
        read = len(hdr)
        if read < 16:
            return None
        if hdr[:3] != b"CDF" or hdr[3] not in (1, 2):
            return None
        version = hdr[3]
        pos = 4

        def require(n: int) -> None:
            if n < 0 or pos + n > read:
                raise _NetcdfNeedMore()

        def align4() -> None:
            nonlocal pos
            rem = pos & 3
            if rem:
                pad = 4 - rem
                require(pad)
                pos += pad

        def u32() -> int:
            nonlocal pos
            require(4)
            v = struct.unpack_from(">I", hdr, pos)[0]
            pos += 4
            return v

        def u64() -> int:
            nonlocal pos
            require(8)
            v = struct.unpack_from(">Q", hdr, pos)[0]
            pos += 8
            return v

        def read_str() -> str:
            nonlocal pos
            n = u32()
            require(n)
            text = hdr[pos : pos + n].decode("utf-8", errors="replace")
            pos += n
            align4()
            return text

        def read_attrs(*, capture: bool) -> dict[str, float]:
            nonlocal pos
            tag = u32()
            count = u32()
            attrs: dict[str, float] = {}
            if tag == 0:
                return attrs
            if count > 65536:
                raise ValueError("NetCDF attribute count exceeds safety limit.")
            for _ in range(count):
                aname = read_str()
                atype = u32()
                acount = u32()
                tsize = _NC_TYPE_SIZES.get(atype)
                if tsize is None:
                    raise ValueError(f"Unsupported NetCDF data type: {atype}.")
                nbytes = acount * tsize
                require(nbytes)
                if (
                    capture
                    and aname in ("scale_factor", "add_offset")
                    and acount >= 1
                    and atype in _NC_TYPE_STRUCTS
                ):
                    val = float(
                        struct.unpack_from(_NC_TYPE_STRUCTS[atype], hdr, pos)[0]
                    )
                    if math.isfinite(val):
                        attrs[aname] = val
                pos += nbytes
                align4()
            return attrs

        try:
            header_records = u32()
            dim_tag = u32()
            dim_count = u32()
            dims: list[tuple[str, int]] = []
            record_dim_id = -1
            if dim_tag != 0:
                if dim_count > 65536:
                    return None
                for i in range(dim_count):
                    dname = read_str()
                    dsize = u32()
                    if dsize == 0:
                        record_dim_id = i
                    dims.append((dname, dsize))

            read_attrs(capture=False)

            var_tag = u32()
            var_count = u32()
            if var_tag == 0 or var_count == 0 or var_count > 65536:
                return None

            record_step = 0
            raw_vars: dict[
                str, tuple[int, int, int, list[int], bool, dict[str, float]]
            ] = {}
            for _ in range(var_count):
                vname = read_str()
                ndim = u32()
                if ndim > 64:
                    return None
                vdims = [u32() for _ in range(ndim)]
                vattrs = read_attrs(
                    capture=vname in ("coordinates", "cell_lengths", "cell_angles")
                )
                vtype = u32()
                vsize = u32()
                voffset = u64() if version == 2 else u32()
                is_record = bool(vdims) and vdims[0] == record_dim_id
                if is_record:
                    record_step += vsize
                if vname in ("coordinates", "cell_lengths", "cell_angles"):
                    raw_vars[vname] = (voffset, vsize, vtype, vdims, is_record, vattrs)

            coord_var = raw_vars.get("coordinates")
            if coord_var is None:
                return None
            voffset, _vsize, vtype, vdims, is_record, vattrs = coord_var
            if vtype not in (5, 6):
                return None
            expected_rank = 3 if is_record else 2
            if len(vdims) != expected_rank:
                return None
            atom_dim_idx = vdims[1] if is_record else vdims[0]
            spatial_dim_idx = vdims[2] if is_record else vdims[1]
            if not (0 <= atom_dim_idx < len(dims) and 0 <= spatial_dim_idx < len(dims)):
                return None
            atom_count = dims[atom_dim_idx][1]
            spatial_count = dims[spatial_dim_idx][1]
            if atom_count <= 0 or atom_count > _MAX_ATOMS or spatial_count != 3:
                return None
            if voffset < pos or voffset > file_size:
                return None

            elem_bytes = 8 if vtype == 6 else 4
            coord_bytes = atom_count * 3 * elem_bytes
            stride = max(record_step, coord_bytes) if is_record else coord_bytes
            computed_frames = (
                (file_size - voffset + (stride - coord_bytes)) // stride
                if file_size >= voffset + coord_bytes
                else 0
            )
            if is_record:
                frame_count = (
                    computed_frames
                    if header_records == 0xFFFFFFFF
                    else min(computed_frames, header_records)
                )
            else:
                frame_count = 1 if computed_frames >= 1 else 0
            if frame_count <= 0:
                return None

            def resolve_cell_var(name: str) -> Optional[_NetcdfCellVar]:
                spec = raw_vars.get(name)
                if spec is None:
                    return None
                c_off, _c_sz, c_type, c_dims, c_rec, c_attrs = spec
                if c_type not in (5, 6):
                    return None
                if c_rec:
                    if not is_record or len(c_dims) != 2 or c_dims[0] != record_dim_id:
                        return None
                    dim3 = c_dims[1]
                else:
                    if len(c_dims) != 1:
                        return None
                    dim3 = c_dims[0]
                if not (0 <= dim3 < len(dims)) or dims[dim3][1] != 3:
                    return None
                c_bytes = 24 if c_type == 6 else 12
                last_end = (
                    c_off + ((frame_count - 1) * stride if c_rec else 0) + c_bytes
                )
                if c_off < pos or last_end > file_size:
                    return None
                return _NetcdfCellVar(
                    offset=c_off,
                    double_precision=c_type == 6,
                    is_record=c_rec,
                    scale_factor=c_attrs.get("scale_factor", 1.0),
                    add_offset=c_attrs.get("add_offset", 0.0),
                )

            cell_lengths = resolve_cell_var("cell_lengths")
            cell_angles = (
                resolve_cell_var("cell_angles") if cell_lengths is not None else None
            )

            return _NetcdfHeader(
                atom_count=atom_count,
                frame_count=frame_count,
                coord_offset=voffset,
                coord_bytes=coord_bytes,
                stride=stride,
                double_precision=elem_bytes == 8,
                scale_factor=vattrs.get("scale_factor", 1.0),
                add_offset=vattrs.get("add_offset", 0.0),
                cell_lengths=cell_lengths,
                cell_angles=cell_angles,
            )
        except _NetcdfNeedMore:
            if read < file_size and window < _MAX_NETCDF_HEADER_BYTES:
                window = min(file_size, _MAX_NETCDF_HEADER_BYTES, window * 4)
                continue
            return None
        except ValueError:
            return None


class _NctrajStreamer(LocalTrajectoryStreamer):
    wire_encoding = "float32"

    def __init__(self, fd: int, hdr: _NetcdfHeader) -> None:
        super().__init__(fd, hdr.atom_count, hdr.frame_count)
        self._coord_offset = hdr.coord_offset
        self._coord_bytes = hdr.coord_bytes
        self._stride = hdr.stride
        self._double_precision = hdr.double_precision
        self._scale_factor = hdr.scale_factor
        self._add_offset = hdr.add_offset
        self._cell_lengths = hdr.cell_lengths
        self._cell_angles = hdr.cell_angles

    @classmethod
    def open(
        cls, fd: int, path: pathlib.Path, file_size: int
    ) -> Optional[LocalTrajectoryStreamer]:
        if file_size < 4:
            return None
        magic = _open_pread_exact(fd, 0, 4)
        if magic == b"\x89HDF":
            return _Hdf5NctrajStreamer.open(path)
        hdr = _parse_netcdf_v3_header(fd, file_size)
        if hdr is None:
            return None
        return cls(fd, hdr)

    def _read_cell_vec3_fd(
        self, fd: int, var: _NetcdfCellVar, frame: int
    ) -> tuple[float, float, float]:
        nbytes = 24 if var.double_precision else 12
        pos = var.offset + (frame * self._stride if var.is_record else 0)
        raw = self._pread_exact_fd(fd, pos, nbytes)
        v0, v1, v2 = struct.unpack_from(
            ">3d" if var.double_precision else ">3f", raw, 0
        )
        s = var.scale_factor
        b = var.add_offset
        if s == 1.0 and b == 0.0:
            return float(v0), float(v1), float(v2)
        return float(v0) * s + b, float(v1) * s + b, float(v2) * s + b

    def read_wire_frame(
        self, frame: int
    ) -> Optional[tuple[dict[str, str], bytes | bytearray | memoryview]]:
        if not 0 <= frame < self.frame_count:
            raise IndexError(f"Trajectory frame {frame} is out of range.")
        fd = self._acquire_fd()
        if fd is None:
            return None
        try:
            raw = self._pread_exact_fd(
                fd, self._coord_offset + frame * self._stride, self._coord_bytes
            )
            cell = None
            if self._cell_lengths is not None:
                a, b, c = self._read_cell_vec3_fd(fd, self._cell_lengths, frame)
                if self._cell_angles is not None:
                    alpha, beta, gamma = self._read_cell_vec3_fd(
                        fd, self._cell_angles, frame
                    )
                else:
                    alpha, beta, gamma = 90.0, 90.0, 90.0
                cell = _validate_cell(a, b, c, alpha, beta, gamma)
        finally:
            self._release_fd()
        coords = _decode_interleaved_planar_f32(
            raw,
            self.atom_count,
            endian=">",
            double_precision=self._double_precision,
            scale=self._scale_factor,
            offset=self._add_offset,
        )
        return _format_cell_header(cell), coords


class _Hdf5NctrajStreamer(LocalTrajectoryStreamer):
    """Optional NetCDF-4/HDF5 wrapper backed by MDAnalysis or MDTraj when installed."""

    lock_free = False
    wire_encoding = "float32"

    def __init__(
        self, reader: Any, *, backend: str, atom_count: int, frame_count: int
    ) -> None:
        super().__init__(None, atom_count, frame_count)
        self._reader: Any = reader
        self._backend = backend

    @classmethod
    def open(cls, path: pathlib.Path) -> Optional[_Hdf5NctrajStreamer]:
        import importlib

        try:
            nc4 = importlib.import_module("netCDF4")
            ds = nc4.Dataset(str(path), "r")
            ds.close()
        except Exception:
            return None

        try:
            from MDAnalysis.coordinates.TRJ import NCDFReader

            reader = NCDFReader(str(path))
            try:
                natoms = int(reader.n_atoms)
                nframes = int(reader.n_frames)
                if 0 < natoms <= _MAX_ATOMS and nframes > 0:
                    return cls(
                        reader,
                        backend="mdanalysis",
                        atom_count=natoms,
                        frame_count=nframes,
                    )
                reader.close()
            except Exception:
                reader.close()
        except Exception:
            pass

        try:
            from mdtraj.formats import NetCDFTrajectoryFile

            reader = NetCDFTrajectoryFile(str(path), "r")
            try:
                natoms = int(reader.n_atoms)
                nframes = int(reader.n_frames)
                if 0 < natoms <= _MAX_ATOMS and nframes > 0:
                    return cls(
                        reader,
                        backend="mdtraj",
                        atom_count=natoms,
                        frame_count=nframes,
                    )
                reader.close()
            except Exception:
                reader.close()
        except Exception:
            pass
        return None

    def read_wire_frame(
        self, frame: int
    ) -> Optional[tuple[dict[str, str], bytes | bytearray | memoryview]]:
        if not 0 <= frame < self.frame_count:
            raise IndexError(f"Trajectory frame {frame} is out of range.")
        np = _try_numpy()
        if np is None:
            return None
        cell = None
        with self._close_lock:
            reader = self._reader
            if reader is None:
                return None
            if self._backend == "mdanalysis":
                ts = reader[frame]
                pos = np.asarray(ts.positions, dtype=np.float32)
                dims = ts.dimensions
                if dims is not None and len(dims) == 6:
                    cell = _validate_cell(*(float(v) for v in dims))
            else:
                reader.seek(frame)
                coords, _, cell_lengths, cell_angles = reader.read(n_frames=1)
                pos = np.asarray(coords[0], dtype=np.float32)
                if cell_lengths is not None and len(cell_lengths) > 0:
                    a, b, c = (float(v) for v in cell_lengths[0])
                    if cell_angles is not None and len(cell_angles) > 0:
                        alpha, beta, gamma = (float(v) for v in cell_angles[0])
                    else:
                        alpha, beta, gamma = 90.0, 90.0, 90.0
                    cell = _validate_cell(a, b, c, alpha, beta, gamma)
        planar = np.ascontiguousarray(pos.T, dtype="<f4")
        return _format_cell_header(cell), memoryview(planar).cast("B")

    def close(self) -> None:
        with self._close_lock:
            self._closing = True
            reader, self._reader = self._reader, None
        if reader is not None:
            try:
                reader.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# LAMMPS dump text streamer (.lammpstrj)
# ---------------------------------------------------------------------------


class _LammpsHeader(NamedTuple):
    atom_count: int
    data_start: int
    cols: list[str]
    id_col: int
    x_col: int
    y_col: int
    z_col: int
    x_scaled: bool
    y_scaled: bool
    z_scaled: bool
    box_lo_x: float
    box_lo_y: float
    box_lo_z: float
    box_len_x: float
    box_len_y: float
    box_len_z: float
    box_xy: float
    box_xz: float
    box_yz: float


def _parse_lammpstrj_header(raw: bytes) -> Optional[_LammpsHeader]:
    length = len(raw)
    pos = 0

    def next_line() -> Optional[str]:
        nonlocal pos
        if pos >= length:
            return None
        nl = raw.find(b"\n", pos)
        if nl < 0:
            line = raw[pos:length]
            pos = length
        else:
            end = nl - 1 if nl > pos and raw[nl - 1] == 13 else nl
            line = raw[pos:end]
            pos = nl + 1
        return line.decode("latin-1")

    atom_count = 0
    has_atoms_count = False
    has_box = False
    box_lo_x = box_lo_y = box_lo_z = 0.0
    box_len_x = box_len_y = box_len_z = 1.0
    box_xy = box_xz = box_yz = 0.0
    cols: Optional[list[str]] = None

    while pos < length:
        line = next_line()
        if line is None:
            break
        trimmed = line.strip()
        if trimmed.startswith("ITEM: NUMBER OF ATOMS"):
            count_line = next_line()
            if count_line is None:
                return None
            try:
                atom_count = int(count_line.strip())
            except ValueError:
                return None
            has_atoms_count = True
        elif trimmed.startswith("ITEM: BOX BOUNDS"):
            header_parts = trimmed[len("ITEM: BOX BOUNDS") :].split()
            triclinic = (
                len(header_parts) >= 3
                and header_parts[0] == "xy"
                and header_parts[1] == "xz"
                and header_parts[2] == "yz"
            )
            lx = next_line()
            ly = next_line()
            lz = next_line()
            if lx is None or ly is None or lz is None:
                return None
            try:
                bx = [float(v) for v in lx.split()]
                by = [float(v) for v in ly.split()]
                bz = [float(v) for v in lz.split()]
            except ValueError:
                return None
            if len(bx) < 2 or len(by) < 2 or len(bz) < 2:
                return None
            if not (
                all(math.isfinite(v) for v in bx)
                and all(math.isfinite(v) for v in by)
                and all(math.isfinite(v) for v in bz)
            ):
                return None
            if triclinic and len(bx) >= 3 and len(by) >= 3 and len(bz) >= 3:
                box_xy, box_xz, box_yz = bx[2], by[2], bz[2]
                xlo = bx[0] - min(0.0, box_xy, box_xz, box_xy + box_xz)
                xhi = bx[1] - max(0.0, box_xy, box_xz, box_xy + box_xz)
                ylo = by[0] - min(0.0, box_yz)
                yhi = by[1] - max(0.0, box_yz)
                box_lo_x, box_len_x = xlo, xhi - xlo
                box_lo_y, box_len_y = ylo, yhi - ylo
                box_lo_z, box_len_z = bz[0], bz[1] - bz[0]
            else:
                box_xy = box_xz = box_yz = 0.0
                box_lo_x, box_len_x = bx[0], bx[1] - bx[0]
                box_lo_y, box_len_y = by[0], by[1] - by[0]
                box_lo_z, box_len_z = bz[0], bz[1] - bz[0]
            if not (
                math.isfinite(box_lo_x)
                and math.isfinite(box_lo_y)
                and math.isfinite(box_lo_z)
                and math.isfinite(box_len_x)
                and math.isfinite(box_len_y)
                and math.isfinite(box_len_z)
                and math.isfinite(box_xy)
                and math.isfinite(box_xz)
                and math.isfinite(box_yz)
            ):
                return None
            has_box = True
        elif trimmed.startswith("ITEM: ATOMS"):
            cols = trimmed[len("ITEM: ATOMS") :].split()
            break

    if (
        not has_atoms_count
        or not has_box
        or cols is None
        or atom_count <= 0
        or atom_count > _MAX_ATOMS
    ):
        return None

    id_col = cols.index("id") if "id" in cols else -1
    x_col = next((i for i, c in enumerate(cols) if c in ("x", "xu", "xs", "xsu")), -1)
    y_col = next((i for i, c in enumerate(cols) if c in ("y", "yu", "ys", "ysu")), -1)
    z_col = next((i for i, c in enumerate(cols) if c in ("z", "zu", "zs", "zsu")), -1)
    if x_col < 0 or y_col < 0 or z_col < 0:
        return None

    return _LammpsHeader(
        atom_count=atom_count,
        data_start=pos,
        cols=cols,
        id_col=id_col,
        x_col=x_col,
        y_col=y_col,
        z_col=z_col,
        x_scaled="s" in cols[x_col],
        y_scaled="s" in cols[y_col],
        z_scaled="s" in cols[z_col],
        box_lo_x=box_lo_x,
        box_lo_y=box_lo_y,
        box_lo_z=box_lo_z,
        box_len_x=box_len_x,
        box_len_y=box_len_y,
        box_len_z=box_len_z,
        box_xy=box_xy,
        box_xz=box_xz,
        box_yz=box_yz,
    )


def _lammps_header_cell(
    hdr: _LammpsHeader,
) -> Optional[tuple[float, float, float, float, float, float]]:
    if hdr.box_xy == 0.0 and hdr.box_xz == 0.0 and hdr.box_yz == 0.0:
        return _validate_cell(
            hdr.box_len_x, hdr.box_len_y, hdr.box_len_z, 90.0, 90.0, 90.0
        )
    return _box_matrix_to_cell(
        (hdr.box_len_x, 0.0, 0.0),
        (hdr.box_xy, hdr.box_len_y, 0.0),
        (hdr.box_xz, hdr.box_yz, hdr.box_len_z),
    )


def _decode_lammpstrj_frame(
    raw: bytes, expected_atoms: int
) -> tuple[dict[str, str], bytes]:
    hdr = _parse_lammpstrj_header(raw)
    if hdr is None:
        raise ValueError("Invalid or incomplete LAMMPS trajectory frame.")
    natoms = hdr.atom_count
    if natoms != expected_atoms:
        raise ValueError(
            f"Inconsistent atom count across LAMMPS frames ({expected_atoms} vs {natoms})."
        )

    any_scaled = hdr.x_scaled or hdr.y_scaled or hdr.z_scaled
    has_len_y = hdr.box_len_y > 0.0 and math.isfinite(1.0 / hdr.box_len_y)
    has_len_z = hdr.box_len_z > 0.0 and math.isfinite(1.0 / hdr.box_len_z)
    n_cols = len(hdr.cols)

    xs = array.array("f", [0.0]) * natoms
    ys = array.array("f", [0.0]) * natoms
    zs = array.array("f", [0.0]) * natoms
    ids_list: Optional[list[int]] = [] if hdr.id_col >= 0 else None
    valid_ids = hdr.id_col >= 0
    in_order = True
    prev_id = -1

    row = 0
    for raw_line in raw[hdr.data_start :].splitlines():
        if row >= natoms:
            break
        parts = raw_line.split()
        if not parts:
            continue
        if len(parts) < n_cols:
            raise ValueError(f"Missing columns on LAMMPS atom row {row}.")
        try:
            xv = float(parts[hdr.x_col])
            yv = float(parts[hdr.y_col])
            zv = float(parts[hdr.z_col])
        except ValueError as exc:
            raise ValueError(
                f"Invalid coordinate value on LAMMPS atom row {row}."
            ) from exc
        if not (math.isfinite(xv) and math.isfinite(yv) and math.isfinite(zv)):
            raise ValueError(f"Invalid coordinate value on LAMMPS atom row {row}.")

        if any_scaled:
            z_s = (
                zv
                if hdr.z_scaled
                else ((zv - hdr.box_lo_z) / hdr.box_len_z if has_len_z else 0.0)
            )
            z_c = zv * hdr.box_len_z + hdr.box_lo_z if hdr.z_scaled else zv
            y_s = (
                yv
                if hdr.y_scaled
                else (
                    (yv - hdr.box_lo_y - z_s * hdr.box_yz) / hdr.box_len_y
                    if has_len_y
                    else 0.0
                )
            )
            y_c = (
                yv * hdr.box_len_y + z_s * hdr.box_yz + hdr.box_lo_y
                if hdr.y_scaled
                else yv
            )
            x_c = (
                xv * hdr.box_len_x + y_s * hdr.box_xy + z_s * hdr.box_xz + hdr.box_lo_x
                if hdr.x_scaled
                else xv
            )
            xs[row] = x_c
            ys[row] = y_c
            zs[row] = z_c
        else:
            xs[row] = xv
            ys[row] = yv
            zs[row] = zv

        if ids_list is not None and valid_ids:
            id_tok = parts[hdr.id_col]
            id_val = 0
            try:
                id_val = int(id_tok)
            except ValueError:
                try:
                    f_id = float(id_tok)
                except ValueError:
                    valid_ids = False
                else:
                    if math.isfinite(f_id) and f_id.is_integer():
                        id_val = int(f_id)
                    else:
                        valid_ids = False
            if valid_ids:
                if row > 0 and id_val <= prev_id:
                    in_order = False
                prev_id = id_val
                ids_list.append(id_val)
        row += 1

    if row < natoms:
        raise ValueError(f"Truncated LAMMPS atom table at row {row}.")

    headers = _format_cell_header(_lammps_header_cell(hdr))
    if ids_list is not None and valid_ids and not in_order:
        order = sorted(range(natoms), key=ids_list.__getitem__)
        if all(ids_list[order[k]] > ids_list[order[k - 1]] for k in range(1, natoms)):
            out_arr = array.array("f", (xs[k] for k in order))
            out_arr.extend(ys[k] for k in order)
            out_arr.extend(zs[k] for k in order)
            if not _HOST_LITTLE_ENDIAN:
                out_arr.byteswap()
            return headers, out_arr.tobytes()

    out_arr = xs
    out_arr.extend(ys)
    out_arr.extend(zs)
    if not _HOST_LITTLE_ENDIAN:
        out_arr.byteswap()
    return headers, out_arr.tobytes()


class _LammpstrjStreamer(LocalTrajectoryStreamer):
    wire_encoding = "float32"

    def __init__(
        self,
        fd: int,
        atom_count: int,
        offsets: array.array[int],
        lengths: array.array[int],
    ) -> None:
        super().__init__(fd, atom_count, len(offsets))
        self._offsets = offsets
        self._lengths = lengths

    @classmethod
    def open(
        cls, fd: int, resolved: str, file_size: int, mtime_ns: int
    ) -> Optional[_LammpstrjStreamer]:
        if file_size <= 0:
            return None
        cache_key = ("lammpstrj", resolved, file_size, mtime_ns)
        cached = _cache_get(cache_key)
        if cached is not None:
            atom_count, offsets, lengths = cached
            return cls(fd, atom_count, offsets, lengths)

        offsets = array.array("Q")
        lengths = array.array("Q")
        pending_start = -1
        scan_pos = 0
        overlap = len(_TIMESTEP_NEEDLE) + 2

        while scan_pos < file_size:
            to_read = min(_LAMMPS_SCAN_CHUNK_BYTES, file_size - scan_pos)
            chunk = _open_pread_exact(fd, scan_pos, to_read)
            got = len(chunk)
            if got <= 0:
                break
            idx = 0
            while idx < got:
                found = chunk.find(_TIMESTEP_NEEDLE, idx)
                if found < 0:
                    break
                at_line_start = (scan_pos == 0 and found == 0) or (
                    found > 0 and chunk[found - 1] in (10, 13)
                )
                if at_line_start:
                    abs_start = scan_pos + found
                    if pending_start >= 0 and abs_start > pending_start:
                        offsets.append(pending_start)
                        lengths.append(abs_start - pending_start)
                    pending_start = abs_start
                idx = found + len(_TIMESTEP_NEEDLE)

            if scan_pos + got >= file_size:
                if pending_start >= 0 and file_size > pending_start:
                    offsets.append(pending_start)
                    lengths.append(file_size - pending_start)
                break
            scan_pos += max(1, got - overlap)

        if not offsets:
            return None

        first_probe = _open_pread_exact(fd, offsets[0], min(lengths[0], 8192))
        hdr0 = _parse_lammpstrj_header(first_probe)
        if hdr0 is None:
            # Header might exceed 8 KiB if many atom columns; retry with full frame 0 up to 1 MiB.
            if lengths[0] > 8192:
                first_probe = _open_pread_exact(
                    fd, offsets[0], min(lengths[0], 1024 * 1024)
                )
                hdr0 = _parse_lammpstrj_header(first_probe)
            if hdr0 is None:
                return None
        if hdr0.data_start >= lengths[0]:
            return None

        atom_count = hdr0.atom_count
        _cache_put(cache_key, (atom_count, offsets, lengths))
        return cls(fd, atom_count, offsets, lengths)

    def read_wire_frame(
        self, frame: int
    ) -> Optional[tuple[dict[str, str], bytes | bytearray | memoryview]]:
        if not 0 <= frame < self.frame_count:
            raise IndexError(f"Trajectory frame {frame} is out of range.")
        raw = self._pread_exact(self._offsets[frame], self._lengths[frame])
        if raw is None:
            return None
        return _decode_lammpstrj_frame(raw, self.atom_count)


# ---------------------------------------------------------------------------
# Factory entrypoint
# ---------------------------------------------------------------------------


def open_trajectory_streamer(
    path: os.PathLike[str] | str, fmt: str
) -> Optional[LocalTrajectoryStreamer]:
    """Open an out-of-core streamer for a local trajectory file, or return `None` to fall back."""
    kind = fmt.strip().lower()
    if kind not in ("xtc", "dcd", "trr", "nctraj", "lammpstrj"):
        return None
    resolved_path = pathlib.Path(path).resolve()
    fd: Optional[int] = None
    try:
        fd = os.open(resolved_path, _OPEN_FLAGS)
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0:
            os.close(fd)
            fd = None
            return None
        if _O_NONBLOCK:
            if _fcntl is not None:
                flags = _fcntl.fcntl(fd, _fcntl.F_GETFL)
                if flags & _O_NONBLOCK:
                    _fcntl.fcntl(fd, _fcntl.F_SETFL, flags & ~_O_NONBLOCK)
            elif hasattr(os, "set_blocking"):
                os.set_blocking(fd, True)
        file_size = st.st_size
        mtime_ns = st.st_mtime_ns
        resolved_str = str(resolved_path)

        streamer: Optional[LocalTrajectoryStreamer]
        if kind == "xtc":
            streamer = _XtcStreamer.open(fd, resolved_str, file_size, mtime_ns)
        elif kind == "dcd":
            streamer = _DcdStreamer.open(fd, file_size)
        elif kind == "trr":
            streamer = _TrrStreamer.open(fd, resolved_str, file_size, mtime_ns)
        elif kind == "nctraj":
            streamer = _NctrajStreamer.open(fd, resolved_path, file_size)
            if isinstance(streamer, _Hdf5NctrajStreamer):
                os.close(fd)
                fd = None
        else:
            streamer = _LammpstrjStreamer.open(fd, resolved_str, file_size, mtime_ns)

        if streamer is None:
            if fd is not None:
                os.close(fd)
                fd = None
            return None
        return streamer
    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        return None
