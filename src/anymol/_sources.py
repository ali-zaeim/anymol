"""Source descriptors and loopback HTTP file/frame serving."""

from __future__ import annotations

import atexit
import http.server
import os
import pathlib
import re
import secrets
import stat
import threading
import urllib.parse
import weakref
from collections.abc import Callable, Mapping
from typing import Any, Literal, Optional, TypedDict, Union

from ._scene import clean_error_text, molstar_names, validate_non_empty_string

_FORMAT_BY_SUFFIX = {
    ".pdb": "pdb",
    ".ent": "pdb",
    ".pdbqt": "pdbqt",
    ".pqr": "pqr",
    ".cif": "mmcif",
    ".mmcif": "mmcif",
    ".mcif": "mmcif",
    ".bcif": "bcif",
    ".gro": "gro",
    ".xyz": "xyz",
    ".mol": "mol",
    ".sdf": "sdf",
    ".sd": "sdf",
    ".mol2": "mol2",
    ".psf": "psf",
    ".prmtop": "prmtop",
    ".parm7": "prmtop",
    ".top": "top",
    ".dcd": "dcd",
    ".xtc": "xtc",
    ".trr": "trr",
    ".nc": "nctraj",
    ".nctraj": "nctraj",
}
_BINARY_FORMATS = {"bcif", "dcd", "xtc", "trr", "nctraj"}
_MAX_INLINE_BYTES = 512 * 1024 * 1024
_PDB_ID = re.compile(r"[0-9][a-z0-9]{3}|pdb_[0-9a-z]{8}")


class InlineFile(TypedDict):
    data: bytes
    format: str
    binary: bool


class ServedFile(TypedDict):
    url: str
    format: str
    binary: bool


class EmptySource(TypedDict):
    kind: Literal["empty"]


class PdbSource(TypedDict):
    kind: Literal["pdb"]
    id: str


class StructureSource(TypedDict):
    kind: Literal["structure"]
    model: Union[InlineFile, ServedFile]


class NativeSource(TypedDict):
    kind: Literal["native"]
    model: Union[InlineFile, ServedFile]
    coordinates: Union[InlineFile, ServedFile]


class CoordinatesSource(TypedDict):
    kind: Literal["coordinates"]
    model: InlineFile
    frame_count: int
    atom_count: int
    frames_data: bytes
    frames_url: Optional[str]


type Source = (
    EmptySource | PdbSource | StructureSource | NativeSource | CoordinatesSource
)


# ---------------------------------------------------------------------------
# Loopback HTTP server for local structure/trajectory files and frame streams
# ---------------------------------------------------------------------------

_lock = threading.RLock()
_server: Optional[http.server.ThreadingHTTPServer] = None
_files: dict[str, pathlib.Path] = {}
_streams: dict[str, Callable[[], Optional[Callable[[str], Any]]]] = {}


def _has_token(token: str) -> bool:
    if not token:
        return False
    with _lock:
        if token in _files:
            return True
        resolve = _streams.get(token)
    return resolve is not None and resolve() is not None


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 10

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header(
            "Access-Control-Expose-Headers",
            "X-Anymol-File, X-Anymol-Frame, X-Anymol-Error",
        )

    def do_OPTIONS(self) -> None:
        parts = urllib.parse.urlsplit(self.path).path.split("/")
        token = parts[1] if len(parts) > 1 else ""
        if not _has_token(token):
            self._send_bytes(404, b"", cors=False)
            return
        try:
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            requested = self.headers.get("Access-Control-Request-Headers")
            if requested:
                self.send_header("Access-Control-Allow-Headers", requested)
            self.send_header("Content-Length", "0")
            self.end_headers()
        except OSError:
            self.close_connection = True

    def do_GET(self) -> None:
        if "content-length" in self.headers or "transfer-encoding" in self.headers:
            self.close_connection = True
            self._send_bytes(400, b"", cors=False)
            return
        parts = urllib.parse.urlsplit(self.path).path.split("/")
        if len(parts) == 4 and parts[2] == "frames":
            self._send_frame(parts[1], parts[3])
        elif len(parts) == 3 and parts[1] and parts[2] == "file":
            self._send_file(parts[1])
        else:
            self._send_bytes(404, b"", cors=False)

    def _send_bytes(
        self,
        status: int,
        data: bytes | memoryview,
        *,
        cors: bool = True,
        content_type: str = "application/octet-stream",
        extra_headers: tuple[tuple[str, str], ...] = (),
    ) -> None:
        try:
            self.send_response(status)
            if cors:
                self._cors()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for name, value in extra_headers:
                self.send_header(name, value)
            self.end_headers()
            if len(data):
                self.wfile.write(data)
        except OSError:
            self.close_connection = True

    def _send_frame(self, token: str, frame_part: str) -> None:
        with _lock:
            resolve = _streams.get(token)
        reader = resolve() if resolve is not None else None
        if reader is None:
            self._send_bytes(404, b"", cors=False)
            return
        try:
            payload = reader(frame_part)
        except Exception as error:
            self._send_bytes(
                500,
                clean_error_text(error).encode("utf-8"),
                content_type="text/plain; charset=utf-8",
                extra_headers=(("X-Anymol-Error", "1"),),
            )
            return
        if payload is None:
            self._send_bytes(404, b"")
            return
        self._send_bytes(200, payload, extra_headers=(("X-Anymol-Frame", "1"),))

    def _send_file(self, token: str) -> None:
        with _lock:
            path = _files.get(token)
        if path is None:
            self._send_bytes(404, b"", cors=False)
            return
        file = None
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
            file = os.fdopen(fd, "rb")
        except OSError:
            file = None
        if file is None:
            self._send_bytes(404, b"")
            return
        with file:
            try:
                st = os.fstat(file.fileno())
                if not stat.S_ISREG(st.st_mode):
                    self._send_bytes(404, b"")
                    return
                if hasattr(os, "set_blocking"):
                    os.set_blocking(file.fileno(), True)
                size = st.st_size
                self.send_response(200)
                self._cors()
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Anymol-File", "1")
                self.end_headers()
                if size > 0:
                    sent = self.connection.sendfile(file, count=size)
                    if sent < size:
                        self.close_connection = True
            except OSError:
                self.close_connection = True

    def log_message(self, format: str, *args: Any) -> None:
        pass


def _port() -> int:
    global _server
    with _lock:
        if _server is None:
            _server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
            _server.daemon_threads = True
            threading.Thread(
                target=_server.serve_forever, name="anymol-files", daemon=True
            ).start()
        return _server.server_address[1]


def serve_file(path: pathlib.Path) -> str:
    token = secrets.token_urlsafe(24)
    port = _port()
    resolved = path.resolve()
    with _lock:
        _files[token] = resolved
    return f"http://127.0.0.1:{port}/{token}/file"


def serve_frames(reader: Callable[[str], Any]) -> str:
    token = secrets.token_urlsafe(24)
    port = _port()

    def _cleanup(
        _ref: Any, *, lock: Any = _lock, streams: Any = _streams, key: str = token
    ) -> None:
        with lock:
            streams.pop(key, None)

    obj = getattr(reader, "__self__", None)
    func = getattr(reader, "__func__", None)
    if obj is not None and func is not None:
        obj_ref = weakref.ref(obj, _cleanup)

        def resolve(*, _obj_ref: Any = obj_ref, _func: Any = func) -> Any:
            target = _obj_ref()
            return None if target is None else _func.__get__(target, type(target))
    else:
        resolve = weakref.ref(reader, _cleanup)

    with _lock:
        _streams[token] = resolve
    return f"http://127.0.0.1:{port}/{token}/frames"


def _token(url: str) -> str:
    parts = urllib.parse.urlsplit(url).path.split("/")
    return parts[1] if len(parts) > 1 else ""


def served_path(url: str) -> Optional[pathlib.Path]:
    with _lock:
        return _files.get(_token(url))


def release_url(url: str) -> None:
    token = _token(url)
    with _lock:
        _files.pop(token, None)
        _streams.pop(token, None)


@atexit.register
def _shutdown_cleanup() -> None:
    with _lock:
        _files.clear()
        _streams.clear()


# ---------------------------------------------------------------------------
# Source builders
# ---------------------------------------------------------------------------


def _format_tables() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    formats = molstar_names()["formats"]
    return (
        {name.lower(): name for name in formats["structure"]},
        {name.lower(): name for name in formats["topology"]},
        {name.lower(): name for name in formats["coordinates"]},
    )


def _resolve_local_path(value: Any, *, name: str) -> pathlib.Path:
    if isinstance(value, str):
        validate_non_empty_string(value, name)
        path = pathlib.Path(value).expanduser()
    elif isinstance(value, os.PathLike):
        raw = os.fspath(value)
        if not isinstance(raw, str):
            raise TypeError(f"`{name}` must be a string or str-based path-like object.")
        validate_non_empty_string(raw, name)
        path = pathlib.Path(raw).expanduser()
    else:
        raise TypeError(f"`{name}` must be a string or path-like object.")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {str(path)!r}.")
    if not path.is_file():
        raise ValueError(f"Path {str(path)!r} is not a regular file.")
    return path


def _read_inline_bytes(content: Any, *, binary: bool, name: str) -> bytes:
    if isinstance(content, os.PathLike):
        path_arg = "trajectory" if "trajectory" in name else "topology"
        raise TypeError(
            f"`{name}` expects file contents (str or bytes); pass local files via `{path_arg}`."
        )
    if isinstance(content, (bytes, bytearray, memoryview)):
        raw = bytes(content)
        if not raw:
            raise ValueError(f"`{name}` must not be empty.")
        return raw
    if not isinstance(content, str):
        raise TypeError(f"`{name}` must be a string or bytes-like object.")
    if binary:
        path_arg = "trajectory" if "trajectory" in name else "topology"
        raise ValueError(
            f"Binary formats require bytes-like `{name}` or a file `{path_arg}`."
        )
    if not content.strip():
        raise ValueError(f"`{name}` must not be empty.")
    return content.encode("utf-8")


def _infer_format(
    path: Optional[pathlib.Path],
    explicit: Optional[str],
    default: str,
    *,
    name: str,
) -> str:
    if explicit is not None:
        return validate_non_empty_string(explicit, name).strip()
    if path is not None:
        return _FORMAT_BY_SUFFIX.get(path.suffix.lower(), default)
    return default


def _resolve_format(value: str, allowed: dict[str, str], *, name: str) -> str:
    canonical = allowed.get(value.lower())
    if canonical is None:
        raise ValueError(
            f"Unknown `{name}` {value!r}; expected one of {', '.join(allowed.values())}."
        )
    return canonical


def _model_format(
    path: Optional[pathlib.Path],
    explicit: Optional[str],
    default: str,
    *,
    allow_topology: bool,
) -> tuple[str, bool]:
    structure_formats, topology_formats, _ = _format_tables()
    raw = _infer_format(path, explicit, default, name="format")
    if not allow_topology and raw.lower() in topology_formats:
        raise ValueError(
            f"Topology format {topology_formats[raw.lower()]!r} has no coordinates; "
            "provide `trajectory` or `trajectory_content` as well."
        )
    allowed = (
        {**structure_formats, **topology_formats}
        if allow_topology
        else structure_formats
    )
    resolved = _resolve_format(raw, allowed, name="format")
    binary = resolved in _BINARY_FORMATS
    return ("mmcif" if resolved == "bcif" else resolved), binary


def _trajectory_format(
    path: Optional[pathlib.Path], explicit: Optional[str]
) -> tuple[str, bool]:
    _, _, coordinate_formats = _format_tables()
    raw = _infer_format(path, explicit, "xtc", name="trajectory_format")
    resolved = _resolve_format(raw, coordinate_formats, name="trajectory_format")
    return resolved, resolved != "lammpstrj"


def _inline_from_path(path: pathlib.Path, format: str, binary: bool) -> InlineFile:
    size = path.stat().st_size
    if size > _MAX_INLINE_BYTES:
        raise ValueError(
            f"File {path.name!r} ({size} bytes) exceeds the "
            f"{_MAX_INLINE_BYTES}-byte inline transport limit."
        )
    return {"data": path.read_bytes(), "format": format, "binary": binary}


def _file_descriptor(
    *,
    path: Optional[pathlib.Path],
    data: Any,
    format: str,
    binary: bool,
    data_name: str,
) -> Union[InlineFile, ServedFile]:
    if path is None:
        return {
            "data": _read_inline_bytes(data, binary=binary, name=data_name),
            "format": format,
            "binary": binary,
        }
    try:
        url = serve_file(path)
    except OSError:
        return _inline_from_path(path, format, binary)
    return {"url": url, "format": format, "binary": binary}


def pdb_source(pdb_id: str) -> PdbSource:
    normalized = validate_non_empty_string(pdb_id, "pdb_id").strip().lower()
    if not _PDB_ID.fullmatch(normalized):
        raise ValueError(
            f"Invalid `pdb_id` {pdb_id!r}; expected a 4-character PDB ID such as "
            "'1qyn' or extended ID 'pdb_00001qyn'."
        )
    return {"kind": "pdb", "id": normalized}


def build_source(
    *,
    topology: Any = None,
    content: Any = None,
    format: Optional[str] = None,
    pdb_id: Optional[str] = None,
    trajectory: Any = None,
    trajectory_content: Any = None,
    trajectory_format: Optional[str] = None,
) -> Union[EmptySource, PdbSource, StructureSource, NativeSource]:
    primary_count = sum(item is not None for item in (topology, content, pdb_id))
    if primary_count > 1:
        raise ValueError("Provide at most one of `topology`, `content`, or `pdb_id`.")
    if trajectory is not None and trajectory_content is not None:
        raise ValueError("Provide at most one of `trajectory` or `trajectory_content`.")

    has_trajectory = trajectory is not None or trajectory_content is not None
    has_extra = any(
        item is not None
        for item in (format, trajectory, trajectory_content, trajectory_format)
    )

    if pdb_id is not None:
        if has_extra:
            raise ValueError(
                "`pdb_id` cannot be combined with format or trajectory options."
            )
        return pdb_source(pdb_id)

    if primary_count == 0:
        if has_extra:
            raise ValueError(
                "Format and trajectory options require `topology` or `content`."
            )
        return {"kind": "empty"}

    if trajectory_format is not None and not has_trajectory:
        raise ValueError(
            "`trajectory_format` requires `trajectory` or `trajectory_content`."
        )

    resolved_path = (
        _resolve_local_path(topology, name="topology") if topology is not None else None
    )
    resolved_traj_path = (
        _resolve_local_path(trajectory, name="trajectory")
        if trajectory is not None
        else None
    )

    if not has_trajectory:
        fmt, binary = _model_format(
            resolved_path, format, "mmcif", allow_topology=False
        )
        model = _file_descriptor(
            path=resolved_path,
            data=content,
            format=fmt,
            binary=binary,
            data_name="content",
        )
        return {"kind": "structure", "model": model}

    model_fmt, model_binary = _model_format(
        resolved_path, format, "pdb", allow_topology=True
    )
    model = _file_descriptor(
        path=resolved_path,
        data=content,
        format=model_fmt,
        binary=model_binary,
        data_name="content",
    )
    try:
        traj_fmt, traj_binary = _trajectory_format(
            resolved_traj_path, trajectory_format
        )
        coordinates = _file_descriptor(
            path=resolved_traj_path,
            data=trajectory_content,
            format=traj_fmt,
            binary=traj_binary,
            data_name="trajectory_content",
        )
    except BaseException:
        release_files({"model": model})
        raise
    return {"kind": "native", "model": model, "coordinates": coordinates}


def coordinates_source(
    model: InlineFile,
    *,
    frame_count: int,
    atom_count: int,
    frames_data: bytes,
    frames_url: Optional[str] = None,
) -> CoordinatesSource:
    return {
        "kind": "coordinates",
        "model": model,
        "frame_count": frame_count,
        "atom_count": atom_count,
        "frames_data": frames_data,
        "frames_url": frames_url,
    }


def release_files(source: Mapping[str, Any]) -> None:
    files = (source.get("model"), source.get("coordinates"))
    urls = {file["url"] for file in files if file and "url" in file}
    if frames_url := source.get("frames_url"):
        urls.add(frames_url)
    for url in urls:
        release_url(url)


def embedded_files(source: Mapping[str, Any]) -> dict[str, InlineFile]:
    embedded: dict[str, InlineFile] = {}
    for key in ("model", "coordinates"):
        file = source.get(key)
        if file and "url" in file:
            path = served_path(file["url"])
            if path is None or not path.is_file():
                raise FileNotFoundError("Served file is no longer available.")
            embedded[key] = _inline_from_path(path, file["format"], file["binary"])
    return embedded
