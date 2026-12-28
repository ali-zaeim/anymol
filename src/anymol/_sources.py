"""Source descriptors and loopback HTTP file/frame serving."""

from __future__ import annotations

import atexit
import errno
import os
import pathlib
import re
import stat
import sys
import threading
import urllib.parse
import weakref
from collections.abc import Buffer, Callable, Mapping
from typing import TYPE_CHECKING, Any, Literal, Optional, TypedDict, Union

from ._scene import (
    clean_error_text,
    molstar_names,
    strict_bool,
    validate_non_empty_string,
)

if TYPE_CHECKING:
    import http.server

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
_HEADER_NAME_RE = re.compile(r"[A-Za-z0-9!#$%&'*+\-.^_`|~]+")
_RESERVED_FRAME_HEADERS = frozenset(
    {"content-length", "connection", "transfer-encoding"}
)
_SENDMSG_FALLBACK_ERRNOS = frozenset(
    code
    for name in ("ENOSYS", "EOPNOTSUPP", "ENOTSUP", "EINVAL")
    if (code := getattr(errno, name, None)) is not None
)
_EXPOSE_HEADERS = (
    "X-Anymol-File, X-Anymol-Frame, X-Anymol-Error, "
    "X-Anymol-Encoding, X-Anymol-Origin, X-Anymol-Scale, X-Anymol-Cell"
)
_CORS_HEADERS = (
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Private-Network: true\r\n"
    f"Access-Control-Expose-Headers: {_EXPOSE_HEADERS}\r\n"
)
_STATUS_REASONS = {
    200: "OK",
    204: "No Content",
    400: "Bad Request",
    404: "Not Found",
    500: "Internal Server Error",
}


def _validate_frame_header(name: Any, value: Any) -> tuple[str, str]:
    k, v = str(name), str(value)
    if not _HEADER_NAME_RE.fullmatch(k):
        raise ValueError("Invalid response header.")
    lower = k.lower()
    if lower in _RESERVED_FRAME_HEADERS or lower.startswith("access-control-"):
        raise ValueError("Invalid response header.")
    if "\r" in v or "\n" in v or "\x00" in v:
        raise ValueError("Invalid response header.")
    try:
        k.encode("ascii")
        v.encode("latin-1")
    except UnicodeEncodeError as error:
        raise ValueError("Invalid response header.") from error
    return k, v


def _sanitize_request_headers(values: list[str] | None) -> Optional[str]:
    if not values:
        return None
    names: list[str] = []
    for value in values:
        if "\r" in value or "\n" in value:
            return None
        for part in value.split(","):
            name = part.strip(" \t")
            if not name:
                continue
            if not _HEADER_NAME_RE.fullmatch(name):
                return None
            names.append(name)
    return ", ".join(names) if names else None


def _normalize_buffer(data: Buffer) -> bytes | memoryview:
    if isinstance(data, bytes):
        return data
    mv = data if isinstance(data, memoryview) else memoryview(data)
    if mv.nbytes == 0:
        return b""
    if not mv.c_contiguous:
        return mv.tobytes()
    if mv.format == "B" and mv.ndim == 1:
        return mv
    try:
        return mv.cast("B")
    except (TypeError, ValueError):
        return mv.tobytes()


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
    model: Union[InlineFile, ServedFile]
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
_server_cls: Optional[type[http.server.ThreadingHTTPServer]] = None
_handler_cls: Optional[type[http.server.BaseHTTPRequestHandler]] = None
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


def _http_classes() -> tuple[
    type[http.server.ThreadingHTTPServer],
    type[http.server.BaseHTTPRequestHandler],
]:
    global _server_cls, _handler_cls
    with _lock:
        if _server_cls is not None and _handler_cls is not None:
            return _server_cls, _handler_cls

        import http.server
        import socketserver

        class _LoopbackHTTPServer(http.server.ThreadingHTTPServer):
            def server_bind(self) -> None:
                socketserver.TCPServer.server_bind(self)
                host, port = self.server_address[:2]
                self.server_name = str(host)
                self.server_port = int(port)

            def handle_error(self, request: Any, client_address: Any) -> None:
                if isinstance(
                    sys.exception(),
                    (ConnectionResetError, BrokenPipeError, ConnectionAbortedError),
                ):
                    return
                super().handle_error(request, client_address)

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 10
            disable_nagle_algorithm = True

            def _cors(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Private-Network", "true")
                self.send_header("Access-Control-Expose-Headers", _EXPOSE_HEADERS)

            def do_OPTIONS(self) -> None:
                if (
                    "content-length" in self.headers
                    or "transfer-encoding" in self.headers
                ):
                    self.close_connection = True
                    self._send_bytes(400, b"", cors=False)
                    return
                parts = urllib.parse.urlsplit(self.path).path.split("/")
                token = parts[1] if len(parts) > 1 else ""
                if not _has_token(token):
                    self._send_bytes(404, b"", cors=False)
                    return
                try:
                    self.send_response(204)
                    self._cors()
                    self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
                    allowed = _sanitize_request_headers(
                        self.headers.get_all("Access-Control-Request-Headers")
                    )
                    if allowed:
                        self.send_header("Access-Control-Allow-Headers", allowed)
                    if self.close_connection:
                        self.send_header("Connection", "close")
                    self.end_headers()
                except OSError:
                    self.close_connection = True

            def do_GET(self) -> None:
                if (
                    "content-length" in self.headers
                    or "transfer-encoding" in self.headers
                ):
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
                data: Buffer,
                *,
                cors: bool = True,
                content_type: str = "application/octet-stream",
                extra_headers: tuple[tuple[str, str], ...] = (),
            ) -> None:
                try:
                    body = _normalize_buffer(data)
                except (BufferError, TypeError, ValueError):
                    self.close_connection = True
                    return
                body_len = len(body)
                reason = _STATUS_REASONS.get(status)
                if reason is None:
                    reason = self.responses.get(status, ("",))[0]
                connection = "Connection: close\r\n" if self.close_connection else ""
                extra = (
                    "".join(f"{name}: {value}\r\n" for name, value in extra_headers)
                    if extra_headers
                    else ""
                )
                try:
                    header_bytes = (
                        f"HTTP/1.1 {status} {reason}\r\n"
                        f"{_CORS_HEADERS if cors else ''}"
                        f"{connection}"
                        f"Content-Type: {content_type}\r\n"
                        f"Content-Length: {body_len}\r\n"
                        "Cache-Control: no-store\r\n"
                        f"{extra}\r\n"
                    ).encode("latin-1")
                except UnicodeEncodeError:
                    self.close_connection = True
                    return
                try:
                    if body_len > 0 and hasattr(self.connection, "sendmsg"):
                        body_view = (
                            body if isinstance(body, memoryview) else memoryview(body)
                        )
                        buffers = [memoryview(header_bytes), body_view]
                        remaining = len(header_bytes) + body_len
                        sent = 0
                        try:
                            while remaining > 0:
                                written = self.connection.sendmsg(buffers)
                                if written <= 0:
                                    raise OSError("short sendmsg")
                                sent += written
                                remaining -= written
                                if remaining > 0:
                                    advance = written
                                    while buffers and advance >= len(buffers[0]):
                                        advance -= len(buffers[0])
                                        buffers.pop(0)
                                    if buffers and advance > 0:
                                        buffers[0] = buffers[0][advance:]
                            return
                        except (AttributeError, NotImplementedError):
                            if sent > 0:
                                self.close_connection = True
                                raise
                        except OSError as error:
                            if sent > 0 or error.errno not in _SENDMSG_FALLBACK_ERRNOS:
                                raise
                    self.wfile.write(header_bytes)
                    if body_len > 0:
                        self.wfile.write(body)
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
                    raw_result = reader(frame_part)
                    extra_headers: list[tuple[str, str]] = [("X-Anymol-Frame", "1")]
                    if raw_result is None:
                        payload = None
                    elif isinstance(raw_result, tuple) and len(raw_result) == 2:
                        header_map, raw_payload = raw_result
                        payload = (
                            None
                            if raw_payload is None
                            else _normalize_buffer(raw_payload)
                        )
                        if header_map:
                            for name, value in header_map.items():
                                extra_headers.append(
                                    _validate_frame_header(name, value)
                                )
                    else:
                        payload = _normalize_buffer(raw_result)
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
                self._send_bytes(200, payload, extra_headers=tuple(extra_headers))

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
                        if self.close_connection:
                            self.send_header("Connection", "close")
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

        _server_cls = _LoopbackHTTPServer
        _handler_cls = _Handler
        return _server_cls, _handler_cls


def __getattr__(name: str) -> Any:
    if name == "_Handler":
        return _http_classes()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _port() -> int:
    global _server
    with _lock:
        if _server is None:
            server_cls, handler_cls = _http_classes()
            _server = server_cls(("127.0.0.1", 0), handler_cls)
            _server.daemon_threads = True
            threading.Thread(
                target=_server.serve_forever, name="anymol-files", daemon=True
            ).start()
        return int(_server.server_address[1])


def serve_file(path: pathlib.Path) -> str:
    import secrets

    token = secrets.token_urlsafe(24)
    port = _port()
    resolved = path.resolve()
    with _lock:
        _files[token] = resolved
    return f"http://127.0.0.1:{port}/{token}/file"


def serve_frames(reader: Callable[[str], Any]) -> str:
    import secrets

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
    inline: bool = False,
) -> Union[InlineFile, ServedFile]:
    if path is None:
        return {
            "data": _read_inline_bytes(data, binary=binary, name=data_name),
            "format": format,
            "binary": binary,
        }
    if inline:
        return _inline_from_path(path, format, binary)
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


def build_source_with_streamer(
    *,
    topology: Any = None,
    content: Any = None,
    format: Optional[str] = None,
    pdb_id: Optional[str] = None,
    trajectory: Any = None,
    trajectory_content: Any = None,
    trajectory_format: Optional[str] = None,
    preload: bool = False,
    open_streamer: Optional[Callable[[pathlib.Path, str], Any]] = None,
) -> tuple[Source, Any]:
    strict_bool(preload, "preload")
    primary_count = sum(item is not None for item in (topology, content, pdb_id))
    if primary_count > 1:
        raise ValueError("Provide at most one of `topology`, `content`, or `pdb_id`.")
    if trajectory is not None and trajectory_content is not None:
        raise ValueError("Provide at most one of `trajectory` or `trajectory_content`.")

    has_trajectory = trajectory is not None or trajectory_content is not None
    has_extra = (
        any(
            item is not None
            for item in (format, trajectory, trajectory_content, trajectory_format)
        )
        or preload
    )

    if pdb_id is not None:
        if has_extra:
            raise ValueError(
                "`pdb_id` cannot be combined with format, trajectory, or preload options."
            )
        return pdb_source(pdb_id), None

    if primary_count == 0:
        if has_extra:
            raise ValueError(
                "Format, trajectory, and preload options require `topology` or `content`."
            )
        return {"kind": "empty"}, None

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
            inline=preload,
        )
        return {"kind": "structure", "model": model}, None

    model_fmt, model_binary = _model_format(
        resolved_path, format, "pdb", allow_topology=True
    )
    model = _file_descriptor(
        path=resolved_path,
        data=content,
        format=model_fmt,
        binary=model_binary,
        data_name="content",
        inline=preload,
    )
    try:
        traj_fmt, traj_binary = _trajectory_format(
            resolved_traj_path, trajectory_format
        )
        if resolved_traj_path is not None and open_streamer is not None and not preload:
            streamer = open_streamer(resolved_traj_path, traj_fmt)
            if streamer is not None:
                return (
                    coordinates_source(
                        model,
                        frame_count=streamer.frame_count,
                        atom_count=streamer.atom_count,
                        frames_data=b"",
                        frames_url=None,
                    ),
                    streamer,
                )
        coordinates = _file_descriptor(
            path=resolved_traj_path,
            data=trajectory_content,
            format=traj_fmt,
            binary=traj_binary,
            data_name="trajectory_content",
            inline=preload,
        )
    except BaseException:
        release_files({"model": model})
        raise
    return {"kind": "native", "model": model, "coordinates": coordinates}, None


def build_source(
    *,
    topology: Any = None,
    content: Any = None,
    format: Optional[str] = None,
    pdb_id: Optional[str] = None,
    trajectory: Any = None,
    trajectory_content: Any = None,
    trajectory_format: Optional[str] = None,
    preload: bool = False,
) -> Union[EmptySource, PdbSource, StructureSource, NativeSource]:
    source, _ = build_source_with_streamer(
        topology=topology,
        content=content,
        format=format,
        pdb_id=pdb_id,
        trajectory=trajectory,
        trajectory_content=trajectory_content,
        trajectory_format=trajectory_format,
        preload=preload,
    )
    assert source["kind"] != "coordinates"
    return source


def coordinates_source(
    model: Union[InlineFile, ServedFile],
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
