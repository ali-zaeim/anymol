"""Lazy bundle asset loading and lightweight deduplicating ESM shim for MolView."""

from __future__ import annotations

import hashlib
import os
import pathlib
import sys
from typing import Any

__all__ = [
    "bundle_buffers",
    "bundle_hash",
    "handle_bundle_message",
    "shim_esm",
    "use_shim",
]

_STATIC_DIR = pathlib.Path(__file__).parent / "static"
_JS_PATH = _STATIC_DIR / "molstar.js"
_CSS_PATH = _STATIC_DIR / "molstar.css"

_ASSETS: tuple[bytes, bytes, str] | None = None
_SHIM_CACHE: tuple[str, str] | None = None

# Intentionally exports ONLY `render` (no `initialize`, no top-level `await`):
# anywidget 0.11.0's AnyModel._handle_comm_msg awaits `runtime.ready` with a 2s
# timeout, so sending comm requests before `render()` would deadlock.
_SHIM_TEMPLATE = """\
const HASH = "__HASH__";
const KEY = Symbol.for("anymol.bundle.__HASH__");
const asErr = e => (e instanceof Error ? e : new Error(String(e)));
const getDoc = el => el?.ownerDocument || (typeof document !== "undefined" ? document : null);
const abortErr = () => typeof DOMException === "function"
  ? new DOMException("Aborted", "AbortError")
  : Object.assign(new Error("Aborted"), { name: "AbortError" });

function toUint8(b) {
  if (b instanceof Uint8Array) return b;
  if (ArrayBuffer.isView(b)) return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  if (b instanceof ArrayBuffer || Object.prototype.toString.call(b) === "[object ArrayBuffer]") return new Uint8Array(b);
  throw new TypeError("Invalid binary buffer.");
}

function injectCss(el, cssText) {
  const doc = getDoc(el);
  const root = el?.getRootNode?.();
  const target = root?.nodeType === 11 ? root : doc?.head;
  if (!target || !doc || target.querySelector?.('style[data-anymol-css="__HASH__"]')) return;
  const s = doc.createElement("style");
  s.setAttribute("data-anymol-css", HASH);
  s.textContent = cssText;
  target.appendChild(s);
}

function raceAbort(p, signal) {
  if (!signal) return p;
  if (signal.aborted) { p.catch(() => {}); return Promise.reject(abortErr()); }
  return new Promise((res, rej) => {
    const onAbort = () => rej(abortErr());
    const done = fn => v => { signal.removeEventListener("abort", onAbort); fn(v); };
    signal.addEventListener("abort", onAbort, { once: true });
    p.then(done(res), done(rej));
  });
}

function fetchBundle(model, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) { reject(abortErr()); return; }
    const request_id = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
    let settled = false, received = false;
    const cleanup = () => { clearTimeout(timer); model.off?.("msg:custom", onMsg); signal?.removeEventListener("abort", onAbort); };
    const finish = (fn, v) => { if (settled) return; settled = true; cleanup(); fn(v); };
    const onAbort = () => finish(reject, abortErr());
    const timer = setTimeout(() => finish(reject, new Error("Timed out loading Anymol viewer bundle (no active Python kernel). Set ANYMOL_INLINE_ESM=1 before creating views for static HTML export.")), 15000);
    const onMsg = async (content, buffers) => {
      if (settled || received || !content || content.request_id !== request_id) return;
      if (content.type === "anymol_bundle_error") {
        finish(reject, new Error(typeof content.error === "string" && content.error ? content.error : "Failed to load Anymol bundle."));
        return;
      }
      if (content.type !== "anymol_bundle") return;
      if (content.hash !== HASH || !Array.isArray(buffers) || buffers.length < 2) {
        finish(reject, new Error("Invalid Anymol bundle payload."));
        return;
      }
      received = true;
      clearTimeout(timer);
      model.off?.("msg:custom", onMsg);
      try {
        const cssText = new TextDecoder().decode(toUint8(buffers[1]));
        const url = URL.createObjectURL(new Blob([toUint8(buffers[0])], { type: "text/javascript" }));
        let mod;
        try { mod = await import(url); } finally { URL.revokeObjectURL(url); }
        if (typeof mod?.default?.render !== "function") throw new Error("Invalid Anymol bundle module.");
        finish(resolve, { widget: mod.default, cssText });
      } catch (e) { finish(reject, asErr(e)); }
    };
    signal?.addEventListener("abort", onAbort, { once: true });
    model.on("msg:custom", onMsg);
    try { model.send({ type: "anymol_bundle_request", request_id, hash: HASH }); } catch (e) { finish(reject, asErr(e)); }
  });
}

async function ensureBundle(model, signal) {
  const state = (globalThis[KEY] ||= { resolved: null, inflight: null, owner: null });
  let retried = false;
  while (true) {
    if (state.resolved) return state.resolved;
    if (signal?.aborted) throw abortErr();
    let started = false;
    if (!state.inflight) {
      started = true;
      state.owner = model;
      const clear = () => { if (state.inflight === p) { state.inflight = null; state.owner = null; } };
      const p = fetchBundle(model, signal).then(
        res => { state.resolved = res; clear(); return res; },
        err => { clear(); throw err; },
      );
      state.inflight = p;
    }
    try {
      return await raceAbort(state.inflight, signal);
    } catch (err) {
      if (signal?.aborted || started) throw err;
      if (err?.name === "AbortError") continue;
      if (retried) throw err;
      retried = true;
    }
  }
}

async function render(props) {
  let bundle;
  try { bundle = await ensureBundle(props.model, props.signal); } catch (err) {
    if (props.signal?.aborted) return;
    const text = asErr(err).message;
    const doc = getDoc(props.el);
    if (doc?.createElement && typeof props.el?.appendChild === "function") {
      const box = doc.createElement("div");
      if (box.style) box.style.cssText = "padding:12px;font-family:sans-serif;color:#b91c1c;";
      box.textContent = text;
      if (typeof props.el.replaceChildren === "function") props.el.replaceChildren(box);
      else { props.el.textContent = ""; props.el.appendChild(box); }
    } else if (props.el) props.el.textContent = text;
    return;
  }
  if (props.signal?.aborted) return;
  injectCss(props.el, bundle.cssText);
  return await bundle.widget.render(props);
}

export default { render };
"""


def _load_assets() -> tuple[bytes, bytes, str]:
    global _ASSETS
    if _ASSETS is None:
        js_bytes = _JS_PATH.read_bytes()
        css_bytes = _CSS_PATH.read_bytes()
        hasher = hashlib.sha256()
        hasher.update(js_bytes)
        hasher.update(b"\0")
        hasher.update(css_bytes)
        digest = hasher.hexdigest()[:16]
        _ASSETS = (js_bytes, css_bytes, digest)
    return _ASSETS


def _in_marimo_runtime() -> bool:
    if not sys.modules.get("marimo"):
        return False
    try:
        from marimo._runtime.context import get_context

        return get_context() is not None
    except Exception:
        return False


def use_shim() -> bool:
    """Return whether MolView should load its frontend bundle via the deduplicating shim."""
    if os.getenv("ANYWIDGET_HMR") == "1":
        return False
    if os.getenv("ANYMOL_INLINE_ESM") == "1":
        return False
    if _in_marimo_runtime():
        return False
    return True


def bundle_hash() -> str:
    """Return the first 16 hex chars of sha256(js_bytes + b'\\0' + css_bytes)."""
    return _load_assets()[2]


def shim_esm() -> str:
    """Return the cached lightweight ES module shim for deduplicated bundle loading."""
    global _SHIM_CACHE
    digest = bundle_hash()
    if _SHIM_CACHE is None or _SHIM_CACHE[0] != digest:
        _SHIM_CACHE = (digest, _SHIM_TEMPLATE.replace("__HASH__", digest))
    return _SHIM_CACHE[1]


def bundle_buffers() -> tuple[memoryview, memoryview]:
    """Return zero-copy memoryview buffers over the cached JS and CSS assets."""
    js_bytes, css_bytes, _ = _load_assets()
    return (memoryview(js_bytes), memoryview(css_bytes))


def handle_bundle_message(widget: Any, content: Any) -> bool:
    """Handle `anymol_bundle_request` custom comm messages; return True if handled."""
    if not isinstance(content, dict) or content.get("type") != "anymol_bundle_request":
        return False
    req_id = content.get("request_id")
    if not isinstance(req_id, str) or not req_id or len(req_id) > 128:
        return True
    req_hash = content.get("hash")
    if isinstance(req_hash, str) and req_hash == bundle_hash():
        widget.send(
            {"type": "anymol_bundle", "request_id": req_id, "hash": req_hash},
            buffers=list(bundle_buffers()),
        )
    else:
        widget.send(
            {
                "type": "anymol_bundle_error",
                "request_id": req_id,
                "error": "Bundle version mismatch. Reload the notebook cell.",
            }
        )
    return True
