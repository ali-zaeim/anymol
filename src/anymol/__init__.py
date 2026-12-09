"""Interactive molecular structures and trajectories, powered by Mol*."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .molview import MolView

if TYPE_CHECKING:
    from .linked import LinkedView

__version__ = "0.1.0"
__all__ = [
    "LinkedView",
    "MolView",
    "__version__",
]

_LAZY_EXPORTS = {
    "LinkedView": ".linked",
}


def __getattr__(name: str) -> Any:
    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
