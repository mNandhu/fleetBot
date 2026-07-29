"""Algorithm registry with automatic discovery.

Every module in this package is imported at package load, so a controller
becomes available the moment its file exists:

.. code-block:: python

    # fleetbot/algorithms/my_planner.py
    from .base import Algorithm, register

    @register
    class MyPlanner(Algorithm):
        key = "my-planner"
        ...

No registration list to update, no wiring anywhere else. The CLI and the web
console read :func:`catalogue`, so a new algorithm shows up in both with its
parameters rendered as controls.

A module that fails to import is reported in :data:`broken` and skipped rather
than taking the whole registry down with it: one half-finished experiment should
not stop you comparing the others.
"""

from __future__ import annotations

import importlib
import pkgutil
import warnings

from .base import Algorithm, Param, catalogue, create, get, register, registry

#: Modules that hold infrastructure rather than controllers.
_SKIP = {"base"}

#: ``{module_name: exception}`` for anything that blew up on import.
broken: dict[str, Exception] = {}


def _discover() -> None:
    for info in pkgutil.iter_modules(__path__):
        if info.name.startswith("_") or info.name in _SKIP:
            continue
        try:
            importlib.import_module(f"{__name__}.{info.name}")
        except Exception as exc:  # noqa: BLE001 - one bad module must not break the rest
            broken[info.name] = exc
            warnings.warn(
                f"skipped algorithm module {info.name!r}: {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )


_discover()

__all__ = [
    "Algorithm",
    "Param",
    "broken",
    "catalogue",
    "create",
    "get",
    "register",
    "registry",
]
