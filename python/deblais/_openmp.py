# SPDX-License-Identifier: MIT OR Apache-2.0
"""Choice of the OpenMP runtime of the compiled core, on Linux.

The core is linked to ``libgomp.so.1`` by name. A process should hold a single
OpenMP runtime: with two of them, each has its own pool of threads and its own
settings, and ``torch.set_num_threads`` only reaches one. PyTorch ships its own
``libgomp.so.1``, so the first runtime found in this order is used:

1. a ``libgomp`` already loaded in the process (``import torch`` came first);
2. the ``libgomp.so.1`` of an installed PyTorch, loaded here without importing
   PyTorch, so that a later ``import torch`` reuses it;
3. the ``libgomp.so.1`` of the system (package ``libgomp1`` or ``libgomp``).

deblais ships no copy of its own.

The dynamic linker resolves a library by its name: once a ``libgomp.so.1`` is
loaded, the core and PyTorch both bind to it.
"""

from __future__ import annotations

import ctypes
import importlib.util
import os
import sys

_NAME = "libgomp.so.1"


def _loaded() -> str | None:
    """Path of the libgomp mapped in this process, if any."""
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.rsplit(" ", 1)[-1].strip()
                if os.path.basename(path).startswith("libgomp"):
                    return path
    except OSError:
        pass
    return None


def _torch_runtime() -> str | None:
    try:
        spec = importlib.util.find_spec("torch")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    # A renamed copy (libgomp-<hash>.so.1) has another soname: it cannot be shared.
    path = os.path.join(os.path.dirname(spec.origin), "lib", _NAME)
    return path if os.path.isfile(path) else None


def preload() -> None:
    """Loads the OpenMP runtime before the compiled core is imported."""
    if not sys.platform.startswith("linux") or _loaded():
        return
    for path in (_torch_runtime(), _NAME):
        if path is None:
            continue
        try:
            ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
            return
        except OSError:
            continue


def runtime() -> str | None:
    """Path of the OpenMP runtime in use, or None when there is none."""
    return _loaded()
