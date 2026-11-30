"""Pickle read-only, file-backed memmaps as a file reference instead of their contents.

Grain's ``mp_prefetch`` pickles the data-source object graph once per worker, and
``numpy.memmap`` pickles its whole contents by default, so every worker would copy
every index into RAM. Importing this module registers a reducer that sends only
``(path, dtype, shape, offset, order)`` for memmaps opened read-only. Anything else
(writable or copy-on-write maps, maps with no backing file, non-contiguous views)
keeps numpy's default behaviour of pickling the data.

The reference is only valid where the same file exists unchanged, which holds for
worker processes on the same host reading the index cache.
"""

from __future__ import annotations

import copyreg

import numpy as np


def _memmap_root(mm: np.memmap) -> np.memmap:
    root = mm
    while isinstance(root.base, np.memmap):
        root = root.base
    return root


def _pickle_data(mm: np.memmap):
    return (np.array, (np.asarray(mm),))


def _reduce_memmap(mm: np.memmap):
    """Serialize a read-only memmap as a lightweight file reference when possible."""
    if not (mm.flags["C_CONTIGUOUS"] or mm.flags["F_CONTIGUOUS"]):
        return _pickle_data(mm)

    root = _memmap_root(mm)
    # Results of astype()/copy() are memmap instances with no file behind them.
    if root.filename is None or root.offset is None or getattr(root, "_mmap", None) is None:
        return _pickle_data(mm)
    # Only read-only maps are safe to reopen: a writable map would share writes
    # through the file, and a copy-on-write map ('c') would lose its private changes.
    if root.mode != "r":
        return _pickle_data(mm)

    byte_offset = root.offset + (mm.ctypes.data - root.ctypes.data)
    order = "F" if mm.flags["F_CONTIGUOUS"] and not mm.flags["C_CONTIGUOUS"] else "C"
    return (_rebuild_memmap, (root.filename, mm.dtype, mm.shape, byte_offset, order))


def _rebuild_memmap(filename: str, dtype, shape, offset: int, order: str) -> np.memmap:
    """Reopen a read-only memmap from its serialized file reference."""
    return np.memmap(filename, dtype=dtype, mode="r", offset=offset, shape=shape, order=order)


copyreg.pickle(np.memmap, _reduce_memmap)
