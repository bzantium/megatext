from __future__ import annotations

import copyreg

import numpy as np


def _memmap_root(mm: np.memmap) -> np.memmap:
    root = mm
    while isinstance(root.base, np.memmap):
        root = root.base
    return root


def _reduce_memmap(mm: np.memmap):
    """ Serialize a memmap as a lightweight file reference when possible"""
    if not (mm.flags["C_CONTIGUOUS"] or mm.flags["F_CONTIGUOUS"]):
        return (np.array, (np.asarray(mm),))

    root = _memmap_root(mm)
    byte_offset = root.offset + (mm.ctypes.data - root.ctypes.data)
    mode = "r+" if mm.flags.writeable else "r"
    order = "F" if mm.flags["F_CONTIGUOUS"] and not mm.flags["C_CONTIGUOUS"] else "C"
    return (_rebuild_memmap, (root.filename, mm.dtype, mm.shape, byte_offset, mode, order))


def _rebuild_memmap(filename: str, dtype, shape, offset: int, mode: str, order: str) -> np.memmap:
    """Reopen a memmap from its serialized file reference"""
    return np.memmap(filename, dtype=dtype, mode=mode, offset=offset, shape=shape, order=order)


copyreg.pickle(np.memmap, _reduce_memmap)
