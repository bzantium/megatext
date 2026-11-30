"""Tests for the file-reference pickling of read-only memmaps."""

import pickle

import numpy as np
import pytest

from megatext.data import _memmap_pickle  # noqa: F401  (registers the reducer)
from megatext.data.indexed_dataset import make_memmap_view


@pytest.fixture
def npy(tmp_path):
    path = tmp_path / "a.npy"
    np.save(path, np.arange(1000, dtype=np.int64))
    return path


def test_read_only_memmap_pickles_as_reference(npy):
    a = np.load(npy, mmap_mode="r")
    data = pickle.dumps(a)
    assert len(data) < 1000  # a reference, not 8,000 bytes of data
    b = pickle.loads(data)
    assert isinstance(b, np.memmap) and b.mode == "r"
    np.testing.assert_array_equal(a, b)


def test_slice_view_keeps_offset(npy):
    a = np.load(npy, mmap_mode="r")[100:200]
    b = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(b, np.arange(100, 200))


def test_unbacked_memmap_pickles_data(npy):
    a = np.load(npy, mmap_mode="r").astype(np.int32)
    b = pickle.loads(pickle.dumps(a))
    np.testing.assert_array_equal(b, np.arange(1000, dtype=np.int32))


def test_copy_on_write_keeps_private_changes(npy):
    a = np.load(npy, mmap_mode="c")
    a[0] = 7
    b = pickle.loads(pickle.dumps(a))
    assert b[0] == 7
    assert np.load(npy)[0] == 0  # the file is untouched


def test_writable_memmap_pickles_data(npy):
    a = np.load(npy, mmap_mode="r+")
    b = pickle.loads(pickle.dumps(a))
    b[0] = 9
    assert np.load(npy)[0] == 0


def test_make_memmap_view_rejects_short_file(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"\0" * 16)
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    assert len(make_memmap_view(mm, np.int64, 2, 0)) == 2
    with pytest.raises(ValueError, match="too short"):
        make_memmap_view(mm, np.int64, 3, 0)
