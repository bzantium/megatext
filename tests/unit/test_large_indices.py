"""Index dtypes for very large sources and token-width checks."""

import numpy as np
import pytest

from megatext.data.data_sources import _build_document_index, _document_index_dtype


def test_document_index_dtype_boundary():
    limit = np.iinfo(np.int32).max
    assert _document_index_dtype(10) is np.int32
    assert _document_index_dtype(limit) is np.int32  # ids 0 .. limit - 1 fit
    assert _document_index_dtype(limit + 1) is np.int64


def test_document_index_small_source_unchanged():
    """The int32 path still yields the same shuffled order, so existing caches stay valid."""
    idx = _build_document_index(10, 3, np.random.RandomState(42))
    assert idx.dtype == np.int32
    expected = np.empty(30, dtype=np.int32)
    rng = np.random.RandomState(42)
    for i in range(3):
        epoch = np.arange(10, dtype=np.int32)
        rng.shuffle(epoch)
        expected[i * 10 : (i + 1) * 10] = epoch
    np.testing.assert_array_equal(idx, expected)
    for i in range(3):
        assert sorted(idx[i * 10 : (i + 1) * 10].tolist()) == list(range(10))


def test_int32_ids_would_wrap():
    """Why the switch matters: an int32 id just past the limit wraps negative."""
    big = np.array([np.iinfo(np.int32).max + 1], dtype=np.int64)
    assert big.astype(np.int32)[0] < 0
    assert big.astype(_document_index_dtype(int(big[0]) + 1))[0] > 0


@pytest.mark.parametrize("dtype,ok", [(np.uint16, True), (np.int32, True), (np.int64, False)])
def test_arecord_token_width(tmp_path, dtype, ok):
    pytest.importorskip("array_record")
    from array_record.python.array_record_module import ArrayRecordWriter
    from megatext.data.indexed_dataset import ArrayRecordDocDataset, write_index

    prefix = str(tmp_path / "data")
    docs = [np.array([], dtype=dtype), np.arange(5, dtype=dtype), np.arange(7, dtype=dtype)]
    writer = ArrayRecordWriter(f"{prefix}.arecord", "group_size:1")
    for d in docs:
        writer.write(d.tobytes())
    writer.close()
    write_index(f"{prefix}.idx", np.array([len(d) for d in docs], dtype=np.int32))
    if ok:
        ds = ArrayRecordDocDataset(prefix)
        np.testing.assert_array_equal(np.asarray(ds[1]), np.arange(5))
    else:
        with pytest.raises(ValueError, match="bytes per token"):
            ArrayRecordDocDataset(prefix)


@pytest.mark.parametrize("builder", ["greedy", "best_fit"])
def test_cpp_builders_accept_int32_and_int64_indices(builder):
    """Both index dtypes bind to their own C++ overload and give the same result."""
    from megatext.data import packing

    rng = np.random.RandomState(0)
    doc_lengths = rng.randint(1, 300, size=200).astype(np.int32)
    idx64 = np.concatenate([rng.permutation(200) for _ in range(2)]).astype(np.int64)
    idx32 = idx64.astype(np.int32)
    assert packing._index_for_cpp(idx32).dtype == np.int32
    if builder == "greedy":
        a = packing.build_greedy_sample_index(idx32, doc_lengths, seq_len=64, num_epochs=2)
        b = packing.build_greedy_sample_index(idx64, doc_lengths, seq_len=64, num_epochs=2)
        np.testing.assert_array_equal(a, b)
    else:
        a = packing.build_packed_sample_index(idx32, doc_lengths, seq_len=64, num_epochs=2)
        b = packing.build_packed_sample_index(idx64, doc_lengths, seq_len=64, num_epochs=2)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)


def test_greedy_default_tokens_per_epoch_with_epochs():
    """Without tokens_per_epoch, two epochs must not count the tokens twice."""
    from megatext.data.packing import build_greedy_sample_index

    doc_lengths = np.array([50] * 10, dtype=np.int32)
    document_index = np.concatenate([np.arange(10), np.arange(10)]).astype(np.int32)
    implicit = build_greedy_sample_index(document_index, doc_lengths, seq_len=20, num_epochs=2)
    explicit = build_greedy_sample_index(document_index, doc_lengths, seq_len=20, num_epochs=2, tokens_per_epoch=500)
    np.testing.assert_array_equal(implicit, explicit)
