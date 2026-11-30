# Copyright 2023–2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sample index builders: greedy (cross-document) and best-fit bin packing.

Both use C++ implementations from megatext.data._helpers for speed.
"""

from __future__ import annotations

import numpy as np

from megatext.data._helpers import build_best_fit_sample_idx, build_greedy_sample_idx
from megatext.utils import logging as max_logging

_SUM_CHUNK = 1 << 24  # document positions summed per chunk (~64 MB of int32 lengths)


def _sum_lengths(
    doc_lengths: np.ndarray, document_index: np.ndarray, divisor: int = 0
) -> int:
    """Sum of doc_lengths[document_index] (or of its // divisor) without the full gather.

    document_index spans every epoch, so gathering it at once allocates one
    length per document per epoch, tens of GB for sources with billions of
    documents. Summing in chunks keeps the peak at one chunk.
    """
    total = 0
    for start in range(0, len(document_index), _SUM_CHUNK):
        part = doc_lengths[document_index[start : start + _SUM_CHUNK]]
        if divisor:
            part = part // divisor
        total += int(part.sum(dtype=np.int64))
    return total


def _tokens_per_epoch(doc_lengths: np.ndarray, document_index: np.ndarray, num_epochs: int) -> int:
    """Tokens in one epoch; document_index holds num_epochs shuffled copies of the documents."""
    return _sum_lengths(doc_lengths, document_index) // max(num_epochs, 1)


def build_greedy_sample_index(
    document_index: np.ndarray,
    doc_lengths: np.ndarray,
    seq_len: int,
    add_extra_token: bool = True,
    num_epochs: int = 1,
    tokens_per_epoch: int = 0,
) -> np.ndarray:
    """Build sample index using greedy cross-document concatenation (C++).

    Returns 2-D int64 array of shape (N+1, 2).
    Each row = (doc_index_position, offset_within_doc).
    """
    if tokens_per_epoch <= 0:
        tokens_per_epoch = _tokens_per_epoch(doc_lengths, document_index, num_epochs)

    return build_greedy_sample_idx(
        doc_lengths.astype(np.int32, copy=False),
        document_index.astype(np.int64, copy=False),
        seq_len,
        num_epochs,
        tokens_per_epoch,
        True,  # drop_last_partial_sequence
        1 if add_extra_token else 0,
    )


def build_packed_sample_index(
    document_index: np.ndarray,
    doc_lengths: np.ndarray,
    seq_len: int,
    add_extra_token: bool = True,
    max_chunks_per_sample: int = 0,
    num_epochs: int = 1,
    tokens_per_epoch: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build packed sample index using best-fit bin packing (C++).

    Args:
        document_index: 1-D int64 array of document IDs (shuffled).
        doc_lengths: Per-document token counts (int32, indexed by doc ID).
        seq_len: Target sequence length per sample.
        add_extra_token: Whether samples need an extra token for input/target shift.
        max_chunks_per_sample: Max documents per packed sample (0 = unlimited).
        num_epochs: Number of epochs.
        tokens_per_epoch: Total tokens per epoch.

    Returns:
        chunk_index: ``[N, 3]`` int64 — (doc_id, offset, length).
        sample_index: ``[M+1]`` int64 — boundaries into chunk_index.
    """
    if tokens_per_epoch <= 0:
        tokens_per_epoch = _tokens_per_epoch(doc_lengths, document_index, num_epochs)

    max_chunks_cpp = max_chunks_per_sample if max_chunks_per_sample > 0 else -1
    chunk_index, sample_index = build_best_fit_sample_idx(
        doc_lengths.astype(np.int32, copy=False),
        document_index.astype(np.int64, copy=False),
        seq_len,
        num_epochs,
        tokens_per_epoch,
        True,  # drop_last_partial_sequence
        1 if add_extra_token else 0,
        max_chunks_cpp,
    )
    num_samples = len(sample_index) - 1
    num_full = _sum_lengths(doc_lengths, document_index, divisor=seq_len)
    num_packed = num_samples - num_full
    max_logging.log(
        f"Packing (best_fit/C++): {num_full} full + {num_packed} packed = {num_samples} samples"
    )
    return np.asarray(chunk_index, dtype=np.int64), np.asarray(sample_index, dtype=np.int64)
