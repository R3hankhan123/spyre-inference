# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from typing import cast

import pytest
import torch
import torch.nn.functional as F
from vllm.v1.kv_cache_interface import AttentionSpec

from spyre_inference.custom_ops.nnpa_linear import (
    host_attention_available,
    host_paged_attention,
    nnpa_attention,
    nnpa_attention_available,
    nnpa_prefill_attention,
    nnpa_prefill_attention_available,
)
from spyre_inference.v1.attention.backends import host_attn
from spyre_inference.v1.attention.backends.host_attn import (
    HostAttentionBackendImpl,
    HostAttentionMetadata,
    select_query_rows,
)


def test_decode_gqa_matches_sdpa_reference():
    impl = HostAttentionBackendImpl(
        num_heads=2,
        head_size=2,
        scale=0.5,
        num_kv_heads=1,
        kv_cache_dtype="auto",
    )
    spec = SimpleNamespace(block_size=2, num_kv_heads=1, head_size=2, dtype=torch.float32)
    key_cache, value_cache = impl.allocate_pages(1, spec, torch.device("cpu"))

    # Token 0 is already in the page; the forward writes token 1 at slot 1.
    key_cache[0, 0] = torch.tensor([[1.0, 0.0]])
    value_cache[0, 0] = torch.tensor([[1.0, 0.0]])
    key = torch.tensor([[[0.0, 1.0]]])
    value = torch.tensor([[[0.0, 1.0]]])
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    output = torch.empty(1, 2, 2)

    metadata = HostAttentionMetadata(
        num_actual_tokens=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([1], dtype=torch.int64),
        max_query_len=1,
    )
    impl.forward(None, query, key, value, (key_cache, value_cache), metadata, output)

    # Use expanded KV heads for the reference: enable_gqa itself is the broken
    # path on this CPU build, so it cannot be the oracle. The KV tensor is
    # [batch, kv_head, sequence, head].
    kv = (
        torch.stack([torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])], dim=0)
        .unsqueeze(0)
        .unsqueeze(1)
    )
    kv = kv.repeat_interleave(2, dim=1)
    expected = F.scaled_dot_product_attention(query.view(1, 2, 1, 2), kv, kv, scale=0.5).squeeze(2)
    torch.testing.assert_close(output, expected)


def _run_mixed_batch(use_nnpa: bool, sliding_window: int | None, head_size: int = 8):
    # GQA (4 query heads on 2 KV heads); request 0 decodes one token after 6,
    # request 1 prefills 3 tokens after 2 cached ones, across 4-slot pages.
    torch.manual_seed(0)
    num_heads, num_kv_heads, block_size = 4, 2, 4
    impl = HostAttentionBackendImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
        sliding_window=sliding_window,
        use_nnpa=use_nnpa,
    )
    spec = SimpleNamespace(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float32,
    )
    key_cache, value_cache = impl.allocate_pages(4, cast(AttentionSpec, spec), torch.device("cpu"))
    key_cache.normal_()
    value_cache.normal_()

    num_tokens = 4
    query = torch.randn(num_tokens, num_heads, head_size)
    key = torch.randn(num_tokens, num_kv_heads, head_size)
    value = torch.randn(num_tokens, num_kv_heads, head_size)
    output = torch.zeros(num_tokens, num_heads, head_size)
    metadata = HostAttentionMetadata(
        num_actual_tokens=num_tokens,
        query_start_loc=torch.tensor([0, 1, 4], dtype=torch.int32),
        seq_lens=torch.tensor([7, 5], dtype=torch.int32),
        block_table=torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        slot_mapping=torch.tensor([6, 10, 11, 12], dtype=torch.int64),
        max_query_len=3,
    )
    impl.forward(None, query, key, value, (key_cache, value_cache), metadata, output)

    # Per-token oracle over the written cache: token at position p sees keys
    # [max(0, p + 1 - window), p] of its own request.
    keys = key_cache.view(2, 8, num_kv_heads, head_size)
    values = value_cache.view(2, 8, num_kv_heads, head_size)
    expected = torch.empty_like(output)
    for token, (req, pos) in enumerate([(0, 6), (1, 2), (1, 3), (1, 4)]):
        first = max(0, pos + 1 - sliding_window) if sliding_window else 0
        k = keys[req, first : pos + 1].repeat_interleave(2, dim=1).transpose(0, 1)
        v = values[req, first : pos + 1].repeat_interleave(2, dim=1).transpose(0, 1)
        expected[token] = F.scaled_dot_product_attention(
            query[token].unsqueeze(1), k, v, scale=head_size**-0.5
        ).squeeze(1)
    return output, expected


def _reference_attention(q, kt, v, mask):
    return torch.softmax(q @ kt + mask.unsqueeze(1), dim=-1) @ v


@pytest.mark.parametrize("sliding_window", [None, 3])
def test_nnpa_rows_match_oracle_with_reference_kernel(monkeypatch, sliding_window):
    # Checks the row expansion, GQA stacking and masks around the zDNN op
    # on any host by standing a torch reference in for the kernel.
    monkeypatch.setattr(host_attn, "nnpa_attention_available", lambda: True)
    monkeypatch.setattr(host_attn, "nnpa_attention", _reference_attention)
    actual, expected = _run_mixed_batch(use_nnpa=True, sliding_window=sliding_window)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def _run_single_decode(sliding_window: int | None):
    # One request decoding one token after 5 cached ones: takes the
    # single-row path that casts straight into the operand.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 4, 2, 8, 4
    impl = HostAttentionBackendImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
        sliding_window=sliding_window,
        use_nnpa=True,
    )
    spec = SimpleNamespace(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.float32,
    )
    key_cache, value_cache = impl.allocate_pages(2, cast(AttentionSpec, spec), torch.device("cpu"))
    key_cache.normal_()
    value_cache.normal_()

    query = torch.randn(1, num_heads, head_size)
    key = torch.randn(1, num_kv_heads, head_size)
    value = torch.randn(1, num_kv_heads, head_size)
    output = torch.zeros(1, num_heads, head_size)
    metadata = HostAttentionMetadata(
        num_actual_tokens=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([6], dtype=torch.int32),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        slot_mapping=torch.tensor([5], dtype=torch.int64),
        max_query_len=1,
    )
    impl.forward(None, query, key, value, (key_cache, value_cache), metadata, output)

    keys = key_cache.view(1, 8, num_kv_heads, head_size)
    values = value_cache.view(1, 8, num_kv_heads, head_size)
    first = max(0, 6 - sliding_window) if sliding_window else 0
    k = keys[0, first:6].repeat_interleave(2, dim=1).transpose(0, 1)
    v = values[0, first:6].repeat_interleave(2, dim=1).transpose(0, 1)
    expected = F.scaled_dot_product_attention(
        query[0].unsqueeze(1), k, v, scale=head_size**-0.5
    ).squeeze(1)
    return output[0], expected


@pytest.mark.parametrize("sliding_window", [None, 3])
def test_nnpa_single_decode_matches_oracle(monkeypatch, sliding_window):
    monkeypatch.setattr(host_attn, "nnpa_attention_available", lambda: True)
    monkeypatch.setattr(host_attn, "nnpa_attention", _reference_attention)
    actual, expected = _run_single_decode(sliding_window)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not nnpa_attention_available(), reason="zDNN NNPA is unavailable")
@pytest.mark.parametrize("sliding_window", [None, 3])
def test_nnpa_attention_matches_oracle(sliding_window):
    actual, expected = _run_mixed_batch(use_nnpa=True, sliding_window=sliding_window)
    # DLFLOAT16 keeps about 9 mantissa bits through every stage.
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not nnpa_attention_available(), reason="zDNN NNPA is unavailable")
def test_zdnn_attention_kernel_matches_torch_beyond_stick_sizes():
    # W and D cross the 64-column stick and G is not a multiple of the
    # 32-row stick, so this exercises the padded layouts.
    torch.manual_seed(0)
    stacks, group, head_size, width = 5, 3, 128, 300
    q = torch.randn(stacks, group, head_size) * head_size**-0.5
    kt = torch.randn(stacks, head_size, width)
    v = torch.randn(stacks, width, head_size)
    mask = torch.zeros(stacks, width)
    mask[:, 250:] = -30000.0
    actual = nnpa_attention(q, kt, v, mask)
    torch.testing.assert_close(actual, _reference_attention(q, kt, v, mask), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not host_attention_available(), reason="host attention kernel is unavailable")
@pytest.mark.parametrize("sliding_window", [None, 3])
def test_host_kernel_mixed_batch_matches_oracle(sliding_window):
    # head_size 64 routes both requests through the C++ kernel.
    actual, expected = _run_mixed_batch(use_nnpa=False, sliding_window=sliding_window, head_size=64)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def _paged_reference(query, key_cache, value_cache, block_table, qsl, seq_lens, scale, window):
    num_heads, num_kv_heads = query.shape[1], key_cache.shape[2]
    block_size = key_cache.shape[1]
    out = torch.zeros(query.shape, dtype=torch.float32)
    for req, seq_len in enumerate(seq_lens):
        start, end = qsl[req], qsl[req + 1]
        pages = block_table[req, : (seq_len + block_size - 1) // block_size].long()
        k = key_cache[pages].reshape(-1, num_kv_heads, query.shape[2])[:seq_len].float()
        v = value_cache[pages].reshape(-1, num_kv_heads, query.shape[2])[:seq_len].float()
        positions = torch.arange(seq_len - (end - start), seq_len)
        keys = torch.arange(seq_len)
        mask = keys[None, :] <= positions[:, None]
        if window:
            mask &= keys[None, :] > positions[:, None] - window
        group = num_heads // num_kv_heads
        attended = F.scaled_dot_product_attention(
            query[start:end].float().transpose(0, 1),
            k.repeat_interleave(group, 1).transpose(0, 1),
            v.repeat_interleave(group, 1).transpose(0, 1),
            attn_mask=mask,
            scale=scale,
        )
        out[start:end] = attended.transpose(0, 1)
    return out


@pytest.mark.skipif(not host_attention_available(), reason="host attention kernel is unavailable")
@pytest.mark.parametrize("threads", [1, 64])
@pytest.mark.parametrize("sliding_window", [0, 600])
def test_host_kernel_splits_long_contexts_along_keys(threads, sliding_window):
    # At 64 threads the long contexts split along the keys into 4-7 ranges
    # whose partial softmax states are merged (1 thread: unsplit); spans of 5
    # put the causal edge inside one range, and a 600-key window leaves the
    # first ranges empty for every row.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 40, 8, 128, 16
    query_lens = [1, 5, 5, 1]
    seq_lens = [2449, 3001, 260, 1500]
    qsl = [0]
    for n in query_lens:
        qsl.append(qsl[-1] + n)
    pages = [(n + block_size - 1) // block_size for n in seq_lens]
    key_cache = torch.randn(sum(pages), block_size, num_kv_heads, head_size).half()
    value_cache = torch.randn(sum(pages), block_size, num_kv_heads, head_size).half()
    order = torch.randperm(sum(pages), dtype=torch.int32)
    block_table = torch.zeros(len(seq_lens), max(pages), dtype=torch.int32)
    used = 0
    for req, n in enumerate(pages):
        block_table[req, :n] = order[used : used + n]
        used += n
    query = torch.randn(qsl[-1], num_heads, head_size).half()
    output = torch.full_like(query, 7.0)
    scale = head_size**-0.5

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        host_paged_attention(
            output,
            query,
            key_cache,
            value_cache,
            block_table,
            torch.tensor(qsl, dtype=torch.int32),
            torch.tensor(seq_lens, dtype=torch.int32),
            scale,
            sliding_window,
            16,
        )
    finally:
        torch.set_num_threads(previous)

    expected = _paged_reference(
        query, key_cache, value_cache, block_table, qsl, seq_lens, scale, sliding_window
    )
    torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not host_attention_available(), reason="host attention kernel is unavailable")
@pytest.mark.parametrize("threads", [1, 8])
@pytest.mark.parametrize("sliding_window", [0, 50])
def test_host_kernel_splits_prompt_chunks_along_queries(threads, sliding_window):
    # Prompt chunks longer than one query work item (16 tokens), one ending
    # mid-item, next to decode rows; 5 query heads per KV head leave a partial
    # row group, and a chunk that starts its sequence has no context at all.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 40, 8, 64, 16
    query_lens = [40, 1, 33, 4]
    seq_lens = [300, 90, 33, 120]
    qsl = [0]
    for n in query_lens:
        qsl.append(qsl[-1] + n)
    pages = [(n + block_size - 1) // block_size for n in seq_lens]
    key_cache = torch.randn(sum(pages), block_size, num_kv_heads, head_size).half()
    value_cache = torch.randn(sum(pages), block_size, num_kv_heads, head_size).half()
    order = torch.randperm(sum(pages), dtype=torch.int32)
    block_table = torch.zeros(len(seq_lens), max(pages), dtype=torch.int32)
    used = 0
    for req, n in enumerate(pages):
        block_table[req, :n] = order[used : used + n]
        used += n
    query = torch.randn(qsl[-1], num_heads, head_size).half()
    output = torch.full_like(query, 7.0)
    scale = head_size**-0.5

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        host_paged_attention(
            output,
            query,
            key_cache,
            value_cache,
            block_table,
            torch.tensor(qsl, dtype=torch.int32),
            torch.tensor(seq_lens, dtype=torch.int32),
            scale,
            sliding_window,
            max(query_lens),
        )
    finally:
        torch.set_num_threads(previous)

    expected = _paged_reference(
        query, key_cache, value_cache, block_table, qsl, seq_lens, scale, sliding_window
    )
    torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not host_attention_available(), reason="host attention kernel is unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("sliding_window", [0, 7])
def test_host_kernel_paged_spans_match_reference(dtype, sliding_window):
    # Granite-like GQA heads, shuffled pages, decode and speculative spans next
    # to a 17-token span the kernel must leave alone, and a strided query
    # view as a fused QKV split produces.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 32, 8, 128, 16
    query_lens = [1, 5, 0, 1, 17]
    seq_lens = [1, 40, 9, 300, 30]
    qsl = [0]
    for n in query_lens:
        qsl.append(qsl[-1] + n)
    num_pages = sum((n + block_size - 1) // block_size for n in seq_lens)
    key_cache = torch.randn(num_pages, block_size, num_kv_heads, head_size).to(dtype)
    value_cache = torch.randn(num_pages, block_size, num_kv_heads, head_size).to(dtype)
    order = torch.randperm(num_pages, dtype=torch.int32)
    block_table = torch.zeros(len(seq_lens), 32, dtype=torch.int32)
    used = 0
    for req, seq_len in enumerate(seq_lens):
        n = (seq_len + block_size - 1) // block_size
        block_table[req, :n] = order[used : used + n]
        used += n
    fused = torch.randn(qsl[-1], 2 * num_heads * head_size).to(dtype)
    query = fused[:, : num_heads * head_size].view(-1, num_heads, head_size)
    output = torch.full((qsl[-1], num_heads, head_size), 7.0, dtype=dtype)
    scale = head_size**-0.5

    host_paged_attention(
        output,
        query,
        key_cache,
        value_cache,
        block_table,
        torch.tensor(qsl, dtype=torch.int32),
        torch.tensor(seq_lens, dtype=torch.int32),
        scale,
        sliding_window,
        16,
    )

    expected = _paged_reference(
        query, key_cache, value_cache, block_table, qsl, seq_lens, scale, sliding_window
    )
    kernel_rows = qsl[-2]
    torch.testing.assert_close(
        output[:kernel_rows].float(), expected[:kernel_rows], atol=2e-2, rtol=2e-2
    )
    assert torch.all(output[kernel_rows:] == 7.0)


@pytest.mark.skipif(not host_attention_available(), reason="host attention kernel is unavailable")
def test_host_kernel_reads_fp16_zeros_and_subnormals():
    # The fp16 K/V widening is bit-level. Key 0 mixes zeros and subnormals, so
    # it scores ~0; reading either as a normal (2^-15 scale) would score it
    # ~0.03 and move the softmax weight of key 1 by more than the tolerance.
    query = torch.full((1, 1, 16), 64.0, dtype=torch.float16)
    key_cache = torch.zeros(1, 2, 1, 16, dtype=torch.float16)
    key_cache[0, 0, 0, 1::2] = torch.tensor(6e-8, dtype=torch.float16)
    key_cache[0, 1, 0] = 2.0**-10
    value_cache = torch.zeros(1, 2, 1, 16, dtype=torch.float16)
    value_cache[0, 1, 0] = 1.0
    output = torch.empty(1, 1, 16, dtype=torch.float16)
    host_paged_attention(
        output,
        query,
        key_cache,
        value_cache,
        torch.zeros(1, 1, dtype=torch.int32),
        torch.tensor([0, 1], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        1.0,
        0,
        16,
    )
    scores = key_cache[0, :, 0].float() @ query[0, 0].float()
    expected = torch.softmax(scores, 0) @ value_cache[0, :, 0].float()
    torch.testing.assert_close(output[0, 0].float(), expected, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not host_attention_available(), reason="host attention kernel is unavailable")
@pytest.mark.parametrize("threads", [1, 16])
def test_host_kernel_fp32_cache_matches_fp16_cache(threads):
    # The host draft keeps its pages in fp32, widened exactly on write, so the
    # kernel must give bit-identical outputs from them: decode rows, speculative
    # spans, a prompt chunk split along the queries, and a long context split
    # along the keys at 16 threads.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 32, 8, 128, 16
    query_lens = [1, 4, 40, 1]
    seq_lens = [9, 300, 120, 2000]
    qsl, key_cache, value_cache, block_table = _paged_case(
        query_lens, seq_lens, num_heads, num_kv_heads, head_size, block_size
    )
    query = torch.randn(qsl[-1], num_heads, head_size).half()
    args = (
        block_table,
        torch.tensor(qsl, dtype=torch.int32),
        torch.tensor(seq_lens, dtype=torch.int32),
        head_size**-0.5,
        0,
        max(query_lens),
    )
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        from_half = torch.full_like(query, 7.0)
        host_paged_attention(from_half, query, key_cache, value_cache, *args)
        from_float = torch.full_like(query, 7.0)
        host_paged_attention(from_float, query, key_cache.float(), value_cache.float(), *args)
    finally:
        torch.set_num_threads(previous)
    assert torch.equal(from_float, from_half)


def test_host_pages_hold_half_kv_in_fp32():
    impl = HostAttentionBackendImpl(num_heads=2, head_size=16, scale=0.25, num_kv_heads=1)
    for dtype in (torch.float16, torch.bfloat16):
        spec = SimpleNamespace(block_size=4, num_kv_heads=1, head_size=16, dtype=dtype)
        key_cache, value_cache = impl.allocate_pages(
            3, cast(AttentionSpec, spec), torch.device("cpu")
        )
        assert key_cache.dtype == value_cache.dtype == torch.float32
        assert key_cache.shape == (3, 4, 1, 16)


def _paged_case(query_lens, seq_lens, num_heads, num_kv_heads, head_size, block_size):
    qsl = [0]
    for n in query_lens:
        qsl.append(qsl[-1] + n)
    pages = [(n + block_size - 1) // block_size for n in seq_lens]
    key_cache = torch.randn(sum(pages), block_size, num_kv_heads, head_size).half()
    value_cache = torch.randn(sum(pages), block_size, num_kv_heads, head_size).half()
    order = torch.randperm(sum(pages), dtype=torch.int32)
    block_table = torch.zeros(len(seq_lens), max(pages), dtype=torch.int32)
    used = 0
    for req, n in enumerate(pages):
        block_table[req, :n] = order[used : used + n]
        used += n
    return qsl, key_cache, value_cache, block_table


@pytest.mark.skipif(not nnpa_prefill_attention_available(), reason="zDNN NNPA is unavailable")
@pytest.mark.parametrize("threads", [1, 8, 64])
def test_nnpa_prefill_attention_matches_reference(threads):
    # Chunks crossing 64-token tiles, one starting its sequence, one at the
    # 17-token minimum, next to spans the kernel must leave alone; 64 threads
    # split each chunk's tiles into groups.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 32, 8, 128, 16
    query_lens = [200, 1, 64, 17, 5, 130]
    seq_lens = [461, 90, 64, 300, 40, 1000]
    qsl, key_cache, value_cache, block_table = _paged_case(
        query_lens, seq_lens, num_heads, num_kv_heads, head_size, block_size
    )
    fused = torch.randn(qsl[-1], 3 * num_heads * head_size).half()
    query = fused[:, : num_heads * head_size].view(-1, num_heads, head_size)
    output = torch.full((qsl[-1], num_heads, head_size), 7.0, dtype=torch.float16)
    scale = head_size**-0.5

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        nnpa_prefill_attention(
            output,
            query,
            key_cache,
            value_cache,
            block_table,
            torch.tensor(qsl, dtype=torch.int32),
            torch.tensor(seq_lens, dtype=torch.int32),
            scale,
            17,
        )
    finally:
        torch.set_num_threads(previous)

    expected = _paged_reference(query, key_cache, value_cache, block_table, qsl, seq_lens, scale, 0)
    for req, n in enumerate(query_lens):
        rows = slice(qsl[req], qsl[req + 1])
        if n >= 17:
            # DLFLOAT16 keeps about 9 mantissa bits through every stage.
            torch.testing.assert_close(output[rows].float(), expected[rows], atol=3e-2, rtol=3e-2)
        else:
            assert (output[rows] == 7.0).all()


@pytest.mark.skipif(not nnpa_prefill_attention_available(), reason="zDNN NNPA is unavailable")
def test_nnpa_prefill_attention_fp32_cache_matches_fp16_cache():
    # fp16 values reach DLFLOAT16 the same from an FP16 or an FP32 staging copy.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 32, 8, 128, 16
    query_lens = [200, 1, 64]
    seq_lens = [461, 90, 64]
    qsl, key_cache, value_cache, block_table = _paged_case(
        query_lens, seq_lens, num_heads, num_kv_heads, head_size, block_size
    )
    query = torch.randn(qsl[-1], num_heads, head_size).half()
    args = (
        block_table,
        torch.tensor(qsl, dtype=torch.int32),
        torch.tensor(seq_lens, dtype=torch.int32),
        head_size**-0.5,
        17,
    )
    from_half = torch.full_like(query, 7.0)
    nnpa_prefill_attention(from_half, query, key_cache, value_cache, *args)
    from_float = torch.full_like(query, 7.0)
    nnpa_prefill_attention(from_float, query, key_cache.float(), value_cache.float(), *args)
    assert torch.equal(from_float, from_half)


@pytest.mark.parametrize("cache_dtype", [torch.float16, torch.float32])
def test_prompt_chunks_route_to_nnpa_and_short_spans_stay_on_host(monkeypatch, cache_dtype):
    # A prompt chunk goes to the NNPA kernel and only it; the decode and
    # speculative spans take the host path. A reference stands in for the
    # kernel so this runs on any host.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 8, 2, 16, 4
    query_lens = [20, 1, 3]
    seq_lens = [27, 9, 12]
    qsl, key_cache, value_cache, block_table = _paged_case(
        query_lens, seq_lens, num_heads, num_kv_heads, head_size, block_size
    )
    key_cache, value_cache = key_cache.to(cache_dtype), value_cache.to(cache_dtype)
    scale = head_size**-0.5
    calls = []

    def fake_prefill(out, query, k, v, bt, qsl_t, lens_t, scale_, min_query_len):
        calls.append(min_query_len)
        qsl_l, lens_l = qsl_t.tolist(), lens_t.tolist()
        expected = _paged_reference(query, k, v, bt, qsl_l, lens_l, scale_, 0)
        for req in range(len(lens_l)):
            if qsl_l[req + 1] - qsl_l[req] >= min_query_len:
                rows = slice(qsl_l[req], qsl_l[req + 1])
                out[rows] = expected[rows].to(out.dtype)

    monkeypatch.setattr(host_attn, "nnpa_prefill_attention_available", lambda: True)
    monkeypatch.setattr(host_attn, "nnpa_prefill_attention", fake_prefill)
    impl = HostAttentionBackendImpl(
        num_heads=num_heads, head_size=head_size, scale=scale, num_kv_heads=num_kv_heads
    )
    assert impl.use_nnpa_prefill

    query = torch.randn(qsl[-1], num_heads, head_size).half()
    output = torch.full_like(query, 7.0)
    metadata = HostAttentionMetadata(
        num_actual_tokens=qsl[-1],
        query_start_loc=torch.tensor(qsl, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        block_table=block_table,
        slot_mapping=torch.full((qsl[-1],), -1, dtype=torch.int64),
        max_query_len=max(query_lens),
    )
    impl.forward(None, query, None, None, (key_cache, value_cache), metadata, output)

    assert calls == [host_attn.HOST_KERNEL_MAX_QUERY_TOKENS + 1]
    expected = _paged_reference(query, key_cache, value_cache, block_table, qsl, seq_lens, scale, 0)
    torch.testing.assert_close(output.float(), expected, atol=2e-3, rtol=2e-3)


def _rows_case():
    # A decode, a 4-token verify span and a 20-token prompt chunk, across 4-slot pages.
    torch.manual_seed(0)
    num_heads, num_kv_heads, head_size, block_size = 4, 2, 16, 4
    query_lens, seq_lens = [1, 4, 20], [7, 7, 26]
    qsl, key_cache, value_cache, block_table = _paged_case(
        query_lens, seq_lens, num_heads, num_kv_heads, head_size, block_size
    )
    key_cache, value_cache = key_cache.float(), value_cache.float()
    num_tokens = qsl[-1]
    # Each token's slot: page of its position in its request's block table.
    slots = []
    for req, (n, seq_len) in enumerate(zip(query_lens, seq_lens)):
        for pos in range(seq_len - n, seq_len):
            slots.append(int(block_table[req, pos // block_size]) * block_size + pos % block_size)
    metadata = HostAttentionMetadata(
        num_actual_tokens=num_tokens,
        query_start_loc=torch.tensor(qsl, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        block_table=block_table,
        slot_mapping=torch.tensor(slots, dtype=torch.int64),
        max_query_len=max(query_lens),
    )
    impl = HostAttentionBackendImpl(
        num_heads=num_heads,
        head_size=head_size,
        scale=head_size**-0.5,
        num_kv_heads=num_kv_heads,
    )
    query = torch.randn(num_tokens, num_heads, head_size)
    key = torch.randn(num_tokens, num_kv_heads, head_size)
    value = torch.randn(num_tokens, num_kv_heads, head_size)
    return impl, metadata, (key_cache, value_cache), query, key, value


def test_selected_query_rows_attend_as_in_the_full_forward():
    # The rows the EAGLE-3 head samples from (each request's last accepted token,
    # here mid-span too) see exactly the keys they saw in the full batch.
    impl, metadata, kv_cache, query, key, value = _rows_case()
    full = torch.zeros_like(query)
    cache = tuple(c.clone() for c in kv_cache)
    impl.forward(None, query, key, value, cache, metadata, full)

    rows = torch.tensor([0, 2, 24, 13])
    narrowed = select_query_rows(metadata, rows)
    assert narrowed.seq_lens.tolist() == [7, 5, 26, 15]
    subset = torch.zeros(rows.shape[0], *query.shape[1:])
    pruned_cache = tuple(c.clone() for c in kv_cache)
    impl.write_kv(key, value, pruned_cache, metadata)
    impl.forward(None, query[rows], None, None, pruned_cache, narrowed, subset)

    assert all(torch.equal(a, b) for a, b in zip(pruned_cache, cache))
    torch.testing.assert_close(subset, full[rows], atol=1e-5, rtol=1e-5)
