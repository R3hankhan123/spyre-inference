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

"""KV store into the head-major paged cache. See ``SpyreAttentionImpl``."""

import torch


def quantize_kv(x, scale, dtype):
    """``x / scale`` saturated to float8; ``spyre.qfp8ch`` on Spyre, where ``.to`` falls
    back to CPU and writes bytes in the wrong in-stick order."""
    fmax = torch.finfo(dtype).max
    if scale != 1.0:
        x = x / scale
    x = torch.clamp(x, -fmax, fmax)
    if x.device.type == "spyre":
        return torch.ops.spyre.qfp8ch(x)  # ty: ignore[invalid-argument-type]
    return x.to(dtype)


def reshape_and_cache_kernel(key, value, k_rows, v_rows, row_index, *, k_scale=None, v_scale=None):
    """Store one head at a time: head-major puts a token's heads block_size rows apart.

    k/v_rows are [num_blocks * num_kv_heads * block_size, head_size] views; row_index is
    one [T] int64 tensor per KV head. A single index over a flattened (T, KV) source does
    not compile (UnalignedStickSplit on the merged row axis). With k/v_scale the rows are
    float8.
    """
    # `key` is a strided view of the fused QKV projection, and the per-head slice of one
    # stores wrong values on device, so the source is materialized here. Not contiguous():
    # at one token the view already reports contiguous. clone() does not fix it either.
    # Quantizing is an elementwise pass too, so it materializes the source the same way.
    if k_scale is None:
        key = key * 1.0
        value = value * 1.0
    else:
        key = quantize_kv(key, k_scale, k_rows.dtype)
        value = quantize_kv(value, v_scale, v_rows.dtype)
    for h, idx in enumerate(row_index):
        k_rows.index_copy_(0, idx, key[:, h])
        v_rows.index_copy_(0, idx, value[:, h])


def reshape_and_cache_wt_kernel(
    key, value, k_pages, v_rows, v_index, blocks, token_rows, eye, *, k_scale, v_scale
):
    """The float8 store with K in QFP8WT ``[num_blocks, KV, D, block_size]``.

    V is stored as reshape_and_cache_kernel stores it. A QFP8WT write must cover whole
    2-row x 64-column sticks, so a token cannot be scattered into its K page; as in
    torch-spyre#5178, whole blocks are rewritten instead, and only the ``blocks`` this
    step writes:

    - the blocks are read back exactly (read_qfp8wt; ``eye`` is a [D, D] identity) and
      viewed token-major, one [KV*D] row per (block, offset);
    - token t's row replaces row ``token_rows[t]``, a row scatter like V's (an outer
      comparison building a one-hot has no stick layout both its vectors can reach);
    - each block is converted to QFP8WT and copied back whole along dim 0.

    ``blocks`` [NB] repeats the null block for its padding; those entries write back what
    they read.
    """
    from spyre_inference.custom_ops.fp8_matmul import read_qfp8wt, to_qfp8wt

    v8 = quantize_kv(value, v_scale, v_rows.dtype)
    for h, idx in enumerate(v_index):
        v_rows.index_copy_(0, idx, v8[:, h])

    num_tokens, num_kv_heads, head_size = key.shape
    num_blocks = blocks.shape[0]
    block_size = k_pages.shape[-1]
    fmax = torch.finfo(k_pages.dtype).max
    # The elementwise pass also materializes the fused-QKV view (see reshape_and_cache_kernel).
    k = torch.clamp(key / k_scale if k_scale != 1.0 else key * 1.0, -fmax, fmax)
    old = read_qfp8wt(k_pages.index_select(0, blocks), eye, key.dtype)  # [NB, KV, D, bs]
    rows = old.permute(0, 3, 1, 2).reshape(num_blocks * block_size, num_kv_heads * head_size)
    rows = rows.index_copy(0, token_rows, k.reshape(num_tokens, num_kv_heads * head_size))
    new = rows.reshape(num_blocks, block_size, num_kv_heads, head_size).permute(0, 2, 3, 1)
    k_pages.index_copy_(0, blocks, to_qfp8wt(new))
