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

"""Plain-PyTorch paged attention for the host-resident NNPA draft.

vLLM is built with ``VLLM_TARGET_DEVICE=empty`` on this platform, so the CPU
attention backend's ``_C`` kernels are unavailable. The draft only needs a small
paged KV cache on the host, so this backend writes K/V by slot and runs SDPA per
request. It deliberately supports one page layout, ``LBHNC``, and no CUDA graphs.

When ``_C_ZDNN`` provides it, decode tokens and spans of at most
``HOST_KERNEL_MAX_QUERY_TOKENS`` (a speculative step's accepted tokens) run in
one C++ call that reads K/V straight from the pages. Longer spans (prompt
chunks) run on the NNPA when it is there and the cache is fp16 with no sliding
window, else in the same host kernel, which splits them along the queries; SDPA
is left for builds without the kernels.

With ``use_nnpa`` the decode tokens and short prefills run QKᵀ, softmax and PV
on the NNPA through zDNN instead. Each query token becomes its own stack entry
whose visible keys are masked by an additive column bias, the one mask
``zdnn_matmul_op`` can apply. A causal triangle is not a column bias, so a
prefill token carries its own copy of the keys; prefills longer than
``NNPA_MAX_PREFILL_TOKENS`` stay on SDPA to bound that copy.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from spyre_inference.custom_ops.nnpa_linear import (
    host_attention_available,
    host_paged_attention,
    nnpa_attention,
    nnpa_attention_available,
    nnpa_prefill_attention,
    nnpa_prefill_attention_available,
)

NNPA_MAX_PREFILL_TOKENS = 16
HOST_KERNEL_MAX_QUERY_TOKENS = 16
# Additive bias for hidden keys: exp() of it underflows to 0 after softmax's max
# subtraction, and it fits DLFLOAT16 and fp16.
_NNPA_MASKED = -30000.0


@dataclass
class HostAttentionMetadata:
    num_actual_tokens: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    max_query_len: int
    causal: bool = True


def select_query_rows(metadata: HostAttentionMetadata, rows: torch.Tensor) -> HostAttentionMetadata:
    """``metadata`` narrowed to the query tokens at ``rows``, each its own one-token
    span that sees the keys its token saw, for a forward whose KV is already written.
    """
    rows = rows.to(torch.int64)
    num_reqs = metadata.seq_lens.shape[0]
    qsl = metadata.query_start_loc[: num_reqs + 1].to(torch.int64)
    req = torch.searchsorted(qsl[1:], rows, right=True)
    # A span's last token sees seq_len keys; each earlier one sees one fewer.
    seq_lens = metadata.seq_lens.to(torch.int64)[req] - (qsl[req + 1] - 1 - rows)
    n = rows.shape[0]
    return HostAttentionMetadata(
        num_actual_tokens=n,
        query_start_loc=torch.arange(n + 1, dtype=torch.int32),
        seq_lens=seq_lens.to(torch.int32),
        block_table=metadata.block_table.index_select(0, req),
        slot_mapping=torch.full((n,), -1, dtype=torch.int64),
        max_query_len=1,
        causal=metadata.causal,
    )


class HostAttentionMetadataBuilder(AttentionMetadataBuilder[HostAttentionMetadata]):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> HostAttentionMetadata:
        return HostAttentionMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            query_start_loc=common_attn_metadata.query_start_loc,
            seq_lens=common_attn_metadata.seq_lens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            max_query_len=common_attn_metadata.max_query_len,
            causal=bool(common_attn_metadata.causal)
            if isinstance(common_attn_metadata.causal, bool)
            else True,
        )


class HostAttentionBackendImpl(AttentionImpl[HostAttentionMetadata]):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        use_nnpa: bool = False,
    ) -> None:
        if use_nnpa and not nnpa_attention_available():
            raise RuntimeError(
                "NNPA draft attention requires spyre_inference._C_ZDNN built with zDNN "
                "and an NNPA device"
            )
        self.use_nnpa = use_nnpa
        self.use_host_kernel = not use_nnpa and head_size % 16 == 0 and host_attention_available()
        # Prompt chunks: Q·Kᵀ and P·V of a 512-token chunk are far more work
        # than the host cores do quickly, and the NNPA does it per tile.
        self.use_nnpa_prefill = (
            not use_nnpa and not sliding_window and nnpa_prefill_attention_available()
        )
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("HostAttentionBackendImpl supports decoder attention")
        if alibi_slopes or sinks is not None:
            raise NotImplementedError("HostAttentionBackendImpl supports plain decoder attention")
        # Spyre normalizes no soft cap to 0.0, so treat that as unset.
        if logits_soft_cap not in (None, 0, 0.0):
            raise NotImplementedError("HostAttentionBackendImpl does not support logits soft cap")
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads or num_heads
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

    @classmethod
    def allocate_pages(
        cls, num_blocks: int, spec: AttentionSpec, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The kernel addresses storage as [page, token, head, head_size]; every
        # slot is written before it is read, so empty pages are enough. Half
        # pages are kept in fp32: s390x has no fp16 arithmetic, so the kernels
        # would widen every key and value on every read, and the widening on
        # write is exact. Host memory, not the card's, holds them.
        dtype = torch.float32 if spec.dtype in (torch.float16, torch.bfloat16) else spec.dtype
        shape = (num_blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
        return (
            torch.empty(shape, dtype=dtype),
            torch.empty(shape, dtype=dtype),
        )

    @classmethod
    def view_pages(
        cls,
        pages: tuple[torch.Tensor, torch.Tensor],
        num_blocks: int,
        spec: AttentionSpec,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (num_blocks, spec.block_size, spec.num_kv_heads, spec.head_size)
        if tuple(pages[0].shape) != expected:
            raise ValueError(
                f"host KV pages {tuple(pages[0].shape)} cannot be viewed as {expected}"
            )
        return pages

    def _gather(
        self,
        cache: torch.Tensor,
        block_table: torch.Tensor,
        req: int,
        seq_len: int,
        block_size: int,
        window_start: int,
    ) -> torch.Tensor:
        blocks = block_table[req, : (seq_len + block_size - 1) // block_size].long()
        rows = cache.index_select(0, blocks).reshape(-1, self.num_kv_heads, self.head_size)
        return rows[window_start:seq_len]

    def _window_start(self, seq_len: int) -> int:
        if self.sliding_window and self.sliding_window > 0:
            return max(0, seq_len - self.sliding_window)
        return 0

    def _sdpa(self, q, k, v, *, is_causal: bool, attn_mask=None):
        # CPU fp16 matmul is emulated: the O(L^2) prefill attention in fp16 runs
        # ~44x slower than fp32 (4k tokens: 15.7s vs 0.35s per layer), which
        # dominates the host draft's prompt prefill. The attention math always
        # runs in fp32; callers cast the result back to the model dtype.
        compute = torch.float32
        q = q.to(compute)
        k = k.to(compute)
        v = v.to(compute)
        gqa = self.num_heads != self.num_kv_heads
        try:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=is_causal,
                scale=self.scale,
                enable_gqa=gqa,
            )
        except RuntimeError:
            if not gqa:
                raise
            # Some CPU builds have a broken GQA SDPA path. Expand the KV heads
            # only for those builds; the normal path still avoids the copies.
            repeat = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=is_causal,
                scale=self.scale,
            )

    def _forward_prefill(
        self,
        req: int,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        start: int,
        end: int,
        seq_len: int,
        output: torch.Tensor,
    ) -> None:
        query_len = end - start
        window_start = self._window_start(seq_len)
        effective_seq = seq_len - window_start
        k = self._gather(key_cache, block_table, req, seq_len, block_size, window_start).transpose(
            0, 1
        )
        v = self._gather(
            value_cache, block_table, req, seq_len, block_size, window_start
        ).transpose(0, 1)
        q = query[start:end].view(query_len, self.num_heads, self.head_size).transpose(0, 1)
        q = q.unsqueeze(0)
        k = k.unsqueeze(0)
        v = v.unsqueeze(0)
        if query_len == effective_seq:
            attended = self._sdpa(q, k, v, is_causal=True)
        else:
            mask = torch.ones(query_len, effective_seq, dtype=torch.bool, device=q.device).tril(
                diagonal=effective_seq - query_len
            )
            attended = self._sdpa(
                q, k, v, is_causal=False, attn_mask=mask.unsqueeze(0).unsqueeze(0)
            )
        # Attention.forward passes the impl a [tokens, heads, head_size] output.
        output[start:end] = attended.squeeze(0).transpose(0, 1).to(output.dtype)

    def _forward_decode(
        self,
        requests: list[tuple[int, int, int]],
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        output: torch.Tensor,
    ) -> None:
        widths = [seq - self._window_start(seq) for _, _, seq in requests]
        max_width = max(widths)
        num_reqs = len(requests)
        q = torch.stack([query[start] for _, start, _ in requests])
        k = torch.zeros(
            (num_reqs, max_width, self.num_kv_heads, self.head_size),
            dtype=key_cache.dtype,
            device=query.device,
        )
        v = torch.zeros_like(k)
        mask = torch.zeros((num_reqs, max_width), dtype=torch.bool, device=query.device)
        for row, ((req, _, seq_len), width) in enumerate(zip(requests, widths)):
            window_start = seq_len - width
            k[row, :width] = self._gather(
                key_cache, block_table, req, seq_len, block_size, window_start
            )
            v[row, :width] = self._gather(
                value_cache, block_table, req, seq_len, block_size, window_start
            )
            mask[row, :width] = True
        # SDPA wants [batch, heads, seq, head]; the cache is [page, token, head, head].
        q = q.unsqueeze(2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attended = self._sdpa(q, k, v, is_causal=False, attn_mask=mask.unsqueeze(1).unsqueeze(1))
        attended = attended.squeeze(2).to(output.dtype)
        for row, (_, start, _) in enumerate(requests):
            output[start] = attended[row]

    def _forward_nnpa(
        self,
        requests: list[tuple[int, int, int, int]],
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        output: torch.Tensor,
    ) -> None:
        """Attention for ``(req, start, end, seq_len)`` query spans on the NNPA."""
        # One row per query token: (output index, first visible key, end of keys).
        rows: list[tuple[int, int, int]] = []
        for _, start, end, seq_len in requests:
            for i in range(end - start):
                key_end = seq_len - (end - start) + i + 1
                rows.append((start + i, self._window_start(key_end), key_end))
        width = max(key_end - first for _, first, key_end in rows)
        num_rows = len(rows)
        group = self.num_heads // self.num_kv_heads

        if num_rows == 1:
            # One visible key per row means the whole operand is the row: cast
            # straight into it instead of allocating a buffer and copying.
            req, _, _, seq_len = requests[0]
            lo = self._window_start(seq_len)
            rk = self._gather(key_cache, block_table, req, seq_len, block_size, lo)
            rv = self._gather(value_cache, block_table, req, seq_len, block_size, lo)
            kt = rk.permute(1, 2, 0).to(torch.float32).unsqueeze(0)
            vt = rv.permute(1, 0, 2).to(torch.float32).unsqueeze(0)
            mask = torch.zeros((1, width), dtype=torch.float32)
        else:
            # Permute and cast in one pass; leave the padding uninitialised and
            # zero only the lanes a row leaves uncovered.
            kt = torch.empty(
                (num_rows, self.num_kv_heads, self.head_size, width), dtype=torch.float32
            )
            vt = torch.empty(
                (num_rows, self.num_kv_heads, width, self.head_size), dtype=torch.float32
            )
            mask = torch.full((num_rows, width), _NNPA_MASKED, dtype=torch.float32)
            row = 0
            for req, start, end, seq_len in requests:
                # Gather the request's keys once; its rows slice their own window.
                lo = self._window_start(seq_len - (end - start) + 1)
                req_k = self._gather(key_cache, block_table, req, seq_len, block_size, lo)
                req_v = self._gather(value_cache, block_table, req, seq_len, block_size, lo)
                for _ in range(end - start):
                    _, first, key_end = rows[row]
                    n = key_end - first
                    kt[row, :, :, :n] = (
                        req_k[first - lo : key_end - lo].permute(1, 2, 0).to(torch.float32)
                    )
                    vt[row, :, :n, :] = (
                        req_v[first - lo : key_end - lo].permute(1, 0, 2).to(torch.float32)
                    )
                    if n < width:
                        kt[row, :, :, n:] = 0.0
                        vt[row, :, n:, :] = 0.0
                    mask[row, :n] = 0.0
                    row += 1

        index = torch.tensor([out for out, _, _ in rows], dtype=torch.long)
        q = (query.index_select(0, index).float() * self.scale).view(
            num_rows * self.num_kv_heads, group, self.head_size
        )
        kt = kt.reshape(-1, self.head_size, width)
        vt = vt.reshape(-1, width, self.head_size)
        mask = mask.repeat_interleave(self.num_kv_heads, dim=0)
        attended = nnpa_attention(
            q.contiguous(), kt.contiguous(), vt.contiguous(), mask.contiguous()
        )
        output[index] = attended.view(num_rows, self.num_heads, self.head_size).to(output.dtype)

    def write_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: HostAttentionMetadata,
    ) -> None:
        key_cache, value_cache = kv_cache
        num_tokens = attn_metadata.num_actual_tokens
        slots = attn_metadata.slot_mapping[:num_tokens].long()
        valid = slots >= 0
        if not valid.any():
            return
        key = key.reshape(-1, self.num_kv_heads, self.head_size)[:num_tokens]
        value = value.reshape(-1, self.num_kv_heads, self.head_size)[:num_tokens]
        key_cache.view(-1, self.num_kv_heads, self.head_size).index_copy_(
            0, slots[valid], key[valid].to(key_cache.dtype)
        )
        value_cache.view(-1, self.num_kv_heads, self.head_size).index_copy_(
            0, slots[valid], value[valid].to(value_cache.dtype)
        )

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: HostAttentionMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return output
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Host attention does not fuse output quantization")

        key_cache, value_cache = kv_cache
        if key is not None and value is not None:
            self.write_kv(key, value, kv_cache, attn_metadata)

        qsl = attn_metadata.query_start_loc.cpu().tolist()
        seq_lens = attn_metadata.seq_lens.cpu().tolist()
        block_table = attn_metadata.block_table
        block_size = key_cache.shape[1]
        use_kernel = self.use_host_kernel and key_cache.dtype in (query.dtype, torch.float32)
        use_nnpa_prefill = (
            self.use_nnpa_prefill
            and query.dtype == torch.float16
            and key_cache.dtype in (torch.float16, torch.float32)
        )
        kernel_requests = False
        kernel_max_query_len = HOST_KERNEL_MAX_QUERY_TOKENS
        nnpa_prefill = False
        decode_requests: list[tuple[int, int, int]] = []
        nnpa_requests: list[tuple[int, int, int, int]] = []
        for req in range(len(seq_lens)):
            start, end = int(qsl[req]), int(qsl[req + 1])
            query_len = end - start
            if query_len <= 0:
                continue
            seq_len = int(seq_lens[req])
            if use_kernel and query_len <= HOST_KERNEL_MAX_QUERY_TOKENS:
                kernel_requests = True
            elif use_nnpa_prefill and query_len > HOST_KERNEL_MAX_QUERY_TOKENS:
                nnpa_prefill = True
            elif use_kernel:
                kernel_requests = True
                kernel_max_query_len = max(kernel_max_query_len, query_len)
            elif self.use_nnpa and query_len <= NNPA_MAX_PREFILL_TOKENS:
                nnpa_requests.append((req, start, end, seq_len))
            elif query_len == 1:
                decode_requests.append((req, start, seq_len))
            else:
                self._forward_prefill(
                    req,
                    query,
                    key_cache,
                    value_cache,
                    block_table,
                    block_size,
                    start,
                    end,
                    seq_len,
                    output,
                )
        if kernel_requests:
            host_paged_attention(
                output.view(-1, self.num_heads, self.head_size),
                query.view(-1, self.num_heads, self.head_size),
                key_cache,
                value_cache,
                block_table,
                attn_metadata.query_start_loc,
                attn_metadata.seq_lens,
                self.scale,
                self.sliding_window or 0,
                kernel_max_query_len,
            )
        if nnpa_prefill:
            nnpa_prefill_attention(
                output.view(-1, self.num_heads, self.head_size),
                query.view(-1, self.num_heads, self.head_size),
                key_cache,
                value_cache,
                block_table,
                attn_metadata.query_start_loc,
                attn_metadata.seq_lens,
                self.scale,
                HOST_KERNEL_MAX_QUERY_TOKENS + 1,
            )
        if decode_requests:
            self._forward_decode(
                decode_requests,
                query,
                key_cache,
                value_cache,
                block_table,
                block_size,
                output,
            )
        if nnpa_requests:
            self._forward_nnpa(
                nnpa_requests,
                query,
                key_cache,
                value_cache,
                block_table,
                block_size,
                output,
            )
        return output


class HostAttentionBackend(AttentionBackend):
    forward_includes_kv_cache_update = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]

    @staticmethod
    def get_name() -> str:
        return "SPYRE_HOST_ATTN"

    @staticmethod
    def get_impl_cls() -> type[HostAttentionBackendImpl]:
        return HostAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type[HostAttentionMetadataBuilder]:
        return HostAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec=None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER
