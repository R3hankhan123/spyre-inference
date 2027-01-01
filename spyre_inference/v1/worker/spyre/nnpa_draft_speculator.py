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

"""MRV2 speculators whose draft runs on the host with its linears offloaded to the
NNPA through zDNN: a standalone AR draft model, or an EAGLE3 head fed the Spyre
target's auxiliary hidden states.

The draft is a normal vLLM model loaded on the host. Every module that spyre-
inference replaces out of tree is retyped to its upstream implementation, the
attention layers get the plain-PyTorch paged backend, and every linear gets
``NnpaLinearMethod``. Only integer token ids leave the draft; the target stays
on Spyre.
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import threading
import time
import types
from typing import TYPE_CHECKING, Any, Iterator, cast

import numpy as np
import torch
import torch.nn as nn
from vllm.config import VllmConfig, replace
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention.attention import Attention, get_attention_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.models.granite import GraniteDecoderLayer
from vllm.model_executor.models.llama import LlamaDecoderLayer
from vllm.model_executor.models.llama_eagle3 import LlamaDecoderLayer as Eagle3DecoderLayer
from vllm.v1.attention.backend import AttentionType
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.eagle.speculator import EagleSpeculator
from vllm.v1.worker.gpu.spec_decode.standalone_ar import speculator as standalone_ar

from spyre_inference import envs
from spyre_inference.custom_ops.nnpa_linear import (
    NnpaLinearMethod,
    host_elementwise_available,
    host_rms_norm,
    host_rms_norm_available,
    host_rope,
    host_scaled_add,
)
from spyre_inference.custom_ops.utils import convert
from spyre_inference.v1.attention.backends.host_attn import (
    HostAttentionBackend,
    HostAttentionBackendImpl,
    select_query_rows,
)
from spyre_inference.v1.spec_decode.config import draft_attention_on_nnpa

if TYPE_CHECKING:
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
    from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)


def _size_host_threads(vllm_config: VllmConfig) -> int:
    """Give the rank that runs the host draft a real share of the host CPUs.

    Spyre's ``configure_threading`` divides the host core budget across the TP
    workers (16 cores / 4 workers -> 4 threads each). Only rank 0 executes the
    draft ``propose``; the other ranks just broadcast its result, so they leave
    their host CPUs idle. A 3B decode on 4 threads is memory-bound and starves,
    while the box has ~16 usable cores. Raise the pool on the draft rank only,
    so the other workers keep their small pools and do not oversubscribe it.
    ``SPYRE_DRAFT_THREADS`` overrides the default (half the physical cores).
    """
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or torch.get_num_threads()
    current = torch.get_num_threads()
    target = int(os.environ.get("SPYRE_DRAFT_THREADS", "0")) or max(current, available // 2)
    target = min(target, available) if available else target
    rank = getattr(vllm_config.parallel_config, "rank", 0)
    logger.info(
        "host draft rank=%d torch_threads=%d target=%d cpu_count=%s affinity=%d OMP_NUM_THREADS=%s",
        rank,
        current,
        target,
        os.cpu_count(),
        available,
        os.environ.get("OMP_NUM_THREADS"),
    )
    if rank == 0 and target > current:
        torch.set_num_threads(target)
        return target
    return current


class _SingleTPGroup:
    """A one-rank TP view for building the unsharded draft model."""

    world_size = 1
    rank_in_group = 0
    ranks = (0,)
    cpu_group = None
    device_group = None
    local_rank = 0

    def all_reduce(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x

    def all_gather(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> list[torch.Tensor]:
        return [x]

    def broadcast(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        return x


@contextlib.contextmanager
def _single_tp() -> Iterator[None]:
    """Build the draft without the target's TP sharding.

    vLLM's parallel layers read the process-wide TP group, not the draft's
    ``ParallelConfig``. The draft is replicated on every target rank, so the
    layers must see a one-rank group while they are constructed; after that the
    layers hold ``tp_size=1`` and perform no collectives.
    """
    import vllm.distributed.parallel_state as parallel_state

    original = parallel_state.get_tp_group
    parallel_state.get_tp_group = lambda: _SingleTPGroup()  # type: ignore[assignment]
    try:
        yield
    finally:
        parallel_state.get_tp_group = original


def _host_class(cls: type[nn.Module]) -> type[nn.Module] | None:
    for base in cls.__mro__[1:]:
        if base.__module__.startswith("spyre_inference"):
            continue
        if issubclass(base, nn.Module):
            return base
    return None


def _hostify_attention(model: nn.Module, use_nnpa: bool) -> None:
    for module in list(model.modules()):
        if not isinstance(module, Attention):
            continue
        old = module.impl
        if isinstance(old, HostAttentionBackendImpl):
            continue
        module.attn_backend = HostAttentionBackend
        # The host model has no vLLM PrivateUse1 kernels; call the Python
        # attention function directly instead of the registered torch op.
        module.use_direct_call = True
        module.impl = HostAttentionBackendImpl(
            num_heads=old.num_heads,
            head_size=old.head_size,
            scale=old.scale,
            num_kv_heads=old.num_kv_heads,
            alibi_slopes=getattr(old, "alibi_slopes", None),
            sliding_window=getattr(old, "sliding_window", None),
            kv_cache_dtype=getattr(old, "kv_cache_dtype", "auto"),
            logits_soft_cap=getattr(old, "logits_soft_cap", None),
            attn_type=getattr(old, "attn_type", AttentionType.DECODER),
            kv_sharing_target_layer_name=getattr(old, "kv_sharing_target_layer_name", None),
            sinks=getattr(old, "sinks", None),
            use_nnpa=use_nnpa,
        )


def _fold_granite_norms(model: nn.Module) -> None:
    """Fold each Granite layer's pre-norm into the projection that reads it.

    For a decoder layer with the plain Granite pattern -- separate
    ``input_layernorm`` / ``post_attention_layernorm`` feeding a bias-free
    ``qkv_proj`` / ``gate_up_proj`` -- the RMSNorm's per-channel weight is folded
    into the linear weight at pack time and its per-row 1/rms into the linear's
    output. The norm modules become identities, and the MLP's ``SiluAndMul``
    folds into the gated projection.
    """
    for module in list(model.modules()):
        inorm = getattr(module, "input_layernorm", None)
        post = getattr(module, "post_attention_layernorm", None)
        attn = getattr(module, "self_attn", None)
        mlp = getattr(module, "mlp", None)
        if inorm is None or post is None or attn is None or mlp is None:
            continue
        qkv = getattr(attn, "qkv_proj", None)
        gu = getattr(mlp, "gate_up_proj", None)
        if qkv is None or gu is None or not hasattr(mlp, "act_fn"):
            continue
        if getattr(qkv, "bias", None) is not None or getattr(gu, "bias", None) is not None:
            continue
        if not (hasattr(inorm, "weight") and hasattr(post, "weight")):
            continue
        qkv.nnpa_fold_scale = inorm.weight.detach().clone()
        qkv.nnpa_fold_eps = float(inorm.variance_epsilon)
        gu.nnpa_fold_scale = post.weight.detach().clone()
        gu.nnpa_fold_eps = float(post.variance_epsilon)
        gu.nnpa_gated = True
        module.input_layernorm = nn.Identity()
        module.post_attention_layernorm = nn.Identity()
        mlp.act_fn = nn.Identity()


class _ResidualAdd(nn.Module):
    """A Llama layer's fused add + RMSNorm whose norm was folded into the next
    projection: only ``x + residual`` is left, and it is both outputs."""

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        added = host_scaled_add(residual, x, 1.0) if host_elementwise_available() else x + residual
        return added, added


def _attend_rows(
    attn: Attention, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, rows
) -> torch.Tensor:
    """KV of every token written, attention for the query tokens at ``rows`` only."""
    metadata, _, kv_cache, _ = get_attention_context(attn.layer_name)
    impl = cast(HostAttentionBackendImpl, attn.impl)
    out = torch.zeros(
        rows.shape[0], attn.num_heads, attn.head_size, dtype=query.dtype, device=query.device
    )
    if metadata is None:
        return out.flatten(1)
    impl.write_kv(key, value, kv_cache, metadata)
    impl.forward(
        attn,
        query.reshape(-1, attn.num_heads, attn.head_size),
        None,
        None,
        kv_cache,
        select_query_rows(metadata, rows),
        out,
    )
    return out.flatten(1)


def _row_pruned_eagle3_forward(
    self: Eagle3DecoderLayer,
    positions: torch.Tensor,
    embeds: torch.Tensor,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The one-layer EAGLE-3 head, past its KV write, on ``nnpa_output_rows`` only.

    Every token's KV comes from the layer's input alone, so the other rows feed
    nothing the speculator reads: it keeps each request's last accepted row.
    """
    rows = self.nnpa_output_rows
    if rows is None:
        return type(self).forward(self, positions, embeds, hidden_states, residual)
    embeds = self.input_layernorm(embeds)
    hidden_states, residual = self._residual_norm(hidden_states=hidden_states)
    hidden_states = torch.cat([embeds, hidden_states], dim=-1)
    attn = self.self_attn
    qkv, _ = attn.qkv_proj(hidden_states)
    q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
    q, k = attn.rotary_emb(positions, q, k)
    out = _attend_rows(attn.attn, q.index_select(0, rows), k, v, rows)
    hidden_states, _ = attn.o_proj(out)
    hidden_states, residual = self.post_attention_layernorm(
        hidden_states, residual.index_select(0, rows)
    )
    return self.mlp(hidden_states), residual


def _install_row_pruning(model: nn.Module) -> Eagle3DecoderLayer | None:
    """The head's layer, set up to run past its KV write on selected rows, if the
    head is one host-attention layer; with more, a later layer's KV would need
    every row of the one before."""
    layers = getattr(getattr(model, "model", None), "layers", None)
    if layers is None or len(layers) != 1:
        return None
    layer = layers[0]
    if (
        not isinstance(layer, Eagle3DecoderLayer)
        or layer.layer_idx != 0
        or not isinstance(getattr(layer.self_attn.attn, "impl", None), HostAttentionBackendImpl)
    ):
        return None
    layer.nnpa_output_rows = None
    layer.forward = types.MethodType(_row_pruned_eagle3_forward, layer)
    return layer


def _fold_llama_mlp_norms(model: nn.Module) -> None:
    """Fold each Llama layer's post-attention RMSNorm and SiluAndMul into its gated
    ``gate_up_proj``, as ``_fold_granite_norms`` does for Granite.

    A Llama layer (and the EAGLE-3 head's, which subclasses it) calls
    ``post_attention_layernorm(x, residual)``: the add stays, as
    :class:`_ResidualAdd`, and the projection normalises its input itself.
    """
    for module in list(model.modules()):
        if not isinstance(module, LlamaDecoderLayer):
            continue
        post = getattr(module, "post_attention_layernorm", None)
        mlp = getattr(module, "mlp", None)
        gu = getattr(mlp, "gate_up_proj", None)
        if not isinstance(post, RMSNorm) or gu is None or not isinstance(mlp.act_fn, SiluAndMul):
            continue
        if getattr(gu, "bias", None) is not None or post.variance_size_override is not None:
            continue
        gu.nnpa_fold_scale = post.weight.detach().clone()
        gu.nnpa_fold_eps = float(post.variance_epsilon)
        gu.nnpa_gated = True
        module.post_attention_layernorm = _ResidualAdd()
        mlp.act_fn = nn.Identity()


def _host_rms_norm_forward(self, x, residual=None):
    """RMSNorm.forward_native in one host kernel; a given residual is not modified."""
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    out = torch.empty(rows.shape, dtype=x.dtype)
    if residual is None:
        host_rms_norm(out, rows, None, self.weight.data, self.variance_epsilon)
        return out.view(shape)
    added = residual.reshape(-1, shape[-1]).clone()
    host_rms_norm(out, rows, added, self.weight.data, self.variance_epsilon)
    return out.view(shape), added.view(shape)


def _host_rope_forward(self, positions, query, key=None):
    """RotaryEmbedding.forward_native, rotating in place with one host kernel."""
    cache = self._match_cos_sin_cache_dtype(query)
    host_rope(positions, query, key, self.head_size, cache, self.is_neox_style)
    return query, key


def _granite_layer_forward(self, positions, hidden_states):
    """GraniteDecoderLayer.forward with each residual + x * multiplier in one op."""
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
    hidden_states = host_scaled_add(residual, hidden_states, self.residual_multiplier)
    residual = hidden_states
    hidden_states = self.post_attention_layernorm(hidden_states)
    hidden_states = self.mlp(hidden_states)
    return host_scaled_add(residual, hidden_states, self.residual_multiplier)


def _host_elementwise(model: nn.Module) -> None:
    """Replace the draft's eager fp16 RoPE and residual ops with host kernels.

    On s390x each small fp16 ATen op is slow, and the RoPE alone issues about
    eight per layer. Only the plain RotaryEmbedding math (any cos/sin cache) and
    vLLM's GraniteDecoderLayer are replaced.
    """
    if not host_elementwise_available():
        return
    for module in model.modules():
        cls = type(module)
        if (
            isinstance(module, RotaryEmbedding)
            and cls.forward_static is RotaryEmbedding.forward_static
            and cls.forward_native is RotaryEmbedding.forward_native
        ):
            module._forward_method = types.MethodType(_host_rope_forward, module)
        elif cls is GraniteDecoderLayer:
            module.forward = types.MethodType(_granite_layer_forward, module)
    if not host_rms_norm_available():
        return
    for module in model.modules():
        # Plain weighted fp16/fp32 RMSNorms, e.g. the EAGLE-3 head's input,
        # hidden and final norms; any other dtype keeps the eager path.
        if (
            type(module) is RMSNorm
            and module.has_weight
            and module.variance_size_override is None
            and module.weight.dtype in (torch.float16, torch.float32)
            and module.weight.shape[-1] % 8 == 0
        ):
            module._forward_method = types.MethodType(_host_rms_norm_forward, module)


def hostify_draft(
    model: nn.Module, nnpa_attention: bool = False, fold_norms: bool = False
) -> nn.Module:
    """Turn a vLLM draft built through Spyre's OOT hooks into a host model."""
    for module in list(model.modules()):
        cls = type(module)
        if not cls.__module__.startswith("spyre_inference.custom_ops"):
            continue
        host = _host_class(cls)
        if host is not None:
            module.__class__ = host
            # CustomOp binds its dispatch target at __init__; rebind it to the
            # retyped class so it reaches forward_native instead of forward_oot.
            if hasattr(module, "_forward_method"):
                module._forward_method = module.dispatch_forward(  # type: ignore[attr-defined]
                    compile_native=False
                )

    model.to(device="cpu")
    model.eval()
    if fold_norms:
        _fold_granite_norms(model)
    _fold_llama_mlp_norms(model)

    for module in list(model.modules()):
        if isinstance(module, (LinearBase, ParallelLMHead)):
            module.quant_method = NnpaLinearMethod()
            module.quant_method.process_weights_after_loading(module)

    _hostify_attention(model, nnpa_attention)
    _host_elementwise(model)
    return model


def _torch_prepare_prefill_inputs(
    input_buffers,
    input_batch,
    last_sampled: torch.Tensor,
    num_rejected: torch.Tensor,
    expanded_input_ids: torch.Tensor,
    expanded_positions: torch.Tensor,
    last_token_indices: torch.Tensor,
    max_num_reqs: int,
    max_model_len: int,
) -> int:
    """Host equivalent of standalone AR's Triton prefill-input kernel."""
    num_reqs = input_batch.num_reqs
    qsl = input_batch.query_start_loc.tolist()
    seq_lens = input_batch.seq_lens.tolist()
    rejected = num_rejected.reshape(-1).tolist()
    sampled = last_sampled.reshape(-1).tolist()
    idx_mapping = input_batch.idx_mapping.reshape(-1).tolist()
    input_ids = input_batch.input_ids.tolist()
    positions = input_batch.positions.tolist()

    for req in range(num_reqs):
        q_start, q_next = int(qsl[req]), int(qsl[req + 1])
        seq_len = int(seq_lens[req])
        num_valid = q_next - q_start - int(rejected[req])
        out_start = q_start + req
        total_out = q_next - q_start + 1
        start_pos = int(positions[q_start])
        correction = int(sampled[idx_mapping[req]])
        for j in range(total_out):
            out_idx = out_start + j
            if j < num_valid:
                token = int(input_ids[q_start + j])
            elif j == num_valid:
                token = correction
            else:
                token = 0
            expanded_input_ids[out_idx] = token
            expanded_positions[out_idx] = min(start_pos + j, max_model_len - 1)
        last_token_indices[req] = out_start + num_valid
        input_buffers.query_start_loc[req] = out_start
        input_buffers.seq_lens[req] = min(seq_len + 1, max_model_len)

    total_expanded = input_batch.num_tokens + num_reqs
    input_buffers.query_start_loc[num_reqs] = total_expanded
    input_buffers.query_start_loc[num_reqs + 1 :] = total_expanded
    input_buffers.seq_lens[num_reqs:] = 0
    last_token_indices[num_reqs:] = 0
    return total_expanded


def _select_rows(input_batch: InputBatch, starts: np.ndarray, lens: np.ndarray) -> InputBatch:
    """``input_batch`` with only rows ``[starts[i], starts[i] + lens[i])`` of each request.

    Every request stays in the batch, possibly with no rows: the block tables are laid
    out by batch index. ``seq_lens`` stays too: a caller whose span ends before the
    request's own did must shorten it.
    """
    num_reqs = input_batch.num_reqs
    rows = torch.from_numpy(
        np.concatenate([np.arange(s, s + n, dtype=np.int64) for s, n in zip(starts, lens)])
    )
    query_start_loc = np.zeros(num_reqs + 1, dtype=np.int32)
    query_start_loc[1:] = np.cumsum(lens)
    return dataclasses.replace(
        input_batch,
        num_scheduled_tokens=lens,
        num_tokens=len(rows),
        num_tokens_after_padding=len(rows),
        query_start_loc=torch.from_numpy(query_start_loc),
        query_start_loc_np=query_start_loc,
        input_ids=input_batch.input_ids[rows],
        positions=input_batch.positions[rows],
    )


class _EagerDraftBatchDispatch:
    """Stand-in for a CUDA-graph manager: the draft runs every step eagerly.

    Upstream's speculator always asks a cudagraph manager to size the batch and
    dispatches its prefill/decode through ``dispatch_cg_and_sync_dp``. Spyre has
    no CUDA graphs, so this returns an eager descriptor and never replays.
    ``num_tokens``, when set, caps the batch: the EAGLE prefill runs on the
    target's real tokens, not its bucket padding."""

    num_tokens: int | None = None

    def dispatch(
        self,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int = 0,
        max_query_len: int | None = None,
    ) -> BatchExecutionDescriptor:
        if self.num_tokens is not None:
            num_tokens = min(num_tokens, self.num_tokens)
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
        )

    def specialize_spec_tokens(
        self, desc: BatchExecutionDescriptor, num_speculative_tokens: int
    ) -> BatchExecutionDescriptor:
        return desc

    def run_pw_graph(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("the Spyre draft does not replay CUDA graphs")

    def run_fullgraph(self, *args: Any, **kwargs: Any) -> None:
        raise AssertionError("the Spyre draft does not replay CUDA graphs")


class _HostDraft:
    """The host-draft half of a speculator: an unsharded draft that runs eagerly on
    the target's TP rank 0, which broadcasts its tokens to the other ranks."""

    draft_tokens: torch.Tensor
    vllm_config: VllmConfig
    speculative_config: Any

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        self._draft_threads = _size_host_threads(vllm_config)
        self._logged_draft_threads = False
        super().__init__(vllm_config, device)  # ty: ignore[too-many-positional-arguments]
        self._tp_group: Any = None
        self._tp_rank = 0
        self._tp_size = 1
        self._tp_src = 0

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        # Upstream builds CUDA-graph managers here; install eager stubs instead.
        self.prefill_cudagraph_manager = _EagerDraftBatchDispatch()
        self.decode_cudagraph_manager = _EagerDraftBatchDispatch()

    def capture(self) -> None:
        pass

    def _host_vllm_config(self, model_config) -> VllmConfig:
        """The target's config at TP=1, unquantized, with ``model_config``."""
        spec = self.speculative_config
        cache_config = self.vllm_config.cache_config
        if spec.kv_cache_dtype is not None:
            cache_config = replace(cache_config, cache_dtype=spec.kv_cache_dtype)
        draft_parallel = replace(
            spec.draft_parallel_config,
            tensor_parallel_size=1,
            # Re-derived for TP=1; the target's TP>1 default fails validation.
            dbo_schedule=None,
            rank=self.vllm_config.parallel_config.rank,
        )
        config = replace(
            self.vllm_config,
            model_config=model_config,
            quant_config=None,
            cache_config=cache_config,
            parallel_config=draft_parallel,
        )
        config.parallel_config.data_parallel_index = (
            self.vllm_config.parallel_config.data_parallel_index
        )
        return config

    def _tp(self) -> tuple[Any, int, int, int]:
        if self._tp_group is None:
            from vllm.distributed.parallel_state import get_tp_group

            group = get_tp_group()
            self._tp_group = group
            self._tp_rank = group.rank_in_group
            self._tp_size = group.world_size
            self._tp_src = group.ranks[0]
        return self._tp_group, self._tp_rank, self._tp_size, self._tp_src

    def _use_draft_threads(self) -> int:
        """Size the calling thread's OpenMP pool for the draft; returns its previous size.

        OpenMP thread counts are per calling thread, so a draft that runs on another
        thread than the constructor would keep the worker's small pool."""
        threads = torch.get_num_threads()
        if threads != self._draft_threads:
            torch.set_num_threads(self._draft_threads)
        return threads

    def _draft(self, input_batch, *args: Any, **kwargs: Any) -> torch.Tensor:
        return super().propose(input_batch, *args, **kwargs)

    def propose(self, input_batch, *args: Any, **kwargs: Any) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        tp_group, tp_rank, tp_size, tp_src = self._tp()
        if tp_size > 1 and tp_rank != 0:
            out = self.draft_tokens[:num_reqs]
            torch.distributed.broadcast(out, src=tp_src, group=tp_group.cpu_group)
            return out
        threads = self._use_draft_threads()
        if not self._logged_draft_threads:
            self._logged_draft_threads = True
            logger.info(
                "host draft propose: thread=%s torch_threads=%d target=%d",
                threading.current_thread().name,
                threads,
                self._draft_threads,
            )
        out = self._draft(input_batch, *args, **kwargs)
        if tp_size > 1:
            torch.distributed.broadcast(out, src=tp_src, group=tp_group.cpu_group)
        return out


class SpyreNnpaDraftSpeculator(_HostDraft, standalone_ar.StandaloneARSpeculator):
    """Standalone AR draft on the host, with its linears on the NNPA."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        self._draft_vllm_config: VllmConfig | None = None
        # The batch whose prompt chunks prefill_ahead ran, and which requests those were.
        self._ahead: tuple[InputBatch, np.ndarray] | None = None

    @property
    def attn_vllm_config(self) -> VllmConfig:
        assert self._draft_vllm_config is not None
        return self._draft_vllm_config

    @torch.inference_mode()
    def prefill_ahead(self, input_batch: InputBatch) -> None:
        """Run the draft over the batch's prompt chunks while Spyre runs the target.

        The runner calls this once the target's forward is launched and before sampling
        waits for it. A prompt chunk needs nothing from the target, so only the sampled
        token is left for ``propose``. Decode rows wait: their drafts are not verified yet.
        """
        self._ahead = None
        if not envs.SPYRE_DRAFT_PREFILL_AHEAD or self._tp()[1] != 0:
            return
        num_reqs = input_batch.num_reqs
        starts = input_batch.query_start_loc_np[:num_reqs]
        lens = input_batch.query_start_loc_np[1 : num_reqs + 1] - starts
        # A one-token chunk would only move a forward, not save one.
        ahead = input_batch.is_prefilling_np[:num_reqs] & (lens > 1)
        if input_batch.num_draft_tokens_per_req is not None:
            ahead &= input_batch.num_draft_tokens_per_req[:num_reqs] == 0
        if not ahead.any():
            return

        start_time = time.perf_counter()
        self._use_draft_threads()
        batch = _select_rows(input_batch, starts, np.where(ahead, lens, 0))
        # The speculator's own buffers, which _build_attn_metadata reads; propose refills them.
        self.input_buffers.query_start_loc[: num_reqs + 1] = batch.query_start_loc
        self.input_buffers.seq_lens[:num_reqs] = batch.seq_lens[:num_reqs]
        slot_mappings = self.block_tables.compute_slot_mappings(
            batch.idx_mapping,
            batch.query_start_loc,
            batch.positions,
            batch.num_tokens,
            out=self.expanded_slot_mappings,
        )
        attn_metadata = self._build_attn_metadata(
            num_reqs=num_reqs,
            batch_desc=BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=batch.num_tokens, num_reqs=num_reqs
            ),
            query_start_loc_np=batch.query_start_loc_np,
            seq_lens_cpu_upper_bound=batch.seq_lens_cpu_upper_bound,
            step=0,
            slot_mappings=slot_mappings,
        )
        self._run_model(
            batch.input_ids,
            batch.positions,
            attn_metadata,
            build_slot_mappings_by_layer(slot_mappings, self.kv_cache_config),
            None,
        )
        self._ahead = (input_batch, ahead)
        logger.debug(
            "draft prefill ahead: %d tokens in %.2fms",
            batch.num_tokens,
            (time.perf_counter() - start_time) * 1000,
        )

    def _draft(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Upstream's propose, fed only the rows the draft has not read.

        Upstream feeds the whole target span again. While drafting, the draft already
        wrote the KV of a verify span's first token and of every draft but the last, so
        the last accepted token and the sampled one cover what is missing. A prompt chunk
        that ``prefill_ahead`` ran needs only the sampled token. Upstream takes at least
        one row ahead of that token, so both keep their last accepted one.
        """
        pending, self._ahead = self._ahead, None
        num_reqs = input_batch.num_reqs
        ahead = np.zeros(num_reqs, dtype=bool)
        if pending is not None and pending[0] is input_batch:
            ahead = pending[1]
            if kwargs.get("num_speculative_tokens") == 0 and ahead.all():
                # No drafts wanted (a non-final chunk), and the KV is already written.
                return self.draft_tokens[:num_reqs].fill_(-1)

        starts = input_batch.query_start_loc_np[:num_reqs]
        lens = input_batch.query_start_loc_np[1 : num_reqs + 1] - starts
        drafts = input_batch.num_draft_tokens_per_req
        verified = np.zeros(num_reqs, dtype=bool)
        if drafts is not None:
            # A prefilling row can carry placeholder drafts, which the draft never read.
            verified = (
                ~input_batch.is_prefilling_np[:num_reqs]
                & (drafts[:num_reqs] > 0)
                & (lens == drafts[:num_reqs] + 1)
            )
        narrowed = ahead | verified
        if narrowed.any():
            dropped = np.where(verified, num_rejected[:num_reqs].numpy(), 0)
            # The rejected rows leave the batch, so they leave its lengths and counts too.
            input_batch = dataclasses.replace(
                _select_rows(
                    input_batch,
                    np.where(narrowed, starts + lens - 1 - dropped, starts),
                    np.where(narrowed, 1, lens),
                ),
                seq_lens=input_batch.seq_lens[:num_reqs]
                - torch.from_numpy(dropped).to(input_batch.seq_lens.dtype),
            )
            num_rejected = num_rejected[:num_reqs] - torch.from_numpy(dropped).to(
                num_rejected.dtype
            )
        return super()._draft(
            input_batch,
            attn_metadata,
            slot_mappings,
            last_hidden_states,
            aux_hidden_states,
            num_sampled,
            num_rejected,
            *args,
            **kwargs,
        )

    def _prefill(self, *args: Any, **kwargs: Any):
        # Upstream looks the kernel up at call time. Patch it only for this
        # call so importing this module does not change another speculator.
        original = standalone_ar.prepare_prefill_inputs
        standalone_ar.prepare_prefill_inputs = _torch_prepare_prefill_inputs
        try:
            return super()._prefill(*args, **kwargs)
        finally:
            standalone_ar.prepare_prefill_inputs = original

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        self._draft_vllm_config = self._host_vllm_config(self.draft_model_config)

        from vllm.compilation.backends import set_model_tag

        with set_model_tag("draft_model"), _single_tp():
            model = get_model(vllm_config=self._draft_vllm_config, prefix="draft_model")
        archs = self.draft_model_config.architectures or []
        fold_norms = any("GraniteForCausalLM" in a for a in archs)
        return hostify_draft(model, draft_attention_on_nnpa(self.vllm_config), fold_norms)


class SpyreNnpaEagleSpeculator(_HostDraft, EagleSpeculator):
    """EAGLE3 head on the host, with its linears on the NNPA.

    The Spyre target keeps its auxiliary hidden states on the card; rank 0 copies the
    real rows to the host, where the head's ``fc`` combines them. The head keeps its
    own embedding and lm_head: the target's live on Spyre, split across the ranks.
    """

    model: Eagle3LlamaForCausalLM

    def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
        super().__init__(vllm_config, device)
        # The target's attention metadata is Spyre's; the draft layers rebuild theirs
        # on the host backend's builders.
        self.can_reuse_target_attn_metadata = False
        # Set by load_draft_model for a one-layer head.
        self._pruned_layer: Eagle3DecoderLayer | None = None

    def load_draft_model(
        self, target_model: nn.Module, target_attn_layer_names: set[str]
    ) -> nn.Module:
        # The target's model config stays: the head numbers its layers after the target's.
        config = self._host_vllm_config(self.vllm_config.model_config)

        from vllm.compilation.backends import set_model_tag

        with set_model_tag("eagle_head"), _single_tp():
            model = get_model(vllm_config=config, model_config=self.draft_model_config)
        if not getattr(model, "has_own_embed_tokens", False):
            raise ValueError(
                f"{self.draft_model_config.model} has no embed_tokens of its own; the NNPA "
                "EAGLE head cannot share the target's, which lives on Spyre"
            )
        model = hostify_draft(model, draft_attention_on_nnpa(self.vllm_config))
        self._pruned_layer = _install_row_pruning(model)
        return model

    def _prefill(
        self,
        num_reqs: int,
        num_tokens: int,
        attn_metadata: dict[str, Any] | None,
        slot_mappings: dict[str, torch.Tensor] | None,
        num_tokens_across_dp: torch.Tensor | None,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
        mm_inputs: Any = None,
        skip_sample: bool = False,
    ) -> None:
        """Upstream's draft prefill, with the head past its KV write on the rows it
        samples from: each request's last accepted token, not the whole verify span
        or prompt chunk."""
        layer = self._pruned_layer
        if layer is None or self.pcp_manager is not None:
            return super()._prefill(
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                mm_inputs=mm_inputs,
                skip_sample=skip_sample,
            )
        last_token_indices = self.last_token_indices[:num_reqs].long()
        positions = self.input_buffers.positions[last_token_indices]
        sample_src_positions = positions + 1
        layer.nnpa_output_rows = last_token_indices
        try:
            last_hidden_states, hidden_states = self._run_model(
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp=num_tokens_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                mm_inputs=mm_inputs,
            )
        finally:
            layer.nnpa_output_rows = None
        if skip_sample:
            return
        self.draft_tokens[:num_reqs, 0] = self.sample_draft(
            last_hidden_states,
            sample_src_positions,
            self.idx_mapping[:num_reqs],
            self.temperature,
            self.seeds,
            self.current_draft_step,
            self.draft_logits,
        )
        self.hidden_states[:num_reqs] = hidden_states
        self.input_buffers.positions[:num_reqs] = positions
        self.sample_src_positions[:num_reqs] = sample_src_positions

    def _draft(
        self,
        input_batch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        rows = input_batch.num_tokens
        padded = input_batch.num_tokens_after_padding
        if aux_hidden_states:
            aux = torch.cat([convert(h, device="cpu")[:rows] for h in aux_hidden_states], -1)
            self.hidden_states[:rows] = self.model.combine_hidden_states(aux)
        else:
            # A dummy batch from a target forward that kept no auxiliary states.
            self.hidden_states[:rows].zero_()
        assert isinstance(self.prefill_cudagraph_manager, _EagerDraftBatchDispatch)
        self.prefill_cudagraph_manager.num_tokens = rows
        # Already combined: upstream takes last_hidden_states as the head's input.
        return super()._draft(
            input_batch,
            attn_metadata,
            slot_mappings,
            self.hidden_states[:padded],
            None,
            *args,
            **kwargs,
        )

    def sample_draft(
        self,
        hidden_states: torch.Tensor,
        sample_src_positions: torch.Tensor,
        idx_mapping: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        draft_step: torch.Tensor,
        draft_logits: Any,
        spec_step_idx: int = 0,
        num_steps: int = 1,
    ) -> torch.Tensor:
        if (
            draft_logits is not None
            or self.draft_watermarker is not None
            or self.acceptance_estimator is not None
        ):
            return super().sample_draft(
                hidden_states,
                sample_src_positions,
                idx_mapping,
                temperature,
                seeds,
                draft_step,
                draft_logits,
                spec_step_idx,
                num_steps,
            )
        # Greedy over the draft vocabulary, then into the target's: upstream's
        # compute_logits scatters every row into a -inf target-vocab tensor first.
        model = self.model
        draft_ids = model.logits_processor(model.lm_head, hidden_states).argmax(dim=-1)
        d2t = model.draft_id_to_target_id
        return draft_ids if d2t is None else draft_ids + d2t[draft_ids]
