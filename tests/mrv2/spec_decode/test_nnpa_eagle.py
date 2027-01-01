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

"""The NNPA EAGLE3 head's host-side glue, without a model load."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from vllm.ir.ops.layernorm import fused_add_rms_norm
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.llama import LlamaAttention, LlamaDecoderLayer
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
from vllm.model_executor.models.llama_eagle3 import LlamaDecoderLayer as Eagle3DecoderLayer
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

from spyre_inference.v1.attention.backends.host_attn import (
    HostAttentionBackendImpl,
    HostAttentionMetadata,
)
from spyre_inference.v1.spec_decode.config import validate_nnpa_draft_config
from spyre_inference.v1.worker.spyre import nnpa_draft_speculator as nds


def _head(draft_vocab: int, vocab: int, hidden: int, g: torch.Generator):
    weight = torch.randn(draft_vocab, hidden, generator=g)
    # A sorted draft vocabulary inside the target's, as speculators' d2t offsets encode it.
    targets = torch.randperm(vocab, generator=g)[:draft_vocab].sort().values
    return SimpleNamespace(
        lm_head=SimpleNamespace(weight=weight),
        logits_processor=lambda head, h: h @ head.weight.T,
        draft_id_to_target_id=targets - torch.arange(draft_vocab),
        config=SimpleNamespace(draft_vocab_size=draft_vocab, vocab_size=vocab),
    )


@pytest.mark.parametrize("seed", range(4))
def test_greedy_draft_matches_upstream_target_vocab_argmax(seed: int) -> None:
    g = torch.Generator().manual_seed(seed)
    model = _head(draft_vocab=300, vocab=1000, hidden=32, g=g)
    hidden = torch.randn(7, 32, generator=g)
    spec = SimpleNamespace(model=model, draft_watermarker=None, acceptance_estimator=None)

    tokens = nds.SpyreNnpaEagleSpeculator.sample_draft(
        spec, hidden, None, None, None, None, None, None
    )

    expected = greedy_argmax(Eagle3LlamaForCausalLM.compute_logits(model, hidden))
    assert torch.equal(tokens, expected)


def test_draft_combines_only_the_real_rows_and_prefills_unpadded(monkeypatch) -> None:
    rows, padded, hidden, aux_width = 5, 8, 16, 3 * 16
    fc = torch.nn.Linear(aux_width, hidden, bias=False)
    calls = []
    model = SimpleNamespace(combine_hidden_states=lambda x: (calls.append(x.shape), fc(x))[1])
    spec = object.__new__(nds.SpyreNnpaEagleSpeculator)
    spec.model = model  # ty: ignore[invalid-assignment]
    spec.hidden_states = torch.full((32, hidden), 7.0)
    spec.prefill_cudagraph_manager = nds._EagerDraftBatchDispatch()  # ty: ignore[invalid-assignment]
    aux = [torch.randn(padded, hidden) for _ in range(3)]
    batch = SimpleNamespace(num_tokens=rows, num_tokens_after_padding=padded)
    seen = {}

    def upstream(self, input_batch, attn, slots, last_hidden, aux_hidden, *args, **kwargs):
        seen.update(last_hidden=last_hidden, aux_hidden=aux_hidden, kwargs=kwargs)
        return "drafts"

    monkeypatch.setattr(nds._HostDraft, "_draft", upstream)
    with torch.no_grad():
        out = nds.SpyreNnpaEagleSpeculator._draft(
            spec, batch, {}, {}, torch.zeros(padded, hidden), aux, num_sampled="n"
        )
        expected = fc(torch.cat([a[:rows] for a in aux], -1))

    assert out == "drafts"
    assert calls == [torch.Size([rows, aux_width])]
    assert seen["aux_hidden"] is None and seen["kwargs"] == {"num_sampled": "n"}
    # Upstream reads the combined states as the head's input, at the target's width.
    assert seen["last_hidden"].shape[0] == padded
    assert seen["last_hidden"].data_ptr() == spec.hidden_states.data_ptr()
    assert torch.allclose(spec.hidden_states[:rows], expected)
    # The draft prefill runs on the real tokens, not the target's bucket.
    desc = spec.prefill_cudagraph_manager.dispatch(3, padded, None)
    assert desc.num_tokens == rows


def _config(method: str, *, aux: bool = True, **spec_overrides):
    spec = SimpleNamespace(
        method=method,
        draft_model_config=SimpleNamespace(
            quantization=None,
            is_multimodal_model=False,
            get_vocab_size=lambda: 128256,
            dtype=torch.bfloat16,
        ),
        enable_adaptive_verification=False,
        draft_sample_method="greedy",
        num_speculative_tokens=3,
        uses_aux_hidden_states=aux,
    )
    vars(spec).update(spec_overrides)
    return SimpleNamespace(
        additional_config={"draft_device": "nnpa"},
        speculative_config=spec,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_seqs=32, max_num_batched_tokens=64),
        model_config=SimpleNamespace(
            quantization=None,
            is_multimodal_model=False,
            get_vocab_size=lambda: 128256,
            dtype=torch.float16,
        ),
    )


def test_eagle3_on_the_nnpa_skips_the_draft_model_vocabulary_and_budget_checks() -> None:
    # 64 tokens is below the standalone draft's 32 x (3 + 2) budget, and its vocab check
    # would refuse a draft vocabulary; neither applies to the head.
    config = _config("eagle3")
    config.speculative_config.draft_model_config.get_vocab_size = lambda: 32000
    validate_nnpa_draft_config(config)
    # The head takes the target's (platform-forced) dtype.
    assert config.speculative_config.draft_model_config.dtype is torch.float16
    with pytest.raises(ValueError, match="max_num_batched_tokens"):
        validate_nnpa_draft_config(_config("draft_model"))


def test_eagle3_on_the_nnpa_needs_auxiliary_hidden_states() -> None:
    with pytest.raises(ValueError, match="auxiliary hidden states"):
        validate_nnpa_draft_config(_config("eagle3", aux=False))


def test_other_methods_are_refused_on_the_nnpa() -> None:
    with pytest.raises(ValueError, match="supports only method in"):
        validate_nnpa_draft_config(_config("eagle"))


def _llama_layer(gate_up_bias: torch.Tensor | None) -> LlamaDecoderLayer:
    # Only the attributes the fold reads; a real layer needs a model config.
    layer = LlamaDecoderLayer.__new__(LlamaDecoderLayer)
    nn.Module.__init__(layer)
    layer.post_attention_layernorm = RMSNorm(64, eps=1e-6)
    layer.post_attention_layernorm.weight.data.uniform_(0.5, 1.5)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Module()
    layer.mlp.gate_up_proj.bias = gate_up_bias
    layer.mlp.act_fn = SiluAndMul()
    return layer


def test_llama_post_attention_norm_and_silu_fold_into_the_gated_projection(
    default_vllm_config,
) -> None:
    layer = _llama_layer(None)
    biased = _llama_layer(torch.zeros(256))
    weight = layer.post_attention_layernorm.weight.detach().clone()
    model = nn.ModuleList([layer, biased])

    nds._fold_llama_mlp_norms(model)

    gate_up = layer.mlp.gate_up_proj
    assert torch.equal(gate_up.nnpa_fold_scale, weight)
    assert gate_up.nnpa_fold_eps == 1e-6 and gate_up.nnpa_gated
    assert isinstance(layer.mlp.act_fn, nn.Identity)
    # The layer still calls post_attention_layernorm(x, residual): only the add is left.
    x, residual = torch.randn(3, 64).half(), torch.randn(3, 64).half()
    hidden, new_residual = layer.post_attention_layernorm(x, residual)
    torch.testing.assert_close(hidden, x + residual)
    assert hidden is new_residual
    # A biased projection cannot take the fold and keeps its norm.
    assert isinstance(biased.post_attention_layernorm, RMSNorm)
    assert not hasattr(biased.mlp.gate_up_proj, "nnpa_gated")


def test_host_rms_norm_forward_keeps_the_callers_residual(default_vllm_config, monkeypatch):
    # A reference stands in for the kernel (it updates residual in place, as the
    # kernel does); the forward must hand it a copy, since the EAGLE-3 head's
    # residual is the speculator's hidden-state input.
    def reference(out, x, residual, weight, eps):
        normed, added = fused_add_rms_norm(x, residual.clone(), weight, eps)
        out.copy_(normed)
        residual.copy_(added)

    monkeypatch.setattr(nds, "host_rms_norm", reference)
    norm = RMSNorm(64, eps=1e-5)
    norm.weight.data = (torch.rand(64) + 0.5).half()
    x, residual = torch.randn(2, 3, 64).half(), torch.randn(2, 3, 64).half()
    before = residual.clone()

    out, added = nds._host_rms_norm_forward(norm, x, residual)

    expected, expected_added = fused_add_rms_norm(x, residual.clone(), norm.weight.data, 1e-5)
    assert torch.equal(residual, before)
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(added, expected_added)


class _Proj(nn.Module):
    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.linear = nn.Linear(n_in, n_out, bias=False)

    def forward(self, x):
        return self.linear(x), None


class _HostAttention(nn.Module):
    """vLLM's Attention reduced to the host backend over one fixed batch."""

    layer_name = "draft.self_attn.attn"

    def __init__(self, impl, kv_cache, metadata) -> None:
        super().__init__()
        self.impl, self.kv_cache, self.metadata = impl, kv_cache, metadata
        self.num_heads, self.head_size = impl.num_heads, impl.head_size

    def forward(self, q, k, v):
        out = torch.zeros(q.shape[0], self.num_heads, self.head_size)
        self.impl.forward(
            self,
            q.reshape(-1, self.num_heads, self.head_size),
            k.reshape(-1, self.impl.num_kv_heads, self.head_size),
            v.reshape(-1, self.impl.num_kv_heads, self.head_size),
            self.kv_cache,
            self.metadata,
            out,
        )
        return out.flatten(1)


def _eagle3_layer(attn: _HostAttention, hidden: int) -> Eagle3DecoderLayer:
    layer = Eagle3DecoderLayer.__new__(Eagle3DecoderLayer)
    nn.Module.__init__(layer)
    layer.layer_idx = 0
    layer.input_layernorm = RMSNorm(hidden, eps=1e-6)
    layer.hidden_norm = RMSNorm(hidden, eps=1e-6)
    layer._residual_norm = layer._norm_after_residual
    self_attn = LlamaAttention.__new__(LlamaAttention)
    nn.Module.__init__(self_attn)
    q_size = attn.num_heads * attn.head_size
    kv_size = attn.impl.num_kv_heads * attn.head_size
    self_attn.q_size, self_attn.kv_size = q_size, kv_size
    self_attn.qkv_proj = _Proj(2 * hidden, q_size + 2 * kv_size)
    # Position-dependent, like RoPE, so a row paired with the wrong position shows.
    self_attn.rotary_emb = lambda pos, q, k: (
        q * (1 + 0.01 * pos[:, None]),
        k * (1 - 0.01 * pos[:, None]),
    )
    self_attn.o_proj = _Proj(q_size, hidden)
    self_attn.attn = attn
    layer.self_attn = self_attn
    layer.post_attention_layernorm = RMSNorm(hidden, eps=1e-6)
    layer.mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
    return layer


def test_row_pruned_eagle3_layer_matches_the_full_layer_at_its_rows(
    default_vllm_config, monkeypatch
):
    # A decode, a verify span whose last accepted token is mid-span, and a prompt
    # chunk: the pruned layer writes the same KV and gives the full layer's rows.
    torch.manual_seed(0)
    hidden, num_heads, num_kv_heads, head_size, block_size = 32, 4, 2, 16, 4
    query_lens, seq_lens = [1, 4, 20], [7, 7, 26]
    qsl = [0, 1, 5, 25]
    pages = [(n + block_size - 1) // block_size for n in seq_lens]
    block_table = torch.zeros(3, max(pages), dtype=torch.int32)
    order, used = torch.randperm(sum(pages), dtype=torch.int32), 0
    for req, n in enumerate(pages):
        block_table[req, :n] = order[used : used + n]
        used += n
    positions, slots = [], []
    for req, (n, seq_len) in enumerate(zip(query_lens, seq_lens)):
        for pos in range(seq_len - n, seq_len):
            positions.append(pos)
            slots.append(int(block_table[req, pos // block_size]) * block_size + pos % block_size)
    metadata = HostAttentionMetadata(
        num_actual_tokens=qsl[-1],
        query_start_loc=torch.tensor(qsl, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        block_table=block_table,
        slot_mapping=torch.tensor(slots, dtype=torch.int64),
        max_query_len=20,
    )
    impl = HostAttentionBackendImpl(
        num_heads=num_heads, head_size=head_size, scale=head_size**-0.5, num_kv_heads=num_kv_heads
    )
    cache = torch.randn(2, sum(pages), block_size, num_kv_heads, head_size)
    full_attn = _HostAttention(impl, (cache[0].clone(), cache[1].clone()), metadata)
    pruned_attn = _HostAttention(impl, (cache[0].clone(), cache[1].clone()), metadata)
    layer = _eagle3_layer(full_attn, hidden)
    pruned = _eagle3_layer(pruned_attn, hidden)
    pruned.load_state_dict(layer.state_dict())
    monkeypatch.setattr(
        nds,
        "get_attention_context",
        lambda name: (pruned_attn.metadata, pruned_attn, pruned_attn.kv_cache, None),
    )
    head = SimpleNamespace(model=SimpleNamespace(layers=nn.ModuleList([pruned])))
    assert nds._install_row_pruning(head) is pruned

    pos = torch.tensor(positions)
    embeds, states = torch.randn(qsl[-1], hidden), torch.randn(qsl[-1], hidden)
    rows = torch.tensor([0, 2, 24])
    with torch.no_grad():
        expected = layer(pos, embeds, states, None)
        pruned.nnpa_output_rows = rows
        actual = pruned(pos, embeds, states, None)
        pruned.nnpa_output_rows = None
        unpruned = pruned(pos, embeds, states, None)

    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e[rows], atol=1e-5, rtol=1e-5)
    assert all(torch.equal(a, b) for a, b in zip(pruned_attn.kv_cache, full_attn.kv_cache))
    # Outside a prefill pass the layer runs upstream's forward.
    for a, e in zip(unpruned, expected):
        torch.testing.assert_close(a, e)


def test_row_pruning_needs_a_one_layer_head(default_vllm_config) -> None:
    impl = HostAttentionBackendImpl(num_heads=2, head_size=16, scale=0.25, num_kv_heads=1)
    attn = _HostAttention(impl, None, None)
    two = SimpleNamespace(
        model=SimpleNamespace(layers=nn.ModuleList([_eagle3_layer(attn, 32) for _ in range(2)]))
    )
    assert nds._install_row_pruning(two) is None


def test_eagle_prefill_samples_from_the_pruned_rows_and_resets_them() -> None:
    # Upstream's bookkeeping, on outputs that already hold one row per request.
    num_reqs, num_tokens, hidden = 3, 9, 8
    spec = object.__new__(nds.SpyreNnpaEagleSpeculator)
    layer = SimpleNamespace(nnpa_output_rows=None)
    spec._pruned_layer = layer  # ty: ignore[invalid-assignment]
    spec.pcp_manager = None
    spec.last_token_indices = torch.tensor([0, 4, 8, 0], dtype=torch.int32)
    spec.input_buffers = SimpleNamespace(positions=torch.arange(100, 100 + num_tokens))
    spec.idx_mapping = torch.arange(num_reqs)
    spec.temperature = spec.seeds = spec.current_draft_step = spec.draft_logits = None
    spec.draft_tokens = torch.zeros(4, 3, dtype=torch.int64)
    spec.hidden_states = torch.zeros(num_tokens, hidden)
    spec.sample_src_positions = torch.zeros(4, dtype=torch.int64)
    seen = {}
    last, feedback = torch.randn(num_reqs, hidden), torch.randn(num_reqs, hidden)

    def run_model(n, *args, **kwargs):
        seen["rows"] = layer.nnpa_output_rows.tolist()
        seen["n"] = n
        return last, feedback

    def sample_draft(hidden_states, src_positions, *args):
        seen["sampled"], seen["src"] = hidden_states, src_positions.tolist()
        return torch.tensor([7, 8, 9])

    spec._run_model = run_model  # ty: ignore[invalid-assignment]
    spec.sample_draft = sample_draft  # ty: ignore[invalid-assignment]
    nds.SpyreNnpaEagleSpeculator._prefill(spec, num_reqs, num_tokens, {}, {}, None)

    assert seen["rows"] == [0, 4, 8] and seen["n"] == num_tokens
    assert layer.nnpa_output_rows is None
    assert seen["sampled"] is last and seen["src"] == [101, 105, 109]
    assert spec.draft_tokens[:num_reqs, 0].tolist() == [7, 8, 9]
    assert torch.equal(spec.hidden_states[:num_reqs], feedback)
    assert spec.input_buffers.positions[:num_reqs].tolist() == [100, 104, 108]
    assert spec.sample_src_positions[:num_reqs].tolist() == [101, 105, 109]
