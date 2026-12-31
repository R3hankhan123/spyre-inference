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
from vllm.model_executor.models.llama import LlamaDecoderLayer
from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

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
