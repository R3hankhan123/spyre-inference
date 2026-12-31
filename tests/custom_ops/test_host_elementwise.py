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

import pytest
import torch
from vllm.ir.ops.layernorm import fused_add_rms_norm, rms_norm
from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

from spyre_inference.custom_ops.nnpa_linear import (
    host_elementwise_available,
    host_rms_norm,
    host_rms_norm_available,
    host_rope,
    host_scaled_add,
)

pytestmark = pytest.mark.skipif(
    not host_elementwise_available(), reason="host elementwise kernels are unavailable"
)


@pytest.mark.parametrize("is_neox", [True, False])
@pytest.mark.parametrize("rotary_dim", [128, 64])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_host_rope_matches_vllm(is_neox, rotary_dim, dtype):
    # q and k are strided views of a fused qkv row, as GraniteAttention splits it.
    torch.manual_seed(0)
    tokens, heads, kv_heads, head_size = 7, 40, 8, 128
    # RotaryEmbedding._compute_cos_sin_cache, without a vLLM config.
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
    freqs = torch.outer(torch.arange(4096, dtype=torch.float), inv_freq)
    cache = torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype)
    positions = torch.tensor([0, 1, 5, 4095, 17, 300, 2048])
    q_size, kv_size = heads * head_size, kv_heads * head_size
    qkv = torch.randn(tokens, q_size + 2 * kv_size).to(dtype)
    q, k, _ = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q_ref, k_ref = RotaryEmbedding.forward_static(
        positions, q.clone(), k.clone(), head_size, rotary_dim, cache, is_neox
    )

    host_rope(positions, q, k, head_size, cache, is_neox)

    torch.testing.assert_close(q, q_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k, k_ref, atol=2e-2, rtol=2e-2)


def test_host_scaled_add():
    residual = torch.randn(5, 2560).half()
    x = torch.randn(5, 2560).half()
    expected = (residual.float() + x.float() * 0.22).half()
    torch.testing.assert_close(host_scaled_add(residual, x, 0.22), expected, atol=2e-3, rtol=2e-3)


@pytest.mark.skipif(not host_rms_norm_available(), reason="host RMSNorm kernel is unavailable")
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("rows", [1, 37])
def test_host_rms_norm_matches_vllm(dtype, with_residual, rows):
    # out is one half of a concatenation, as the EAGLE-3 head's first layer
    # builds its qkv input; the residual is updated in place.
    torch.manual_seed(0)
    hidden, eps = 4096, 1e-5
    x = torch.randn(rows, hidden, dtype=dtype) * 3
    weight = (torch.rand(hidden) + 0.5).to(dtype)
    residual = torch.randn(rows, hidden, dtype=dtype) if with_residual else None
    cat = torch.full((rows, 2 * hidden), 7.0, dtype=dtype)
    out = cat[:, hidden:]
    updated = residual.clone() if residual is not None else None

    host_rms_norm(out, x, updated, weight, eps)

    if residual is None:
        expected = rms_norm(x, weight, eps)
    else:
        expected, expected_residual = fused_add_rms_norm(x, residual.clone(), weight, eps)
        torch.testing.assert_close(updated, expected_residual, atol=0, rtol=0)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=2e-3)
    assert (cat[:, :hidden] == 7.0).all()
