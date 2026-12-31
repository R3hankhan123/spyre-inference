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
import torch.nn.functional as F

from spyre_inference.custom_ops.nnpa_linear import (
    int8_linear_available,
    int8_linear_forward,
    nnpa_linear_available,
    nnpa_linear_forward,
    nnpa_linear_forward_gated,
    nnpa_linear_forward_normed,
    pack_int8_weight,
    pack_nnpa_weight,
)


def _normed_ref(x, w, wn, eps):
    h = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    return (h * wn.float()) @ w.float().t()


# M <= 2 runs the CPU GEMV over the stickified weight, larger M the NNPA.
_M_PATHS = pytest.mark.parametrize("m", [2, 3, 37])


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
@_M_PATHS
def test_zdnn_linear_matches_torch_for_unaligned_m_and_large_n(m):
    # M is not a multiple of the 32-row stick, and N is wider than one zDNN
    # column chunk, so this exercises padding and N splitting.
    weight = torch.randn(8192, 2560, dtype=torch.float16)
    bias = torch.randn(8192, dtype=torch.float16)
    x = torch.randn(m, 2560, dtype=torch.float16)

    packed = pack_nnpa_weight(weight, bias)
    actual = nnpa_linear_forward(x, packed, 8192)
    expected = F.linear(x, weight, bias)

    torch.testing.assert_close(actual, expected, atol=1.0, rtol=0.02)


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
@_M_PATHS
def test_zdnn_normed_linear_folds_rmsnorm(m):
    torch.manual_seed(0)
    M, K, N, eps = m, 2560, 2048, 1e-5
    x = torch.randn(M, K, dtype=torch.float16)
    norm = torch.rand(K, dtype=torch.float16) + 0.5
    weight = torch.randn(N, K, dtype=torch.float16) * 0.02

    packed = pack_nnpa_weight(weight, None, norm)
    actual = nnpa_linear_forward_normed(x, packed, N, eps)
    expected = _normed_ref(x, weight, norm, eps).to(torch.float16)

    torch.testing.assert_close(actual, expected, atol=0.2, rtol=0.03)


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
@_M_PATHS
def test_zdnn_gated_linear_fuses_silu(m):
    torch.manual_seed(0)
    M, K, H, eps = m, 2560, 2048, 1e-5
    x = torch.randn(M, K, dtype=torch.float16)
    norm = torch.rand(K, dtype=torch.float16) + 0.5
    gate = torch.randn(H, K, dtype=torch.float16) * 0.02
    up = torch.randn(H, K, dtype=torch.float16) * 0.02

    packed = pack_nnpa_weight(torch.cat([gate, up], 0), None, norm)
    actual = nnpa_linear_forward_gated(x, packed, 2 * H, eps)

    h = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    h = h * norm.float()
    expected = (F.silu(h @ gate.float().t()) * (h @ up.float().t())).to(torch.float16)
    torch.testing.assert_close(actual, expected, atol=0.2, rtol=0.03)


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
@pytest.mark.parametrize("threads", [1, 7])
@pytest.mark.parametrize("m", [3, 70])
def test_zdnn_column_chunks_issue_concurrently(threads, m):
    # Each thread issues its own column chunk; 7 threads split N = 1000 and
    # H = 576 into chunks with a partial last one, M = 70 spans several slices.
    torch.manual_seed(0)
    K, N, H, eps = 257, 1000, 576, 1e-5
    x = torch.randn(m, K, dtype=torch.float16)
    norm = torch.rand(K, dtype=torch.float16) + 0.5
    weight = torch.randn(N, K, dtype=torch.float16) * 0.05
    bias = torch.randn(N, dtype=torch.float16)
    gate_up = torch.randn(2 * H, K, dtype=torch.float16) * 0.05

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        plain = nnpa_linear_forward(x, pack_nnpa_weight(weight, bias), N)
        normed = nnpa_linear_forward_normed(x, pack_nnpa_weight(weight, None, norm), N, eps)
        gated = nnpa_linear_forward_gated(x, pack_nnpa_weight(gate_up, None, norm), 2 * H, eps)
    finally:
        torch.set_num_threads(previous)

    torch.testing.assert_close(
        plain.float(), F.linear(x.float(), weight.float(), bias.float()), atol=0.1, rtol=0.03
    )
    torch.testing.assert_close(
        normed.float(), _normed_ref(x, weight, norm, eps), atol=0.1, rtol=0.03
    )
    pre = _normed_ref(x, gate_up, norm, eps)
    torch.testing.assert_close(gated.float(), F.silu(pre[:, :H]) * pre[:, H:], atol=0.1, rtol=0.03)


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
@pytest.mark.parametrize(
    "m,n,k",
    # Ragged 16-column tiles and a partial last 64-column group, K split across
    # threads with a partial last K block, and an LM-head-wide N.
    [(1, 128, 64), (2, 17, 129), (1, 491, 1023), (2, 1000, 2049), (2, 49155, 2048)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_zdnn_gemv_shapes(m, n, k, dtype):
    torch.manual_seed(0)
    x = torch.randn(m, k, dtype=dtype)
    weight = (torch.randn(n, k) / k**0.5).to(dtype)
    bias = torch.randn(n, dtype=dtype)

    actual = nnpa_linear_forward(x, pack_nnpa_weight(weight, bias), n)
    expected = F.linear(x.float(), weight.float(), bias.float())
    torch.testing.assert_close(actual.float(), expected, atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not nnpa_linear_available(), reason="zDNN NNPA is unavailable")
def test_zdnn_gemv_strided_rows():
    # A column slice of a wider activation keeps a row stride larger than K.
    torch.manual_seed(0)
    k, n = 256, 192
    x = torch.randn(2, 2 * k, dtype=torch.float16)[:, :k]
    weight = (torch.randn(n, k) / k**0.5).to(torch.float16)
    out = torch.empty(2, n, dtype=torch.float16)
    torch.ops._spyre_zdnn.zdnn_weight_packed_linear(out, x, pack_nnpa_weight(weight), n)
    expected = F.linear(x.float(), weight.float())
    torch.testing.assert_close(out.float(), expected, atol=3e-2, rtol=3e-2)


def _rel_err(actual, expected):
    return ((actual.float() - expected).norm() / expected.norm()).item()


@pytest.mark.skipif(not int8_linear_available(), reason="NNPA has no int8 matmul")
@pytest.mark.parametrize("threads", [1, 7])
@pytest.mark.parametrize("m", [1, 5, 70])
def test_int8_linear_matches_fp(threads, m):
    # Int8 weights (per output channel), a per-call int8 activation and the
    # outlier channels on the host keep the result within a few percent of the
    # fp product, on every path. N = 1000 and H = 576 leave a partial last
    # 256-column chunk.
    torch.manual_seed(0)
    K, N, H, eps = 2560, 1000, 576, 1e-5
    x = torch.randn(m, 2 * K, dtype=torch.float16)[:, :K]
    # A few channels far larger than the rest, as LLM hidden states have; one
    # int8 scale for the whole call would flatten every other channel.
    x[:, [7, 300, 2001]] *= 60
    norm = torch.rand(K, dtype=torch.float16) + 0.5
    weight = torch.randn(N, K, dtype=torch.float16) * 0.02
    gate_up = torch.randn(2 * H, K, dtype=torch.float16) * 0.02

    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        plain = int8_linear_forward(x, *pack_int8_weight(weight), N)
        normed = int8_linear_forward(x, *pack_int8_weight(weight, norm), N, eps)
        gated = int8_linear_forward(
            x, *pack_int8_weight(gate_up, norm, gated=True), 2 * H, eps, True
        )
    finally:
        torch.set_num_threads(previous)

    assert _rel_err(plain, x.float() @ weight.float().t()) < 0.04
    assert _rel_err(normed, _normed_ref(x, weight, norm, eps)) < 0.04
    pre = _normed_ref(x, gate_up, norm, eps)
    assert _rel_err(gated, F.silu(pre[:, :H]) * pre[:, H:]) < 0.06


@pytest.mark.skipif(not int8_linear_available(), reason="NNPA has no int8 matmul")
def test_int8_linear_non_finite_rows():
    # vLLM's warmup reads unwritten KV pages, so a row can carry NaN or Inf:
    # that row's outputs are NaN, as any GEMM's, and the other rows are exact.
    torch.manual_seed(0)
    K, N, H, eps = 2560, 1000, 576, 1e-5
    x = torch.randn(5, K, dtype=torch.float16)
    x[1, 9] = float("nan")
    x[3, :] = float("inf")
    norm = torch.rand(K, dtype=torch.float16) + 0.5
    weight = torch.randn(N, K, dtype=torch.float16) * 0.02
    gate_up = torch.randn(2 * H, K, dtype=torch.float16) * 0.02
    good = [0, 2, 4]

    plain = int8_linear_forward(x, *pack_int8_weight(weight), N)
    gated = int8_linear_forward(x, *pack_int8_weight(gate_up, norm, gated=True), 2 * H, eps, True)

    assert plain[[1, 3]].isnan().all() and gated[[1, 3]].isnan().all()
    assert _rel_err(plain[good], x[good].float() @ weight.float().t()) < 0.04
    pre = _normed_ref(x[good], gate_up, norm, eps)
    assert _rel_err(gated[good], F.silu(pre[:, :H]) * pre[:, H:]) < 0.06
