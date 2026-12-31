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

"""Host-resident linear layers that offload their matmuls to the NNPA via zDNN.

The draft model loaded by the NNPA speculator stays on the host: its weights, KV
cache, normalization and RoPE never enter a Spyre or NNPA tensor. The linear
projections call zDNN, which packs each ``[out, in]`` weight once and then runs
``x [tokens, in] @ Wᵀ``. The zDNN kernel keeps the weight packed and runs every
row count, including the short decode batches, on the NNPA. On an NNPA with the
int8 data type (z17) the bias-free projections store int8 weights, half the
bytes a memory-bound decode linear streams. With
``draft_attention='nnpa'`` the host attention backend also calls
:func:`nnpa_attention`.
"""

from typing import cast

import torch
from vllm.model_executor.layers.linear import UnquantizedLinearMethod


def _ensure_extension() -> None:
    ops = getattr(torch.ops, "_spyre_zdnn", None)
    if ops is not None and hasattr(ops, "zdnn_is_available"):
        return
    try:
        import spyre_inference._C_ZDNN  # noqa: F401  # ty: ignore[unresolved-import]
    except ImportError:
        return


def nnpa_linear_available() -> bool:
    """True when ``spyre_inference._C`` was built against zDNN and the NNPA exists."""
    _ensure_extension()
    ops = getattr(torch.ops, "_spyre_zdnn", None)
    if ops is None or not hasattr(ops, "zdnn_is_available"):
        return False
    return bool(ops.zdnn_is_available())


def nnpa_attention_available() -> bool:
    return nnpa_linear_available() and hasattr(torch.ops._spyre_zdnn, "zdnn_attention")


def host_attention_available() -> bool:
    """True when ``_C_ZDNN`` provides the host paged-attention kernel."""
    _ensure_extension()
    ops = getattr(torch.ops, "_spyre_zdnn", None)
    return ops is not None and hasattr(ops, "host_paged_attention")


def host_elementwise_available() -> bool:
    """True when ``_C_ZDNN`` provides the host RoPE and scaled-add kernels."""
    _ensure_extension()
    ops = getattr(torch.ops, "_spyre_zdnn", None)
    return ops is not None and hasattr(ops, "host_rope") and hasattr(ops, "host_scaled_add")


def host_rope(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
) -> None:
    """Rotate ``query`` (and ``key``) ``[tokens, heads * head_size]`` in place."""
    torch.ops._spyre_zdnn.host_rope(  # ty: ignore[invalid-argument-type]
        positions, query, key, head_size, cos_sin_cache, is_neox
    )


def host_scaled_add(residual: torch.Tensor, x: torch.Tensor, scale: float) -> torch.Tensor:
    """``residual + x * scale`` in one pass."""
    return torch.ops._spyre_zdnn.host_scaled_add(  # ty: ignore[invalid-argument-type]
        residual, x, float(scale)
    )


def host_paged_attention(
    out: torch.Tensor,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    sliding_window: int,
    max_query_len: int,
) -> None:
    """Paged attention on the host cores for every request whose query is at most
    ``max_query_len`` tokens; the other requests' rows of ``out`` are untouched."""
    torch.ops._spyre_zdnn.host_paged_attention(
        out,
        query,
        key_cache,
        value_cache,
        block_table.to(torch.int32).contiguous(),
        query_start_loc.to(torch.int32).contiguous(),
        seq_lens.to(torch.int32).contiguous(),
        float(scale),
        int(sliding_window),
        int(max_query_len),
    )


def nnpa_attention(
    q: torch.Tensor, kt: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Stacked ``softmax(q @ kt + mask) @ v`` on the NNPA.

    ``q`` is ``[S, G, D]`` and already scaled, ``kt`` ``[S, D, W]``, ``v``
    ``[S, W, D]`` and ``mask`` ``[S, W]`` an additive bias; all fp32.
    """
    return torch.ops._spyre_zdnn.zdnn_attention(q, kt, v, mask)


def int8_linear_available() -> bool:
    """True when the NNPA runs zDNN's quantized int8 matmul (z17)."""
    if not nnpa_linear_available():
        return False
    ops = torch.ops._spyre_zdnn
    return hasattr(ops, "zdnn_int8_is_available") and bool(ops.zdnn_int8_is_available())


def pack_int8_weight(
    weight: torch.Tensor,
    fold: torch.Tensor | None = None,
    gated: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack ``[out, in]`` as int8 with one scale per output channel.

    ``fold`` is an ``[in]`` RMSNorm weight folded into the weight, as for
    :func:`pack_nnpa_weight`. Returns the NNPA tensors, the fp32 scales and the
    ``[in, out]`` int8 host copy the outlier channels are computed from.
    """
    fold = None if fold is None else fold.detach().contiguous()
    return torch.ops._spyre_zdnn.zdnn_int8_convert_weight(weight.detach().contiguous(), fold, gated)


def int8_linear_forward(
    x: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    host_q: torch.Tensor,
    out_features: int,
    eps: float | None = None,
    gated: bool = False,
) -> torch.Tensor:
    """``x @ Wᵀ`` through the int8 NNPA matmul; ``eps`` applies a folded RMSNorm."""
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    width = out_features // 2 if gated else out_features
    out = torch.empty((flat.shape[0], width), dtype=x.dtype, device=x.device)
    torch.ops._spyre_zdnn.zdnn_int8_linear(
        out, flat, packed, scale, host_q, out_features, -1.0 if eps is None else float(eps), gated
    )
    return out.view(*shape, width)


def pack_nnpa_weight(
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack a host ``[out, in]`` weight and optional bias once for repeated GEMMs.

    ``scale`` is an optional ``[in]`` per-input-channel multiplier folded into
    the weight at pack time (an RMSNorm's weight, so the forward only needs the
    per-row 1/rms factor).
    """
    if not nnpa_linear_available():
        raise RuntimeError("zDNN NNPA linear is unavailable")
    weight = weight.detach().contiguous()
    if bias is not None:
        bias = bias.detach().contiguous()
    if scale is not None:
        return torch.ops._spyre_zdnn.zdnn_convert_weight_packed_scaled(
            weight, bias, scale.detach().contiguous()
        )
    return torch.ops._spyre_zdnn.zdnn_convert_weight_packed(weight, bias)


def nnpa_linear_forward(x: torch.Tensor, packed: torch.Tensor, out_features: int) -> torch.Tensor:
    """``x @ Wᵀ + b`` with ``packed`` from :func:`pack_nnpa_weight`."""
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    out = torch.empty((flat.shape[0], out_features), dtype=x.dtype, device=x.device)
    torch.ops._spyre_zdnn.zdnn_weight_packed_linear(out, flat, packed, out_features)
    return out.view(*shape, out_features)


def nnpa_linear_forward_normed(
    x: torch.Tensor, packed: torch.Tensor, out_features: int, eps: float
) -> torch.Tensor:
    """RMSNorm-then-linear with the norm's per-channel weight folded into ``packed``.

    ``x`` is the raw sublayer input; the per-row ``1/rms`` is applied to each
    output row inside the kernel.
    """
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    out = torch.empty((flat.shape[0], out_features), dtype=x.dtype, device=x.device)
    torch.ops._spyre_zdnn.zdnn_weight_packed_linear_normed(
        out, flat, packed, out_features, float(eps)
    )
    return out.view(*shape, out_features)


def nnpa_linear_forward_gated(
    x: torch.Tensor, packed: torch.Tensor, out_features: int, eps: float
) -> torch.Tensor:
    """Normed ``gate_up`` projection with the SiLU gate fused into the kernel.

    ``packed`` holds a ``[2H, in]`` gate/up weight; the result is ``[.., H]``
    where ``H = out_features // 2``.
    """
    half = out_features // 2
    shape = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    out = torch.empty((flat.shape[0], half), dtype=x.dtype, device=x.device)
    torch.ops._spyre_zdnn.zdnn_weight_packed_linear_gated(
        out, flat, packed, out_features, float(eps)
    )
    return out.view(*shape, half)


class NnpaLinearMethod(UnquantizedLinearMethod):
    """Unquantized linear method whose matmul runs through the zDNN NNPA kernel."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        if not nnpa_linear_available():
            raise RuntimeError(
                "NnpaLinearMethod requires spyre_inference._C built with zDNN and an NNPA device"
            )

        weight = cast(torch.Tensor, layer.weight).detach()
        # The Spyre linear methods store Wᵀ in ``weight``; the LM head keeps the
        # checkpoint layout and writes a separate ``padded_weight_t``.
        is_lm_head = hasattr(layer, "padded_weight_t")
        if is_lm_head:
            padded = cast(torch.Tensor, layer.padded_weight_t)
            if padded.shape[0] == weight.shape[1]:
                delattr(layer, "padded_weight_t")
        elif getattr(layer, "spyre_row_padding", None) is not None:
            weight = weight.t().contiguous()

        weight = weight.contiguous()
        bias = cast(torch.Tensor | None, getattr(layer, "bias", None))
        # Logits routinely exceed fp16's range; run the LM head in fp32 so the
        # zDNN output unstick cannot saturate them. Hidden-state projections
        # stay in the model dtype.
        compute_dtype = torch.float32 if is_lm_head else weight.dtype
        weight = weight.to(compute_dtype)
        if bias is not None:
            bias = bias.to(compute_dtype)

        # A preceding RMSNorm can be folded in: its per-channel weight into the
        # packed weight and its per-row 1/rms into the forward's unstick. Set by
        # the speculator before this call, only for a plain bias-free layer.
        fold_scale = cast(torch.Tensor | None, getattr(layer, "nnpa_fold_scale", None))
        fold_eps = cast(float | None, getattr(layer, "nnpa_fold_eps", None))
        gated = bool(getattr(layer, "nnpa_gated", False))
        if fold_scale is not None:
            if bias is not None:
                raise RuntimeError("zDNN norm folding needs a bias-free projection")
            fold_scale = fold_scale.detach().to(compute_dtype).contiguous()
        elif gated:
            raise RuntimeError("zDNN gated projection needs a folded RMSNorm")
        for attr in ("nnpa_packed_weight", "nnpa_int8_scale", "nnpa_int8_host"):
            if hasattr(layer, attr):
                delattr(layer, attr)
        # The LM head keeps DLFLOAT16 in fp32: its logits need the range.
        layer.nnpa_int8 = not is_lm_head and bias is None and int8_linear_available()
        if layer.nnpa_int8:
            packed, int8_scale, int8_host = pack_int8_weight(weight, fold_scale, gated)
            layer.register_buffer("nnpa_int8_scale", int8_scale, persistent=False)
            layer.register_buffer("nnpa_int8_host", int8_host, persistent=False)
        else:
            packed = pack_nnpa_weight(weight, bias, fold_scale)
        layer.register_buffer("nnpa_packed_weight", packed, persistent=False)
        layer.nnpa_out_features = weight.shape[0]
        layer.nnpa_compute_dtype = compute_dtype
        layer.nnpa_norm_eps = float(fold_eps) if fold_eps is not None else None
        layer.nnpa_gated = gated
        for attr in ("nnpa_fold_scale", "nnpa_fold_eps"):
            if hasattr(layer, attr):
                delattr(layer, attr)

        # The packed tensor is the only copy the forward reads. Keep the LM-head
        # parameter, which may be tied to the embedding matrix.
        if not is_lm_head and not getattr(layer, "tied", False):
            weight_param = cast(torch.Tensor, layer.weight)
            weight_param.data = torch.empty(0, dtype=weight_param.dtype)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.device.type != "cpu":
            raise RuntimeError(f"NnpaLinearMethod expects a host activation, got {x.device}")
        packed = cast(torch.Tensor, layer.nnpa_packed_weight)
        out_features = cast(int, layer.nnpa_out_features)
        compute_dtype = cast(torch.dtype, getattr(layer, "nnpa_compute_dtype", x.dtype))
        if x.dtype != compute_dtype:
            x = x.to(compute_dtype)
        norm_eps = getattr(layer, "nnpa_norm_eps", None)
        if getattr(layer, "nnpa_int8", False):
            return int8_linear_forward(
                x,
                packed,
                cast(torch.Tensor, layer.nnpa_int8_scale),
                cast(torch.Tensor, layer.nnpa_int8_host),
                out_features,
                norm_eps,
                bool(getattr(layer, "nnpa_gated", False)),
            )
        if getattr(layer, "nnpa_gated", False):
            return nnpa_linear_forward_gated(x, packed, out_features, norm_eps)
        if norm_eps is not None:
            return nnpa_linear_forward_normed(x, packed, out_features, norm_eps)
        return nnpa_linear_forward(x, packed, out_features)
