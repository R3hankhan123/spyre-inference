// Copyright 2026 The Spyre-Inference Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Kept in its own extension so a host without libzdnn can still import _C.

#include <optional>

#include <torch/all.h>
#include <torch/library.h>

#include "core/registration.h"

bool zdnn_is_available();
at::Tensor zdnn_convert_weight_packed(const at::Tensor& weight,
                                      const std::optional<at::Tensor>& bias);
at::Tensor zdnn_convert_weight_packed_scaled(
    const at::Tensor& weight, const std::optional<at::Tensor>& bias,
    const at::Tensor& scale);
void zdnn_weight_packed_linear(at::Tensor& out, const at::Tensor& mat1,
                               const at::Tensor& packed, int64_t N);
void zdnn_weight_packed_linear_normed(at::Tensor& out, const at::Tensor& mat1,
                                      const at::Tensor& packed, int64_t N,
                                      double eps);
void zdnn_weight_packed_linear_gated(at::Tensor& out, const at::Tensor& mat1,
                                     const at::Tensor& packed, int64_t N,
                                     double eps);
at::Tensor zdnn_attention(const at::Tensor& q, const at::Tensor& kt,
                          const at::Tensor& v, const at::Tensor& mask);
void zdnn_prefill_attention(at::Tensor& out, const at::Tensor& query,
                            const at::Tensor& key_cache,
                            const at::Tensor& value_cache,
                            const at::Tensor& block_table,
                            const at::Tensor& query_start_loc,
                            const at::Tensor& seq_lens, double scale,
                            int64_t min_query_len);
void host_paged_attention(at::Tensor& out, const at::Tensor& query,
                          const at::Tensor& key_cache,
                          const at::Tensor& value_cache,
                          const at::Tensor& block_table,
                          const at::Tensor& query_start_loc,
                          const at::Tensor& seq_lens, double scale,
                          int64_t sliding_window, int64_t max_query_len);

void host_rope(const at::Tensor& positions, at::Tensor& query,
               const std::optional<at::Tensor>& key, int64_t head_size,
               const at::Tensor& cos_sin_cache, bool is_neox);
void host_rms_norm(at::Tensor& out, const at::Tensor& x,
                   const std::optional<at::Tensor>& residual,
                   const at::Tensor& weight, double eps);
at::Tensor host_scaled_add(const at::Tensor& residual, const at::Tensor& x,
                           double scale);

TORCH_LIBRARY(_spyre_zdnn, ops) {
  ops.def("zdnn_is_available() -> bool");
  ops.impl("zdnn_is_available", c10::DispatchKey::BackendSelect,
           &zdnn_is_available);
  ops.impl("zdnn_is_available", torch::kCPU, &zdnn_is_available);
  ops.def("zdnn_convert_weight_packed(Tensor weight, Tensor? bias) -> Tensor");
  ops.impl("zdnn_convert_weight_packed", torch::kCPU,
           &zdnn_convert_weight_packed);
  ops.def(
      "zdnn_convert_weight_packed_scaled(Tensor weight, Tensor? bias, "
      "Tensor scale) -> Tensor");
  ops.impl("zdnn_convert_weight_packed_scaled", torch::kCPU,
           &zdnn_convert_weight_packed_scaled);
  ops.def(
      "zdnn_weight_packed_linear(Tensor(a0!) out, Tensor mat1, Tensor packed, "
      "int N) -> ()");
  ops.impl("zdnn_weight_packed_linear", torch::kCPU,
           &zdnn_weight_packed_linear);
  ops.def(
      "zdnn_weight_packed_linear_normed(Tensor(a0!) out, Tensor mat1, "
      "Tensor packed, int N, float eps) -> ()");
  ops.impl("zdnn_weight_packed_linear_normed", torch::kCPU,
           &zdnn_weight_packed_linear_normed);
  ops.def(
      "zdnn_weight_packed_linear_gated(Tensor(a0!) out, Tensor mat1, "
      "Tensor packed, int N, float eps) -> ()");
  ops.impl("zdnn_weight_packed_linear_gated", torch::kCPU,
           &zdnn_weight_packed_linear_gated);
  ops.def("zdnn_attention(Tensor q, Tensor kt, Tensor v, Tensor mask) -> Tensor");
  ops.impl("zdnn_attention", torch::kCPU, &zdnn_attention);
  ops.def(
      "zdnn_prefill_attention(Tensor(a0!) out, Tensor query, Tensor key_cache, "
      "Tensor value_cache, Tensor block_table, Tensor query_start_loc, "
      "Tensor seq_lens, float scale, int min_query_len) -> ()");
  ops.impl("zdnn_prefill_attention", torch::kCPU, &zdnn_prefill_attention);
  ops.def(
      "host_paged_attention(Tensor(a0!) out, Tensor query, Tensor key_cache, "
      "Tensor value_cache, Tensor block_table, Tensor query_start_loc, "
      "Tensor seq_lens, float scale, int sliding_window, int max_query_len) "
      "-> ()");
  ops.impl("host_paged_attention", torch::kCPU, &host_paged_attention);
  ops.def(
      "host_rope(Tensor positions, Tensor(a0!) query, Tensor(a1!)? key, "
      "int head_size, Tensor cos_sin_cache, bool is_neox) -> ()");
  ops.impl("host_rope", torch::kCPU, &host_rope);
  ops.def("host_scaled_add(Tensor residual, Tensor x, float scale) -> Tensor");
  ops.impl("host_scaled_add", torch::kCPU, &host_scaled_add);
  ops.def(
      "host_rms_norm(Tensor(a0!) out, Tensor x, Tensor(a1!)? residual, "
      "Tensor weight, float eps) -> ()");
  ops.impl("host_rms_norm", torch::kCPU, &host_rms_norm);
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
