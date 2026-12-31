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

// Int8 NNPA linears (z17: NNPA parameter-block format 1 and the int8 data
// type). The weight is stored as int8, half the bytes of DLFLOAT16, which is
// what a memory-bound decode linear pays for. zDNN's on-the-fly quantized
// matmul takes the activation as DLFLOAT16 and quantizes it on the NNPA with
// one scale per call; the int8 weight has one scale per tensor too, so the
// weight is quantized per output channel and that scale is applied in the
// epilogue, as is the folded RMSNorm's per-row 1/rms (before quantizing).
//
// One activation scale per call is too coarse for an LLM's hidden states: a
// few channels are far larger than the rest. Each call therefore keeps its
// kOutliers largest channels (by |x| over its rows) out of the int8 activation
// and adds their part on the host from an int8 copy of the weight laid out by
// input channel. Measured on granite-4.1-3b, this keeps the top-1 token of
// the fp model as often as int8 weights with fp activations do.
//
// The weight is packed in column chunks, each its own pair of zDNN tensors
// (weight, zero bias). NNPA is a CPU instruction that the issuing CPU runs to
// completion, and there is one NNPA per chip, so a linear has a small multiple
// of the reachable chips' count of chunks: that many threads issue the calls,
// one each, and the host epilogue then runs on every thread. A gated [2H, K]
// weight packs each chunk's gate and up columns as a two-matrix stack, so one
// call computes both halves.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

extern "C" {
#include <zdnn.h>
}

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

// The quantized API arrived in zDNN 1.1.0; older headers build the stubs below.
#if defined(ZDNN_VERNUM) && ZDNN_VERNUM >= 0x010100

namespace {

constexpr int64_t kPageBytes = 4096;
// Chunk widths are whole epilogue tiles, so a tile never spans two chunks.
constexpr int64_t kTileCols = 256;
// Two calls per NNPA: threads are not bound to chips, so with one each two
// calls can land on the same chip while another chip's NNPA sits idle.
constexpr int64_t kChunksPerNnpa = 2;
// Symmetric int8: -128 is never produced, so the activation and the weight
// share the scale convention x = s * q.
constexpr int8_t kClipMin = -127;
constexpr int8_t kClipMax = 127;
constexpr int64_t kOutliers = 64;

#define ZDNN8_CHECK(call)                                          \
  do {                                                             \
    const zdnn_status status_ = (call);                            \
    TORCH_CHECK(status_ == ZDNN_OK, #call " failed: ",             \
                zdnn_get_status_message(status_));                 \
  } while (0)

// Forward calls, like the DLFLOAT16 path, accept a range violation: a NaN,
// Inf or out-of-range input (vLLM's warmup runs on unwritten KV pages) gives
// non-finite outputs as any GEMM would, instead of failing the step.
#define ZDNN8_CHECK_RANGE(call)                                             \
  do {                                                                      \
    const zdnn_status status_ = (call);                                     \
    TORCH_CHECK(status_ == ZDNN_OK || status_ == ZDNN_ELEMENT_RANGE_VIOLATION, \
                #call " failed: ", zdnn_get_status_message(status_));       \
  } while (0)

inline int64_t div_up(int64_t a, int64_t b) { return (a + b - 1) / b; }
inline int64_t page_up(int64_t b) { return div_up(b, kPageBytes) * kPageBytes; }

int read_id(const std::filesystem::path& p) {
  std::ifstream f(p);
  int v = -1;
  f >> v;
  return v;
}

// Chips (drawer, book, socket) holding this LPAR's online CPUs: one NNPA each.
// Read once, so the pack and every forward agree on the chunk width.
int64_t nnpa_count() {
  static const int64_t count = [] {
    namespace fs = std::filesystem;
    std::set<std::tuple<int, int, int>> chips;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator("/sys/devices/system/cpu", ec)) {
      const std::string name = e.path().filename().string();
      if (name.size() < 4 || name.compare(0, 3, "cpu") != 0 ||
          name.find_first_not_of("0123456789", 3) != std::string::npos) {
        continue;
      }
      const fs::path topo = e.path() / "topology";
      if (!fs::exists(topo / "physical_package_id") ||
          (fs::exists(e.path() / "online") && read_id(e.path() / "online") == 0)) {
        continue;
      }
      chips.emplace(read_id(topo / "drawer_id"), read_id(topo / "book_id"),
                    read_id(topo / "physical_package_id"));
    }
    return std::max<int64_t>(1, static_cast<int64_t>(chips.size()));
  }();
  return count;
}

int64_t chunk_cols(int64_t cols) {
  const int64_t chunks = kChunksPerNnpa * nnpa_count();
  return std::min(cols, div_up(div_up(cols, chunks), kTileCols) * kTileCols);
}

// A quantized ztensor plus the descriptors it points to.
struct QTensor {
  zdnn_tensor_desc pre_desc;
  zdnn_tensor_desc desc;
  zdnn_ztensor zt;

  template <typename... Dims>
  QTensor(zdnn_data_layouts layout, zdnn_data_types type,
          zdnn_quantized_transform_types qtype, float scale, void* buffer,
          bool is_transformed, Dims... dims) {
    zdnn_init_pre_transformed_desc(layout, type, &pre_desc,
                                   static_cast<uint32_t>(dims)...);
    ZDNN8_CHECK(zdnn_generate_quantized_transformed_desc(&pre_desc, qtype, &desc));
    zdnn_init_quantized_ztensor(&pre_desc, &desc, scale, 0.0f, &zt);
    zt.buffer_size = zdnn_getsize_ztensor(&desc);
    zt.buffer = buffer;
    zt.is_transformed = is_transformed;
  }
  QTensor(const QTensor&) = delete;
  QTensor& operator=(const QTensor&) = delete;
};

// Bytes of one chunk's int8 weight and int8 bias tensors (``stack`` is 2 for a
// gated chunk), each rounded to a page so the next starts aligned, and of the
// matmul's work area. zDNN converts the int8 bias into the work area as
// DLFLOAT16 (``qc_tilde``), so it is a DLFLOAT16 tensor of the bias's shape,
// larger than the int8 bias the README sizes it by.
struct ChunkBytes {
  int64_t weight, bias, work;
  int64_t total() const { return weight + bias; }
};

ChunkBytes chunk_bytes(int64_t K, int64_t n, int64_t stack) {
  zdnn_tensor_desc pre, desc;
  ChunkBytes b{};
  if (stack == 1) {
    zdnn_init_pre_transformed_desc(ZDNN_2D, INT8, &pre, K, n);
  } else {
    zdnn_init_pre_transformed_desc(ZDNN_3DS, INT8, &pre, stack, K, n);
  }
  ZDNN8_CHECK(zdnn_generate_quantized_transformed_desc(&pre, QUANTIZED_WEIGHTS_INT8, &desc));
  b.weight = page_up(zdnn_getsize_ztensor(&desc));
  if (stack == 1) {
    zdnn_init_pre_transformed_desc(ZDNN_1D, FP32, &pre, n);
  } else {
    zdnn_init_pre_transformed_desc(ZDNN_2DS, FP32, &pre, stack, n);
  }
  ZDNN8_CHECK(zdnn_generate_quantized_transformed_desc(&pre, QUANTIZED_INT8, &desc));
  b.bias = page_up(zdnn_getsize_ztensor(&desc));
  ZDNN8_CHECK(zdnn_generate_transformed_desc(&pre, &desc));
  b.work = std::max(b.bias, page_up(zdnn_getsize_ztensor(&desc)));
  return b;
}

// Columns [n0, n0 + n) of each of the ``stack`` matrices in a chunk.
struct Geometry {
  int64_t K, cols, stack, n_chunk, chunks;
  ChunkBytes full;
  int64_t cols_of(int64_t c) const { return std::min(n_chunk, cols - c * n_chunk); }
  int64_t offset_of(int64_t c) const { return c * full.total(); }
};

Geometry geometry(int64_t K, int64_t N, bool gated) {
  Geometry g{};
  g.K = K;
  g.stack = gated ? 2 : 1;
  g.cols = gated ? N / 2 : N;
  g.n_chunk = chunk_cols(g.cols);
  g.chunks = div_up(g.cols, g.n_chunk);
  g.full = chunk_bytes(K, g.n_chunk, g.stack);
  return g;
}

int64_t packed_bytes(const Geometry& g) {
  const int64_t last = g.chunks - 1;
  return g.offset_of(last) + chunk_bytes(g.K, g.cols_of(last), g.stack).total();
}

uint8_t* aligned_workspace(int64_t bytes) {
  struct Free {
    void operator()(void* p) const { std::free(p); }
  };
  thread_local std::unique_ptr<void, Free> buffer;
  thread_local int64_t capacity = 0;
  if (bytes > capacity) {
    buffer.reset();
    buffer.reset(std::aligned_alloc(kPageBytes, page_up(bytes)));
    TORCH_CHECK(buffer, "zDNN int8 linear: failed to allocate ", bytes, " bytes");
    capacity = page_up(bytes);
  }
  return static_cast<uint8_t*>(buffer.get());
}

template <typename T>
void rows_to_float(const at::Tensor& x, const float* row_scale, float* dst) {
  const int64_t M = x.size(0), K = x.size(1), ld = x.stride(0);
  const T* src = x.data_ptr<T>();
  at::parallel_for(0, M, 1, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      const float k = row_scale != nullptr ? row_scale[m] : 1.0f;
      for (int64_t j = 0; j < K; ++j) {
        dst[m * K + j] = static_cast<float>(src[m * ld + j]) * k;
      }
    }
  });
}

template <typename T>
std::vector<float> inv_rms_rows(const at::Tensor& x, double eps) {
  const int64_t M = x.size(0), K = x.size(1), ld = x.stride(0);
  const T* src = x.data_ptr<T>();
  std::vector<float> out(M);
  at::parallel_for(0, M, 1, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      double ss = 0.0;
      for (int64_t j = 0; j < K; ++j) {
        const double v = static_cast<float>(src[m * ld + j]);
        ss += v * v;
      }
      out[m] = static_cast<float>(1.0 / std::sqrt(ss / double(K) + eps));
    }
  });
  return out;
}

// Columns [c0, c0 + n) of the output from ``y``, whose rows are ``ld_y`` apart
// (a gated chunk's up rows follow its M gate rows).
template <typename T>
void store_outputs(const float* y, int64_t ld_y, int64_t M, int64_t n, int64_t c0,
                   const float* col_scale, int64_t half, bool gated,
                   const uint8_t* bad_row, at::Tensor& out) {
  T* o = out.data_ptr<T>();
  const int64_t ld = out.stride(0);
  for (int64_t m = 0; m < M; ++m) {
    if (bad_row[m]) {
      for (int64_t j = 0; j < n; ++j) {
        o[m * ld + c0 + j] = static_cast<T>(std::numeric_limits<float>::quiet_NaN());
      }
      continue;
    }
    for (int64_t j = 0; j < n; ++j) {
      float v = y[m * ld_y + j] * col_scale[c0 + j];
      if (gated) {
        const float u = y[(M + m) * ld_y + j] * col_scale[half + c0 + j];
        v = v / (1.0f + std::exp(-v)) * u;
      }
      o[m * ld + c0 + j] = static_cast<T>(v);
    }
  }
}

}  // namespace

bool zdnn_int8_is_available() {
  return zdnn_is_nnpa_installed() && zdnn_is_nnpa_parmblk_fmt_installed(1, NNPA_PARMBLKFORMAT_1) &&
         zdnn_is_nnpa_datatype_installed(QUERY_DATATYPE_BINARY_INT8);
}

// weight [N, K] (gated: [2H, K], gate rows first); ``fold`` [K] is an RMSNorm
// gain folded into the weight. Returns the packed NNPA tensors (uint8), the
// per-output-channel scale (fp32 [N]) and the host copy (int8 [K, N]).
std::tuple<at::Tensor, at::Tensor, at::Tensor> zdnn_int8_convert_weight(
    const at::Tensor& weight, const std::optional<at::Tensor>& fold, bool gated) {
  TORCH_CHECK(zdnn_int8_is_available(), "zDNN int8 linear: not supported by this NNPA");
  TORCH_CHECK(weight.dim() == 2, "zDNN int8 linear: weight must be 2D");
  const int64_t N = weight.size(0), K = weight.size(1);
  TORCH_CHECK(!gated || N % 2 == 0, "zDNN int8 linear: gated N must be even");
  at::Tensor w = weight.to(at::kFloat).contiguous();
  if (fold.has_value()) {
    w = w * fold->to(at::kFloat).view({1, K});
  }
  const at::Tensor scale = (w.abs().amax(1) / 127.0).clamp_min(1e-12).contiguous();
  // [N, K] int8, then transposed to the (K, cols) row-major order zDNN takes.
  const at::Tensor q = (w / scale.view({N, 1})).round().clamp(kClipMin, kClipMax).to(at::kChar);

  const Geometry g = geometry(K, N, gated);
  at::Tensor packed = at::empty({packed_bytes(g) + kPageBytes}, at::kByte);
  // Page-align the start; the forward finds it the same way.
  const auto base_addr = reinterpret_cast<uintptr_t>(packed.data_ptr());
  uint8_t* base = reinterpret_cast<uint8_t*>(page_up(static_cast<int64_t>(base_addr)));
  const int8_t* qp = q.data_ptr<int8_t>();
  const int64_t half = g.cols;

  for (int64_t c = 0; c < g.chunks; ++c) {
    const int64_t n = g.cols_of(c), c0 = c * g.n_chunk;
    std::vector<int8_t> data(g.stack * K * n);
    for (int64_t s = 0; s < g.stack; ++s) {
      for (int64_t k = 0; k < K; ++k) {
        for (int64_t j = 0; j < n; ++j) {
          data[(s * K + k) * n + j] = qp[(s * half + c0 + j) * K + k];
        }
      }
    }
    uint8_t* wbuf = base + g.offset_of(c);
    const ChunkBytes cb = chunk_bytes(K, n, g.stack);
    std::vector<float> zeros(g.stack * n, 0.0f);
    if (g.stack == 1) {
      QTensor zw(ZDNN_2D, INT8, QUANTIZED_WEIGHTS_INT8, 1.0f, wbuf, false, K, n);
      ZDNN8_CHECK(zdnn_transform_quantized_ztensor(&zw.zt, false, kClipMin, kClipMax, data.data()));
      QTensor zb(ZDNN_1D, FP32, QUANTIZED_INT8, 1.0f, wbuf + cb.weight, false, n);
      ZDNN8_CHECK(zdnn_transform_quantized_ztensor(&zb.zt, false, kClipMin, kClipMax, zeros.data()));
    } else {
      QTensor zw(ZDNN_3DS, INT8, QUANTIZED_WEIGHTS_INT8, 1.0f, wbuf, false, g.stack, K, n);
      ZDNN8_CHECK(zdnn_transform_quantized_ztensor(&zw.zt, false, kClipMin, kClipMax, data.data()));
      QTensor zb(ZDNN_2DS, FP32, QUANTIZED_INT8, 1.0f, wbuf + cb.weight, false, g.stack, n);
      ZDNN8_CHECK(zdnn_transform_quantized_ztensor(&zb.zt, false, kClipMin, kClipMax, zeros.data()));
    }
  }
  return {packed, scale, q.t().contiguous()};
}

// out [M, N] (gated: [M, N/2]) = epilogue(x @ Wᵀ). ``eps`` >= 0 applies the
// folded RMSNorm's per-row 1/rms to the activation before quantizing it.
void zdnn_int8_linear(at::Tensor& out, const at::Tensor& x,
                      const at::Tensor& packed, const at::Tensor& scale,
                      const at::Tensor& host_q, int64_t N, double eps,
                      bool gated) {
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1, "zDNN int8 linear: x must be 2D with unit column stride");
  TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.is_contiguous() && scale.numel() == N,
              "zDNN int8 linear: scale must be contiguous fp32 [N]");
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(host_q.scalar_type() == at::kChar && host_q.is_contiguous() &&
                  host_q.size(0) == K && host_q.size(1) == N,
              "zDNN int8 linear: host weight must be contiguous int8 [K, N]");
  TORCH_CHECK(out.size(0) == M && out.size(1) == (gated ? N / 2 : N) && out.stride(1) == 1,
              "zDNN int8 linear: bad output shape");
  if (M == 0) {
    return;
  }
  const Geometry g = geometry(K, N, gated);
  TORCH_CHECK(packed.numel() >= packed_bytes(g), "zDNN int8 linear: packed weight too small");
  const auto base_addr = reinterpret_cast<uintptr_t>(packed.data_ptr());
  uint8_t* base = reinterpret_cast<uint8_t*>(page_up(static_cast<int64_t>(base_addr)));
  // The activation as fp32 (normalized), its outlier channels moved out to
  // ``a_out``, and one scale for the rest.
  std::vector<float> a(M * K);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "zdnn_int8_in", [&] {
    std::vector<float> inv;
    if (eps >= 0.0) {
      inv = inv_rms_rows<scalar_t>(x, eps);
    }
    rows_to_float<scalar_t>(x, inv.empty() ? nullptr : inv.data(), a.data());
  });
  // A row with a NaN or Inf (vLLM's warmup reads unwritten KV pages) gives
  // NaN outputs, as any GEMM's would; its inputs are zeroed so neither the
  // NNPA nor the scale or the outlier choice ever sees a non-finite value.
  std::vector<uint8_t> bad_row(M, 0);
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t k = 0; k < K; ++k) {
      float& v = a[m * K + k];
      if (!std::isfinite(v)) {
        bad_row[m] = 1;
        v = 0.0f;
      }
    }
  }
  const int64_t n_out = std::min(kOutliers, K / 4);
  std::vector<int64_t> outliers(K);
  {
    std::vector<float> colmax(K, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
      for (int64_t k = 0; k < K; ++k) {
        colmax[k] = std::max(colmax[k], std::abs(a[m * K + k]));
      }
    }
    for (int64_t k = 0; k < K; ++k) {
      outliers[k] = k;
    }
    std::nth_element(outliers.begin(), outliers.begin() + n_out, outliers.end(),
                     [&](int64_t i, int64_t j) { return colmax[i] > colmax[j]; });
    outliers.resize(n_out);
  }
  std::vector<float> a_out(M * n_out);
  for (int64_t m = 0; m < M; ++m) {
    for (int64_t t = 0; t < n_out; ++t) {
      float& v = a[m * K + outliers[t]];
      a_out[m * n_out + t] = v;
      v = 0.0f;
    }
  }
  // At least 1e-6, so 127 / amax fits DLFLOAT16.
  float amax = 1e-6f;
  for (const float v : a) {
    amax = std::max(amax, std::abs(v));
  }
  // zDNN hands the NNPA 1/scale as DLFLOAT16 (9-bit mantissa); rounding it
  // down to such a value keeps every |x| / scale within 127 and makes the
  // scale the NNPA quantizes with the one the outputs are read back with.
  int exp2 = 0;
  const float rec = std::frexp(127.0f / amax, &exp2);
  const float a_scale = 1.0f / std::ldexp(std::floor(rec * 512.0f) / 512.0f, exp2);

  // Workspace: the DLFLOAT16 activation, then per chunk the output, its fp32
  // copy and the matmul's work area.
  zdnn_tensor_desc a_pre, a_desc;
  zdnn_init_pre_transformed_desc(ZDNN_2D, FP32, &a_pre, M, K);
  ZDNN8_CHECK(zdnn_generate_quantized_transformed_desc(&a_pre, QUANTIZED_DLFLOAT16, &a_desc));
  const int64_t a_bytes = page_up(zdnn_getsize_ztensor(&a_desc));
  const int64_t nc = g.n_chunk;
  zdnn_tensor_desc o_pre, o_desc;
  if (g.stack == 1) {
    zdnn_init_pre_transformed_desc(ZDNN_2D, FP32, &o_pre, M, nc);
  } else {
    zdnn_init_pre_transformed_desc(ZDNN_3DS, FP32, &o_pre, g.stack, M, nc);
  }
  ZDNN8_CHECK(zdnn_generate_quantized_transformed_desc(&o_pre, QUANTIZED_DLFLOAT16, &o_desc));
  const int64_t o_bytes = page_up(zdnn_getsize_ztensor(&o_desc));
  const int64_t y_bytes = page_up(g.stack * M * nc * static_cast<int64_t>(sizeof(float)));
  const int64_t c_bytes = o_bytes + y_bytes + g.full.work;
  uint8_t* ws = aligned_workspace(a_bytes + g.chunks * c_bytes);

  QTensor za(ZDNN_2D, FP32, QUANTIZED_DLFLOAT16, a_scale, ws, false, M, K);
  ZDNN8_CHECK_RANGE(zdnn_transform_quantized_ztensor(&za.zt, false, kClipMin, kClipMax, a.data()));
  uint8_t* c_base = ws + a_bytes;
  const float* col_scale = scale.data_ptr<float>();
  const int8_t* hq = host_q.data_ptr<int8_t>();
  const at::ScalarType dt = out.scalar_type();

  // One thread per chunk issues its NNPA call and reads the result back.
  at::parallel_for(0, g.chunks, 1, [&](int64_t begin, int64_t end) {
    for (int64_t c = begin; c < end; ++c) {
      const int64_t n = g.cols_of(c);
      uint8_t* wbuf = base + g.offset_of(c);
      const ChunkBytes cb = chunk_bytes(K, n, g.stack);
      uint8_t* obuf = c_base + c * c_bytes;
      float* y = reinterpret_cast<float*>(obuf + o_bytes);
      uint8_t* work = obuf + o_bytes + y_bytes;
      // disable_clipping: the output is not requantized; zDNN would otherwise
      // round it and clamp it to the int8 clip range before dequantizing.
      if (g.stack == 1) {
        QTensor zw(ZDNN_2D, INT8, QUANTIZED_WEIGHTS_INT8, 1.0f, wbuf, true, K, n);
        QTensor zb(ZDNN_1D, FP32, QUANTIZED_INT8, 1.0f, wbuf + cb.weight, true, n);
        QTensor zo(ZDNN_2D, FP32, QUANTIZED_DLFLOAT16, 1.0f, obuf, false, M, n);
        ZDNN8_CHECK_RANGE(zdnn_quantized_matmul_op(&za.zt, &zw.zt, &zb.zt, MATMUL_OP_ADDITION, kClipMin,
                                             kClipMax, true, true, false, work, &zo.zt));
        ZDNN8_CHECK_RANGE(zdnn_transform_origtensor(&zo.zt, y));
      } else {
        QTensor zw(ZDNN_3DS, INT8, QUANTIZED_WEIGHTS_INT8, 1.0f, wbuf, true, g.stack, K, n);
        QTensor zb(ZDNN_2DS, FP32, QUANTIZED_INT8, 1.0f, wbuf + cb.weight, true, g.stack, n);
        QTensor zo(ZDNN_3DS, FP32, QUANTIZED_DLFLOAT16, 1.0f, obuf, false, g.stack, M, n);
        ZDNN8_CHECK_RANGE(zdnn_quantized_matmul_op(&za.zt, &zw.zt, &zb.zt, MATMUL_OP_ADDITION, kClipMin,
                                             kClipMax, true, true, false, work, &zo.zt));
        ZDNN8_CHECK_RANGE(zdnn_transform_origtensor(&zo.zt, y));
      }
    }
  });

  // Every thread: the outlier channels' part and the epilogue, a tile of
  // columns at a time (tiles never span chunks).
  at::parallel_for(0, div_up(g.cols, kTileCols), 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      const int64_t c0 = t * kTileCols, c = c0 / g.n_chunk;
      const int64_t n = g.cols_of(c), j0 = c0 - c * g.n_chunk;
      const int64_t w = std::min(kTileCols, n - j0);
      float* y = reinterpret_cast<float*>(c_base + c * c_bytes + o_bytes) + j0;
      for (int64_t s = 0; s < g.stack; ++s) {
        const int64_t col0 = s * g.cols + c0;
        for (int64_t m = 0; m < M; ++m) {
          float* yr = y + (s * M + m) * n;
          for (int64_t o = 0; o < n_out; ++o) {
            const float av = a_out[m * n_out + o];
            const int8_t* wr = hq + outliers[o] * N + col0;
            for (int64_t j = 0; j < w; ++j) {
              yr[j] += av * static_cast<float>(wr[j]);
            }
          }
        }
      }
      AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, dt, "zdnn_int8_out", [&] {
        store_outputs<scalar_t>(y, n, M, w, c0, col_scale, g.cols, gated, bad_row.data(), out);
      });
    }
  });
}

#else  // zDNN < 1.1.0

bool zdnn_int8_is_available() { return false; }

std::tuple<at::Tensor, at::Tensor, at::Tensor> zdnn_int8_convert_weight(
    const at::Tensor&, const std::optional<at::Tensor>&, bool) {
  TORCH_CHECK(false, "zDNN int8 linear: built against zDNN < 1.1.0");
}

void zdnn_int8_linear(at::Tensor&, const at::Tensor&, const at::Tensor&,
                      const at::Tensor&, const at::Tensor&, int64_t, double,
                      bool) {
  TORCH_CHECK(false, "zDNN int8 linear: built against zDNN < 1.1.0");
}

#endif
