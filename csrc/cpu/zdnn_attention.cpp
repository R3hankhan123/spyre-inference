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

// Stacked attention on the NNPA via zDNN, for the host-resident draft model.
//
// For each stack entry s (one KV head of one query row):
//   out[s] = softmax(q[s] @ kt[s] + mask[s]) @ v[s]
// with q (S, G, D) already scaled, kt (S, D, W), mask (S, W) an additive
// column bias, v (S, W, D) and out (S, G, D). G query heads share one KV head
// and one visible key range, so the mask is a per-column bias that
// zdnn_matmul_op adds for free. The K transpose happens on the host because
// zdnn_matmul_transpose_op needs NNPA_PARMBLKFORMAT_1 (z17).
//
// Stickified ZDNN_3DS tensors store each stack entry as one contiguous block
// laid out like a ZDNN_2D tensor, so every entry is (un)stickified on its own
// thread; see zdnn_linear.cpp for the layout.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

extern "C" {
#include <zdnn.h>
}

#include <algorithm>
#include <cfenv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <type_traits>
#include <vector>

namespace {

constexpr int64_t kStickRows = 32;
constexpr int64_t kStickCols = 64;
constexpr int64_t kPageBytes = 4096;

#define ZDNN_ATTN_CHECK(call)                                                  \
  do {                                                                         \
    const zdnn_status status_ = (call);                                        \
    TORCH_CHECK(status_ == ZDNN_OK || status_ == ZDNN_ELEMENT_RANGE_VIOLATION, \
                "zDNN attention: " #call " failed: ",                          \
                zdnn_get_status_message(status_));                             \
  } while (0)

inline int64_t div_up(int64_t a, int64_t b) { return (a + b - 1) / b; }

inline int64_t stick_bytes(int64_t rows, int64_t cols) {
  return div_up(rows, kStickRows) * div_up(cols, kStickCols) * kPageBytes;
}

struct ZTensor {
  zdnn_tensor_desc pre_desc;
  zdnn_tensor_desc desc;
  zdnn_ztensor zt;

  template <typename... Dims>
  ZTensor(zdnn_data_layouts layout, void* buffer, bool is_transformed,
          Dims... dims)
      : ZTensor(FP32, layout, buffer, is_transformed, dims...) {}

  template <typename... Dims>
  ZTensor(zdnn_data_types type, zdnn_data_layouts layout, void* buffer,
          bool is_transformed, Dims... dims) {
    zdnn_init_pre_transformed_desc(layout, type, &pre_desc,
                                   static_cast<uint32_t>(dims)...);
    ZDNN_ATTN_CHECK(zdnn_generate_transformed_desc(&pre_desc, &desc));
    zdnn_init_ztensor(&pre_desc, &desc, &zt);
    zt.buffer_size = zdnn_getsize_ztensor(&desc);
    zt.buffer = buffer;
    zt.is_transformed = is_transformed;
  }
  ZTensor(const ZTensor&) = delete;
  ZTensor& operator=(const ZTensor&) = delete;
};

uint8_t* workspace(int64_t bytes) {
  struct Free {
    void operator()(void* p) const { std::free(p); }
  };
  thread_local std::unique_ptr<void, Free> buffer;
  thread_local int64_t capacity = 0;
  if (bytes > capacity) {
    buffer.reset();
    buffer.reset(std::aligned_alloc(kPageBytes, bytes));
    TORCH_CHECK(buffer, "zDNN attention: failed to allocate ", bytes, " bytes");
    capacity = bytes;
  }
  return static_cast<uint8_t*>(buffer.get());
}

// Stickify S row-major (rows, cols) fp32 blocks into a ZDNN_3DS buffer, or a
// ZDNN_2DS one when rows == 1.
void stickify(uint8_t* dst, const float* src, int64_t S, int64_t rows,
              int64_t cols) {
  const int64_t slice = stick_bytes(rows, cols);
  at::parallel_for(0, S, 1, [&](int64_t begin, int64_t end) {
    for (int64_t s = begin; s < end; ++s) {
      ZTensor z(ZDNN_2D, dst + s * slice, false, rows, cols);
      ZDNN_ATTN_CHECK(zdnn_transform_ztensor(
          &z.zt, const_cast<float*>(src + s * rows * cols)));
    }
  });
}

void unstickify(float* dst, uint8_t* src, int64_t S, int64_t rows,
                int64_t cols) {
  const int64_t slice = stick_bytes(rows, cols);
  at::parallel_for(0, S, 1, [&](int64_t begin, int64_t end) {
    for (int64_t s = begin; s < end; ++s) {
      ZTensor z(ZDNN_2D, src + s * slice, true, rows, cols);
      const zdnn_status status =
          zdnn_transform_origtensor(&z.zt, dst + s * rows * cols);
      if (status == ZDNN_CONVERT_FAILURE) {
        std::feclearexcept(FE_ALL_EXCEPT);
        TORCH_WARN_ONCE(
            "zDNN attention: output exceeded the host dtype range; the "
            "affected outputs are non-finite.");
        continue;
      }
      ZDNN_ATTN_CHECK(status);
    }
  });
}

}  // namespace

// q    : [S, G, D] fp32, pre-scaled
// kt   : [S, D, W] fp32
// v    : [S, W, D] fp32
// mask : [S, W]    fp32, 0 for visible keys, a large negative value otherwise
// return [S, G, D] fp32
at::Tensor zdnn_attention(const at::Tensor& q, const at::Tensor& kt,
                          const at::Tensor& v, const at::Tensor& mask) {
  TORCH_CHECK(zdnn_is_nnpa_installed(), "zDNN attention: NNPA is not available");
  for (const at::Tensor* t : {&q, &kt, &v, &mask}) {
    TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous(),
                "zDNN attention: inputs must be contiguous fp32");
  }
  TORCH_CHECK(q.dim() == 3 && kt.dim() == 3 && v.dim() == 3 && mask.dim() == 2,
              "zDNN attention: expected q/kt/v 3D and mask 2D");
  const int64_t S = q.size(0);
  const int64_t G = q.size(1);
  const int64_t D = q.size(2);
  const int64_t W = kt.size(2);
  TORCH_CHECK(kt.size(0) == S && kt.size(1) == D, "zDNN attention: kt shape");
  TORCH_CHECK(v.size(0) == S && v.size(1) == W && v.size(2) == D,
              "zDNN attention: v shape");
  TORCH_CHECK(mask.size(0) == S && mask.size(1) == W,
              "zDNN attention: mask shape");

  at::Tensor out = at::empty({S, G, D}, q.options());
  if (S == 0) {
    return out;
  }

  const int64_t max_dim = zdnn_get_nnpa_max_dim_idx_size();
  const int64_t max_bytes = zdnn_get_nnpa_max_tensor_size();
  TORCH_CHECK(G <= max_dim && D <= max_dim && W <= max_dim,
              "zDNN attention: G=", G, ", D=", D, ", W=", W,
              " exceeds the NNPA maximum dimension index size ", max_dim);

  // Per stack entry, the stickified size of each operand.
  const int64_t q_slice = stick_bytes(G, D);
  const int64_t kt_slice = stick_bytes(D, W);
  const int64_t mask_slice = stick_bytes(1, W);
  const int64_t scores_slice = stick_bytes(G, W);
  const int64_t v_slice = stick_bytes(W, D);
  const int64_t zero_slice = stick_bytes(1, D);
  const int64_t widest = std::max({q_slice, kt_slice, scores_slice, v_slice});
  const int64_t chunk = std::min({S, max_dim, max_bytes / widest});
  TORCH_CHECK(chunk >= 1, "zDNN attention: W=", W, ", D=", D,
              " exceeds the NNPA maximum tensor size");

  const int64_t per_entry =
      q_slice + kt_slice + mask_slice + 2 * scores_slice + v_slice +
      zero_slice + q_slice;
  uint8_t* base = workspace(chunk * per_entry);
  uint8_t* q_buf = base;
  uint8_t* kt_buf = q_buf + chunk * q_slice;
  uint8_t* mask_buf = kt_buf + chunk * kt_slice;
  uint8_t* scores_buf = mask_buf + chunk * mask_slice;
  uint8_t* probs_buf = scores_buf + chunk * scores_slice;
  uint8_t* v_buf = probs_buf + chunk * scores_slice;
  uint8_t* zero_buf = v_buf + chunk * v_slice;
  uint8_t* out_buf = zero_buf + chunk * zero_slice;

  const std::vector<float> zeros(chunk * D, 0.0f);
  const float* q_ptr = q.data_ptr<float>();
  const float* kt_ptr = kt.data_ptr<float>();
  const float* v_ptr = v.data_ptr<float>();
  const float* mask_ptr = mask.data_ptr<float>();
  float* out_ptr = out.data_ptr<float>();

  for (int64_t s0 = 0; s0 < S; s0 += chunk) {
    const int64_t n = std::min(chunk, S - s0);
    stickify(q_buf, q_ptr + s0 * G * D, n, G, D);
    stickify(kt_buf, kt_ptr + s0 * D * W, n, D, W);
    stickify(mask_buf, mask_ptr + s0 * W, n, 1, W);
    stickify(v_buf, v_ptr + s0 * W * D, n, W, D);
    stickify(zero_buf, zeros.data(), n, 1, D);

    ZTensor zq(ZDNN_3DS, q_buf, true, n, G, D);
    ZTensor zkt(ZDNN_3DS, kt_buf, true, n, D, W);
    ZTensor zmask(ZDNN_2DS, mask_buf, true, n, W);
    ZTensor zscores(ZDNN_3DS, scores_buf, false, n, G, W);
    ZTensor zprobs(ZDNN_3DS, probs_buf, false, n, G, W);
    ZTensor zv(ZDNN_3DS, v_buf, true, n, W, D);
    ZTensor zzero(ZDNN_2DS, zero_buf, true, n, D);
    ZTensor zout(ZDNN_3DS, out_buf, false, n, G, D);
    // The per-entry stickify above assumes this layout; fail loudly if a
    // zDNN version ever pads stacked tensors differently.
    TORCH_CHECK(static_cast<int64_t>(zq.zt.buffer_size) == n * q_slice &&
                    static_cast<int64_t>(zkt.zt.buffer_size) == n * kt_slice &&
                    static_cast<int64_t>(zmask.zt.buffer_size) ==
                        n * mask_slice &&
                    static_cast<int64_t>(zv.zt.buffer_size) == n * v_slice &&
                    static_cast<int64_t>(zzero.zt.buffer_size) ==
                        n * zero_slice,
                "zDNN attention: unexpected stacked tensor size");

    ZDNN_ATTN_CHECK(zdnn_matmul_op(&zq.zt, &zkt.zt, &zmask.zt,
                                   MATMUL_OP_ADDITION, &zscores.zt));
    ZDNN_ATTN_CHECK(
        zdnn_softmax(&zscores.zt, nullptr, SOFTMAX_ACT_NONE, &zprobs.zt));
    ZDNN_ATTN_CHECK(zdnn_matmul_op(&zprobs.zt, &zv.zt, &zzero.zt,
                                   MATMUL_OP_ADDITION, &zout.zt));

    unstickify(out_ptr + s0 * G * D, out_buf, n, G, D);
  }
  return out;
}

// Prompt-chunk attention on the NNPA.
//
// A chunk of Q query tokens at the end of a sequence of L keys runs per KV
// head in tiles of kPrefillTile tokens: one Q·Kᵀ, one softmax and one P·V on
// the NNPA per tile, with the G query heads of each token as rows. The causal
// mask rides in the Q·Kᵀ itself: each Q row carries kPrefillTile extra
// columns holding a one-hot of its token's place in the tile, and Kᵀ as many
// extra rows holding kMasked where a key comes after that place, so the
// matmul adds kMasked to exactly the hidden (token, key) pairs. Per tile only
// those extra rows change, and they are written straight into the stickified
// Kᵀ, so each work unit converts its K and V from the fp16 pages once.

namespace {

constexpr int64_t kPrefillTile = 64;
// exp() of it underflows to 0 after softmax's max subtraction; fits DLFLOAT16.
constexpr float kMasked = -30000.0f;

inline int64_t round_up(int64_t a, int64_t b) { return div_up(a, b) * b; }

// Element index of (row, col) in a stickified (rows, cols) matrix whose rows
// are padded to rows_padded.
inline int64_t stick_index(int64_t rows_padded, int64_t row, int64_t col) {
  return ((col / kStickCols) * rows_padded + row) * kStickCols +
         col % kStickCols;
}

// The element zDNN stores for v, read back from a one-element transform so it
// matches zDNN's own conversion.
uint16_t stick_bits(float v) {
  struct Free {
    void operator()(void* p) const { std::free(p); }
  };
  std::unique_ptr<void, Free> page(std::aligned_alloc(kPageBytes, kPageBytes));
  TORCH_CHECK(page, "zDNN attention: failed to allocate a page");
  ZTensor z(ZDNN_3DS, page.get(), false, 1, 1, 1);
  ZDNN_ATTN_CHECK(zdnn_transform_ztensor(&z.zt, &v));
  uint16_t bits;
  std::memcpy(&bits, page.get(), sizeof(bits));
  return bits;
}

// C is the KV cache element: fp16, or fp32 for the host draft's cache, which
// zDNN takes as an FP32 pre-transformed tensor.
template <typename C>
struct PrefillArgs {
  const c10::Half* q;
  int64_t q_tok, q_head;
  c10::Half* out;
  int64_t o_tok, o_head;
  const C* k_cache;
  const C* v_cache;
  int64_t c_page, c_slot, c_head;
  const int32_t* block_table;
  int64_t bt_stride, block_size;
  const int32_t* qsl;
  const int32_t* lens;
  int64_t G, D;
  float scale;
  uint16_t masked;
};

// One KV head of one chunk, tiles [tile_begin, tile_end).
struct PrefillUnit {
  int64_t req, kvh, tile_begin, tile_end;
};

template <typename C>
void prefill_unit(const PrefillArgs<C>& a, const PrefillUnit& u) {
  constexpr zdnn_data_types kCacheType =
      std::is_same_v<C, float> ? FP32 : FP16;
  const int64_t q0 = a.qsl[u.req];
  const int64_t Q = a.qsl[u.req + 1] - q0;
  const int64_t base = a.lens[u.req] - Q;  // keys before the chunk
  const int64_t i_begin = u.tile_begin * kPrefillTile;
  const int64_t i_end = std::min(Q, u.tile_end * kPrefillTile);
  const int64_t W = base + i_end;  // keys the unit's last token sees
  const int64_t G = a.G;
  const int64_t D = a.D;
  const int64_t Dm = D + kPrefillTile;  // head dims plus the mask columns
  const int64_t Dm_rows = round_up(Dm, kStickRows);
  const int64_t R = G * kPrefillTile;  // rows of a full tile

  const int64_t kt_bytes = stick_bytes(Dm, W);
  const int64_t v_bytes = stick_bytes(W, D);
  const int64_t q_bytes = stick_bytes(R, Dm);
  const int64_t s_bytes = stick_bytes(R, W);
  const int64_t o_bytes = stick_bytes(R, D);
  const int64_t bw_bytes = stick_bytes(1, W);
  const int64_t bd_bytes = stick_bytes(1, D);
  // The K and V staging copies are consumed by their transforms before the
  // tiles reuse the space for Q and the output.
  const int64_t stage_bytes =
      round_up(std::max({Dm * W * static_cast<int64_t>(sizeof(C)),
                         W * D * static_cast<int64_t>(sizeof(C)),
                         R * Dm * 4 + R * D * 4,
                         std::max(W, D) * 4}),
               kPageBytes);
  uint8_t* p = workspace(kt_bytes + v_bytes + q_bytes + 2 * s_bytes + o_bytes +
                         bw_bytes + bd_bytes + stage_bytes);
  uint8_t* kt_buf = p;
  uint8_t* v_buf = kt_buf + kt_bytes;
  uint8_t* q_buf = v_buf + v_bytes;
  uint8_t* s_buf = q_buf + q_bytes;
  uint8_t* p_buf = s_buf + s_bytes;
  uint8_t* o_buf = p_buf + s_bytes;
  uint8_t* bw_buf = o_buf + o_bytes;
  uint8_t* bd_buf = bw_buf + bw_bytes;
  uint8_t* stage = bd_buf + bd_bytes;

  // Kᵀ (Dm, W) in the cache dtype: the keys transposed, zero mask rows.
  auto* kt_s = reinterpret_cast<C*>(stage);
  constexpr int64_t kKeys = 32;
  const C* keys[kKeys];
  for (int64_t j0 = 0; j0 < W; j0 += kKeys) {
    const int64_t n = std::min(kKeys, W - j0);
    for (int64_t j = 0; j < n; ++j) {
      const int64_t pos = j0 + j;
      const int64_t page =
          a.block_table[u.req * a.bt_stride + pos / a.block_size];
      keys[j] = a.k_cache + page * a.c_page + (pos % a.block_size) * a.c_slot +
                u.kvh * a.c_head;
    }
    for (int64_t d = 0; d < D; ++d) {
      C* row = kt_s + d * W + j0;
      for (int64_t j = 0; j < n; ++j) {
        row[j] = keys[j][d];
      }
    }
  }
  std::memset(static_cast<void*>(kt_s + D * W), 0,
              (Dm - D) * W * sizeof(C));
  ZTensor zkt(kCacheType, ZDNN_3DS, kt_buf, false, 1, Dm, W);
  TORCH_CHECK(static_cast<int64_t>(zkt.zt.buffer_size) == kt_bytes,
              "zDNN attention: unexpected stickified K size");
  ZDNN_ATTN_CHECK(zdnn_transform_ztensor(&zkt.zt, kt_s));

  // V (W, D) in the cache dtype.
  auto* v_s = reinterpret_cast<C*>(stage);
  for (int64_t pos = 0; pos < W; ++pos) {
    const int64_t page =
        a.block_table[u.req * a.bt_stride + pos / a.block_size];
    std::memcpy(static_cast<void*>(v_s + pos * D),
                a.v_cache + page * a.c_page + (pos % a.block_size) * a.c_slot +
                    u.kvh * a.c_head,
                D * sizeof(C));
  }
  ZTensor zv(kCacheType, ZDNN_3DS, v_buf, false, 1, W, D);
  ZDNN_ATTN_CHECK(zdnn_transform_ztensor(&zv.zt, v_s));

  auto* zeros = reinterpret_cast<float*>(stage);
  std::fill(zeros, zeros + std::max(W, D), 0.0f);
  ZTensor zbw(ZDNN_2DS, bw_buf, false, 1, W);
  ZDNN_ATTN_CHECK(zdnn_transform_ztensor(&zbw.zt, zeros));
  ZTensor zbd(ZDNN_2DS, bd_buf, false, 1, D);
  ZDNN_ATTN_CHECK(zdnn_transform_ztensor(&zbd.zt, zeros));

  auto* kt_bits = reinterpret_cast<uint16_t*>(kt_buf);
  auto* q_s = reinterpret_cast<float*>(stage);
  auto* o_s = q_s + R * Dm;
  for (int64_t t0 = i_begin; t0 < i_end; t0 += kPrefillTile) {
    const int64_t T = std::min(kPrefillTile, i_end - t0);
    const int64_t rows = G * T;

    // Mask row r of Kᵀ hides from the tile's token r every key after it. Keys
    // of earlier tiles are cleared again; keys before the chunk stay zero.
    const int64_t first = base + t0;  // key position of the tile's token 0
    for (int64_t j = base; j < W; ++j) {
      const int64_t rel = j - first;
      uint16_t* col = kt_bits + stick_index(Dm_rows, D, j);
      for (int64_t r = 0; r < kPrefillTile; ++r) {
        col[r * kStickCols] = rel > r ? a.masked : uint16_t{0};
      }
    }

    std::memset(q_s, 0, rows * Dm * sizeof(float));
    for (int64_t tl = 0; tl < T; ++tl) {
      const c10::Half* qt = a.q + (q0 + t0 + tl) * a.q_tok;
      for (int64_t g = 0; g < G; ++g) {
        const c10::Half* qh = qt + (u.kvh * G + g) * a.q_head;
        float* row = q_s + (tl * G + g) * Dm;
        for (int64_t d = 0; d < D; ++d) {
          row[d] = static_cast<float>(qh[d]) * a.scale;
        }
        row[D + tl] = 1.0f;
      }
    }
    ZTensor zq(ZDNN_3DS, q_buf, false, 1, rows, Dm);
    ZDNN_ATTN_CHECK(zdnn_transform_ztensor(&zq.zt, q_s));

    ZTensor zs(ZDNN_3DS, s_buf, false, 1, rows, W);
    ZTensor zp(ZDNN_3DS, p_buf, false, 1, rows, W);
    ZTensor zo(ZDNN_3DS, o_buf, false, 1, rows, D);
    ZDNN_ATTN_CHECK(
        zdnn_matmul_op(&zq.zt, &zkt.zt, &zbw.zt, MATMUL_OP_ADDITION, &zs.zt));
    ZDNN_ATTN_CHECK(zdnn_softmax(&zs.zt, nullptr, SOFTMAX_ACT_NONE, &zp.zt));
    ZDNN_ATTN_CHECK(
        zdnn_matmul_op(&zp.zt, &zv.zt, &zbd.zt, MATMUL_OP_ADDITION, &zo.zt));
    const zdnn_status status = zdnn_transform_origtensor(&zo.zt, o_s);
    if (status == ZDNN_CONVERT_FAILURE) {
      std::feclearexcept(FE_ALL_EXCEPT);
      TORCH_WARN_ONCE(
          "zDNN attention: output exceeded the host dtype range; the affected "
          "outputs are non-finite.");
    } else {
      ZDNN_ATTN_CHECK(status);
    }

    for (int64_t tl = 0; tl < T; ++tl) {
      c10::Half* out_tok = a.out + (q0 + t0 + tl) * a.o_tok;
      for (int64_t g = 0; g < G; ++g) {
        c10::Half* oh = out_tok + (u.kvh * G + g) * a.o_head;
        const float* row = o_s + (tl * G + g) * D;
        for (int64_t d = 0; d < D; ++d) {
          oh[d] = static_cast<c10::Half>(row[d]);
        }
      }
    }
  }
}

}  // namespace

// Causal attention on the NNPA for every request whose query span has at
// least min_query_len tokens; the other requests' rows of out are untouched.
// query/out [tokens, heads, head_size] and the caches [page, slot, kv_head,
// head_size] are fp16; block_table, query_start_loc and seq_lens are int32.
void zdnn_prefill_attention(at::Tensor& out, const at::Tensor& query,
                            const at::Tensor& key_cache,
                            const at::Tensor& value_cache,
                            const at::Tensor& block_table,
                            const at::Tensor& query_start_loc,
                            const at::Tensor& seq_lens, double scale,
                            int64_t min_query_len) {
  TORCH_CHECK(zdnn_is_nnpa_installed(), "zDNN attention: NNPA is not available");
  TORCH_CHECK(query.dim() == 3 && out.sizes() == query.sizes(),
              "zDNN attention: query and out must be [tokens, heads, head_size]");
  TORCH_CHECK(key_cache.dim() == 4 && key_cache.sizes() == value_cache.sizes() &&
                  key_cache.strides() == value_cache.strides(),
              "zDNN attention: K and V caches must match");
  for (const at::Tensor* t : {static_cast<const at::Tensor*>(&out), &query,
                              &key_cache, &value_cache}) {
    TORCH_CHECK(t->stride(-1) == 1, "zDNN attention: unit last stride expected");
  }
  const auto cache_dtype = key_cache.scalar_type();
  TORCH_CHECK(query.scalar_type() == at::kHalf && out.scalar_type() == at::kHalf &&
                  value_cache.scalar_type() == cache_dtype &&
                  (cache_dtype == at::kHalf || cache_dtype == at::kFloat),
              "zDNN attention: fp16 query and out, fp16 or fp32 caches expected");
  for (const at::Tensor* t : {&block_table, &query_start_loc, &seq_lens}) {
    TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous(),
                "zDNN attention: int32 contiguous metadata expected");
  }
  const int64_t H = query.size(1);
  const int64_t D = query.size(2);
  const int64_t KV = key_cache.size(2);
  TORCH_CHECK(key_cache.size(3) == D && KV > 0 && H % KV == 0,
              "zDNN attention: head shapes");
  const int64_t num_reqs = seq_lens.numel();
  TORCH_CHECK(query_start_loc.numel() >= num_reqs + 1 &&
                  block_table.dim() == 2 && block_table.size(0) >= num_reqs,
              "zDNN attention: metadata shapes");
  const int64_t G = H / KV;
  const int64_t max_dim = zdnn_get_nnpa_max_dim_idx_size();
  TORCH_CHECK(G * kPrefillTile <= max_dim && D + kPrefillTile <= max_dim,
              "zDNN attention: heads exceed the NNPA maximum dimension");

  const int32_t* qsl = query_start_loc.data_ptr<int32_t>();
  const int32_t* lens = seq_lens.data_ptr<int32_t>();
  const int64_t block_size = key_cache.size(1);
  std::vector<std::pair<int64_t, int64_t>> spans;  // (request, tiles)
  for (int64_t req = 0; req < num_reqs; ++req) {
    const int64_t qlen = qsl[req + 1] - qsl[req];
    if (qlen <= 0 || qlen < min_query_len) {
      continue;
    }
    TORCH_CHECK(lens[req] >= qlen, "zDNN attention: seq_len < query_len");
    TORCH_CHECK(lens[req] <= max_dim, "zDNN attention: ", lens[req],
                " keys exceed the NNPA maximum dimension ", max_dim);
    TORCH_CHECK(div_up(lens[req], block_size) <= block_table.size(1),
                "zDNN attention: block table too short");
    spans.emplace_back(req, div_up(qlen, kPrefillTile));
  }
  if (spans.empty()) {
    return;
  }

  // Each span's KV heads, with their tiles split into groups when there are
  // more threads than heads; a group converts its own copy of K and V.
  const int64_t per_head = std::max<int64_t>(
      1, div_up(at::get_num_threads(), static_cast<int64_t>(spans.size()) * KV));
  std::vector<PrefillUnit> units;
  for (const auto& [req, tiles] : spans) {
    const int64_t groups = std::min(per_head, tiles);
    for (int64_t g = 0; g < groups; ++g) {
      for (int64_t h = 0; h < KV; ++h) {
        units.push_back({req, h, tiles * g / groups, tiles * (g + 1) / groups});
      }
    }
  }

  static const uint16_t masked = stick_bits(kMasked);
  auto run = [&](auto cache_tag) {
    using C = decltype(cache_tag);
    const PrefillArgs<C> args{
        query.data_ptr<c10::Half>(),
        query.stride(0),
        query.stride(1),
        out.data_ptr<c10::Half>(),
        out.stride(0),
        out.stride(1),
        key_cache.data_ptr<C>(),
        value_cache.data_ptr<C>(),
        key_cache.stride(0),
        key_cache.stride(1),
        key_cache.stride(2),
        block_table.data_ptr<int32_t>(),
        block_table.stride(0),
        block_size,
        qsl,
        lens,
        G,
        D,
        static_cast<float>(scale),
        masked};
    at::parallel_for(0, static_cast<int64_t>(units.size()), 1,
                     [&](int64_t begin, int64_t end) {
                       for (int64_t i = begin; i < end; ++i) {
                         prefill_unit(args, units[i]);
                       }
                     });
  };
  if (cache_dtype == at::kFloat) {
    run(float{});
  } else {
    run(c10::Half{});
  }
}
