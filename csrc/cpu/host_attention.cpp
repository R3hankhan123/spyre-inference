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

// Paged attention for the host-resident draft model (s390x VXE).
//
// Decode tokens and the short causal spans of a speculative step read K and V
// straight from the host pages ([page, token, kv_head, head_size]) with an
// online softmax. A work item is one (request, KV head, key range): long
// contexts are split along the keys so a few long requests still spread over
// every thread, and the split partial softmax states are merged afterwards.
// A prompt chunk is split along its query tokens instead. The query heads
// sharing a KV head are scored together so each K and V load serves them all,
// and spans of many rows transpose each key block so the scores need no
// per-key reductions.
// The Python path it
// replaces gathered a padded fp32 copy of every request's keys per layer and
// ran SDPA on it, so its cost was the copies and the per-request op launches.

#include <ATen/ATen.h>
#include <ATen/Parallel.h>

#include "cpu/cpu_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <optional>
#include <vector>

namespace {

constexpr int64_t kKeyBlock = 16;
// Query rows (heads of one token sharing a KV head) scored together, so each
// K and V vector loaded serves all of them.
constexpr int64_t kRowBlock = 4;
// A span with at least this many query rows transposes each key block once,
// so its scores come out as whole vectors instead of one reduction per key.
constexpr int64_t kTransposeRows = 16;

// IEEE half bits (zero-extended to 32) to float, including zeros, subnormals,
// infinities and NaNs: the exponent and mantissa shifted into place are a
// float 2^112 too small (exact for subnormals too), and exponent 31 maps to
// the float Inf/NaN exponent.
FORCE_INLINE __vector float half_bits_to_float(__vector unsigned int x) {
  const __vector unsigned int em = (x & vec_splats(0x7FFFu)) << 13;
  const __vector float scaled = (__vector float)em * vec_splats(0x1p112f);
  const __vector unsigned int inf_nan = em | vec_splats(0x7F800000u);
  const __vector unsigned int bits = vec_sel(
      (__vector unsigned int)scaled, inf_nan,
      vec_cmpeq(x & vec_splats(0x7C00u), vec_splats(0x7C00u)));
  return (__vector float)(bits | ((x & vec_splats(0x8000u)) << 16));
}

template <typename T>
FORCE_INLINE void load_row(const T* src, float* dst, int64_t D);

template <>
FORCE_INLINE void load_row<float>(const float* src, float* dst, int64_t D) {
  std::memcpy(dst, src, D * sizeof(float));
}

template <>
FORCE_INLINE void load_row<c10::Half>(const c10::Half* src, float* dst,
                                      int64_t D) {
  const auto* p = reinterpret_cast<const unsigned short*>(src);
  for (int64_t i = 0; i < D; i += 8) {
    const __vector unsigned short h = vec_xl(0, p + i);
    vec_xst(half_bits_to_float(vec_unpackh(h)), 0, dst + i);
    vec_xst(half_bits_to_float(vec_unpackl(h)), 0, dst + i + 4);
  }
}

template <>
FORCE_INLINE void load_row<c10::BFloat16>(const c10::BFloat16* src, float* dst,
                                          int64_t D) {
  const auto* p = reinterpret_cast<const unsigned short*>(src);
  const __vector unsigned short zero = vec_splats((unsigned short)0);
  for (int64_t i = 0; i < D; i += 8) {
    const __vector unsigned short h = vec_xl(0, p + i);
    // Big-endian: the bf16 bits are the high half of each float.
    vec_xst((__vector float)vec_mergeh(h, zero), 0, dst + i);
    vec_xst((__vector float)vec_mergel(h, zero), 0, dst + i + 4);
  }
}

struct Layout {
  int64_t q_tok, q_head, o_tok, o_head;
  int64_t c_page, c_tok, c_head;
  int64_t block_size, bt_stride;
  int64_t G, D;
  float scale;
  int64_t window;
};

// Scores of ``nr`` query rows (D apart from ``q``) against keys [a, b) of a
// key block held as rows ``kb`` [kKeyBlock, D].
FORCE_INLINE void scores_by_key(const float* q, const float* kb, int64_t nr,
                                int64_t D, int64_t a, int64_t b,
                                float (*s)[kKeyBlock]) {
  for (int64_t j = a; j < b; ++j) {
    vec_op::FP32Vec16 sum[kRowBlock];
    for (int64_t g = 0; g < nr; ++g) {
      sum[g] = vec_op::FP32Vec16(0.0f);
    }
    for (int64_t d = 0; d < D; d += 16) {
      const vec_op::FP32Vec16 k(kb + j * D + d);
      for (int64_t g = 0; g < nr; ++g) {
        sum[g] = sum[g] + vec_op::FP32Vec16(q + g * D + d) * k;
      }
    }
    for (int64_t g = 0; g < nr; ++g) {
      s[g][j] = sum[g].reduce_sum();
    }
  }
}

// The same against a block transposed to ``kt`` [D, kKeyBlock]: every key at
// once, one broadcast multiply-add per dimension.
FORCE_INLINE void scores_transposed(const float* q, const float* kt, int64_t nr,
                                    int64_t D, float (*s)[kKeyBlock]) {
  vec_op::FP32Vec16 sum[kRowBlock];
  for (int64_t g = 0; g < nr; ++g) {
    sum[g] = vec_op::FP32Vec16(0.0f);
  }
  for (int64_t d = 0; d < D; ++d) {
    const vec_op::FP32Vec16 k(kt + d * kKeyBlock);
    for (int64_t g = 0; g < nr; ++g) {
      sum[g] = sum[g] + vec_op::FP32Vec16(q[g * D + d]) * k;
    }
  }
  for (int64_t g = 0; g < nr; ++g) {
    sum[g].save(s[g]);
  }
}

// kb [kKeyBlock, D] to kt [D, kKeyBlock], four keys by four dimensions at a time.
FORCE_INLINE void transpose_block(const float* kb, float* kt, int64_t D) {
  for (int64_t j = 0; j < kKeyBlock; j += 4) {
    for (int64_t d = 0; d < D; d += 4) {
      const __vector float r0 = vec_xl(0, kb + j * D + d);
      const __vector float r1 = vec_xl(0, kb + (j + 1) * D + d);
      const __vector float r2 = vec_xl(0, kb + (j + 2) * D + d);
      const __vector float r3 = vec_xl(0, kb + (j + 3) * D + d);
      const __vector float t0 = vec_mergeh(r0, r2);
      const __vector float t1 = vec_mergeh(r1, r3);
      const __vector float t2 = vec_mergel(r0, r2);
      const __vector float t3 = vec_mergel(r1, r3);
      vec_xst(vec_mergeh(t0, t1), 0, kt + d * kKeyBlock + j);
      vec_xst(vec_mergel(t0, t1), 0, kt + (d + 1) * kKeyBlock + j);
      vec_xst(vec_mergeh(t2, t3), 0, kt + (d + 2) * kKeyBlock + j);
      vec_xst(vec_mergel(t2, t3), 0, kt + (d + 3) * kKeyBlock + j);
    }
  }
}

// Attention for the query span [q_start, q_start + qlen) of one request against
// KV head ``kvh``. Query token i sits at position seq_len - qlen + i and sees
// keys [max(0, end - window), end) with end = seq_len - qlen + i + 1.
// Keys [t_begin, t_end) only. With ``part`` non-null the unnormalized state
// is stored there per row as [max, sum, acc[D]] instead of writing ``out``.
template <typename T, typename C>
void attend(const T* q, T* out, const C* k_cache, const C* v_cache,
            const int32_t* bt_row, int64_t q_start, int64_t qlen,
            int64_t seq_len, int64_t kvh, const Layout& L, int64_t t_begin,
            int64_t t_end, float* part) {
  const int64_t G = L.G, D = L.D;
  const int64_t R = qlen * G;
  const bool transposed = R >= kTransposeRows;
  thread_local std::vector<float> buf;
  buf.resize(2 * R * D + 3 * kKeyBlock * D + 2 * R);
  float* qf = buf.data();
  float* acc = qf + R * D;
  float* kb = acc + R * D;
  float* vb = kb + kKeyBlock * D;
  float* kt = vb + kKeyBlock * D;
  float* m = kt + kKeyBlock * D;
  float* l = m + R;

  const vec_op::FP32Vec16 scale(L.scale);
  for (int64_t r = 0; r < R; ++r) {
    const int64_t i = r / G, h = kvh * G + r % G;
    float* qr = qf + r * D;
    load_row(q + (q_start + i) * L.q_tok + h * L.q_head, qr, D);
    for (int64_t d = 0; d < D; d += 16) {
      (vec_op::FP32Vec16(qr + d) * scale).save(qr + d);
    }
    m[r] = -std::numeric_limits<float>::infinity();
    l[r] = 0.0f;
  }
  std::fill(acc, acc + R * D, 0.0f);

  const int64_t ctx = seq_len - qlen;
  auto row_end = [&](int64_t i) { return ctx + i + 1; };
  auto row_lo = [&](int64_t i) {
    return L.window > 0 ? std::max<int64_t>(0, row_end(i) - L.window) : 0;
  };

  // Zeroed so lanes a row never scores stay finite under the mask below.
  alignas(64) float s[kRowBlock][kKeyBlock] = {};
  alignas(64) float p[kRowBlock][kKeyBlock];
  // Lanes outside a token's keys: -inf added to the scores, 0 times the weights.
  alignas(64) float bias[kKeyBlock];
  alignas(64) float keep[kKeyBlock];
  float alpha[kRowBlock];
  const int64_t t_stop = std::min(t_end, seq_len);
  for (int64_t t0 = std::max(row_lo(0), t_begin); t0 < t_stop; t0 += kKeyBlock) {
    const int64_t n = std::min(kKeyBlock, t_stop - t0);
    for (int64_t j = 0; j < n; ++j) {
      const int64_t t = t0 + j;
      const int64_t off = bt_row[t / L.block_size] * L.c_page +
                          (t % L.block_size) * L.c_tok + kvh * L.c_head;
      load_row(k_cache + off, kb + j * D, D);
      load_row(v_cache + off, vb + j * D, D);
    }
    if (transposed) {
      std::fill(kb + n * D, kb + kKeyBlock * D, 0.0f);
      transpose_block(kb, kt, D);
    }
    for (int64_t i = 0; i < qlen; ++i) {
      const int64_t a = std::max(row_lo(i), t0) - t0;
      const int64_t b = std::min(row_end(i), t0 + n) - t0;
      if (a >= b) {
        continue;
      }
      const bool masked = a > 0 || b < kKeyBlock;
      if (masked) {
        for (int64_t j = 0; j < kKeyBlock; ++j) {
          const bool in = j >= a && j < b;
          bias[j] = in ? 0.0f : -std::numeric_limits<float>::infinity();
          keep[j] = in ? 1.0f : 0.0f;
        }
      }
      for (int64_t g0 = 0; g0 < G; g0 += kRowBlock) {
        const int64_t nr = std::min(kRowBlock, G - g0);
        const int64_t r0 = i * G + g0;
        if (transposed) {
          scores_transposed(qf + r0 * D, kt, nr, D, s);
        } else {
          scores_by_key(qf + r0 * D, kb, nr, D, a, b, s);
        }
        for (int64_t g = 0; g < nr; ++g) {
          const int64_t r = r0 + g;
          vec_op::FP32Vec16 sv(s[g]);
          if (masked) {
            sv = sv + vec_op::FP32Vec16(bias);
          }
          const float m_new = std::max(m[r], sv.reduce_max());
          alpha[g] = std::exp(m[r] - m_new);
          // exp clamps its input, so a masked lane is finite before the zeroing.
          vec_op::FP32Vec16 pv = (sv - vec_op::FP32Vec16(m_new)).exp();
          if (masked) {
            pv = pv * vec_op::FP32Vec16(keep);
          }
          pv.save(p[g]);
          l[r] = l[r] * alpha[g] + pv.reduce_sum();
          m[r] = m_new;
        }
        for (int64_t d = 0; d < D; d += 16) {
          vec_op::FP32Vec16 x[kRowBlock];
          for (int64_t g = 0; g < nr; ++g) {
            x[g] = vec_op::FP32Vec16(acc + (r0 + g) * D + d) * vec_op::FP32Vec16(alpha[g]);
          }
          for (int64_t j = a; j < b; ++j) {
            const vec_op::FP32Vec16 v(vb + j * D + d);
            for (int64_t g = 0; g < nr; ++g) {
              x[g] = x[g] + vec_op::FP32Vec16(p[g][j]) * v;
            }
          }
          for (int64_t g = 0; g < nr; ++g) {
            x[g].save(acc + (r0 + g) * D + d);
          }
        }
      }
    }
  }

  if (part != nullptr) {
    for (int64_t r = 0; r < R; ++r) {
      float* pr = part + r * (D + 2);
      pr[0] = m[r];
      pr[1] = l[r];
      std::memcpy(pr + 2, acc + r * D, D * sizeof(float));
    }
    return;
  }
  for (int64_t r = 0; r < R; ++r) {
    const int64_t i = r / G, h = kvh * G + r % G;
    T* dst = out + (q_start + i) * L.o_tok + h * L.o_head;
    const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
    for (int64_t d = 0; d < D; ++d) {
      dst[d] = static_cast<T>(acc[r * D + d] * inv);
    }
  }
}

// Combines the split states of one (request, KV head) and writes ``out``.
template <typename T>
void merge_parts(T* out, const float* parts, int64_t splits, int64_t q_start,
                 int64_t qlen, int64_t kvh, const Layout& L) {
  const int64_t G = L.G, D = L.D, R = qlen * G, stride = R * (D + 2);
  thread_local std::vector<float> acc;
  acc.resize(D);
  for (int64_t r = 0; r < R; ++r) {
    float m = -std::numeric_limits<float>::infinity();
    for (int64_t s = 0; s < splits; ++s) {
      m = std::max(m, parts[s * stride + r * (D + 2)]);
    }
    float l = 0.0f;
    std::fill(acc.begin(), acc.end(), 0.0f);
    if (m != -std::numeric_limits<float>::infinity()) {
      for (int64_t s = 0; s < splits; ++s) {
        const float* pr = parts + s * stride + r * (D + 2);
        if (pr[1] == 0.0f) {
          continue;
        }
        const float w = std::exp(pr[0] - m);
        l += pr[1] * w;
        const vec_op::FP32Vec16 wv(w);
        for (int64_t d = 0; d < D; d += 16) {
          (vec_op::FP32Vec16(acc.data() + d) + vec_op::FP32Vec16(pr + 2 + d) * wv)
              .save(acc.data() + d);
        }
      }
    }
    const int64_t i = r / G, h = kvh * G + r % G;
    T* dst = out + (q_start + i) * L.o_tok + h * L.o_head;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int64_t d = 0; d < D; ++d) {
      dst[d] = static_cast<T>(acc[d] * inv);
    }
  }
}

}  // namespace

// out, query    : [tokens, num_heads, head_size]
// key/value     : [pages, block_size, num_kv_heads, head_size]
// block_table   : [reqs, max_pages] int32
// query_start_loc [reqs + 1], seq_lens [reqs]: int32
// Requests whose query length is 0 or exceeds ``max_query_len`` are skipped;
// the caller runs them elsewhere.
void host_paged_attention(at::Tensor& out, const at::Tensor& query,
                          const at::Tensor& key_cache,
                          const at::Tensor& value_cache,
                          const at::Tensor& block_table,
                          const at::Tensor& query_start_loc,
                          const at::Tensor& seq_lens, double scale,
                          int64_t sliding_window, int64_t max_query_len) {
  TORCH_CHECK(query.dim() == 3 && out.dim() == 3,
              "host attention: query and out must be [tokens, heads, dim]");
  TORCH_CHECK(key_cache.dim() == 4 && value_cache.dim() == 4,
              "host attention: caches must be [pages, block, kv_heads, dim]");
  TORCH_CHECK(key_cache.strides() == value_cache.strides() &&
                  key_cache.sizes() == value_cache.sizes(),
              "host attention: K and V caches must share a layout");
  TORCH_CHECK(query.stride(2) == 1 && out.stride(2) == 1 &&
                  key_cache.stride(3) == 1,
              "host attention: head_size must be contiguous");
  const auto dtype = query.scalar_type();
  const auto cache_dtype = key_cache.scalar_type();
  // An fp32 cache (the host draft's) is read as is, with no per-read widening.
  TORCH_CHECK(out.scalar_type() == dtype && value_cache.scalar_type() == cache_dtype &&
                  (cache_dtype == dtype || cache_dtype == at::kFloat),
              "host attention: query and out must share a dtype, and the caches "
              "that dtype or fp32");
  for (const at::Tensor* t : {&block_table, &query_start_loc, &seq_lens}) {
    TORCH_CHECK(t->scalar_type() == at::kInt && t->is_contiguous(),
                "host attention: metadata must be contiguous int32");
  }
  const int64_t H = query.size(1);
  const int64_t D = query.size(2);
  const int64_t KV = key_cache.size(2);
  TORCH_CHECK(key_cache.size(3) == D && H % KV == 0,
              "host attention: head shape mismatch");
  TORCH_CHECK(D % 16 == 0, "host attention: head_size must be a multiple of 16");

  const int64_t num_reqs = seq_lens.numel();
  TORCH_CHECK(query_start_loc.numel() >= num_reqs + 1 &&
                  block_table.size(0) >= num_reqs,
              "host attention: metadata shorter than seq_lens");
  const int32_t* qsl = query_start_loc.data_ptr<int32_t>();
  const int32_t* lens = seq_lens.data_ptr<int32_t>();
  const int32_t* bt = block_table.data_ptr<int32_t>();

  const Layout L{query.stride(0),     query.stride(1),     out.stride(0),
                 out.stride(1),       key_cache.stride(0), key_cache.stride(1),
                 key_cache.stride(2), key_cache.size(1),   block_table.stride(0),
                 H / KV,              D,                   static_cast<float>(scale),
                 sliding_window};

  // Split each (request, KV head) along the keys so there are about two
  // items per thread, but never below kMinSplitKeys keys per item. A span of
  // more than kQueryTokens tokens (a prompt chunk) is split along the queries
  // instead, which needs no merge.
  constexpr int64_t kMinSplitKeys = 256;
  constexpr int64_t kQueryTokens = 16;
  struct Item {
    int64_t req, kvh, group, split, t_begin, t_end;  // group -1: not split
    int64_t i_begin, i_end;                          // query tokens
  };
  struct Group {
    int64_t req, kvh, splits, part_offset;
  };
  int64_t total_keys = 0;
  for (int64_t req = 0; req < num_reqs; ++req) {
    const int64_t qlen = qsl[req + 1] - qsl[req];
    if (qlen <= 0 || qlen > max_query_len) {
      continue;
    }
    TORCH_CHECK(lens[req] >= qlen, "host attention: seq_len < query_len");
    total_keys += lens[req] * KV;
  }
  if (total_keys == 0) {
    return;
  }
  const int64_t threads = at::get_num_threads();
  const int64_t per_item = std::max<int64_t>(
      kMinSplitKeys,
      (total_keys + 2 * threads - 1) / (2 * threads) / kKeyBlock * kKeyBlock);

  std::vector<Item> items;
  std::vector<Group> groups;
  int64_t part_floats = 0;
  for (int64_t req = 0; req < num_reqs; ++req) {
    const int64_t qlen = qsl[req + 1] - qsl[req];
    if (qlen <= 0 || qlen > max_query_len) {
      continue;
    }
    const int64_t len = lens[req];
    if (qlen > kQueryTokens) {
      for (int64_t h = 0; h < KV; ++h) {
        for (int64_t i0 = 0; i0 < qlen; i0 += kQueryTokens) {
          items.push_back({req, h, -1, 0, 0, len, i0, std::min(qlen, i0 + kQueryTokens)});
        }
      }
      continue;
    }
    const int64_t splits = std::max<int64_t>(1, (len + per_item - 1) / per_item);
    const int64_t span = ((len + splits - 1) / splits + kKeyBlock - 1) / kKeyBlock * kKeyBlock;
    for (int64_t h = 0; h < KV; ++h) {
      if (splits > 1) {
        groups.push_back({req, h, splits, part_floats});
      }
      for (int64_t sp = 0; sp < splits; ++sp) {
        items.push_back({req, h, splits > 1 ? static_cast<int64_t>(groups.size()) - 1 : -1,
                         sp, sp * span, std::min(len, (sp + 1) * span), 0, qlen});
      }
      if (splits > 1) {
        part_floats += splits * qlen * L.G * (D + 2);
      }
    }
  }
  std::vector<float> parts(part_floats);

  auto run = [&](auto tag, auto cache_tag) {
    using T = decltype(tag);
    using C = decltype(cache_tag);
    const T* q = query.data_ptr<T>();
    T* o = out.data_ptr<T>();
    const C* kc = key_cache.data_ptr<C>();
    const C* vc = value_cache.data_ptr<C>();
    at::parallel_for(0, items.size(), 1, [&](int64_t begin, int64_t end) {
      for (int64_t w = begin; w < end; ++w) {
        const Item& it = items[w];
        const int64_t qlen = qsl[it.req + 1] - qsl[it.req];
        float* part = nullptr;
        if (it.group >= 0) {
          part = parts.data() + groups[it.group].part_offset +
                 it.split * qlen * L.G * (D + 2);
        }
        // Tokens [i_begin, i_end) of the span see the keys of a span ending at i_end.
        attend<T, C>(q, o, kc, vc, bt + it.req * L.bt_stride, qsl[it.req] + it.i_begin,
                  it.i_end - it.i_begin, lens[it.req] - (qlen - it.i_end), it.kvh, L,
                  it.t_begin, it.t_end, part);
      }
    });
    if (groups.empty()) {
      return;
    }
    at::parallel_for(0, groups.size(), 1, [&](int64_t begin, int64_t end) {
      for (int64_t gi = begin; gi < end; ++gi) {
        const Group& g = groups[gi];
        merge_parts<T>(o, parts.data() + g.part_offset, g.splits, qsl[g.req],
                       qsl[g.req + 1] - qsl[g.req], g.kvh, L);
      }
    });
  };

  const bool fp32_cache = cache_dtype == at::kFloat;
  switch (dtype) {
    case at::kHalf:
      fp32_cache ? run(c10::Half{}, float{}) : run(c10::Half{}, c10::Half{});
      break;
    case at::kBFloat16:
      fp32_cache ? run(c10::BFloat16{}, float{})
                 : run(c10::BFloat16{}, c10::BFloat16{});
      break;
    case at::kFloat:
      run(float{}, float{});
      break;
    default:
      TORCH_CHECK(false, "host attention: unsupported dtype ", dtype);
  }
}

namespace {

template <typename T, typename C, typename P>
void rope_rows(T* x, int64_t ld, int64_t heads, int64_t D, int64_t rot,
               const C* cache, int64_t cld, const P* pos, int64_t tokens,
               bool neox) {
  const int64_t half = rot / 2;
  at::parallel_for(0, tokens, 16, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      const C* cs = cache + static_cast<int64_t>(pos[t]) * cld;
      T* row = x + t * ld;
      for (int64_t h = 0; h < heads; ++h) {
        T* v = row + h * D;
        for (int64_t i = 0; i < half; ++i) {
          const float c = static_cast<float>(cs[i]);
          const float s = static_cast<float>(cs[half + i]);
          const int64_t ia = neox ? i : 2 * i;
          const int64_t ib = neox ? i + half : 2 * i + 1;
          const float a = static_cast<float>(v[ia]);
          const float b = static_cast<float>(v[ib]);
          v[ia] = static_cast<T>(a * c - b * s);
          v[ib] = static_cast<T>(b * c + a * s);
        }
      }
    }
  });
}

template <typename T>
void rope_tensor(const at::Tensor& positions, at::Tensor& x, int64_t D,
                 const at::Tensor& cache, bool neox) {
  TORCH_CHECK(x.dim() == 2 && x.stride(1) == 1 && x.size(1) % D == 0,
              "host rope: query/key must be [tokens, heads * head_size] rows");
  const int64_t rot = cache.size(1);
  TORCH_CHECK(rot <= D && rot % 2 == 0, "host rope: bad rotary dim");
  const int64_t tokens = x.size(0), heads = x.size(1) / D;
  auto run_cache = [&](auto* c) {
    if (positions.scalar_type() == at::kLong) {
      rope_rows(x.data_ptr<T>(), x.stride(0), heads, D, rot, c, cache.stride(0),
                positions.data_ptr<int64_t>(), tokens, neox);
    } else {
      rope_rows(x.data_ptr<T>(), x.stride(0), heads, D, rot, c, cache.stride(0),
                positions.data_ptr<int32_t>(), tokens, neox);
    }
  };
  switch (cache.scalar_type()) {
    case at::kFloat:
      run_cache(cache.data_ptr<float>());
      break;
    case at::kHalf:
      run_cache(cache.data_ptr<c10::Half>());
      break;
    case at::kBFloat16:
      run_cache(cache.data_ptr<c10::BFloat16>());
      break;
    default:
      TORCH_CHECK(false, "host rope: unsupported cache dtype");
  }
}

}  // namespace

// Rotates query (and key) in place, as vLLM's RotaryEmbedding.forward_static
// does out of place: cos_sin_cache [max_pos, rotary_dim] holds cos | sin.
void host_rope(const at::Tensor& positions, at::Tensor& query,
               const std::optional<at::Tensor>& key, int64_t head_size,
               const at::Tensor& cos_sin_cache, bool is_neox) {
  const at::Tensor pos = positions.reshape({-1}).contiguous();
  TORCH_CHECK(pos.scalar_type() == at::kLong || pos.scalar_type() == at::kInt,
              "host rope: positions must be int32 or int64");
  TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.stride(1) == 1,
              "host rope: cache must be [max_pos, rotary_dim]");
  TORCH_CHECK(query.size(0) == pos.numel(), "host rope: one position per token");
  std::vector<at::Tensor*> targets{&query};
  at::Tensor k;
  if (key.has_value()) {
    k = *key;
    TORCH_CHECK(k.size(0) == pos.numel() && k.scalar_type() == query.scalar_type(),
                "host rope: key must match query");
    targets.push_back(&k);
  }
  for (at::Tensor* x : targets) {
    switch (x->scalar_type()) {
      case at::kHalf:
        rope_tensor<c10::Half>(pos, *x, head_size, cos_sin_cache, is_neox);
        break;
      case at::kBFloat16:
        rope_tensor<c10::BFloat16>(pos, *x, head_size, cos_sin_cache, is_neox);
        break;
      case at::kFloat:
        rope_tensor<float>(pos, *x, head_size, cos_sin_cache, is_neox);
        break;
      default:
        TORCH_CHECK(false, "host rope: unsupported dtype");
    }
  }
}

// residual + x * scale in one pass (Granite's residual_multiplier).
at::Tensor host_scaled_add(const at::Tensor& residual, const at::Tensor& x,
                           double scale) {
  TORCH_CHECK(residual.sizes() == x.sizes() &&
                  residual.scalar_type() == x.scalar_type(),
              "host scaled add: shapes and dtypes must match");
  const at::Tensor r = residual.contiguous();
  const at::Tensor xc = x.contiguous();
  at::Tensor out = at::empty_like(r);
  const int64_t n = r.numel();
  const float s = static_cast<float>(scale);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, r.scalar_type(),
                                  "host_scaled_add", [&] {
    const scalar_t* a = r.data_ptr<scalar_t>();
    const scalar_t* b = xc.data_ptr<scalar_t>();
    scalar_t* o = out.data_ptr<scalar_t>();
    at::parallel_for(0, n, 4096, [&](int64_t begin, int64_t end) {
      for (int64_t i = begin; i < end; ++i) {
        o[i] = static_cast<scalar_t>(static_cast<float>(a[i]) +
                                     static_cast<float>(b[i]) * s);
      }
    });
  });
  return out;
}

// RMSNorm over the last dimension with vLLM's rounding: with a residual, the
// sum is taken in fp32 and stored back to residual in the model dtype, and the
// row is normalised from the fp32 sum; the normalised row is rounded to the
// model dtype before the weight multiply. s390x has no fp16 arithmetic, so the
// eager version converts every intermediate; this converts each row once, and
// every pass is 8 lanes wide, conversions included.
namespace {

// fp32 to IEEE half bits (in the low 16 of each lane), round to nearest even:
// normal halves rebias the exponent and round the 13 dropped bits; subnormal
// ones let the FPU round by adding 0.5; overflow saturates to Inf, NaN stays
// a quiet NaN.
FORCE_INLINE __vector unsigned int float_to_half_bits(__vector float f) {
  const __vector unsigned int u = (__vector unsigned int)f;
  const __vector unsigned int sign = (u >> 16) & vec_splats(0x8000u);
  const __vector unsigned int a = u & vec_splats(0x7FFFFFFFu);
  const __vector unsigned int norm =
      (a + vec_splats(0xC8000FFFu) + ((a >> 13) & vec_splats(1u))) >> 13;
  const __vector unsigned int sub =
      (__vector unsigned int)((__vector float)a + vec_splats(0.5f)) -
      vec_splats(0x3F000000u);
  const __vector unsigned int big =
      vec_sel(vec_splats(0x7C00u), vec_splats(0x7E00u),
              vec_cmpgt(a, vec_splats(0x7F800000u)));
  __vector unsigned int h =
      vec_sel(norm, sub, vec_cmplt(a, vec_splats(0x38800000u)));
  h = vec_sel(h, big, vec_cmpge(a, vec_splats(0x47800000u)));
  return h | sign;
}

template <typename T>
struct Lanes;

template <>
struct Lanes<float> {
  FORCE_INLINE static __vector float round(__vector float v) { return v; }
  FORCE_INLINE static void store8(float* dst, __vector float lo,
                                  __vector float hi) {
    vec_xst(lo, 0, dst);
    vec_xst(hi, 0, dst + 4);
  }
};

template <>
struct Lanes<c10::Half> {
  FORCE_INLINE static __vector float round(__vector float v) {
    return half_bits_to_float(float_to_half_bits(v));
  }
  FORCE_INLINE static void store8(c10::Half* dst, __vector float lo,
                                  __vector float hi) {
    vec_xst(vec_pack(float_to_half_bits(lo), float_to_half_bits(hi)), 0,
            reinterpret_cast<unsigned short*>(dst));
  }
};

template <typename T>
void rms_norm_rows(T* out, int64_t out_stride, const T* x, int64_t x_stride,
                   T* res, int64_t res_stride, const T* weight, int64_t rows,
                   int64_t H, float eps) {
  at::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> row(H), add(H), w(H);
    load_row<T>(weight, w.data(), H);
    for (int64_t r = begin; r < end; ++r) {
      float* v = row.data();
      load_row<T>(x + r * x_stride, v, H);
      if (res != nullptr) {
        T* rr = res + r * res_stride;
        load_row<T>(rr, add.data(), H);
        for (int64_t i = 0; i < H; i += 8) {
          const __vector float lo = vec_xl(0, v + i) + vec_xl(0, add.data() + i);
          const __vector float hi =
              vec_xl(0, v + i + 4) + vec_xl(0, add.data() + i + 4);
          vec_xst(lo, 0, v + i);
          vec_xst(hi, 0, v + i + 4);
          Lanes<T>::store8(rr + i, lo, hi);
        }
      }
      __vector float acc0 = vec_splats(0.0f);
      __vector float acc1 = vec_splats(0.0f);
      for (int64_t i = 0; i < H; i += 8) {
        const __vector float lo = vec_xl(0, v + i);
        const __vector float hi = vec_xl(0, v + i + 4);
        acc0 = acc0 + lo * lo;
        acc1 = acc1 + hi * hi;
      }
      __vector float acc = vec_add(acc0, acc1);
      acc = vec_add(acc, vec_sld(acc, acc, 8));
      acc = vec_add(acc, vec_sld(acc, acc, 4));
      const float sq = vec_extract(acc, 0);
      const __vector float inv =
          vec_splats(1.0f / std::sqrt(sq / static_cast<float>(H) + eps));
      T* o = out + r * out_stride;
      for (int64_t i = 0; i < H; i += 8) {
        const __vector float lo =
            Lanes<T>::round(vec_xl(0, v + i) * inv) * vec_xl(0, w.data() + i);
        const __vector float hi = Lanes<T>::round(vec_xl(0, v + i + 4) * inv) *
                                  vec_xl(0, w.data() + i + 4);
        Lanes<T>::store8(o + i, lo, hi);
      }
    }
  });
}

}  // namespace

// out = rms_norm(x [+ residual]) * weight over rows of H. With a residual,
// residual becomes x + residual first. out may be a strided view (e.g. one
// half of a concatenation); every tensor needs a unit last stride.
void host_rms_norm(at::Tensor& out, const at::Tensor& x,
                   const std::optional<at::Tensor>& residual,
                   const at::Tensor& weight, double eps) {
  TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && out.sizes() == x.sizes(),
              "host rms norm: x and out must be [rows, hidden]");
  const int64_t rows = x.size(0);
  const int64_t H = x.size(1);
  TORCH_CHECK(H % 8 == 0, "host rms norm: hidden size must be a multiple of 8");
  TORCH_CHECK(weight.dim() == 1 && weight.size(0) == H && weight.is_contiguous(),
              "host rms norm: weight must be a contiguous [hidden] tensor");
  TORCH_CHECK(x.stride(1) == 1 && out.stride(1) == 1,
              "host rms norm: unit last stride expected");
  const auto dtype = x.scalar_type();
  TORCH_CHECK(out.scalar_type() == dtype && weight.scalar_type() == dtype,
              "host rms norm: dtypes must match");
  int64_t res_stride = 0;
  if (residual.has_value()) {
    TORCH_CHECK(residual->sizes() == x.sizes() &&
                    residual->scalar_type() == dtype &&
                    residual->stride(1) == 1,
                "host rms norm: residual must match x");
    res_stride = residual->stride(0);
  }
  const float e = static_cast<float>(eps);
  switch (dtype) {
#define HOST_RMS_CASE(kind, T)                                                \
  case kind:                                                                   \
    rms_norm_rows<T>(out.data_ptr<T>(), out.stride(0), x.data_ptr<T>(),        \
                     x.stride(0),                                              \
                     residual.has_value() ? residual->data_ptr<T>() : nullptr, \
                     res_stride, weight.data_ptr<T>(), rows, H, e);            \
    break;
    HOST_RMS_CASE(at::kHalf, c10::Half)
    HOST_RMS_CASE(at::kFloat, float)
#undef HOST_RMS_CASE
    default:
      TORCH_CHECK(false, "host rms norm: unsupported dtype ", dtype);
  }
}
