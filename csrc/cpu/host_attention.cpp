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

// IEEE half bits (zero-extended to 32) to float, including zeros, subnormals,
// infinities and NaNs.
FORCE_INLINE __vector float half_bits_to_float(__vector unsigned int x) {
  const __vector unsigned int sign = (x & vec_splats(0x8000u)) << 16;
  const __vector unsigned int e = (x >> 10) & vec_splats(0x1Fu);
  const __vector unsigned int m = x & vec_splats(0x3FFu);
  const __vector unsigned int normal = ((e + vec_splats(112u)) << 23) | (m << 13);
  const __vector unsigned int inf_nan = vec_splats(0xFFu << 23) | (m << 13);
  __vector unsigned int bits =
      vec_sel(normal, inf_nan, vec_cmpeq(e, vec_splats(0x1Fu)));
  // A zero exponent encodes m * 2^-24.
  const __vector float sub = vec_float(m) * vec_splats(5.9604644775390625e-8f);
  bits = vec_sel(bits, (__vector unsigned int)sub, vec_cmpeq(e, vec_splats(0u)));
  return (__vector float)(bits | sign);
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

FORCE_INLINE float dot(const float* a, const float* b, int64_t D) {
  vec_op::FP32Vec16 sum(0.0f);
  for (int64_t d = 0; d < D; d += 16) {
    sum = sum + vec_op::FP32Vec16(a + d) * vec_op::FP32Vec16(b + d);
  }
  return sum.reduce_sum();
}

struct Layout {
  int64_t q_tok, q_head, o_tok, o_head;
  int64_t c_page, c_tok, c_head;
  int64_t block_size, bt_stride;
  int64_t G, D;
  float scale;
  int64_t window;
};

// Attention for the query span [q_start, q_start + qlen) of one request against
// KV head ``kvh``. Query token i sits at position seq_len - qlen + i and sees
// keys [max(0, end - window), end) with end = seq_len - qlen + i + 1.
// Keys [t_begin, t_end) only. With ``part`` non-null the unnormalized state
// is stored there per row as [max, sum, acc[D]] instead of writing ``out``.
template <typename T>
void attend(const T* q, T* out, const T* k_cache, const T* v_cache,
            const int32_t* bt_row, int64_t q_start, int64_t qlen,
            int64_t seq_len, int64_t kvh, const Layout& L, int64_t t_begin,
            int64_t t_end, float* part) {
  const int64_t G = L.G, D = L.D;
  const int64_t R = qlen * G;
  thread_local std::vector<float> buf;
  buf.resize(2 * R * D + 2 * kKeyBlock * D + 2 * R);
  float* qf = buf.data();
  float* acc = qf + R * D;
  float* kb = acc + R * D;
  float* vb = kb + kKeyBlock * D;
  float* m = vb + kKeyBlock * D;
  float* l = m + R;

  for (int64_t r = 0; r < R; ++r) {
    const int64_t i = r / G, h = kvh * G + r % G;
    const T* src = q + (q_start + i) * L.q_tok + h * L.q_head;
    for (int64_t d = 0; d < D; ++d) {
      qf[r * D + d] = static_cast<float>(src[d]) * L.scale;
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

  alignas(64) float s[kKeyBlock];
  alignas(64) float p[kKeyBlock];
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
    for (int64_t r = 0; r < R; ++r) {
      const int64_t i = r / G;
      const int64_t a = std::max(row_lo(i), t0) - t0;
      const int64_t b = std::min(row_end(i), t0 + n) - t0;
      if (a >= b) {
        continue;
      }
      const float* qr = qf + r * D;
      float block_max = -std::numeric_limits<float>::infinity();
      for (int64_t j = 0; j < kKeyBlock; ++j) {
        s[j] = (j >= a && j < b) ? dot(qr, kb + j * D, D)
                                 : -std::numeric_limits<float>::infinity();
        block_max = std::max(block_max, s[j]);
      }
      const float m_new = std::max(m[r], block_max);
      const float alpha = std::exp(m[r] - m_new);
      (vec_op::FP32Vec16(s) - vec_op::FP32Vec16(m_new)).exp().save(p);
      float p_sum = 0.0f;
      for (int64_t j = 0; j < kKeyBlock; ++j) {
        if (j < a || j >= b) {
          p[j] = 0.0f;
        }
        p_sum += p[j];
      }
      l[r] = l[r] * alpha + p_sum;
      m[r] = m_new;
      float* ar = acc + r * D;
      const vec_op::FP32Vec16 va(alpha);
      for (int64_t d = 0; d < D; d += 16) {
        vec_op::FP32Vec16 x = vec_op::FP32Vec16(ar + d) * va;
        for (int64_t j = a; j < b; ++j) {
          x = x + vec_op::FP32Vec16(p[j]) * vec_op::FP32Vec16(vb + j * D + d);
        }
        x.save(ar + d);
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
        for (int64_t d = 0; d < D; ++d) {
          acc[d] += pr[2 + d] * w;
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
  TORCH_CHECK(out.scalar_type() == dtype && key_cache.scalar_type() == dtype &&
                  value_cache.scalar_type() == dtype,
              "host attention: query, out and caches must share a dtype");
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
  // items per thread, but never below kMinSplitKeys keys per item.
  constexpr int64_t kMinSplitKeys = 256;
  struct Item {
    int64_t req, kvh, group, split, t_begin, t_end;  // group -1: not split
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
    const int64_t splits = std::max<int64_t>(1, (len + per_item - 1) / per_item);
    const int64_t span = ((len + splits - 1) / splits + kKeyBlock - 1) / kKeyBlock * kKeyBlock;
    for (int64_t h = 0; h < KV; ++h) {
      if (splits > 1) {
        groups.push_back({req, h, splits, part_floats});
      }
      for (int64_t sp = 0; sp < splits; ++sp) {
        items.push_back({req, h, splits > 1 ? static_cast<int64_t>(groups.size()) - 1 : -1,
                         sp, sp * span, std::min(len, (sp + 1) * span)});
      }
      if (splits > 1) {
        part_floats += splits * qlen * L.G * (D + 2);
      }
    }
  }
  std::vector<float> parts(part_floats);

  auto run = [&](auto tag) {
    using T = decltype(tag);
    const T* q = query.data_ptr<T>();
    T* o = out.data_ptr<T>();
    const T* kc = key_cache.data_ptr<T>();
    const T* vc = value_cache.data_ptr<T>();
    at::parallel_for(0, items.size(), 1, [&](int64_t begin, int64_t end) {
      for (int64_t w = begin; w < end; ++w) {
        const Item& it = items[w];
        const int64_t qlen = qsl[it.req + 1] - qsl[it.req];
        float* part = nullptr;
        if (it.group >= 0) {
          part = parts.data() + groups[it.group].part_offset +
                 it.split * qlen * L.G * (D + 2);
        }
        attend<T>(q, o, kc, vc, bt + it.req * L.bt_stride, qsl[it.req], qlen,
                  lens[it.req], it.kvh, L, it.t_begin, it.t_end, part);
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

  switch (dtype) {
    case at::kHalf:
      run(c10::Half{});
      break;
    case at::kBFloat16:
      run(c10::BFloat16{});
      break;
    case at::kFloat:
      run(float{});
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
