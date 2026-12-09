// GPU sampling kernels shared by the engines (sample.cpp): temperature over the full vocabulary, Gumbel-max with a
// counter-based hash; point-mass drafts accepted with probability p(d), the residual sampled exactly on a rejection.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace ink {

// log-sum-exp of logits / T for rows [0, n)
void sample_lse(sycl::queue & q, const float * logits, int V, int n, float inv_t, float * lse);
// the accept walk: row i checks draft toks[i + 1]; *row_out = the first rejected row (n - 1 if all were accepted)
void sample_accept(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const float * lse, float inv_t, uint64_t seed,
                   int32_t * row_out);
// a Gumbel-max sample of row *rowp (without toks[row + 1] when row < n - 1: the rejected draft) into *out; tmp_v / tmp_i
// hold one partial a work-group (256 of them)
void sample_gumbel(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const int32_t * rowp, float inv_t, uint64_t seed,
                   float * tmp_v, int32_t * tmp_i, int32_t * out);
// Exact top-k / top-p GPU sampling (0 <= top_k <= 512, 0 < top_p <= 1): walks rows [0, n) checking point-mass
// drafts toks[i + 1] (when n > 1) and writes {accepted_row, sampled_token} into io_out[0..1].
inline constexpr size_t sample_topk_topp_scratch_u32(int max_n) { return (size_t) max_n * (128 + 512 + 4 + 512 + 512); }
void sample_topk_topp(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, float inv_t, float top_p, int top_k,
                      uint64_t seed, int32_t * io_out, uint32_t * scratch = nullptr);
float sample_rng_u(uint64_t seed, uint32_t row, uint32_t v);  // the uniform the accept walk uses (host fallback)

}  // namespace ink
