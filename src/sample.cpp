// Sampling on the GPU (temperature, full vocabulary, no top-p / top-k): a decode step that returns a sampled token,
// and a speculative check that accepts a point-mass draft token d with probability p(d) and, at the first
// rejection, samples from p with d removed (the exact residual, so speculation stays lossless); only token ids
// reach the host. Gumbel-max with a counter-based hash: token = argmax(logit / T - log(-log u)).
#ifndef INK_QWEN4_ONLY
#include "fast.h"
#endif
#include "kernels.h"

#include <cmath>
#include <stdexcept>

namespace ink {

namespace {

inline float rng_u(uint64_t seed, uint32_t row, uint32_t v) {  // uniform in (0, 1)
    uint64_t x = seed ^ ((uint64_t) row * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) v * 0xD1B54A32D192ED03ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return ((float) (x >> 40) + 0.5f) * (1.0f / 16777216.0f);
}

// Gumbel noise -log(E), E = -log(u) ~ Exp(1). Computed as E = -log1p(-w) with w = 1 - u uniform: the plain -log(u)
// loses all precision for u near 1 (the fast-math log returns 0 there, the noise becomes +inf and a random token of
// the 200k wins: junk in ~1 of 100 sampled tokens, 2026-11-28).
inline float gumbel(float w) {
    const float e = sycl::fmax(-sycl::log1p(-w), 1e-30f);
    return -sycl::log(e);
}

// log-sum-exp of logits / T for rows [0, n)
void k_lse(sycl::queue & q, const float * logits, int V, int n, float inv_t, float * lse) {
    constexpr int W = 1024;
    q.parallel_for(sycl::nd_range<1>((size_t) n * W, W), [=](sycl::nd_item<1> it) {
        const auto grp = it.get_group();
        const int r = (int) it.get_group(0), t = (int) it.get_local_id(0);
        const float * l = logits + (size_t) r * V;
        float m = -INFINITY, s = 0.0f;
        for (int i = t; i < V; i += W) {
            const float x = l[i] * inv_t;
            if (x > m) {
                s = s * sycl::exp(m - x) + 1.0f;
                m = x;
            } else {
                s += sycl::exp(x - m);
            }
        }
        const float M = sycl::reduce_over_group(grp, m, sycl::maximum<float>());
        const float S = sycl::reduce_over_group(grp, m == -INFINITY ? 0.0f : s * sycl::exp(m - M), sycl::plus<float>());
        if (t == 0) lse[r] = M + sycl::log(S);
    });
}

// the accept walk: row i checks draft tokens[i + 1]; *row_out = the first rejected row (or n - 1 if all accepted)
void k_accept(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const float * lse, float inv_t,
              uint64_t seed, int32_t * row_out) {
    q.single_task([=] {
        int a = n - 1;
        for (int i = 0; i + 1 < n; ++i) {
            const int d = toks[i + 1];
            const float p = sycl::exp(logits[(size_t) i * V + d] * inv_t - lse[i]);
            if (!(rng_u(seed, (uint32_t) i, 0xFFFFFFFFu) < p)) {
                a = i;
                break;
            }
        }
        *row_out = a;
    });
}

// Gumbel-max sample of row *rowp (excluding token toks[row + 1] when row < n - 1: the rejected draft)
void k_gumbel(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const int32_t * rowp, float inv_t,
              uint64_t seed, float * tmp_v, int32_t * tmp_i, int32_t * out) {
    constexpr int NG = WG;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) NG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int row = *rowp;
            const int excl = toks && row + 1 < n ? toks[row + 1] : -1;
            const float * l = logits + (size_t) row * V;
            float bv = -INFINITY;
            int32_t bi = 1 << 30;
            for (int i = (int) it.get_global_id(0); i < V; i += NG * WG) {
                if (i == excl) continue;
                const float v = l[i] * inv_t + gumbel(rng_u(seed, (uint32_t) row, (uint32_t) i));
                if (v > bv) {
                    bv = v;
                    bi = i;
                }
            }
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (it.get_local_id(0) == 0) {
                tmp_v[it.get_group(0)] = bv;
                tmp_i[it.get_group(0)] = bi;
            }
        });
    });
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sv(RPG, cgh);
        sycl::local_accessor<int32_t, 1> si(RPG, cgh);
        cgh.parallel_for(sycl::nd_range<1>(WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const int l = (int) it.get_local_id(0);
            float bv = tmp_v[l];
            int32_t bi = tmp_i[l];
            wg_argmax(it, &sv[0], &si[0], bv, bi);
            if (l == 0) *out = bi;
        });
    });
}

inline uint32_t flt_key(float x) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exact top-k / top-p GPU sampling (0 <= top_k <= 512, 0 < top_p <= 1) across rows [0, n).
void k_topk_topp(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, float inv_t, float top_p, int top_k,
                 uint64_t seed, int32_t * io_out) {
    constexpr int W = 512;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> cand_v(W, cgh);
        sycl::local_accessor<int32_t, 1> cand_i(W, cgh);
        sycl::local_accessor<int32_t, 1> ctr(4, cgh);
        cgh.parallel_for(sycl::nd_range<1>(W, W), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int tid = (int) it.get_local_id(0);
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a0(ctr[0]), a1(ctr[1]);
            for (int r = 0; r < n; ++r) {
                const float * l = logits + (size_t) r * V;
                float lm = -INFINITY;
                for (int i = tid; i < V; i += W) lm = sycl::fmax(lm, l[i]);
                const float M = sycl::reduce_over_group(grp, lm, sycl::maximum<float>());
                const int K = (top_k > 0 && top_k < W) ? top_k : W;
                const float cut = M - 16.0f / inv_t;
                int lcnt = 0;
                for (int i = tid; i < V; i += W) lcnt += (l[i] >= cut) ? 1 : 0;
                const int total_cnt = sycl::reduce_over_group(grp, lcnt, sycl::plus<int>());
                int ncand = 0;
                if (total_cnt <= W && total_cnt >= (top_k > 0 ? K : 1)) {
                    if (tid == 0) ctr[0] = 0;
                    sycl::group_barrier(grp);
                    for (int i = tid; i < V; i += W) {
                        const float v = l[i];
                        if (v >= cut) {
                            const int slot = a0.fetch_add(1);
                            cand_v[slot] = v;
                            cand_i[slot] = i;
                        }
                    }
                    sycl::group_barrier(grp);
                    ncand = ctr[0];
                } else {
                    uint32_t lo = 0u, hi = flt_key(M);
                    while (lo < hi) {
                        const uint32_t mid = lo + (hi - lo + 1u) / 2u;
                        int c = 0;
                        for (int i = tid; i < V; i += W) c += (flt_key(l[i]) >= mid) ? 1 : 0;
                        c = sycl::reduce_over_group(grp, c, sycl::plus<int>());
                        if (c >= K) lo = mid;
                        else hi = mid - 1u;
                    }
                    const uint32_t thr = lo;
                    int lgt = 0;
                    for (int i = tid; i < V; i += W) lgt += (flt_key(l[i]) > thr) ? 1 : 0;
                    const int gt = sycl::reduce_over_group(grp, lgt, sycl::plus<int>());
                    if (tid == 0) {
                        ctr[0] = 0;
                        ctr[1] = 0;
                    }
                    sycl::group_barrier(grp);
                    for (int i = tid; i < V; i += W) {
                        const float v = l[i];
                        const uint32_t fk = flt_key(v);
                        if (fk > thr || (fk == thr && a1.fetch_add(1) < K - gt)) {
                            const int slot = a0.fetch_add(1);
                            cand_v[slot] = v;
                            cand_i[slot] = i;
                        }
                    }
                    sycl::group_barrier(grp);
                    ncand = ctr[0];
                }
                if (tid >= ncand) {
                    cand_v[tid] = -INFINITY;
                    cand_i[tid] = -1;
                }
                sycl::group_barrier(grp);
                for (int k = 2; k <= W; k <<= 1) {
                    for (int j = k >> 1; j > 0; j >>= 1) {
                        const int ixj = tid ^ j;
                        if (ixj > tid) {
                            const float va = cand_v[tid], vb = cand_v[ixj];
                            const int32_t ia = cand_i[tid], ib = cand_i[ixj];
                            const bool a_lt_b = (va < vb) || (va == vb && ia > ib);
                            const bool desc = (tid & k) == 0;
                            if (desc ? a_lt_b : !a_lt_b) {
                                cand_v[tid] = vb;
                                cand_i[tid] = ib;
                                cand_v[ixj] = va;
                                cand_i[ixj] = ia;
                            }
                        }
                        sycl::group_barrier(grp);
                    }
                }
                if (tid == 0) {
                    ctr[2] = 0;
                    int keep = (top_k > 0 && top_k < ncand) ? top_k : ncand;
                    if (keep < 1) keep = 1;
                    const float v0 = cand_v[0];
                    float su = 0.0f;
                    for (int j = 0; j < keep; ++j) {
                        const float w = sycl::exp((cand_v[j] - v0) * inv_t);
                        cand_v[j] = w;
                        su += w;
                    }
                    const float inv_su = su > 0.0f ? 1.0f / su : 0.0f;
                    for (int j = 0; j < keep; ++j) cand_v[j] *= inv_su;
                    if (top_p > 0.0f && top_p < 1.0f) {
                        float cum = 0.0f;
                        int pk = keep;
                        for (int j = 0; j < keep; ++j) {
                            cum += cand_v[j];
                            if (cum >= top_p) {
                                pk = j + 1;
                                break;
                            }
                        }
                        keep = pk;
                        const float inv_cum = cum > 0.0f ? 1.0f / cum : 0.0f;
                        for (int j = 0; j < keep; ++j) cand_v[j] *= inv_cum;
                    }
                    auto sample_cand = [&](float u) {
                        float acc = 0.0f;
                        int32_t res = cand_i[0];
                        for (int j = 0; j < keep; ++j) {
                            if (cand_v[j] > 0.0f) res = cand_i[j];
                            acc += cand_v[j];
                            if (acc >= u) return cand_i[j];
                        }
                        return res;
                    };
                    if (r + 1 < n) {
                        const int32_t d = toks[r + 1];
                        int dpos = -1;
                        for (int j = 0; j < keep; ++j) {
                            if (cand_i[j] == d) {
                                dpos = j;
                                break;
                            }
                        }
                        const float pd = dpos >= 0 ? cand_v[dpos] : 0.0f;
                        if (!(rng_u(seed, (uint32_t) r, 0xFFFFFFFFu) < pd)) {
                            if (dpos >= 0) cand_v[dpos] = 0.0f;
                            float rem = 0.0f;
                            for (int j = 0; j < keep; ++j) rem += cand_v[j];
                            int32_t sampled = cand_i[0];
                            if (rem > 0.0f) {
                                const float inv_rem = 1.0f / rem;
                                for (int j = 0; j < keep; ++j) cand_v[j] *= inv_rem;
                                sampled = sample_cand(rng_u(seed, (uint32_t) r, 0xFFFFFFFEu));
                            }
                            io_out[0] = r;
                            io_out[1] = sampled;
                            ctr[2] = 1;
                        }
                    } else {
                        io_out[0] = n - 1;
                        io_out[1] = sample_cand(rng_u(seed, (uint32_t) r, 0xFFFFFFFEu));
                        ctr[2] = 1;
                    }
                }
                sycl::group_barrier(grp);
                if (ctr[2]) break;
            }
        });
    });
}

}  // namespace

// for the Qwen4 engine (sample.h)
void sample_lse(sycl::queue & q, const float * logits, int V, int n, float inv_t, float * lse) { k_lse(q, logits, V, n, inv_t, lse); }
void sample_accept(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const float * lse, float inv_t, uint64_t seed,
                   int32_t * row_out) {
    k_accept(q, logits, V, n, toks, lse, inv_t, seed, row_out);
}
void sample_gumbel(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, const int32_t * rowp, float inv_t, uint64_t seed,
                   float * tmp_v, int32_t * tmp_i, int32_t * out) {
    k_gumbel(q, logits, V, n, toks, rowp, inv_t, seed, tmp_v, tmp_i, out);
}
void sample_topk_topp(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, float inv_t, float top_p, int top_k,
                      uint64_t seed, int32_t * io_out) {
    k_topk_topp(q, logits, V, n, toks, inv_t, top_p, top_k, seed, io_out);
}
float sample_rng_u(uint64_t seed, uint32_t row, uint32_t v) { return rng_u(seed, row, v); }

#ifndef INK_QWEN4_ONLY
void FastEngine::ensure_sampler() {
    if (smp_lse_) return;
    auto al = [&](size_t bytes) {
        void * p = sycl::malloc_device(bytes, q_);
        if (!p) throw std::runtime_error("sampler: device allocation failed");
        allocs_.push_back(p);
        return p;
    };
    smp_lse_ = (float *) al(VMAX * sizeof(float));
    smp_tv_ = (float *) al(WG * sizeof(float));
    smp_ti_ = (int32_t *) al(WG * sizeof(int32_t));
    smp_io_ = (int32_t *) al(4 * sizeof(int32_t));  // [0] row, [1] token
}

int FastEngine::step_sample(int token, int pos, float temp, uint64_t seed) {
    ensure_sampler();
    run_step(token, pos);
    q_.fill(smp_io_, (int32_t) 0, 1);
    k_gumbel(q_, logits_dev_, hp_.n_vocab, 1, nullptr, smp_io_, 1.0f / temp, seed, smp_tv_, smp_ti_, smp_io_ + 1);
    int32_t t = 0;
    q_.memcpy(&t, smp_io_ + 1, sizeof(int32_t)).wait();
    return t;
}

std::array<int, 2> FastEngine::verify_sample(const std::vector<int> & tokens, int pos0, float temp, uint64_t seed) {
    const int n = (int) tokens.size();
    const int V = hp_.n_vocab;
    const float inv_t = 1.0f / temp;
    if (!can_fast_verify(n)) {  // the prompt path: the same rule on the host
        const auto & vl = verify_prefill(tokens, pos0);
        auto lse = [&](int r) {
            const float * l = vl.data() + (size_t) r * V;
            double m = -1e30, s = 0;
            for (int i = 0; i < V; ++i) m = std::max(m, (double) l[i] * inv_t);
            for (int i = 0; i < V; ++i) s += std::exp(l[i] * inv_t - m);
            return m + std::log(s);
        };
        int a = n - 1;
        for (int i = 0; i + 1 < n; ++i)
            if (!(rng_u(seed, (uint32_t) i, 0xFFFFFFFFu) < std::exp(vl[(size_t) i * V + tokens[i + 1]] * inv_t - lse(i)))) {
                a = i;
                break;
            }
        const int excl = a + 1 < n ? tokens[a + 1] : -1;
        float bv = -INFINITY;
        int bi = 0;
        for (int i = 0; i < V; ++i) {
            if (i == excl) continue;
            const float v = vl[(size_t) a * V + i] * inv_t - std::log(std::max(-std::log1p(-rng_u(seed, (uint32_t) a, (uint32_t) i)), 1e-30f));
            if (v > bv) bv = v, bi = i;
        }
        return {a, bi};
    }
    ensure_sampler();
    const auto t0 = std::chrono::steady_clock::now();
    run_fast_verify(tokens, pos0);
    k_lse(q_, vlogits_, V, n, inv_t, smp_lse_);
    k_accept(q_, vlogits_, V, n, vtok_, smp_lse_, inv_t, seed, smp_io_);
    k_gumbel(q_, vlogits_, V, n, vtok_, smp_io_, inv_t, seed, smp_tv_, smp_ti_, smp_io_ + 1);
    int32_t r[2];
    q_.memcpy(r, smp_io_, sizeof(r)).wait();
    vdone(t0, n);
    return {r[0], r[1]};
}
#endif

}  // namespace ink
