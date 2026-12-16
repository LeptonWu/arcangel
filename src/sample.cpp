// Sampling on the GPU (temperature, full vocabulary, no top-p / top-k): a decode step that returns a sampled token,
// and a speculative check that accepts a point-mass draft token d with probability p(d) and, at the first
// rejection, samples from p with d removed (the exact residual, so speculation stays lossless); only token ids
// reach the host. Gumbel-max with a counter-based hash: token = argmax(logit / T - log(-log u)).
#ifndef INK_QWEN4_ONLY
#include "fast.h"
#endif
#include "kernels.h"
#include "sample.h"

#include <algorithm>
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
void k_topk_topp_finish(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, float inv_t, float top_p, int top_k,
                        uint64_t seed, const float * gcand_v, const int32_t * gcand_i, const int32_t * meta, int32_t * io_out) {
    constexpr int W = 512;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> cand_v(W, cgh);
        sycl::local_accessor<int32_t, 1> cand_i(W, cgh);
        sycl::local_accessor<int32_t, 1> ctr(4, cgh);
        cgh.parallel_for(sycl::nd_range<1>(W, W), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int tid = (int) it.get_local_id(0);
            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a0(ctr[0]);
            for (int r = 0; r < n; ++r) {
                const float * l = logits + (size_t) r * V;
                const int K = (top_k > 0 && top_k < W) ? top_k : W;
                const int Keff = V < K ? V : K;
                int ncand = 0;
                if (meta && meta[r * 4 + 1] == 0) {
                    const int cnt = meta[r * 4 + 2];
                    ncand = cnt < W ? cnt : W;
                    if (tid < ncand) {
                        cand_v[tid] = gcand_v[(size_t) r * W + tid];
                        cand_i[tid] = gcand_i[(size_t) r * W + tid];
                    }
                } else {
                    float lm = -INFINITY;
                    for (int i = tid; i < V; i += W) lm = sycl::fmax(lm, l[i]);
                    const float M = sycl::reduce_over_group(grp, lm, sycl::maximum<float>());
                    const float cut = M - 16.0f / inv_t;
                    int lcnt = 0;
                    for (int i = tid; i < V; i += W) lcnt += (l[i] >= cut) ? 1 : 0;
                    const int total_cnt = sycl::reduce_over_group(grp, lcnt, sycl::plus<int>());
                    if (total_cnt <= W && total_cnt >= (top_k > 0 ? Keff : 1)) {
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
                            if (c >= Keff) lo = mid;
                            else hi = mid - 1u;
                        }
                        const uint32_t thr32 = lo;
                        int lgt = 0, leq = 0;
                        for (int i = tid; i < V; i += W) {
                            const uint32_t fk = flt_key(l[i]);
                            if (fk > thr32) ++lgt;
                            else if (fk == thr32) ++leq;
                        }
                        const int gt = sycl::reduce_over_group(grp, lgt, sycl::plus<int>());
                        const int eq = sycl::reduce_over_group(grp, leq, sycl::plus<int>());
                        const int need = Keff - gt;
                        int i_cut = V - 1;
                        if (eq > need) {
                            int ilo = 0, ihi = V - 1;
                            while (ilo < ihi) {
                                const int mid = ilo + (ihi - ilo) / 2;
                                int c = 0;
                                for (int i = tid; i <= mid; i += W)
                                    if (flt_key(l[i]) == thr32) ++c;
                                c = sycl::reduce_over_group(grp, c, sycl::plus<int>());
                                if (c >= need) ihi = mid;
                                else ilo = mid + 1;
                            }
                            i_cut = ilo;
                        }
                        if (tid == 0) ctr[0] = 0;
                        sycl::group_barrier(grp);
                        for (int i = tid; i < V; i += W) {
                            const float v = l[i];
                            const uint32_t fk = flt_key(v);
                            if (fk > thr32 || (fk == thr32 && i <= i_cut)) {
                                const int slot = a0.fetch_add(1);
                                if (slot < W) {
                                    cand_v[slot] = v;
                                    cand_i[slot] = i;
                                }
                            }
                        }
                        sycl::group_barrier(grp);
                        ncand = ctr[0] < W ? ctr[0] : W;
                    }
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

void k_topk_topp(sycl::queue & q, const float * logits, int V, int n, const int32_t * toks, float inv_t, float top_p, int top_k,
                 uint64_t seed, int32_t * io_out, uint32_t * scratch) {
    if (!scratch || n <= 0 || n > 16) {
        k_topk_topp_finish(q, logits, V, n, toks, inv_t, top_p, top_k, seed, nullptr, nullptr, nullptr, io_out);
        return;
    }
    constexpr int NG = 128, WG_P = 256, W = 512;
    const int K = (top_k > 0 && top_k < W) ? top_k : W;
    const float span = std::max(32.0f, 16.0f / std::max(inv_t, 1e-6f));
    const float inv_step = 511.0f / span;
    float * max_part = reinterpret_cast<float *>(scratch);
    int32_t * hist = reinterpret_cast<int32_t *>(scratch + (size_t) n * 128);
    int32_t * meta = reinterpret_cast<int32_t *>(scratch + (size_t) n * (128 + 512));
    float * gcand_v = reinterpret_cast<float *>(scratch + (size_t) n * (128 + 512 + 4));
    int32_t * gcand_i = reinterpret_cast<int32_t *>(scratch + (size_t) n * (128 + 512 + 4 + 512));

    // Kernel 1: parallel per-work-group max + zero histogram and metadata
    q.parallel_for(sycl::nd_range<1>((size_t) n * NG * WG_P, WG_P), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto grp = it.get_group();
        const int gi = (int) it.get_group(0), r = gi / NG, g = gi % NG, tid = (int) it.get_local_id(0);
        const float * l = logits + (size_t) r * V;
        float lm = -INFINITY;
        for (int i = g * WG_P + tid; i < V; i += NG * WG_P) lm = sycl::fmax(lm, l[i]);
        const float gmax = sycl::reduce_over_group(grp, lm, sycl::maximum<float>());
        if (tid == 0) max_part[r * NG + g] = gmax;
        if (g == 0) {
            hist[r * 512 + tid] = 0;
            hist[r * 512 + 256 + tid] = 0;
            if (tid < 4) meta[r * 4 + tid] = 0;
        }
    });

    // Kernel 2: finalize row max M and build 511-bin SLM-privatized logit histogram in [M - span, M]
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> shist(512, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) n * NG * WG_P, WG_P), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int gi = (int) it.get_group(0), r = gi / NG, g = gi % NG, tid = (int) it.get_local_id(0);
            shist[tid] = 0;
            shist[256 + tid] = 0;
            const float lm = tid < NG ? max_part[r * NG + tid] : -INFINITY;
            const float M = sycl::reduce_over_group(grp, lm, sycl::maximum<float>());
            if (g == 0 && tid == 0) meta[r * 4 + 3] = sycl::bit_cast<int32_t>(M);
            sycl::group_barrier(grp);
            const float cut = M - span;
            const float * l = logits + (size_t) r * V;
            for (int i = g * WG_P + tid; i < V; i += NG * WG_P) {
                const float v = l[i];
                if (v >= cut) {
                    const float fb = (M - v) * inv_step;
                    int b = 510;
                    if (fb <= 0.0f) b = 0;
                    else if (fb < 510.0f) b = (int) fb;
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(shist[b])
                        .fetch_add(1);
                }
            }
            sycl::group_barrier(grp);
            if (shist[tid]) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(hist[r * 512 + tid])
                    .fetch_add(shist[tid]);
            }
            if (shist[256 + tid]) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(hist[r * 512 + 256 + tid])
                    .fetch_add(shist[256 + tid]);
            }
        });
    });

    // Kernel 3: prefix sum histogram and decide cut_bin or fallback mode
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> spref(W, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) n * W, W), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int r = (int) it.get_group(0), tid = (int) it.get_local_id(0);
            const int c = tid < 511 ? hist[r * 512 + tid] : 0;
            spref[tid] = sycl::inclusive_scan_over_group(grp, c, sycl::plus<int>());
            sycl::group_barrier(grp);
            if (tid == 0) {
                const int total_in = spref[510];
                const int min_need = top_k > 0 ? K : 1;
                if (total_in <= W && total_in >= min_need) {
                    meta[r * 4 + 0] = 510;
                    meta[r * 4 + 1] = 0;
                } else if (total_in > W) {
                    int cb = 510;
                    for (int b = 0; b <= 510; ++b) {
                        if (spref[b] >= K) {
                            cb = b;
                            break;
                        }
                    }
                    if (spref[cb] <= W) {
                        meta[r * 4 + 0] = cb;
                        meta[r * 4 + 1] = 0;
                    } else {
                        meta[r * 4 + 1] = 1;
                    }
                } else {
                    meta[r * 4 + 1] = 1;
                }
            }
        });
    });

    // Kernel 4: parallel gather of candidates in bins 0..cut_bin
    q.parallel_for(sycl::nd_range<1>((size_t) n * NG * WG_P, WG_P), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const int gi = (int) it.get_group(0), r = gi / NG, g = gi % NG, tid = (int) it.get_local_id(0);
        if (meta[r * 4 + 1] != 0) return;
        const int cut_bin = meta[r * 4 + 0];
        const float M = sycl::bit_cast<float>(meta[r * 4 + 3]);
        const float cut = M - span;
        const float * l = logits + (size_t) r * V;
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> cnt(
            meta[r * 4 + 2]);
        for (int i = g * WG_P + tid; i < V; i += NG * WG_P) {
            const float v = l[i];
            if (v >= cut) {
                const float fb = (M - v) * inv_step;
                int b = 510;
                if (fb <= 0.0f) b = 0;
                else if (fb < 510.0f) b = (int) fb;
                if (b <= cut_bin) {
                    const int slot = cnt.fetch_add(1);
                    if (slot < W) {
                        gcand_v[(size_t) r * W + slot] = v;
                        gcand_i[(size_t) r * W + slot] = i;
                    }
                }
            }
        }
    });

    // Kernel 5: sort candidates, apply top-k / top-p, and execute speculative accept/sample walk
    k_topk_topp_finish(q, logits, V, n, toks, inv_t, top_p, top_k, seed, gcand_v, gcand_i, meta, io_out);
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
                      uint64_t seed, int32_t * io_out, uint32_t * scratch) {
    k_topk_topp(q, logits, V, n, toks, inv_t, top_p, top_k, seed, io_out, scratch);
}
void sample_apply_presence_penalty(sycl::queue & q, float * logits, int V, int n, const int32_t * toks, int32_t tok_scalar,
                                   const uint32_t * seen_bits, float presence_penalty) {
    if (presence_penalty == 0.0f || n <= 0 || V <= 0) return;
    if (seen_bits) {
        const int words = (V + 31) / 32;
        q.parallel_for(sycl::range<1>((size_t) n * words), [=](sycl::id<1> idx) {
            const int id = (int) idx[0], r = id / words, w = id % words;
            uint32_t mask = seen_bits[w];
            if (!mask) return;
            float * row = logits + (size_t) r * V;
            const int base = w << 5;
            while (mask) {
                const int bit = (int) sycl::ctz(mask);
                const int v = base + bit;
                if (v < V) row[v] -= presence_penalty;
                mask &= mask - 1u;
            }
        });
    }
    q.parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> idx) {
        const int r = (int) idx[0];
        float * row = logits + (size_t) r * V;
        for (int j = 0; j <= r; ++j) {
            const int32_t v = toks ? toks[j] : tok_scalar;
            if (v < 0 || v >= V) continue;
            if (seen_bits && (seen_bits[v >> 5] & (1u << (v & 31)))) continue;
            bool dup = false;
            for (int k = 0; k < j; ++k) {
                const int32_t prev = toks ? toks[k] : tok_scalar;
                if (prev == v) {
                    dup = true;
                    break;
                }
            }
            if (!dup) row[v] -= presence_penalty;
        }
    });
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
