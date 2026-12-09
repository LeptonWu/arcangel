// The prompt path: a chunk of up to TB tokens through all 48 layer visits at once. Weights are read once per
// B tokens (batched matrix-vector kernels), the experts as a grouped GEMM over the tokens routed to each
// expert, attention as a flash-attention kernel over blocks of QB query tokens, and the 4-tap convolutions
// across time within the chunk. Shares the caches (KV, convolution history) with the decode path, so decode
// continues where the prompt ends.
#include "fast.h"

#include "kernels.h"
#include "quant.h"

#ifndef INK_NO_XMX
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#ifdef INK_MKL
#include <oneapi/mkl.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace ink {

#ifndef INK_FKT2
#define INK_FKT2 32
#endif
#ifndef INK_FRPS
#define INK_FRPS 1
#endif
#ifndef INK_FGRF
#define INK_FGRF 256
#endif
namespace {

constexpr int B = 8;    // tokens per sub-group in the batched matrix-vector kernel
#ifndef INK_QB
#define INK_QB 16
#endif
constexpr int QB = INK_QB;  // query tokens per attention work-group
#ifndef INK_KT
#define INK_KT 32
#endif
constexpr int KT = INK_KT;  // keys per attention tile
constexpr int MAXR = 4 * QB;  // attention rows per work-group (ratio x QB)

template <uint32_t T> sycl::event k_bmm(sycl::queue & q, const BJobs J, int total_rows, int ntok) {
    const int tg = (ntok + B - 1) / B;
    const size_t nsg = (size_t) total_rows * tg;
    const size_t groups = (nsg + RPG - 1) / RPG;
    return q.parallel_for(sycl::nd_range<1>(groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto sg = it.get_sub_group();
        const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
        if (gid >= nsg) return;
        const int lane = (int) sg.get_local_id()[0];
        const int row = (int) (gid / tg), t0 = (int) (gid % tg) * B;
        int jj = 0;
        while (jj + 1 < J.n && row >= J.j[jj + 1].row0) ++jj;
        const BJob & b = J.j[jj];
        const int r = row - b.row0;
        const int nb = sycl::min(B, ntok - t0);
        const float * xr[B];
        const float * x2r[B];
        for (int k = 0; k < B; ++k) {
            const size_t tt = (size_t) (t0 + sycl::min(k, nb - 1));
            xr[k] = b.x + tt * b.xs;
            x2r[k] = b.x2 + tt * b.xs - b.split;
        }
        float acc[B];
        for (int k = 0; k < B; ++k) acc[k] = 0.0f;
        const RowRef rr = row_of(b.w, (size_t) r);
        const q::Tabs tb;
        constexpr int V = step_vals<T>();
        const int split = b.split;
        for (int s = lane; s < b.cols / V; s += SG)
            step_decode<T>(rr, s, [&](int c, float v) {
                if (c < split)
                    for (int k = 0; k < B; ++k) acc[k] += v * xr[k][c];
                else
                    for (int k = 0; k < B; ++k) acc[k] += v * x2r[k][c];
            }, tb);
        for (int k = 0; k < B; ++k) {
            const float v = sycl::reduce_over_group(sg, acc[k], sycl::plus<float>());
            if (lane == k && k < nb) b.y[(size_t) (t0 + k) * b.ys + r] = v;
        }
    });
}


// Tiled matrix multiply on the XMX units: Y[t][r] = X[t] . W[r] for a group of jobs of one weight format.
// Work-group tile: XT tokens x XR rows; each sub-group owns one 8 x 16 output tile. The K dimension goes in
// steps of XK: the token tile and the decoded weight tile are staged in local memory as fp16, then the XMX
// units multiply with fp32 accumulation. Jobs start on XR-row boundaries (run_bmm pads), so a work-group
// tile never mixes inputs.
#ifndef INK_XT
#define INK_XT 32
#endif
constexpr int XT = INK_XT, XR = 64, XK = 128, XMT = XT / 32;  // measured: XT=128 (XMT=4) was slower for the projections
#ifndef INK_NO_XMX
namespace xmx = sycl::ext::oneapi::experimental::matrix;

template <uint32_t T> sycl::event k_xmm(sycl::queue & q, const BJobs J, int total_rows, int ntok) {
    const int ttiles = (ntok + XT - 1) / XT, rtiles = total_rows / XR;
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sA(XT * XK, cgh);
        // the weight tile in packed XMX layout; after the k loop it holds the accumulators (as float)
        constexpr int SB = XK * XR > 2 * RPG * XMT * 128 ? XK * XR : 2 * RPG * XMT * 128;
        using Half2 = sycl::vec<sycl::half, 2>;
        sycl::local_accessor<Half2, 1> sB(SB / 2, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) rtiles * ttiles * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_id()[0];
            const int rt = g / ttiles, tt = g % ttiles;
            const int row_base = rt * XR, tok_base = tt * XT;
            int jj = 0;
            while (jj + 1 < J.n && row_base >= J.j[jj + 1].row0) ++jj;
            const BJob & b = J.j[jj];
            const int r_base = row_base - b.row0;
            const bool ragged = b.cols % XK != 0;
            const bool vec_ok = b.xs % 4 == 0 && b.split % 8 == 0 && b.cols % 8 == 0;
            const int sm = sgid / 4, sn = sgid % 4;  // tokens [sm*32, sm*32+32), rows [sn*16, sn*16+16)
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> acc[XMT];
            for (int m = 0; m < XMT; ++m) xmx::joint_matrix_fill(sg, acc[m], 0.0f);
            const q::Tabs tb;
            constexpr int V = step_vals<T>();
            auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto * sb_h = reinterpret_cast<sycl::half *>(sB.template get_multi_ptr<sycl::access::decorated::no>().get());
            auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sb_h);
            for (int k0 = 0; k0 < b.cols; k0 += XK) {
                if (vec_ok) {  // activations, 8 consecutive values per item
                    for (int i = t; i < XT * XK / 8; i += WG) {
                        const int u = i / (XK / 8), c = k0 + (i % (XK / 8)) * 8, tok = tok_base + u;
                        sycl::vec<sycl::half, 8> v8(0.0f);
                        if (tok < ntok && c < b.cols) {
                            const float * xr = c < b.split ? b.x + (size_t) tok * b.xs + c : b.x2 + (size_t) tok * b.xs + c - b.split;
                            const sycl::float4 a0 = *(const sycl::float4 *) xr, a1 = *(const sycl::float4 *) (xr + 4);
                            for (int e = 0; e < 4; ++e) {
                                v8[e] = (sycl::half) a0[e];
                                v8[4 + e] = (sycl::half) a1[e];
                            }
                        }
                        *(sycl::vec<sycl::half, 8> *) &sA[u * XK + (i % (XK / 8)) * 8] = v8;
                    }
                } else {
                    for (int i = t; i < XT * XK; i += WG) {
                        const int u = i / XK, c = k0 + i % XK, tok = tok_base + u;
                        float v = 0.0f;
                        if (tok < ntok && c < b.cols) v = c < b.split ? b.x[(size_t) tok * b.xs + c] : b.x2[(size_t) tok * b.xs + c - b.split];
                        sA[i] = (sycl::half) v;
                    }
                }
                if (ragged) {  // a partial k-step leaves stale weights to clear (rows past the job are never stored)
                    for (int i = t; i < XK * XR / 2; i += WG) sB[i] = Half2(0.0f);
                    sycl::group_barrier(it.get_group());
                }
                for (int item = t; item < XR * (XK / V); item += WG) {
                    const int n = item % XR, st = item / XR;  // consecutive threads: consecutive rows (conflict-free)
                    const int r = r_base + n;
                    if (r < b.rows && k0 + st * V < b.cols)
                        step_decode_packed<T>(row_of(b.w, (size_t) r), k0 / V + st,
                                              [&](int c, float v0, float v1) { sB[((c - k0) / 2) * XR + n] = Half2((sycl::half) v0, (sycl::half) v1); }, tb);
                }
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < XK; kk += 16) {
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pB + kk * XR + sn * 32, 2 * XR);
                    for (int m = 0; m < XMT; ++m) {
                        xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                        xmx::joint_matrix_load(sg, ma, pA + (sm * XMT + m) * 8 * XK + kk, XK);
                        xmx::joint_matrix_mad(sg, acc[m], ma, mb, acc[m]);
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            float * sCg = reinterpret_cast<float *>(sb_h);
            auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCg);
            for (int m = 0; m < XMT; ++m) xmx::joint_matrix_store(sg, acc[m], pC + (sgid * XMT + m) * 128, 16, xmx::layout::row_major);
            sycl::group_barrier(it.get_group());
            for (int i = t; i < XT * XR; i += WG) {
                const int u = i / XR, n = i % XR;
                const int tok = tok_base + u, r = r_base + n;
                const int sgo = (u / (8 * XMT)) * 4 + n / 16, m = (u / 8) % XMT;
                if (tok < ntok && r < b.rows) b.y[(size_t) tok * b.ys + r] = sCg[(sgo * XMT + m) * 128 + (u % 8) * 16 + n % 16];
            }
        });
    });
}
#endif


// Grouped XMX for the experts: a work-group = one tile of up to GT (token, expert) pairs routed to the same
// expert x GR rows of that expert's matrix. y[pair][row] = W_e[row] . x[pair / pdiv] * escale[e] * pw[pair].
#ifndef INK_GR
#define INK_GR 128
#endif
#ifndef INK_GT
#define INK_GT 64
#endif
constexpr int GT = INK_GT, GR = INK_GR;
constexpr int GNS = GR / 16;              // sub-groups across the rows
constexpr int GMT = GT / 8 / (RPG / GNS);  // 8-pair tiles per sub-group
#ifndef INK_GK
#define INK_GK 128
#endif
constexpr int GK = INK_GK;  // k-step of the expert kernel (>= the largest step_vals, 128)  // GT = 2 sub-group rows x GMT tiles x 8 pairs

// Epilogue of k_gxmm. GX_STORE: y[pair][row]. GX_SITU: the gate-up matrix (gate rows [0, nff), up rows
// [nff, 2 nff)); a work-group takes GR/2 gate rows and the matching up rows and writes act[pair][i] =
// SITU(gate, up) in f16. GX_ADD: y[pair / tdiv][row] += value (float atomics), the per-token sum of the experts.
enum GxMode { GX_STORE, GX_SITU, GX_ADD };
struct GxOut {
    float * y = nullptr;
    size_t ys = 0;
    sycl::half * act = nullptr;
    int nff = 0, tdiv = 1;
    float beta = 0.0f, lb = 0.0f;
};

#ifndef INK_NO_XMX
template <uint32_t T, int MODE, typename XT>
sycl::event k_gxmm(sycl::queue & q, const WRef w, int cols, int rows_e, const XT * x, size_t xs, int pdiv, const int32_t * pairs,
                   const int32_t * tiles, int max_tiles, const float * escale, const float * pw, const GxOut o, int dbg = 0) {
    const int rtiles = rows_e / GR;
    const bool ragged = cols % GK != 0;
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sA(GT * GK, cgh);
        // the weight tile in packed XMX layout; after the k loop it holds the accumulators (as float)
        constexpr int SB = GK * GR > 2 * RPG * GMT * 128 ? GK * GR : 2 * RPG * GMT * 128;
        using Half2 = sycl::vec<sycl::half, 2>;
        sycl::local_accessor<Half2, 1> sB(SB / 2, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) max_tiles * rtiles * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
            const auto sg = it.get_sub_group();
            const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int sgid = (int) sg.get_group_id()[0];
            const int tile = g / rtiles, rt = g % rtiles;
            if (tile >= tiles[0]) return;  // uniform over the work-group
            const int e = tiles[1 + 3 * tile], first = tiles[2 + 3 * tile], nb = tiles[3 + 3 * tile];
            // the matrix row behind local row n
            auto grow = [&](int n) { return MODE == GX_SITU ? (n < GR / 2 ? rt * (GR / 2) + n : o.nff + rt * (GR / 2) + n - GR / 2) : rt * GR + n; };
            const int sm = sgid / GNS, sn = sgid % GNS;  // pairs [sm*8*GMT, ...), rows [sn*16, sn*16+16)
            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> acc[GMT];
            for (int m = 0; m < GMT; ++m) xmx::joint_matrix_fill(sg, acc[m], 0.0f);
            const q::Tabs tb;
            constexpr int V = step_vals<T>();
            auto pA = sA.template get_multi_ptr<sycl::access::decorated::no>();
            auto * sb_h = reinterpret_cast<sycl::half *>(sB.template get_multi_ptr<sycl::access::decorated::no>().get());
            auto pB = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sb_h);
            for (int k0 = 0; k0 < cols; k0 += GK) {
                // activations: 8 consecutive values per item (cols is a multiple of 8)
                for (int i = t; i < GT * GK / 8; i += WG) {
                    const int u = i / (GK / 8), c = k0 + (i % (GK / 8)) * 8;
                    sycl::vec<sycl::half, 8> v8(0.0f);
                    if (u < nb && c < cols) {
                        const XT * xr = x + (size_t) (pairs[first + u] / pdiv) * xs + c;
                        if constexpr (std::is_same_v<XT, sycl::half>) {
                            v8 = *(const sycl::vec<sycl::half, 8> *) xr;
                        } else {
                            const sycl::float4 a0 = *(const sycl::float4 *) xr, a1 = *(const sycl::float4 *) (xr + 4);
                            for (int e = 0; e < 4; ++e) {
                                v8[e] = (sycl::half) a0[e];
                                v8[4 + e] = (sycl::half) a1[e];
                            }
                        }
                    }
                    *(sycl::vec<sycl::half, 8> *) &sA[u * GK + (i % (GK / 8)) * 8] = v8;
                }
                if (ragged) {  // only a partial last k-step leaves stale weights to clear
                    for (int i = t; i < GK * GR / 2; i += WG) sB[i] = Half2(0.0f);
                    sycl::group_barrier(it.get_group());
                }
                if constexpr (T == q::IQ1_SR) {  // a 32-value sub-block per item
                    for (int item = t; item < GR * (GK / 32); item += WG) {
                        const int n = item % GR, st = item / GR;
                        if (k0 + st * 32 < cols && !(dbg & 1))
                            iq1s_part_packed(row_of(w, (size_t) e * rows_e + grow(n)), k0 / 32 + st,
                                             [&](int c, float v0, float v1) { sB[((c - k0) / 2) * GR + n] = Half2((sycl::half) v0, (sycl::half) v1); }, tb);
                    }
                } else {
                    for (int item = t; item < GR * (GK / V); item += WG) {
                        const int n = item % GR, st = item / GR;  // consecutive threads: consecutive rows (conflict-free)
                        if (k0 + st * V < cols && !(dbg & 1))
                            step_decode_packed<T>(row_of(w, (size_t) e * rows_e + grow(n)), k0 / V + st,
                                                  [&](int c, float v0, float v1) { sB[((c - k0) / 2) * GR + n] = Half2((sycl::half) v0, (sycl::half) v1); }, tb);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int kk = 0; kk < GK && !(dbg & 2); kk += 16) {
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                    xmx::joint_matrix_load(sg, mb, pB + kk * GR + sn * 32, 2 * GR);
                    for (int m = 0; m < GMT; ++m) {
                        xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                        xmx::joint_matrix_load(sg, ma, pA + (sm * GMT + m) * 8 * GK + kk, GK);
                        xmx::joint_matrix_mad(sg, acc[m], ma, mb, acc[m]);
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            float * sCg = reinterpret_cast<float *>(sb_h);
            auto pC = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(sCg);
            for (int m = 0; m < GMT; ++m) xmx::joint_matrix_store(sg, acc[m], pC + (sgid * GMT + m) * 128, 16, xmx::layout::row_major);
            sycl::group_barrier(it.get_group());
            const float es = escale ? escale[e] : 1.0f;
            auto cval = [&](int u, int n) {
                const int sgo = (u / (8 * GMT)) * GNS + n / 16, m = (u / 8) % GMT;
                return sCg[(sgo * GMT + m) * 128 + (u % 8) * 16 + n % 16];
            };
            if constexpr (MODE == GX_SITU) {
                for (int i = t; i < GT * (GR / 2); i += WG) {
                    const int u = i / (GR / 2), n = i % (GR / 2);
                    if (u >= nb) continue;
                    const int pr = pairs[first + u];
                    const float gg = cval(u, n) * es, uu = cval(u, n + GR / 2) * es;
                    const float a = o.beta * sycl::tanh(gg / o.beta) * sigmoidf(gg);
                    o.act[(size_t) pr * o.nff + rt * (GR / 2) + n] = (sycl::half) (a * (o.lb > 0.0f ? o.lb * sycl::tanh(uu / o.lb) : uu));
                }
            } else {
                for (int i = t; i < GT * GR; i += WG) {
                    const int u = i / GR, n = i % GR;
                    if (u >= nb) continue;
                    const int pr = pairs[first + u];
                    const float v = cval(u, n) * es * (pw ? pw[pr] : 1.0f);
                    if constexpr (MODE == GX_ADD) {
                        sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(
                            o.y[(size_t) (pr / o.tdiv) * o.ys + rt * GR + n]).fetch_add(v);
                    } else {
                        o.y[(size_t) pr * o.ys + rt * GR + n] = v;
                    }
                }
            }
        });
    });
}
#endif

// Depth mix, batched: work-group (token, output row). All per-token arrays are token-major with stride D.
struct BMix {
    const sycl::half * st[12] = {};  // stored states (RMS-normalised, f16)
    int ns = 0;
    const float * cur = nullptr;
    const float * qw = nullptr;
    int nq = 1;
    const float * normw[4] = {};
    float * out[4] = {};
    float * outn[4] = {};
    sycl::half * push = nullptr;
    float eps = 1e-6f;
};

// NS (stored states) at compile time and all n scores from one local-memory exchange, as k_mix_n in fast.cpp: the
// runtime-indexed sc[13] went to scratch memory and the n work-group reductions ran back to back
template <int NS> sycl::event k_bmix_n(sycl::queue & q, const BMix a, int ntok) {
    return q.submit([&](sycl::handler & cgh) {
    sycl::local_accessor<float, 1> red(RPG * 13, cgh);
    cgh.parallel_for(sycl::nd_range<1>((size_t) ntok * a.nq * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
        const auto grp = it.get_group();
        const auto sg = it.get_sub_group();
        const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
        const int g = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const int j = g % a.nq;
        const size_t to = (size_t) (g / a.nq) * D;
        float c[PER];
        if (a.cur) {
            float ss = 0.0f;
            for (int k = 0; k < PER; ++k) {
                c[k] = a.cur[to + l + k * WG];
                ss += c[k] * c[k];
            }
            ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
            const float cs = 1.0f / sycl::sqrt(ss / D + 1e-6f);
            for (int k = 0; k < PER; ++k) c[k] *= cs;
            if (a.push && j == 0)
                for (int k = 0; k < PER; ++k) a.push[to + l + k * WG] = (sycl::half) c[k];
        } else {
            for (int k = 0; k < PER; ++k) c[k] = 0.0f;
        }
        const int n = NS + (a.cur ? 1 : 0);
        float sc[NS + 1];
        float mx = 0.0f;
        if (n == 1) {
            sc[0] = 0.0f;
        } else {
            mx = -INFINITY;
            const float * qr = a.qw + (size_t) j * D;
            const float inv = 1.0f / sycl::sqrt((float) D);
            float qv[PER];
            for (int k = 0; k < PER; ++k) qv[k] = qr[l + k * WG];
#pragma unroll
            for (int s = 0; s < NS + 1; ++s) {
                if (s >= n) break;
                float acc = 0.0f;
                for (int k = 0; k < PER; ++k) acc += (s < NS ? (float) a.st[s][to + l + k * WG] : c[k]) * qv[k];
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) red[sgid * 13 + s] = acc;
            }
            sycl::group_barrier(grp);
#pragma unroll
            for (int s = 0; s < NS + 1; ++s) {
                if (s >= n) break;
                float v = 0.0f;
                for (int g2 = 0; g2 < RPG; ++g2) v += red[g2 * 13 + s];
                sc[s] = v * inv;
                mx = sycl::fmax(mx, sc[s]);
            }
        }
        float sum = 0.0f;
#pragma unroll
        for (int s = 0; s < NS + 1; ++s) {
            if (s >= n) break;
            sc[s] = sycl::exp(sc[s] - mx);
            sum += sc[s];
        }
        if (!a.out[j] && !a.outn[j]) return;
        float o[PER];
        float ss = 0.0f;
        for (int k = 0; k < PER; ++k) {
            const int i = l + k * WG;
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < NS + 1; ++s) {
                if (s >= n) break;
                acc += sc[s] * (s < NS ? (float) a.st[s][to + i] : c[k]);
            }
            o[k] = acc / sum;
            ss += o[k] * o[k];
        }
        ss = sycl::reduce_over_group(grp, ss, sycl::plus<float>());
        if (a.outn[j]) {
            const float r = 1.0f / sycl::sqrt(ss / D + 1e-6f);
            for (int k = 0; k < PER; ++k) a.outn[j][to + l + k * WG] = o[k] * r;
        }
        if (a.out[j]) {
            const float r = a.normw[j] ? 1.0f / sycl::sqrt(ss / D + a.eps) : 1.0f;
            for (int k = 0; k < PER; ++k) {
                const int i = l + k * WG;
                a.out[j][to + i] = o[k] * r * (a.normw[j] ? a.normw[j][i] : 1.0f);
            }
        }
    });
    });
}

sycl::event k_bmix(sycl::queue & q, const BMix a, int ntok) {
    switch (a.ns) {
        case 0: return k_bmix_n<0>(q, a, ntok);
        case 1: return k_bmix_n<1>(q, a, ntok);
        case 2: return k_bmix_n<2>(q, a, ntok);
        case 3: return k_bmix_n<3>(q, a, ntok);
        case 4: return k_bmix_n<4>(q, a, ntok);
        case 5: return k_bmix_n<5>(q, a, ntok);
        case 6: return k_bmix_n<6>(q, a, ntok);
        case 7: return k_bmix_n<7>(q, a, ntok);
        case 8: return k_bmix_n<8>(q, a, ntok);
        case 9: return k_bmix_n<9>(q, a, ntok);
        case 10: return k_bmix_n<10>(q, a, ntok);
        case 11: return k_bmix_n<11>(q, a, ntok);
        default: return k_bmix_n<12>(q, a, ntok);
    }
}

// Weighted RMS norm of up to 3 token-major arrays.
struct BNorm {
    const float * x[3] = {}, * w[3] = {};
    float * y[3] = {};
    int n = 0;
    float eps = 1e-6f;
};

sycl::event k_bnorm(sycl::queue & q, const BNorm a, int ntok) {
    return q.parallel_for(sycl::nd_range<1>((size_t) a.n * ntok * WG, WG), [=](sycl::nd_item<1> it) {
        const int g = (int) it.get_group(0), l = (int) it.get_local_id(0);
        const int j = g % a.n;
        const size_t to = (size_t) (g / a.n) * D;
        float v[PER];
        float ss = 0.0f;
        for (int k = 0; k < PER; ++k) {
            v[k] = a.x[j][to + l + k * WG];
            ss += v[k] * v[k];
        }
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float r = 1.0f / sycl::sqrt(ss / D + a.eps);
        for (int k = 0; k < PER; ++k) a.y[j][to + l + k * WG] = v[k] * r * a.w[j][l + k * WG];
    });
}

// Loop control combine: out = cur - tanh(forget) * cur + tanh(gain) * msg, elementwise over token-major arrays.
struct BCtl {
    const float * cur[4] = {}, * msg[4] = {}, * gain[4] = {}, * forget[4] = {};
    float * out[4] = {};
    int n = 0;
};

sycl::event k_bctl(sycl::queue & q, const BCtl a, int ntok) {
    return q.parallel_for(sycl::range<1>((size_t) a.n * ntok * D), [=](sycl::id<1> id) {
        const size_t i = id[0] % ((size_t) ntok * D);
        const int c = (int) (id[0] / ((size_t) ntok * D));
        const float x = a.cur[c][i];
        a.out[c][i] = x - sycl::tanh(a.forget[c][i]) * x + sycl::tanh(a.gain[c][i]) * a.msg[c][i];
    });
}

// The value of channel c at token t for a 4-tap causal convolution: the chunk's raw inputs, or the slot's
// history (the 3 inputs before the chunk) for t < 0.
inline float conv_in(const float * raw, size_t rs, const float * hist, int c, int t) {
    return t >= 0 ? raw[(size_t) t * rs + c] : hist[c * 3 + 3 + t];
}

// History update after a chunk of n tokens: the last 3 inputs of each channel.
sycl::event k_bhist(sycl::queue & q, const float * raw, size_t rs, float * hist, int channels, int ntok) {
    return q.parallel_for(sycl::range<1>(channels), [=](sycl::id<1> id) {
        const int c = (int) id[0];
        float nv[3];
        for (int j = 0; j < 3; ++j) nv[j] = conv_in(raw, rs, hist, c, ntok - 3 + j);
        for (int j = 0; j < 3; ++j) hist[c * 3 + j] = nv[j];
    });
}

// Post convolution + residual over a chunk: out[t][i] = (drop ? 0 : res[t][i]) + (y + conv) / sqrt(5).
sycl::event k_bconv_res(sycl::queue & q, const float * raw, const float * w, const float * hist, const float * res, float * out,
                        bool drop, int ntok) {
    return q.parallel_for(sycl::range<2>((size_t) ntok, D), [=](sycl::id<2> id) {
        const int t = (int) id[0], i = (int) id[1];
        float cv = 0.0f;
        for (int j = 0; j < 4; ++j) cv += w[j + 4 * i] * conv_in(raw, D, hist, i, t - 3 + j);
        const float y = raw[(size_t) t * D + i];
        out[(size_t) t * D + i] = (drop ? 0.0f : res[(size_t) t * D + i]) + (y + cv) * 0.44721359549995793f;
    });
}

// Unpack a whole weight to fp16, row-major [rows][cols] (for the library GEMM path, INK_DQ).
// (scp: the values times scp[si] * mul, e.g. an expert's scale times a power of two)
template <uint32_t T> sycl::event k_dequant(sycl::queue & q, const WRef w, int rows, int cols, sycl::half * out, const float * scp = nullptr,
                                            int si = 0, float mul = 1.0f) {
    constexpr int V = step_vals<T>();
    const int spr = cols / V;
    const size_t n = (size_t) rows * spr;
    return q.parallel_for(sycl::range<1>((n + 255) / 256 * 256), [=](sycl::id<1> id) {
        const size_t i = id[0];
        if (i >= n) return;
        const int r = (int) (i / spr), st = (int) (i % spr);
        const q::Tabs tb;
        const float sc = scp ? scp[si] * mul : mul;
        if constexpr (T == q::IQ1_SR) {  // its decoder's emit order spills a register buffer: store pairs directly
            auto * o = reinterpret_cast<sycl::vec<sycl::half, 2> *>(out + (size_t) r * cols);
            step_decode_packed<T>(row_of(w, (size_t) r), st, [&](int c, float v0, float v1) { o[c / 2] = sycl::vec<sycl::half, 2>((sycl::half) (v0 * sc), (sycl::half) (v1 * sc)); }, tb);
            return;
        }
        // the step's V values in registers, then 16-byte stores (a step's columns are [st * V, st * V + V))
        sycl::vec<sycl::half, 8> buf[V / 8];
        const int c0 = st * V;
        step_decode_packed<T>(row_of(w, (size_t) r), st, [&](int c, float v0, float v1) {
            const int k = c - c0;
            buf[k / 8][k % 8] = (sycl::half) (v0 * sc);
            buf[k / 8][k % 8 + 1] = (sycl::half) (v1 * sc);
        }, tb);
        auto * o = reinterpret_cast<sycl::vec<sycl::half, 8> *>(out + (size_t) r * cols + c0);
        for (int k = 0; k < V / 8; ++k) o[k] = buf[k];
    });
}

// x[t][c] (stride xs, columns >= split from x2) -> xh[t][c] fp16, dense.
sycl::event k_tohalf(sycl::queue & q, const float * x, const float * x2, int split, size_t xs, int ntok, int cols, sycl::half * xh) {
    const size_t n = (size_t) ntok * cols;
    return q.parallel_for(sycl::range<1>((n + 255) / 256 * 256), [=](sycl::id<1> id) {
        const size_t i = id[0];
        if (i >= n) return;
        const int t = (int) (i / cols), c = (int) (i % cols);
        xh[i] = (sycl::half) (c < split ? x[(size_t) t * xs + c] : x2[(size_t) t * xs + c - split]);
    });
}

}  // namespace

// ---------------------------------------------------------------------------------------------------

void FastEngine::run_bmm(const char * label, const std::vector<BJob> & js, int ntok) {
    std::vector<uint32_t> order;
    for (const BJob & j : js)
        if (std::find(order.begin(), order.end(), j.type) == order.end()) order.push_back(j.type);
#ifdef INK_MKL
    const int dq_min = dq_min_;  // library GEMM from this many tokens (0: off)
    const auto lib = [&](const BJob & j) {
        if (dq_min <= 0 || ntok < dq_min || !use_xmx || j.cols % 8) return false;
        int v = 0;
        dispatch_type(j.type, [&](auto tag) { v = step_vals<decltype(tag)::value>(); });
        return j.cols % v == 0 && v % 8 == 0;
    };
    for (const BJob & j : js) {
        if (!lib(j)) continue;
        const size_t wn = (size_t) j.rows * j.cols, xn = (size_t) ntok * j.cols;
        if (wn > dq_wn_) { if (dq_w_) sycl::free(dq_w_, q_); dq_w_ = sycl::malloc_device<sycl::half>(wn, q_); dq_wn_ = wn; if (!dq_w_) throw std::runtime_error("dequant scratch: out of device memory"); }
        if (xn > dq_xn_) { if (dq_x_) sycl::free(dq_x_, q_); dq_x_ = sycl::malloc_device<sycl::half>(xn, q_); dq_xn_ = xn; if (!dq_x_) throw std::runtime_error("dequant scratch: out of device memory"); }
        if (j.x != dq_xsrc_ || j.x2 != dq_x2src_ || j.split != dq_split_ || j.cols != dq_cols_) {
            P(label, k_tohalf(q_, j.x, j.x2, j.split, j.xs, ntok, j.cols, dq_x_));
            dq_xsrc_ = j.x; dq_x2src_ = j.x2; dq_split_ = j.split; dq_cols_ = j.cols;
        }
        dispatch_type(j.type, [&](auto tag) { P(label, k_dequant<decltype(tag)::value>(q_, j.w, j.rows, j.cols, dq_w_)); });
        using namespace oneapi::mkl;
        P(label, blas::row_major::gemm(q_, transpose::nontrans, transpose::trans, ntok, j.rows, j.cols, 1.0f, dq_x_, j.cols,
                                       dq_w_, j.cols, 0.0f, j.y, (int64_t) j.ys));
    }
    dq_xsrc_ = nullptr;
#else
    const auto lib = [](const BJob &) { return false; };
#endif
    for (uint32_t t : order) {
        BJobs g;
        int rows = 0;
#ifdef INK_NO_XMX
        const bool xm = false;
#else
        const bool xm = use_xmx && ntok >= 8;
#endif
        for (BJob j : js) {
            if (j.type != t || lib(j)) continue;
            if (g.n == 8) throw std::runtime_error("run_bmm: too many jobs of one format");
            j.row0 = rows;
            rows += xm ? (j.rows + XR - 1) / XR * XR : j.rows;  // XMX tiles: every job starts on a tile boundary
            g.j[g.n++] = j;
        }
        if (g.n == 0) continue;
        dispatch_type(t, [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
#ifdef INK_NO_XMX
            P(label, k_bmm<T>(q_, g, rows, ntok));
#else
            P(label, xm ? k_xmm<T>(q_, g, rows, ntok) : k_bmm<T>(q_, g, rows, ntok));
#endif
        });
    }
}

static BJob bjob(const W & w, const float * x, size_t xs, float * y, size_t ys, const float * x2 = nullptr, int split = 1 << 30) {
    BJob j;
    j.w = wref(w);
    j.type = w.ktype;
    j.cols = (int) w.ne[0];
    j.rows = (int) w.ne[1];
    j.x = x;
    j.x2 = x2 ? x2 : x;
    j.split = split;
    j.xs = xs;
    j.y = y;
    j.ys = ys;
    return j;
}

void FastEngine::bvisit(const Visit & v, int n, int pos0) {
    const Hparams & h = hp_;
    const LayerW & L = m_.layers[v.ip];
    const bool swa = h.is_swa[v.ip];
    const bool loop = !v.bank.empty();
    const int nh = h.n_head, nkv = h.n_head_kv, kvw = nkv * HD, ratio = nh / nkv;
    const LoopW * lw = loop ? &m_.loops[v.ip - h.loop_start] : nullptr;
    const size_t TD = (size_t) TB_ * D;  // one [TB][D] array
    auto store = [&](int id) { return bstore_ + (size_t) id * TD; };
    const W * norms[3] = {swa ? &L.attn_norm : &L.q_inp_norm, swa ? &L.attn_norm : &L.k_inp_norm, swa ? &L.attn_norm : &L.v_inp_norm};

    if (v.restart >= 0) {
        BMix a;
        a.cur = bxa_;
        a.push = store(v.restart);
        P("b_restart", k_bmix(q_, a, n));
        P("b_restart", q_.memcpy(bxa_, bprelude_, (size_t) n * D * sizeof(float)));
    }

    // attention inputs. Loop visits run the three controllers (Q, K, V) one after the other, each from its own mix
    // query to its normed projection input, so the pool holds one controller's temporaries, not three (pool
    // 23 -> 10 [TB][D] arrays: a larger prompt chunk fits the same VRAM). The mix kernel reads the states per query
    // either way.
    const float * qw0 = L.attn_res_query.ok() ? L.attn_res_query.f32() : nullptr;
    const int nq = qw0 ? (int) L.attn_res_query.ne[1] : 1;
    auto attn_mix = [&](int j0, int nqs, bool first, float * out, float * outn, bool normed) {
        BMix a;
        a.qw = qw0 ? qw0 + (size_t) j0 * D : nullptr;
        if (a.qw) {
            for (size_t s = 0; s < v.blocks.size(); ++s) a.st[s] = store(v.blocks[s]);
            a.ns = (int) v.blocks.size();
        }
        a.nq = nqs;
        a.cur = bxa_;
        a.eps = h.eps;
        if (first && v.push >= 0) a.push = store(v.push);
        for (int j = 0; j < nqs; ++j) {
            a.out[j] = out + j * TD;
            if (normed) a.normw[j] = norms[j0 + j]->f32();
            else a.outn[j] = outn + j * TD;
        }
        P("b_mix", k_bmix(q_, a, n));
    };
    const float * nin[3];
    for (int j = 0; j < 3; ++j) nin[j] = bnin_ + (swa && !loop ? 0 : j) * TD;
    if (!loop) {
        attn_mix(0, nq, true, bnin_, nullptr, true);
    } else {
        for (int c = 0; c < 3; ++c) {
            // a sliding-window visit has one attention input for Q, K and V: mixed once
            const bool per_c = !swa && nq > 1;  // (the old code mixed every query but read output 0 in these visits)
            if (c == 0 || per_c) attn_mix(per_c ? c : 0, 1, c == 0, bin_, binn_, false);
            BMix b;
            for (size_t s = 0; s < v.bank.size(); ++s) b.st[s] = store(v.bank[s]);
            b.ns = (int) v.bank.size();
            b.qw = lw->msg_query.f32() + (size_t) c * D;
            b.nq = 1;
            b.out[0] = bmsg_;
            b.outn[0] = bmsgn_;
            P("b_mix", k_bmix(q_, b, n));
            run_bmm("b_ctl", {bjob(lw->down[c], binn_, D, bg_ + (size_t) c * TB_ * 64, 64, bmsgn_, D)}, n);
            run_bmm("b_ctl", {bjob(lw->gain[c], bg_ + (size_t) c * TB_ * 64, 64, bgain_, D),
                              bjob(lw->forget[c], bg_ + (size_t) c * TB_ * 64, 64, bforget_, D)}, n);
            BCtl k;
            k.n = 1;
            k.cur[0] = bin_;
            k.msg[0] = bmsg_;
            k.gain[0] = bgain_;
            k.forget[0] = bforget_;
            k.out[0] = bctl_;
            P("b_ctlk", k_bctl(q_, k, n));
            BNorm nm;
            nm.n = 1;
            nm.eps = h.eps;
            nm.x[0] = bctl_;
            nm.w[0] = norms[c]->f32();
            nm.y[0] = bnin_ + c * TD;
            P("b_norm", k_bnorm(q_, nm, n));
        }
        for (int j = 0; j < 3; ++j) nin[j] = bnin_ + j * TD;
    }

    // projections: bproj_ is [TB][PJ] with the decode layout (Q 0, K 3072, V 4096, R 5120, sink 5504, gate 5528,
    // kdyn 8600, vdyn 8632)
    constexpr size_t PJ = 8704;
    float * Q = bproj_, * K = bproj_ + 3072, * V = bproj_ + 4096, * R = bproj_ + 5120, * sink = bproj_ + 5504,
          * gate = bproj_ + 5528, * kdyn = bproj_ + 8600, * vdyn = bproj_ + 8632;
    {
        std::vector<BJob> js = {bjob(L.wq, nin[0], D, Q, PJ), bjob(L.wk, nin[1], D, K, PJ), bjob(L.wv, nin[2], D, V, PJ),
                                bjob(L.rel, nin[0], D, R, PJ), bjob(L.sink_proj, nin[0], D, sink, PJ), bjob(L.gate, nin[0], D, gate, PJ)};
        if (!swa) {
            js.push_back(bjob(L.k_conv_proj, nin[1], D, kdyn, PJ));
            js.push_back(bjob(L.v_conv_proj, nin[2], D, vdyn, PJ));
        }
        run_bmm("b_proj", js, n);
    }

    // Q/K/V/R post-processing over the chunk; K and V convolve across time and go to the cache
    {
        const float * qclip = L.q_clip.f32(), * rclip = L.rel_clip.f32(), * kconv = L.k_conv.f32(), * vconv = L.v_conv.f32();
        const float * hist = hist_[v.slot];
        int8_t * kc = kc_[v.slot], * vc = vc_[v.slot];
        sycl::half * ks = ks_[v.slot], * vs = vs_[v.slot];
        const bool kv4 = kv4_;
        float * qf = bq_, * rf = br_;
        const float qk_clip = h.qk_clip, rel_clip = h.rel_clip, alpha = h.log_alpha, floor_ = h.log_floor;
        const int n_rel = h.n_rel, ring = swa ? kv_len_[v.slot] : 0;
        const int kvlen = kv_len_[v.slot];  // head-major cache: [head][kvlen][HD]
        const bool full = !swa;
        const float cnorm = 1.0f / std::sqrt((float) (4 * (full ? 2 : 1) + 1));
        const float * proj = bproj_;
        const int groups = nh + 2 * nkv + nh;
        P("b_qkv", q_.parallel_for(sycl::nd_range<1>((size_t) n * groups * HD, HD), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int gg = (int) it.get_group(0), t = (int) it.get_local_id(0);
            const int tok = gg / groups, g = gg % groups;
            const int pos = pos0 + tok;
            const float * pr = proj + (size_t) tok * PJ;
            const float tau = full ? 1.0f + alpha * sycl::log(sycl::fmax(1.0f, (float) (pos + 1) / floor_)) : 1.0f;
            if (g < nh) {
                const int i = g * HD + t;
                float x = pr[i] * qclip[i];
                const float ss = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
                x *= sycl::clamp(qk_clip / (sycl::sqrt(ss) + 1e-6f), 0.0f, 1.0f);
                qf[(size_t) tok * nh * HD + i] = x * tau;
            } else if (g < nh + 2 * nkv) {
                const bool is_v = g >= nh + nkv;
                const int kh = g - nh - (is_v ? nkv : 0);
                const int c = kh * HD + t;
                const int ch = (is_v ? kvw : 0) + c;
                const float * w = is_v ? vconv : kconv;
                const int off = is_v ? 4096 : 3072;  // raw K or V within a token's projections
                float xx[4];
                for (int j = 0; j < 4; ++j) {
                    const int tt = tok - 3 + j;
                    xx[j] = tt >= 0 ? proj[(size_t) tt * PJ + off + c] : hist[ch * 3 + 3 + tt];
                }
                float o = 0.0f;
                for (int j = 0; j < 4; ++j) o += w[j + 4 * c] * xx[j];
                if (full) {
                    const float * dyn = pr + (is_v ? 8632 : 8600);
                    for (int lag = 0; lag < 4; ++lag) o += dyn[lag + 4 * kh] * xx[3 - lag];
                }
                float x = (xx[3] + o) * cnorm;
                const float ss = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
                if (is_v) x *= 1.0f / sycl::sqrt(ss / HD + 1e-6f);
                else x *= sycl::clamp(qk_clip / (sycl::sqrt(ss) + 1e-6f), 0.0f, 1.0f);
                const int idx = ring ? pos % ring : pos;
                kv_put(grp, it.get_sub_group(), t, x, kv4, is_v ? vc : kc, is_v ? vs : ks, ((size_t) kh * kvlen + idx) * HD + t);
            } else {
                const int rh = g - nh - 2 * nkv;
                const int i = rh * n_rel + t;
                float x = t < n_rel ? pr[5120 + i] * rclip[i] : 0.0f;
                const float ss = sycl::reduce_over_group(grp, x * x, sycl::plus<float>());
                x *= sycl::clamp(rel_clip / (sycl::sqrt(ss) + 1e-6f), 0.0f, 1.0f);
                if (t < n_rel) rf[(size_t) tok * nh * n_rel + i] = x * tau;
            }
        }));
        // convolution history of K and V: the chunk's last 3 raw inputs (K at channel 0, V at kvw)
        // K and V raw inputs (separate runs: with tensor parallel a shard's K channels end before V's offset)
        bhist("b_qkv", bproj_ + 3072, PJ, v.slot, 0, kvw, n);
        bhist("b_qkv", bproj_ + 4096, PJ, v.slot, kvw, kvw, n);
    }

    // attention: flash attention over blocks of QB query tokens; the KV head's query heads share each K/V tile
    {
        const float * qf = bq_, * rf = br_, * pr = bproj_;
        const int8_t * kc = kc_[v.slot], * vc = vc_[v.slot];
        const sycl::half * ksc = ks_[v.slot], * vsc = vs_[v.slot];
        const bool kv4 = kv4_;
        const float * rb = L.rel_bias.f32();
        const int extent = (int) L.rel_bias.ne[1], n_rel = h.n_rel, n_swa = h.n_swa;
        const int ring = swa ? kv_len_[v.slot] : 0;
        const int kvlen = kv_len_[v.slot];  // head-major cache: [head][kvlen][HD]
        float * att = batt_;
        const float scale = 1.0f / std::sqrt((float) HD);
        const int nqb = (n + QB - 1) / QB;
        const int rows = ratio * QB;
#ifndef INK_NO_XMX
        // relative-position bias as a table, bt[tok][head][dist] = rf[tok][head] . rb[dist], computed once per chunk
        // (the attention kernel then reads one value per score instead of a 16-term product from local memory)
        static const bool use_bt = !getenv("INK_BT") || atoi(getenv("INK_BT")) != 0;
        sycl::half * bt = nullptr;
        if (use_bt && use_xmx && n_rel <= 16) {
            const size_t need = (size_t) TB_ * nh * extent;
            if (need > bt_n_) { if (bt_) sycl::free(bt_, q_); bt_ = sycl::malloc_device<sycl::half>(need, q_); bt_n_ = need; if (!bt_) throw std::runtime_error("bias table: out of device memory"); }
            bt = bt_;
            const int nhh = nh;
#ifdef INK_MKL
            if (n_rel == 16) {  // bt = rf (n*nh x 16) . rb^T (16 x extent), on the matrix units
                const size_t na = (size_t) n * nh * 16, nb = (size_t) extent * 16;
                if (na + nb > bth_n_) { if (bth_) sycl::free(bth_, q_); bth_ = sycl::malloc_device<sycl::half>(na + nb, q_); bth_n_ = na + nb; if (!bth_) throw std::runtime_error("bias table: out of device memory"); }
                sycl::half * ah = bth_, * bh = bth_ + na;
                P("b_bias", q_.parallel_for(sycl::range<1>(na + nb), [=](sycl::id<1> i) {
                    ah[i] = (sycl::half) (i < na ? rf[i] : rb[i - na]);
                }));
                using namespace oneapi::mkl;
                P("b_bias", blas::row_major::gemm(q_, transpose::nontrans, transpose::trans, (int64_t) n * nh, extent, 16, sycl::half(1.0f), ah, 16,
                                                  bh, 16, sycl::half(0.0f), bt, extent));
            } else
#endif
            P("b_bias", q_.parallel_for(sycl::range<2>((size_t) n * nh, (extent + 7) / 8), [=](sycl::id<2> id) {
                const size_t th = id[0];
                const int d0 = (int) id[1] * 8;
                float a[16];
                for (int e = 0; e < 16; ++e) a[e] = e < n_rel ? rf[th * n_rel + e] : 0.0f;
                sycl::vec<sycl::half, 8> o;
                for (int k = 0; k < 8; ++k) {
                    const int d = d0 + k;
                    float acc = 0.0f;
                    if (d < extent)
                        for (int e = 0; e < 16; ++e) acc += e < n_rel ? a[e] * rb[(size_t) n_rel * d + e] : 0.0f;
                    o[k] = (sycl::half) acc;
                }
                if (d0 + 8 <= extent) *(sycl::vec<sycl::half, 8> *) (bt + th * extent + d0) = o;
                else
                    for (int k = 0; k < 8 && d0 + k < extent; ++k) bt[th * extent + d0 + k] = o[k];
                (void) nhh;
            }));
        }
        // the chunk's K/V window dequantized once into fp16, in the matrix units' packed layouts (K: dim pairs x keys x 2,
        // V: key pairs x dims x 2), read by the kernel straight from global memory (mostly L2). Before, every query
        // block dequantized each key itself into local memory (~65 times a key in the sliding-window layers): the
        // kernel's largest cost. Off past 16k keys (full attention deep in a long prompt keeps the staging).
        static const bool use_kvp = !getenv("INK_KVP") || atoi(getenv("INK_KVP")) != 0;
        // INK_FA2: 0 off, 1 past the packed window only, 2 (default) every key range: the packed window then is not
        // needed (67 MB at 1024-token chunks: room for larger chunks), for ~3% of an 8k prompt
        static const int fa2_mode = fa2_setting();
        const bool use_fa2 = fa2_mode > 0, fa2_all = fa2_mode == 2;
        const int kbase = swa ? std::max(0, pos0 - n_swa + 1) : 0, kend = pos0 + n - 1;
        const int kstride = (kend - kbase + 1 + KT - 1) / KT * KT;
        // the row-owning kernel below: by default for every key range; with INK_FA2=1 only past the packed window (deep full
        // attention: 86k prompt 41 -> 30 s of attention), the old kernel on the packed window up to it (8k prompt 2,112 vs
        // 2,052 tok/s, 16k 2,022 vs 1,997)
        const bool fa2_on = use_fa2 && use_xmx && n_rel <= 16 && ratio >= 1 && ratio <= 16 && 16 / std::max(1, ratio) >= 1 &&
                            ((kend - kbase + 1 + KT - 1) / KT * KT > 16384 + 2 * KT || fa2_all);
        sycl::half * kp = nullptr, * vp = nullptr;
        if (!fa2_on && use_kvp && use_xmx && rows % 8 == 0 && kstride <= 16384 + 2 * KT) {
            const size_t need = (size_t) 2 * nkv * HD * kstride;
            if (need > kvp_n_) {
                if (kvp_) sycl::free(kvp_, q_);
                kvp_ = sycl::malloc_device<sycl::half>(need, q_);
                kvp_n_ = need;
                if (!kvp_) throw std::runtime_error("prompt attention: out of device memory");
            }
            kp = kvp_;
            vp = kvp_ + (size_t) nkv * HD * kstride;
            P("b_kvpack", q_.parallel_for(sycl::range<3>(nkv, kstride / 2, HD / 8), [=](sycl::id<3> id) {
                const int kvh = (int) id[0], i = 2 * (int) id[1], d8 = (int) id[2] * 8;
                auto get = [&](const int8_t * c, const sycl::half * sc, int k, float * out) {
                    if (k > kend) {
                        for (int e = 0; e < 8; ++e) out[e] = 0.0f;
                        return;
                    }
                    const size_t o = ((size_t) kvh * kvlen + (ring ? k % ring : k)) * HD + d8;
                    kv_get<8>(c, kv4, o, out);
                    const float d = (float) sc[o / 32];
                    for (int e = 0; e < 8; ++e) out[e] *= d;
                };
                float k0[8], k1[8], v0[8], v1[8];
                get(kc, ksc, kbase + i, k0);
                get(kc, ksc, kbase + i + 1, k1);
                get(vc, vsc, kbase + i, v0);
                get(vc, vsc, kbase + i + 1, v1);
                // K: element (d, key) at ((kvh * HD / 2 + d / 2) * kstride + key) * 2 + d % 2
                for (int e = 0; e < 8; e += 2)
                    *(sycl::vec<sycl::half, 4> *) (kp + (((size_t) kvh * (HD / 2) + (d8 + e) / 2) * kstride + i) * 2) =
                        sycl::vec<sycl::half, 4>((sycl::half) k0[e], (sycl::half) k0[e + 1], (sycl::half) k1[e], (sycl::half) k1[e + 1]);
                // V: element (key, d) at ((kvh * kstride / 2 + key / 2) * HD + d) * 2 + key % 2
                sycl::vec<sycl::half, 16> w;
                for (int e = 0; e < 8; ++e) {
                    w[2 * e] = (sycl::half) v0[e];
                    w[2 * e + 1] = (sycl::half) v1[e];
                }
                *(sycl::vec<sycl::half, 16> *) (vp + (((size_t) kvh * (kstride / 2) + i / 2) * HD + d8) * 2) = w;
            }));
        }
        // FA2 on the matrix units: a sub-group owns RPS 8-row tiles of one head (query rows) from start to end, so
        // the softmax runs in registers on the S accumulators (lane = key column) with sub-group reductions, and
        // only the f16 probabilities pass through a private slice of local memory to become the P.V operand. A
        // work-group holds 16 / ratio x 8 x RPS query tokens (the old kernel: 16), so each key is loaded and
        // unpacked that many fewer times; K/V tiles are double-buffered (the next tile's raw data is loaded into
        // registers before this tile's work and unpacked into the other buffer after it: one barrier a tile).
        // Tiles wholly below the diagonal and past the bias range skip the mask / bias work. Used past the packed window
        // (fa2_on). Measured (B580, 16k prompt / 32k): one row tile a sub-group with 256 registers 2.01 / 5.67 s; two row
        // tiles 15.5 s at 32k, 128 registers 10.9, 64-key tiles 4.2 at 16k (local memory: one work-group a core).
        // Softmax is ~38% of it (sub-group reductions per row), staging 17%, P.V 13%, QK 8% (INK_FA2_SKIP 4 / 1 / 8 / 2).
        constexpr int RPS = INK_FRPS, FKT = INK_FKT2;
        const int QF = 16 / std::max(1, ratio) * 8 * RPS, FSG = ratio * QF / (8 * RPS);
        if (fa2_on && FSG <= 16) {
            const int nqf = (n + QF - 1) / QF;
            static const int fskip_env = getenv("INK_FA2_SKIP") ? atoi(getenv("INK_FA2_SKIP")) : 0;  // developer aid
            const int fskip = fskip_env;
            namespace syclex = sycl::ext::oneapi::experimental;
            P("b_attn", q_.submit([&](sycl::handler & cgh) {
                using Half8 = sycl::vec<sycl::half, 8>;
                using Half16 = sycl::vec<sycl::half, 16>;
                constexpr int TILE = 2 * HD * FKT;  // halves: K^T then V
                sycl::local_accessor<Half16, 1> sKV(2 * TILE / 16, cgh);                 // two tiles (Q staging before)
                sycl::local_accessor<sycl::half, 1> sP((size_t) FSG * RPS * 8 * FKT, cgh);
                cgh.parallel_for(sycl::nd_range<1>((size_t) nkv * nqf * FSG * SG, (size_t) FSG * SG),
                                 syclex::properties{sycl::ext::intel::experimental::grf_size<INK_FGRF>},
                                 [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                    const auto grp = it.get_group();
                    const auto sg = it.get_sub_group();
                    const int WGT = FSG * SG;
                    const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
                    const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
                    const int kvh = g / nqf, qb = g % nqf;
                    const int tq0 = qb * QF, nu = sycl::min(QF, n - tq0), h0 = kvh * ratio;
                    const int per_head = QF / (8 * RPS), j = sgid / per_head, u0 = (sgid % per_head) * 8 * RPS, head = h0 + j;
                    auto * kvb = reinterpret_cast<sycl::half *>(sKV.template get_multi_ptr<sycl::access::decorated::no>().get());
                    auto pKVb = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(kvb);
                    sycl::half * myP = &sP[(size_t) sgid * RPS * 8 * FKT];
                    auto pP = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(myP);
                    // Q (scaled, f16) into registers, staged through the tile space in batches of rows
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> qa[RPS][HD / 16];
                    {
                        constexpr int BR = 2 * TILE / HD;  // rows a batch
                        const int rows_all = FSG * RPS * 8;
                        for (int r0 = 0; r0 < rows_all; r0 += BR) {
                            for (int i = t; i < BR * HD; i += WGT) {
                                const int r = r0 + i / HD, d = i % HD, jj = r / QF, u = r % QF;
                                kvb[i] = (sycl::half) (r < rows_all && u < nu ? qf[(size_t) (tq0 + u) * nh * HD + (h0 + jj) * HD + d] * scale : 0.0f);
                            }
                            sycl::group_barrier(grp);
                            const int my0 = sgid * RPS * 8;
                            #pragma unroll
                            for (int mt = 0; mt < RPS; ++mt) {
                                const int rr = my0 + mt * 8 - r0;
                                if (rr >= 0 && rr < BR)
                                    for (int kk = 0; kk < HD / 16; ++kk) xmx::joint_matrix_load(sg, qa[mt][kk], pKVb + rr * HD + kk * 16, HD);
                            }
                            sycl::group_barrier(grp);
                        }
                    }
                    xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> o[RPS][HD / 16];
                    #pragma unroll
                    for (int mt = 0; mt < RPS; ++mt)
                        for (int nn = 0; nn < HD / 16; ++nn) xmx::joint_matrix_fill(sg, o[mt][nn], 0.0f);
                    float m_r[RPS][8], l_r[RPS][8];
                    #pragma unroll
                    for (int mt = 0; mt < RPS; ++mt)
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            m_r[mt][r] = -INFINITY;
                            l_r[mt][r] = 0.0f;
                        }
                    const int pfirst = pos0 + tq0, plast = pos0 + tq0 + nu - 1;
                    const int klo = swa ? sycl::max(0, pfirst - n_swa + 1) : 0;
                    const int kt0 = klo / FKT * FKT;  // from the cache (4-bit: a quarter of the packed window's bytes)
                    // a thread's share of a tile: KI K items and VI V items (8 values each)
                    // a thread's share of a tile: KI items, each a key pair x 8 dims of K and of V
                    constexpr int NIT = FKT / 2 * HD / 8, KI = (NIT + 255) / 256 + 1;
                    sycl::uint2 rk[KI][2], rv[KI][2];
                    sycl::half dk[KI][2], dv[KI][2];
                    auto fetch = [&](int kt) {
                        #pragma unroll
                        for (int q2 = 0; q2 < KI; ++q2) {
                            const int i = t + q2 * WGT;
                            #pragma unroll
                            for (int h2 = 0; h2 < 2; ++h2) {
                                rk[q2][h2] = rv[q2][h2] = sycl::uint2{0u, 0u};
                                dk[q2][h2] = dv[q2][h2] = (sycl::half) 0.0f;
                            }
                            if (i >= NIT) continue;
                            const int c = 2 * (i / (HD / 8)), d8 = (i % (HD / 8)) * 8;
                            #pragma unroll
                            for (int h2 = 0; h2 < 2; ++h2) {
                                const int k = kt + c + h2;
                                if (k < klo || k > plast) continue;
                                const size_t off = ((size_t) kvh * kvlen + (ring ? k % ring : k)) * HD + d8;
                                if (kv4) {
                                    rk[q2][h2][0] = *(const uint32_t *) ((const uint8_t *) kc + off / 2);
                                    rv[q2][h2][0] = *(const uint32_t *) ((const uint8_t *) vc + off / 2);
                                } else {
                                    rk[q2][h2] = *(const sycl::uint2 *) (kc + off);
                                    rv[q2][h2] = *(const sycl::uint2 *) (vc + off);
                                }
                                dk[q2][h2] = ksc[off / 32];
                                dv[q2][h2] = vsc[off / 32];
                            }
                        }
                    };
                    auto vals8 = [=](sycl::uint2 w, sycl::half d, float * out) {
                        const float df = (float) d;
                        if (kv4) {
                            for (int e2 = 0; e2 < 4; ++e2) {
                                const uint32_t by = (w[0] >> (8 * e2)) & 0xFFu;
                                out[2 * e2] = (float) ((int) (by & 15) - 8) * df;
                                out[2 * e2 + 1] = (float) ((int) (by >> 4) - 8) * df;
                            }
                        } else {
                            for (int e2 = 0; e2 < 8; ++e2) out[e2] = (float) (int8_t) ((w[e2 / 4] >> (8 * (e2 % 4))) & 0xFFu) * df;
                        }
                    };
                    // K^T: (d / 2) * 2 FKT + 2 c + d % 2 -> keys c, c + 1 of a dim pair are 4 contiguous halves;
                    // V: (c / 2) * 2 HD + 2 d + c % 2 -> the key pair's 8 dims are 16 contiguous halves
                    auto commit = [&](int buf) {
                        sycl::half * kb = kvb + buf * TILE;
                        #pragma unroll
                        for (int q2 = 0; q2 < KI; ++q2) {
                            const int i = t + q2 * WGT;
                            if (i >= NIT) continue;
                            const int c = 2 * (i / (HD / 8)), d8 = (i % (HD / 8)) * 8;
                            float k0[8], k1[8], v0[8], v1[8];
                            vals8(rk[q2][0], dk[q2][0], k0);
                            vals8(rk[q2][1], dk[q2][1], k1);
                            vals8(rv[q2][0], dv[q2][0], v0);
                            vals8(rv[q2][1], dv[q2][1], v1);
                            #pragma unroll
                            for (int e2 = 0; e2 < 8; e2 += 2)
                                *(sycl::vec<sycl::half, 4> *) &kb[(d8 + e2) * FKT + 2 * c] =
                                    sycl::vec<sycl::half, 4>((sycl::half) k0[e2], (sycl::half) k0[e2 + 1], (sycl::half) k1[e2], (sycl::half) k1[e2 + 1]);
                            Half16 w;
                            #pragma unroll
                            for (int e2 = 0; e2 < 8; ++e2) {
                                w[2 * e2] = (sycl::half) v0[e2];
                                w[2 * e2 + 1] = (sycl::half) v1[e2];
                            }
                            *(Half16 *) &kb[HD * FKT + (c / 2) * 2 * HD + 2 * d8] = w;
                        }
                    };
                    if (kt0 <= plast && !(fskip & 1)) {
                        fetch(kt0);
                        commit(0);
                    }
                    sycl::group_barrier(grp);
                    int buf = 0;
                    for (int kt = kt0; kt <= plast; kt += FKT) {
                        const bool more = kt + FKT <= plast;
                        if (more && !(fskip & 1)) fetch(kt + FKT);  // in flight during this tile's work
                        auto pKT = pKVb + buf * TILE, pV = pKVb + buf * TILE + HD * FKT;
                        // fast tile: every row sees every key, no bias (wholly before the diagonal, past the bias range)
                        const bool fast = !swa && kt + FKT - 1 <= pfirst - extent && kt >= klo;
                        #pragma unroll
                        for (int mt = 0; mt < RPS; ++mt) {
                            float sv[FKT / 16][8];
                            #pragma unroll
                            for (int a = 0; a < FKT / 16; ++a) {
                                xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> sc;
                                xmx::joint_matrix_fill(sg, sc, 0.0f);
                                for (int kk = 0; kk < (fskip & 2 ? 0 : HD / 16); ++kk) {
                                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                                    xmx::joint_matrix_load(sg, mb, pKT + kk * 16 * FKT + a * 32, 2 * FKT);
                                    xmx::joint_matrix_mad(sg, sc, qa[mt][kk], mb, sc);
                                }
                                int r = 0;
                                xmx::joint_matrix_apply(sg, sc, [&](float & x) { sv[a][r++] = x; });
                            }
                            if (!fast && !(fskip & 4)) {
                                #pragma unroll
                                for (int a = 0; a < FKT / 16; ++a)
                                    #pragma unroll
                                    for (int r = 0; r < 8; ++r) {
                                        const int u = u0 + mt * 8 + r, p = pos0 + tq0 + u, k = kt + a * 16 + lane;
                                        float x = -INFINITY;
                                        if (u < nu && k >= klo && k <= p && (!swa || p - k < n_swa)) {
                                            x = sv[a][r];
                                            const int dist = p - k;
                                            if (dist < extent) {
                                                if (bt) x += (float) bt[((size_t) (tq0 + u) * nh + head) * extent + dist];
                                                else
                                                    for (int e = 0; e < n_rel; ++e) x += rb[e + n_rel * dist] * rf[((size_t) (tq0 + u) * nh + head) * n_rel + e];
                                            }
                                        }
                                        sv[a][r] = x;
                                    }
                            }
                            float al[8] = {1, 1, 1, 1, 1, 1, 1, 1};
                            #pragma unroll
                            for (int r = 0; r < (fskip & 4 ? 0 : 8); ++r) {
                                float mx = sv[0][r];
                                #pragma unroll
                                for (int a = 1; a < FKT / 16; ++a) mx = sycl::fmax(mx, sv[a][r]);
                                const float mn = sycl::fmax(m_r[mt][r], sycl::reduce_over_group(sg, mx, sycl::maximum<float>()));
                                float ps = 0.0f;
                                #pragma unroll
                                for (int a = 0; a < FKT / 16; ++a) {
                                    const float pv = (mn == -INFINITY || sv[a][r] == -INFINITY) ? 0.0f : sycl::native::exp(sv[a][r] - mn);
                                    ps += pv;
                                    myP[(mt * 8 + r) * FKT + a * 16 + lane] = (sycl::half) pv;
                                }
                                al[r] = (mn == -INFINITY) ? 1.0f : (m_r[mt][r] == -INFINITY ? 0.0f : sycl::native::exp(m_r[mt][r] - mn));
                                l_r[mt][r] = l_r[mt][r] * al[r] + sycl::reduce_over_group(sg, ps, sycl::plus<float>());
                                m_r[mt][r] = mn;
                            }
                            sycl::group_barrier(sg);
                            for (int nn = 0; nn < HD / 16; ++nn) {
                                int r = 0;
                                xmx::joint_matrix_apply(sg, o[mt][nn], [&](float & x) { x *= al[r++]; });
                                for (int kk = 0; kk < (fskip & 8 ? 0 : FKT); kk += 16) {
                                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                                    xmx::joint_matrix_load(sg, ma, pP + mt * 8 * FKT + kk, FKT);
                                    xmx::joint_matrix_load(sg, mb, pV + kk * HD + nn * 32, 2 * HD);
                                    xmx::joint_matrix_mad(sg, o[mt][nn], ma, mb, o[mt][nn]);
                                }
                            }
                            sycl::group_barrier(sg);  // P is rewritten by the next row tile
                        }
                        if (more && !(fskip & 1)) commit(buf ^ 1);
                        sycl::group_barrier(grp);  // the next tile is in place; this one is free for the tile after
                        buf ^= 1;
                    }
                    // finish: the sink joins the denominator, then the output gate; element-wise (a block can end past
                    // the chunk buffer)
                    #pragma unroll
                    for (int mt = 0; mt < RPS; ++mt) {
                        float inv[8];
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int u = u0 + mt * 8 + r;
                            inv[r] = (u < nu && m_r[mt][r] != -INFINITY)
                                         ? 1.0f / (l_r[mt][r] + sycl::exp(pr[(size_t) (tq0 + u) * PJ + 5504 + head] - m_r[mt][r]))
                                         : 0.0f;
                        }
                        for (int nn = 0; nn < HD / 16; ++nn) {
                            int r = 0;
                            xmx::joint_matrix_apply(sg, o[mt][nn], [&](float & x) {
                                const int u = u0 + mt * 8 + r, d = nn * 16 + lane;
                                if (u < nu)
                                    att[(size_t) (tq0 + u) * nh * HD + head * HD + d] =
                                        x * inv[r] * sigmoidf(pr[(size_t) (tq0 + u) * PJ + 5528 + head * HD + d]);
                                ++r;
                            });
                        }
                    }
                });
            }));
        } else
        if (use_xmx && rows % 8 == 0) {
        // XMX version: S = Q K^T and O += P V on the matrix units, softmax and bias on the vector units. The
        // queries (as A fragments) and the output accumulators stay in registers for the whole key loop; the
        // output is rescaled in place with joint_matrix_apply, so shared memory holds only the K/V tile and the
        // scores (about 29 KB, four work-groups per Xe-core).
        const int mt = rows / 8;  // 8-row tiles
        static const int skip_env = getenv("INK_ATT_SKIP") ? atoi(getenv("INK_ATT_SKIP")) : 0;  // developer aid: 1 staging, 2 QK, 4 softmax, 8 PV
        const int skip = skip_env;
        constexpr int PVT = MAXR / 8 * (HD / 16) / RPG;  // output tiles per sub-group (at most)
        P("b_attn", q_.submit([&](sycl::handler & cgh) {
            // Q staging, then [K^T | V] with aligned stores of packed XMX operands.
            using Half16 = sycl::vec<sycl::half, 16>;
            constexpr int kv_tile = 2 * HD * KT > MAXR * HD ? 2 * HD * KT : MAXR * HD;
            sycl::local_accessor<Half16, 1> sKV(kv_tile / 16, cgh);
            sycl::local_accessor<float, 1> sS(rows * KT, cgh);
            sycl::local_accessor<sycl::half, 1> sP(rows * KT, cgh);
            sycl::local_accessor<float, 1> sR(rows * 16, cgh);
            sycl::local_accessor<float, 1> sM(rows, cgh), sL(rows, cgh), sA(rows, cgh);
            // the relative-position bias rows this K tile needs: distances [dlo, dlo + QB + KT - 1)
            sycl::local_accessor<float, 1> sRB((QB + KT) * 16, cgh);
            cgh.parallel_for(sycl::nd_range<1>((size_t) nkv * nqb * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                namespace xi = sycl::ext::intel::experimental::matrix;
                const auto grp = it.get_group();
                const auto sg = it.get_sub_group();
                const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
                const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
                const int kvh = g / nqb, qb = g % nqb;
                const int tq0 = qb * QB, nu = sycl::min(QB, n - tq0);
                const int h0 = kvh * ratio;
                auto * kv = reinterpret_cast<sycl::half *>(sKV.template get_multi_ptr<sycl::access::decorated::no>().get());
                auto pKV = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(kv);
                auto pS = sS.template get_multi_ptr<sycl::access::decorated::no>();
                auto pP = sP.template get_multi_ptr<sycl::access::decorated::no>();
                const auto pKT = pKV, pV = pKV + HD * KT;
                // stage Q (scaled, f16), then this sub-group's Q tile into registers
                for (int i = t; i < rows * HD; i += WG) {
                    const int r = i / HD, d = i % HD, j = r / QB, u = r % QB;
                    kv[i] = (sycl::half) (u < nu ? qf[(size_t) (tq0 + u) * nh * HD + (h0 + j) * HD + d] * scale : 0.0f);
                }
                for (int i = t; i < rows * n_rel; i += WG) {
                    const int r = i / n_rel, k = i % n_rel, j = r / QB, u = r % QB;
                    sR[r * 16 + k] = u < nu ? rf[(size_t) (tq0 + u) * nh * n_rel + (h0 + j) * n_rel + k] : 0.0f;
                }
                for (int r = t; r < rows; r += WG) {
                    sM[r] = -INFINITY;
                    sL[r] = 0.0f;
                }
                sycl::group_barrier(grp);
                // score tiles (8 rows x 16 keys) owned by this sub-group: tl = sgid + i * RPG
                constexpr int QKT = (MAXR / 8 * (KT / 16) + RPG - 1) / RPG;
                xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> qa[QKT][HD / 16];
                for (int i = 0; i < QKT; ++i) {
                    const int tl = sgid + i * RPG;
                    if (tl < mt * (KT / 16))
                        for (int kk = 0; kk < HD / 16; ++kk) xmx::joint_matrix_load(sg, qa[i][kk], pKV + (tl / (KT / 16)) * 8 * HD + kk * 16, HD);
                }
                xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> acc[PVT];
                for (int i = 0; i < PVT; ++i) xmx::joint_matrix_fill(sg, acc[i], 0.0f);
                sycl::group_barrier(grp);
                const int pfirst = pos0 + tq0, plast = pos0 + tq0 + nu - 1;
                const int klo = swa ? sycl::max(0, pfirst - n_swa + 1) : 0;
                using Half8 = sycl::vec<sycl::half, 8>;
                auto tile8 = [=](const int8_t * cache, const sycl::half * scales, size_t o) {
                    float values[8];
                    kv_get<8>(cache, kv4, o, values);
                    const float d = (float) scales[o / 32];
                    Half8 out;
                    for (int e = 0; e < 8; ++e) out[e] = (sycl::half) (values[e] * d);
                    return out;
                };
                // packed window: tiles aligned to KT from kbase (the extra keys before klo are masked like any other)
                const sycl::half * gK = kp ? kp + (size_t) kvh * HD * kstride : nullptr, * gV = vp ? vp + (size_t) kvh * HD * kstride : nullptr;
                for (int kt = kp ? kbase + (klo - kbase) / KT * KT : klo; kt <= plast; kt += KT) {
                    // packed window: the tile is a straight copy (K: HD / 2 rows of 2 KT halves; V: KT x HD contiguous)
                    if (kp && !(skip & 1)) {
                        for (int i = t; i < HD / 2 * (2 * KT / 8); i += WG) {
                            const int row = i / (2 * KT / 8), c8 = i % (2 * KT / 8) * 8;
                            *(Half8 *) &kv[row * 2 * KT + c8] = *(const Half8 *) (gK + (size_t) row * 2 * kstride + (size_t) (kt - kbase) * 2 + c8);
                        }
                        const Half8 * vsrc = (const Half8 *) (gV + (size_t) (kt - kbase) * HD);
                        for (int i = t; i < KT * HD / 8; i += WG) *(Half8 *) &kv[HD * KT + 8 * i] = vsrc[i];
                    }
                    // Pack adjacent K-operand elements for XMX as we stage them, instead of repacking at each load.
                    if (!(skip & 1) && !kp)
                    for (int i = t; i < KT * HD / 8; i += WG) {
                        const int j = i % KT, d8 = (i / KT) * 8;
                        const int k = kt + j;
                        Half8 values(0.0f);
                        if (k <= plast) {
                            const size_t o = ((size_t) kvh * kvlen + (ring ? k % ring : k)) * HD + d8;
                            values = tile8(kc, ksc, o);
                        }
                        for (int e = 0; e < 8; e += 2)
                            *(sycl::vec<sycl::half, 2> *) &kv[(d8 + e) * KT + 2 * j] =
                                sycl::vec<sycl::half, 2>(values[e], values[e + 1]);
                    }
                    // V is packed in consecutive key pairs; each thread stores eight interleaved dimensions.
                    if (!(skip & 1) && !kp)
                    for (int i = t; i < KT * HD / 16; i += WG) {
                        const int j = 2 * (i / (HD / 8)), d8 = (i % (HD / 8)) * 8;
                        Half8 v0(0.0f), v1(0.0f);
                        const size_t base = (size_t) kvh * kvlen * HD + d8;
                        const int k = kt + j;
                        if (k <= plast) v0 = tile8(vc, vsc, base + (size_t) (ring ? k % ring : k) * HD);
                        if (k + 1 <= plast) v1 = tile8(vc, vsc, base + (size_t) (ring ? (k + 1) % ring : k + 1) * HD);
                        Half16 packed;
                        for (int e = 0; e < 8; ++e) {
                            packed[2 * e] = v0[e];
                            packed[2 * e + 1] = v1[e];
                        }
                        sKV[(HD * KT + j * HD + 2 * d8) / 16] = packed;
                    }
                    // bias rows for this tile's distances, coalesced into local memory once (the softmax step read
                    // them from global memory per (row, key): profiled as the kernel's main stall)
                    const int dlo = sycl::max(0, pfirst - (kt + KT - 1));
                    const bool bias = dlo < extent;
                    const bool unmasked = !swa && !bias && nu == QB && kt + KT - 1 <= pfirst;
                    if (bias && !bt)
                        for (int i = t; i < (QB + KT) * 16; i += WG) {
                            const int dist = dlo + i / 16, e = i % 16;
                            sRB[i] = dist < extent && e < n_rel ? rb[e + n_rel * dist] : 0.0f;
                        }
                    sycl::group_barrier(grp);
                    for (int i = 0; i < QKT; ++i) {  // S tile (qm, qn): 8 rows x 16 keys
                        const int tl = sgid + i * RPG;
                        if (tl >= mt * (KT / 16) || (skip & 2)) break;
                        const int qm = tl / (KT / 16), qn = tl % (KT / 16);
                        xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> sc;
                        xmx::joint_matrix_fill(sg, sc, 0.0f);
                        for (int kk = 0; kk < HD / 16; ++kk) {
                            xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                            xmx::joint_matrix_load(sg, mb, pKT + kk * 16 * KT + qn * 32, 2 * KT);
                            xmx::joint_matrix_mad(sg, sc, qa[i][kk], mb, sc);
                        }
                        xmx::joint_matrix_store(sg, sc, pS + qm * 8 * KT + qn * 16, KT, xmx::layout::row_major);
                    }
                    sycl::group_barrier(grp);
                    // per row (a sub-group, two keys per lane): bias, mask, online softmax
                    for (int r = sgid; r < rows && !(skip & 4); r += RPG) {
                        const int u = r % QB, p = pos0 + tq0 + u;
                        constexpr int KPL = KT / SG;  // keys per lane
                        float sv[KPL];
                        #pragma unroll
                        for (int e2 = 0; e2 < KPL; ++e2) {
                            const int j = KPL * lane + e2, k = kt + j;
                            float sx = -INFINITY;
                            if (unmasked) sx = sS[r * KT + j];
                            else if (u < nu && k <= p && (!swa || p - k < n_swa)) {
                                sx = sS[r * KT + j];
                                const int dist = p - k;
                                if (dist < extent) {
                                    if (bt) sx += (float) bt[((size_t) (tq0 + u) * nh + h0 + r / QB) * extent + dist];
                                    else
                                        for (int e = 0; e < n_rel; ++e) sx += sRB[(dist - dlo) * 16 + e] * sR[r * 16 + e];
                                }
                            }
                            sv[e2] = sx;
                        }
                        float lmx = sv[0];
                        #pragma unroll
                        for (int e2 = 1; e2 < KPL; ++e2) lmx = sycl::fmax(lmx, sv[e2]);
                        const float mx = sycl::reduce_over_group(sg, lmx, sycl::maximum<float>());
                        const float mo = sM[r];
                        const float mn = sycl::fmax(mo, mx);
                        float pv[KPL], al = 1.0f, ps = 0.0f;
                        #pragma unroll
                        for (int e2 = 0; e2 < KPL; ++e2) pv[e2] = 0.0f;
                        if (mn != -INFINITY) {
                            #pragma unroll
                            for (int e2 = 0; e2 < KPL; ++e2) pv[e2] = sv[e2] == -INFINITY ? 0.0f : sycl::exp(sv[e2] - mn);
                            al = mo == -INFINITY ? 0.0f : sycl::exp(mo - mn);
                        }
                        #pragma unroll
                        for (int e2 = 0; e2 < KPL; ++e2) ps += pv[e2];
                        const float rs = sycl::reduce_over_group(sg, ps, sycl::plus<float>());
                        #pragma unroll
                        for (int e2 = 0; e2 < KPL; ++e2) sP[r * KT + KPL * lane + e2] = (sycl::half) pv[e2];
                        if (lane == 0) {
                            sL[r] = sL[r] * al + rs;
                            sM[r] = mn;
                            sA[r] = al;
                        }
                    }
                    sycl::group_barrier(grp);
                    // O = O * alpha + P V, in registers: tiles tl = sgid + i * RPG of (rows / 8) x (HD / 16)
                    for (int i = 0; i < PVT; ++i) {
                        const int tl = sgid + i * RPG;
                        if (tl >= mt * (HD / 16) || (skip & 8)) break;
                        const int m = tl / (HD / 16), nn = tl % (HD / 16);
                        xi::joint_matrix_apply(sg, acc[i], [&](float & x, size_t row, size_t) { x *= sA[m * 8 + (int) row]; });
                        for (int kk = 0; kk < KT; kk += 16) {
                            xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                            xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb;
                            xmx::joint_matrix_load(sg, ma, pP + m * 8 * KT + kk, KT);
                            xmx::joint_matrix_load(sg, mb, pV + kk * HD + nn * 32, 2 * HD);
                            xmx::joint_matrix_mad(sg, acc[i], ma, mb, acc[i]);
                        }
                    }
                    sycl::group_barrier(grp);
                }
                // finish: the sink joins the denominator, then the output gate, straight from the accumulators
                for (int r = t; r < rows; r += WG) {
                    const int j = r / QB, u = r % QB;
                    const float m = sM[r];
                    float den = INFINITY;
                    if (u < nu && m != -INFINITY) den = sL[r] + sycl::exp(pr[(size_t) (tq0 + u) * PJ + 5504 + h0 + j] - m);
                    sA[r] = 1.0f / den;
                }
                sycl::group_barrier(grp);
                for (int i = 0; i < PVT; ++i) {
                    const int tl = sgid + i * RPG;
                    if (tl >= mt * (HD / 16)) break;
                    const int m = tl / (HD / 16), nn = tl % (HD / 16);
                    const int j = (m * 8) / QB, u0 = (m * 8) % QB, head = h0 + j;
                    xi::joint_matrix_apply(sg, acc[i], [&](float & x, size_t row, size_t col) {
                        const int u = u0 + (int) row, d = nn * 16 + (int) col;
                        x = u < nu ? x * sA[m * 8 + (int) row] * sigmoidf(pr[(size_t) (tq0 + u) * PJ + 5528 + head * HD + d]) : 0.0f;
                    });
                    // rows past the chunk's last token land in unused rows of the TB-token buffer
                    auto dst = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        att + (size_t) (tq0 + u0) * nh * HD + head * HD + nn * 16);
                    xmx::joint_matrix_store(sg, acc[i], dst, (size_t) nh * HD, xmx::layout::row_major);
                }
            });
        }));
        } else
#endif
        P("b_attn", q_.submit([&](sycl::handler & cgh) {
            constexpr int KT = 32;  // this kernel's softmax takes two keys a lane
            sycl::local_accessor<float, 1> sQ(MAXR * HD, cgh);
            sycl::local_accessor<float, 1> sR(MAXR * 16, cgh);
            sycl::local_accessor<float, 1> sK(KT * HD, cgh);
            sycl::local_accessor<float, 1> sV(KT * HD, cgh);
            sycl::local_accessor<float, 1> sS(MAXR * KT, cgh);
            sycl::local_accessor<float, 1> sM(MAXR, cgh), sL(MAXR, cgh), sA(MAXR, cgh);
            cgh.parallel_for(sycl::nd_range<1>((size_t) nkv * nqb * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const auto grp = it.get_group();
                const auto sg = it.get_sub_group();
                const int g = (int) it.get_group(0), t = (int) it.get_local_id(0);
                const int sgid = (int) sg.get_group_id()[0], lane = (int) sg.get_local_id()[0];
                const int kvh = g / nqb, qb = g % nqb;
                const int tq0 = qb * QB, nu = sycl::min(QB, n - tq0);
                const int h0 = kvh * ratio;
                // stage the queries: row r = head j * QB + token u
                for (int i = t; i < rows * HD; i += WG) {
                    const int r = i / HD, d = i % HD, j = r / QB, u = r % QB;
                    sQ[i] = u < nu ? qf[(size_t) (tq0 + u) * nh * HD + (h0 + j) * HD + d] * scale : 0.0f;
                }
                for (int i = t; i < rows * n_rel; i += WG) {
                    const int r = i / n_rel, k = i % n_rel, j = r / QB, u = r % QB;
                    sR[r * 16 + k] = u < nu ? rf[(size_t) (tq0 + u) * nh * n_rel + (h0 + j) * n_rel + k] : 0.0f;
                }
                for (int r = t; r < rows; r += WG) {
                    sM[r] = -INFINITY;
                    sL[r] = 0.0f;
                }
                const int pfirst = pos0 + tq0, plast = pos0 + tq0 + nu - 1;
                const int klo = swa ? sycl::max(0, pfirst - n_swa + 1) : 0;
                const int d = t % HD, rg = t / HD;  // PV: this thread's dim and row parity
                float acc[MAXR / 2];
                for (int i = 0; i < MAXR / 2; ++i) acc[i] = 0.0f;
                sycl::group_barrier(grp);
                for (int kt = klo; kt <= plast; kt += KT) {
                    // K and V tiles to local memory as float
                    for (int i = t; i < KT * HD / 8; i += WG) {
                        const int j = i / (HD / 8), d8 = (i % (HD / 8)) * 8;
                        const int k = kt + j;
                        if (k <= plast) {
                            const int idx = ring ? k % ring : k;
                            const size_t o = ((size_t) kvh * kvlen + idx) * HD + d8;
                            float kv[8], vv[8];
                            kv_get<8>(kc, kv4, o, kv);
                            kv_get<8>(vc, kv4, o, vv);
                            const float kd = (float) ksc[o / 32], vd = (float) vsc[o / 32];
                            for (int e = 0; e < 8; ++e) {
                                sK[j * HD + d8 + e] = kv[e] * kd;
                                sV[j * HD + d8 + e] = vv[e] * vd;
                            }
                        } else {
                            for (int e = 0; e < 8; ++e) {
                                sK[j * HD + d8 + e] = 0.0f;
                                sV[j * HD + d8 + e] = 0.0f;
                            }
                        }
                    }
                    sycl::group_barrier(grp);
                    // scores with the relative bias and the causal / sliding-window mask
                    for (int i = t; i < rows * KT; i += WG) {
                        const int r = i / KT, j = i % KT, u = r % QB;
                        const int k = kt + j, p = pos0 + tq0 + u;
                        float s = -INFINITY;
                        if (u < nu && k <= p && (!swa || p - k < n_swa)) {
                            s = 0.0f;
                            for (int e = 0; e < HD; ++e) s += sQ[r * HD + e] * sK[j * HD + e];
                            const int dist = p - k;
                            if (dist < extent)
                                for (int e = 0; e < n_rel; ++e) s += rb[e + n_rel * dist] * sR[r * 16 + e];
                        }
                        sS[r * KT + j] = s;
                    }
                    sycl::group_barrier(grp);
                    // online softmax per row: a sub-group per row, two keys per lane
                    for (int r = sgid; r < rows; r += RPG) {
                        const float s0 = sS[r * KT + 2 * lane], s1 = sS[r * KT + 2 * lane + 1];
                        const float mx = sycl::reduce_over_group(sg, sycl::fmax(s0, s1), sycl::maximum<float>());
                        const float mo = sM[r];
                        const float mn = sycl::fmax(mo, mx);
                        float p0 = 0.0f, p1 = 0.0f, al = 1.0f;
                        if (mn != -INFINITY) {
                            p0 = s0 == -INFINITY ? 0.0f : sycl::exp(s0 - mn);
                            p1 = s1 == -INFINITY ? 0.0f : sycl::exp(s1 - mn);
                            al = mo == -INFINITY ? 0.0f : sycl::exp(mo - mn);
                        }
                        const float rs = sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>());
                        sS[r * KT + 2 * lane] = p0;
                        sS[r * KT + 2 * lane + 1] = p1;
                        if (lane == 0) {
                            sL[r] = sL[r] * al + rs;
                            sM[r] = mn;
                            sA[r] = al;
                        }
                    }
                    sycl::group_barrier(grp);
                    // acc[r] = acc[r] * alpha + P[r] . V
                    for (int i = 0; 2 * i + rg < rows; ++i) {
                        const int r = 2 * i + rg;
                        float a = acc[i] * sA[r];
                        for (int j = 0; j < KT; ++j) a += sS[r * KT + j] * sV[j * HD + d];
                        acc[i] = a;
                    }
                    sycl::group_barrier(grp);
                }
                // finish: the sink joins the denominator, then the output gate
                for (int i = 0; 2 * i + rg < rows; ++i) {
                    const int r = 2 * i + rg, j = r / QB, u = r % QB;
                    if (u >= nu) continue;
                    const int tok = tq0 + u, head = h0 + j;
                    const float * ptok = pr + (size_t) tok * PJ;
                    const float m = sM[r], sk = ptok[5504 + head];
                    const float o = m == -INFINITY ? 0.0f : acc[i] / (sL[r] + sycl::exp(sk - m));
                    att[(size_t) tok * nh * HD + head * HD + d] = o * sigmoidf(ptok[5528 + head * HD + d]);
                }
            });
        }));
    }

    // output projection, its convolution across time, residual
    run_bmm("b_wo", {bjob(L.wo, batt_, (size_t) nh * HD, bo_, D)}, n);
    if (link_) xchg("bx_wo", bo_, (size_t) n * D);
    P("b_conv", k_bconv_res(q_, bo_, L.post_conv.f32(), hist_[v.slot] + (size_t) 2 * kvw * 3, bxa_, bxb_, v.push >= 0, n));
    bhist("b_conv", bo_, D, v.slot, 2 * kvw, D, n);

    // FFN input
    {
        BMix a;
        for (size_t s = 0; s < v.blocks.size(); ++s) a.st[s] = store(v.blocks[s]);
        a.ns = (int) v.blocks.size();
        if (v.push >= 0) a.st[a.ns++] = store(v.push);
        a.cur = bxb_;
        a.qw = L.ffn_res_query.f32();
        a.nq = 1;
        a.eps = h.eps;
        if (loop) {
            a.out[0] = bfraw_;
            a.outn[0] = bfn_;
        } else {
            a.out[0] = bf_;
            a.normw[0] = L.ffn_norm.f32();
        }
        P("b_mix", k_bmix(q_, a, n));
        if (loop) {
            // the FFN controller's message (query 3), mixed now (the pool's FFN phase, see the constructor)
            BMix b;
            for (size_t s = 0; s < v.bank.size(); ++s) b.st[s] = store(v.bank[s]);
            b.ns = (int) v.bank.size();
            b.qw = lw->msg_query.f32() + (size_t) 3 * D;
            b.nq = 1;
            b.out[0] = bfmsg_;
            b.outn[0] = bfmsgn_;
            P("b_mix", k_bmix(q_, b, n));
            run_bmm("b_ctl", {bjob(lw->down[3], bfn_, D, bg_ + (size_t) 3 * TB_ * 64, 64, bfmsgn_, D)}, n);
            run_bmm("b_ctl", {bjob(lw->gain[3], bg_ + (size_t) 3 * TB_ * 64, 64, bfgain_, D),
                              bjob(lw->forget[3], bg_ + (size_t) 3 * TB_ * 64, 64, bfforget_, D)}, n);
            BCtl c;
            c.n = 1;
            c.cur[0] = bfraw_;
            c.msg[0] = bfmsg_;
            c.gain[0] = bfgain_;
            c.forget[0] = bfforget_;
            c.out[0] = bfctl_;
            P("b_ctlk", k_bctl(q_, c, n));
            BNorm nm;
            nm.n = 1;
            nm.eps = h.eps;
            nm.x[0] = bfctl_;
            nm.w[0] = L.ffn_norm.f32();
            nm.y[0] = bf_;
            P("b_norm", k_bnorm(q_, nm, n));
        }
    }

    // visit-major prompt (prefill): the driver runs the experts of several chunks at once (bexperts)
    if (bv_pre_) return;
    bexperts(v, n);
}

// The FFN half of a prompt visit from the FFN input bf_: router, grouping, experts, then (unless bv_noconv_) the post
// convolution and the residual into bxa_. Reads and writes the member buffers, so the visit-major driver can point
// them at its combined (several-chunk) buffers.
void FastEngine::bexperts(const Visit & v, int n) {
    const Hparams & h = hp_;
    const LayerW & L = m_.layers[v.ip];
    const int nkv = h.n_head_kv, kvw = nkv * HD;
    // router per token, then group the (token, expert) pairs by expert into tiles of at most B tokens
    run_bmm("b_router", {bjob(L.gate_inp, bf_, D, blogits_, 256)}, n);
#ifdef INK_NO_XMX
    const bool gx_on = false;
#else
    const bool gx_on = use_xmx;
#endif
    {
        const float * lg = blogits_, * pb = L.probs_b.ok() ? L.probs_b.f32() : nullptr;
        const int ne = h.n_expert, nu = h.n_used;
        const float ws = h.w_scale;
        int32_t * ids = bids_;
        float * wts = bwts_;
        P("b_router", q_.parallel_for(sycl::nd_range<1>((size_t) n * 256, 256), [=](sycl::nd_item<1> it) {
            const auto grp = it.get_group();
            const int tok = (int) it.get_group(0), e = (int) it.get_local_id(0);
            const float p = e < ne ? sigmoidf(lg[(size_t) tok * 256 + e]) : 0.0f;
            float sel = e < ne ? p + (pb ? pb[e] : 0.0f) : -INFINITY;
            int rank = -1;
            float sum = 0.0f;
            for (int k = 0; k < nu; ++k) {
                const float m = sycl::reduce_over_group(grp, sel, sycl::maximum<float>());
                const int idx = sycl::reduce_over_group(grp, sel == m ? e : 1 << 30, sycl::minimum<int>());
                if (e == idx) {
                    rank = k;
                    sel = -INFINITY;
                }
                sum += sycl::reduce_over_group(grp, e == idx ? p : 0.0f, sycl::plus<float>());
            }
            if (rank >= 0) {
                ids[tok * nu + rank] = e;
                wts[tok * nu + rank] = p / (sum + 1e-20f) * ws;
            }
        }));
        int32_t * pairs = bpairs_, * tiles = btiles_;
        const int tsz = gx_on ? GT : B;
        if (!ex_offd_) ex_offd_ = sycl::malloc_device<int32_t>(257, q_);
        int32_t * offs = ex_offd_;
        const int np = n * nu;
        // stable grouping by expert, in parallel: a work-group per expert counts its pairs, one task turns the
        // counts into offsets and tiles, then a work-group per expert writes its pairs in pair order
        P("b_group", q_.parallel_for(sycl::nd_range<1>((size_t) ne * 256, 256), [=](sycl::nd_item<1> it) {
            const int e = (int) it.get_group(0), l = (int) it.get_local_id(0);
            int c = 0;
            for (int i = l; i < np; i += 256) c += ids[i] == e;
            c = sycl::reduce_over_group(it.get_group(), c, sycl::plus<int>());
            if (l == 0) offs[e + 1] = c;
        }));
        P("b_group", q_.single_task([=]() {
            offs[0] = 0;
            for (int e = 0; e < ne; ++e) offs[e + 1] += offs[e];
            int nt = 0;  // tiles: (expert, first pair, count)
            for (int e = 0; e < ne; ++e)
                for (int s = offs[e]; s < offs[e + 1]; s += tsz) {
                    tiles[1 + 3 * nt + 0] = e;
                    tiles[1 + 3 * nt + 1] = s;
                    tiles[1 + 3 * nt + 2] = sycl::min(tsz, offs[e + 1] - s);
                    ++nt;
                }
            tiles[0] = nt;
        }));
        P("b_group", q_.parallel_for(sycl::nd_range<1>((size_t) ne * 256, 256), [=](sycl::nd_item<1> it) {
            const int e = (int) it.get_group(0), l = (int) it.get_local_id(0);
            int base = offs[e];
            for (int i0 = 0; i0 < np; i0 += 256) {
                const int i = i0 + l;
                const int f = i < np && ids[i] == e;
                const int pos = sycl::exclusive_scan_over_group(it.get_group(), f, sycl::plus<int>());
                if (f) pairs[base + pos] = i;  // pair index = token * nu + k
                base += sycl::reduce_over_group(it.get_group(), f, sycl::plus<int>());
            }
        }));
    }
    const int max_tiles = n * h.n_used / (gx_on ? GT : B) + h.n_expert;
#ifdef INK_MKL
    if (use_xmx && dqe_ && n >= 64) {
        // offloaded experts are read by the unpack kernels straight from pinned system RAM, each expert once a
        // visit-major group: no staging (both tensors staged went to the same pool offset, so the down copy
        // overwrote gate-up), and the hot-expert cache keeps its VRAM
        expert_lib(L.gate_up, L.gate_up_s.ok() ? L.gate_up_s.f32() : nullptr, L.down, L.down_s.ok() ? L.down_s.f32() : nullptr, n, bf_, bo_);
        if (link_) xchg("bx_down", bo_, (size_t) n * D);
        if (!bv_noconv_) P("b_conv", k_bconv_res(q_, bo_, L.ffn_post_conv.f32(), hist_[v.slot] + (size_t) (2 * kvw + D) * 3, bxb_, bxa_, false, n));
        if (!bv_noconv_) bhist("b_conv", bo_, D, v.slot, 2 * kvw + D, D, n);
        return;
    }
#endif
#ifndef INK_NO_XMX
    static const int gx_dbg = getenv("INK_EXP_SKIP") ? atoi(getenv("INK_EXP_SKIP")) : 0;  // 1: skip decode, 2: skip XMX  // A/B switch for the transposed expert kernel
    if (gx_on) {
        // gate-up on XMX into a scratch [pair][2 n_ff], then SITU; down on XMX weighted per pair; per-token sum.
        // Offloaded: each tensor streamed to VRAM by the copy engine first, in expert ranges when it is larger than the
        // staging pool (the hot-expert cache's memory, smaller when a drafter takes VRAM), each range on its own tiles
        const int nff = h.n_ff, nu = h.n_used;
        auto ranges = [&](const W & src, auto && run) {
            const int parts = stage_parts(src, v.ip);
            if (parts <= 1) {
                run(stage(src, v.ip), (const int32_t *) btiles_);
                return;
            }
            for (int k = 0; k < parts; ++k) {
                const int e0 = h.n_expert * k / parts, e1 = h.n_expert * (k + 1) / parts;
                const int32_t * t = btiles_;
                int32_t * t2 = btiles2_;
                P("b_tiles", q_.single_task([=]() {  // the tiles of experts e0..e1-1 (tiles are in expert order)
                    int m = 0;
                    for (int i = 0; i < t[0]; ++i) {
                        const int e = t[1 + 3 * i];
                        if (e < e0 || e >= e1) continue;
                        t2[1 + 3 * m] = e;
                        t2[2 + 3 * m] = t[2 + 3 * i];
                        t2[3 + 3 * m] = t[3 + 3 * i];
                        ++m;
                    }
                    t2[0] = m;
                }));
                run(stage_range(src, e0, e1), (const int32_t *) btiles2_);
            }
        };
        if ((int) L.gate_up.ne[1] != 2 * nff || nff % (GR / 2)) throw std::runtime_error("prefill: gate-up shape does not fit the fused kernel");
        GxOut og;
        og.act = bact_;
        og.nff = nff;
        og.beta = h.situ_beta;
        og.lb = h.situ_lb;
        ranges(L.gate_up, [&](const W & wg, const int32_t * tl) {
            dispatch_type(wg.ktype, [&](auto tag) {
                P("b_gate_up", k_gxmm<decltype(tag)::value, GX_SITU, float>(q_, wref(wg), (int) wg.ne[0], (int) wg.ne[1], bf_, D, nu, bpairs_, tl,
                                                                            max_tiles, L.gate_up_s.ok() ? L.gate_up_s.f32() : nullptr, nullptr, og, gx_dbg));
            });
        });
        GxOut od;
        od.y = bo_;
        od.ys = D;
        od.tdiv = nu;
        P("b_down", q_.memset(bo_, 0, (size_t) n * D * sizeof(float)));
        ranges(L.down, [&](const W & wd, const int32_t * tl) {
            dispatch_type(wd.ktype, [&](auto tag) {
                P("b_down", k_gxmm<decltype(tag)::value, GX_ADD, sycl::half>(q_, wref(wd), (int) wd.ne[0], D, bact_, nff, 1, bpairs_, tl, max_tiles,
                                                                             L.down_s.ok() ? L.down_s.f32() : nullptr, bwts_, od, gx_dbg));
            });
        });
        if (link_) xchg("bx_down", bo_, (size_t) n * D);
        if (!bv_noconv_) P("b_conv", k_bconv_res(q_, bo_, L.ffn_post_conv.f32(), hist_[v.slot] + (size_t) (2 * kvw + D) * 3, bxb_, bxa_, false, n));
        if (!bv_noconv_) bhist("b_conv", bo_, D, v.slot, 2 * kvw + D, D, n);
        return;
    }
#endif

    // experts: gate-up with SITU for every pair, grouped by expert
    {
        const W w = stage(L.gate_up, v.ip);
        const WRef wr = wref(w);
        const int cols = (int) w.ne[0], rows_e = (int) w.ne[1], nff = h.n_ff, nu = h.n_used;
        const float * f = bf_, * gs = L.gate_up_s.ok() ? L.gate_up_s.f32() : nullptr;
        const int32_t * pairs = bpairs_, * tiles = btiles_;
        sycl::half * act = bact_;
        const float beta = h.situ_beta, lb = h.situ_lb;
        dispatch_type(w.ktype, [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            const size_t nsg = (size_t) max_tiles * nff;
            P("b_gate_up", q_.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const auto sg = it.get_sub_group();
                const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
                if (gid >= nsg) return;
                const int tile = (int) (gid / nff), i = (int) (gid % nff), lane = (int) sg.get_local_id()[0];
                if (tile >= tiles[0]) return;
                const int e = tiles[1 + 3 * tile], first = tiles[2 + 3 * tile], nb = tiles[3 + 3 * tile];
                const float * xr[B];
                int pr[B];
                for (int k = 0; k < B; ++k) {
                    pr[k] = pairs[first + sycl::min(k, nb - 1)];
                    xr[k] = f + (size_t) (pr[k] / nu) * D;
                }
                const size_t r0 = (size_t) e * rows_e;
                const RowRef rg = row_of(wr, r0 + i), ru = row_of(wr, r0 + nff + i);
                const q::Tabs tb;
                constexpr int V = step_vals<T>();
                float ag[B], au[B];
                for (int k = 0; k < B; ++k) ag[k] = au[k] = 0.0f;
                for (int s = lane; s < cols / V; s += SG) {
                    step_decode<T>(rg, s, [&](int c, float v) { for (int k = 0; k < B; ++k) ag[k] += v * xr[k][c]; }, tb);
                    step_decode<T>(ru, s, [&](int c, float v) { for (int k = 0; k < B; ++k) au[k] += v * xr[k][c]; }, tb);
                }
                const float sc = gs ? gs[e] : 1.0f;
                for (int k = 0; k < B; ++k) {
                    const float gg = sycl::reduce_over_group(sg, ag[k], sycl::plus<float>()) * sc;
                    const float uu = sycl::reduce_over_group(sg, au[k], sycl::plus<float>()) * sc;
                    if (lane == k && k < nb) {
                        const float a = beta * sycl::tanh(gg / beta) * sigmoidf(gg);
                        act[(size_t) pr[k] * nff + i] = (sycl::half) (a * (lb > 0.0f ? lb * sycl::tanh(uu / lb) : uu));
                    }
                }
            }));
        });
    }

    // experts: down for every pair (weighted), then the per-token sum
    {
        const W w = stage(L.down, v.ip);
        const WRef wr = wref(w);
        const int cols = (int) w.ne[0], nu = h.n_used;
        const sycl::half * act = bact_;
        const float * ds = L.down_s.ok() ? L.down_s.f32() : nullptr, * wts = bwts_;
        const int32_t * pairs = bpairs_, * tiles = btiles_;
        float * by = bo_;
        P("b_down", q_.memset(bo_, 0, (size_t) n * D * sizeof(float)));
        dispatch_type(w.ktype, [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            const size_t nsg = (size_t) max_tiles * D;
            P("b_down", q_.parallel_for(sycl::nd_range<1>((nsg + RPG - 1) / RPG * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const auto sg = it.get_sub_group();
                const size_t gid = it.get_group(0) * RPG + sg.get_group_id()[0];
                if (gid >= nsg) return;
                const int tile = (int) (gid / D), i = (int) (gid % D), lane = (int) sg.get_local_id()[0];
                if (tile >= tiles[0]) return;
                const int e = tiles[1 + 3 * tile], first = tiles[2 + 3 * tile], nb = tiles[3 + 3 * tile];
                const sycl::half * xr[B];
                int pr[B];
                for (int k = 0; k < B; ++k) {
                    pr[k] = pairs[first + sycl::min(k, nb - 1)];
                    xr[k] = act + (size_t) pr[k] * cols;
                }
                const RowRef rr = row_of(wr, (size_t) e * D + i);
                const q::Tabs tb;
                constexpr int V = step_vals<T>();
                float a[B];
                for (int k = 0; k < B; ++k) a[k] = 0.0f;
                for (int s = lane; s < cols / V; s += SG)
                    step_decode<T>(rr, s, [&](int c, float v) { for (int k = 0; k < B; ++k) a[k] += v * (float) xr[k][c]; }, tb);
                const float sc = ds ? ds[e] : 1.0f;
                for (int k = 0; k < B; ++k) {
                    const float y = sycl::reduce_over_group(sg, a[k], sycl::plus<float>());
                    if (lane == k && k < nb)
                        sycl::atomic_ref<float, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space>(
                            by[(size_t) (pr[k] / nu) * D + i]).fetch_add(y * wts[pr[k]] * sc);
                }
            }));
        });
    }
    if (link_) xchg("bx_down", bo_, (size_t) n * D);
    if (!bv_noconv_) P("b_conv", k_bconv_res(q_, bo_, L.ffn_post_conv.f32(), hist_[v.slot] + (size_t) (2 * kvw + D) * 3, bxb_, bxa_, false, n));
    if (!bv_noconv_) bhist("b_conv", bo_, D, v.slot, 2 * kvw + D, D, n);
}

// Prompt path, offloaded layer: copy the whole expert tensor into VRAM with the copy engine (14 GB/s on a
// B580 against ~8.6 GB/s for kernels reading pinned RAM directly), into the hot-expert cache's memory, which
// is refilled after the prompt. Falls back to reading RAM when the tensor does not fit.
W FastEngine::stage(const W & w, int ip) {
    if (ip >= (int) m_.offloaded.size() || !m_.offloaded[ip] || !stage_pool_) return w;
    const size_t rows = (size_t) w.ne[1] * w.ne[2];
    const size_t b0 = rows * w.row_bytes, b1 = w.aux ? rows * w.aux_row_bytes : 0, b2 = w.aux2 ? rows * w.aux2_row_bytes : 0;
    if (b0 + b1 + b2 > stage_bytes_) return w;
    W s = w;
    uint8_t * d = stage_pool_;
    P("b_stage", q_.memcpy(d, w.p, b0));
    s.p = d;
    if (b1) {
        P("b_stage", q_.memcpy(d + b0, w.aux, b1));
        s.aux = d + b0;
    }
    if (b2) {
        P("b_stage", q_.memcpy(d + b0 + b1, w.aux2, b2));
        s.aux2 = d + b0 + b1;
    }
    staged_ = true;
    return s;
}

// how many expert ranges an offloaded tensor needs to fit the staging pool (1: whole, or not staged at all)
int FastEngine::stage_parts(const W & w, int ip) const {
    if (ip >= (int) m_.offloaded.size() || !m_.offloaded[ip] || !stage_pool_) return 1;
    const size_t per = (size_t) w.ne[1] * (w.row_bytes + (w.aux ? w.aux_row_bytes : 0) + (w.aux2 ? w.aux2_row_bytes : 0));
    const size_t ne = (size_t) w.ne[2];
    if (per * ne <= stage_bytes_) return 1;
    const size_t fit = stage_bytes_ / per;
    if (fit < 8) return 1;  // too small to be worth it: read RAM directly
    return (int) ((ne + fit - 1) / fit);
}

// experts e0..e1-1 of an offloaded tensor into the staging pool; the returned W indexes experts as the original does
W FastEngine::stage_range(const W & w, int e0, int e1) {
    const size_t r = (size_t) w.ne[1], m = (size_t) (e1 - e0);
    const size_t b0 = m * r * w.row_bytes, b1 = w.aux ? m * r * w.aux_row_bytes : 0, b2 = w.aux2 ? m * r * w.aux2_row_bytes : 0;
    if (b0 + b1 + b2 > stage_bytes_) throw std::runtime_error("prefill: expert range does not fit the staging pool");
    W s = w;
    uint8_t * d = stage_pool_;
    P("b_stage", q_.memcpy(d, w.p + e0 * r * w.row_bytes, b0));
    s.p = d - e0 * r * w.row_bytes;
    if (b1) {
        P("b_stage", q_.memcpy(d + b0, w.aux + e0 * r * w.aux_row_bytes, b1));
        s.aux = d + b0 - e0 * r * w.aux_row_bytes;
    }
    if (b2) {
        P("b_stage", q_.memcpy(d + b0 + b1, w.aux2 + e0 * r * w.aux2_row_bytes, b2));
        s.aux2 = d + b0 + b1 - e0 * r * w.aux2_row_bytes;
    }
    staged_ = true;
    return s;
}

void FastEngine::embed(int n) {
    const Hparams & h = hp_;
    // embedding rows, RMS norm with token_embd_norm
    const W & e = m_.tok_embd;
    const uint8_t * ep = e.p;
    const size_t rb = e.row_bytes;
    const uint32_t type = e.type;
    const q::BlockShape bs = q::shape(type);
    const int32_t * tok = btok_;
    const float * nw = m_.tok_norm.f32();
    float * x = bxa_;
    const float eps = h.eps;
    P("b_embed", q_.parallel_for(sycl::nd_range<1>((size_t) n * WG, WG), [=](sycl::nd_item<1> it) {
        const int t = (int) it.get_local_id(0), tk = (int) it.get_group(0);
        const uint8_t * row = ep + (size_t) tok[tk] * rb;
        float v[32];
        float ss = 0.0f;
        const bool mine = t < D / 32;
        if (mine) {
            const int c0 = t * 32;
            q::decode32(type, row + (size_t) (c0 / bs.elems) * bs.bytes, (c0 % bs.elems) / 32, v);
            for (int j = 0; j < 32; ++j) ss += v[j] * v[j];
        }
        ss = sycl::reduce_over_group(it.get_group(), ss, sycl::plus<float>());
        const float r = 1.0f / sycl::sqrt(ss / D + eps);
        if (mine)
            for (int j = 0; j < 32; ++j) x[(size_t) tk * D + t * 32 + j] = v[j] * r * nw[t * 32 + j];
    }));
}

void FastEngine::bhist(const char * label, const float * raw, size_t rs, int slot, int off, int channels, int n) {
    if (!verify_) {
        P(label, k_bhist(q_, raw, rs, hist_[slot] + (size_t) off * 3, channels, n));
        return;
    }
    const int HC = hp_.conv_channels();
    float * dst = vraw_ + (size_t) slot * VMAX * HC + off;
    P(label, q_.parallel_for(sycl::range<2>((size_t) n, (size_t) channels), [=](sycl::item<2> it) {
        const size_t t = it[0], c = it[1];
        dst[t * HC + c] = raw[t * rs + c];
    }));
}

const std::vector<float> & FastEngine::verify_prefill(const std::vector<int> & tokens, int pos0) {
    const Hparams & h = hp_;
    const int n = (int) tokens.size();
    if (n < 1 || n > VMAX || n > TB_) throw std::runtime_error("verify: 1 to 16 tokens");
    if (pos0 + n > n_ctx_) throw std::runtime_error("verify: context is full");
    ensure_vraw();
    verify_ = true;
    vn_ = n;
    xn_ = 0;
    // INK_VERIFY_XMX=0 tries the non-XMX kernels for the batch (measured: slower, 168 ms for 1 token)
    const bool xmx_saved = use_xmx;
    static const bool vx = !getenv("INK_VERIFY_XMX") || std::string(getenv("INK_VERIFY_XMX")) != "0";
    use_xmx = use_xmx && vx;
    try {
        q_.memcpy(btok_, tokens.data(), n * sizeof(int32_t));
        embed(n);
        const auto & vs = m_.schedule.visits;
        for (size_t i = 0; i < vs.size(); ++i) {
            if (tgt_feats_ && (i == 5 || i == 23 || i == 41)) {
                const int tap = i == 5 ? 0 : (i == 23 ? 1 : 2);
                P("b_tap", q_.memcpy(tgt_feats_ + (size_t) tap * tap_cap_ * D, bxa_, (size_t) n * D * sizeof(float)));
            }
            bvisit(vs[i], n, pos0);
            if ((int) i + 1 == m_.schedule.prelude_end) P("b_prelude", q_.memcpy(bprelude_, bxa_, (size_t) n * D * sizeof(float)));
        }
        // logits after every token: output mix, norm, LM head, row by row (as prefill does for its last token)
        const size_t TD = (size_t) TB_ * D;
        for (int r = 0; r < n; ++r) {
            const size_t off = (size_t) r * D;
            BMix a;
            for (size_t s = 0; s < m_.schedule.out_blocks.size(); ++s) a.st[s] = bstore_ + (size_t) m_.schedule.out_blocks[s] * TD + off;
            a.ns = (int) m_.schedule.out_blocks.size();
            a.cur = bxa_ + off;
            a.qw = m_.output_res_query.f32();
            a.nq = 1;
            a.eps = h.eps;
            a.out[0] = bf_ + off;
            a.normw[0] = m_.output_norm.f32();
            P("b_out", k_bmix(q_, a, 1));
        }
        if (tgt_feats_) P("b_tap", q_.memcpy(tgt_feats_ + (size_t) 3 * tap_cap_ * D, bf_, (size_t) n * D * sizeof(float)));
        if (m_.output.ok())
            for (int r = 0; r < n; ++r) run_bmm("b_head", {bjob(m_.output, bf_ + (size_t) r * D, D, vlogits_ + (size_t) r * h.n_vocab, 0)}, 1);
    } catch (...) {
        verify_ = false;
        use_xmx = xmx_saved;
        throw;
    }
    verify_ = false;
    use_xmx = xmx_saved;
    reload_cache();
    if (!m_.output.ok()) {  // tensor parallel: no logits on this shard
        vlogits_host_.clear();
        return vlogits_host_;
    }
    vlogits_host_.resize((size_t) n * h.n_vocab);
    q_.memcpy(vlogits_host_.data(), vlogits_, vlogits_host_.size() * sizeof(float)).wait();
    if (h.softcap > 0.0f)
        for (float & v : vlogits_host_) v = h.softcap * std::tanh(v / h.softcap);
    return vlogits_host_;
}

void FastEngine::commit(int keep) {
    const Hparams & h = hp_;
    if (keep < 0 || keep > vn_) throw std::runtime_error("commit: keep out of range");
    if (keep == 0) return;
    // every slot's history becomes the last 3 inputs of (old history ++ the kept tokens' inputs)
    const int HC = h.conv_channels(), ns = h.n_slot();
    float ** hdev = vhist_;
    const float * vr = vraw_;
    q_.parallel_for(sycl::range<2>((size_t) ns, (size_t) HC), [=](sycl::item<2> it) {
        const int s = (int) it[0], c = (int) it[1];
        float * hist = hdev[s] + (size_t) c * 3;
        const float * raw = vr + (size_t) s * VMAX * HC + c;
        float nv[3];
        for (int j = 0; j < 3; ++j) {
            const int t = keep - 3 + j;
            nv[j] = t >= 0 ? raw[(size_t) t * HC] : hist[3 + t];
        }
        for (int j = 0; j < 3; ++j) hist[j] = nv[j];
    }).wait();
    vn_ = 0;
}

const std::vector<float> & FastEngine::prefill(const std::vector<int> & tokens, int pos0) {
    if (tokens.empty()) throw std::runtime_error("prefill: no tokens");
    if (pos0 + (int) tokens.size() > n_ctx_) throw std::runtime_error("prefill: context is full");
    const Hparams & h = hp_;
    xn_ = 0;
    if (ts_on_) staged_ = true;  // the prompt scratch overwrites the hot-expert cache: refilled after the prompt
    // drafter taps needed only for the prompt's last tap_horizon_ tokens: the whole chunks before them visit-major
    // without taps (taps turned the grouping off for the whole prompt: an 86k prompt took 110 s with DFlash2 loaded,
    // 83 s without), the rest as usual
    if (tgt_feats_ && tap_horizon_ < (1 << 30)) {
        const int end = pos0 + (int) tokens.size();
        const int head = std::max(0, end - tap_horizon_ - pos0) / TB_ * TB_;
        if (head > TB_ && head < (int) tokens.size()) {
            float * feats = tgt_feats_;
            tgt_feats_ = nullptr;
            const std::vector<int> first(tokens.begin(), tokens.begin() + head);
            const bool grouped = prefill_vmajor(first, pos0);
            tgt_feats_ = feats;
            if (grouped) return prefill(std::vector<int>(tokens.begin() + head, tokens.end()), pos0 + head);
        }
    }
    if (prefill_vmajor(tokens, pos0)) return logits_;
    for (size_t c0 = 0; c0 < tokens.size(); c0 += TB_) {
        const int n = (int) std::min<size_t>(TB_, tokens.size() - c0);
        const int p0 = pos0 + (int) c0;
        q_.memcpy(btok_, tokens.data() + c0, n * sizeof(int32_t));
        embed(n);
        const auto & vs = m_.schedule.visits;
        for (size_t i = 0; i < vs.size(); ++i) {
            if (tgt_feats_ && (i == 5 || i == 23 || i == 41)) {
                const int tap = i == 5 ? 0 : (i == 23 ? 1 : 2);
                P("b_tap", q_.memcpy(tgt_feats_ + (size_t) tap * tap_cap_ * D, bxa_, (size_t) n * D * sizeof(float)));
            }
            bvisit(vs[i], n, p0);
            if ((int) i + 1 == m_.schedule.prelude_end) P("b_prelude", q_.memcpy(bprelude_, bxa_, (size_t) n * D * sizeof(float)));
            if (bhook) {
                q_.wait();
                bhook("l_out-" + std::to_string(vs[i].slot), bxa_, n);
            }
        }
        if (tgt_feats_) {
            const size_t TD = (size_t) TB_ * D;
            BMix a;
            for (size_t s = 0; s < m_.schedule.out_blocks.size(); ++s) a.st[s] = bstore_ + (size_t) m_.schedule.out_blocks[s] * TD;
            a.ns = (int) m_.schedule.out_blocks.size();
            a.cur = bxa_;
            a.qw = m_.output_res_query.f32();
            a.nq = 1;
            a.eps = h.eps;
            a.out[0] = tgt_feats_ + (size_t) 3 * tap_cap_ * D;
            a.normw[0] = m_.output_norm.f32();
            P("b_out_tap", k_bmix(q_, a, n));
            if (tap_cb_) tap_cb_(tgt_feats_, tap_cap_, n, p0, pos0 + (int) tokens.size());
            if (c0 + n == tokens.size()) {
                P("b_out_last", q_.memcpy(f_, tgt_feats_ + ((size_t) 3 * tap_cap_ + (size_t) (n - 1)) * D, D * sizeof(float)));
                const W & o = m_.output;
                if (o.ok()) run_bmm("b_head", {bjob(o, f_, D, logits_dev_, 0)}, 1);
            }
        } else if (c0 + n == tokens.size()) {
            // logits for the chunk's last token only: the output mix over its blocks, norm, LM head
            const size_t TD = (size_t) TB_ * D, last = (size_t) (n - 1) * D;
            BMix a;
            for (size_t s = 0; s < m_.schedule.out_blocks.size(); ++s) a.st[s] = bstore_ + (size_t) m_.schedule.out_blocks[s] * TD + last;
            a.ns = (int) m_.schedule.out_blocks.size();
            a.cur = bxa_ + last;
            a.qw = m_.output_res_query.f32();
            a.nq = 1;
            a.eps = h.eps;
            a.out[0] = f_;
            a.normw[0] = m_.output_norm.f32();
            P("b_out", k_bmix(q_, a, 1));
            const W & o = m_.output;
            if (o.ok()) run_bmm("b_head", {bjob(o, f_, D, logits_dev_, 0)}, 1);
        }
    }
    logits_.resize(h.n_vocab);
    if (m_.output.ok()) q_.memcpy(logits_.data(), logits_dev_, h.n_vocab * sizeof(float)).wait();
    else q_.wait();  // tensor parallel: no logits on this shard
    if (h.softcap > 0.0f)
        for (float & v : logits_) v = h.softcap * std::tanh(v / h.softcap);
    reload_cache();
    if (profile && !prof_events_.empty()) {
        for (auto & [label, e] : prof_events_) {
            const double ms = (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                               e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
            auto it = std::find_if(prof_ms_.begin(), prof_ms_.end(), [&](auto & p) { return p.first == label; });
            if (it == prof_ms_.end()) prof_ms_.emplace_back(label, ms);
            else it->second += ms;
        }
        prof_events_.clear();
        ++prof_tokens_;
    }
    return logits_;
}


// Visit-major prompt: a group of G chunks goes through each layer visit together. Each chunk runs the visit's
// attention half (bvisit, stopping at the FFN input) with its own residual / depth-mix state, then one expert pass
// takes all G chunks' tokens (G times the tokens per expert GEMM, each expert's weights unpacked once instead of G
// times), then each chunk its post convolution and residual, in order. Off (INK_VGROUP <= 1) unless every layer takes
// the library expert path; not with hooks or tensor parallel. With drafter taps a group is at most what the tap buffers
// hold (the prompt's tail: enable_taps sizes them for it).
bool FastEngine::prefill_vmajor(const std::vector<int> & tokens, int pos0) {
#ifdef INK_MKL
    const int G = vgroup_;
    const Hparams & h = hp_;
    if (G <= 1 || !dqe_ || !use_xmx || bhook || link_ || (int) tokens.size() <= TB_ || TB_ < 64) return false;
    const size_t TD = (size_t) TB_ * D;
    // drafter taps: each group's chunks side by side in the tap buffers, the drafter fed once a group is done
    const bool taps = tgt_feats_ != nullptr;
    const int cap = taps ? std::min(G, tap_cap_ / TB_) * TB_ : G * TB_;
    if (taps && cap < 2 * TB_) return false;
    if ((int) gmstate_.size() < G || gmcap_ < cap) return false;  // not planned at start-up
    auto use = [&](int g) {
        bxa_ = gmstate_[g].xa;
        bxb_ = gmstate_[g].xb;
        bprelude_ = gmstate_[g].prelude;
        bstore_ = gmstate_[g].store;
    };
    const auto & vs = m_.schedule.visits;
    for (size_t c0 = 0; c0 < tokens.size(); c0 += (size_t) cap) {
        const int ng = (int) std::min<size_t>(G, (tokens.size() - c0 + TB_ - 1) / TB_);
        std::vector<int> ns(ng), ps(ng);
        int N = 0;
        for (int g = 0; g < ng; ++g) {
            ns[g] = (int) std::min<size_t>(TB_, tokens.size() - c0 - (size_t) g * TB_);
            ps[g] = pos0 + (int) c0 + g * TB_;
            N += ns[g];
            use(g);
            q_.memcpy(btok_, tokens.data() + c0 + (size_t) g * TB_, ns[g] * sizeof(int32_t));
            embed(ns[g]);
        }
        for (size_t i = 0; i < vs.size(); ++i) {
            if (taps && (i == 5 || i == 23 || i == 41)) {
                const int tap = i == 5 ? 0 : (i == 23 ? 1 : 2);
                for (int g = 0; g < ng; ++g) {
                    use(g);
                    P("b_tap", q_.memcpy(tgt_feats_ + ((size_t) tap * tap_cap_ + (size_t) g * TB_) * D, bxa_, (size_t) ns[g] * D * sizeof(float)));
                }
            }
            for (int g = 0; g < ng; ++g) {
                use(g);
                bv_pre_ = true;
                bvisit(vs[i], ns[g], ps[g]);
                bv_pre_ = false;
                P("b_vmaj", q_.memcpy(gmf_ + (size_t) g * TD, bf_, (size_t) ns[g] * D * sizeof(float)));
            }
            float * f0 = bf_, * o0 = bo_, * l0 = blogits_, * w0 = bwts_;
            int32_t * i0 = bids_, * p0 = bpairs_, * t0 = btiles_;
            bf_ = gmf_, bo_ = gmy_, blogits_ = gmlogits_, bwts_ = gmwts_, bids_ = gmids_, bpairs_ = gmpairs_, btiles_ = gmtiles_;
            bv_noconv_ = true;
            bexperts(vs[i], N);
            bv_noconv_ = false;
            bf_ = f0, bo_ = o0, blogits_ = l0, bwts_ = w0, bids_ = i0, bpairs_ = p0, btiles_ = t0;
            const LayerW & L = m_.layers[vs[i].ip];
            const int kvw = h.n_head_kv * HD;
            for (int g = 0; g < ng; ++g) {
                use(g);
                float * yg = gmy_ + (size_t) g * TD;
                P("b_conv", k_bconv_res(q_, yg, L.ffn_post_conv.f32(), hist_[vs[i].slot] + (size_t) (2 * kvw + D) * 3, bxb_, bxa_, false, ns[g]));
                bhist("b_conv", yg, D, vs[i].slot, 2 * kvw + D, D, ns[g]);
                if ((int) i + 1 == m_.schedule.prelude_end) P("b_prelude", q_.memcpy(bprelude_, bxa_, (size_t) ns[g] * D * sizeof(float)));
            }
        }
        if (taps) {  // the output mix of every token (the drafter's fourth tap), then the drafter takes the group
            for (int g = 0; g < ng; ++g) {
                use(g);
                BMix a;
                for (size_t s = 0; s < m_.schedule.out_blocks.size(); ++s) a.st[s] = bstore_ + (size_t) m_.schedule.out_blocks[s] * TD;
                a.ns = (int) m_.schedule.out_blocks.size();
                a.cur = bxa_;
                a.qw = m_.output_res_query.f32();
                a.nq = 1;
                a.eps = h.eps;
                a.out[0] = tgt_feats_ + ((size_t) 3 * tap_cap_ + (size_t) g * TB_) * D;
                a.normw[0] = m_.output_norm.f32();
                P("b_out", k_bmix(q_, a, ns[g]));
            }
            if (tap_cb_) tap_cb_(tgt_feats_, tap_cap_, N, ps[0], pos0 + (int) tokens.size());
        }
        if (c0 + (size_t) N == tokens.size()) {  // logits for the last token: the output mix over its blocks, norm, LM head
            const int gl = ng - 1, n = ns[gl];
            use(gl);
            const size_t last = (size_t) (n - 1) * D;
            BMix a;
            for (size_t s = 0; s < m_.schedule.out_blocks.size(); ++s) a.st[s] = bstore_ + (size_t) m_.schedule.out_blocks[s] * TD + last;
            a.ns = (int) m_.schedule.out_blocks.size();
            a.cur = bxa_ + last;
            a.qw = m_.output_res_query.f32();
            a.nq = 1;
            a.eps = h.eps;
            a.out[0] = f_;
            a.normw[0] = m_.output_norm.f32();
            P("b_out", k_bmix(q_, a, 1));
            const W & o = m_.output;
            if (o.ok()) run_bmm("b_head", {bjob(o, f_, D, logits_dev_, 0)}, 1);
        }
    }
    use(0);
    logits_.resize(h.n_vocab);
    if (m_.output.ok()) q_.memcpy(logits_.data(), logits_dev_, h.n_vocab * sizeof(float)).wait();
    else q_.wait();
    if (h.softcap > 0.0f)
        for (float & v : logits_) v = h.softcap * std::tanh(v / h.softcap);
    reload_cache();
    if (profile && !prof_events_.empty()) {
        for (auto & [label, e] : prof_events_) {
            const double ms = (e.get_profiling_info<sycl::info::event_profiling::command_end>() -
                               e.get_profiling_info<sycl::info::event_profiling::command_start>()) * 1e-6;
            auto it = std::find_if(prof_ms_.begin(), prof_ms_.end(), [&](auto & p) { return p.first == label; });
            if (it == prof_ms_.end()) prof_ms_.emplace_back(label, ms);
            else it->second += ms;
        }
        prof_events_.clear();
        ++prof_tokens_;
    }
    return true;
#else
    (void) tokens;
    (void) pos0;
    return false;
#endif
}

#ifdef INK_MKL
// Experts through unpack + library GEMM, one expert at a time (its unpacked weights stay in L2).
// Pairs are taken in expert order (bpairs_); every buffer here is in that sorted order.
void FastEngine::expert_lib(const W & wg, const float * gs, const W & wd, const float * ds, int n, const float * x, float * y) {
    const Hparams & h = hp_;
    const int D = h.n_embd, nff = h.n_ff, nu = h.n_used, ne = h.n_expert, np = n * nu;
    auto grow = [&](void *& p, size_t & have, size_t bytes) {
        if (bytes > have) { if (p) sycl::free(p, q_); p = sycl::malloc_device(bytes, q_); have = bytes; if (!p) throw std::runtime_error("expert scratch: out of device memory"); }
    };
    if (!ex_off_) ex_off_ = sycl::malloc_host<int32_t>(257, q_);
    q_.memcpy(ex_off_, ex_offd_, (ne + 1) * sizeof(int32_t)).wait();
    std::vector<int> o(ex_off_, ex_off_ + ne + 1);
    // Experts in batches of about np / 8 pairs (whole experts): a batch's inputs, gate-up outputs and activations
    // live in scratch sized for one batch, only the down outputs (fp16, read by the per-token sum) for every pair.
    // (Was every pair's input, gate-up and activation at once: 765 MB at 4096-token chunks.)
    const int nbatch = EXB_;  // the scratch was planned for this many batches
    int max_m = 0;
    for (int e = 0; e < ne; ++e) max_m = std::max(max_m, o[e + 1] - o[e]);
    const int cap = std::max(max_m, (np + nbatch - 1) / nbatch);
    std::vector<int> bounds{0};  // batch e-ranges: experts [bounds[i], bounds[i + 1])
    for (int e = 0; e < ne; ++e)
        if (o[e + 1] - o[bounds.back()] > cap) bounds.push_back(e);
    bounds.push_back(ne);
    int rows = 0;
    for (size_t i = 0; i + 1 < bounds.size(); ++i) rows = std::max(rows, o[bounds[i + 1]] - o[bounds[i]]);
    grow(ex_xg_, ex_xg_n_, (size_t) rows * D * 2);
    grow(ex_gu_, ex_gu_n_, (size_t) rows * 2 * nff * 2);
    grow(ex_act_, ex_act_n_, (size_t) rows * nff * 2);
    grow(ex_dg_, ex_dg_n_, (size_t) np * D * 2);
    grow(ex_w_, ex_w_n_, (size_t) 2 * nff * D * 2);
    grow(ex_inv_, ex_inv_n_, (size_t) np * 4);
    grow(ex_xh_, ex_xh_n_, (size_t) n * D * 2);
    sycl::half * xh = (sycl::half *) ex_xh_;
    sycl::half * xg = (sycl::half *) ex_xg_, * act = (sycl::half *) ex_act_, * wsl = (sycl::half *) ex_w_;
    sycl::half * gu = (sycl::half *) ex_gu_, * dg = (sycl::half *) ex_dg_;
    int32_t * inv = (int32_t *) ex_inv_;
    const int32_t * pairs = bpairs_, * ids = bids_;
    const float * wts = bwts_;
    // fp16 scratch: the raw IQ1/Q2 products are ~1/scale (1e4-1e5) times the true values and overflow fp16, so the
    // GEMM inputs carry the per-expert scale times K (a power of two) and the outputs are K times the true values
    constexpr float K = 256.0f, iK = 1.0f / 256.0f;
    const float beta = h.situ_beta, lb = h.situ_lb;
    using H8 = sycl::vec<sycl::half, 8>;
    using namespace oneapi::mkl;
    auto wsub = [](const W & w, size_t r0) { WRef r = wref(w); r.p += r0 * r.rb; r.a += r0 * r.arb; r.a2 += r0 * r.arb2; return r; };
    // the tokens' inputs in fp16 once; the gathers copy rows of it (the expert scale x K rides on the gate-up weights)
    P("b_gather", q_.parallel_for(sycl::range<1>((size_t) n * D / 8), [=](sycl::id<1> id) {
        const float * xr = x + id[0] * 8;
        H8 v;
        for (int k = 0; k < 8; ++k) v[k] = (sycl::half) xr[k];
        *(H8 *) (xh + id[0] * 8) = v;
    }));
    for (size_t bi = 0; bi + 1 < bounds.size(); ++bi) {
        const int e0 = bounds[bi], e1 = bounds[bi + 1], s0 = o[e0], m = o[e1] - s0;
        if (!m) continue;
        // the batch's pairs' activations, in pair (expert) order
        P("b_gather", q_.parallel_for(sycl::range<2>(m, D / 8), [=](sycl::id<2> id) {
            const int s = s0 + (int) id[0], c = (int) id[1] * 8, pr = pairs[s];
            if (c == 0) inv[pr] = s;
            *(H8 *) (xg + (size_t) (s - s0) * D + c) = *(const H8 *) (xh + (size_t) (pr / nu) * D + c);
        }));
        for (int e = e0; e < e1; ++e) {
            const int me = o[e + 1] - o[e];
            if (!me) continue;
            dispatch_type(wg.ktype, [&](auto tag) {
                P("b_gu_dq", k_dequant<decltype(tag)::value>(q_, wsub(wg, (size_t) e * 2 * nff), 2 * nff, D, wsl, gs, e, gs ? K : 1.0f));
            });
            P("b_gate_up", blas::row_major::gemm(q_, transpose::nontrans, transpose::trans, me, 2 * nff, D, sycl::half(1.0f), xg + (size_t) (o[e] - s0) * D, D,
                                                 wsl, D, sycl::half(0.0f), gu + (size_t) (o[e] - s0) * 2 * nff, 2 * nff));
        }
        P("b_situ", q_.parallel_for(sycl::range<2>(m, nff / 8), [=](sycl::id<2> id) {  // 8 values a work-item: 16-byte accesses
            const int r = (int) id[0], i = (int) id[1] * 8;
            const int ex = ids[pairs[s0 + r]];
            const float ug = gs ? iK : 1.0f, od = ds ? ds[ex] * K : 1.0f;
            const H8 g8 = *(const H8 *) (gu + (size_t) r * 2 * nff + i), u8 = *(const H8 *) (gu + (size_t) r * 2 * nff + nff + i);
            H8 o8;
            for (int k = 0; k < 8; ++k) {
                const float gg = (float) g8[k] * ug, uu = (float) u8[k] * ug;
                const float a = beta * sycl::tanh(gg / beta) * sigmoidf(gg);
                o8[k] = (sycl::half) (a * (lb > 0.0f ? lb * sycl::tanh(uu / lb) : uu) * od);
            }
            *(H8 *) (act + (size_t) r * nff + i) = o8;
        }));
        for (int e = e0; e < e1; ++e) {
            const int me = o[e + 1] - o[e];
            if (!me) continue;
            dispatch_type(wd.ktype, [&](auto tag) { P("b_dn_dq", k_dequant<decltype(tag)::value>(q_, wsub(wd, (size_t) e * D), D, nff, wsl)); });
            P("b_down", blas::row_major::gemm(q_, transpose::nontrans, transpose::trans, me, D, nff, sycl::half(1.0f), act + (size_t) (o[e] - s0) * nff, nff,
                                              wsl, nff, sycl::half(0.0f), dg + (size_t) o[e] * D, D));
        }
    }
    P("b_down", q_.parallel_for(sycl::range<2>(n, D), [=](sycl::id<2> id) {
        const int t = (int) id[0], c = (int) id[1];
        float acc = 0.0f;
        for (int k = 0; k < nu; ++k) {
            const int pr = t * nu + k;
            acc += (float) dg[(size_t) inv[pr] * D + c] * wts[pr];
        }
        y[(size_t) t * D + c] = acc * (ds ? iK : 1.0f);
    }));
}
#endif

}  // namespace ink
