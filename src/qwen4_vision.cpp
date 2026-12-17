#include "qwen4_vision.h"

#include "device.h"
#include "wuffs-image.h"

#if !defined(INK_NO_XMX) || defined(INK_XE_HPG)
#define Q4V_HAS_XMX 1
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#ifdef INK_MKL
#include <oneapi/mkl.hpp>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace ink::qwen4 {

namespace {

inline size_t align64(size_t n) { return (n + 63) & ~size_t(63); }
inline size_t align256(size_t n) { return (n + 255) & ~size_t(255); }

template <typename Fn>
void parallel_for_rows(int total_rows, int min_rows_per_thread, Fn && fn) {
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int max_t = std::min(8, std::max(1, hw));
    const int n_t = std::min(max_t, total_rows / std::max(1, min_rows_per_thread));
    if (n_t < 2) {
        fn(0, total_rows);
        return;
    }
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_t - 1));
    for (int ti = 1; ti < n_t; ++ti) {
        const int r0 = (ti * total_rows) / n_t;
        const int r1 = ((ti + 1) * total_rows) / n_t;
        threads.emplace_back([&, r0, r1]() { fn(r0, r1); });
    }
    fn(0, total_rows / n_t);
    for (auto & th : threads) th.join();
}

const GgufTensor & need_tensor(const GgufFile & f, const std::string & name, GgmlType expected) {
    const GgufTensor * t = f.tensor(name);
    if (!t) throw std::runtime_error("qwen4 vision: missing tensor " + name);
    if (t->type != (uint32_t) expected)
        throw std::runtime_error("qwen4 vision: unexpected dtype for " + name + " (got " + std::to_string(t->type) + ")");
    if (!t->data) throw std::runtime_error("qwen4 vision: unmapped tensor " + name);
    return *t;
}

float half_to_f32(uint16_t bits) {
    return (float) sycl::bit_cast<sycl::half>(bits);
}

uint16_t f32_to_half_bits(float v) {
    return sycl::bit_cast<uint16_t>((sycl::half) v);
}

// Compute smart_resize dimensions matching llama.cpp mtmd-image.cpp (img_tool::calc_size_preserved_ratio).
std::pair<int, int> smart_resize(int width, int height, int align_size, int64_t min_pixels, int64_t max_pixels) {
    if (width <= 0 || height <= 0 || width > 65536 || height > 65536)
        throw std::runtime_error("qwen4 vision: image dimensions out of range");
    auto round_by_factor = [align_size](float x) {
        return static_cast<int>(std::nearbyint(x / static_cast<float>(align_size))) * align_size;
    };
    auto ceil_by_factor = [align_size](float x) {
        return static_cast<int>(std::ceil(x / static_cast<float>(align_size))) * align_size;
    };
    auto floor_by_factor = [align_size](float x) {
        return static_cast<int>(std::floor(x / static_cast<float>(align_size))) * align_size;
    };
    int w_bar = std::max(align_size, round_by_factor(static_cast<float>(width)));
    int h_bar = std::max(align_size, round_by_factor(static_cast<float>(height)));
    const int64_t prod = static_cast<int64_t>(h_bar) * w_bar;
    if (max_pixels > 0 && prod > max_pixels) {
        const float beta = std::sqrt(static_cast<float>(height) * width / static_cast<float>(max_pixels));
        h_bar = std::max(align_size, floor_by_factor(height / beta));
        w_bar = std::max(align_size, floor_by_factor(width / beta));
    } else if (min_pixels > 0 && prod < min_pixels) {
        const float beta = std::sqrt(static_cast<float>(min_pixels) / (static_cast<float>(height) * width));
        h_bar = ceil_by_factor(height * beta);
        w_bar = ceil_by_factor(width * beta);
    }
    if (w_bar <= 0 || h_bar <= 0 || w_bar % align_size != 0 || h_bar % align_size != 0)
        throw std::runtime_error("qwen4 vision: invalid resized image size");
    return {w_bar, h_bar};
}

// Pillow-compatible separable bicubic resampling (a = -0.5, 22-bit fixed-point), matching mtmd-image.cpp.
std::vector<uint8_t> resize_bicubic_pillow(const uint8_t * src, int src_w, int src_h, int dst_w, int dst_h) {
    if (dst_w == src_w && dst_h == src_h)
        return std::vector<uint8_t>(src, src + (size_t) src_w * src_h * 3);
    constexpr int PRECISION_BITS = 32 - 8 - 2;
    auto bicubic_filter = [](double x) -> double {
        if (x < 0.0) x = -x;
        constexpr double a = -0.5;
        if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
        if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
        return 0.0;
    };
    auto clip8 = [](int val) -> uint8_t {
        return static_cast<uint8_t>(val < 0 ? 0 : (val > 255 ? 255 : val));
    };
    auto precompute_weights = [&](int in_size, int out_size, std::vector<int> & bounds, std::vector<int32_t> & weights) -> int {
        const double scale = static_cast<double>(in_size) / out_size;
        const double filterscale = scale < 1.0 ? 1.0 : scale;
        const double support = 2.0 * filterscale;
        const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
        std::vector<double> pre_weights((size_t) out_size * ksize, 0.0);
        bounds.resize((size_t) out_size * 2);
        const double ss = 1.0 / filterscale;
        for (int xx = 0; xx < out_size; ++xx) {
            const double center = (xx + 0.5) * scale;
            int xmin = static_cast<int>(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = static_cast<int>(center + support + 0.5);
            if (xmax > in_size) xmax = in_size;
            const int xcnt = xmax - xmin;
            double ww = 0.0;
            for (int x = 0; x < xcnt; ++x) {
                const double w = bicubic_filter((x + xmin - center + 0.5) * ss);
                pre_weights[(size_t) xx * ksize + x] = w;
                ww += w;
            }
            if (ww != 0.0) {
                for (int x = 0; x < xcnt; ++x) pre_weights[(size_t) xx * ksize + x] /= ww;
            }
            bounds[xx * 2 + 0] = xmin;
            bounds[xx * 2 + 1] = xcnt;
        }
        weights.resize((size_t) out_size * ksize);
        const double fxp_scale = std::ldexp(1.0, PRECISION_BITS);
        for (size_t i = 0; i < (size_t) out_size * ksize; ++i) {
            const double v = pre_weights[i];
            weights[i] = static_cast<int32_t>(v * fxp_scale + (v < 0.0 ? -0.5 : 0.5));
        }
        return ksize;
    };
    auto resample_horizontal = [&](const uint8_t * s, int in_nx, int in_ny, int out_nx, int ksize,
                                   const std::vector<int> & bounds, const std::vector<int32_t> & weights) {
        std::vector<uint8_t> out((size_t) out_nx * in_ny * 3);
        auto work_h = [&](int y0, int y1) {
            for (int yy = y0; yy < y1; ++yy) {
                const uint8_t * srow = s + (size_t) yy * in_nx * 3;
                uint8_t * drow = out.data() + (size_t) yy * out_nx * 3;
                for (int xx = 0; xx < out_nx; ++xx) {
                    const int xmin = bounds[xx * 2 + 0];
                    const int xcnt = bounds[xx * 2 + 1];
                    const int32_t * k = &weights[xx * ksize];
                    const uint8_t * p = srow + (size_t) xmin * 3;
                    int32_t s0 = 1 << (PRECISION_BITS - 1);
                    int32_t s1 = 1 << (PRECISION_BITS - 1);
                    int32_t s2 = 1 << (PRECISION_BITS - 1);
                    for (int x = 0; x < xcnt; ++x) {
                        s0 += p[0] * k[x];
                        s1 += p[1] * k[x];
                        s2 += p[2] * k[x];
                        p += 3;
                    }
                    drow[xx * 3 + 0] = clip8(s0 >> PRECISION_BITS);
                    drow[xx * 3 + 1] = clip8(s1 >> PRECISION_BITS);
                    drow[xx * 3 + 2] = clip8(s2 >> PRECISION_BITS);
                }
            }
        };
        if (static_cast<size_t>(in_nx) * in_ny >= 262144) parallel_for_rows(in_ny, 64, work_h);
        else work_h(0, in_ny);
        return out;
    };
    auto resample_vertical = [&](const uint8_t * s, int in_nx, int out_ny, int ksize,
                                 const std::vector<int> & bounds, const std::vector<int32_t> & weights) {
        const size_t row_elems = (size_t) in_nx * 3;
        std::vector<uint8_t> out(row_elems * out_ny);
        auto work_v = [&](int y0, int y1) {
            std::vector<int32_t> acc(row_elems);
            for (int yy = y0; yy < y1; ++yy) {
                const int ymin = bounds[yy * 2 + 0];
                const int ycnt = bounds[yy * 2 + 1];
                const int32_t * k = &weights[yy * ksize];
                std::fill(acc.begin(), acc.end(), 1 << (PRECISION_BITS - 1));
                for (int y = 0; y < ycnt; ++y) {
                    const uint8_t * srow = s + (size_t) (ymin + y) * row_elems;
                    const int32_t w = k[y];
                    for (size_t i = 0; i < row_elems; ++i) acc[i] += srow[i] * w;
                }
                uint8_t * drow = out.data() + (size_t) yy * row_elems;
                for (size_t i = 0; i < row_elems; ++i) drow[i] = clip8(acc[i] >> PRECISION_BITS);
            }
        };
        if (static_cast<size_t>(in_nx) * out_ny >= 262144) parallel_for_rows(out_ny, 64, work_v);
        else work_v(0, out_ny);
        return out;
    };

    const bool need_h = dst_w != src_w;
    const bool need_v = dst_h != src_h;
    std::vector<int> bh, bv;
    std::vector<int32_t> wh, wv;
    int kh = need_h ? precompute_weights(src_w, dst_w, bh, wh) : 0;
    int kv = need_v ? precompute_weights(src_h, dst_h, bv, wv) : 0;
    if (need_h && need_v) {
        auto tmp = resample_horizontal(src, src_w, src_h, dst_w, kh, bh, wh);
        return resample_vertical(tmp.data(), dst_w, dst_h, kv, bv, wv);
    }
    if (need_h) return resample_horizontal(src, src_w, src_h, dst_w, kh, bh, wh);
    return resample_vertical(src, src_w, dst_h, kv, bv, wv);
}

sycl::event mm_f16_f32(sycl::queue & q, bool trans_a, bool trans_b, int M, int N, int K, float alpha,
                       const sycl::half * A, int lda, const sycl::half * B, int ldb, float * C, int ldc) {
#ifdef INK_MKL
    using namespace oneapi::mkl;
    return blas::row_major::gemm(
        q,
        trans_a ? transpose::trans : transpose::nontrans,
        trans_b ? transpose::trans : transpose::nontrans,
        M, N, K, alpha, A, lda, B, ldb, 0.0f, C, ldc);
#else
    return q.parallel_for(sycl::range<2>((size_t) M, (size_t) N), [=](sycl::item<2> it) {
        const int m = (int) it[0], n = (int) it[1];
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float va = (float) (trans_a ? A[(size_t) k * lda + m] : A[(size_t) m * lda + k]);
            const float vb = (float) (trans_b ? B[(size_t) n * ldb + k] : B[(size_t) k * ldb + n]);
            s += va * vb;
        }
        C[(size_t) m * ldc + n] = alpha * s;
    });
#endif
}

struct VisionRopeFreq {
    float inv_freq[64];
};

sycl::event k_layernorm_f16(sycl::queue & q, int n_rows, int D, float eps,
                            const float * x, const float * w, const float * b, sycl::half * y) {
    return q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> lx((size_t) D, cgh);
        cgh.parallel_for(sycl::nd_range<1>((size_t) n_rows * 256, 256), [=](sycl::nd_item<1> it) {
            const int row = (int) it.get_group(0);
            const int l = (int) it.get_local_id(0);
            const float * xr = x + (size_t) row * D;
            sycl::half * yr = y + (size_t) row * D;
            float sum = 0.0f;
            for (int i = l; i < D; i += 256) {
                const float v = xr[i];
                lx[i] = v;
                sum += v;
            }
            const float mean = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>()) / (float) D;
            sycl::group_barrier(it.get_group());
            float sq = 0.0f;
            for (int i = l; i < D; i += 256) {
                const float d = lx[i] - mean;
                sq += d * d;
            }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), sq, sycl::plus<float>()) / (float) D + eps);
            for (int i = l; i < D; i += 256) {
                yr[i] = (sycl::half) ((lx[i] - mean) * inv * w[i] + b[i]);
            }
        });
    });
}

sycl::event k_qkv_rope_transpose(sycl::queue & q, int n_pos, int n_head, int d_head, int n_embd,
                                 const float * qkv, const float * qkv_b, const int32_t * pos_yx,
                                 const VisionRopeFreq & rf, sycl::half * Qh, sycl::half * Kh, sycl::half * Vh) {
    const int half_d = d_head / 2;
    const int quarter_d = d_head / 4;
    return q.parallel_for(sycl::range<3>(static_cast<size_t>(n_pos), static_cast<size_t>(n_head), static_cast<size_t>(half_d)),
                          [=](sycl::id<3> id) {
        const int p = static_cast<int>(id[0]);
        const int h = static_cast<int>(id[1]);
        const int j = static_cast<int>(id[2]);

        const int y_pos = pos_yx[static_cast<size_t>(p) * 2 + 0];
        const int x_pos = pos_yx[static_cast<size_t>(p) * 2 + 1];
        const bool is_x = j >= quarter_d;
        const float freq = rf.inv_freq[is_x ? j - quarter_d : j];
        const float angle = static_cast<float>(is_x ? x_pos : y_pos) * freq;
        float ct = 0.0f;
        const float st = sycl::sincos(
            angle, sycl::address_space_cast<sycl::access::address_space::generic_space, sycl::access::decorated::no>(&ct));

        const float * row = qkv + static_cast<size_t>(p) * (3 * n_embd);
        const size_t hd = static_cast<size_t>(h) * d_head + j;
        const size_t out_off = (static_cast<size_t>(h) * n_pos + p) * d_head + j;

        const float q0 = row[hd] + qkv_b[hd];
        const float q1 = row[hd + half_d] + qkv_b[hd + half_d];
        Qh[out_off] = static_cast<sycl::half>(q0 * ct - q1 * st);
        Qh[out_off + half_d] = static_cast<sycl::half>(q0 * st + q1 * ct);

        const size_t khd = static_cast<size_t>(n_embd) + hd;
        const float k0 = row[khd] + qkv_b[khd];
        const float k1 = row[khd + half_d] + qkv_b[khd + half_d];
        Kh[out_off] = static_cast<sycl::half>(k0 * ct - k1 * st);
        Kh[out_off + half_d] = static_cast<sycl::half>(k0 * st + k1 * ct);

        const size_t vhd = static_cast<size_t>(2) * n_embd + hd;
        Vh[out_off] = static_cast<sycl::half>(row[vhd] + qkv_b[vhd]);
        Vh[out_off + half_d] = static_cast<sycl::half>(row[vhd + half_d] + qkv_b[vhd + half_d]);
    });
}

#ifdef Q4V_HAS_XMX
sycl::event k_vision_flash_attn_xmx(sycl::queue & q, int n_pos, int n_head, int n_embd, float kq_scale,
                                    const sycl::half * Qh, const sycl::half * Kh, const sycl::half * Vh,
                                    sycl::half * attn_out_h) {
    namespace xmx = sycl::ext::oneapi::experimental::matrix;
    namespace syclex = sycl::ext::oneapi::experimental;
    constexpr int HD = 72;
    constexpr int HD_PAD = 80;
    constexpr int V_NSG = 32;
    constexpr int BK = 32;
#ifdef INK_XE_HPG
    constexpr int V_SG = 8;
    constexpr int V_XN = 8;
    constexpr int HD_V = 72;
#else
    constexpr int V_SG = 16;
    constexpr int V_XN = 16;
    constexpr int HD_V = 80;
#endif
    constexpr int WG = V_NSG * V_SG;
    constexpr int BQ = V_NSG * 8;
    constexpr int NK_TILES = BK / V_XN;
    constexpr int NV_TILES = HD_V / V_XN;
    constexpr int KT_STRIDE = 2 * BK + 8;
    constexpr int P_STRIDE = BK + 8;
    constexpr int KT_HALVES = (HD_PAD / 2) * KT_STRIDE;
    constexpr int KV_TILE = KT_HALVES + BK * HD_V;
    constexpr int Q_BATCH = (BQ * HD_PAD <= KV_TILE) ? BQ : 64;
    constexpr int KV_SLM = (((KV_TILE > Q_BATCH * HD_PAD) ? KV_TILE : (Q_BATCH * HD_PAD)) + 15) & ~15;
    constexpr int NIT = (BK / 2) * (HD / 8);

    const int n_qblocks = (n_pos + BQ - 1) / BQ;
    const size_t head_stride = static_cast<size_t>(n_pos) * HD;
    const float q_scale_log2 = kq_scale * 1.4426950408889634f;

    return q.submit([&](sycl::handler & cgh) {
        using Half4 = sycl::vec<sycl::half, 4>;
        using Half8 = sycl::vec<sycl::half, 8>;
        using Half16 = sycl::vec<sycl::half, 16>;
        sycl::local_accessor<Half16, 1> sKV(KV_SLM / 16, cgh);
        sycl::local_accessor<sycl::half, 1> sP(static_cast<size_t>(V_NSG) * 8 * P_STRIDE, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_head) * n_qblocks * WG, WG),
            syclex::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(V_SG)]] {
            const auto grp = it.get_group();
            const auto sg = it.get_sub_group();
            const int g = static_cast<int>(it.get_group(0));
            const int t = static_cast<int>(it.get_local_id(0));
            const int sgid = static_cast<int>(sg.get_group_id()[0]);
            const int lane = static_cast<int>(sg.get_local_id()[0]);
            const int h = g / n_qblocks;
            const int qb = g % n_qblocks;
            const int tq0 = qb * BQ;
            const int u_base = tq0 + sgid * 8;

            const sycl::half * q_head = Qh + static_cast<size_t>(h) * head_stride;
            const sycl::half * k_head = Kh + static_cast<size_t>(h) * head_stride;
            const sycl::half * v_head = Vh + static_cast<size_t>(h) * head_stride;

            auto * kv = reinterpret_cast<sycl::half *>(sKV.template get_multi_ptr<sycl::access::decorated::no>().get());
            auto pKV = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(kv);
            sycl::half * myP = &sP[static_cast<size_t>(sgid) * 8 * P_STRIDE];
            auto pP = sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(myP);

            xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> qa[HD_PAD / 16];
            #pragma unroll
            for (int q_off = 0; q_off < BQ; q_off += Q_BATCH) {
                for (int i = t; i < Q_BATCH * (HD_PAD / 8); i += WG) {
                    const int r = q_off + i / (HD_PAD / 8);
                    const int d8 = (i % (HD_PAD / 8)) * 8;
                    Half8 val(0.0f);
                    if (tq0 + r < n_pos && d8 < HD) {
                        val = *reinterpret_cast<const Half8 *>(q_head + static_cast<size_t>(tq0 + r) * HD + d8);
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            val[e] = static_cast<sycl::half>(static_cast<float>(val[e]) * q_scale_log2);
                        }
                    }
                    *reinterpret_cast<Half8 *>(&kv[(r - q_off) * HD_PAD + d8]) = val;
                }
                sycl::group_barrier(grp);
                if (sgid * 8 >= q_off && sgid * 8 < q_off + Q_BATCH) {
                    const int local_row = sgid * 8 - q_off;
                    #pragma unroll
                    for (int kk = 0; kk < HD_PAD / 16; ++kk) {
                        xmx::joint_matrix_load(sg, qa[kk], pKV + local_row * HD_PAD + kk * 16, HD_PAD);
                    }
                }
                sycl::group_barrier(grp);
            }

            // Pre-zero K (d = 72..79) and optional V (d = 72..79) padding rows once.
            constexpr int K_PAD_ROWS = (HD_PAD - HD) / 2;
            constexpr int K_ROW_H8 = (2 * BK) / 8;
            for (int i = t; i < K_PAD_ROWS * K_ROW_H8; i += WG) {
                const int dr = (HD / 2) + i / K_ROW_H8;
                const int c8 = (i % K_ROW_H8) * 8;
                *reinterpret_cast<Half8 *>(&kv[dr * KT_STRIDE + c8]) = Half8(0.0f);
            }
            if constexpr (HD_V > HD) {
                sycl::half * vb = kv + KT_HALVES;
                for (int i = t; i < BK / 2; i += WG) {
                    *reinterpret_cast<Half16 *>(&vb[(i * HD_V + HD) * 2]) = Half16(0.0f);
                }
            }

            xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, V_XN> o[NV_TILES];
            #pragma unroll
            for (int nn = 0; nn < NV_TILES; ++nn) {
                xmx::joint_matrix_fill(sg, o[nn], 0.0f);
            }
            float m_r[8], l_r[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                m_r[r] = -1e30f;
                l_r[r] = 0.0f;
            }

            auto pKT = pKV;
            auto pV = pKV + KT_HALVES;
            for (int kt = 0; kt < n_pos; kt += BK) {
                // Pack active [BK, HD=72] slice into K^T and V using d8-inner ordering for coalesced global loads.
                sycl::half * vb = kv + KT_HALVES;
                for (int i = t; i < NIT; i += WG) {
                    const int kp = i / (HD / 8);
                    const int d8 = (i % (HD / 8)) * 8;
                    const int k0 = kt + kp * 2;
                    const int k1 = k0 + 1;
                    {
                        Half8 kv0(0.0f), kv1(0.0f);
                        if (k0 < n_pos) kv0 = *reinterpret_cast<const Half8 *>(k_head + static_cast<size_t>(k0) * HD + d8);
                        if (k1 < n_pos) kv1 = *reinterpret_cast<const Half8 *>(k_head + static_cast<size_t>(k1) * HD + d8);
                        #pragma unroll
                        for (int e = 0; e < 8; e += 2) {
                            *reinterpret_cast<Half4 *>(&kv[((d8 + e) / 2) * KT_STRIDE + kp * 4]) = Half4(kv0[e], kv0[e + 1], kv1[e], kv1[e + 1]);
                        }
                    }
                    {
                        Half8 vv0(0.0f), vv1(0.0f);
                        if (k0 < n_pos) vv0 = *reinterpret_cast<const Half8 *>(v_head + static_cast<size_t>(k0) * HD + d8);
                        if (k1 < n_pos) vv1 = *reinterpret_cast<const Half8 *>(v_head + static_cast<size_t>(k1) * HD + d8);
                        Half16 vw;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            vw[2 * e] = vv0[e];
                            vw[2 * e + 1] = vv1[e];
                        }
                        *reinterpret_cast<Half16 *>(&vb[(kp * HD_V + d8) * 2]) = vw;
                    }
                }
                sycl::group_barrier(grp);

                float sv[NK_TILES][8];
                #pragma unroll
                for (int a = 0; a < NK_TILES; ++a) {
                    xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, V_XN> sc;
                    xmx::joint_matrix_fill(sg, sc, 0.0f);
                    #pragma unroll
                    for (int kk = 0; kk < HD_PAD / 16; ++kk) {
                        xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, V_XN, xmx::layout::ext_intel_packed> mb;
                        xmx::joint_matrix_load(sg, mb, pKT + kk * 8 * KT_STRIDE + a * (2 * V_XN), KT_STRIDE);
                        xmx::joint_matrix_mad(sg, sc, qa[kk], mb, sc);
                    }
                    const int k = kt + a * V_XN + lane;
                    int r = 0;
                    xmx::joint_matrix_apply(sg, sc, [&](float & x) {
                        sv[a][r] = (k < n_pos) ? x : -1e30f;
                        ++r;
                    });
                }

                float al[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float mx = sv[0][r];
                    #pragma unroll
                    for (int a = 1; a < NK_TILES; ++a) mx = sycl::fmax(mx, sv[a][r]);
                    const float gmx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
                    const float mn = sycl::fmax(m_r[r], gmx);
                    al[r] = sycl::native::exp2(m_r[r] - mn);
                    float ps = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < NK_TILES; ++a) {
                        const float pv = sycl::native::exp2(sv[a][r] - mn);
                        ps += pv;
                        myP[r * P_STRIDE + a * V_XN + lane] = static_cast<sycl::half>(pv);
                    }
                    const float rs = sycl::reduce_over_group(sg, ps, sycl::plus<float>());
                    l_r[r] = l_r[r] * al[r] + rs;
                    m_r[r] = mn;
                }
                sycl::group_barrier(sg);

                #pragma unroll
                for (int nn = 0; nn < NV_TILES; ++nn) {
                    int r = 0;
                    xmx::joint_matrix_apply(sg, o[nn], [&](float & x) { x *= al[r++]; });
                }
                #pragma unroll
                for (int kk = 0; kk < BK; kk += 16) {
                    xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                    xmx::joint_matrix_load(sg, ma, pP + kk, P_STRIDE);
                    #pragma unroll
                    for (int nn = 0; nn < NV_TILES; ++nn) {
                        xmx::joint_matrix<sycl::sub_group, sycl::half, xmx::use::b, 16, V_XN, xmx::layout::ext_intel_packed> mb;
                        xmx::joint_matrix_load(sg, mb, pV + kk * HD_V + nn * (2 * V_XN), 2 * HD_V);
                        xmx::joint_matrix_mad(sg, o[nn], ma, mb, o[nn]);
                    }
                }
                sycl::group_barrier(grp);
            }

            float inv[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                inv[r] = (l_r[r] > 0.0f) ? (1.0f / l_r[r]) : 0.0f;
            }
            #pragma unroll
            for (int nn = 0; nn < NV_TILES; ++nn) {
                const int d = nn * V_XN + lane;
                int r = 0;
                xmx::joint_matrix_apply(sg, o[nn], [&](float & x) {
                    const int u = u_base + r;
                    if (u < n_pos && d < HD) {
                        attn_out_h[static_cast<size_t>(u) * n_embd + static_cast<size_t>(h) * HD + d] =
                            static_cast<sycl::half>(x * inv[r]);
                    }
                    ++r;
                });
            }
        });
    });
}
#endif

sycl::event k_softmax_f16(sycl::queue & q, int n_rows, int n_cols, const float * S, sycl::half * Ph) {
    if (n_cols <= 4096) {
        return q.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> ls(static_cast<size_t>(n_cols), cgh);
            cgh.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_rows) * 256, 256), [=](sycl::nd_item<1> it) {
                const int row = static_cast<int>(it.get_group(0));
                const int l = static_cast<int>(it.get_local_id(0));
                const float * sr = S + static_cast<size_t>(row) * n_cols;
                sycl::half * pr = Ph + static_cast<size_t>(row) * n_cols;
                float mx = -3.4028234e38f;
                for (int c = l; c < n_cols; c += 256) {
                    const float v = sr[c];
                    ls[c] = v;
                    mx = sycl::fmax(mx, v);
                }
                mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                float sum = 0.0f;
                for (int c = l; c < n_cols; c += 256) {
                    const float e = sycl::native::exp(ls[c] - mx);
                    ls[c] = e;
                    sum += e;
                }
                const float inv = 1.0f / sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
                for (int c = l; c < n_cols; c += 256) {
                    pr[c] = static_cast<sycl::half>(ls[c] * inv);
                }
            });
        });
    }
    return q.parallel_for(sycl::nd_range<1>((size_t) n_rows * 256, 256), [=](sycl::nd_item<1> it) {
        const int row = (int) it.get_group(0);
        const int l = (int) it.get_local_id(0);
        const float * sr = S + (size_t) row * n_cols;
        sycl::half * pr = Ph + (size_t) row * n_cols;
        float mx = -3.4028234e38f;
        for (int c = l; c < n_cols; c += 256) mx = sycl::fmax(mx, sr[c]);
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        float sum = 0.0f;
        for (int c = l; c < n_cols; c += 256) sum += sycl::exp(sr[c] - mx);
        const float inv = 1.0f / sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        for (int c = l; c < n_cols; c += 256) pr[c] = (sycl::half) (sycl::exp(sr[c] - mx) * inv);
    });
}

sycl::event k_f32_to_f16(sycl::queue & q, size_t n, const float * src, sycl::half * dst) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dst[i] = (sycl::half) src[i]; });
}

sycl::event k_add_res(sycl::queue & q, size_t n, const float * src, float * dst) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dst[i] += src[i]; });
}

sycl::event k_add_bias_res(sycl::queue & q, int n_rows, int D, const float * src, const float * bias, float * dst) {
    if (D % 4 == 0) {
        const int d4 = D / 4;
        return q.parallel_for(sycl::range<2>(static_cast<size_t>(n_rows), static_cast<size_t>(d4)), [=](sycl::id<2> id) {
            const int r = static_cast<int>(id[0]);
            const int c = static_cast<int>(id[1]);
            const size_t off = static_cast<size_t>(r) * d4 + c;
            const sycl::float4 sv = reinterpret_cast<const sycl::float4 *>(src)[off];
            const sycl::float4 bv = reinterpret_cast<const sycl::float4 *>(bias)[c];
            auto * dp = reinterpret_cast<sycl::float4 *>(dst) + off;
            *dp = *dp + sv + bv;
        });
    }
    const size_t n = static_cast<size_t>(n_rows) * D;
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        dst[i] += src[i] + bias[i % static_cast<size_t>(D)];
    });
}

sycl::event k_add_bias(sycl::queue & q, size_t n, int D, float * y, const float * bias) {
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        y[i] += bias[i % (size_t) D];
    });
}

sycl::event k_bias_gelu_f16(sycl::queue & q, int n_rows, int D, const float * src, const float * bias, sycl::half * dst) {
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    constexpr float GELU_COEF_A = 0.044715f;
    if (D % 4 == 0) {
        const int d4 = D / 4;
        return q.parallel_for(sycl::range<2>(static_cast<size_t>(n_rows), static_cast<size_t>(d4)), [=](sycl::id<2> id) {
            const int r = static_cast<int>(id[0]);
            const int c = static_cast<int>(id[1]);
            const sycl::float4 sv = reinterpret_cast<const sycl::float4 *>(src + static_cast<size_t>(r) * D)[c];
            const sycl::float4 bv = reinterpret_cast<const sycl::float4 *>(bias)[c];
            sycl::vec<sycl::half, 4> out;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float v = sv[e] + bv[e];
                const float g = 0.5f * v * (1.0f + sycl::tanh(SQRT_2_OVER_PI * v * (1.0f + GELU_COEF_A * v * v)));
                out[e] = static_cast<sycl::half>(g);
            }
            reinterpret_cast<sycl::vec<sycl::half, 4> *>(dst + static_cast<size_t>(r) * D)[c] = out;
        });
    }
    const size_t n = static_cast<size_t>(n_rows) * D;
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        const float v = src[i] + bias[i % static_cast<size_t>(D)];
        const float g = 0.5f * v * (1.0f + sycl::tanh(SQRT_2_OVER_PI * v * (1.0f + GELU_COEF_A * v * v)));
        dst[i] = static_cast<sycl::half>(g);
    });
}

struct WuffsImageGuard {
    unsigned char * data = nullptr;
    ~WuffsImageGuard() {
        if (data) wuffs_image_free(data);
    }
    WuffsImageGuard() = default;
    WuffsImageGuard(const WuffsImageGuard &) = delete;
    WuffsImageGuard & operator=(const WuffsImageGuard &) = delete;
};

bool has_valid_image_magic(const unsigned char * bytes, size_t len) {
    static const unsigned char png[8] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};
    static const unsigned char jpg[3] = {0xff, 0xd8, 0xff};
    if (len >= 8 && std::memcmp(bytes, png, 8) == 0) return true;
    if (len >= 3 && std::memcmp(bytes, jpg, 3) == 0) return true;
    return false;
}

}  // namespace

VisionEncoder::VisionEncoder(sycl::queue & q, sycl::queue & cq, const std::string & mmproj_path,
                             void * ext_scratch, size_t ext_scratch_bytes)
    : q_(q), cq_(&cq) {
    init(mmproj_path, ext_scratch, ext_scratch_bytes);
}

VisionEncoder::VisionEncoder(sycl::queue & q, const std::string & mmproj_path) : q_(q) {
    const bool prof = q_.has_property<sycl::property::queue::enable_profiling>();
    cq_own_ = std::make_unique<sycl::queue>(make_queue_in(q_.get_context(), q_.get_device(), prof));
    cq_ = cq_own_.get();
    init(mmproj_path, nullptr, 0);
}

VisionEncoder::~VisionEncoder() { cleanup(); }

void VisionEncoder::cleanup() noexcept {
    try { q_.wait(); } catch (...) {}
    if (cq_) {
        try { cq_->wait(); } catch (...) {}
    }
    for (void * p : dev_allocs_) {
        if (p) sycl::free(p, q_);
    }
    for (void * p : sycl_host_allocs_) {
        if (p) sycl::free(p, q_);
    }
    for (void * p : std_host_allocs_) {
        if (p) std::free(p);
    }
    dev_allocs_.clear();
    sycl_host_allocs_.clear();
    std_host_allocs_.clear();
    cq_own_.reset();
    cq_ = nullptr;
    scratch_base_ = nullptr;
}

void * VisionEncoder::alloc_host_buf(size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 64);
    void * p = sycl::malloc_host(sz, q_);
    if (p) {
        sycl_host_allocs_.push_back(p);
        return p;
    }
    if (posix_memalign(&p, 64, sz) != 0 || !p)
        throw std::runtime_error("qwen4 vision: host allocation failed (" + std::to_string(bytes) + " bytes)");
    std_host_allocs_.push_back(p);
    return p;
}

uint8_t * VisionEncoder::alloc_dev_buf(size_t bytes) {
    uint8_t * p = sycl::malloc_device<uint8_t>(std::max<size_t>(bytes, 256), q_);
    if (!p) throw std::runtime_error("qwen4 vision: device allocation failed (" + std::to_string(bytes) + " bytes)");
    dev_allocs_.push_back(p);
    return p;
}

void VisionEncoder::init(const std::string & mmproj_path, void * ext_scratch, size_t ext_scratch_bytes) {
    try {
        GgufFile f(mmproj_path);

        auto req_str = [&](const std::string & k) -> std::string {
            const GgufValue * v = f.find(k);
            if (!v || v->kind != GgufValue::STRING) throw std::runtime_error("qwen4 vision: missing " + k);
            return v->s;
        };
        auto req_int = [&](const std::string & k) -> int { return (int) f.get(k).as_int(); };

        if (req_str("clip.projector_type") != "qwen3vl_merger")
            throw std::runtime_error("qwen4 vision: unsupported projector_type");
        if (req_int("clip.vision.projection_dim") != 2048)
            throw std::runtime_error("qwen4 vision: expected projection_dim=2048");
        const GgufValue * ds = f.find("clip.vision.is_deepstack_layers");
        if (!ds || ds->kind != GgufValue::ARRAY)
            throw std::runtime_error("qwen4 vision: missing is_deepstack_layers");
        for (const auto & v : ds->arr) {
            if (v.b) throw std::runtime_error("qwen4 vision: DeepStack layers are unsupported");
        }
        const GgufValue * use_gelu = f.find("clip.use_gelu");
        if (!use_gelu || use_gelu->kind != GgufValue::BOOL || !use_gelu->b)
            throw std::runtime_error("qwen4 vision: expected clip.use_gelu=true");

        n_layer_ = req_int("clip.vision.block_count");
        n_embd_ = req_int("clip.vision.embedding_length");
        n_head_ = req_int("clip.vision.attention.head_count");
        n_ff_ = req_int("clip.vision.feed_forward_length");
        patch_size_ = req_int("clip.vision.patch_size");
        proj_dim_ = req_int("clip.vision.projection_dim");
        if (const GgufValue * sm = f.find("clip.vision.spatial_merge_size")) n_merge_ = (int) sm->as_int();
        if (const GgufValue * eps = f.find("clip.vision.attention.layer_norm_epsilon")) ln_eps_ = (float) eps->as_float();
        if (const GgufValue * mean = f.find("clip.vision.image_mean"); mean && mean->arr.size() >= 3) {
            for (int c = 0; c < 3; ++c) image_mean_[c] = (float) mean->arr[c].as_float();
        }
        if (const GgufValue * st = f.find("clip.vision.image_std"); st && st->arr.size() >= 3) {
            for (int c = 0; c < 3; ++c) image_std_[c] = (float) st->arr[c].as_float();
        }

        if (n_layer_ <= 0 || n_embd_ <= 0 || n_head_ <= 0 || n_embd_ % n_head_ != 0)
            throw std::runtime_error("qwen4 vision: invalid head/embedding dimensions");
        d_head_ = n_embd_ / n_head_;
        if (d_head_ % 4 != 0 || d_head_ / 2 > 64)
            throw std::runtime_error("qwen4 vision: unsupported d_head " + std::to_string(d_head_));
        if (n_merge_ != 2)
            throw std::runtime_error("qwen4 vision: expected spatial_merge_size=2");

        // Align with tools/vision/vision.cpp (opt.image_max_tokens = 1024, min_tokens = 8).
        min_tokens_ = 8;
        max_tokens_ = 1024;
        max_n_pos_ = max_tokens_ * n_merge_ * n_merge_;  // 4096

        const char * vram_env = std::getenv("ARCANGEL_VISION_VRAM");
        const char * sync_env = std::getenv("ARCANGEL_VISION_SYNC_COPY");
        vram_weights_ = vram_env && std::atoi(vram_env) != 0;
        sync_copy_ = sync_env && std::atoi(sync_env) != 0;

        // Validate and load patch embedding (merge W0 + W1 for still images) and pos_embd.
        const GgufTensor & pw0 = need_tensor(f, "v.patch_embd.weight", GgmlType::F16);
        const GgufTensor & pw1 = need_tensor(f, "v.patch_embd.weight.1", GgmlType::F16);
        const GgufTensor & pb = need_tensor(f, "v.patch_embd.bias", GgmlType::F32);
        const GgufTensor & pe = need_tensor(f, "v.position_embd.weight", GgmlType::F32);

        const int patch_in = 3 * patch_size_ * patch_size_;
        if (pw0.n_elements() != (int64_t) patch_in * n_embd_ || pw1.n_elements() != pw0.n_elements() ||
            pb.n_elements() != n_embd_)
            throw std::runtime_error("qwen4 vision: unexpected patch embedding tensor dimensions");
        n_per_side_ = (int) std::llround(std::sqrt((double) pe.ne[1]));
        if (pe.ne[0] != n_embd_ || (int64_t) n_per_side_ * n_per_side_ != pe.ne[1])
            throw std::runtime_error("qwen4 vision: unexpected position embedding tensor dimensions");

        patch_bias_host_.resize(n_embd_);
        std::memcpy(patch_bias_host_.data(), pb.data, (size_t) n_embd_ * sizeof(float));
        f.release(pb.data, pb.n_bytes);

        pos_embd_host_.resize((size_t) pe.ne[0] * pe.ne[1]);
        std::memcpy(pos_embd_host_.data(), pe.data, pe.n_bytes);
        f.release(pe.data, pe.n_bytes);

        patch_w_bytes_ = (size_t) patch_in * n_embd_ * sizeof(uint16_t);
        {
            uint8_t * pw_dst = vram_weights_ ? alloc_dev_buf(3 * patch_w_bytes_) : (uint8_t *) alloc_host_buf(3 * patch_w_bytes_);
            // Keep the still-image projection, followed by [W0 | W1] per output channel.
            // Concatenating the two RGB patches along K lets one GEMM do temporal merging.
            const size_t count = (size_t) patch_in * n_embd_;
            std::vector<uint16_t> merged(3 * count);
            const uint16_t * p0 = (const uint16_t *) pw0.data;
            const uint16_t * p1 = (const uint16_t *) pw1.data;
            for (size_t i = 0; i < count; ++i)
                merged[i] = f32_to_half_bits(half_to_f32(p0[i]) + half_to_f32(p1[i]));
            for (int k = 0; k < n_embd_; ++k) {
                auto * row = merged.data() + count + 2 * k * patch_in;
                std::memcpy(row, p0 + k * patch_in, patch_in * sizeof(uint16_t));
                std::memcpy(row + patch_in, p1 + k * patch_in, patch_in * sizeof(uint16_t));
            }
            f.release(pw0.data, pw0.n_bytes);
            f.release(pw1.data, pw1.n_bytes);
            if (vram_weights_) {
                q_.memcpy(pw_dst, merged.data(), 3 * patch_w_bytes_).wait();
                patch_w_dev_ = pw_dst;
            } else {
                std::memcpy(pw_dst, merged.data(), 3 * patch_w_bytes_);
                patch_w_host_ = pw_dst;
            }
        }

        // Compute contiguous packed layout for one ViT layer.
        auto pack_step = [](size_t & off, size_t bytes) -> size_t {
            const size_t at = off;
            off += align64(bytes);
            return at;
        };
        {
            size_t off = 0;
            loff_.qkv_w = pack_step(off, (size_t) n_embd_ * 3 * n_embd_ * sizeof(uint16_t));
            loff_.o_w = pack_step(off, (size_t) n_embd_ * n_embd_ * sizeof(uint16_t));
            loff_.ff_up_w = pack_step(off, (size_t) n_embd_ * n_ff_ * sizeof(uint16_t));
            loff_.ff_dn_w = pack_step(off, (size_t) n_ff_ * n_embd_ * sizeof(uint16_t));
            loff_.ln1_w = pack_step(off, (size_t) n_embd_ * sizeof(float));
            loff_.ln1_b = pack_step(off, (size_t) n_embd_ * sizeof(float));
            loff_.qkv_b = pack_step(off, (size_t) 3 * n_embd_ * sizeof(float));
            loff_.o_b = pack_step(off, (size_t) n_embd_ * sizeof(float));
            loff_.ln2_w = pack_step(off, (size_t) n_embd_ * sizeof(float));
            loff_.ln2_b = pack_step(off, (size_t) n_embd_ * sizeof(float));
            loff_.ff_up_b = pack_step(off, (size_t) n_ff_ * sizeof(float));
            loff_.ff_dn_b = pack_step(off, (size_t) n_embd_ * sizeof(float));
            layer_bytes_ = align64(off);
        }

        std::vector<uint8_t> stage_pack(vram_weights_ ? layer_bytes_ : 0);
        for (int il = 0; il < n_layer_; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            const GgufTensor & qkv_w = need_tensor(f, p + "attn_qkv.weight", GgmlType::F16);
            const GgufTensor & o_w = need_tensor(f, p + "attn_out.weight", GgmlType::F16);
            const GgufTensor & up_w = need_tensor(f, p + "ffn_up.weight", GgmlType::F16);
            const GgufTensor & dn_w = need_tensor(f, p + "ffn_down.weight", GgmlType::F16);
            const GgufTensor & ln1_w = need_tensor(f, p + "ln1.weight", GgmlType::F32);
            const GgufTensor & ln1_b = need_tensor(f, p + "ln1.bias", GgmlType::F32);
            const GgufTensor & qkv_b = need_tensor(f, p + "attn_qkv.bias", GgmlType::F32);
            const GgufTensor & o_b = need_tensor(f, p + "attn_out.bias", GgmlType::F32);
            const GgufTensor & ln2_w = need_tensor(f, p + "ln2.weight", GgmlType::F32);
            const GgufTensor & ln2_b = need_tensor(f, p + "ln2.bias", GgmlType::F32);
            const GgufTensor & up_b = need_tensor(f, p + "ffn_up.bias", GgmlType::F32);
            const GgufTensor & dn_b = need_tensor(f, p + "ffn_down.bias", GgmlType::F32);

            if (qkv_w.ne[0] != n_embd_ || qkv_w.ne[1] != 3 * n_embd_ || o_w.ne[0] != n_embd_ || o_w.ne[1] != n_embd_ ||
                up_w.ne[0] != n_embd_ || up_w.ne[1] != n_ff_ || dn_w.ne[0] != n_ff_ || dn_w.ne[1] != n_embd_)
                throw std::runtime_error("qwen4 vision: layer weight shape mismatch at block " + std::to_string(il));
            if (ln1_w.n_elements() != n_embd_ || ln1_b.n_elements() != n_embd_ ||
                qkv_b.n_elements() != 3 * n_embd_ || o_b.n_elements() != n_embd_ ||
                ln2_w.n_elements() != n_embd_ || ln2_b.n_elements() != n_embd_ ||
                up_b.n_elements() != n_ff_ || dn_b.n_elements() != n_embd_)
                throw std::runtime_error("qwen4 vision: layer bias shape mismatch at block " + std::to_string(il));

            uint8_t * dst = vram_weights_ ? stage_pack.data() : (uint8_t *) alloc_host_buf(layer_bytes_);
            auto copy_t = [&](size_t at, const GgufTensor & t) {
                std::memcpy(dst + at, t.data, t.n_bytes);
                f.release(t.data, t.n_bytes);
            };
            copy_t(loff_.qkv_w, qkv_w);
            copy_t(loff_.o_w, o_w);
            copy_t(loff_.ff_up_w, up_w);
            copy_t(loff_.ff_dn_w, dn_w);
            copy_t(loff_.ln1_w, ln1_w);
            copy_t(loff_.ln1_b, ln1_b);
            copy_t(loff_.qkv_b, qkv_b);
            copy_t(loff_.o_b, o_b);
            copy_t(loff_.ln2_w, ln2_w);
            copy_t(loff_.ln2_b, ln2_b);
            copy_t(loff_.ff_up_b, up_b);
            copy_t(loff_.ff_dn_b, dn_b);

            if (vram_weights_) {
                uint8_t * d_dst = alloc_dev_buf(layer_bytes_);
                q_.memcpy(d_dst, dst, layer_bytes_).wait();
                layers_dev_.push_back(d_dst);
            } else {
                layers_host_.push_back(dst);
            }
        }

        // Pack post-LN + 2-layer merger.
        const int n_in = n_merge_ * n_merge_ * n_embd_;
        {
            size_t off = 0;
            moff_.post_ln_w = pack_step(off, (size_t) n_embd_ * sizeof(float));
            moff_.post_ln_b = pack_step(off, (size_t) n_embd_ * sizeof(float));
            moff_.mm0_w = pack_step(off, (size_t) n_in * n_in * sizeof(uint16_t));
            moff_.mm0_b = pack_step(off, (size_t) n_in * sizeof(float));
            moff_.mm2_w = pack_step(off, (size_t) n_in * proj_dim_ * sizeof(uint16_t));
            moff_.mm2_b = pack_step(off, (size_t) proj_dim_ * sizeof(float));
            mm_bytes_ = align64(off);
        }
        {
            const GgufTensor & pln_w = need_tensor(f, "v.post_ln.weight", GgmlType::F32);
            const GgufTensor & pln_b = need_tensor(f, "v.post_ln.bias", GgmlType::F32);
            const GgufTensor & mm0_w = need_tensor(f, "mm.0.weight", GgmlType::F16);
            const GgufTensor & mm0_b = need_tensor(f, "mm.0.bias", GgmlType::F32);
            const GgufTensor & mm2_w = need_tensor(f, "mm.2.weight", GgmlType::F16);
            const GgufTensor & mm2_b = need_tensor(f, "mm.2.bias", GgmlType::F32);
            if (pln_w.n_elements() != n_embd_ || pln_b.n_elements() != n_embd_ ||
                mm0_w.ne[0] != n_in || mm0_w.ne[1] != n_in || mm0_b.n_elements() != n_in ||
                mm2_w.ne[0] != n_in || mm2_w.ne[1] != proj_dim_ || mm2_b.n_elements() != proj_dim_)
                throw std::runtime_error("qwen4 vision: merger tensor shape mismatch");

            std::vector<uint8_t> mm_stage(vram_weights_ ? mm_bytes_ : 0);
            uint8_t * dst = vram_weights_ ? mm_stage.data() : (uint8_t *) alloc_host_buf(mm_bytes_);
            auto copy_t = [&](size_t at, const GgufTensor & t) {
                std::memcpy(dst + at, t.data, t.n_bytes);
                f.release(t.data, t.n_bytes);
            };
            copy_t(moff_.post_ln_w, pln_w);
            copy_t(moff_.post_ln_b, pln_b);
            copy_t(moff_.mm0_w, mm0_w);
            copy_t(moff_.mm0_b, mm0_b);
            copy_t(moff_.mm2_w, mm2_w);
            copy_t(moff_.mm2_b, mm2_b);

            if (vram_weights_) {
                uint8_t * d_dst = alloc_dev_buf(mm_bytes_);
                q_.memcpy(d_dst, dst, mm_bytes_).wait();
                mm_dev_ = d_dst;
            } else {
                mm_host_ = dst;
            }
        }

        // Allocate pinned host staging for per-image CPU->GPU inputs.
        patches_h_host_ = (uint16_t *) alloc_host_buf((size_t) max_n_pos_ * 2 * patch_in * sizeof(uint16_t));
        pos_host_ = (float *) alloc_host_buf((size_t) max_n_pos_ * n_embd_ * sizeof(float));
        pos_yx_host_ = (int32_t *) alloc_host_buf((size_t) max_n_pos_ * 2 * sizeof(int32_t));

        // Compute non-overlapping aliased scratch layout (~166.6 MiB so it fits inside Engine's 180 MiB rollback_base_).
        attn_qt_ = std::min(max_n_pos_, 1024);
        ffn_chunk_ = std::min(max_n_pos_, 2048);

        w_stage_bytes_ = vram_weights_ ? 0 : std::max({2 * align256(layer_bytes_), align256(mm_bytes_), align256(2 * patch_w_bytes_)});
        const size_t x_res_bytes = align256((size_t) max_n_pos_ * n_embd_ * sizeof(float));
        const size_t pos_yx_bytes = align256((size_t) max_n_pos_ * 2 * sizeof(int32_t));

        // Stage 0: Patch embedding
        off_patches_h_ = 0;
        off_patch_f32_ = align256(off_patches_h_ + (size_t) max_n_pos_ * 2 * patch_in * sizeof(sycl::half));
        const size_t need_patch = off_patch_f32_ + (size_t) max_n_pos_ * n_embd_ * sizeof(float);

        // Stage 1: Attention (tiled query scores, non-overlapping qkv_h / S_f32 / Ph_f16)
        const size_t x_emb_h_bytes = (size_t) max_n_pos_ * n_embd_ * sizeof(sycl::half);
        const size_t x_emb_f_bytes = (size_t) max_n_pos_ * n_embd_ * sizeof(float);
        const size_t qkv_f_bytes = (size_t) max_n_pos_ * 3 * n_embd_ * sizeof(float);
        const size_t qkv_h_bytes = (size_t) 3 * n_head_ * max_n_pos_ * d_head_ * sizeof(sycl::half);
        const size_t s_f_bytes = (size_t) attn_qt_ * max_n_pos_ * sizeof(float);
        const size_t ph_h_bytes = (size_t) attn_qt_ * max_n_pos_ * sizeof(sycl::half);

        off_x_ln_h_ = 0;
        off_qkv_f32_ = align256(off_x_ln_h_ + x_emb_h_bytes);
        off_attn_out_f32_ = 0;
        off_s_f32_ = align256(off_attn_out_f32_ + x_emb_f_bytes);
        off_ph_f16_ = align256(off_s_f32_ + s_f_bytes);
        off_qkv_h_ = std::max(align256(off_qkv_f32_ + qkv_f_bytes), align256(off_ph_f16_ + ph_h_bytes));
        off_attn_out_h_ = align256(off_attn_out_f32_ + x_emb_f_bytes);
        off_o_f32_ = 0;
        const size_t need_attn = std::max(off_qkv_h_ + qkv_h_bytes, off_attn_out_h_ + x_emb_h_bytes);

        // Stage 2: Chunked FFN (M_ffn = 2048 rows)
        const size_t ffn_x_h_bytes = (size_t) ffn_chunk_ * n_embd_ * sizeof(sycl::half);
        const size_t ffn_up_f_bytes = (size_t) ffn_chunk_ * n_ff_ * sizeof(float);
        const size_t ffn_act_h_bytes = (size_t) ffn_chunk_ * n_ff_ * sizeof(sycl::half);
        off_ffn_x_h_ = 0;
        off_ffn_up_f32_ = align256(off_ffn_x_h_ + ffn_x_h_bytes);
        off_ffn_act_h_ = align256(off_ffn_up_f32_ + ffn_up_f_bytes);
        off_ffn_dn_f32_ = off_ffn_up_f32_;  // <= ffn_up_f_bytes, reads ffn_act_h_ without overlap
        const size_t need_ffn = off_ffn_act_h_ + ffn_act_h_bytes;

        // Stage 3: Post-LN + Merger
        const size_t mm0_h_bytes = std::max(x_emb_h_bytes, (size_t) max_tokens_ * n_in * sizeof(sycl::half));
        const size_t mm0_f_bytes = (size_t) max_tokens_ * n_in * sizeof(float);
        const size_t mm2_f_bytes = (size_t) max_tokens_ * proj_dim_ * sizeof(float);
        off_post_h_ = 0;
        off_mm0_f32_ = align256(off_post_h_ + mm0_h_bytes);
        off_mm0_act_h_ = 0;
        off_mm2_f32_ = align256(mm0_h_bytes);
        const size_t need_mm = std::max(off_mm0_f32_ + mm0_f_bytes, off_mm2_f32_ + mm2_f_bytes);

        work_bytes_ = align256(std::max({need_patch, need_attn, need_ffn, need_mm}));
        scratch_need_ = w_stage_bytes_ + x_res_bytes + pos_yx_bytes + work_bytes_;

        if (ext_scratch && ext_scratch_bytes >= scratch_need_) {
            scratch_base_ = static_cast<uint8_t *>(ext_scratch);
            scratch_owned_ = false;
        } else {
            scratch_base_ = alloc_dev_buf(scratch_need_);
            scratch_owned_ = true;
        }

        size_t cur = 0;
        w_stage_dev_ = w_stage_bytes_ ? (scratch_base_ + cur) : nullptr;
        cur += w_stage_bytes_;
        x_res_dev_ = reinterpret_cast<float *>(scratch_base_ + cur);
        cur += x_res_bytes;
        pos_yx_dev_ = reinterpret_cast<int32_t *>(scratch_base_ + cur);
        cur += pos_yx_bytes;
        work_dev_ = scratch_base_ + cur;

        std::fprintf(stderr,
                     "qwen4_vision: GPU encoder ready (%d layers, embd=%d, %s weights %.1f MiB, %s scratch %.1f MiB)\n",
                     n_layer_, n_embd_,
                     vram_weights_ ? "VRAM" : "pinned-host streaming",
                     (double) (3 * patch_w_bytes_ + (size_t) n_layer_ * layer_bytes_ + mm_bytes_) / (1024.0 * 1024.0),
                     scratch_owned_ ? "dedicated" : "borrowed",
                     (double) scratch_need_ / (1024.0 * 1024.0));
    } catch (...) {
        cleanup();
        throw;
    }
}

void VisionEncoder::encode(const unsigned char * bytes, size_t len, float * out_rows, size_t capacity,
                           uint32_t * out_w, uint32_t * out_h, uint32_t pair_w, uint32_t pair_h) {
    if (!bytes || !len || !out_rows || !out_w || !out_h)
        throw std::runtime_error("qwen4 vision: invalid input or output buffer");
    const bool video = pair_w || pair_h;
    const int align_size = patch_size_ * n_merge_;
    if (video && (!pair_w || !pair_h || pair_w % align_size || pair_h % align_size ||
                  uint64_t(pair_w) * pair_h > uint64_t(max_tokens_) * align_size * align_size ||
                  len != size_t(pair_w) * pair_h * 6))
        throw std::runtime_error("qwen4 vision: invalid RGB24 frame pair");
    if (!video && !has_valid_image_magic(bytes, len))
        throw std::runtime_error("qwen4 vision: invalid still image");

    using Clock = std::chrono::steady_clock;
    auto ms_diff = [](Clock::time_point a, Clock::time_point b) -> double {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const char * prof_env = std::getenv("ARCANGEL_VISION_PROFILE");
    const bool prof_on = prof_env && *prof_env && std::strcmp(prof_env, "0") != 0;
    const bool prof_gpu = prof_on && std::strcmp(prof_env, "wall") != 0 &&
                          q_.has_property<sycl::property::queue::enable_profiling>();
    const bool prof_wall = prof_on && !prof_gpu;
    const Clock::time_point t_start = prof_on ? Clock::now() : Clock::time_point {};

    WuffsImageGuard decoded;
    int src_w = pair_w, src_h = pair_h;
    if (!video) {
        decoded.data = wuffs_image_load_rgb_from_memory(bytes, len, &src_w, &src_h);
        if (!decoded.data || src_w <= 0 || src_h <= 0)
            throw std::runtime_error("qwen4 vision: failed to decode still image");
    }
    const Clock::time_point t_after_decode = prof_on ? Clock::now() : Clock::time_point {};

    int w_bar = src_w, h_bar = src_h;
    std::vector<uint8_t> resized;
    if (!video) {
        const int64_t patch_area = static_cast<int64_t>(align_size) * align_size;
        const auto size = smart_resize(src_w, src_h, align_size, min_tokens_ * patch_area, max_tokens_ * patch_area);
        w_bar = size.first;
        h_bar = size.second;
        resized = resize_bicubic_pillow(decoded.data, src_w, src_h, w_bar, h_bar);
        wuffs_image_free(decoded.data);
        decoded.data = nullptr;
    }
    const Clock::time_point t_after_resize = prof_on ? Clock::now() : Clock::time_point {};

    const int nx_p = w_bar / patch_size_;
    const int ny_p = h_bar / patch_size_;
    const int grid_w = w_bar / align_size;
    const int grid_h = h_bar / align_size;
    const int n_tokens = grid_w * grid_h;
    const int n_pos = nx_p * ny_p;
    if (n_tokens <= 0 || n_tokens > max_tokens_ || n_pos != n_tokens * 4)
        throw std::runtime_error("qwen4 vision: invalid resized patch grid");
    if (capacity < static_cast<size_t>(n_tokens) * proj_dim_)
        throw std::runtime_error("qwen4 vision: output buffer too small");

    // Extract patches and bilinearly interpolated 2D position embeddings (+ patch_bias) in 2x2 merge order.
    const int channels = video ? 6 : 3;
    const int patch_in = channels * patch_size_ * patch_size_;
    const int kw = patch_size_;
    const int kh = patch_size_;
    const float inv255_std[3] = {
        1.0f / (255.0f * image_std_[0]),
        1.0f / (255.0f * image_std_[1]),
        1.0f / (255.0f * image_std_[2]),
    };
    const float bias_norm[3] = {
        -image_mean_[0] / image_std_[0],
        -image_mean_[1] / image_std_[1],
        -image_mean_[2] / image_std_[2],
    };

    const bool exact_pos = (nx_p == n_per_side_ && ny_p == n_per_side_);
    const float sf0 = (nx_p > 1 && n_per_side_ > 1) ? static_cast<float>(nx_p - 1) / (n_per_side_ - 1)
                                                    : static_cast<float>(nx_p) / n_per_side_;
    const float sf1 = (ny_p > 1 && n_per_side_ > 1) ? static_cast<float>(ny_p - 1) / (n_per_side_ - 1)
                                                    : static_cast<float>(ny_p) / n_per_side_;

    const uint8_t * img_rgb = video ? bytes : resized.data();
    auto work_patch_pos = [&](int ty0, int ty1) {
        for (int ty = ty0; ty < ty1; ++ty) {
            for (int tx = 0; tx < grid_w; ++tx) {
                for (int dy = 0; dy < 2; ++dy) {
                    for (int dx_m = 0; dx_m < 2; ++dx_m) {
                        const int tok_idx = (ty * grid_w + tx) * 4 + dy * 2 + dx_m;
                        const int yp = ty * 2 + dy;
                        const int xp = tx * 2 + dx_m;
                        pos_yx_host_[tok_idx * 2 + 0] = yp;
                        pos_yx_host_[tok_idx * 2 + 1] = xp;

                        // Patch extraction matching ggml_im2col ([c=0..2][ik_h][ik_w]).
                        uint16_t * pdst = patches_h_host_ + static_cast<size_t>(tok_idx) * patch_in;
                        const int px0 = xp * kw;
                        const int py0 = yp * kh;
                        for (int ch = 0; ch < channels; ++ch) {
                            const int c = ch % 3;
                            const auto * frame = img_rgb + (ch / 3) * size_t(w_bar) * h_bar * 3;
                            const float m = inv255_std[c];
                            const float b = bias_norm[c];
                            uint16_t * cdst = pdst + static_cast<size_t>(ch) * (kh * kw);
                            for (int iy = 0; iy < kh; ++iy) {
                                const uint8_t * prow = frame + (static_cast<size_t>(py0 + iy) * w_bar + px0) * 3 + c;
                                for (int ix = 0; ix < kw; ++ix) {
                                    cdst[iy * kw + ix] = f32_to_half_bits(static_cast<float>(prow[ix * 3]) * m + b);
                                }
                            }
                        }

                        // Position embedding + patch_bias.
                        float * edst = pos_host_ + static_cast<size_t>(tok_idx) * n_embd_;
                        if (exact_pos) {
                            const float * src_e = pos_embd_host_.data() + static_cast<size_t>(yp * n_per_side_ + xp) * n_embd_;
                            for (int k = 0; k < n_embd_; ++k) edst[k] = src_e[k] + patch_bias_host_[k];
                        } else {
                            const float fy = static_cast<float>(yp) / sf1;
                            int y0 = static_cast<int>(std::floor(fy));
                            int y1 = y0 + 1;
                            y0 = std::max(0, std::min(y0, n_per_side_ - 1));
                            y1 = std::max(0, std::min(y1, n_per_side_ - 1));
                            const float dyf = std::max(0.0f, std::min(fy - static_cast<float>(y0), 1.0f));

                            const float fx = static_cast<float>(xp) / sf0;
                            int x0 = static_cast<int>(std::floor(fx));
                            int x1 = x0 + 1;
                            x0 = std::max(0, std::min(x0, n_per_side_ - 1));
                            x1 = std::max(0, std::min(x1, n_per_side_ - 1));
                            const float dxf = std::max(0.0f, std::min(fx - static_cast<float>(x0), 1.0f));

                            const float w00 = (1.0f - dxf) * (1.0f - dyf);
                            const float w10 = dxf * (1.0f - dyf);
                            const float w01 = (1.0f - dxf) * dyf;
                            const float w11 = dxf * dyf;

                            const float * pa = pos_embd_host_.data() + static_cast<size_t>(y0 * n_per_side_ + x0) * n_embd_;
                            const float * pb = pos_embd_host_.data() + static_cast<size_t>(y0 * n_per_side_ + x1) * n_embd_;
                            const float * pc = pos_embd_host_.data() + static_cast<size_t>(y1 * n_per_side_ + x0) * n_embd_;
                            const float * pd = pos_embd_host_.data() + static_cast<size_t>(y1 * n_per_side_ + x1) * n_embd_;
                            for (int k = 0; k < n_embd_; ++k) {
                                edst[k] = pa[k] * w00 + pb[k] * w10 + pc[k] * w01 + pd[k] * w11 + patch_bias_host_[k];
                            }
                        }
                    }
                }
            }
        }
    };
    if (n_pos >= 512) parallel_for_rows(grid_h, 2, work_patch_pos);
    else work_patch_pos(0, grid_h);

    // Precompute exact GGML_ROPE_TYPE_VISION inverse frequencies matching ops.cpp.
    VisionRopeFreq rf {};
    {
        const int half_d = d_head_ / 2;
        const int quarter_d = d_head_ / 4;
        const float theta_scale = std::pow(10000.0f, -2.0f / static_cast<float>(half_d));
        float inv = 1.0f;
        for (int k = 0; k < quarter_d; ++k) {
            rf.inv_freq[k] = inv;
            inv *= theta_scale;
        }
    }

    const Clock::time_point t_gpu0 = prof_on ? Clock::now() : Clock::time_point {};

    enum GpuStage : int {
        ST_H2D_IN = 0,
        ST_PATCH_GEMM,
        ST_PATCH_ADD,
        ST_W_COPY_Q,
        ST_LN1,
        ST_QKV_GEMM,
        ST_QKV_ROPE,
        ST_ATTN_QK,
        ST_ATTN_SM,
        ST_ATTN_PV,
        ST_ATTN_CAST,
        ST_ATTN_FLASH,
        ST_ATTN_O_GEMM,
        ST_ATTN_O_RES,
        ST_LN2,
        ST_FFN_UP,
        ST_FFN_GELU,
        ST_FFN_DN,
        ST_FFN_RES,
        ST_POST_LN,
        ST_MM0_GEMM,
        ST_MM0_GELU,
        ST_MM2_GEMM,
        ST_MM2_BIAS,
        ST_D2H_OUT,
        ST_W_H2D_PATCH,
        ST_W_WAIT,
        ST_W_QKV,
        ST_W_ATTN,
        ST_W_OPROJ,
        ST_W_FFN,
        ST_W_MERGER,
        ST_COUNT
    };
    struct GpuEvRec {
        int stage;
        int layer;
        sycl::event ev;
    };
    struct CqEvRec {
        int layer;
        sycl::event ev;
    };
    std::vector<GpuEvRec> gpu_evs;
    std::vector<CqEvRec> cq_evs;
    std::array<double, ST_COUNT> wall_ms {};
    std::array<int, ST_COUNT> wall_calls {};
    if (prof_gpu) {
        const int n_tiles = (n_pos + attn_qt_ - 1) / attn_qt_;
        gpu_evs.reserve(64 + static_cast<size_t>(n_layer_) * (16 + static_cast<size_t>(n_head_) * n_tiles * 3));
        cq_evs.reserve(static_cast<size_t>(n_layer_));
    }
    auto rec_gpu = [&](int st, int layer, sycl::event ev) {
        if (prof_gpu) gpu_evs.push_back({st, layer, ev});
    };
    auto sync_wall = [&](int st, Clock::time_point & tw) {
        if (!prof_wall) return;
        q_.wait();
        const Clock::time_point now = Clock::now();
        wall_ms[st] += ms_diff(tw, now);
        wall_calls[st] += 1;
        tw = now;
    };

    Clock::time_point t_wall = prof_wall ? t_gpu0 : Clock::time_point {};

    const size_t patch_offset = video ? patch_w_bytes_ : 0;
    const size_t patch_bytes = video ? 2 * patch_w_bytes_ : patch_w_bytes_;
    // GPU Stage 0: Upload inputs + Patch Embedding GEMM -> x_res_dev_.
    sycl::event patch_done_ev;
    {
        auto * patches_dev = reinterpret_cast<sycl::half *>(work_dev_ + off_patches_h_);
        auto * patch_f32 = reinterpret_cast<float *>(work_dev_ + off_patch_f32_);
        rec_gpu(ST_H2D_IN, -1, q_.memcpy(patches_dev, patches_h_host_, static_cast<size_t>(n_pos) * patch_in * sizeof(uint16_t)));
        rec_gpu(ST_H2D_IN, -1, q_.memcpy(x_res_dev_, pos_host_, static_cast<size_t>(n_pos) * n_embd_ * sizeof(float)));
        rec_gpu(ST_H2D_IN, -1, q_.memcpy(pos_yx_dev_, pos_yx_host_, static_cast<size_t>(n_pos) * 2 * sizeof(int32_t)));
        const sycl::half * pw = nullptr;
        if (vram_weights_) {
            pw = reinterpret_cast<const sycl::half *>(patch_w_dev_ + patch_offset);
        } else {
            rec_gpu(ST_W_COPY_Q, -1, q_.memcpy(w_stage_dev_, patch_w_host_ + patch_offset, patch_bytes));
            pw = reinterpret_cast<const sycl::half *>(w_stage_dev_);
        }
        rec_gpu(ST_PATCH_GEMM, -1,
                mm_f16_f32(q_, false, true, n_pos, n_embd_, patch_in, 1.0f, patches_dev, patch_in, pw, patch_in,
                           patch_f32, n_embd_));
        patch_done_ev = k_add_res(q_, static_cast<size_t>(n_pos) * n_embd_, patch_f32, x_res_dev_);
        rec_gpu(ST_PATCH_ADD, -1, patch_done_ev);
        sync_wall(ST_W_H2D_PATCH, t_wall);
    }

    // GPU Stage 1 & 2: 27 ViT layers with double-buffered async streaming staggered onto qkv_rope_ev.
    const size_t layer_bytes_a = align256(layer_bytes_);
    const bool stream_weights = !vram_weights_ && !sync_copy_;
    const bool cq_prof = prof_gpu && cq_ && cq_->has_property<sycl::property::queue::enable_profiling>();
    sycl::event copy_ev[2];
    auto start_layer_copy = [&](int l, sycl::event dep) {
        const int buf = l & 1;
        uint8_t * dst = w_stage_dev_ + static_cast<size_t>(buf) * layer_bytes_a;
        sycl::event ev = cq_->memcpy(dst, layers_host_[l], layer_bytes_, dep);
        if (cq_prof) cq_evs.push_back({l, ev});
        copy_ev[buf] = ev;
    };
    if (stream_weights) {
        start_layer_copy(0, patch_done_ev);
    }

    const char * no_flash_env = std::getenv("ARCANGEL_VISION_NO_FLASH");
#ifdef Q4V_HAS_XMX
    const bool use_flash = (d_head_ == 72) && !(no_flash_env && std::atoi(no_flash_env) != 0);
#else
    const bool use_flash = false;
#endif

    const float kq_scale = 1.0f / std::sqrt(static_cast<float>(d_head_));
    for (int il = 0; il < n_layer_; ++il) {
        const int buf = il & 1;
        const uint8_t * lw = nullptr;
        if (vram_weights_) {
            lw = layers_dev_[il];
        } else if (sync_copy_) {
            rec_gpu(ST_W_COPY_Q, il, q_.memcpy(w_stage_dev_, layers_host_[il], layer_bytes_));
            lw = w_stage_dev_;
            sync_wall(ST_W_WAIT, t_wall);
        } else {
            q_.ext_oneapi_submit_barrier({copy_ev[buf]});
            lw = w_stage_dev_ + static_cast<size_t>(buf) * layer_bytes_a;
            sync_wall(ST_W_WAIT, t_wall);
        }

        const auto * qkv_w = reinterpret_cast<const sycl::half *>(lw + loff_.qkv_w);
        const auto * o_w = reinterpret_cast<const sycl::half *>(lw + loff_.o_w);
        const auto * ff_up_w = reinterpret_cast<const sycl::half *>(lw + loff_.ff_up_w);
        const auto * ff_dn_w = reinterpret_cast<const sycl::half *>(lw + loff_.ff_dn_w);
        const auto * ln1_w = reinterpret_cast<const float *>(lw + loff_.ln1_w);
        const auto * ln1_b = reinterpret_cast<const float *>(lw + loff_.ln1_b);
        const auto * qkv_b = reinterpret_cast<const float *>(lw + loff_.qkv_b);
        const auto * o_b = reinterpret_cast<const float *>(lw + loff_.o_b);
        const auto * ln2_w = reinterpret_cast<const float *>(lw + loff_.ln2_w);
        const auto * ln2_b = reinterpret_cast<const float *>(lw + loff_.ln2_b);
        const auto * ff_up_b = reinterpret_cast<const float *>(lw + loff_.ff_up_b);
        const auto * ff_dn_b = reinterpret_cast<const float *>(lw + loff_.ff_dn_b);

        // Self-attention
        {
            auto * x_ln_h = reinterpret_cast<sycl::half *>(work_dev_ + off_x_ln_h_);
            auto * qkv_f32 = reinterpret_cast<float *>(work_dev_ + off_qkv_f32_);
            auto * qkv_h = reinterpret_cast<sycl::half *>(work_dev_ + off_qkv_h_);
            const size_t head_stride = static_cast<size_t>(n_pos) * d_head_;
            auto * Qh = qkv_h;
            auto * Kh = Qh + static_cast<size_t>(n_head_) * head_stride;
            auto * Vh = Kh + static_cast<size_t>(n_head_) * head_stride;

            rec_gpu(ST_LN1, il, k_layernorm_f16(q_, n_pos, n_embd_, ln_eps_, x_res_dev_, ln1_w, ln1_b, x_ln_h));
            rec_gpu(ST_QKV_GEMM, il,
                    mm_f16_f32(q_, false, true, n_pos, 3 * n_embd_, n_embd_, 1.0f, x_ln_h, n_embd_, qkv_w, n_embd_,
                               qkv_f32, 3 * n_embd_));
            sycl::event qkv_rope_ev = k_qkv_rope_transpose(q_, n_pos, n_head_, d_head_, n_embd_, qkv_f32, qkv_b, pos_yx_dev_, rf, Qh, Kh, Vh);
            rec_gpu(ST_QKV_ROPE, il, qkv_rope_ev);
            if (stream_weights && il + 1 < n_layer_) start_layer_copy(il + 1, qkv_rope_ev);
            sync_wall(ST_W_QKV, t_wall);

            auto * attn_out_h = reinterpret_cast<sycl::half *>(work_dev_ + off_attn_out_h_);
            if (use_flash) {
#ifdef Q4V_HAS_XMX
                rec_gpu(ST_ATTN_FLASH, il,
                        k_vision_flash_attn_xmx(q_, n_pos, n_head_, n_embd_, kq_scale, Qh, Kh, Vh, attn_out_h));
                sync_wall(ST_W_ATTN, t_wall);
#endif
            } else {
                auto * attn_out_f32 = reinterpret_cast<float *>(work_dev_ + off_attn_out_f32_);
                auto * s_f32 = reinterpret_cast<float *>(work_dev_ + off_s_f32_);
                auto * ph_f16 = reinterpret_cast<sycl::half *>(work_dev_ + off_ph_f16_);

                for (int h = 0; h < n_head_; ++h) {
                    const sycl::half * qh_ptr = Qh + static_cast<size_t>(h) * head_stride;
                    const sycl::half * kh_ptr = Kh + static_cast<size_t>(h) * head_stride;
                    const sycl::half * vh_ptr = Vh + static_cast<size_t>(h) * head_stride;
                    for (int p0 = 0; p0 < n_pos; p0 += attn_qt_) {
                        const int cur_qt = std::min(attn_qt_, n_pos - p0);
                        rec_gpu(ST_ATTN_QK, il,
                                mm_f16_f32(q_, false, true, cur_qt, n_pos, d_head_, kq_scale,
                                           qh_ptr + static_cast<size_t>(p0) * d_head_, d_head_, kh_ptr, d_head_,
                                           s_f32, n_pos));
                        rec_gpu(ST_ATTN_SM, il, k_softmax_f16(q_, cur_qt, n_pos, s_f32, ph_f16));
                        rec_gpu(ST_ATTN_PV, il,
                                mm_f16_f32(q_, false, false, cur_qt, d_head_, n_pos, 1.0f,
                                           ph_f16, n_pos, vh_ptr, d_head_,
                                           attn_out_f32 + static_cast<size_t>(p0) * n_embd_ + static_cast<size_t>(h) * d_head_,
                                           n_embd_));
                    }
                }
                sync_wall(ST_W_ATTN, t_wall);

                rec_gpu(ST_ATTN_CAST, il, k_f32_to_f16(q_, static_cast<size_t>(n_pos) * n_embd_, attn_out_f32, attn_out_h));
            }
            auto * o_f32 = reinterpret_cast<float *>(work_dev_ + off_o_f32_);
            rec_gpu(ST_ATTN_O_GEMM, il,
                    mm_f16_f32(q_, false, true, n_pos, n_embd_, n_embd_, 1.0f, attn_out_h, n_embd_, o_w, n_embd_, o_f32, n_embd_));
            rec_gpu(ST_ATTN_O_RES, il,
                    k_add_bias_res(q_, n_pos, n_embd_, o_f32, o_b, x_res_dev_));
            sync_wall(ST_W_OPROJ, t_wall);
        }

        // Chunked FFN
        {
            auto * ffn_x_h = reinterpret_cast<sycl::half *>(work_dev_ + off_ffn_x_h_);
            auto * ffn_up_f32 = reinterpret_cast<float *>(work_dev_ + off_ffn_up_f32_);
            auto * ffn_act_h = reinterpret_cast<sycl::half *>(work_dev_ + off_ffn_act_h_);
            auto * ffn_dn_f32 = reinterpret_cast<float *>(work_dev_ + off_ffn_dn_f32_);
            for (int r0 = 0; r0 < n_pos; r0 += ffn_chunk_) {
                const int m = std::min(ffn_chunk_, n_pos - r0);
                float * xr = x_res_dev_ + static_cast<size_t>(r0) * n_embd_;
                rec_gpu(ST_LN2, il, k_layernorm_f16(q_, m, n_embd_, ln_eps_, xr, ln2_w, ln2_b, ffn_x_h));
                rec_gpu(ST_FFN_UP, il,
                        mm_f16_f32(q_, false, true, m, n_ff_, n_embd_, 1.0f, ffn_x_h, n_embd_, ff_up_w, n_embd_,
                                   ffn_up_f32, n_ff_));
                rec_gpu(ST_FFN_GELU, il, k_bias_gelu_f16(q_, m, n_ff_, ffn_up_f32, ff_up_b, ffn_act_h));
                rec_gpu(ST_FFN_DN, il,
                        mm_f16_f32(q_, false, true, m, n_embd_, n_ff_, 1.0f, ffn_act_h, n_ff_, ff_dn_w, n_ff_,
                                   ffn_dn_f32, n_embd_));
                rec_gpu(ST_FFN_RES, il, k_add_bias_res(q_, m, n_embd_, ffn_dn_f32, ff_dn_b, xr));
            }
            sync_wall(ST_W_FFN, t_wall);
        }
    }

    // GPU Stage 3: Post-LN + 2-layer MLP merger -> out_rows.
    {
        const uint8_t * mw = nullptr;
        if (vram_weights_) {
            mw = mm_dev_;
        } else {
            rec_gpu(ST_W_COPY_Q, n_layer_, q_.memcpy(w_stage_dev_, mm_host_, mm_bytes_));
            mw = w_stage_dev_;
        }
        const auto * post_ln_w = reinterpret_cast<const float *>(mw + moff_.post_ln_w);
        const auto * post_ln_b = reinterpret_cast<const float *>(mw + moff_.post_ln_b);
        const auto * mm0_w = reinterpret_cast<const sycl::half *>(mw + moff_.mm0_w);
        const auto * mm0_b = reinterpret_cast<const float *>(mw + moff_.mm0_b);
        const auto * mm2_w = reinterpret_cast<const sycl::half *>(mw + moff_.mm2_w);
        const auto * mm2_b = reinterpret_cast<const float *>(mw + moff_.mm2_b);

        const int n_in = n_merge_ * n_merge_ * n_embd_;
        auto * post_h = reinterpret_cast<sycl::half *>(work_dev_ + off_post_h_);
        auto * mm0_f32 = reinterpret_cast<float *>(work_dev_ + off_mm0_f32_);
        auto * mm0_act_h = reinterpret_cast<sycl::half *>(work_dev_ + off_mm0_act_h_);
        auto * mm2_f32 = reinterpret_cast<float *>(work_dev_ + off_mm2_f32_);

        rec_gpu(ST_POST_LN, n_layer_, k_layernorm_f16(q_, n_pos, n_embd_, ln_eps_, x_res_dev_, post_ln_w, post_ln_b, post_h));
        // Implicitly view post_h [n_pos, n_embd] as [n_tokens, 4 * n_embd].
        rec_gpu(ST_MM0_GEMM, n_layer_,
                mm_f16_f32(q_, false, true, n_tokens, n_in, n_in, 1.0f, post_h, n_in, mm0_w, n_in, mm0_f32, n_in));
        rec_gpu(ST_MM0_GELU, n_layer_,
                k_bias_gelu_f16(q_, n_tokens, n_in, mm0_f32, mm0_b, mm0_act_h));
        rec_gpu(ST_MM2_GEMM, n_layer_,
                mm_f16_f32(q_, false, true, n_tokens, proj_dim_, n_in, 1.0f, mm0_act_h, n_in, mm2_w, n_in,
                           mm2_f32, proj_dim_));
        rec_gpu(ST_MM2_BIAS, n_layer_, k_add_bias(q_, static_cast<size_t>(n_tokens) * proj_dim_, proj_dim_, mm2_f32, mm2_b));
        sync_wall(ST_W_MERGER, t_wall);

        sycl::event ev_d2h = q_.memcpy(out_rows, mm2_f32, static_cast<size_t>(n_tokens) * proj_dim_ * sizeof(float));
        rec_gpu(ST_D2H_OUT, n_layer_, ev_d2h);
        ev_d2h.wait();
        if (stream_weights && cq_) cq_->wait();
        sync_wall(ST_D2H_OUT, t_wall);
    }

    if (prof_on) {
        const Clock::time_point t_end = Clock::now();
        const double decode_ms = ms_diff(t_start, t_after_decode);
        const double resize_ms = ms_diff(t_after_decode, t_after_resize);
        const double patch_pos_ms = ms_diff(t_after_resize, t_gpu0);
        const double cpu_ms = decode_ms + resize_ms + patch_pos_ms;
        const double gpu_wall_ms = ms_diff(t_gpu0, t_end);
        const double total_ms = ms_diff(t_start, t_end);
        const char * wmode = vram_weights_ ? "vram" : (sync_copy_ ? "sync_copy" : "stream");

        static const char * const st_name[ST_COUNT] = {
            "h2d_in", "patch_gemm", "patch_add", "w_copy_q",
            "ln1", "qkv_gemm", "qkv_rope",
            "attn_qk", "attn_sm", "attn_pv", "attn_cast", "attn_flash", "attn_o_gemm", "attn_o_res",
            "ln2", "ffn_up", "ffn_gelu", "ffn_dn", "ffn_res",
            "post_ln", "mm0_gemm", "mm0_gelu", "mm2_gemm", "mm2_bias", "d2h_out",
            "h2d_patch", "w_wait", "qkv", "attn", "o_proj", "ffn", "merger",
        };
        const int n_in = n_merge_ * n_merge_ * n_embd_;
        std::array<double, ST_COUNT> st_flops {};
        st_flops[ST_PATCH_GEMM] = 2.0 * n_pos * n_embd_ * patch_in;
        st_flops[ST_QKV_GEMM] = 1.0 * n_layer_ * 2.0 * n_pos * (3.0 * n_embd_) * n_embd_;
        st_flops[ST_ATTN_QK] = 1.0 * n_layer_ * n_head_ * 2.0 * n_pos * n_pos * d_head_;
        st_flops[ST_ATTN_PV] = 1.0 * n_layer_ * n_head_ * 2.0 * n_pos * d_head_ * n_pos;
        st_flops[ST_ATTN_FLASH] = st_flops[ST_ATTN_QK] + st_flops[ST_ATTN_PV];
        st_flops[ST_ATTN_O_GEMM] = 1.0 * n_layer_ * 2.0 * n_pos * n_embd_ * n_embd_;
        st_flops[ST_FFN_UP] = 1.0 * n_layer_ * 2.0 * n_pos * n_ff_ * n_embd_;
        st_flops[ST_FFN_DN] = 1.0 * n_layer_ * 2.0 * n_pos * n_embd_ * n_ff_;
        st_flops[ST_MM0_GEMM] = 2.0 * n_tokens * n_in * n_in;
        st_flops[ST_MM2_GEMM] = 2.0 * n_tokens * proj_dim_ * n_in;
        st_flops[ST_W_QKV] = st_flops[ST_QKV_GEMM];
        st_flops[ST_W_ATTN] = st_flops[ST_ATTN_QK] + st_flops[ST_ATTN_PV];
        st_flops[ST_W_OPROJ] = st_flops[ST_ATTN_O_GEMM];
        st_flops[ST_W_FFN] = st_flops[ST_FFN_UP] + st_flops[ST_FFN_DN];
        st_flops[ST_W_MERGER] = st_flops[ST_MM0_GEMM] + st_flops[ST_MM2_GEMM];

        const size_t h2d_bytes = static_cast<size_t>(n_pos) *
            (static_cast<size_t>(patch_in) * sizeof(uint16_t) + static_cast<size_t>(n_embd_) * sizeof(float) +
             2 * sizeof(int32_t));
        const size_t d2h_bytes = static_cast<size_t>(n_tokens) * proj_dim_ * sizeof(float);
        const size_t q_copy_bytes = vram_weights_ ? 0 :
            (patch_bytes + (sync_copy_ ? static_cast<size_t>(n_layer_) * layer_bytes_ : 0) + mm_bytes_);

        std::array<double, ST_COUNT> st_bytes {};
        st_bytes[ST_H2D_IN] = static_cast<double>(h2d_bytes);
        st_bytes[ST_W_COPY_Q] = static_cast<double>(q_copy_bytes);
        st_bytes[ST_ATTN_SM] = 6.0 * n_layer_ * n_head_ * n_pos * n_pos;
        st_bytes[ST_D2H_OUT] = static_cast<double>(d2h_bytes);

        if (prof_gpu) {
            std::array<uint64_t, ST_COUNT> st_ns {};
            std::array<int, ST_COUNT> st_calls {};
            std::vector<uint64_t> l_min(static_cast<size_t>(n_layer_), std::numeric_limits<uint64_t>::max());
            std::vector<uint64_t> l_max(static_cast<size_t>(n_layer_), 0);
            uint64_t kern_ns = 0, gap_ns = 0, inter_gap_ns = 0, intra_attn_gap_ns = 0, other_gap_ns = 0;
            uint64_t first_start = 0, last_end = 0;
            bool have_prev = false;
            int prev_stage = -1, prev_layer = -2;
            uint64_t prev_end = 0;
            uint64_t bad_ts = 0;

            for (const auto & r : gpu_evs) {
                uint64_t ts0 = 0, ts1 = 0;
                bool ok = true;
                try {
                    ts0 = r.ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                    ts1 = r.ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                } catch (...) {
                    ok = false;
                }
                if (!ok || ts1 < ts0 || (ts1 - ts0) >= 10000000000ull) {
                    ++bad_ts;
                    continue;
                }
                const uint64_t dur = ts1 - ts0;
                st_ns[r.stage] += dur;
                st_calls[r.stage] += 1;
                kern_ns += dur;
                if (r.layer >= 0 && r.layer < n_layer_) {
                    l_min[r.layer] = std::min(l_min[r.layer], ts0);
                    l_max[r.layer] = std::max(l_max[r.layer], ts1);
                }
                if (!have_prev) {
                    first_start = ts0;
                    last_end = ts1;
                } else {
                    if (ts1 > last_end && (ts1 - last_end) < 100000000000ull) last_end = ts1;
                    if (ts0 >= prev_end) {
                        const uint64_t g = ts0 - prev_end;
                        if (g < 10000000000ull) {
                            gap_ns += g;
                            if (r.layer != prev_layer) {
                                inter_gap_ns += g;
                            } else if ((prev_stage >= ST_ATTN_QK && prev_stage <= ST_ATTN_CAST) &&
                                       (r.stage >= ST_ATTN_QK && r.stage <= ST_ATTN_CAST)) {
                                intra_attn_gap_ns += g;
                            } else {
                                other_gap_ns += g;
                            }
                        } else {
                            ++bad_ts;
                        }
                    } else if ((prev_end - ts0) >= 10000000000ull) {
                        ++bad_ts;
                    }
                }
                have_prev = true;
                prev_stage = r.stage;
                prev_layer = r.layer;
                prev_end = ts1;
            }

            const double kern_ms = static_cast<double>(kern_ns) * 1e-6;
            const double gap_ms = static_cast<double>(gap_ns) * 1e-6;
            const double span_ms = (have_prev && last_end >= first_start && (last_end - first_start) < 100000000000ull)
                ? static_cast<double>(last_end - first_start) * 1e-6
                : (kern_ms + gap_ms);

            std::fprintf(stderr,
                         "qwen4_vision[prof=gpu,%s]: %dx%d->%dx%d grid=%dx%d n_pos=%d tok=%d | total=%.1fms "
                         "cpu=%.1fms (decode=%.1f resize=%.1f patch_pos=%.1f) | gpu_wall=%.1fms span=%.1fms "
                         "kern=%.1fms gap=%.1fms (inter_layer=%.1f intra_attn=%.1f other=%.1f)",
                         wmode, src_w, src_h, w_bar, h_bar, grid_w, grid_h, n_pos, n_tokens, total_ms,
                         cpu_ms, decode_ms, resize_ms, patch_pos_ms, gpu_wall_ms, span_ms,
                         kern_ms, gap_ms, static_cast<double>(inter_gap_ns) * 1e-6,
                         static_cast<double>(intra_attn_gap_ns) * 1e-6, static_cast<double>(other_gap_ns) * 1e-6);
            if (bad_ts) std::fprintf(stderr, " bad_ts=%llu", static_cast<unsigned long long>(bad_ts));
            std::fprintf(stderr, "\n");

            for (int st = 0; st <= ST_D2H_OUT; ++st) {
                if (st_calls[st] == 0) continue;
                const double ms = static_cast<double>(st_ns[st]) * 1e-6;
                const double pct = total_ms > 0.0 ? (100.0 * ms / total_ms) : 0.0;
                if (st_flops[st] > 0.0) {
                    const double tflops = ms > 0.0 ? (st_flops[st] / (ms * 1e9)) : 0.0;
                    std::fprintf(stderr, "  %-13s calls=%4d  %7.2f ms (%5.1f%%)  %6.2f TFLOPS\n",
                                 st_name[st], st_calls[st], ms, pct, tflops);
                } else if (st_bytes[st] > 0.0) {
                    const double gbps = ms > 0.0 ? (st_bytes[st] / (ms * 1e6)) : 0.0;
                    std::fprintf(stderr, "  %-13s calls=%4d  %7.2f ms (%5.1f%%)  %6.2f GB/s\n",
                                 st_name[st], st_calls[st], ms, pct, gbps);
                } else {
                    std::fprintf(stderr, "  %-13s calls=%4d  %7.2f ms (%5.1f%%)\n",
                                 st_name[st], st_calls[st], ms, pct);
                }
            }

            if (!cq_evs.empty()) {
                uint64_t cq_ns = 0, ov_ns = 0, cq_bad = 0;
                int cq_ok = 0;
                std::vector<uint64_t> c_min(static_cast<size_t>(n_layer_), std::numeric_limits<uint64_t>::max());
                std::vector<uint64_t> c_max(static_cast<size_t>(n_layer_), 0);
                for (const auto & r : cq_evs) {
                    uint64_t cs0 = 0, cs1 = 0;
                    bool ok = true;
                    try {
                        cs0 = r.ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                        cs1 = r.ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                    } catch (...) {
                        ok = false;
                    }
                    if (!ok || cs1 < cs0 || (cs1 - cs0) >= 10000000000ull) {
                        ++cq_bad;
                        continue;
                    }
                    cq_ns += cs1 - cs0;
                    ++cq_ok;
                    if (r.layer >= 0 && r.layer < n_layer_) {
                        c_min[r.layer] = cs0;
                        c_max[r.layer] = cs1;
                    }
                    if (r.layer >= 1 && r.layer <= n_layer_ && l_max[r.layer - 1] >= l_min[r.layer - 1]) {
                        const uint64_t ov0 = std::max(cs0, l_min[r.layer - 1]);
                        const uint64_t ov1 = std::min(cs1, l_max[r.layer - 1]);
                        if (ov1 > ov0) ov_ns += (ov1 - ov0);
                    }
                }
                const double cq_ms = static_cast<double>(cq_ns) * 1e-6;
                const double cq_mib = static_cast<double>(cq_ok) * layer_bytes_ / (1024.0 * 1024.0);
                const double cq_gbps = cq_ms > 0.0
                    ? (static_cast<double>(cq_ok) * layer_bytes_ / (cq_ms * 1e6))
                    : 0.0;
                std::fprintf(stderr, "  cq_h2d        calls=%4d  %7.2f ms  %.1f MiB  %6.2f GB/s  overlap=%.2f ms",
                             cq_ok, cq_ms, cq_mib, cq_gbps, static_cast<double>(ov_ns) * 1e-6);
                if (cq_bad) std::fprintf(stderr, "  bad_ts=%llu", static_cast<unsigned long long>(cq_bad));
                std::fprintf(stderr, "\n");
                if (have_prev && !cq_bad) {
                    auto rel_ms = [&](uint64_t ts) -> double {
                        return static_cast<double>(static_cast<int64_t>(ts) - static_cast<int64_t>(first_start)) * 1e-6;
                    };
                    std::fprintf(stderr, "  timeline(ms):");
                    for (int l = 0; l < std::min(3, n_layer_); ++l) {
                        std::fprintf(stderr, " L%d q=[%.2f,%.2f],cq=[%.2f,%.2f]", l,
                                     l_max[l] >= l_min[l] ? rel_ms(l_min[l]) : -1.0,
                                     l_max[l] >= l_min[l] ? rel_ms(l_max[l]) : -1.0,
                                     c_max[l] >= c_min[l] ? rel_ms(c_min[l]) : -1.0,
                                     c_max[l] >= c_min[l] ? rel_ms(c_max[l]) : -1.0);
                    }
                    std::fprintf(stderr, "\n");
                }
            }
        } else {
            std::fprintf(stderr,
                         "qwen4_vision[prof=wall,%s]: %dx%d->%dx%d grid=%dx%d n_pos=%d tok=%d | total=%.1fms "
                         "cpu=%.1fms (decode=%.1f resize=%.1f patch_pos=%.1f) | gpu_wall=%.1fms\n",
                         wmode, src_w, src_h, w_bar, h_bar, grid_w, grid_h, n_pos, n_tokens, total_ms,
                         cpu_ms, decode_ms, resize_ms, patch_pos_ms, gpu_wall_ms);
            const int wall_order[] = {ST_W_H2D_PATCH, ST_W_WAIT, ST_W_QKV, ST_W_ATTN, ST_W_OPROJ, ST_W_FFN, ST_W_MERGER, ST_D2H_OUT};
            for (int st : wall_order) {
                if (wall_calls[st] == 0) continue;
                const double ms = wall_ms[st];
                const double pct = total_ms > 0.0 ? (100.0 * ms / total_ms) : 0.0;
                if (st_flops[st] > 0.0) {
                    const double tflops = ms > 0.0 ? (st_flops[st] / (ms * 1e9)) : 0.0;
                    std::fprintf(stderr, "  %-13s calls=%4d  %7.2f ms (%5.1f%%)  %6.2f TFLOPS\n",
                                 st_name[st], wall_calls[st], ms, pct, tflops);
                } else if (st_bytes[st] > 0.0) {
                    const double gbps = ms > 0.0 ? (st_bytes[st] / (ms * 1e6)) : 0.0;
                    std::fprintf(stderr, "  %-13s calls=%4d  %7.2f ms (%5.1f%%)  %6.2f GB/s\n",
                                 st_name[st], wall_calls[st], ms, pct, gbps);
                } else {
                    std::fprintf(stderr, "  %-13s calls=%4d  %7.2f ms (%5.1f%%)\n",
                                 st_name[st], wall_calls[st], ms, pct);
                }
            }
        }
    }

    *out_w = static_cast<uint32_t>(grid_w);
    *out_h = static_cast<uint32_t>(grid_h);
}

}  // namespace ink::qwen4
