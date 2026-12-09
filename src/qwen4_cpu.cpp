#include "qwen4_cpu.h"
#include "quant_tables.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink::qwen4 {

namespace {

// the repacked expert layouts of qwen4.cpp (lossless planes of the file's quant blocks)
constexpr uint32_t IQ3_XXSR = 2018, IQ3_SR = 2021, IQ4_XSR = 2023;
constexpr uint32_t Q4_KE = 2032, Q5_KE = 2033, Q6_KE = 2034;

[[maybe_unused]] inline void scale_min_k4(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__attribute__((target("avx2,fma,f16c"))) inline float h2f(const uint8_t * p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return _cvtsh_ss(v);
}

__attribute__((target("avx2,fma"))) inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_movehdup_ps(a));
    return _mm_cvtss_f32(a);
}

// 32 unsigned values (u8) . 32 int8: 8 int32 partial sums (lanes 0-3: values 0-15, 4-7: values 16-31)
__attribute__((target("avx2,fma"))) inline __m256i udot32(__m256i w, __m256i x) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), _mm256_set1_epi16(1));
}

// the nibbles of a Q4_KE / Q5_KE block (byte k: values k, 16 + k) as 32 bytes in value order
__attribute__((target("avx2,fma"))) inline __m256i nib32(const uint8_t * p) {
    const __m128i v = _mm_loadu_si128((const __m128i *) p);
    const __m128i m = _mm_set1_epi8(0x0F);
    return _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m), _mm_and_si128(v, m));
}

// bit i of s32 -> -1 (0xFF) if set else +1 (0x01) in byte i, for _mm256_sign_epi8
__attribute__((target("avx2,fma"))) inline __m256i sign_mask32(uint32_t s32) {
    const __m256i sh = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0);
    const __m256i bm = _mm256_set1_epi64x(0x8040201008040201ll);
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) s32), sh), bm);
    return _mm256_or_si256(_mm256_cmpeq_epi8(b, bm), _mm256_set1_epi8(1));
}

// bit i of qh -> 0x10 in byte i
__attribute__((target("avx2,fma"))) inline __m256i hibits32(uint32_t qh) {
    const __m256i sh = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0);
    const __m256i bm = _mm256_set1_epi64x(0x8040201008040201ll);
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) qh), sh), bm);
    return _mm256_and_si256(_mm256_cmpeq_epi8(b, bm), _mm256_set1_epi8(0x10));
}

// activations: int8 values with a float scale per 32 (as the GPU's: per 256 measured KL 0.013 against 0.009), int sums
// per 16 and per 32 values (the offset / min terms)
struct XK {
    const int8_t * q;
    const float * d;       // per 32
    const int16_t * bs;    // per 16
    const int16_t * bs32;  // per 32
    const float * fs;      // per 32: the sum of the float values (the min terms, exactly as the GPU's)
    const float * ds16;    // per 16: scale x the int sum (the Q6 offset terms)
};

__attribute__((target("avx2,fma"))) inline int hsum_i32(__m256i v) {
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
}
[[maybe_unused]] __attribute__((target("avx2,fma"))) inline int hsum_i32x4(__m128i a) {
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1)));
}

// the 8 six-bit scales and mins of a K-quant superblock (12 bytes) as bytes (llama.cpp's unpacking)
inline void unpack_k4(const uint8_t * q, uint8_t sc[8], uint8_t mn[8]) {
    uint32_t u[4];
    std::memcpy(u, q, 12);
    const uint32_t m1 = 0x3f3f3f3f, m2 = 0x0f0f0f0f, m3 = 0x03030303;
    u[3] = ((u[2] >> 4) & m2) | (((u[1] >> 6) & m3) << 4);
    const uint32_t ua = u[1] & m1;
    u[1] = (u[2] & m2) | (((u[0] >> 6) & m3) << 4);
    u[2] = ua;
    u[0] &= m1;
    std::memcpy(sc, u, 8);
    std::memcpy(mn, u + 2, 8);
}

// one row of a Q4_KE / Q5_KE matrix (R rows, cols values) . nt activations: out[t] += the dot product. The block
// scales go into the integer multiply-adds; one float product per 256 values.
template <bool Q5, int nt>
__attribute__((target("avx2,fma,f16c"))) void row_q45(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * nib = mat + (size_t) r * nb * 16;
    const uint8_t * qh = Q5 ? mat + (size_t) R * nb * 16 + (size_t) r * nb * 4 : nullptr;
    const uint8_t * hd = mat + (size_t) R * nb * (Q5 ? 20 : 16) + (size_t) r * nsb * 16;
    __m256 acc[nt], minv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = minv[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * h = hd + sb * 16;
        const float d = h2f(h), dm = h2f(h + 2);
        alignas(16) uint8_t sc[8], mn[8];
        unpack_k4(h + 4, sc, mn);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const size_t ib = sb * 8 + j;
            __m256i w = nib32(nib + ib * 16);
            if constexpr (Q5) {
                uint32_t hb;
                std::memcpy(&hb, qh + ib * 4, 4);
                w = _mm256_or_si256(w, hibits32(hb));
            }
            const __m256i scv = _mm256_set1_epi16((int16_t) sc[j]);
            for (int t = 0; t < nt; ++t) {
                const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                asb[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), asb[t]);
            }
        }
        const __m256 dv = _mm256_set1_ps(d);
        const __m256 mv = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) mn))), _mm256_set1_ps(dm));
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
            minv[t] = _mm256_fmadd_ps(mv, _mm256_loadu_ps(x[t].fs + sb * 8), minv[t]);
        }
    }
    float res[nt];
    for (int t = 0; t < nt; ++t) res[t] = hsum(acc[t]) - hsum(minv[t]);
    for (int t = 0; t < nt; ++t) out[t] += res[t];
}

// one row of a Q6_KE matrix: values q - 32, an int8 scale per 16 values; the 64 low and 32 high bytes of each half
// superblock loaded once for its 4 blocks
template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_q6(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nsb = cols / 256;
    const uint8_t * ql = mat + (size_t) r * nsb * 128;
    const uint8_t * qh = mat + (size_t) R * nsb * 128 + (size_t) r * nsb * 64;
    const uint8_t * ms = mat + (size_t) R * nsb * 192 + (size_t) r * nsb * 18;
    __m256 acc[nt], offv[nt];
    for (int t = 0; t < nt; ++t) acc[t] = offv[t] = _mm256_setzero_ps();
    const __m256i m4 = _mm256_set1_epi8(0x0F), m2 = _mm256_set1_epi8(0x03);
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * l0 = ql + sb * 128, * h0 = qh + sb * 64, * s = ms + sb * 18;
        const float d = h2f(s + 16);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int n = 0; n < 2; ++n) {
            const __m256i la = _mm256_loadu_si256((const __m256i *) (l0 + n * 64));
            const __m256i lb = _mm256_loadu_si256((const __m256i *) (l0 + n * 64 + 32));
            const __m256i hw = _mm256_loadu_si256((const __m256i *) (h0 + n * 32));
            const __m256i lo[4] = {_mm256_and_si256(la, m4), _mm256_and_si256(lb, m4), _mm256_and_si256(_mm256_srli_epi16(la, 4), m4),
                                   _mm256_and_si256(_mm256_srli_epi16(lb, 4), m4)};
            for (int qq = 0; qq < 4; ++qq) {
                const __m256i hi = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hw, 2 * qq), m2), 4);
                const __m256i w = _mm256_or_si256(lo[qq], hi);
                const __m256i scv = _mm256_set_m128i(_mm_set1_epi16((int16_t) (int8_t) s[n * 8 + qq * 2 + 1]),
                                                     _mm_set1_epi16((int16_t) (int8_t) s[n * 8 + qq * 2]));
                const size_t ib = sb * 8 + n * 4 + qq;
                for (int t = 0; t < nt; ++t) {
                    const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
                    asb[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w, xv), scv)), _mm256_broadcast_ss(x[t].d + ib), asb[t]);
                }
            }
        }
        // the -32 offset: 32 d sum over the 16-value groups of scale x (activation scale x int sum)
        const __m128i s8 = _mm_loadu_si128((const __m128i *) s);
        const __m256 sl = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8)), sh = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(s8, 8)));
        const __m256 dv = _mm256_set1_ps(d), d32 = _mm256_set1_ps(32.0f * d);
        for (int t = 0; t < nt; ++t) {
            acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
            const __m256 o = _mm256_fmadd_ps(sl, _mm256_loadu_ps(x[t].ds16 + sb * 16), _mm256_mul_ps(sh, _mm256_loadu_ps(x[t].ds16 + sb * 16 + 8)));
            offv[t] = _mm256_fmadd_ps(o, d32, offv[t]);
        }
    }
    float res[nt];
    for (int t = 0; t < nt; ++t) res[t] = hsum(acc[t]) - hsum(offv[t]);
    for (int t = 0; t < nt; ++t) out[t] += res[t];
}

template <int nt>
__attribute__((target("avx2,fma"))) inline void accum_u8(__m256i w, __m256i sm, float ls, size_t ib, const XK * x, __m256 * asb) {
    for (int t = 0; t < nt; ++t) {
        const __m256i xv = _mm256_loadu_si256((const __m256i *) (x[t].q + ib * 32));
        const __m256 fv = _mm256_cvtepi32_ps(udot32(w, _mm256_sign_epi8(xv, sm)));
        asb[t] = _mm256_fmadd_ps(fv, _mm256_set1_ps(ls * x[t].d[ib]), asb[t]);
    }
}

template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_iq3xxs(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * qsp = mat + (size_t) r * nb * 8;
    const uint8_t * ap = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
    const uint8_t * dp = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 2;
    __m256 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const float d = h2f(dp + sb * 2) * 0.5f;
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const size_t ib = sb * 8 + j;
            const uint8_t * qs = qsp + ib * 8;
            uint32_t a;
            std::memcpy(&a, ap + ib * 4, 4);
            uint32_t g[8], s32 = 0;
            for (int l = 0; l < 4; ++l) {
                s32 |= (uint32_t) tables::ksigns_iq2xs[(a >> (7 * l)) & 127] << (8 * l);
                g[2 * l] = tables::iq3xxs_grid[qs[2 * l]];
                g[2 * l + 1] = tables::iq3xxs_grid[qs[2 * l + 1]];
            }
            accum_u8<nt>(_mm256_loadu_si256((const __m256i *) g), sign_mask32(s32), 0.5f + (float) (a >> 28), ib, x, asb);
        }
        const __m256 dv = _mm256_set1_ps(d);
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
    }
    for (int t = 0; t < nt; ++t) out[t] += hsum(acc[t]);
}

template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_iq3s(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * qsp = mat + (size_t) r * nb * 8;
    const uint8_t * sgp = mat + (size_t) R * nb * 8 + (size_t) r * nb * 4;
    const uint8_t * mtp = mat + (size_t) R * nb * 12 + (size_t) r * nsb * 14;
    __m256 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * mt = mtp + sb * 14;
        const float d = h2f(mt + 12);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const size_t ib = sb * 8 + j;
            const uint8_t * qs = qsp + ib * 8;
            const uint32_t qh = mt[j];
            uint32_t g[8], s32;
            std::memcpy(&s32, sgp + ib * 4, 4);
            for (int l = 0; l < 4; ++l) {
                g[2 * l] = tables::iq3s_grid[qs[2 * l] | ((qh << (8 - 2 * l)) & 256)];
                g[2 * l + 1] = tables::iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
            }
            const int ls = 1 + 2 * ((mt[8 + j / 2] >> (4 * (j & 1))) & 0xF);
            accum_u8<nt>(_mm256_loadu_si256((const __m256i *) g), sign_mask32(s32), (float) ls, ib, x, asb);
        }
        const __m256 dv = _mm256_set1_ps(d);
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
    }
    for (int t = 0; t < nt; ++t) out[t] += hsum(acc[t]);
}

template <int nt>
__attribute__((target("avx2,fma,f16c"))) void row_iq4xs(const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    const size_t nb = cols / 32, nsb = cols / 256;
    const uint8_t * qsp = mat + (size_t) r * nb * 16;
    const uint8_t * mtp = mat + (size_t) R * nb * 16 + (size_t) r * nsb * 8;
    const __m128i lut128 = _mm_loadu_si128((const __m128i *) tables::kvalues_iq4nl);
    const __m256i lut = _mm256_set_m128i(lut128, lut128);
    __m256 acc[nt];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (size_t sb = 0; sb < nsb; ++sb) {
        const uint8_t * mt = mtp + sb * 8;
        const float d = h2f(mt);
        uint16_t sh;
        std::memcpy(&sh, mt + 2, 2);
        __m256 asb[nt];
        for (int t = 0; t < nt; ++t) asb[t] = _mm256_setzero_ps();
        for (int j = 0; j < 8; ++j) {
            const size_t ib = sb * 8 + j;
            const int ls = ((mt[4 + j / 2] >> (4 * (j & 1))) & 0xF) | (((sh >> (2 * j)) & 3) << 4);
            const __m256i sw = _mm256_shuffle_epi8(lut, nib32(qsp + ib * 16));
            // kvalues_iq4nl has no zeros and min is -127, so _mm256_abs_epi8 >= 1 and sw directly selects signs for xv
            accum_u8<nt>(_mm256_abs_epi8(sw), sw, (float) (ls - 32), ib, x, asb);
        }
        const __m256 dv = _mm256_set1_ps(d);
        for (int t = 0; t < nt; ++t) acc[t] = _mm256_fmadd_ps(asb[t], dv, acc[t]);
    }
    for (int t = 0; t < nt; ++t) out[t] += hsum(acc[t]);
}

template <int nt> void row_dot_t(uint32_t fmt, const uint8_t * mat, int R, int cols, int r, const XK * x, float * out) {
    if (fmt == IQ3_XXSR) row_iq3xxs<nt>(mat, R, cols, r, x, out);
    else if (fmt == IQ3_SR) row_iq3s<nt>(mat, R, cols, r, x, out);
    else if (fmt == IQ4_XSR) row_iq4xs<nt>(mat, R, cols, r, x, out);
    else if (fmt == Q4_KE) row_q45<false, nt>(mat, R, cols, r, x, out);
    else if (fmt == Q5_KE) row_q45<true, nt>(mat, R, cols, r, x, out);
    else row_q6<nt>(mat, R, cols, r, x, out);
}

void row_dot(uint32_t fmt, const uint8_t * mat, int R, int cols, int r, int nt, const XK * x, float * out) {
    switch (nt) {
        case 1: row_dot_t<1>(fmt, mat, R, cols, r, x, out); break;
        case 2: row_dot_t<2>(fmt, mat, R, cols, r, x, out); break;
        case 3: row_dot_t<3>(fmt, mat, R, cols, r, x, out); break;
        case 4: row_dot_t<4>(fmt, mat, R, cols, r, x, out); break;
        default: break;
    }
}

// n floats -> int8 with a scale per 32 and sums per 16 and per 32
__attribute__((target("avx2,fma"))) void quant_k(const float * v, int n, int8_t * q, float * d, int16_t * bs, int16_t * bs32, float * fs,
                                                 float * ds16) {
    const __m256 sgn = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < n / 32; ++b) {
        const float * vb = v + 32 * b;
        const __m256 v0 = _mm256_loadu_ps(vb), v1 = _mm256_loadu_ps(vb + 8), v2 = _mm256_loadu_ps(vb + 16), v3 = _mm256_loadu_ps(vb + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sgn, v0), _mm256_andnot_ps(sgn, v1)),
                                  _mm256_max_ps(_mm256_andnot_ps(sgn, v2), _mm256_andnot_ps(sgn, v3)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(mx), _mm256_extractf128_ps(mx, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float am = _mm_cvtss_f32(m4), dd = am / 127.0f, id = dd > 0.0f ? 1.0f / dd : 0.0f;
        d[b] = dd;
        fs[b] = hsum(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));
        const __m256 iv = _mm256_set1_ps(id);
        const __m256i a0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, iv)), a1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, iv));
        const __m256i a2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, iv)), a3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, iv));
        const int s01 = hsum_i32(_mm256_add_epi32(a0, a1)), s23 = hsum_i32(_mm256_add_epi32(a2, a3));
        bs[2 * b] = (int16_t) s01;
        bs[2 * b + 1] = (int16_t) s23;
        bs32[b] = (int16_t) (s01 + s23);
        ds16[2 * b] = dd * (float) s01;
        ds16[2 * b + 1] = dd * (float) s23;
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a0, a1), 0xD8), p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(a2, a3), 0xD8);
        const __m256i p8 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256((__m256i *) (q + 32 * b), p8);
    }
}

}  // namespace

bool CpuMoe::supports(uint32_t g, uint32_t d) {
    auto ok = [](uint32_t f) {
        return f == IQ3_XXSR || f == IQ3_SR || f == IQ4_XSR || f == Q4_KE || f == Q5_KE || f == Q6_KE;
    };
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") && ok(g) && ok(d);
}

CpuMoe::CpuMoe(int threads) {
    if (threads <= 0) threads = getenv("Q4_CPU_THREADS") ? atoi(getenv("Q4_CPU_THREADS")) : 0;
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    workers_.reserve((size_t) (threads - 1));
    for (int i = 1; i < threads; ++i) workers_.emplace_back([this, i, threads] { worker(i, threads); });
}

CpuMoe::~CpuMoe() {
    stop_.store(true, std::memory_order_seq_cst);
    gen_.fetch_add(1, std::memory_order_seq_cst);
    gen_.notify_all();
    for (auto & t : workers_) t.join();
}

void CpuMoe::worker(int tid, int nth) {
    uint32_t seen = 0;
    for (;;) {
        // spin a little (the next layer's job comes within ~0.3 ms while decoding), then sleep
        uint32_t g;
        int spins = 0;
        while ((g = gen_.load(std::memory_order_acquire)) == seen) {
            if (++spins < 400000) _mm_pause();  // ~several ms: decode layers come every ~0.3 ms
            else {
                sleeping_.fetch_add(1, std::memory_order_seq_cst);
                if (gen_.load(std::memory_order_seq_cst) == seen) gen_.wait(seen, std::memory_order_acquire);
                sleeping_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        seen = g;
        if (stop_.load(std::memory_order_acquire)) return;
        if (job_static_) {
            const int b = (int) ((int64_t) tid * job_n_ / nth);
            const int e = (int) ((int64_t) (tid + 1) * job_n_ / nth);
            if (b < e) job_(b, e);
        } else {
            for (int i; (i = next_.fetch_add(job_chunk_, std::memory_order_relaxed)) < job_n_;)
                job_(i, std::min(job_n_, i + job_chunk_));
        }
        done_.fetch_add(1, std::memory_order_release);
    }
}

void CpuMoe::parallel(int n, const std::function<void(int, int)> & fn) {
    if (n <= 0) return;
    if (workers_.empty()) {
        fn(0, n);
        return;
    }
    job_ = fn;
    job_n_ = n;
    job_chunk_ = 1;
    job_static_ = false;
    next_.store(0, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) gen_.notify_all();
    for (int i; (i = next_.fetch_add(job_chunk_, std::memory_order_relaxed)) < job_n_;)
        job_(i, std::min(job_n_, i + job_chunk_));
    while (done_.load(std::memory_order_acquire) < (int) workers_.size()) _mm_pause();
}

void CpuMoe::parallel_static(int n, const std::function<void(int, int)> & fn) {
    if (n <= 0) return;
    if (workers_.empty()) {
        fn(0, n);
        return;
    }
    const int nth = (int) workers_.size() + 1;
    job_ = fn;
    job_n_ = n;
    job_static_ = true;
    done_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0) gen_.notify_all();
    const int b = 0, e = (int) ((int64_t) n / nth);
    if (b < e) fn(b, e);
    while (done_.load(std::memory_order_acquire) < (int) workers_.size()) _mm_pause();
}

void CpuMoe::run(const Layer & L, int n, const int32_t * ids, const float * w, int ldw, int T, const float * x, float * y) {
    const int D = L.D, FF = L.FF;
    if (n <= 0) {
        std::fill(y, y + (size_t) T * D, 0.0f);
        return;
    }
    if (n > 64) throw std::runtime_error("CpuMoe: too many experts in batch");
    static const bool tprof = getenv("Q4_CPU_TPROF") != nullptr;
    const auto t_entry = std::chrono::steady_clock::now();
    // Copy routing metadata once out of pinned host memory into L1 stack arrays.
    int32_t lid[64];
    float lw[64][4];
    int tl[64][4], ntl[64];
    for (int j = 0; j < n; ++j) {
        lid[j] = ids[j];
        ntl[j] = 0;
        for (int t = 0; t < T; ++t) {
            const float wt = w[j * ldw + t];
            lw[j][t] = wt;
            if (wt != 0.0f) tl[j][ntl[j]++] = t;
        }
    }
    xq_.resize((size_t) T * D);
    xd_.resize((size_t) T * D / 32);
    xb_.resize((size_t) T * D / 16);
    xb32_.resize((size_t) T * D / 32);
    xfs_.resize((size_t) T * D / 32);
    xds_.resize((size_t) T * D / 16);
    for (int t = 0; t < T; ++t)
        quant_k(x + (size_t) t * D, D, xq_.data() + (size_t) t * D, xd_.data() + (size_t) t * D / 32,
                xb_.data() + (size_t) t * D / 16, xb32_.data() + (size_t) t * D / 32, xfs_.data() + (size_t) t * D / 32,
                xds_.data() + (size_t) t * D / 16);
    act_.resize((size_t) n * T * FF);
    static double tpre = 0, tg = 0, tq = 0, td = 0;
    static int np = 0;
    const auto p0 = std::chrono::steady_clock::now();
    // gate-up: dynamic (expert, 16 rows) chunks for contiguous DRAM streaming and load balance
    constexpr int RC = 16;
    const int gch = FF / RC;
    parallel(n * gch, [&](int b, int e) {
        for (int c = b; c < e; ++c) {
            const int j = c / gch, r0 = (c % gch) * RC, ex = lid[j], nt = ntl[j];
            const uint8_t * g = L.g + (size_t) ex * L.gs, * u = L.u + (size_t) ex * L.us;
            XK xk[4];
            for (int k = 0; k < nt; ++k) {
                const int t = tl[j][k];
                xk[k] = {xq_.data() + (size_t) t * D, xd_.data() + (size_t) t * D / 32, xb_.data() + (size_t) t * D / 16,
                         xb32_.data() + (size_t) t * D / 32, xfs_.data() + (size_t) t * D / 32, xds_.data() + (size_t) t * D / 16};
            }
            for (int r = r0; r < r0 + RC; ++r) {
                float gv[4] = {}, uv[4] = {};
                row_dot(L.gfmt, g, FF, D, r, nt, xk, gv);
                row_dot(L.gfmt, u, FF, D, r, nt, xk, uv);
                for (int k = 0; k < nt; ++k) act_[((size_t) j * T + tl[j][k]) * FF + r] = gv[k] / (1.0f + std::exp(-gv[k])) * uv[k];
            }
        }
    });
    const auto p1 = std::chrono::steady_clock::now();
    aq_.resize((size_t) n * T * FF);
    ad_.resize((size_t) n * T * FF / 32);
    ab_.resize((size_t) n * T * FF / 16);
    ab32_.resize((size_t) n * T * FF / 32);
    afs_.resize((size_t) n * T * FF / 32);
    ads_.resize((size_t) n * T * FF / 16);
    for (int j = 0; j < n; ++j)
        for (int k = 0; k < ntl[j]; ++k) {
            const size_t row = (size_t) j * T + tl[j][k];
            quant_k(act_.data() + row * FF, FF, aq_.data() + row * FF, ad_.data() + row * FF / 32, ab_.data() + row * FF / 16,
                    ab32_.data() + row * FF / 32, afs_.data() + row * FF / 32, ads_.data() + row * FF / 16);
        }
    const auto p15 = std::chrono::steady_clock::now();
    // down: 32-row chunks of the output, expert loop outside rows to reuse XK metadata across 32 rows
    constexpr int DC = 32;
    parallel(D / DC, [&](int b, int e) {
        for (int c = b; c < e; ++c) {
            const int i0 = c * DC;
            float acc[DC][4] = {};
            for (int j = 0; j < n; ++j) {
                const int nt = ntl[j];
                XK xk[4];
                for (int k = 0; k < nt; ++k) {
                    const size_t row = (size_t) j * T + tl[j][k];
                    xk[k] = {aq_.data() + row * FF, ad_.data() + row * FF / 32, ab_.data() + row * FF / 16,
                             ab32_.data() + row * FF / 32, afs_.data() + row * FF / 32, ads_.data() + row * FF / 16};
                }
                const uint8_t * dm = L.d + (size_t) lid[j] * L.ds;
                for (int ii = 0; ii < DC; ++ii) {
                    float v[4] = {};
                    row_dot(L.dfmt, dm, D, FF, i0 + ii, nt, xk, v);
                    for (int k = 0; k < nt; ++k) {
                        const int t = tl[j][k];
                        acc[ii][t] += lw[j][t] * v[k];
                    }
                }
            }
            for (int ii = 0; ii < DC; ++ii)
                for (int t = 0; t < T; ++t) y[(size_t) t * D + i0 + ii] = acc[ii][t];
        }
    });
    if (tprof) {
        const auto p2 = std::chrono::steady_clock::now();
        tpre += std::chrono::duration<double, std::micro>(p0 - t_entry).count();
        tg += std::chrono::duration<double, std::micro>(p1 - p0).count();
        tq += std::chrono::duration<double, std::micro>(p15 - p1).count();
        td += std::chrono::duration<double, std::micro>(p2 - p15).count();
        if (++np % 200 == 0) {
            std::fprintf(stderr, "cpu moe phases: pre %.1f us, gate-up %.1f us, qact %.1f us, down %.1f us\n",
                         tpre / 200, tg / 200, tq / 200, td / 200);
            tpre = tg = tq = td = 0;
        }
    }
}

void CpuMoe::run_batch(const Layer & L, int T, const float * x, int n_exp, const BatchExpert * exps, const int32_t * toks,
                       const float * wts, float * y) {
    const int D = L.D, FF = L.FF;
    if (n_exp <= 0 || T <= 0) {
        if (T > 0) std::fill(y, y + (size_t) T * D, 0.0f);
        return;
    }
    const int nth = threads();
    xq_.resize((size_t) T * D);
    xd_.resize((size_t) T * D / 32);
    xb_.resize((size_t) T * D / 16);
    xb32_.resize((size_t) T * D / 32);
    xfs_.resize((size_t) T * D / 32);
    xds_.resize((size_t) T * D / 16);
    parallel_static(T, [&](int b, int e) {
        for (int t = b; t < e; ++t)
            quant_k(x + (size_t) t * D, D, xq_.data() + (size_t) t * D, xd_.data() + (size_t) t * D / 32,
                    xb_.data() + (size_t) t * D / 16, xb32_.data() + (size_t) t * D / 32, xfs_.data() + (size_t) t * D / 32,
                    xds_.data() + (size_t) t * D / 16);
    });
    std::vector<int> order(n_exp);
    for (int i = 0; i < n_exp; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return exps[a].cnt > exps[b].cnt; });

    by_.resize((size_t) nth * T * D);
    parallel_static(nth, [&](int tid, int) {
        float * yt = by_.data() + (size_t) tid * T * D;
        std::fill(yt, yt + (size_t) T * D, 0.0f);
        alignas(32) float s_act[4 * 1024], s_ad[4 * 32], s_afs[4 * 32], s_ads[4 * 64];
        alignas(32) int8_t s_aq[4 * 1024];
        alignas(32) int16_t s_ab[4 * 64], s_ab32[4 * 32];
        std::vector<float> v_act, v_ad, v_afs, v_ads;
        std::vector<int8_t> v_aq;
        std::vector<int16_t> v_ab, v_ab32;
        float * act_p = s_act, * ad_p = s_ad, * afs_p = s_afs, * ads_p = s_ads;
        int8_t * aq_p = s_aq;
        int16_t * ab_p = s_ab, * ab32_p = s_ab32;
        if (FF > 1024) {
            v_act.resize((size_t) 4 * FF); act_p = v_act.data();
            v_ad.resize((size_t) 4 * (FF / 32)); ad_p = v_ad.data();
            v_afs.resize((size_t) 4 * (FF / 32)); afs_p = v_afs.data();
            v_ads.resize((size_t) 4 * (FF / 16)); ads_p = v_ads.data();
            v_aq.resize((size_t) 4 * FF); aq_p = v_aq.data();
            v_ab.resize((size_t) 4 * (FF / 16)); ab_p = v_ab.data();
            v_ab32.resize((size_t) 4 * (FF / 32)); ab32_p = v_ab32.data();
        }
        for (int blk = 0; blk * nth < n_exp; ++blk) {
            const int oi = blk * nth + ((blk & 1) ? (nth - 1 - tid) : tid);
            if (oi >= n_exp) break;
            const BatchExpert & be = exps[order[oi]];
            const uint8_t * gm = L.g + (size_t) be.expert * L.gs;
            const uint8_t * um = L.u + (size_t) be.expert * L.us;
            const uint8_t * dm = L.d + (size_t) be.expert * L.ds;
            for (int b = 0; b < be.cnt; b += 4) {
                const int nt = std::min(4, be.cnt - b);
                int tidx[4] = {};
                float tw[4] = {};
                XK xk[4];
                for (int k = 0; k < nt; ++k) {
                    const int t = toks[be.off + b + k];
                    tidx[k] = t;
                    tw[k] = wts[be.off + b + k];
                    xk[k] = {xq_.data() + (size_t) t * D, xd_.data() + (size_t) t * D / 32, xb_.data() + (size_t) t * D / 16,
                             xb32_.data() + (size_t) t * D / 32, xfs_.data() + (size_t) t * D / 32, xds_.data() + (size_t) t * D / 16};
                }
                for (int r = 0; r < FF; ++r) {
                    float gv[4] = {}, uv[4] = {};
                    row_dot(L.gfmt, gm, FF, D, r, nt, xk, gv);
                    row_dot(L.gfmt, um, FF, D, r, nt, xk, uv);
                    for (int k = 0; k < nt; ++k) act_p[(size_t) k * FF + r] = (gv[k] / (1.0f + std::exp(-gv[k]))) * uv[k];
                }
                XK axk[4];
                for (int k = 0; k < nt; ++k) {
                    quant_k(act_p + (size_t) k * FF, FF, aq_p + (size_t) k * FF, ad_p + (size_t) k * (FF / 32),
                            ab_p + (size_t) k * (FF / 16), ab32_p + (size_t) k * (FF / 32), afs_p + (size_t) k * (FF / 32),
                            ads_p + (size_t) k * (FF / 16));
                    axk[k] = {aq_p + (size_t) k * FF, ad_p + (size_t) k * (FF / 32), ab_p + (size_t) k * (FF / 16),
                              ab32_p + (size_t) k * (FF / 32), afs_p + (size_t) k * (FF / 32), ads_p + (size_t) k * (FF / 16)};
                }
                for (int r = 0; r < D; ++r) {
                    float dv[4] = {};
                    row_dot(L.dfmt, dm, D, FF, r, nt, axk, dv);
                    for (int k = 0; k < nt; ++k) yt[(size_t) tidx[k] * D + r] += tw[k] * dv[k];
                }
            }
        }
    });
    parallel_static(T, [&](int b, int e) {
        for (int t = b; t < e; ++t) {
            float * dst = y + (size_t) t * D;
            const float * src0 = by_.data() + (size_t) t * D;
            std::copy(src0, src0 + D, dst);
            for (int tid = 1; tid < nth; ++tid) {
                const float * srct = by_.data() + ((size_t) tid * T + t) * D;
                for (int i = 0; i < D; ++i) dst[i] += srct[i];
            }
        }
    });
}

}  // namespace ink::qwen4
