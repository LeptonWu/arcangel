// bench-qwen4 MODEL-00001-of-00002.gguf [N_DECODE] [PROMPT_TOKENS] : decode speed of the Qwen4 engine
#include "device.h"
#include "qwen4.h"
#include "sample.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <numeric>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

int run_sample_test(sycl::queue & q) {
    constexpr int V = 248320, MAX_N = 4, WORDS = (V + 31) / 32;
    float * d_logits = sycl::malloc_device<float>((size_t) MAX_N * V, q);
    int32_t * d_toks = sycl::malloc_device<int32_t>(MAX_N, q);
    int32_t * d_io = sycl::malloc_device<int32_t>(4, q);
    uint32_t * d_scr = sycl::malloc_device<uint32_t>(ink::sample_topk_topp_scratch_u32(MAX_N), q);
    uint32_t * d_seen = sycl::malloc_device<uint32_t>(WORDS, q);
    if (!d_logits || !d_toks || !d_io || !d_scr || !d_seen) {
        std::fprintf(stderr, "Q4_SAMPLE_TEST: device allocation failed\n");
        return 1;
    }

    auto cpu_ref = [&](const std::vector<float> & logits, int n, const std::vector<int32_t> & toks, float inv_t, float top_p, int top_k,
                       uint64_t seed) -> std::array<int32_t, 2> {
        constexpr int W = 512;
        const int K = (top_k > 0 && top_k < W) ? top_k : W;
        std::vector<int32_t> idx(V);
        for (int r = 0; r < n; ++r) {
            const float * l = logits.data() + (size_t) r * V;
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                              [&](int32_t a, int32_t b) { return l[a] != l[b] ? l[a] > l[b] : a < b; });
            const float v0 = l[idx[0]], cut = v0 - 16.0f / inv_t;
            int total_in = 0;
            for (int i = 0; i < V; ++i)
                if (l[i] >= cut) ++total_in;
            int keep = K;
            if (top_k == 0 && total_in <= W && total_in >= 1) keep = total_in;
            std::vector<float> probs(keep);
            float su = 0.0f;
            for (int j = 0; j < keep; ++j) {
                probs[j] = std::exp((l[idx[j]] - v0) * inv_t);
                su += probs[j];
            }
            const float inv_su = su > 0.0f ? 1.0f / su : 0.0f;
            for (int j = 0; j < keep; ++j) probs[j] *= inv_su;
            if (top_p > 0.0f && top_p < 1.0f) {
                float cum = 0.0f;
                int pk = keep;
                for (int j = 0; j < keep; ++j) {
                    cum += probs[j];
                    if (cum >= top_p) {
                        pk = j + 1;
                        break;
                    }
                }
                keep = pk;
                const float inv_cum = cum > 0.0f ? 1.0f / cum : 0.0f;
                for (int j = 0; j < keep; ++j) probs[j] *= inv_cum;
            }
            auto sample_cand = [&](float u) {
                float acc = 0.0f;
                int32_t res = idx[0];
                for (int j = 0; j < keep; ++j) {
                    if (probs[j] > 0.0f) res = idx[j];
                    acc += probs[j];
                    if (acc >= u) return idx[j];
                }
                return res;
            };
            if (r + 1 < n) {
                const int32_t d = toks[r + 1];
                int dpos = -1;
                for (int j = 0; j < keep; ++j)
                    if (idx[j] == d) { dpos = j; break; }
                const float pd = dpos >= 0 ? probs[dpos] : 0.0f;
                if (!(ink::sample_rng_u(seed, (uint32_t) r, 0xFFFFFFFFu) < pd)) {
                    if (dpos >= 0) probs[dpos] = 0.0f;
                    float rem = 0.0f;
                    for (int j = 0; j < keep; ++j) rem += probs[j];
                    int32_t sampled = idx[0];
                    if (rem > 0.0f) {
                        const float inv_rem = 1.0f / rem;
                        for (int j = 0; j < keep; ++j) probs[j] *= inv_rem;
                        sampled = sample_cand(ink::sample_rng_u(seed, (uint32_t) r, 0xFFFFFFFEu));
                    }
                    return {r, sampled};
                }
            } else {
                return {n - 1, sample_cand(ink::sample_rng_u(seed, (uint32_t) r, 0xFFFFFFFEu))};
            }
        }
        return {n - 1, idx[0]};
    };

    auto make_logits = [&](int n, int mode) {
        std::vector<float> h((size_t) n * V, -25.0f);
        for (int r = 0; r < n; ++r) {
            float * l = h.data() + (size_t) r * V;
            if (mode == 0) {  // peaked
                for (int i = 0; i < V; ++i) l[i] = -18.0f + (float) ((i * 73 + r * 17) % 100) * 0.05f;
                l[100 + r] = 12.0f;
                l[500 + r] = 11.4f;
                l[1200 + r] = 10.9f;
            } else if (mode == 1) {  // wide flat (>5000 logits in [M-11.2, M])
                for (int i = 0; i < V; ++i) {
                    const uint32_t z = (uint32_t) i * 2654435761u + (uint32_t) r * 97u;
                    l[i] = (i % 37 == 0) ? 10.0f - (float) (z & 255) * 0.03f : -20.0f;
                }
                l[2000 + r * 3] = 10.0f;
            } else if (mode == 2) {  // all-equal tied logits -> fallback mode 1
                std::fill(l, l + V, 3.25f);
            } else if (mode == 3) {  // few close logits within M - span, rest very negative -> fallback when top_k=40
                std::fill(l, l + V, -100.0f);
                for (int k = 0; k < 5; ++k) l[1000 + k * 777 + r] = 5.0f - 0.2f * k;
            } else if (mode == 4) {  // real peaked code_topp_topk: M=28, 8 in [16.8,28], 2000 in [4,16.8], rest [-15,4]
                for (int i = 0; i < V; ++i) l[i] = -15.0f + (float) ((i * 131 + r * 19) % 1900) * 0.01f;
                for (int k = 0; k < 2000; ++k) l[(k * 121 + 17 + r * 7) % V] = 4.0f + (float) (k % 128) * 0.1f;
                for (int k = 0; k < 7; ++k) l[500 + k * 911 + r] = 17.5f + (float) k * 0.8f;
                l[300 + r * 5] = 28.0f;
            }
        }
        return h;
    };

    struct Case { const char * name; int n; int lmode; float temp; float top_p; int top_k; uint64_t seed; int32_t draft1; };
    const Case cases[] = {
        {"peaked_n1", 1, 0, 0.7f, 0.95f, 40, 0x123456789abcdef0ull, 0},
        {"wide_flat_n2_accept", 2, 1, 0.7f, 0.95f, 40, 0x1122334455667788ull, 2000},
        {"wide_flat_n2_reject", 2, 1, 0.7f, 0.95f, 40, 0x1122334455667788ull, 42},
        {"topk0_topp09_n2", 2, 0, 0.7f, 0.90f, 0, 0x9988776655443322ull, 100},
        {"topk512_wide_n4", 4, 1, 1.0f, 0.95f, 512, 0xfedcba9876543210ull, 2000},
        {"all_tied_n2", 2, 2, 0.7f, 0.95f, 40, 0x0102030405060708ull, 0},
        {"sharp_n1", 1, 0, 0.05f, 0.95f, 40, 0xaabbccddeeff0011ull, 0},
        {"few_close_n1", 1, 3, 0.7f, 0.95f, 40, 0x55aa55aa55aa55aaull, 0},
        {"topk1_greedy_n2", 2, 0, 0.7f, 1.0f, 1, 0xdeadbeefcafebabeull, 99},
        {"real_code_top20", 2, 4, 0.7f, 0.95f, 20, 0x2468ace013579bdfull, 300},
    };

    for (const auto & tc : cases) {
        auto hlog = make_logits(tc.n, tc.lmode);
        std::vector<int32_t> toks(tc.n, 0);
        if (tc.n > 1) toks[1] = tc.draft1;
        q.memcpy(d_logits, hlog.data(), (size_t) tc.n * V * sizeof(float));
        q.memcpy(d_toks, toks.data(), (size_t) tc.n * sizeof(int32_t)).wait();

        const float inv_t = 1.0f / tc.temp;
        auto ref = cpu_ref(hlog, tc.n, toks, inv_t, tc.top_p, tc.top_k, tc.seed);

        int32_t out_par[2] = {-1, -1}, out_seq[2] = {-1, -1};
        ink::sample_topk_topp(q, d_logits, V, tc.n, d_toks, inv_t, tc.top_p, tc.top_k, tc.seed, d_io, d_scr);
        q.memcpy(out_par, d_io, sizeof(out_par)).wait();
        ink::sample_topk_topp(q, d_logits, V, tc.n, d_toks, inv_t, tc.top_p, tc.top_k, tc.seed, d_io, nullptr);
        q.memcpy(out_seq, d_io, sizeof(out_seq)).wait();

        if (out_par[0] != ref[0] || out_par[1] != ref[1] || out_seq[0] != ref[0] || out_seq[1] != ref[1]) {
            std::fprintf(stderr, "Q4_SAMPLE_TEST MISMATCH %s: ref=(%d,%d) seq=(%d,%d) par=(%d,%d)\n", tc.name, ref[0], ref[1],
                         out_seq[0], out_seq[1], out_par[0], out_par[1]);
            return 1;
        }
        std::printf("sample_test %-20s OK (row=%d, tok=%d)\n", tc.name, out_par[0], out_par[1]);
        std::fflush(stdout);
    }

    struct PenCase {
        const char * name;
        int n;
        int lmode;
        float temp;
        float top_p;
        int top_k;
        float pen;
        uint64_t seed;
        bool use_seen;
        bool use_ptr;
        int32_t tok_scalar;
        std::vector<int32_t> seen_toks;
        std::vector<int32_t> toks;
    };
    const PenCase pen_cases[] = {
        {"pen_n1_seen_and_tok", 1, 0, 0.7f, 0.80f, 20, 1.5f, 0x123456789abcdef0ull, true, false, 100, {100, 500}, {100}},
        {"pen_n4_nonthink", 4, 0, 0.7f, 0.80f, 20, 1.5f, 0xfedcba9876543210ull, true, true, -1, {500, 1200}, {100, 501, 100, 1201}},
        {"pen_n2_empty_seen", 2, 4, 0.7f, 0.80f, 20, 1.5f, 0x2468ace013579bdfull, false, true, -1, {}, {300, 300}},
    };
    for (const auto & pc : pen_cases) {
        auto hlog = make_logits(pc.n, pc.lmode);
        auto hlog_pen = hlog;
        std::vector<uint32_t> hseen(WORDS, 0u);
        if (pc.use_seen) {
            for (int32_t sv : pc.seen_toks)
                if (sv >= 0 && sv < V) hseen[(size_t) (sv >> 5)] |= 1u << (sv & 31);
            q.memcpy(d_seen, hseen.data(), (size_t) WORDS * sizeof(uint32_t));
        }
        for (int r = 0; r < pc.n; ++r) {
            float * row = hlog_pen.data() + (size_t) r * V;
            std::vector<bool> sub(V, false);
            if (pc.use_seen) {
                for (int32_t sv : pc.seen_toks)
                    if (sv >= 0 && sv < V && !sub[sv]) { row[sv] -= pc.pen; sub[sv] = true; }
            }
            for (int j = 0; j <= r; ++j) {
                const int32_t tv = pc.use_ptr ? pc.toks[j] : pc.tok_scalar;
                if (tv >= 0 && tv < V && !sub[tv]) { row[tv] -= pc.pen; sub[tv] = true; }
            }
        }
        q.memcpy(d_logits, hlog.data(), (size_t) pc.n * V * sizeof(float));
        q.memcpy(d_toks, pc.toks.data(), (size_t) pc.n * sizeof(int32_t)).wait();

        const float inv_t = 1.0f / pc.temp;
        auto ref = cpu_ref(hlog_pen, pc.n, pc.toks, inv_t, pc.top_p, pc.top_k, pc.seed);

        ink::sample_apply_presence_penalty(q, d_logits, V, pc.n, pc.use_ptr ? d_toks : nullptr, pc.tok_scalar,
                                           pc.use_seen ? d_seen : nullptr, pc.pen);
        int32_t out_par[2] = {-1, -1}, out_seq[2] = {-1, -1};
        ink::sample_topk_topp(q, d_logits, V, pc.n, d_toks, inv_t, pc.top_p, pc.top_k, pc.seed, d_io, d_scr);
        q.memcpy(out_par, d_io, sizeof(out_par)).wait();
        ink::sample_topk_topp(q, d_logits, V, pc.n, d_toks, inv_t, pc.top_p, pc.top_k, pc.seed, d_io, nullptr);
        q.memcpy(out_seq, d_io, sizeof(out_seq)).wait();

        if (out_par[0] != ref[0] || out_par[1] != ref[1] || out_seq[0] != ref[0] || out_seq[1] != ref[1]) {
            std::fprintf(stderr, "Q4_SAMPLE_TEST PEN MISMATCH %s: ref=(%d,%d) seq=(%d,%d) par=(%d,%d)\n", pc.name, ref[0], ref[1],
                         out_seq[0], out_seq[1], out_par[0], out_par[1]);
            return 1;
        }
        std::printf("sample_test %-20s OK (row=%d, tok=%d)\n", pc.name, out_par[0], out_par[1]);
        std::fflush(stdout);
    }

    auto bench_mode = [&](const char * label, int lmode, int top_k, int32_t draft1) {
        auto hbench = make_logits(2, lmode);
        std::vector<int32_t> btoks{0, draft1};
        q.memcpy(d_logits, hbench.data(), (size_t) 2 * V * sizeof(float));
        q.memcpy(d_toks, btoks.data(), 2 * sizeof(int32_t)).wait();
        for (int i = 0; i < 5; ++i)
            ink::sample_topk_topp(q, d_logits, V, 2, d_toks, 1.0f / 0.7f, 0.95f, top_k, 0x1122334455667788ull, d_io, d_scr);
        q.wait();
        const auto b0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i)
            ink::sample_topk_topp(q, d_logits, V, 2, d_toks, 1.0f / 0.7f, 0.95f, top_k, 0x1122334455667788ull + (uint64_t) i, d_io, d_scr);
        q.wait();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count() / 100.0;
        std::printf("sample_topk_topp latency (%s): %.3f ms/call\n", label, ms);
        return ms;
    };
    bench_mode("wide_flat", 1, 40, 42);
    const double real_ms = bench_mode("real_code_top20", 4, 20, 300);
    if (real_ms > 1.0) {
        std::fprintf(stderr, "Q4_SAMPLE_TEST FAILED: real_code_top20 latency %.3f ms/call > 1.0 ms\n", real_ms);
        return 1;
    }

    sycl::free(d_logits, q);
    sycl::free(d_toks, q);
    sycl::free(d_io, q);
    sycl::free(d_scr, q);
    sycl::free(d_seen, q);
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    const bool sample_test = getenv("Q4_SAMPLE_TEST") != nullptr;
    if (argc < 2 && !sample_test) {
        std::fprintf(stderr, "usage: %s MODEL-00001-of-00002.gguf [N_DECODE] [PROMPT_TOKENS]\n", argv[0]);
        return 2;
    }
    const int n_dec = argc > 2 ? std::atoi(argv[2]) : 32;
    int n_prompt = argc > 3 ? std::atoi(argv[3]) : 16;
    sycl::queue q = ink::make_queue(getenv("Q4_KPROF") != nullptr);
    if (sample_test) return run_sample_test(q);
    auto t0 = std::chrono::steady_clock::now();
    // Q4_CTX: the engine's context (the server's 98304 sizes the K/V cache and so the expert cache); Q4_KV its bits
    const int n_ctx = getenv("Q4_CTX") ? std::atoi(getenv("Q4_CTX")) : n_prompt + n_dec + 16;
    ink::qwen4::Model m(q, argv[1], n_ctx);
    std::printf("loaded in %.1f s: %.2f GiB VRAM, %.2f GiB host\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m.device_bytes / 1073741824.0,
                m.host_bytes / 1073741824.0);
    ink::qwen4::Engine eng(q, m, n_ctx);
    int pos = 0, tok = 760;
    std::vector<int32_t> prompt(n_prompt);
    for (int i = 0; i < n_prompt; ++i) prompt[i] = 1000 + (int32_t) ((i * 7919ull) % 150000);
    if (const char * pf = getenv("Q4_PROMPT_TOKENS")) {  // token ids (whitespace separated), e.g. a ref dump's tokens.txt
        std::ifstream f(pf);
        prompt.clear();
        for (int t; f >> t && (int) prompt.size() < n_prompt;) prompt.push_back(t);
        n_prompt = (int) prompt.size();
    }
    auto argmax = [](const float * v, size_t n) {
        size_t b = 0;
        for (size_t i = 1; i < n; ++i) if (v[i] > v[b]) b = i;
        return (int32_t) b;
    };
    if (const char * vc = getenv("Q4_VCHECK")) {  // verify batches of T forced tokens against single steps (logits)
        const int T = atoi(vc);
        const size_t V = eng.hp().n_vocab;
        eng.reset();
        auto lg = eng.prefill(prompt, 0);
        std::vector<int32_t> seq;
        std::vector<std::vector<float>> ref;
        int y = argmax(lg.data(), V), p = n_prompt;
        for (int i = 0; i < n_dec; ++i) {
            seq.push_back(y);
            ref.push_back(eng.step(y, p++));
            y = argmax(ref.back().data(), V);
        }
        eng.reset();
        eng.prefill(prompt, 0);
        p = n_prompt;
        double maxd = 0;
        int same = 0, n = 0;
        double tv = 0;
        int nv = 0;
        for (int i = 0; i + T <= n_dec; i += T) {
            std::vector<int32_t> b(seq.begin() + i, seq.begin() + i + T);
            const auto tv0 = std::chrono::steady_clock::now();
            const auto & vl = eng.verify(b, p);
            if (i > 0) {
                tv += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                ++nv;
            }
            for (int t = 0; t < T; ++t) {
                double d = 0;
                for (size_t v = 0; v < V; ++v) d = std::max(d, (double) std::fabs(vl[t * V + v] - ref[i + t][v]));
                maxd = std::max(maxd, d);
                same += argmax(vl.data() + t * V, V) == argmax(ref[i + t].data(), V);
                ++n;
                if (getenv("Q4_VCHECK_V")) std::printf("pos %d: max |d| %.3g\n", p + t, d);
            }
            eng.commit(T);
            p += T;
            eng.draft(seq[i + T - 1], p, 1);  // keep the MTP catch-up flow as in spec decoding
        }
        std::printf("vcheck T=%d: %d rows, same argmax %d, max |logit diff| %.4g; verify %.2f ms\n", T, n, same, maxd, tv / std::max(1, nv));
        return 0;
    }
    if (getenv("Q4_DACC")) {  // MTP draft accuracy along the plain greedy sequence (forced 2-token checks)
        const size_t V = eng.hp().n_vocab;
        eng.reset();
        auto lg = eng.prefill(prompt, 0);
        std::vector<int32_t> seq;
        int y = argmax(lg.data(), V), p = n_prompt;
        for (int i = 0; i <= n_dec; ++i) {
            seq.push_back(y);
            y = eng.step_argmax(y, p++);
        }
        eng.reset();
        eng.prefill(prompt, 0);
        p = n_prompt;
        int hit = 0, n = 0;
        for (int i = 0; i + 1 < n_dec; i += 2) {
            const std::vector<int32_t> d = eng.draft(seq[i], p, 1);
            hit += d[0] == seq[i + 1];
            ++n;
            eng.verify({seq[i], seq[i + 1]}, p);
            eng.commit(2);
            p += 2;
        }
        std::printf("dacc: %d of %d drafts match the greedy sequence (%.1f%%)\n", hit, n, 100.0 * hit / n);
        return 0;
    }
    if (const char * sk = getenv("Q4_SPEC")) {  // greedy speculative decoding with k MTP drafts, checked against plain greedy
        const int k = atoi(sk);
        const size_t V = eng.hp().n_vocab;
        std::vector<int32_t> ref, got;
        if (!getenv("Q4_SPEC_NOREF")) {
            eng.reset();
            auto lg = eng.prefill(prompt, 0);
            int y = argmax(lg.data(), V), p = n_prompt;
            const auto r0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n_dec; ++i) {
                ref.push_back(y);
                const auto & l2 = eng.step(y, p++);
                y = argmax(l2.data(), V);
            }
            const double rs = std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
            std::printf("plain greedy: %d tokens, %.2f tok/s\n", n_dec, n_dec / rs);
        }
        if (getenv("Q4_SPEC_WARM")) {  // JIT the verify / draft kernels outside the timing
            eng.reset();
            auto lw = eng.prefill(prompt, 0);
            int yw = argmax(lw.data(), V);
            std::vector<int32_t> dw = eng.draft(yw, n_prompt, k);
            std::vector<int32_t> bw{yw};
            bw.insert(bw.end(), dw.begin(), dw.end());
            eng.verify(bw, n_prompt);
            eng.commit(1);
        }
        eng.reset();
        auto lg = eng.prefill(prompt, 0);
        int y = argmax(lg.data(), V), p = n_prompt;
        long rounds = 0, acc_total = 0;
        double tver = 0, tdr = 0;
        const auto s0 = std::chrono::steady_clock::now();
        std::vector<int32_t> d = eng.draft(y, p, k);
        while ((int) got.size() < n_dec) {
            std::vector<int32_t> batch{y};
            batch.insert(batch.end(), d.begin(), d.end());
            const auto tv0 = std::chrono::steady_clock::now();
            const auto vam = eng.verify_argmax(batch, p);
            tver += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            int a = 0;
            while (a < k && vam[a] == d[a]) ++a;
            const int yn = vam[a];
            eng.commit(a + 1);
            for (int i = 0; i <= a; ++i) got.push_back(batch[i]);
            p += a + 1;
            ++rounds;
            acc_total += a;
            y = yn;
            const auto td0 = std::chrono::steady_clock::now();
            d = eng.draft(y, p, k);
            tdr += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        }
        const double ss = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
        int same = 0;
        while (same < (int) std::min(ref.size(), got.size()) && ref[same] == got[same]) ++same;
        std::printf("spec k=%d: %zu tokens in %.2f s, %.2f tok/s, %.2f accepted drafts a round (%.0f%%), %ld rounds; "
                    "matches plain greedy for the first %d tokens\n",
                    k, got.size(), ss, got.size() / ss, (double) acc_total / rounds, 100.0 * acc_total / (rounds * k), rounds, same);
        std::printf("per round: verify %.2f ms, draft %.2f ms\n", tver / rounds, tdr / rounds);
        if (getenv("Q4_CACHECHECK")) eng.check_cache();
        if (getenv("Q4_SPEC_PRINT")) {
            std::printf("ref:");
            for (int i = 0; i < (int) std::min<size_t>(ref.size(), 128); ++i) std::printf(" %d", ref[i]);
            std::printf("\ngot:");
            for (int i = 0; i < (int) std::min<size_t>(got.size(), 128); ++i) std::printf(" %d", got[i]);
            std::printf("\n");
        }
        return 0;
    }
    if (getenv("Q4_STEP_PROMPT")) {
        for (int i = 0; i < n_prompt; ++i) eng.step(prompt[i], pos++);
    } else if (n_prompt > 0) {
        if (n_prompt >= 64) {  // warm the kernels (JIT) on a short prompt, then reset
            eng.prefill(std::vector<int32_t>(prompt.begin(), prompt.begin() + 32), 0);
            eng.reset();
        }
        const auto p0 = std::chrono::steady_clock::now();
        eng.prefill(prompt, 0);
        const double ps = std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
        std::printf("prompt: %d tokens in %.2f s, %.1f tok/s\n", n_prompt, ps, n_prompt / ps);
        pos = n_prompt;
    }
    eng.step(tok, pos++);
    t0 = std::chrono::steady_clock::now();
    static const bool am = getenv("Q4_BENCH_LOGITS") == nullptr;  // default: the greedy entry point (no logits copy)
    std::vector<int32_t> out;
    for (int i = 0; i < n_dec; ++i) {
        if (am) {
            tok = eng.step_argmax(tok, pos++);
            out.push_back(tok);
            continue;
        }
        const auto & lg = eng.step(tok, pos++);
        int b = 0;
        for (int v = 1; v < (int) lg.size(); ++v) if (lg[v] > lg[b]) b = v;
        tok = b;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("decode: %d tokens, %.2f ms/token, %.2f tok/s\n", n_dec, 1000 * s / n_dec, n_dec / s);
    if (!out.empty()) {  // the greedy sequence's fingerprint: same tokens, same hash (compare kernel changes)
        uint64_t hsh = 1469598103934665603ull;
        for (int32_t t : out) hsh = (hsh ^ (uint32_t) t) * 1099511628211ull;
        std::printf("tokens: hash %016llx, first", (unsigned long long) hsh);
        for (int i = 0; i < (int) std::min<size_t>(out.size(), 12); ++i) std::printf(" %d", out[i]);
        std::printf("\n");
    }
    if (getenv("Q4_CACHECHECK")) eng.check_cache();
    std::printf("free VRAM after the run: %.0f MiB\n", ink::describe(q.get_device()).free_bytes / 1048576.0);
}
