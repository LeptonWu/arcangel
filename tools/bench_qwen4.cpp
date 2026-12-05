// bench-qwen4 MODEL-00001-of-00002.gguf [N_DECODE] [PROMPT_TOKENS] : decode speed of the Qwen4 engine
#include "device.h"
#include "qwen4.h"

#include <chrono>
#include <cmath>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL-00001-of-00002.gguf [N_DECODE] [PROMPT_TOKENS]\n", argv[0]);
        return 2;
    }
    const int n_dec = argc > 2 ? std::atoi(argv[2]) : 32;
    int n_prompt = argc > 3 ? std::atoi(argv[3]) : 16;
    sycl::queue q = ink::make_queue(getenv("Q4_KPROF") != nullptr);
    auto t0 = std::chrono::steady_clock::now();
    ink::qwen4::Model m(q, argv[1]);
    std::printf("loaded in %.1f s: %.2f GiB VRAM, %.2f GiB host\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), m.device_bytes / 1073741824.0,
                m.host_bytes / 1073741824.0);
    // Q4_CTX: the engine's context (the server's 98304 sizes the K/V cache and so the expert cache); Q4_KV its bits
    const int n_ctx = getenv("Q4_CTX") ? std::atoi(getenv("Q4_CTX")) : n_prompt + n_dec + 16;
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
