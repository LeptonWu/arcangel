// C API for the serving layer (server/inkling_server.py via ctypes): one engine per handle, prompt and
// decode calls returning logits, and prompt-cache snapshots. Errors return a negative value; ink_error()
// says why.
#include "device.h"
#ifndef INK_QWEN4_ONLY
#include "dflash2.h"
#include "dspark.h"
#include "fast.h"
#include "model.h"
#include "tp_engine.h"
#endif
#include "gguf_file.h"
#include "qwen4.h"
#ifdef INK_HAS_QWEN4_VISION_GPU
#include "qwen4_vision.h"
#endif

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <string>

namespace {

struct Handle {
    std::unique_ptr<ink::GgufFile> file;
    std::optional<sycl::queue> q;
#ifndef INK_QWEN4_ONLY
    std::unique_ptr<ink::Model> own_model;
    std::unique_ptr<ink::FastEngine> own_eng;
    // tensor parallel (ARCANGEL_TP=2, experimental): eng / model are the lead shard's, tp drives both shards
    std::unique_ptr<ink::TpEngine> tp;
    const ink::Model * model = nullptr;
    ink::FastEngine * eng = nullptr;
    std::map<int, ink::FastEngine::Snapshot> snaps;
    std::map<int, ink::FastEngine::Snapshot> snaps1;  // tensor parallel: shard 1's half of each snapshot
    std::unique_ptr<ink::GgufFile> dspark_file;
    std::unique_ptr<ink::DsparkModel> dspark_model;
    std::unique_ptr<ink::DsparkEngine> dspark;
    std::map<int, ink::DsparkEngine::Snapshot> dspark_snaps;
    std::unique_ptr<ink::Dflash2Model> dflash2_model;
    std::unique_ptr<ink::Dflash2Engine> dflash2;
    std::map<int, ink::Dflash2Engine::Snapshot> dflash2_snaps;
#endif
    // Qwen4 (GGUF architecture qwen4exp): its own model and engine (src/qwen4.h); eng stays null
    std::unique_ptr<ink::qwen4::Model> q4m;
    std::unique_ptr<ink::qwen4::Engine> q4;
#ifdef INK_HAS_QWEN4_VISION_GPU
    std::unique_ptr<ink::qwen4::VisionEncoder> q4v;
#endif
};

#ifdef INK_HAS_QWEN4_VISION_GPU
struct StandaloneVision {
    sycl::queue q;
    std::unique_ptr<ink::qwen4::VisionEncoder> enc;
    StandaloneVision(const char * mmproj) : q(ink::make_queue()) {
        enc = std::make_unique<ink::qwen4::VisionEncoder>(q, mmproj);
    }
};
#endif

#ifndef INK_QWEN4_ONLY
int32_t argmax_of(const float * v, size_t n) {
    size_t b = 0;
    for (size_t i = 1; i < n; ++i)
        if (v[i] > v[b]) b = i;
    return (int32_t) b;
}

// times a decode call for the DFlash2 check-size policy (what a step or a check of n tokens costs here)
struct CostTimer {
    ink::Dflash2Engine * d;
    int n;    // tokens in the call (1 = a decode step)
    int pos;  // where it runs
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    ~CostTimer() {
        if (!d || n > 8) return;  // the drafter's checks are at most 8 tokens (longer ones: copy drafts)
        const float ms = std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - t0).count();
        d->note_cost(n == 1 ? ink::Dflash2Engine::STEP : n == 2 ? ink::Dflash2Engine::CHECK2
                     : n <= 4 ? ink::Dflash2Engine::CHECK4 : ink::Dflash2Engine::CHECK8, ms, pos);
    }
};
#endif

thread_local std::string g_error;

template <typename F> int guarded(F && f) {
    try {
        return f();
    } catch (const std::exception & e) {
        g_error = e.what();
        return -1;
    }
}

}  // namespace

extern "C" {

const char * ink_error() { return g_error.c_str(); }

void * ink_open(const char * path, int n_ctx, int prompt_chunk, int kv_bits) {
    try {
        auto h = std::make_unique<Handle>();
        h->file = std::make_unique<ink::GgufFile>(path);
        if (h->file->find("general.architecture") && h->file->get("general.architecture").s == "qwen4exp") {
            h->file.reset();  // the Qwen4 model maps both shards itself
            h->q.emplace(ink::make_queue());
            h->q4m = std::make_unique<ink::qwen4::Model>(*h->q, path, n_ctx, kv_bits);
            h->q4 = std::make_unique<ink::qwen4::Engine>(*h->q, *h->q4m, n_ctx, prompt_chunk, kv_bits == 8 || kv_bits == 4 ? kv_bits : 16);
            return h.release();
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY (only qwen4exp models are supported)");
#else
        const char * tpe = getenv("ARCANGEL_TP");
        if (tpe && std::string(tpe) != "0" && std::string(tpe) != "1" && *tpe) {
            if (std::string(tpe) != "2") throw std::runtime_error("ARCANGEL_TP: only 2 cards are supported");
            // ARCANGEL_TP_DEVS=a,b (default: tp_pick_devices; "0,0" = both shards on one card, a test mode)
            // for host-synchronised exchanges (debugging)
            const char * de = getenv("ARCANGEL_TP_DEVS");
            std::vector<int> devs;
            if (de && *de) {
                const std::string ds = de;
                const size_t comma = ds.find(',');
                if (comma == std::string::npos) throw std::runtime_error("ARCANGEL_TP_DEVS: two devices, e.g. 0,1");
                devs = {std::atoi(ds.substr(0, comma).c_str()), std::atoi(ds.substr(comma + 1).c_str())};
            } else {
                devs = ink::tp_pick_devices();
            }
            h->tp = std::make_unique<ink::TpEngine>(*h->file, n_ctx, prompt_chunk, kv_bits, devs);
            h->q.emplace(h->tp->lead_queue());
            h->model = &h->tp->lead_model();
            h->eng = &h->tp->lead();
            return h.release();
        }
        h->q.emplace(ink::make_queue());
        h->own_model = std::make_unique<ink::Model>(*h->q, *h->file, true);
        if (prompt_chunk > 0) {
            h->own_eng = std::make_unique<ink::FastEngine>(*h->q, *h->own_model, n_ctx, true, prompt_chunk, kv_bits);
        } else {
            // auto: the largest prompt chunk whose buffers fit the free VRAM (bigger chunks read the prompt faster)
            // auto: the prompt chunk whose memory plan reads prompts fastest within the free VRAM (FastEngine::plan_memory)
            const std::vector<int> cs = ink::auto_prompt_chunks(h->q->get_device());
            const uint64_t fr = ink::describe(h->q->get_device()).free_bytes;
            int best = cs.back();
            double score = -1.0;
            for (int c : cs) {
                const double sc = ink::FastEngine::prompt_score(ink::FastEngine::plan_memory(*h->own_model, n_ctx, c, kv_bits, fr), c);
                if (sc > score) score = sc, best = c;
            }
            h->own_eng = std::make_unique<ink::FastEngine>(*h->q, *h->own_model, n_ctx, true, best, kv_bits);
        }
        h->model = h->own_model.get();
        h->eng = h->own_eng.get();
        return h.release();
#endif
    } catch (const std::exception & e) {
        g_error = e.what();
        return nullptr;
    }
}

void ink_close(void * hp) { delete (Handle *) hp; }

int ink_n_vocab(void * hp) {
    Handle * h = (Handle *) hp;
#ifdef INK_QWEN4_ONLY
    return h->q4->hp().n_vocab;
#else
    return h->q4 ? h->q4->hp().n_vocab : h->eng->hp().n_vocab;
#endif
}
int ink_chunk(void * hp) {
    Handle * h = (Handle *) hp;
#ifdef INK_QWEN4_ONLY
    return h->q4->batch_cap();
#else
    return h->q4 ? h->q4->batch_cap() : h->eng->prefill_chunk();
#endif
}
// 0: Inkling 2 Mini, 1: Qwen4 (qwen4exp)
int ink_arch(void * hp) { return ((Handle *) hp)->q4 ? 1 : 0; }
// Qwen4: k greedy MTP draft tokens after `token` at `pos` (the token the next check starts with); returns k
int ink_mtp_draft(void * hp, int32_t token, int pos, int k, int32_t * out_toks) {
    return guarded([&] {
        Handle * h = (Handle *) hp;
        if (!h->q4 || !h->q4->has_mtp()) throw std::runtime_error("no MTP drafter in this model");
        const auto d = h->q4->draft(token, pos, k);
        for (size_t i = 0; i < d.size(); ++i) out_toks[i] = d[i];
        return (int) d.size();
    });
}
// free device memory now (MiB), the whole card's (other processes included)
int ink_free_mb(void * hp) { return (int) (ink::describe(((Handle *) hp)->q->get_device()).free_bytes >> 20); }
// the most tokens a check runs on the fast path (longer ones go through the prompt path, far slower)
int ink_max_check(void * hp) {
    Handle * h = (Handle *) hp;
#ifdef INK_QWEN4_ONLY
    return h && h->q4 ? h->q4->spec_max() : 0;
#else
    return h && h->q4 ? h->q4->spec_max() : ink::FastEngine::VFAST;
#endif
}

// Speculative decoding: run n tokens (<= 16) from pos0, logits after each of them into logits[n][vocab]; then
// ink_commit(keep) to keep the first `keep` (decoding continues at pos0 + keep).
int ink_verify(void * hp, const int32_t * toks, int n, int pos0, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto & l = h->q4->verify(std::vector<int32_t>(toks, toks + n), pos0);
            if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
            return 0;
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), n, pos0};
        const std::vector<int> t(toks, toks + n);
        const auto & l = h->tp ? h->tp->verify(t, pos0) : h->eng->verify(t, pos0);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
#endif
    });
}

int ink_verify_argmax(void * hp, const int32_t * toks, int n, int pos0, int32_t * out_toks) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto out = h->q4->verify_argmax(std::vector<int32_t>(toks, toks + n), pos0);
            if (out_toks) std::memcpy(out_toks, out.data(), out.size() * sizeof(int32_t));
            return 0;
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), n, pos0};
        const std::vector<int> t(toks, toks + n);
        const auto out = h->tp ? h->tp->verify_argmax(t, pos0) : h->eng->verify_argmax(t, pos0);
        if (out_toks) std::memcpy(out_toks, out.data(), out.size() * sizeof(int32_t));
        return 0;
#endif
    });
}

// Early-exit logits (n_pass loop passes) for the token at pos, state left unchanged; then call ink_step.
int ink_draft(void * hp, int32_t token, int pos, int n_pass, float * logits) {
    return guarded([&]() -> int {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) token; (void) pos; (void) n_pass; (void) logits;
        throw std::runtime_error("early-exit drafts are an Inkling feature (built with INK_QWEN4_ONLY)");
#else
        if (((Handle *) hp)->tp) throw std::runtime_error("early-exit drafts are not supported with tensor parallel");
        if (((Handle *) hp)->q4) throw std::runtime_error("early-exit drafts are an Inkling feature");
        const auto & l = ((Handle *) hp)->eng->draft(token, pos, n_pass);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
#endif
    });
}

int ink_commit(void * hp, int keep) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            h->q4->commit(keep);
            return 0;
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        if (h->tp) h->tp->commit(keep);
        else h->eng->commit(keep);
        return 0;
#endif
    });
}

int ink_dspark_open(void * hp, const char * path) {
    return guarded([&]() -> int {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) path;
        throw std::runtime_error("DSpark is an Inkling drafter (built with INK_QWEN4_ONLY)");
#else
        auto * h = (Handle *) hp;
        if (h->q4) throw std::runtime_error("DSpark is an Inkling drafter (Qwen4 drafts with its MTP block)");
        if (h->tp) throw std::runtime_error("DSpark is not supported with tensor parallel (copy drafting and DFlash2 are)");
        h->dspark_file = std::make_unique<ink::GgufFile>(path);
        h->dspark_model = std::make_unique<ink::DsparkModel>(*h->q, *h->dspark_file, *h->model);
        h->dspark = std::make_unique<ink::DsparkEngine>(*h->q, *h->model, *h->dspark_model,
                                                        h->eng->n_ctx(), h->eng->kv_bits());
        h->eng->enable_taps([d = h->dspark.get()](const float * feats, int cap, int n, int pos0, int) {
            d->inject(feats, cap, n, pos0);
        });
        for (const auto & [id, snap] : h->snaps)
            if (snap.pos == 0) h->dspark->save(h->dspark_snaps[id], 0);
        return 0;
#endif
    });
}

int ink_dspark_inject(void * hp, int n, int pos0) {
    return guarded([&] {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) n; (void) pos0;
        return 0;
#else
        auto * h = (Handle *) hp;
        if (h->dspark) h->dspark->inject(h->eng->tap_feats(), h->eng->tap_cap(), n, pos0);
        return 0;
#endif
    });
}

int ink_dspark_draft_greedy(void * hp, int32_t last_tok, int pos0, int k, int32_t * out_toks) {
    return guarded([&]() -> int {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) last_tok; (void) pos0; (void) k; (void) out_toks;
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        auto * h = (Handle *) hp;
        h->dspark->draft_greedy(last_tok, pos0, k, out_toks);
        return 0;
#endif
    });
}

int ink_dspark_backbone(void * hp, int32_t last_tok, int pos0, int k) {
    return guarded([&]() -> int {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) last_tok; (void) pos0; (void) k;
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        auto * h = (Handle *) hp;
        h->dspark->draft_backbone(last_tok, pos0, k);
        return 0;
#endif
    });
}

int ink_dspark_markov_step(void * hp, int slot, int32_t prev_tok, float * out_logits) {
    return guarded([&]() -> int {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) slot; (void) prev_tok; (void) out_logits;
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        auto * h = (Handle *) hp;
        h->dspark->draft_markov_step(slot, prev_tok, out_logits);
        return 0;
#endif
    });
}

int ink_prefill_image(void * hp, const int32_t * toks, int n, int start, int width, int height,
                      const float * rows, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->q4 || !toks || n <= 0) throw std::runtime_error("image prefill requires Qwen4");
        const auto & l = h->q4->prefill_image(std::vector<int32_t>(toks, toks + n), {start, width, height}, rows);
        if (logits) std::memcpy(logits, l.data(), (size_t) h->q4->hp().n_vocab * sizeof(float));
        return 0;
    });
}

int ink_max_image_spans() {
    return ink::qwen4::ImageLayout::MAX_IMAGES;
}

int ink_prefill_images(void * hp, const int32_t * toks, int n, int pos0,
                       const int32_t * starts, const int32_t * widths, const int32_t * heights, int n_images,
                       const float * rows, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h->q4 || !toks || n <= 0 || n_images < 0 || n_images > ink_max_image_spans()) throw std::runtime_error("image prefill requires Qwen4");
        std::vector<ink::qwen4::ImageSpan> spans;
        if (n_images > 0) {
            if (!starts || !widths || !heights) throw std::runtime_error("missing image span arrays");
            spans.reserve((size_t) n_images);
            for (int i = 0; i < n_images; ++i)
                spans.push_back(ink::qwen4::ImageSpan{starts[i], widths[i], heights[i], 0, 0});
        }
        const auto & l = h->q4->prefill_images(std::vector<int32_t>(toks, toks + n), pos0, spans, rows);
        if (logits) std::memcpy(logits, l.data(), (size_t) h->q4->hp().n_vocab * sizeof(float));
        return 0;
    });
}

int ink_prefill(void * hp, const int32_t * toks, int n, int pos0, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto & l = h->q4->prefill(std::vector<int32_t>(toks, toks + n), pos0);
            if (logits) std::memcpy(logits, l.data(), (size_t) h->q4->hp().n_vocab * sizeof(float));
            return 0;
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        const std::vector<int> t(toks, toks + n);
        const auto & l = h->tp ? h->tp->prefill(t, pos0) : h->eng->prefill(t, pos0);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
#endif
    });
}

int ink_step(void * hp, int32_t tok, int pos, float * logits) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto & l = h->q4->step(tok, pos);
            if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
            return 0;
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), 1, pos};
        const auto & l = h->tp ? h->tp->step(tok, pos) : h->eng->step(tok, pos);
        if (logits) std::memcpy(logits, l.data(), l.size() * sizeof(float));
        return 0;
#endif
    });
}

int ink_step_argmax(void * hp, int32_t tok, int pos) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) return (int) h->q4->step_argmax(tok, pos);
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), 1, pos};
        return h->tp ? h->tp->step_argmax(tok, pos) : h->eng->step_argmax(tok, pos);
#endif
    });
}

// GPU sampling (temperature only, full vocabulary): a decode step returning a sampled token, and a check of
// toks[1..n) as point-mass drafts returning the accepted count, with the next token in *next.
int ink_step_sample(void * hp, int32_t tok, int pos, float temp, uint64_t seed) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) return (int) h->q4->step_sample(tok, pos, temp, seed);
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), 1, pos};
        return h->tp ? h->tp->step_sample(tok, pos, temp, seed) : h->eng->step_sample(tok, pos, temp, seed);
#endif
    });
}

int ink_verify_sample(void * hp, const int32_t * toks, int n, int pos0, float temp, uint64_t seed, int32_t * next) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto r = h->q4->verify_sample(std::vector<int32_t>(toks, toks + n), pos0, temp, seed);
            *next = r[1];
            return r[0];
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), n, pos0};
        const std::vector<int> t(toks, toks + n);
        const auto r = h->tp ? h->tp->verify_sample(t, pos0, temp, seed) : h->eng->verify_sample(t, pos0, temp, seed);
        *next = r[1];
        return r[0];
#endif
    });
}

// GPU sampling with top-p / top-k (0 <= top_k <= 512, 0 < top_p <= 1; Qwen4 engine)
int ink_step_sample_ex(void * hp, int32_t tok, int pos, float temp, float top_p, int top_k, uint64_t seed) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) return (int) h->q4->step_sample(tok, pos, temp, seed, top_p, top_k);
        if (top_k > 0 || (top_p > 0.0f && top_p < 1.0f))
            throw std::runtime_error("top_p/top_k GPU sampling is only implemented for qwen4exp");
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), 1, pos};
        return h->tp ? h->tp->step_sample(tok, pos, temp, seed) : h->eng->step_sample(tok, pos, temp, seed);
#endif
    });
}

int ink_verify_sample_ex(void * hp, const int32_t * toks, int n, int pos0, float temp, float top_p, int top_k, uint64_t seed, int32_t * next) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto r = h->q4->verify_sample(std::vector<int32_t>(toks, toks + n), pos0, temp, seed, top_p, top_k);
            *next = r[1];
            return r[0];
        }
        if (top_k > 0 || (top_p > 0.0f && top_p < 1.0f))
            throw std::runtime_error("top_p/top_k GPU sampling is only implemented for qwen4exp");
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), n, pos0};
        const std::vector<int> t(toks, toks + n);
        const auto r = h->tp ? h->tp->verify_sample(t, pos0, temp, seed) : h->eng->verify_sample(t, pos0, temp, seed);
        *next = r[1];
        return r[0];
#endif
    });
}

// GPU sampling with presence_penalty bitset (Qwen4 engine)
int ink_penalty_reset(void * hp) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) h->q4->penalty_reset();
        return 0;
    });
}

int ink_penalty_add(void * hp, const int32_t * toks, int n) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) h->q4->penalty_add(toks, n);
        return 0;
    });
}

int ink_step_sample_pen(void * hp, int32_t tok, int pos, float temp, float top_p, int top_k, float presence_penalty, uint64_t seed) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) return (int) h->q4->step_sample(tok, pos, temp, seed, top_p, top_k, presence_penalty);
        if (presence_penalty != 0.0f || top_k > 0 || (top_p > 0.0f && top_p < 1.0f))
            throw std::runtime_error("presence_penalty/top_p/top_k GPU sampling is only implemented for qwen4exp");
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), 1, pos};
        return h->tp ? h->tp->step_sample(tok, pos, temp, seed) : h->eng->step_sample(tok, pos, temp, seed);
#endif
    });
}

int ink_verify_sample_pen(void * hp, const int32_t * toks, int n, int pos0, float temp, float top_p, int top_k, float presence_penalty,
                          uint64_t seed, int32_t * next) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            const auto r = h->q4->verify_sample(std::vector<int32_t>(toks, toks + n), pos0, temp, seed, top_p, top_k, presence_penalty);
            *next = r[1];
            return r[0];
        }
        if (presence_penalty != 0.0f || top_k > 0 || (top_p > 0.0f && top_p < 1.0f))
            throw std::runtime_error("presence_penalty/top_p/top_k GPU sampling is only implemented for qwen4exp");
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        CostTimer ct{h->dflash2.get(), n, pos0};
        const std::vector<int> t(toks, toks + n);
        const auto r = h->tp ? h->tp->verify_sample(t, pos0, temp, seed) : h->eng->verify_sample(t, pos0, temp, seed);
        *next = r[1];
        return r[0];
#endif
    });
}

// DFlash2 drafter (a folder with config.json + model.safetensors). Mutually exclusive with DSpark (one tap consumer).
int ink_dflash2_open(void * hp, const char * dir) {
    return guarded([&]() -> int {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) dir;
        throw std::runtime_error("DFlash2 is an Inkling drafter (built with INK_QWEN4_ONLY)");
#else
        auto * h = (Handle *) hp;
        if (h->q4) throw std::runtime_error("DFlash2 is an Inkling drafter (Qwen4 drafts with its MTP block)");
        if (h->dspark) throw std::runtime_error("DFlash2 and DSpark cannot both be open");
        try {
            h->dflash2_model = std::make_unique<ink::Dflash2Model>(*h->q, dir, *h->model);
            h->dflash2 = std::make_unique<ink::Dflash2Engine>(*h->q, *h->model, *h->dflash2_model);
        } catch (...) {  // leave the engine as it was (no drafter), e.g. when it does not fit in VRAM
            h->dflash2.reset();
            h->dflash2_model.reset();
            throw;
        }
        const int hz = ink::dflash2_tap_horizon(h->dflash2->hp().window);
        h->eng->enable_taps([d = h->dflash2.get(), hz](const float * feats, int cap, int n, int pos0, int end) {
            if (pos0 + n + hz > end) d->inject(feats, cap, n, pos0);  // older chunks are outside its window
        }, hz);
        for (const auto & [id, snap] : h->snaps)
            if (snap.pos == 0) h->dflash2->save(h->dflash2_snaps[id], 0);
        return (int) (h->dflash2_model->weight_bytes >> 20);
#endif
    });
}

// the drafter's context: the target taps of the n tokens just committed at pos0.. (after ink_step / ink_commit)
int ink_dflash2_inject(void * hp, int n, int pos0) {
    return guarded([&] {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) n; (void) pos0;
        return 0;
#else
        auto * h = (Handle *) hp;
        if (h->dflash2) {
            h->dflash2->note_kept(n - 1);  // n = accepted + 1 after a check of its draft
            h->dflash2->inject(h->eng->tap_feats(), h->eng->tap_cap(), n, pos0);
        }
        return 0;
#endif
    });
}

// Draft after last_tok (at pos) and choose how many to check (<= max_k): returns that count (0: decode normally)
// with the tokens in out_toks[0..7). out_conf (optional): the selector's confidence per slot.
// recent: the tokens at pos - n_recent .. pos - 1 (lets the engine reuse the rest of its previous draft).
int ink_dflash2_draft(void * hp, int32_t last_tok, int pos, int max_k, const int32_t * recent, int n_recent, int32_t * out_toks,
                      float * out_conf) {
    return guarded([&]() -> int {
#ifdef INK_QWEN4_ONLY
        (void) hp; (void) last_tok; (void) pos; (void) max_k; (void) recent; (void) n_recent; (void) out_toks; (void) out_conf;
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        auto * h = (Handle *) hp;
        const int avail = h->dflash2->next_draft(last_tok, pos, recent, n_recent, out_toks);
        if (out_conf) std::memcpy(out_conf, h->dflash2->last_conf(), 7 * sizeof(float));
        const int k = avail > 0 ? h->dflash2->pick(std::min(max_k, avail), pos) : 0;
        if (avail > 0) h->dflash2->note_pick(k);
        return k;
#endif
    });
}

int ink_save(void * hp, int id, int pos) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            if (pos != (int) h->q4->restore_pos_probe()) throw std::runtime_error("qwen4: snapshots are taken at the end of the sequence");
            h->q4->save(id);
            return 0;
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        if (h->tp) {
            ink::TpEngine::Snapshot s;
            h->tp->save(s, pos);
            h->snaps[id] = std::move(s[0]);
            h->snaps1[id] = std::move(s[1]);
        } else {
            h->eng->save(h->snaps[id], pos);
        }
        if (h->dspark) h->dspark->save(h->dspark_snaps[id], pos);
        if (h->dflash2) h->dflash2->save(h->dflash2_snaps[id], pos);
        return 0;
#endif
    });
}

// returns the snapshot's position, or -1 when there is none with this id
int ink_restore(void * hp, int id) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) return h->q4->restore(id);
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        auto it = h->snaps.find(id);
        if (it == h->snaps.end() || it->second.pos < 0) return -1;
        if (h->tp) {
            ink::TpEngine::Snapshot s;  // the halves, moved in and back out (restore only reads them)
            s[0] = std::move(it->second);
            s[1] = std::move(h->snaps1[id]);
            try {
                h->tp->restore(s);
            } catch (...) {
                it->second = std::move(s[0]);
                h->snaps1[id] = std::move(s[1]);
                throw;
            }
            it->second = std::move(s[0]);
            h->snaps1[id] = std::move(s[1]);
        } else {
            h->eng->restore(it->second);
        }
        if (h->dspark) {
            auto dit = h->dspark_snaps.find(id);
            if (dit != h->dspark_snaps.end() && dit->second.pos >= 0) h->dspark->restore(dit->second);
        }
        if (h->dflash2) {
            auto dit = h->dflash2_snaps.find(id);
            if (dit != h->dflash2_snaps.end() && dit->second.pos >= 0) h->dflash2->restore(dit->second);
        }
        return it->second.pos;
#endif
    });
}

// dst = snapshot src plus the full-attention KV up to src's position (the whole conversation at that point)
int ink_stash(void * hp, int src, int dst) {
    return guarded([&]() -> int {
        auto * h = (Handle *) hp;
        if (h->q4) return h->q4->stash(src, dst);
#ifdef INK_QWEN4_ONLY
        (void) src; (void) dst;
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        auto it = h->snaps.find(src);
        if (it == h->snaps.end() || it->second.pos < 0) return -1;
        if (h->tp) {
            ink::TpEngine::Snapshot sv, dv;
            sv[0] = std::move(it->second);
            sv[1] = std::move(h->snaps1[src]);
            try {
                h->tp->stash(dv, sv);
            } catch (...) {
                it->second = std::move(sv[0]);
                h->snaps1[src] = std::move(sv[1]);
                throw;
            }
            h->snaps[src] = std::move(sv[0]);
            h->snaps1[src] = std::move(sv[1]);
            h->snaps[dst] = std::move(dv[0]);
            h->snaps1[dst] = std::move(dv[1]);
        } else {
            ink::FastEngine::Snapshot tmp;
            h->eng->stash(tmp, it->second);
            h->snaps[dst] = std::move(tmp);
        }
        if (h->dspark) {
            auto dit = h->dspark_snaps.find(src);
            if (dit != h->dspark_snaps.end() && dit->second.pos >= 0) {
                ink::DsparkEngine::Snapshot dtmp;
                h->dspark->stash(dtmp, dit->second);
                h->dspark_snaps[dst] = std::move(dtmp);
            }
        }
        if (h->dflash2) {
            auto dit = h->dflash2_snaps.find(src);
            if (dit != h->dflash2_snaps.end() && dit->second.pos >= 0) h->dflash2_snaps[dst] = dit->second;  // rings only
        }
        return 0;
#endif
    });
}

int ink_drop(void * hp, int id) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (h->q4) {
            h->q4->drop(id);
            return 0;
        }
#ifdef INK_QWEN4_ONLY
        throw std::runtime_error("built with INK_QWEN4_ONLY");
#else
        h->snaps.erase(id);
        h->snaps1.erase(id);
        h->dspark_snaps.erase(id);
        h->dflash2_snaps.erase(id);
        return 0;
#endif
    });
}

#ifdef INK_HAS_QWEN4_VISION_GPU
int ink_qwen4_vision_load(void * hp, const char * mmproj_path) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h || !h->q4 || !h->q || !mmproj_path || !*mmproj_path)
            throw std::runtime_error("GPU vision requires an open Qwen4 engine and mmproj path");
        size_t scratch_bytes = 0;
        void * scratch = h->q4->vision_scratch(scratch_bytes);
        h->q4v = std::make_unique<ink::qwen4::VisionEncoder>(
            *h->q, h->q4->copy_queue(), mmproj_path, scratch, scratch_bytes);
        return 0;
    });
}

int ink_qwen4_vision_encode(void * hp, const unsigned char * bytes, size_t length,
                            float * rows, size_t capacity, uint32_t * width, uint32_t * height) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h || !h->q4v) throw std::runtime_error("GPU vision encoder is not loaded");
        h->q4v->encode(bytes, length, rows, capacity, width, height);
        return 0;
    });
}

int ink_qwen4_vision_encode_pair(void * hp, const unsigned char * bytes, size_t length, uint32_t w, uint32_t frame_h,
                            float * rows, size_t capacity, uint32_t * width, uint32_t * height) {
    return guarded([&] {
        auto * h = (Handle *) hp;
        if (!h || !h->q4v) throw std::runtime_error("GPU vision encoder is not loaded");
        if (!w || !frame_h) throw std::runtime_error("missing video dimensions");
        h->q4v->encode(bytes, length, rows, capacity, width, height, w, frame_h);
        return 0;
    });
}

void * ink_vision_gpu_open(const char * mmproj_path) {
    try {
        if (!mmproj_path || !*mmproj_path) throw std::runtime_error("missing mmproj path");
        return new StandaloneVision(mmproj_path);
    } catch (const std::exception & e) {
        g_error = e.what();
        return nullptr;
    }
}

int ink_vision_gpu_encode(void * vp, const unsigned char * bytes, size_t length,
                          float * rows, size_t capacity, uint32_t * width, uint32_t * height) {
    return guarded([&] {
        auto * v = (StandaloneVision *) vp;
        if (!v || !v->enc) throw std::runtime_error("invalid GPU vision handle");
        v->enc->encode(bytes, length, rows, capacity, width, height);
        return 0;
    });
}

void ink_vision_gpu_close(void * vp) {
    delete (StandaloneVision *) vp;
}
#endif

}  // extern "C"
