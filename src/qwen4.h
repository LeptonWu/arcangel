// Qwen4-35B-A3B (GGUF architecture "qwen4exp"): its own model and engine, separate from the Inkling code. Shares only
// the GGUF reader, the device layer and the weight formats (quant.h). Architecture: docs/qwen4.md.
#pragma once

#include "gguf_file.h"
#include "qwen4_image.h"

#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace ink::qwen4 {

class CpuMoe;

struct Hp {
    int n_embd = 2048, n_layer = 40, n_vocab = 248320;
    int n_head = 16, n_head_kv = 2, head_dim = 256, rope_dims = 64;
    float rope_base = 1e7f, eps = 1e-6f;
    int n_expert = 256, n_used = 8, n_ff_exp = 512, n_ff_shexp = 512;
    int hc = 4, hc_rank = 256;
    int ssm_conv = 4, ssm_state = 128, ssm_groups = 16, ssm_heads = 32;  // k heads 16, v heads 32, head dim 128
    int idx_heads = 4, idx_dim = 128, idx_top_k = 2048, idx_pool = 4;
    int ple_layer = 1, ple_ngram = 3, ple_heads_per_ngram = 8, ple_conv = 4, ple_dim = 128;
    int32_t ple_eos = 248044;
    int draft_special0 = 0;  // the first control token id (the chat's special tokens, at the end of the vocabulary)
    uint64_t ple_mult[3] = {};
    uint32_t ple_off[16] = {}, ple_vocab[16] = {};
    bool recurrent[41] = {};
    bool has_mtp = false;
    int key_dim() const { return ssm_state * ssm_groups; }    // 2048
    int value_dim() const { return ssm_state * ssm_heads; }   // 4096
    int conv_ch() const { return 2 * key_dim() + value_dim(); }  // 8192
};

// A weight: its bytes (device or pinned host memory) and its ggml format. ne[0] is the input width.
struct Wt {
    uint32_t type = 0;
    uint32_t ktype = 0;  // the layout the kernels read: type, or a repacked R layout (quant.h) with planes aux / aux2
    int64_t ne[3] = {1, 1, 1};
    const uint8_t * p = nullptr;
    size_t row_bytes = 0;
    const uint8_t * aux = nullptr, * aux2 = nullptr;
    size_t arb = 0, arb2 = 0;
    bool ok() const { return p != nullptr; }
    const float * f32() const { return (const float *) p; }
};

struct Layer {
    Wt hc_attn_norm, hc_attn_down, hc_attn_up, hc_ffn_norm, hc_ffn_down, hc_ffn_up;
    // DeltaNet
    Wt qkv_gate, conv1d, dt_bias, ssm_a, beta_alpha, ssm_norm, ssm_out;
    // QSA
    Wt wq, wk, wv, wo, q_norm, k_norm, idx_q, idx_k, idx_q_norm, idx_k_norm;
    // PLE (layer 1)
    Wt ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
    // MoE
    Wt gate_inp, gate_exps, up_exps, down_exps, gate_inp_shexp, gate_shexp, up_shexp, down_shexp;
    // MTP (block 40)
    Wt eh_proj, enorm, hnorm, head_norm, head_down, head_up;
};

class Model {
public:
    // path: the first shard; the second (the n-gram table) is found next to it
    // The KV4 configuration lets pinned Q2 models trade embedding placement for expert slots.
    Model(sycl::queue & q, const std::string & path, int n_ctx = 0, int kv_bits = 16);
    ~Model();
    Model(const Model &) = delete;
    Model & operator=(const Model &) = delete;

    Hp hp;
    Wt tok_embd, output, out_hc_norm, out_hc_down, out_hc_up;
    std::vector<Layer> layers;  // n_layer + 1 (MTP)
    // the n-gram table stays in the mapping of the second shard: [128 values, rows], IQ4_NL
    const uint8_t * ple_table = nullptr;
    uint32_t ple_type = 0;
    size_t ple_row_bytes = 0;
    uint64_t device_bytes = 0, host_bytes = 0;
    bool host_pageable = false;
    std::vector<uint8_t> layer_pageable;  // per-layer: 1 = posix_memalign, 0 = sycl::malloc_host

private:
    sycl::queue & q_;
    std::unique_ptr<GgufFile> f0_, f1_;
    std::vector<void *> allocs_, host_allocs_;
};

// Single-sequence engine: decode one token at a time (the prompt runs through the same path for now).
class Engine {
  public:
    void check_cache();  // developer aid: cached expert bytes against the host copies
public:
    // chunk: tokens a prompt chunk (0: Q4_CHUNK or 1024)
    // kv_bits: K/V cache 16 (f16), 8 or 4 (Q4_KV overrides)
    Engine(sycl::queue & q, const Model & m, int n_ctx, int chunk = 0, int kv_bits = 16);
    int kv_bits() const { return kv_bits_; }
    ~Engine();
    Engine(const Engine &) = delete;
    Engine & operator=(const Engine &) = delete;

    // run token `tok` at position `pos` (positions must be consecutive from 0); returns the logits (host)
    const std::vector<float> & step(int32_t tok, int pos);
    // greedy: the argmax only (the fused path takes it on the GPU and copies no logits)
    int32_t step_argmax(int32_t tok, int pos);
    void reset();
    const Hp & hp() const { return m_.hp; }

    // Several tokens at positions pos0, pos0 + 1, ... (pos0 = the tokens so far) through the batched path, in chunks of
    // up to batch_cap() tokens. all = false: returns the logits after the last token; true (n <= 16): [n][vocab].
    const std::vector<float> & prefill(const std::vector<int32_t> & toks, int pos0, bool all = false);
    const std::vector<float> & prefill_image(const std::vector<int32_t> & toks, ImageGrid grid, const float * rows);
    const std::vector<float> & prefill_images(const std::vector<int32_t> & toks, int pos0,
                                              const std::vector<ImageSpan> & spans, const float * rows);
    void * vision_scratch(size_t & bytes) const { bytes = rollback_bytes_; return rollback_base_; }
    sycl::queue & copy_queue() const { return *cq_; }
    int batch_cap() const { return std::max(TB_, bs_big_.tb); }  // the prompt chunk (bs_big_ is declared below)

    // Speculative decoding with the MTP block (greedy). verify(): tokens[0..n) (n <= spec_max()) at pos0 through the
    // trunk, logits after every one ([n][vocab]); the recurrent state after each token is kept so commit(keep) can
    // go back to the state after the first `keep` tokens. draft(): from the next token y at position pos (the last
    // accepted trunk rows feed the MTP block, see mtp_rows), k greedy draft tokens.
    const std::vector<float> & verify(const std::vector<int32_t> & toks, int pos0);
    std::vector<int32_t> verify_argmax(const std::vector<int32_t> & toks, int pos0);
    void commit(int keep);
    std::vector<int32_t> draft(int32_t y, int pos, int k);
    // GPU sampling at temperature temp (full vocabulary; sample.h): a decode step returning a sampled token, and a
    // check of toks[1..n) as point-mass drafts returning {accepted, next token}
    int32_t step_sample(int32_t tok, int pos, float temp, uint64_t seed, float top_p = 1.0f, int top_k = 0, float presence_penalty = 0.0f);
    std::array<int, 2> verify_sample(const std::vector<int32_t> & toks, int pos0, float temp, uint64_t seed, float top_p = 1.0f, int top_k = 0,
                                     float presence_penalty = 0.0f);
    void penalty_reset();
    void penalty_add(const int32_t * toks, int n);
    int spec_max() const { return SPEC_MAX_; }
    bool has_mtp() const { return m_.hp.has_mtp; }

    // Prompt-cache snapshots (host memory): the state that is not positional (DeltaNet state, convolution histories,
    // the MTP input) at the current end of the sequence. The K/V caches stay valid below it, so restoring a snapshot
    // taken at position p lets a prompt that shares the first p tokens continue from p. restore() returns p or -1.
    void save(int id);
    int restore(int id);
    void drop(int id) { snaps_.erase(id); }
    int stash(int src, int dst);
    int restore_pos_probe() const { return (int) toks_.size(); }  // the tokens the engine has processed

    // debugging: called with (name-layer, device pointer, floats) at each reference tensor (after a wait)
    std::function<void(const std::string &, const float *, int64_t)> hook;

private:
    void emit(const std::string & name, int il, const float * p, int64_t n);
    void hc_mix(const float * res, const Wt & norm, const Wt & down, const Wt & up, float * mixed, float * inject, int il, const char * tag);
    void hc_combine(float * res, const float * out, const float * inject);
    void deltanet(int il, const float * x, float * out);
    void qsa(int il, const float * x, float * out, int pos);
    void moe(int il, const float * x, float * out);
    void ple(const float * res_in, float * res, int pos);
    // batched path (T tokens from pos0)
    void forward_b(const int32_t * toks, int T, int pos0, bool all, bool seed_short);
    void hc_mix_b(int T, const float * res, const Wt & norm, const Wt & down, const Wt & up, float * mixed, float * inject);
    void hc_combine_b(int T, float * res, const float * out, const float * inject);
    void ple_b(int T, int pos0, float * res);
    void deltanet_b(int il, int T, const float * x, float * out);
    // A null output builds just the prompt KV and index history.
    void qsa_b(int il, int T, int pos0, const float * x, float * out);
    void moe_b(int il, int T, const float * x, float * out, bool seed_short = false);
    void attend(int il, int T, int pos0, const float * qf, float * att);
    void attend_dec(int il, int T, int pos0, const float * qf, float * att, int toff = 0);
    void attend_prefill(int il, int T, int pos0, const float * qf, float * att);
    template <bool FastKV4>
    void attend_prefill_impl(int il, int T, int pos0, const float * qf, float * att);
#ifndef INK_NO_XMX
    void attend_xmx(int il, int T, int pos0, const float * qf, float * att);
#endif
    float * att_part_ = nullptr;
    // QSA indexer: raw keys [n_ctx][idx_dim] and pooled block keys [n_ctx / pool][idx_dim] per attention layer; the
    // per-query key lists when the selection is on (some query sees more than top_k / pool complete blocks)
    void index_step(int il, int T, int pos0, const float * x, bool update = true, const int32_t * posp = nullptr, bool keys_only = false);
    static constexpr int SEL_MAX = 2052;  // top_k + pool - 1, rounded
    static constexpr int SQ = 64;         // queries a scoring pass
    std::vector<float *> kraw_, kpl_;  // kraw_: a ring of kring_ positions
    int kring_ = 0;
    bool index_in_scratch_ = false;
    float * kr_tmp_ = nullptr;
    float * iq_ = nullptr, * isc_ = nullptr, * ic_ = nullptr;  // ic_: the indexer's head products (long prompts)
    int32_t * sel_ = nullptr, * sel_n_ = nullptr;
    bool sel_on_ = false;
    int TB_ = 0;
    // MTP: rows (token x_p, trunk residual h_{p-1}) at positions pos0..; out: its residual rows (m_res_) and, when
    // nlog > 0, the logits of the last nlog rows (host, mtp_logits_)
    void mtp_b(int R, int pos0, const int32_t * toks, const float * hin, int nlog);
    bool mtp_fused_can(int R) const;
    bool mtp_fused_run(int R, int pos0, const int32_t * toks, const float * hin, bool chain, bool wait_done);
    bool mtp_fused(int R, int pos0, const int32_t * toks, const float * hin);
    float * m_res_ = nullptr, * m_hin_ = nullptr, * pending_h_ = nullptr;  // pending_h_: trunk residual of the last processed position
    std::vector<float> mtp_logits_;
    int32_t * m_am_ = nullptr, * m_am_h_ = nullptr;  // the argmax of each of those rows (device, pinned host)
    int MR_ = 0;  // MTP rows a pass
    // verify snapshots (save_on_): DeltaNet state / conv history after each token of the batch but the last; PLE history
    int SPEC_MAX_ = 4;
    bool save_on_ = false;
    int last_T_ = 0, last_pos0_ = 0;
    std::vector<float *> ssm_save_, conv_save_;
    float * ple_save_ = nullptr;
    // after commit: the accepted rows' trunk residuals (b_res_ rows) still to be fed to the MTP block, see draft()
    int catch_n_ = 0;
    struct Snap {
        std::vector<float> ssm, conv, ple, pending, b_res;
        std::vector<int32_t> toks;
        int catch_n = 0;
        int rope_delta = 0;
        bool has_kv = false;
        int kraw_w = 0;  // trailing kraw_ ring slots saved per attention layer
        std::vector<std::vector<uint8_t>> kc, vc;
        std::vector<std::vector<float>> kpl, kraw_tail;
    };
    std::map<int, Snap> snaps_;

    // fused path (qwen4.cpp "Fused decode path"): T <= 4 tokens at pos0 (toks_ already holds them); logits of every token
    // into f_logits_ and their argmax into f_am_host_ (host)
    void fforward(int T, int pos0, bool copy_logits);
    void fple_rows(int pos0, int T);
    bool verify_logits_ = true;  // verify(): copy every token's logits (verify_argmax: only the argmax)
    struct FGraph;  // a recorded fused pass: segments split at the QSA layers' host-driven indexer steps
    void fbody(int T, int pos0, bool copy_logits, bool sel, FGraph * rec);
    std::map<int, std::shared_ptr<FGraph>> fgraphs_;
    std::map<int, int> fgraph_hits_;
    std::map<int, std::shared_ptr<FGraph>> mgraphs_;
    bool graph_oom_ = false;
    float * f_lhost_ = nullptr, * f_res2_ = nullptr, * f_uw_ = nullptr;
    int32_t * f_nu_ = nullptr;
    int32_t * f_miss_ = nullptr;  // pinned logits of the last fused pass [FT][n_vocab]
    void fused_alloc();
    void ftest();  // Q4_FTEST: fused kernel throughput
    bool fused_ = false, can_fuse_ = true;
    float * f_res_ = nullptr, * f_xn_ = nullptr, * f_qd_ = nullptr, * f_qs_ = nullptr, * f_lo_a_ = nullptr, * f_lo_f_ = nullptr;
    float * f_mixed_ = nullptr, * f_out_ = nullptr, * f_cy_ = nullptr, * f_qkvz_ = nullptr, * f_ba_ = nullptr, * f_cv_ = nullptr, * f_gb_ = nullptr;
    float * f_qf_ = nullptr, * f_kf_ = nullptr, * f_vf_ = nullptr, * f_kr_ = nullptr, * f_lg_ = nullptr, * f_wts_ = nullptr;
    float * f_sg_ = nullptr, * f_ad_ = nullptr, * f_as_ = nullptr, * f_sd_ = nullptr, * f_ss_ = nullptr, * f_emb_ = nullptr;
    float * f_key_ = nullptr, * f_val_ = nullptr, * f_nrm_ = nullptr, * f_logits_ = nullptr, * f_emb_host_ = nullptr;
    int8_t * f_q_ = nullptr, * f_aq_ = nullptr, * f_sq_ = nullptr;
    int32_t * f_ids_ = nullptr, * f_tok_ = nullptr, * f_pos_ = nullptr, * f_am_ = nullptr, * f_tok_host_ = nullptr, * f_pos_host_ = nullptr,
            * f_am_host_ = nullptr;
    const uint8_t ** f_ptr_ = nullptr;
    std::vector<float> f_logits_host_;
    float * b_res_ = nullptr, * b_xn_ = nullptr, * b_mixed_ = nullptr, * b_inj_ = nullptr, * b_lo_ = nullptr;
    float * b_a_ = nullptr, * b_b_ = nullptr, * b_c_ = nullptr, * b_d_ = nullptr, * b_out_ = nullptr, * b_logits_ = nullptr;
    int8_t * b_q_ = nullptr;
    float * b_qd_ = nullptr, * b_qs_ = nullptr;
    int32_t * b_ids_ = nullptr, * b_meta_ = nullptr, * b_meta_host_ = nullptr;
    float * b_wts_ = nullptr;
    const uint8_t ** b_ptr_ = nullptr, ** b_ptr_host_ = nullptr;
    std::vector<float> b_emb_host_;
    const float * ple_pre_ = nullptr;  // the current chunk's n-gram rows, read ahead (prefill)
    void ple_rows(int pos0, int T, std::vector<float> & out) const;

    sycl::queue & q_;
    const Model & m_;
    int n_ctx_;
    std::vector<void *> allocs_;
    void * rollback_base_ = nullptr;
    size_t rollback_bytes_ = 0;
    ImageLayout image_layout_;
    ImageSpan * image_spans_dev_ = nullptr;
    ImageLayoutView device_layout() const {
        return {image_layout_.base_delta, image_layout_.count, image_spans_dev_};
    }
    int rope_delta_ = 0;
    const float * image_rows_ = nullptr;  // host rows borrowed only during prefill_images
    std::vector<int32_t> toks_;  // the sequence so far (n-gram hashing)
    // state
    float * res_ = nullptr;      // [hc][n_embd]
    std::vector<float *> conv_;   // DeltaNet conv history [3][8192] per linear layer
    std::vector<float *> ssm_;    // DeltaNet state [32][128][128] per linear layer
    std::vector<uint8_t *> kc_, vc_;  // QSA K / V rows [n_ctx][2] per attention layer (kv_rb(kv_bits_) bytes a row)
    int kv_bits_ = 16;
    void kv_write(int il, int T, int pos0, const float * kf, const float * vf);
    float * ple_hist_ = nullptr;  // PLE conv history [9][8192]
    // scratch
    float * x_ = nullptr, * mixed_ = nullptr, * inject_ = nullptr, * lo_ = nullptr, * gate_ = nullptr, * xn_ = nullptr;
    float * t0_ = nullptr, * t1_ = nullptr, * t2_ = nullptr, * t3_ = nullptr, * out_ = nullptr, * logits_ = nullptr;
    int32_t * ids_ = nullptr;
    float * wts_ = nullptr;
    // hot-expert cache: per layer `slots_l_[il]` experts in VRAM ([gate | up | down] each), the rest in host memory
    struct ExpertSizes { size_t g = 0, u = 0, d = 0, total = 0; };
    std::vector<ExpertSizes> esz_;
    size_t max_expert_ = 0;
    std::vector<int> slots_l_;   // per layer: total cache slots [0, n_expert]
    std::vector<int> S1_l_;      // per layer: permanent slots [0, S1_l_[il]); [S1_l_[il], slots_l_[il]) lent to long prompts
    int min_slots_ = 0, max_slots_ = 0, total_slots_ = 0, min_S1_ = 0;
    int since_refresh_ = 0;
    std::vector<uint8_t *> cache_;  // per layer: slots [0, S1_l_[il]) of the hot-expert cache
    // Lending: before KV loans, slots [S1_l_[il], slots_l_[il]) live in one region (cache2_[il] into it) that a long
    // prompt borrows for its scratch and expert staging (they sit idle during decode); the slots are emptied first,
    // refilled by the cache refresh / decode's admissions after the prompt. Without lending S1_l_[il] == slots_l_[il].
    std::vector<uint8_t *> cache2_;
    bool lend_ = false, lent_ = false;
    uint8_t * lend_base_ = nullptr;
    uint8_t * bstage_big_ = nullptr;
    int bstage_big_n_ = 0;
    static constexpr size_t scratch_width = 16384;  // floats per row in each of a, b, c, d
    struct BScratch {
        float * res = nullptr, * xn = nullptr, * mixed = nullptr, * inj = nullptr, * lo = nullptr, * a = nullptr, * b = nullptr;
        float * c = nullptr, * d = nullptr, * out = nullptr, * qd = nullptr, * qs = nullptr, * wts = nullptr;
        int8_t * q = nullptr;
        int32_t * ids = nullptr, * meta = nullptr;
        const uint8_t ** ptr = nullptr;
        int tb = 0;
    };
    BScratch bs_small_, bs_big_, bs_prompt_;  // bs_prompt_ aliases speculative rollback storage
    size_t scratch_bytes(int tb) const;
    float * prompt_xn_ = nullptr;  // optional alias of idle rollback storage during large prompts
    BScratch carve_scratch(uint8_t * base, int tb, float * xn = nullptr) const;
    void set_scratch(const BScratch & s);
    void lend_begin(int tokens);
    void lend_end();
    // A loan occupies only unwritten KV rows. prefix is the largest
    // token count that can coexist with this slot.
    struct KVLoan { uint8_t * ptr; int prefix; };
    std::vector<std::vector<KVLoan>> kv_loans_;
    std::vector<int> base_slots_;
    uint8_t ** loan_ptrs_ = nullptr;
    int32_t * active_slots_ = nullptr;
    int kv_written_ = 0, kv_limit_ = 0;
    void init_kv_loans();
    void resize_kv_loans(int end);
    void protect_kv(int end);
    uint8_t * slot_ptr(int il, int sl) const {
        if (loan_ptrs_ && sl >= base_slots_[il]) return kv_loans_[il][sl - base_slots_[il]].ptr;
        const int s1 = S1_l_[il];
        return sl < s1 ? cache_[il] + (size_t) sl * esz_[il].total : cache2_[il] + (size_t) (sl - s1) * esz_[il].total;
    }
    std::vector<std::vector<int>> cmap_, slot_e_;
    std::vector<std::vector<double>> cnt_;
    uint8_t * stage_ = nullptr;
    int stage_n_ = 8;
    uint8_t * bstage_ = nullptr;  // prompt staging: a layer's uncached experts
    int bstage_n_ = 0, bstage_bufs_ = 0;
    int32_t * bstage_ids_ = nullptr, * bstage_ids_host_ = nullptr;
    struct RefreshJob {
        uint8_t * dst;
        const uint8_t * sg, * su, * sd;
        uint32_t eg, eu, ed;
    };
    RefreshJob * rjobs_ = nullptr;
    void reserve_refresh_jobs();
    void queue_expert(int il, int sl, int e, size_t & njobs);
    void copy_experts(size_t njobs);
    size_t rjobs_cap_ = 0;
    // prompt: the next layer's uncached experts stream in on a second (copy) queue
    std::unique_ptr<sycl::queue> cq_;
    bool pf_on_ = false;
    std::vector<std::vector<int>> pf_idx_;  // [buffer][expert] -> staging index, -1: cached / not streamed
    sycl::event pf_ev_[2];
    const uint8_t ** ptr_dev_ = nullptr;
    const uint8_t ** ptr_host_ = nullptr;
    int32_t * ids_host_ = nullptr;
    void load_slot(int il, int sl, int e);
    void upload_cmap();
    void route_small(int il, int T, const float * x, float * out);
    void moe_shared_b(int il, int T, const float * x, float * out);
    void moe_shared(int il, int T, const float * x, float * dst);
    float * shb_ = nullptr, * sh_t_ = nullptr;
    int32_t * cmap_dev_ = nullptr, * r_ids_ = nullptr;
    const uint8_t ** hptr_dev_ = nullptr, ** r_ptr_ = nullptr;
    uint32_t * cnt_dev_ = nullptr;
    float * r_wts_ = nullptr;
    std::vector<int32_t> cmap_host_;
    void refresh_cache(bool trunk = true, float fill_fraction = 1.0f);
    // device-managed hot-expert cache of the trunk layers (fused path): the top-k kernel admits every missed expert
    // into the slot of the lowest-scored expert not in use (decayed counts on the device), k_fill copies it in
    bool dcache_ = false, dcache_dirty_ = false;
    int nld_ = 0;  // the device-managed layers: the trunk's, and the MTP block's (index n_layer) unless Q4_MTP_HOSTCACHE
    std::unique_ptr<sycl::queue> cq2_;  // fused path: the second compute queue (expert copies beside the kernels)
    int32_t * slote_dev_ = nullptr, * jobs_dev_ = nullptr, * f_ctr_ = nullptr;
    const uint8_t ** f_csrc_ = nullptr;
    float * score_dev_ = nullptr;
    void fill_layer(int il, int T);  // k_fill of the copy jobs k_ftopk2 left for layer il
    void pull_cache();  // device -> host (cmap_, slot_e_, cnt_) of the trunk layers
    void push_cache();  // host -> device
    // CPU mode (Q4_CPU, on by default with the K-quant experts): a pass's missing experts computed by the CPU (CpuMoe)
    // beside the GPU's cached ones; their cache slots filled afterwards on cq2_ (per-layer job lists), each layer's
    // fill finished before that layer's next top-k
    std::shared_ptr<CpuMoe> cpu_;
    int32_t * cpuj_host_ = nullptr, * jobsl_dev_ = nullptr;
    float * cxf_host_ = nullptr, * cy_host_ = nullptr;
    std::vector<sycl::event> fill_ev_;
    std::vector<char> fill_pend_;
    int32_t cpu_seq_ = 0;
    float * smp_lse_ = nullptr, * smp_tv_ = nullptr;
    int32_t * smp_ti_ = nullptr, * smp_io_ = nullptr;
    uint32_t * smp_tk_ = nullptr;
    uint32_t * smp_seen_ = nullptr;
    int smp_seen_words_ = 0;
    std::vector<uint32_t> smp_seen_host_;
    bool smp_seen_dirty_ = false;
    void ensure_sampler();
    std::unique_ptr<sycl::queue> fq_;  // CPU mode: the cache fills (copy engine)
    float * cpu_b_x_ = nullptr, * cpu_b_y_ = nullptr, * cpu_b_w_ = nullptr;
    int cpu_b_cap_ = 0;
    void ensure_cpu_moe();

    void cpu_host(int il, int T, int seq, const sycl::event * rev);
    void fused_moe(int il, int T, int pos0, FGraph * rec, const std::function<void(const char *)> & MK);
    void drain_fills();  // every pending fill done (before the host reads or changes the cache)
    std::vector<float> logits_host_;
};

}  // namespace ink::qwen4
