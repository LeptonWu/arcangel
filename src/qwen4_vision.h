// Native SYCL + oneMKL GPU vision encoder for Qwen4-35B-A3B (`qwen3vl_merger`, no DeepStack).
// Uses Wuffs for PNG/JPEG decoding, keeps weights in pinned host RAM with double-buffered async
// layer streaming by default, and can borrow qwen4::Engine's idle rollback buffer for scratch so
// 8 GB Arc A580 GPUs pay zero permanent VRAM cost.
#pragma once

#include "gguf_file.h"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink::qwen4 {

class VisionEncoder {
public:
    // Attached constructor: shares the inference queue `q`, copy queue `cq`, and optionally borrows
    // idle device scratch `ext_scratch` (e.g. Engine::vision_scratch) of at least `ext_scratch_bytes`.
    VisionEncoder(sycl::queue & q, sycl::queue & cq, const std::string & mmproj_path,
                  void * ext_scratch = nullptr, size_t ext_scratch_bytes = 0);
    // Standalone constructor: creates an internal copy queue and allocates its own device scratch.
    VisionEncoder(sycl::queue & q, const std::string & mmproj_path);
    ~VisionEncoder();

    VisionEncoder(const VisionEncoder &) = delete;
    VisionEncoder & operator=(const VisionEncoder &) = delete;

    // With pair_w and pair_h, bytes holds two contiguous RGB24 frames already aligned
    // to the patch grid. Otherwise decode PNG/JPEG bytes, preprocess on CPU, run GPU ViT + merger, and copy float32 embeddings
    // ([(*out_w) * (*out_h)][proj_dim()]) into `out_rows`. Throws std::runtime_error on failure.
    void encode(const unsigned char * bytes, size_t len, float * out_rows, size_t capacity,
                uint32_t * out_w, uint32_t * out_h,
                uint32_t pair_w = 0, uint32_t pair_h = 0);

    int proj_dim() const { return proj_dim_; }
    int max_tokens() const { return max_tokens_; }
    bool using_vram_weights() const { return vram_weights_; }
    bool borrowing_scratch() const { return !scratch_owned_; }
    size_t scratch_bytes_needed() const { return scratch_need_; }

private:
    struct LayerOffsets {
        size_t qkv_w = 0, o_w = 0, ff_up_w = 0, ff_dn_w = 0;
        size_t ln1_w = 0, ln1_b = 0, qkv_b = 0, o_b = 0;
        size_t ln2_w = 0, ln2_b = 0, ff_up_b = 0, ff_dn_b = 0;
    };
    struct MergerOffsets {
        size_t post_ln_w = 0, post_ln_b = 0;
        size_t mm0_w = 0, mm0_b = 0, mm2_w = 0, mm2_b = 0;
    };

    void init(const std::string & mmproj_path, void * ext_scratch, size_t ext_scratch_bytes);
    void cleanup() noexcept;
    void * alloc_host_buf(size_t bytes);
    uint8_t * alloc_dev_buf(size_t bytes);

    sycl::queue & q_;
    std::unique_ptr<sycl::queue> cq_own_;
    sycl::queue * cq_ = nullptr;

    // Model hyperparameters from GGUF
    int n_layer_ = 0;
    int n_embd_ = 0;
    int n_head_ = 0;
    int d_head_ = 0;
    int n_ff_ = 0;
    int patch_size_ = 16;
    int n_merge_ = 2;
    int proj_dim_ = 2048;
    int min_tokens_ = 8;
    int max_tokens_ = 1024;
    int max_n_pos_ = 4096;
    int n_per_side_ = 48;
    float ln_eps_ = 1e-6f;
    float image_mean_[3] = {0.5f, 0.5f, 0.5f};
    float image_std_[3] = {0.5f, 0.5f, 0.5f};

    // Packing layout for streamed / VRAM weights
    LayerOffsets loff_;
    MergerOffsets moff_;
    size_t layer_bytes_ = 0;
    size_t mm_bytes_ = 0;
    size_t patch_w_bytes_ = 0;

    // Host/device weight storage
    bool vram_weights_ = false;
    bool sync_copy_ = false;
    const uint8_t * patch_w_host_ = nullptr;
    const uint8_t * patch_w_dev_ = nullptr;
    std::vector<const uint8_t *> layers_host_;
    std::vector<const uint8_t *> layers_dev_;
    const uint8_t * mm_host_ = nullptr;
    const uint8_t * mm_dev_ = nullptr;
    std::vector<float> patch_bias_host_;
    std::vector<float> pos_embd_host_;

    // Host staging buffers for per-image CPU->GPU inputs (sized for max_n_pos_)
    uint16_t * patches_h_host_ = nullptr;
    float * pos_host_ = nullptr;
    int32_t * pos_yx_host_ = nullptr;

    // Device scratch layout (borrowed from ext_scratch or owned)
    uint8_t * scratch_base_ = nullptr;
    bool scratch_owned_ = false;
    size_t scratch_need_ = 0;
    size_t w_stage_bytes_ = 0;
    uint8_t * w_stage_dev_ = nullptr;
    float * x_res_dev_ = nullptr;
    int32_t * pos_yx_dev_ = nullptr;
    uint8_t * work_dev_ = nullptr;
    size_t work_bytes_ = 0;

    // Aliased stage offsets inside work_dev_
    size_t off_patches_h_ = 0;
    size_t off_patch_f32_ = 0;
    size_t off_x_ln_h_ = 0;
    size_t off_qkv_f32_ = 0;
    size_t off_qkv_h_ = 0;
    size_t off_attn_out_f32_ = 0;
    size_t off_s_f32_ = 0;
    size_t off_ph_f16_ = 0;
    size_t off_attn_out_h_ = 0;
    size_t off_o_f32_ = 0;
    size_t off_ffn_x_h_ = 0;
    size_t off_ffn_up_f32_ = 0;
    size_t off_ffn_act_h_ = 0;
    size_t off_ffn_dn_f32_ = 0;
    size_t off_post_h_ = 0;
    size_t off_mm0_f32_ = 0;
    size_t off_mm0_act_h_ = 0;
    size_t off_mm2_f32_ = 0;
    int attn_qt_ = 1024;
    int ffn_chunk_ = 2048;

    // Track allocations with exact free method
    std::vector<void *> dev_allocs_;
    std::vector<void *> sycl_host_allocs_;
    std::vector<void *> std_host_allocs_;
};

}  // namespace ink::qwen4
