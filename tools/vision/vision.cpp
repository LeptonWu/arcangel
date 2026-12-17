#include "vision.h"
#include "mtmd-helper.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>

struct ink_vision {
    // Destruction order matters. libmtmd borrows the vocabulary.
    std::unique_ptr<llama_model, decltype(&llama_model_free)> vocab{nullptr, llama_model_free};
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> ctx{nullptr, mtmd_free};

    ink_vision(const char * model, const char * projector, int threads);
};

ink_vision::ink_vision(const char * model, const char * projector, int threads) {
    if (!model || !projector || threads < 1 || threads > 256)
        throw std::runtime_error("expected model and projector paths and 1 to 256 CPU threads");
    static std::once_flag initialized;
    std::call_once(initialized, [] {
        auto log = [](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR)
                std::fputs(text, stderr);
        };
        llama_log_set(log, nullptr);
        mtmd_helper_log_set(log, nullptr);
        llama_backend_init();
    });
    // vocab_only skips llama.cpp's embedding-width check. Verify the
    // projector before reading a fixed number of floats from its output.
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(
        gguf_init_from_file(projector, {true, nullptr}), gguf_free);
    if (!gguf) throw std::runtime_error("cannot open projector");
    auto * g = gguf.get();
    auto dim = gguf_find_key(g, "clip.vision.projection_dim");
    auto type = gguf_find_key(g, "clip.projector_type");
    auto layers = gguf_find_key(g, "clip.vision.is_deepstack_layers");
    if (dim < 0 || gguf_get_kv_type(g, dim) != GGUF_TYPE_UINT32 || gguf_get_val_u32(g, dim) != 2048 ||
        type < 0 || gguf_get_kv_type(g, type) != GGUF_TYPE_STRING ||
        std::strcmp(gguf_get_val_str(g, type), "qwen3vl_merger") != 0 ||
        layers < 0 || gguf_get_kv_type(g, layers) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, layers) != GGUF_TYPE_BOOL)
        throw std::runtime_error("unsupported projector layout");
    for (size_t i = 0; i < gguf_get_arr_n(g, layers); ++i)
        if (static_cast<const uint8_t *>(gguf_get_arr_data(g, layers))[i])
            throw std::runtime_error("DeepStack is unsupported");
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    vocab.reset(llama_model_load_from_file(model, params));
    if (!vocab) throw std::runtime_error("cannot load Qwen4 vocabulary");
    auto opt = mtmd_context_params_default();
    opt.use_gpu = false;
    opt.warmup = false;
    opt.n_threads = threads;
    opt.image_max_tokens = 1024;
    ctx.reset(mtmd_init_from_file(projector, vocab.get(), opt));
    if (!ctx || !mtmd_support_vision(ctx.get()) || !mtmd_decode_use_mrope(ctx.get()))
        throw std::runtime_error("expected a Qwen4 vision projector");
}

static thread_local char error_message[512];

const char * ink_vision_error() {
    return error_message;
}

void ink_vision_free(ink_vision * vision) {
    delete vision;
}

ink_vision * ink_vision_init(const char * model, const char * projector, int threads) {
    error_message[0] = 0;
    try {
        return new ink_vision(model, projector, threads);
    } catch (const std::exception & e) {
        std::snprintf(error_message, sizeof(error_message), "%s", e.what());
    } catch (...) {
        std::snprintf(error_message, sizeof(error_message), "vision initialization failed");
    }
    return nullptr;
}

static int process(ink_vision * vision, const unsigned char * bytes, size_t length, uint32_t w, uint32_t h,
                       float * rows, size_t capacity, uint32_t * width, uint32_t * height) {
    error_message[0] = 0;
    try {
        if (!vision || !bytes || !length || !rows || !width || !height)
            throw std::runtime_error("invalid image input or output buffer");
        auto * ctx = vision->ctx.get();
        mtmd::bitmaps frames;
        std::string markers = mtmd_default_marker();
        if (w || h) {
            if (!w || !h || w % 32 || h % 32 || uint64_t(w) * h > 1024 * 1024 ||
                length != size_t(w) * h * 6)
                throw std::runtime_error("invalid RGB24 video pair");
            for (int i = 0; i < 2; ++i) {
                auto & frame = frames.entries.emplace_back(w, h, bytes + i * (length / 2));
                mtmd_bitmap_set_mergeable(frame.ptr.get(), true);
                mtmd_bitmap_set_is_video(frame.ptr.get(), true);
            }
            markers += mtmd_default_marker();
        } else {
            auto image = mtmd_helper_bitmap_init_from_buf(ctx, bytes, length, false,
                                                          mtmd_helper_init_opt_default());
            frames.entries.emplace_back(image.bitmap);
            if (!image.bitmap || image.video_ctx) throw std::runtime_error("invalid still image");
        }
        auto bitmaps = frames.c_ptr();
        mtmd_input_text prompt{markers.c_str(), markers.size(), false, true};
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        if (mtmd_tokenize(ctx, chunks.ptr.get(), &prompt, bitmaps.data(), bitmaps.size()) || chunks.size() != 3)
            throw std::runtime_error("expected one image between vision markers");
        const auto * chunk = mtmd_input_chunks_get(chunks.ptr.get(), 1);
        const auto * tokens = mtmd_input_chunk_get_tokens_image(chunk);
        const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
        if (!tokens || !n || n > 1024) throw std::runtime_error("unsupported image token count");
        if (capacity < n * 2048) throw std::runtime_error("output buffer too small");
        auto last = mtmd_image_tokens_get_decoder_pos(tokens, 0, n - 1);
        uint32_t grid[] = {last.x + 1, last.y + 1};
        if ((size_t) grid[0] * grid[1] != n) throw std::runtime_error("invalid vision grid");
        for (size_t i = 0; i < n; ++i) {
            auto p = mtmd_image_tokens_get_decoder_pos(tokens, 0, i);
            if (p.t || p.x != i % grid[0] || p.y != i / grid[0]) throw std::runtime_error("unexpected M-RoPE coordinates");
        }
        if (mtmd_encode_chunk(ctx, chunk)) throw std::runtime_error("mtmd_encode_chunk failed");
        const float * data = mtmd_get_output_embd(ctx);
        if (!data) throw std::runtime_error("missing image embeddings");
        std::memcpy(rows, data, n * 2048 * sizeof(float));
        *width = grid[0];
        *height = grid[1];
        return 0;
    } catch (const std::exception & e) {
        std::snprintf(error_message, sizeof(error_message), "%s", e.what());
    } catch (...) {
        std::snprintf(error_message, sizeof(error_message), "vision processing failed");
    }
    return -1;
}

int ink_vision_process(ink_vision * vision, const unsigned char * bytes, size_t length,
                       float * rows, size_t capacity, uint32_t * width, uint32_t * height) {
    return process(vision, bytes, length, 0, 0, rows, capacity, width, height);
}

int ink_vision_process_pair(ink_vision * vision, const unsigned char * bytes, size_t length, uint32_t w, uint32_t h,
                       float * rows, size_t capacity, uint32_t * width, uint32_t * height) {
    if (!w || !h) {
        std::snprintf(error_message, sizeof(error_message), "missing video dimensions");
        return -1;
    }
    return process(vision, bytes, length, w, h, rows, capacity, width, height);
}
