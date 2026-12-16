// Standalone benchmark and parity check tool for ink::qwen4::VisionEncoder.
#include "device.h"
#include "qwen4_vision.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::vector<unsigned char> read_bytes(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize n = f.tellg();
    if (n <= 0) throw std::runtime_error("empty file: " + path);
    f.seekg(0, std::ios::beg);
    std::vector<unsigned char> buf((size_t) n);
    if (!f.read((char *) buf.data(), n)) throw std::runtime_error("read failed: " + path);
    return buf;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <mmproj.gguf> <img1> [img2 ...] [--dump <out.bin>] [--profile]\n", argv[0]);
        return 2;
    }
    try {
        const std::string mmproj = argv[1];
        std::vector<std::string> images;
        std::string dump_path;
        for (int i = 2; i < argc; ++i) {
            if (std::string(argv[i]) == "--dump" && i + 1 < argc) {
                dump_path = argv[++i];
            } else if (std::string(argv[i]) == "--profile") {
                const char * pe = std::getenv("ARCANGEL_VISION_PROFILE");
                if (!pe || !*pe || std::strcmp(pe, "0") == 0) setenv("ARCANGEL_VISION_PROFILE", "1", 1);
            } else {
                images.emplace_back(argv[i]);
            }
        }
        if (images.empty()) {
            std::fprintf(stderr, "no image files given\n");
            return 2;
        }

        const char * prof_env = std::getenv("ARCANGEL_VISION_PROFILE");
        const bool enable_gpu_prof = prof_env && *prof_env && std::strcmp(prof_env, "0") != 0 &&
                                     std::strcmp(prof_env, "wall") != 0;

        const auto t0 = std::chrono::steady_clock::now();
        sycl::queue q = ink::make_queue(enable_gpu_prof);
        ink::qwen4::VisionEncoder enc(q, mmproj);
        const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("init: %.1f ms (scratch %.1f MiB)\n", load_ms, (double) enc.scratch_bytes_needed() / (1024.0 * 1024.0));

        std::vector<float> rows((size_t) enc.max_tokens() * enc.proj_dim());
        std::unique_ptr<std::ofstream> dump;
        if (!dump_path.empty()) {
            dump = std::make_unique<std::ofstream>(dump_path, std::ios::binary);
            if (!*dump) throw std::runtime_error("cannot open dump output: " + dump_path);
        }

        for (const auto & path : images) {
            const auto bytes = read_bytes(path);
            uint32_t w = 0, h = 0;
            const auto ts = std::chrono::steady_clock::now();
            enc.encode(bytes.data(), bytes.size(), rows.data(), rows.size(), &w, &h);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
            const uint32_t n_tok = w * h;
            std::printf("%s: grid=%ux%u (%u tok) encode=%.1f ms\n", path.c_str(), w, h, n_tok, ms);
            if (dump) {
                const uint32_t dim = (uint32_t) enc.proj_dim();
                dump->write((const char *) &w, sizeof(w));
                dump->write((const char *) &h, sizeof(h));
                dump->write((const char *) &dim, sizeof(dim));
                dump->write((const char *) rows.data(), (std::streamsize) n_tok * dim * sizeof(float));
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
