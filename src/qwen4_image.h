#pragma once

namespace ink::qwen4 {

// The Qwen4-35B-A3B interleaved RoPE sections are [11, 11, 10, 0].
// Pre-image text keeps its physical index (offset 0), so text-only prefixes
// before an image (such as system prompts) never shift RoPE angles. Each image
// k consumes `w * h` physical KV slots while advancing logical RoPE position
// by `max(w, h)`, accumulating `delta_k = w * h - max(w, h)` so subsequent
// images and text follow cleanly via `token - delta`.
struct ImageSpan {
    int start = 0, width = 0, height = 0;
    int delta_before = 0, row_offset = 0;

    int delta() const {
        if (width <= 0 || height <= 0) return 0;
        return width * height - (width > height ? width : height);
    }
    int delta_after() const { return delta_before + delta(); }
};

struct ImageLayout {
    static constexpr int MAX_IMAGES = 16;
    int base_delta = 0;
    int count = 0;
    ImageSpan spans[MAX_IMAGES] = {};

    int position(int token, int pair) const {
        if (count == 0) return token - base_delta;
        int d = base_delta;
        for (int k = 0; k < count; ++k) {
            const ImageSpan & sp = spans[k];
            if (token < sp.start) return token - d;
            const int n = sp.width * sp.height;
            if (token < sp.start + n) {
                const int base = sp.start - sp.delta_before;
                const int i = token - sp.start;
                const int axis = pair % 3;
                return base + (axis == 1 ? i / sp.width : axis == 2 ? i % sp.width : 0);
            }
            d = sp.delta_after();
        }
        return token - d;
    }
};

struct ImageGrid {
    int start = 0, width = 0, height = 0;

    int position(int token, int pair) const {
        if (!width || !height) return token;
        ImageLayout lay{};
        lay.count = 1;
        lay.spans[0] = ImageSpan{start, width, height, 0, 0};
        return lay.position(token, pair);
    }
};

}  // namespace ink::qwen4
