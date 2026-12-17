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

// Only a pointer and two integers cross the SYCL kernel argument boundary.
// Binary search avoids scanning hundreds of preceding video grids per lane.
struct ImageLayoutView {
    int base_delta, count;
    const ImageSpan * spans;

    int position(int token, int pair) const {
        int lo = 0, hi = count;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (spans[mid].start <= token) lo = mid + 1;
            else hi = mid;
        }
        if (!lo) return token - base_delta;
        const ImageSpan & sp = spans[lo - 1];
        const int i = token - sp.start;
        if (i >= sp.width * sp.height) return token - sp.delta_after();
        const int axis = pair % 3;
        return sp.start - sp.delta_before + (axis == 1 ? i / sp.width : axis == 2 ? i % sp.width : 0);
    }
};

struct ImageLayout {
    static constexpr int MAX_IMAGES = 768 + 16;  // 96K at 128 tokens per group plus stills
    int base_delta = 0;
    int count = 0;
    ImageSpan spans[MAX_IMAGES] = {};

    int position(int token, int pair) const {
        return ImageLayoutView{base_delta, count, spans}.position(token, pair);
    }
};

struct ImageGrid {
    int start = 0, width = 0, height = 0;

    int position(int token, int pair) const {
        if (!width || !height) return token;
        ImageSpan span{start, width, height, 0, 0};
        return ImageLayoutView{0, 1, &span}.position(token, pair);
    }
};

}  // namespace ink::qwen4
