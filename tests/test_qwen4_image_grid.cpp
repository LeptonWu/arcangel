// Standalone CPU check against the [time, height, width] coordinates from libmtmd.
#include "qwen4_image.h"
#include <algorithm>
#include <cassert>
#include <vector>

static int reference_pos(const std::vector<ink::qwen4::ImageSpan> & spans, int token, int pair) {
    int d = 0;
    for (const auto & sp : spans) {
        if (token < sp.start) return token - d;
        const int n = sp.width * sp.height;
        if (token < sp.start + n) {
            const int j = token - sp.start;
            const int coord[] = {0, j / sp.width, j % sp.width};
            return (sp.start - d) + coord[pair % 3];
        }
        d += n - std::max(sp.width, sp.height);
    }
    return token - d;
}

int main() {
    using ink::qwen4::ImageGrid;
    using ink::qwen4::ImageLayout;
    using ink::qwen4::ImageSpan;

    // Legacy single-image helper compatibility (pre-image text stays unshifted: 0 offset).
    for (ImageGrid grid : {ImageGrid{5, 20, 15}, ImageGrid{4090, 3, 11}, ImageGrid{0, 1, 1}}) {
        int n = grid.width * grid.height;
        int extent = std::max(grid.width, grid.height);
        for (int i = 0; i < grid.start + n + 8; ++i) {
            for (int k = 0; k < 32; ++k) {
                int ref = reference_pos({ImageSpan{grid.start, grid.width, grid.height, 0, 0}}, i, k);
                assert(grid.position(i, k) == ref);
                assert(ImageGrid{}.position(i, k) == i);
                if (i < grid.start) assert(grid.position(i, k) == i);
                if (i >= grid.start + n) assert(grid.position(i, k) == i - (n - extent));
            }
        }
    }

    // Multi-image layout (2 and 3 images) and incremental Turn-1 + Turn-2 equivalence.
    std::vector<ImageSpan> three = {
        ImageSpan{5, 9, 6, 0, 0},
        ImageSpan{80, 12, 8, 0, 0},
        ImageSpan{210, 4, 5, 0, 0},
    };
    ImageLayout full{};
    full.base_delta = 0;
    full.count = 3;
    int d = 0;
    for (int i = 0; i < 3; ++i) {
        full.spans[i] = three[i];
        full.spans[i].delta_before = d;
        d = full.spans[i].delta_after();
    }

    // Incremental Turn 2 starting after span 0 (e.g. pos0 = 70), carrying spans 1 & 2:
    ImageLayout turn2{};
    turn2.base_delta = full.spans[0].delta_after();
    turn2.count = 2;
    turn2.spans[0] = full.spans[1];
    turn2.spans[1] = full.spans[2];

    // Turn 3 text-only continuation (count = 0, base_delta = d):
    ImageLayout turn3{d, 0};

    for (int tok = 0; tok < 260; ++tok) {
        for (int pair = 0; pair < 32; ++pair) {
            int ref = reference_pos(three, tok, pair);
            assert(full.position(tok, pair) == ref);
            if (tok >= 65) assert(turn2.position(tok, pair) == ref);
            if (tok >= 230) assert(turn3.position(tok, pair) == ref);
        }
    }
    ImageLayout video{};
    video.count = ImageLayout::MAX_IMAGES;
    std::vector<ImageSpan> spans;
    int delta = 0;
    for (int i = 0; i < video.count; ++i) {
        ImageSpan sp{16 + i * 128, 12, 9, delta, i * 108};
        video.spans[i] = sp;
        spans.push_back(sp);
        delta = sp.delta_after();
    }
    for (int tok = 0; tok < 128 * video.count + 16; ++tok)
        for (int axis = 0; axis < 3; ++axis)
            assert(video.position(tok, axis) == reference_pos(spans, tok, axis));
    return 0;
}
