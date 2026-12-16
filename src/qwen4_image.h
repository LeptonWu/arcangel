#pragma once

namespace ink::qwen4 {

// The Qwen4-35B-A3B interleaved RoPE sections are [11, 11, 10, 0].
// Translate all positions by the same offset so text after the image (including
// graph decode) uses its physical token index. This preserves relative angles.
struct ImageGrid {
    int start = 0, width = 0, height = 0;

    int position(int token, int pair) const {
        if (!width || token >= start + width * height) return token;
        int offset = width * height - (width > height ? width : height);
        if (token < start) return token + offset;
        int i = token - start;
        int axis = pair % 3;
        return start + offset + (axis == 1 ? i / width : axis == 2 ? i % width : 0);
    }
};

}  // namespace ink::qwen4
