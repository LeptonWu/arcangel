// Standalone CPU check against the [time, height, width] coordinates from libmtmd.
#include "qwen4_image.h"
#include <algorithm>
#include <cassert>

int main() {
    using ink::qwen4::ImageGrid;
    for (ImageGrid grid : {ImageGrid{5, 20, 15}, ImageGrid{4090, 3, 11}, ImageGrid{0, 1, 1}}) {
        int n = grid.width * grid.height;
        int extent = std::max(grid.width, grid.height);
        for (int i = 0; i < grid.start + n + 8; ++i) {
            for (int k = 0; k < 32; ++k) {
                int ref = i;
                if (i >= grid.start + n) ref -= n - extent;
                else if (i >= grid.start) {
                    int j = i - grid.start;
                    int coord[] = {0, j / grid.width, j % grid.width};
                    ref = grid.start + coord[k % 3];
                }
                assert(grid.position(i, k) - ref == n - extent);
                assert(ImageGrid{}.position(i, k) == i);
            }
        }
    }
}
