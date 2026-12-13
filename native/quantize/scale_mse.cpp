#include "quantize.h"

namespace qat {

// Positive finite half encodings are ordered by value. Anchor every trial to
// the original absmax scale, not to the moving best value.
void search(const float * x, float scale, int steps, Block & best, double & error) {
    const int center = best.scale;
    for (int i = 1; i <= 4; ++i) {
        try_scale(x, center - i, best, error);
        try_scale(x, center + i, best, error);
    }
    for (float ratio : {0.999f, 0.995f, 0.99f, 0.98f}) {
        try_scale(x, ggml_fp32_to_fp16(scale * ratio), best, error);
    }
    // Nested grids; doubling the resolution retains every previous trial.
    int prev = -1;
    for (int i = -steps/2; i < steps/2; ++i) {
        const int bits = ggml_fp32_to_fp16(scale * (1.0f + 0.04f * i / steps));
        if (bits != prev && (bits < center - 4 || bits > center + 4)) {
            try_scale(x, bits, best, error);
        }
        prev = bits;
    }
    // Refine via least squares for fixed codes, then re-round and score.
    for (int iter = 0; iter < 4; ++iter) {
        double numerator = 0;
        int denominator = 0;
        for (int j = 0; j < width; ++j) {
            const int q = best.codes[j];
            numerator += double(x[j]) * q;
            denominator += q * q;
        }
        if (!denominator) break;
        const int before = best.scale;
        const int target = ggml_fp32_to_fp16(float(numerator / denominator));
        try_scale(x, target, best, error);
        if (before == best.scale) break;
    }
}

} // namespace qat
