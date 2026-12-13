#include "quantize.h"

#include <algorithm>
#include <cmath>

namespace qat {

double squared_error(const float * x, const Block & block) {
    const double d = ggml_fp16_to_fp32(block.scale);
    double sum = 0;
    for (int j = 0; j < width; ++j) {
        const double diff = x[j] - d * block.codes[j];
        sum += diff * diff;
    }
    return sum;
}

void try_scale(const float * x, int scale_bits, Block & best, double & error) {
    if (scale_bits <= 0 || scale_bits >= 0x7c00) return;
    Block candidate;
    candidate.scale = static_cast<ggml_fp16_t>(scale_bits);
    const float inv = 1.0f / ggml_fp16_to_fp32(candidate.scale);
    for (int j = 0; j < width; ++j) {
        const float code = std::round(x[j] * inv);
        candidate.codes[j] = static_cast<int8_t>(std::clamp(code, -127.0f, 127.0f));
    }
    const double sse = squared_error(x, candidate);
    if (sse < error) {
        best = candidate;
        error = sse;
    }
}

} // namespace qat
