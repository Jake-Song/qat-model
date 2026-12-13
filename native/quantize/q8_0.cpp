#include "quantize.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace qat {

bool reference(const float * x, Block & block, float & scale) {
    float peak = 0;
    for (int j = 0; j < width; ++j) {
        if (!std::isfinite(x[j])) return false;
        peak = std::max(peak, std::abs(x[j]));
    }
    scale = peak / 127.0f;
    block.scale = ggml_fp32_to_fp16(scale);
    if (block.scale >= 0x7c00) return false;
    // Match llama.cpp's FP32 reciprocal and roundf, including half-way cases.
    const float inv = scale == 0 ? 0 : 1.0f / scale;
    if (!std::isfinite(inv)) {
        // Tiny finite BF16 weights can overflow the FP32 reciprocal. Avoid
        // converting infinities to int8. Accept only an all-zero R2 block,
        // checked byte for byte by quantize() just like every ordinary block.
        if (block.scale != 0) return false;
        block = {};
        return true;
    }
    for (int j = 0; j < width; ++j) {
        block.codes[j] = static_cast<int8_t>(std::round(x[j] * inv));
    }
    return true;
}

void quantize(const float * x, Block * data, int count, const Options & opts, Stats & stats) {
    struct Result {
        double before, after;
        int codes, scales;
        bool valid;
    };
    std::vector<Result> results(count);
    #pragma omp parallel for num_threads(opts.threads) schedule(static) if(count >= 512)
    for (int i = 0; i < count; ++i) {
        const float * w = x + width*i;
        Block best;
        float scale;
        const Block & r2 = data[i];
        if (!reference(w, best, scale) || std::memcmp(&best, &r2, sizeof(Block)) != 0) continue;
        Result & r = results[i];
        r.valid = true;
        r.before = r.after = squared_error(w, best);
        // A zero stored scale also covers FP16 underflow. Keep the reference codes.
        if (opts.mode != Mode::reference && best.scale != 0) {
            try_scale(w, best.scale, best, r.after);
            if (opts.mode == Mode::mse) search(w, scale, opts.steps, best, r.after);
        }
        r.scales = best.scale != r2.scale;
        for (int j = 0; j < width; ++j) r.codes += best.codes[j] != r2.codes[j];
        data[i] = best;
    }
    // Stable accumulation order regardless of thread count.
    for (const auto & r : results) {
        if (!r.valid) {
            const int i = int(&r - results.data());
            const float * w = x + width*i;
            Block expected{};
            float scale = 0;
            const bool valid = reference(w, expected, scale);
            std::ostringstream details;
            details << "invalid source or R2 mismatch at global Q8 block " << stats.blocks
                    << " valid=" << valid << " scale=" << scale
                    << " expected_bits=" << expected.scale << " R2_bits=" << data[i].scale;
            for (int j = 0; j < width; ++j) {
                if (!valid || expected.codes[j] != data[i].codes[j])
                    details << " [" << j << "]=" << w[j] << " expected="
                            << int(expected.codes[j]) << " R2=" << int(data[i].codes[j]);
            }
            throw std::runtime_error(details.str());
        }
        ++stats.blocks;
        stats.improved += r.after < r.before;
        stats.scales += r.scales;
        stats.codes += r.codes;
        stats.baseline_sse += r.before;
        stats.candidate_sse += r.after;
    }
}

} // namespace qat
