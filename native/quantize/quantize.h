#pragma once

#include "ggml.h"
#include <cstdint>
#include <string>

namespace qat {

constexpr int width = 32;
struct Block {
    ggml_fp16_t scale;
    int8_t codes[width];
};
static_assert(sizeof(Block) == 34, "Q8_0 layout");

enum class Mode { reference, fp16, mse };
struct Options {
    Mode mode;
    int steps;
    int threads;
};

struct Stats {
    uint64_t blocks = 0, improved = 0, scales = 0, codes = 0;
    double baseline_sse = 0, candidate_sse = 0;
};

// Invalid/overflowing inputs fail the entire conversion. No exceptions inside OpenMP.
bool reference(const float * x, Block & block, float & scale);
double squared_error(const float * x, const Block & block);
void try_scale(const float * x, int scale_bits, Block & best, double & error);
void search(const float * x, float scale, int steps, Block & best, double & error);
void quantize(const float * x, Block * data, int count, const Options & opts, Stats & stats);
Stats convert(const std::string & source, const std::string & baseline,
              const std::string & output, const Options & opts);

} // namespace qat
