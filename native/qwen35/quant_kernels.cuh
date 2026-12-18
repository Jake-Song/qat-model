// Kernels written for this runner: quantized matrix-vector products, the Q4_K embedding
// lookup, a CUDA-core attention for GPUs without BF16 tensor cores, and a KL comparison against
// llama-perplexity's stored reference log-probabilities.
#pragma once
#include "qwenc_kernels.cuh"
#include <cuda_fp16.h>

namespace quant {
using kernels::B;
using kernels::bf;
using kernels::f;
using kernels::rounded;
using kernels::sigmoid;
using kernels::silu;
using kernels::warp_sum;

// ggml's block_q4_K: 256 weights in 8 sub-blocks of 32. Weight = d * sc * q - dmin * m.
// qs[32 g + l] holds weight 64 g + l in its low nibble and weight 64 g + 32 + l in its high one.
struct BlockQ4K {
    __half d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4K) == 144, "Q4_K layout");

constexpr int gemv_threads = 256;

enum class Weight { q4k, q8, q3k, q2k, tq1 };
enum class Out { bf16, f32, swiglu };

// A matrix as the GEMV reads it. Q4_K keeps ggml's blocks. Q8_0 is split at load into the
// codes (rows x K int8) and the block scales (rows x K / 32 half), so every load is aligned.
struct Matrix {
    const void* data = nullptr;
    const __half* scales = nullptr;
    int rows = 0, cols = 0;
    Weight type = Weight::q4k;
};
} // namespace quant

#include "lowbit.cuh"

namespace quant {

__device__ inline void scale_min(int j, const uint8_t* q, float& sc, float& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__device__ inline float warp_max(float x) {
    for (int s = 16; s; s /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, s));
    return x;
}

// Quantize the BF16 input to int8 in blocks of 32, as llama.cpp's q8_1: d = max |x| / 127.
// ds[h] = (d, d * sum of the codes in half-block h), so 16-code pieces get Q4_K's minimum term.
template <int K, int Threads = gemv_threads>
__device__ inline void quantize_input(const B* __restrict__ x, int8_t* q, float2* ds) {
    // Each thread takes 8 consecutive values; four neighbouring threads hold one block of 32.
    // All loads are issued before any reduction, so the prologue costs about one load latency.
    constexpr int vecs = K / 8, rounds = (vecs + Threads - 1) / Threads;
    static_assert(K % 32 == 0, "K must be a multiple of 32");
    uint4 raw[rounds];
#pragma unroll
    for (int j = 0; j < rounds; ++j) {
        const int i = threadIdx.x + Threads * j;
        raw[j] = i < vecs ? __ldg(reinterpret_cast<const uint4*>(x) + i) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int j = 0; j < rounds; ++j) {
        const int i = threadIdx.x + Threads * j;
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw[j]);
        float v[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 t = __bfloat1622float2(p[k]);
            v[2 * k] = t.x;
            v[2 * k + 1] = t.y;
        }
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            amax = fmaxf(amax, fabsf(v[k]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
        const float d = amax / 127.0f;
        int codes[8], sum = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            codes[k] = amax == 0.0f ? 0 : __float2int_rn(v[k] / d);
            sum += codes[k];
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        if (i < vecs) {
            int2 packed;
            packed.x = (codes[0] & 0xFF) | (codes[1] & 0xFF) << 8 | (codes[2] & 0xFF) << 16 |
                       (codes[3] & 0xFF) << 24;
            packed.y = (codes[4] & 0xFF) | (codes[5] & 0xFF) << 8 | (codes[6] & 0xFF) << 16 |
                       (codes[7] & 0xFF) << 24;
            reinterpret_cast<int2*>(q)[i] = packed;
            if (i % 2 == 0)
                ds[i / 2] = make_float2(d, d * float(sum));
        }
    }
    __syncthreads();
}

template <int K>
__global__ void __launch_bounds__(gemv_threads) quantize(const B* __restrict__ x, int8_t* q, float2* ds) {
    quantize_input<K>(x, q, ds);
}

// One 16-byte piece of a row. Q4_K piece u covers positions 16 (u % 2) .. + 15 of nibble group
// g = (u / 2) % 4 of super-block u / 8: 16 weights of sub-block 2g in the low nibbles and 16 of
// sub-block 2g + 1 in the high ones; `head` is the super-block's d, dmin and scales. Q8_0 piece u
// is half u % 2 of block u / 2; head.x holds the block's FP16 scale.
template <Weight W, int K>
__device__ inline void piece_load(const Matrix& m, int row, int u, int4& code, int4& head) {
    if constexpr (W == Weight::q4k) {
        const auto* blk = reinterpret_cast<const unsigned char*>(m.data) +
                          (size_t(row) * (K / 256) + u / 8) * sizeof(BlockQ4K);
        head = __ldg(reinterpret_cast<const int4*>(blk));
        code = __ldg(reinterpret_cast<const int4*>(blk + 16 + 32 * (u / 2 % 4) + 16 * (u % 2)));
    } else if constexpr (W == Weight::q8) {
        code = __ldg(reinterpret_cast<const int4*>(reinterpret_cast<const int8_t*>(m.data) +
                                                   size_t(row) * K + u * 16));
        head.x = __ldg(reinterpret_cast<const unsigned short*>(m.scales) + size_t(row) * (K / 32) + u / 2);
    } else {
        lowbit_load<W, K>(m, row, u, code, head);
    }
}

// The piece's contribution to the dot product with the quantized input.
template <Weight W, int K>
__device__ inline float piece_math(int u, int4 code, int4 head, const int8_t* q, const float2* ds) {
    const int words[4] = {code.x, code.y, code.z, code.w};
    if constexpr (W == Weight::q4k) {
        const int g = u / 2 % 4, at = (u / 8) * 256 + 64 * g + 16 * (u % 2);
        const int4 lo = *reinterpret_cast<const int4*>(q + at);
        const int4 hi = *reinterpret_cast<const int4*>(q + at + 32);
        const int lw[4] = {lo.x, lo.y, lo.z, lo.w}, hw[4] = {hi.x, hi.y, hi.z, hi.w};
        int dlo = 0, dhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            dlo = __dp4a(words[k] & 0x0F0F0F0F, lw[k], dlo);
            dhi = __dp4a((words[k] >> 4) & 0x0F0F0F0F, hw[k], dhi);
        }
        // Scales and minima of sub-blocks 2g and 2g + 1 at once, as llama.cpp's vec_dot_q4_K:
        // 16-bit words of the 12 scale bytes, with selects instead of a divergent branch.
        const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&head.x));
        const uint32_t words3[3] = {uint32_t(head.y), uint32_t(head.z), uint32_t(head.w)};
        auto word16 = [&](int i) { return (words3[i / 2] >> (16 * (i % 2))) & 0xFFFF; };
        const uint32_t sa = word16(g), sb2 = word16(g + 2), sm = word16(g < 2 ? g : g - 2);
        const uint32_t low_sc = sa & 0x3F3F, low_m = sb2 & 0x3F3F;
        const uint32_t high_sc = (sb2 & 0x0F0F) | ((sm & 0xC0C0) >> 2);
        const uint32_t high_m = ((sb2 >> 4) & 0x0F0F) | ((sa & 0xC0C0) >> 2);
        const uint32_t scv = g < 2 ? low_sc : high_sc, mv = g < 2 ? low_m : high_m;
        const float2 a0 = ds[at / 16], a1 = ds[at / 16 + 2];
        return d.x * (float(scv & 0xFF) * a0.x * float(dlo) + float(scv >> 8) * a1.x * float(dhi)) -
               d.y * (float(mv & 0xFF) * a0.y + float(mv >> 8) * a1.y);
    } else if constexpr (W == Weight::q8) {
        const int4 a = *reinterpret_cast<const int4*>(q + u * 16);
        const int aw[4] = {a.x, a.y, a.z, a.w};
        int dot = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            dot = __dp4a(words[k], aw[k], dot);
        return __half2float(__ushort_as_half((unsigned short)head.x)) * ds[u].x * float(dot);
    } else {
        return lowbit_dot<W>(u, code, head, q, ds);
    }
}

// y = W x for a single input vector. L lanes share a row, each taking every L-th 16-byte piece;
// a lane issues the loads of all its pieces before any arithmetic. A block quantizes x once into
// shared memory and then strides over groups of Threads / L rows. Outputs:
//   bf16    y[r] = bf16(W x)
//   f32     y[r] = W x (logits)
//   swiglu  y[r] = bf16(rounded(silu(bf16(Wg x))) * bf16(Wu x)), as qwen.c's swiglu kernel.
// With Pre, the input was quantized beforehand by quantize<K> into (pq, pds) and x is unused.
template <Weight W, int K, Out O, int L, bool Pre = false, int Threads = gemv_threads>
__global__ void __launch_bounds__(Threads)
    gemv(Matrix m, Matrix up, const B* __restrict__ x, void* __restrict__ y,
         const int8_t* __restrict__ pq = nullptr, const float2* __restrict__ pds = nullptr) {
    constexpr int pieces = W == Weight::q8 ? K / 16 : K / 32, rows_per_block = Threads / L;
    static_assert(Threads % 32 == 0, "quantization requires full warps");
    constexpr int per = (pieces + L - 1) / L, mats = O == Out::swiglu ? 2 : 1;
    static_assert(32 % L == 0, "a row's lanes must sit in one warp");
    __shared__ __align__(16) int8_t sq[Pre ? 16 : K];
    __shared__ float2 sds[Pre ? 1 : K / 16];
    const int8_t* q = sq;
    const float2* ds = sds;
    if constexpr (Pre) {
        q = pq;
        ds = pds;
    } else {
        quantize_input<K, Threads>(x, sq, sds);
    }
    const int lane = threadIdx.x % L;
    for (int row = blockIdx.x * rows_per_block + threadIdx.x / L; row < m.rows;
         row += gridDim.x * rows_per_block) {
        int4 code[mats][per], head[mats][per];
#pragma unroll
        for (int j = 0; j < per; ++j) {
            const int piece = lane + L * j;
            if (pieces % L && piece >= pieces)
                break;
            piece_load<W, K>(m, row, piece, code[0][j], head[0][j]);
            if constexpr (O == Out::swiglu)
                piece_load<W, K>(up, row, piece, code[mats - 1][j], head[mats - 1][j]);
        }
        float acc[mats] = {};
#pragma unroll
        for (int j = 0; j < per; ++j) {
            const int piece = lane + L * j;
            if (pieces % L && piece >= pieces)
                break;
#pragma unroll
            for (int k = 0; k < mats; ++k)
                acc[k] += piece_math<W, K>(piece, code[k][j], head[k][j], q, ds);
        }
#pragma unroll
        for (int s = L / 2; s; s /= 2)
#pragma unroll
            for (int k = 0; k < mats; ++k)
                acc[k] += __shfl_xor_sync(0xffffffff, acc[k], s);
        if (lane)
            continue;
        if constexpr (O == Out::f32)
            static_cast<float*>(y)[row] = acc[0];
        else if constexpr (O == Out::bf16)
            static_cast<B*>(y)[row] = bf(acc[0]);
        else
            static_cast<B*>(y)[row] = bf(rounded(silu(rounded(acc[0]))) * rounded(acc[mats - 1]));
    }
}

// Dequantize row rows[0].token of the Q4_K embedding table to BF16, as ggml's dequantize_row_q4_K.
__global__ void embed_q4k(const Row* __restrict__ rows, const BlockQ4K* __restrict__ table,
                          B* __restrict__ x, int hidden) {
    const BlockQ4K* row = table + size_t(rows[0].token) * (hidden / 256);
    for (int e = threadIdx.x; e < hidden; e += blockDim.x) {
        const BlockQ4K& b = row[e / 256];
        const int j = e % 256, g = j / 64, high = j % 64 >= 32;
        float sc, m;
        scale_min(2 * g + high, b.scales, sc, m);
        const int code = (b.qs[32 * g + j % 32] >> (4 * high)) & 15;
        x[e] = bf(__half2float(b.d) * sc * float(code) - __half2float(b.dmin) * m);
    }
}

// Attention on CUDA cores for GPUs without BF16 mma.sync (SM < 80), used to validate the runner
// on Turing. A block takes one KV head, its query heads and one range of 32-key stages, as a
// block of qwen.c's attention does, and writes the same unnormalized partial outputs and
// (log2 maximum, sum) statistics, so qwen.c's merge_attention finishes it. Softmax weights are
// rounded to BF16 and summed after rounding, as there.
template <int D, int Group, int Span>
__global__ void attention_cuda_cores(const B* __restrict__ q, const Row* __restrict__ rows,
                                     const int* __restrict__ pages, const B* __restrict__ cache,
                                     float* __restrict__ partial, float2* __restrict__ stats,
                                     int kvh, int page_stride) {
    constexpr int stage = 32, keys = Span * stage;
    __shared__ float query[Group][D], weights[Group][keys], peak[Group], total[Group];
    const int kv = blockIdx.y, split = blockIdx.x, kvwidth = kvh * D;
    const Row r = rows[0];
    const int first = split * Span, end = min(first + Span, r.pos / stage + 1);
    if (first >= end)
        return;
    const int key0 = first * stage, count = min(end * stage, r.pos + 1) - key0;
    const float scale = rsqrtf(float(D)) * 1.44269504f;
    for (int i = threadIdx.x; i < Group * D; i += blockDim.x)
        query[i / D][i % D] = f(q[size_t(kv * Group + i / D) * D + i % D]);
    __syncthreads();
    auto at = [&](int t) {
        return cache + (size_t(pages[r.slot * page_stride + t / page_size]) * page_size +
                        t % page_size) * 2 * kvwidth + kv * D;
    };
    if (threadIdx.x < count) {
        const uint4* k = reinterpret_cast<const uint4*>(at(key0 + threadIdx.x));
        float s[Group] = {};
        for (int c = 0; c < D / 8; ++c) {
            const uint4 v = k[c];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 kf = __bfloat1622float2(p[i]);
#pragma unroll
                for (int h = 0; h < Group; ++h)
                    s[h] += query[h][8 * c + 2 * i] * kf.x + query[h][8 * c + 2 * i + 1] * kf.y;
            }
        }
#pragma unroll
        for (int h = 0; h < Group; ++h)
            weights[h][threadIdx.x] = s[h] * scale;
    }
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp < Group) {
        float top = -CUDART_INF_F;
        for (int t = lane; t < count; t += 32)
            top = fmaxf(top, weights[warp][t]);
        top = warp_max(top);
        float sum = 0.0f;
        for (int t = lane; t < count; t += 32) {
            const float w = rounded(exp2f(weights[warp][t] - top));
            weights[warp][t] = w;
            sum += w;
        }
        sum = warp_sum(sum);
        if (!lane) {
            peak[warp] = top;
            total[warp] = sum;
        }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float value[Group] = {};
        for (int t = 0; t < count; ++t) {
            const float v = f(at(key0 + t)[kvwidth + d]);
#pragma unroll
            for (int h = 0; h < Group; ++h)
                value[h] += weights[h][t] * v;
        }
#pragma unroll
        for (int h = 0; h < Group; ++h) {
            const size_t s = (size_t(kv) * gridDim.x + split) * Group + h;
            partial[s * D + d] = value[h];
            if (!d)
                stats[s] = make_float2(peak[h], total[h]);
        }
    }
}

// Statistics of one position against llama-perplexity's stored base log-probabilities:
// base = [scale, min_log_prob as 2 floats][uint16 per token], as tools/perplexity writes them.
struct TokenKl {
    float kld, nll, nll_base;
    int same_top;
};

__global__ void compare_logits(const float* __restrict__ logits, const uint16_t* __restrict__ base,
                               int vocab, int target, TokenKl* __restrict__ out) {
    __shared__ float red[32];
    __shared__ int red_i[32];
    const float* d = reinterpret_cast<const float*>(base);
    const float scale = d[0], min_log_prob = d[1];
    const uint16_t* lp = base + 4;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, warps = blockDim.x / 32;

    // Maxima (first index on ties, as the host loops) of ours and of the base.
    float top = -CUDART_INF_F, base_top = -CUDART_INF_F;
    int arg = INT_MAX, base_arg = INT_MAX;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = logits[i];
        if (v > top || (v == top && i < arg)) {
            top = v;
            arg = i;
        }
        const float b = scale * lp[i] + min_log_prob;
        if (b > base_top || (b == base_top && i < base_arg)) {
            base_top = b;
            base_arg = i;
        }
    }
    auto argmax = [&](float& v, int& i) {
        for (int s = 16; s; s /= 2) {
            const float ov = __shfl_xor_sync(0xffffffff, v, s);
            const int oi = __shfl_xor_sync(0xffffffff, i, s);
            if (ov > v || (ov == v && oi < i)) {
                v = ov;
                i = oi;
            }
        }
        if (!lane) {
            red[warp] = v;
            red_i[warp] = i;
        }
        __syncthreads();
        v = red[0];
        i = red_i[0];
        for (int w = 1; w < warps; ++w)
            if (red[w] > v || (red[w] == v && red_i[w] < i)) {
                v = red[w];
                i = red_i[w];
            }
        __syncthreads();
    };
    argmax(top, arg);
    argmax(base_top, base_arg);

    float sum_exp = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x)
        sum_exp += expf(logits[i] - top);
    sum_exp = kernels::block_sum(sum_exp);
    const float log_norm = top + logf(sum_exp);

    float kld = 0.0f;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float b = scale * lp[i] + min_log_prob;
        if (b > -16.0f)
            kld += expf(b) * (b - logits[i] + log_norm);
    }
    __syncthreads();
    kld = kernels::block_sum(kld);
    if (!threadIdx.x)
        *out = {kld, log_norm - logits[target], -(scale * lp[target] + min_log_prob),
                int(arg == base_arg)};
}
} // namespace quant
