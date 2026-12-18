// Decode kernels taken from qwen.c (github.com/Jake-Song/qwen.c, commit 0bcdc59, src/kernels.cuh).
// Bodies are unchanged except where marked "qat-model:". Activations stay BF16 as in qwen.c.
// The GGUF differs from the HF checkpoint qwen.c reads; the loader absorbs most of it
// (norm weights minus 1, A_log from ssm_a), and delta_scan maps value heads to key heads in
// llama.cpp's tiled order instead of HF's grouped order.
#pragma once
#include <climits>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <type_traits>

// qat-model: CUDA 12.0 declares __bfloat1622float2 for the host and SM80+ only. Local builds for
// Turing (SM75) get the same conversion here.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
__device__ inline float2 __bfloat1622float2(const __nv_bfloat162 a) {
    return make_float2(__low2float(a), __high2float(a));
}
#endif

// qat-model: the parts of qwen.c's engine.hpp these kernels use.
constexpr int page_size = 16;
struct Row {
    int token, slot, pos;
};
struct Segment {
    int first, length, slot, position;
    int draft = -1;
    int accepted_journal = -1, accepted_drafts = 0;
};
struct Sample {
    int row;
    float temperature;
    uint64_t seed;
};

namespace kernels {
using B = __nv_bfloat16;
__device__ inline float f(B x) {
    return __bfloat162float(x);
}
// qat-model: lets sample_tiles read FP32 logits.
__device__ inline float f(float x) {
    return x;
}
__device__ inline B bf(float x) {
    return __float2bfloat16_rn(x);
}
__device__ inline float rounded(float x) {
    return f(bf(x));
}
__device__ inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ inline float silu(float x) {
    return x * sigmoid(x);
}
__device__ inline float warp_sum(float x) {
    for (int s = 16; s; s /= 2)
        x += __shfl_xor_sync(0xffffffff, x, s);

    return x;
}
__device__ inline float block_sum(float x) {
    __shared__ float sums[32];
    x = warp_sum(x);

    if ((threadIdx.x & 31) == 0)
        sums[threadIdx.x / 32] = x;

    __syncthreads();

    if (threadIdx.x < 32) {
        x = warp_sum(threadIdx.x < blockDim.x / 32 ? sums[threadIdx.x] : 0.0f);

        if (!threadIdx.x)
            sums[0] = x;
    }

    __syncthreads();
    return sums[0];
}

__global__ void norm(const B* __restrict__ x, const float* __restrict__ w, B* __restrict__ out,
                     int width, float eps, const Sample* __restrict__ select = nullptr) {
    size_t src = size_t(select ? select[blockIdx.x].row : int(blockIdx.x)) * width;
    const B* xp = x + src;
    B* op = out + size_t(blockIdx.x) * width;
    if ((width & 7) == 0) {
        const int vecs = width >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(xp);
        uint4* o4 = reinterpret_cast<uint4*>(op);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float sum = 0.0f;
        if (vecs <= blockDim.x) {
            uint4 xv{};
            if (threadIdx.x < vecs) {
                xv = x4[threadIdx.x];
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 vf = __bfloat1622float2(p[k]);
                    sum += vf.x * vf.x + vf.y * vf.y;
                }
            }
            float scale = rsqrtf(block_sum(sum) / width + eps);
            if (threadIdx.x < vecs) {
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float4 wa = w4[2 * threadIdx.x];
                float4 wb = w4[2 * threadIdx.x + 1];
                float2 v0 = __bfloat1622float2(p[0]);
                float2 v1 = __bfloat1622float2(p[1]);
                float2 v2 = __bfloat1622float2(p[2]);
                float2 v3 = __bfloat1622float2(p[3]);
                uint4 ov;
                __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&ov);
                q[0] = __floats2bfloat162_rn(v0.x * scale * (1.0f + wa.x),
                                             v0.y * scale * (1.0f + wa.y));
                q[1] = __floats2bfloat162_rn(v1.x * scale * (1.0f + wa.z),
                                             v1.y * scale * (1.0f + wa.w));
                q[2] = __floats2bfloat162_rn(v2.x * scale * (1.0f + wb.x),
                                             v2.y * scale * (1.0f + wb.y));
                q[3] = __floats2bfloat162_rn(v3.x * scale * (1.0f + wb.z),
                                             v3.y * scale * (1.0f + wb.w));
                o4[threadIdx.x] = ov;
            }
            return;
        }
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            uint4 xv = x4[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 vf = __bfloat1622float2(p[k]);
                sum += vf.x * vf.x + vf.y * vf.y;
            }
        }
        float scale = rsqrtf(block_sum(sum) / width + eps);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            uint4 xv = x4[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float4 wa = w4[2 * i];
            float4 wb = w4[2 * i + 1];
            float2 v0 = __bfloat1622float2(p[0]);
            float2 v1 = __bfloat1622float2(p[1]);
            float2 v2 = __bfloat1622float2(p[2]);
            float2 v3 = __bfloat1622float2(p[3]);
            uint4 ov;
            __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&ov);
            q[0] = __floats2bfloat162_rn(v0.x * scale * (1.0f + wa.x),
                                         v0.y * scale * (1.0f + wa.y));
            q[1] = __floats2bfloat162_rn(v1.x * scale * (1.0f + wa.z),
                                         v1.y * scale * (1.0f + wa.w));
            q[2] = __floats2bfloat162_rn(v2.x * scale * (1.0f + wb.x),
                                         v2.y * scale * (1.0f + wb.y));
            q[3] = __floats2bfloat162_rn(v3.x * scale * (1.0f + wb.z),
                                         v3.y * scale * (1.0f + wb.w));
            o4[i] = ov;
        }
        return;
    }

    float sum = 0;

    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float a = f(xp[i]);
        sum += a * a;
    }

    float scale = rsqrtf(block_sum(sum) / width + eps);

    for (int i = threadIdx.x; i < width; i += blockDim.x)
        op[i] = bf(f(xp[i]) * scale * (1.0f + w[i]));
}

// Fused residual add + RMSNorm: x[row] = bf(x[row] + y[row]), out[row] = rmsnorm(x[row], w).
__global__ void residual_norm(B* __restrict__ x, const B* __restrict__ y,
                              const float* __restrict__ w, B* __restrict__ out, int width,
                              float eps) {
    const size_t base = size_t(blockIdx.x) * width;
    B* xp = x + base;
    const B* yp = y + base;
    B* op = out + base;
    if ((width & 7) == 0) {
        const int vecs = width >> 3;
        uint4* x4 = reinterpret_cast<uint4*>(xp);
        const uint4* y4 = reinterpret_cast<const uint4*>(yp);
        uint4* o4 = reinterpret_cast<uint4*>(op);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float sum = 0.0f;
        if (vecs <= blockDim.x) {
            uint4 xv{};
            if (threadIdx.x < vecs) {
                uint4 av = x4[threadIdx.x];
                uint4 bv = y4[threadIdx.x];
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
                const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
                __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&xv);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 af = __bfloat1622float2(ap[k]);
                    float2 bf2 = __bfloat1622float2(bp[k]);
                    __nv_bfloat162 r2 = __floats2bfloat162_rn(af.x + bf2.x, af.y + bf2.y);
                    rp[k] = r2;
                    float2 rf = __bfloat1622float2(r2);
                    sum += rf.x * rf.x + rf.y * rf.y;
                }
                x4[threadIdx.x] = xv;
            }
            float scale = rsqrtf(block_sum(sum) / width + eps);
            if (threadIdx.x < vecs) {
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float4 wa = w4[2 * threadIdx.x];
                float4 wb = w4[2 * threadIdx.x + 1];
                float2 v0 = __bfloat1622float2(rp[0]);
                float2 v1 = __bfloat1622float2(rp[1]);
                float2 v2 = __bfloat1622float2(rp[2]);
                float2 v3 = __bfloat1622float2(rp[3]);
                uint4 ov;
                __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&ov);
                q[0] = __floats2bfloat162_rn(v0.x * scale * (1.0f + wa.x),
                                             v0.y * scale * (1.0f + wa.y));
                q[1] = __floats2bfloat162_rn(v1.x * scale * (1.0f + wa.z),
                                             v1.y * scale * (1.0f + wa.w));
                q[2] = __floats2bfloat162_rn(v2.x * scale * (1.0f + wb.x),
                                             v2.y * scale * (1.0f + wb.y));
                q[3] = __floats2bfloat162_rn(v3.x * scale * (1.0f + wb.z),
                                             v3.y * scale * (1.0f + wb.w));
                o4[threadIdx.x] = ov;
            }
            return;
        }
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            uint4 av = x4[i];
            uint4 bv = y4[i];
            const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
            uint4 rv;
            __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&rv);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 af = __bfloat1622float2(ap[k]);
                float2 bf2 = __bfloat1622float2(bp[k]);
                __nv_bfloat162 r2 = __floats2bfloat162_rn(af.x + bf2.x, af.y + bf2.y);
                rp[k] = r2;
                float2 rf = __bfloat1622float2(r2);
                sum += rf.x * rf.x + rf.y * rf.y;
            }
            x4[i] = rv;
        }
        float scale = rsqrtf(block_sum(sum) / width + eps);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            uint4 xv = x4[i];
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float4 wa = w4[2 * i];
            float4 wb = w4[2 * i + 1];
            float2 v0 = __bfloat1622float2(rp[0]);
            float2 v1 = __bfloat1622float2(rp[1]);
            float2 v2 = __bfloat1622float2(rp[2]);
            float2 v3 = __bfloat1622float2(rp[3]);
            uint4 ov;
            __nv_bfloat162* q = reinterpret_cast<__nv_bfloat162*>(&ov);
            q[0] = __floats2bfloat162_rn(v0.x * scale * (1.0f + wa.x),
                                         v0.y * scale * (1.0f + wa.y));
            q[1] = __floats2bfloat162_rn(v1.x * scale * (1.0f + wa.z),
                                         v1.y * scale * (1.0f + wa.w));
            q[2] = __floats2bfloat162_rn(v2.x * scale * (1.0f + wb.x),
                                         v2.y * scale * (1.0f + wb.y));
            q[3] = __floats2bfloat162_rn(v3.x * scale * (1.0f + wb.z),
                                         v3.y * scale * (1.0f + wb.w));
            o4[i] = ov;
        }
        return;
    }

    float sum = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        B r = bf(f(xp[i]) + f(yp[i]));
        xp[i] = r;
        float a = f(r);
        sum += a * a;
    }
    float scale = rsqrtf(block_sum(sum) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        op[i] = bf(f(xp[i]) * scale * (1.0f + w[i]));
}

// Fast warp-per-head path for head_dim == 256, rotary divisible by 16 with power-of-2 half.
// Grid: (n, ceil((heads + kvh) / 8)), Block: 256 (8 warps, zero SMEM, zero __syncthreads, zero powf).
__global__ void prepare_attention_256(const B* __restrict__ proj, const Row* __restrict__ rows,
                                      const int* __restrict__ pages, const float* __restrict__ qw,
                                      const float* __restrict__ kw,
                                      const float* __restrict__ inv_freq, B* __restrict__ q,
                                      B* __restrict__ cache, int heads, int kvh, int rotary,
                                      float eps, int page_stride) {
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + warp;
    if (h >= heads + kvh)
        return;

    const bool key = h >= heads;
    const int qwidth = heads * 256, kvwidth = kvh * 256, pitch = 2 * (qwidth + kvwidth);
    const B* base = proj + size_t(row) * pitch;
    const int off = key ? 2 * qwidth + (h - heads) * 256 : 2 * h * 256;

    const uint4 xv = reinterpret_cast<const uint4*>(base + off)[lane];
    const float4* wp = reinterpret_cast<const float4*>(key ? kw : qw);
    const float4 wa = wp[2 * lane], wb = wp[2 * lane + 1];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const float2 x0 = __bfloat1622float2(xp[0]);
    const float2 x1 = __bfloat1622float2(xp[1]);
    const float2 x2 = __bfloat1622float2(xp[2]);
    const float2 x3 = __bfloat1622float2(xp[3]);

    const float sq = x0.x * x0.x + x0.y * x0.y + x1.x * x1.x + x1.y * x1.y + x2.x * x2.x +
                     x2.y * x2.y + x3.x * x3.x + x3.y * x3.y;
    const float scale = rsqrtf(warp_sum(sq) * (1.0f / 256.0f) + eps);

    float v[8] = {
        rounded(x0.x * scale * (1.0f + wa.x)), rounded(x0.y * scale * (1.0f + wa.y)),
        rounded(x1.x * scale * (1.0f + wa.z)), rounded(x1.y * scale * (1.0f + wa.w)),
        rounded(x2.x * scale * (1.0f + wb.x)), rounded(x2.y * scale * (1.0f + wb.y)),
        rounded(x3.x * scale * (1.0f + wb.z)), rounded(x3.y * scale * (1.0f + wb.w)),
    };

    const Row r = rows[row];
    const int half = rotary >> 1;
    const int xor_dist = half >> 3;
    float peer[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        peer[k] = __shfl_xor_sync(0xffffffff, v[k], xor_dist);

    const int base_i = lane << 3;
    if (base_i < rotary) {
        const bool first_half = base_i < half;
        const int j0 = base_i & (half - 1);
        const float4 f0 = *reinterpret_cast<const float4*>(inv_freq + j0);
        const float4 f1 = *reinterpret_cast<const float4*>(inv_freq + j0 + 4);
        const float freqs[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        const float pos_f = float(r.pos);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float s, c;
            sincosf(pos_f * freqs[k], &s, &c);
            const float rot = first_half ? -peer[k] : peer[k];
            v[k] = rounded(v[k] * rounded(c)) + rounded(rot * rounded(s));
        }
    }

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(v[0], v[1]);
    op[1] = __floats2bfloat162_rn(v[2], v[3]);
    op[2] = __floats2bfloat162_rn(v[4], v[5]);
    op[3] = __floats2bfloat162_rn(v[6], v[7]);

    if (!key) {
        reinterpret_cast<uint4*>(q + size_t(row) * qwidth + h * 256)[lane] = ov;
        return;
    }

    const int page = pages[r.slot * page_stride + r.pos / page_size];
    B* dst =
        cache + (size_t(page) * page_size + r.pos % page_size) * 2 * kvwidth + (h - heads) * 256;
    reinterpret_cast<uint4*>(dst)[lane] = ov;
    reinterpret_cast<uint4*>(dst + kvwidth)[lane] =
        reinterpret_cast<const uint4*>(base + off + kvwidth)[lane];
}

__device__ inline unsigned shared_address(const void* p) {
    return unsigned(__cvta_generic_to_shared(p));
}
// Copy 16 bytes to shared memory without waiting; fill zeros instead when `valid` is false.
__device__ inline void copy_async(void* dst, const void* src, bool valid) {
#if __CUDA_ARCH__ < 800 // qat-model: SM80 instructions; Turing builds use attention_cuda_cores.
    __trap();
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(shared_address(dst)),
                 "l"(src), "r"(valid ? 16 : 0)
                 : "memory");
#endif
}
__device__ inline void commit_async() {
#if __CUDA_ARCH__ >= 800 // qat-model
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
// Wait until at most `Pending` of the most recent groups of copies are still in flight.
template <int Pending>
__device__ inline void wait_async() {
#if __CUDA_ARCH__ >= 800 // qat-model
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Pending) : "memory");
#endif
}
// Four 8x8 BF16 matrices; lane l gives the address of row l % 8 of matrix l / 8.
__device__ inline void load_matrices(unsigned* a, const B* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(shared_address(p))
                 : "memory");
}
__device__ inline void load_matrices_transposed(unsigned* a, const B* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(shared_address(p))
                 : "memory");
}
// c += a b for one m16n8k16 tile: BF16 inputs, FP32 accumulation.
__device__ inline void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ < 800 // qat-model
    __trap();
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, "
                 "{%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
// Transpose an 8x8 BF16 matrix held one pair per lane: lane l holds row l / 4, columns
// 2 (l % 4) and 2 (l % 4) + 1, before and after.
__device__ inline unsigned transpose8x8(unsigned x) {
    unsigned y = x;
#if __CUDA_ARCH__ >= 800 // qat-model
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(y) : "r"(x));
#endif
    return y;
}
__device__ inline unsigned pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&v);
}
__device__ inline float2 unpack_bf16(unsigned w) {
    return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&w));
}

// Full attention on tensor cores. A block serves one query tile, one KV head and a range of
// 32-key stages. A query tile is one row, or up to 8 consecutive rows of one sequence (a prefill
// chunk); single-row and multi-row tiles are launched as separate kernels, since a multi-row
// tile needs more registers than two blocks per SM allow. Blocks run split-major, and the engine
// orders tiles longest first, so the shortest blocks finish the launch.
//
// The products are taken transposed, S^T = K Q^T and O^T += V^T P^T, so the 8 columns of each
// m16n8k16 product are the query heads of the group (padded with zero queries) and a single
// token fills every product. While a stage is used, the next ones are copied in with cp.async
// (one ahead for single rows, which run two blocks per SM, and three ahead for multi-row tiles).
//
// With one token, warp w scores the 16 keys w % 2 of each stage and accumulates a quarter of
// the head dimensions; the four warps of a key half compute the same scores, and the two halves
// are merged at the end. With several tokens, warp w serves token w over the whole stage.
// Weights are rounded to BF16 for the PV product, and the softmax sum adds the rounded weights.
// Maxima are kept in log2 units. With several splits per row, each block stores its unnormalized
// output and (maximum, sum) for merge_attention.
struct QueryTile {
    int first, count;
};
constexpr int attention_stage = 32, attention_warps = 8, attention_max_group = 8,
              attention_max_tokens = attention_warps;

// Stage buffers of K and V rows, each padded by 8 values so ldmatrix rows fall in distinct banks.
// The same memory holds the per-warp outputs for the final merge.
template <bool Single>
constexpr int attention_stages = Single ? 2 : 4;
template <int D, bool Single>
__host__ __device__ constexpr int attention_smem_bytes() {
    return attention_stages<Single> * 2 * attention_stage * (D + 8) * int(sizeof(B));
}

template <int D, bool Single>
__device__ inline void attention_tile(unsigned char* smem, const B* q, const Row* rows,
                                      QueryTile tile, const int* pages, const B* cache, int kv,
                                      int kvh, int group, int page_stride, int first, int end) {
    constexpr int T = attention_stage, stride = D + 8, C = D / 8, steps = D / 16, pitch = D + 4;
    constexpr int stages = attention_stages<Single>,
                  outputs = attention_max_tokens * attention_max_group * pitch;
    constexpr int quarters = steps < 4 ? steps : 4, per = steps / quarters;
    // 16-key tiles scored and 16-dimension tiles accumulated by one warp per stage.
    constexpr int key_tiles = Single ? 1 : T / 16, dim_tiles = Single ? per : steps;
    B* buffers = reinterpret_cast<B*>(smem);
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, r = lane / 4, c = lane % 4;
    const int heads = kvh * group, kvwidth = kvh * D;
    const int token = Single ? 0 : warp, half = Single ? warp % 2 : 0,
              quarter = Single ? warp / 2 : 0, dim0 = quarter * per * 16;
    const bool scores = token < tile.count, accumulates = scores && quarter < quarters;
    const int row = tile.first + min(token, tile.count - 1), pos = rows[row].pos;
    const int slot = rows[tile.first].slot, last = rows[tile.first + tile.count - 1].pos;
    const float scale = rsqrtf(float(D)) * 1.44269504f;

    // B fragments of Q^T: head r of the group, dimensions 16k + 2c, +1 and 16k + 2c + 8, +9.
    unsigned query[steps][2];
    const bool head = scores && r < group;
    const B* own = q + (size_t(row) * heads + kv * group + min(r, group - 1)) * D + 2 * c;

#pragma unroll
    for (int k = 0; k < steps; ++k) {
        query[k][0] = head ? *reinterpret_cast<const unsigned*>(own + 16 * k) : 0u;
        query[k][1] = head ? *reinterpret_cast<const unsigned*>(own + 16 * k + 8) : 0u;
    }

    // Copy stage `index` into buffer `b`. Positions past the tile are zero-filled and never look
    // up the page table.
    auto issue = [&](int index, int b) {
        B* dst = buffers + b * 2 * T * stride;

#pragma unroll
        for (int j = 0; j < 2 * T * C / (32 * attention_warps); ++j) {
            const int i = threadIdx.x + j * 32 * attention_warps;
            const int value = i / (T * C), key = i / C % T, chunk = i % C, at = index * T + key;
            const B* src = cache;

            if (at <= last)
                src += (size_t(pages[slot * page_stride + at / page_size]) * page_size +
                        at % page_size) * 2 * kvwidth + value * kvwidth + kv * D + chunk * 8;

            copy_async(dst + (value * T + key) * stride + chunk * 8, src, at <= last);
        }

        commit_async();
    };

    float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, total[2] = {0, 0}, acc[dim_tiles][4] = {};

#pragma unroll
    for (int j = 0; j < stages - 1; ++j)
        if (first + j < end)
            issue(first + j, j);
        else
            commit_async();

    for (int index = first; index < end; ++index) {
        // After the barrier, every warp is done with the buffer used in the previous iteration.
        wait_async<stages - 2>();
        __syncthreads();
        const int ahead = index + stages - 1;

        if (ahead < end)
            issue(ahead, (ahead - first) % stages);
        else
            commit_async();

        const B* keys = buffers + (index - first) % stages * 2 * T * stride;
        const B* values = keys + T * stride;

        if (scores) {
            // A fragments of K: lane l addresses key l % 8 + 8 (l / 8 % 2), dimensions 8 (l / 16).
            const B* kp =
                keys + (half * 16 + lane % 8 + 8 * (lane / 8 % 2)) * stride + 8 * (lane / 16);
            float s[key_tiles][4] = {};

#pragma unroll
            for (int k = 0; k < steps; ++k)
#pragma unroll
                for (int t = 0; t < key_tiles; ++t) {
                    unsigned a[4];
                    load_matrices(a, kp + t * 16 * stride + 16 * k);
                    mma(s[t], a, query[k][0], query[k][1]);
                }

            // s[t][i] scores key 16t + r + 8 (i / 2) of this warp's keys for head 2c + i % 2.
            float top[2] = {peak[0], peak[1]};
            const int base = index * T + half * 16 + r;

#pragma unroll
            for (int t = 0; t < key_tiles; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[t][i] = base + 16 * t + 8 * (i / 2) <= pos ? s[t][i] * scale : -CUDART_INF_F;
                    top[i % 2] = fmaxf(top[i % 2], s[t][i]);
                }

            float shift[2];

#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int m = 4; m < 32; m *= 2)
                    top[h] = fmaxf(top[h], __shfl_xor_sync(0xffffffff, top[h], m));

                // While every key so far is masked, weights and the shrink factor are zero.
                shift[h] = top[h] == -CUDART_INF_F ? 0.0f : top[h];
                const float shrink = exp2f(peak[h] - shift[h]);
                peak[h] = top[h];
                total[h] *= shrink;

#pragma unroll
                for (int t = 0; t < dim_tiles; ++t) {
                    acc[t][h] *= shrink;
                    acc[t][h + 2] *= shrink;
                }
            }

            unsigned weights[key_tiles][2];

#pragma unroll
            for (int t = 0; t < key_tiles; ++t) {
                weights[t][0] = pack_bf16(exp2f(s[t][0] - shift[0]), exp2f(s[t][1] - shift[1]));
                weights[t][1] = pack_bf16(exp2f(s[t][2] - shift[0]), exp2f(s[t][3] - shift[1]));
                const float2 lo = unpack_bf16(weights[t][0]), hi = unpack_bf16(weights[t][1]);
                total[0] += lo.x + hi.x;
                total[1] += lo.y + hi.y;
            }

            if (accumulates) {
                // A fragments of V^T: lane l addresses key l % 8 + 8 (l / 16), dimensions
                // 8 (l / 8 % 2). B fragments of P^T are the transposed 8x8 weight blocks.
                const B* vp = values + (half * 16 + lane % 8 + 8 * (lane / 16)) * stride +
                              8 * (lane / 8 % 2) + dim0;

#pragma unroll
                for (int t = 0; t < key_tiles; ++t) {
                    const unsigned b0 = transpose8x8(weights[t][0]),
                                   b1 = transpose8x8(weights[t][1]);

#pragma unroll
                    for (int m = 0; m < dim_tiles; ++m) {
                        unsigned a[4];
                        load_matrices_transposed(a, vp + t * 16 * stride + 16 * m);
                        mma(acc[m], a, b0, b1);
                    }
                }
            }
        }
    }

    // Once every warp is past its last read, the stage buffers hold one output per (part, head):
    // part is the key half with one token, else the token. Copies issued past `end` were empty.
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int m = 4; m < 32; m *= 2)
            total[h] += __shfl_xor_sync(0xffffffff, total[h], m);

    if (!accumulates)
        return;

    const int part = Single ? half : token;
    float* merged = reinterpret_cast<float*>(smem) + part * attention_max_group * pitch;

#pragma unroll
    for (int m = 0; m < dim_tiles; ++m)
#pragma unroll
        for (int i = 0; i < 4; ++i)
            merged[(2 * c + i % 2) * pitch + dim0 + 16 * m + r + 8 * (i / 2)] = acc[m][i];

    if (quarter == 0 && r == 0) {
        float2* states = reinterpret_cast<float2*>(reinterpret_cast<float*>(smem) + outputs);
        states[part * attention_max_group + 2 * c] = make_float2(peak[0], total[0]);
        states[part * attention_max_group + 2 * c + 1] = make_float2(peak[1], total[1]);
    }
}

// Grid: (split, KV head, tile).
template <int D, bool Single>
__global__ void __launch_bounds__(32 * attention_warps, Single ? 2 : 1)
    attention(const B* q, const B* proj, const Row* rows, const QueryTile* tiles, const int* pages,
              const B* cache, B* out, float* partial, float2* stats, int kvh, int group,
              int page_stride, int span) {
    constexpr int pitch = D + 4, outputs = attention_max_tokens * attention_max_group * pitch;
    static_assert(D % 32 == 0, "head_dim must be a multiple of 32");
    static_assert(outputs * 4 + attention_max_tokens * attention_max_group * 8 <=
                      attention_smem_bytes<D, Single>(),
                  "merge buffers must fit in the stage buffers");
    extern __shared__ __align__(16) unsigned char smem[];
    const QueryTile tile = tiles[blockIdx.z];
    const int kv = blockIdx.y, heads = kvh * group;
    const int last = rows[tile.first + tile.count - 1].pos;
    const int first = blockIdx.x * span, end = min(first + span, last / attention_stage + 1);

    if (first >= end)
        return;

    attention_tile<D, Single>(smem, q, rows, tile, pages, cache, kv, kvh, group, page_stride,
                              first, end);
    __syncthreads();
    const float* merged = reinterpret_cast<const float*>(smem);
    const float2* states = reinterpret_cast<const float2*>(merged + outputs);
    const int parts = Single ? 2 : 1;

    // Thread i takes dimension i % D, so stores are coalesced.
    for (int i = threadIdx.x; i < tile.count * group * D; i += blockDim.x) {
        const int d = i % D, h = i / D % group, t = i / (D * group), row = tile.first + t;
        const int part = Single ? 0 : t;
        float top = -CUDART_INF_F, sum = 0, value = 0;

        for (int j = 0; j < parts; ++j)
            top = fmaxf(top, states[(part + j) * attention_max_group + h].x);

        // A token of a split tile can have no keys in this range; merge_attention skips it.
        if (top != -CUDART_INF_F)
            for (int j = 0; j < parts; ++j) {
                const float2 st = states[(part + j) * attention_max_group + h];
                const float a = exp2f(st.x - top);
                sum += a * st.y;
                value += a * merged[((part + j) * attention_max_group + h) * pitch + d];
            }

        const int g = kv * group + h;

        if (gridDim.x == 1) {
            const float gate = f(proj[size_t(row) * 2 * (heads + kvh) * D + (2 * g + 1) * D + d]);
            out[(size_t(row) * heads + g) * D + d] =
                bf(rounded(value / sum) * rounded(sigmoid(gate)));
        } else {
            const size_t s = ((size_t(row) * kvh + kv) * gridDim.x + blockIdx.x) * group + h;
            partial[s * D + d] = value;

            if (!d)
                stats[s] = make_float2(top, sum);
        }
    }
}

// Combine the splits of one query head and apply its output gate. Thread i owns dimension i.
__global__ void merge_attention(const float* partial, const float2* stats, const B* proj,
                                const Row* rows, B* out, int kvh, int group, int splits,
                                int span) {
    const int row = blockIdx.x, h = blockIdx.y, i = threadIdx.x, d = blockDim.x;
    const int heads = kvh * group, used = (rows[row].pos / attention_stage + span) / span;
    const size_t first = (size_t(row) * kvh + h / group) * splits * group + h % group;
    float peak = -CUDART_INF_F, total = 0, sum = 0;

    for (int s = 0; s < used; ++s)
        peak = fmaxf(peak, stats[first + s * group].x);

    for (int s = 0; s < used; ++s) {
        float2 st = stats[first + s * group];
        float a = exp2f(st.x - peak);
        total += a * st.y;
        sum += a * partial[(first + s * group) * d + i];
    }

    float gate = f(proj[size_t(row) * 2 * (heads + kvh) * d + (2 * h + 1) * d + i]);
    out[(size_t(row) * heads + h) * d + i] = bf(rounded(sum / total) * rounded(sigmoid(gate)));
}

struct ConvolutionTile {
    static constexpr int width = 32;
    int segment, offset, length;
};

// Fast path for causal conv1d with kernel == 4, verify == false, and channels/pitch % 4 == 0.
// Processes 4 consecutive channels per thread via 8-byte `uint2` loads/stores, hoists all 16
// weights into registers once, and issues 4 independent timestep loads per unrolled step.
template <bool tiled = false>
__global__ void convolution_k4_vec4(const B* __restrict__ proj, const B* __restrict__ weights,
                                    B* __restrict__ history, B* __restrict__ values,
                                    const Segment* __restrict__ segments, int channels, int pitch,
                                    const ConvolutionTile* __restrict__ tiles = nullptr) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int c0 = c4 << 2;
    if (c0 >= channels)
        return;

    int segment = blockIdx.y, offset = 0;
    if constexpr (tiled) {
        segment = tiles[blockIdx.y].segment;
        offset = tiles[blockIdx.y].offset;
    }
    const Segment s = segments[segment];
    int length = s.length;
    if constexpr (tiled)
        length = tiles[blockIdx.y].length;

    // Load 4x4 weights [c0..c0+3][0..3] once into registers (1 uint2 per channel).
    float w[4][4];
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
        const uint2 wv = *reinterpret_cast<const uint2*>(weights + size_t(c0 + ch) * 4);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 a = __bfloat1622float2(wp[0]);
        const float2 b = __bfloat1622float2(wp[1]);
        w[ch][0] = a.x;
        w[ch][1] = a.y;
        w[ch][2] = b.x;
        w[ch][3] = b.y;
    }

    auto load4 = [](const B* p, float (&dst)[4]) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
        const float2 a = __bfloat1622float2(vp[0]);
        const float2 b = __bfloat1622float2(vp[1]);
        dst[0] = a.x;
        dst[1] = a.y;
        dst[2] = b.x;
        dst[3] = b.y;
    };
    auto store4 = [](B* p, const float (&src)[4]) {
        uint2 v;
        __nv_bfloat162* vp = reinterpret_cast<__nv_bfloat162*>(&v);
        vp[0] = __floats2bfloat162_rn(src[0], src[1]);
        vp[1] = __floats2bfloat162_rn(src[2], src[3]);
        *reinterpret_cast<uint2*>(p) = v;
    };

    const size_t hist_base = size_t(s.slot) * 3 * channels + c0;
    float win0[4], win1[4], win2[4];
    auto seed_tap = [&](int k, float (&dst)[4]) {
        if constexpr (tiled) {
            if (offset + k >= 3) {
                load4(proj + size_t(s.first + offset - 3 + k) * pitch + c0, dst);
                return;
            }
        }
        if (s.position) {
            load4(history + hist_base + size_t(k) * channels, dst);
        } else {
            dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
        }
    };
    seed_tap(0, win0);
    seed_tap(1, win1);
    seed_tap(2, win2);

    auto emit = [&](B* dst, const float (&a)[4], const float (&b)[4], const float (&c)[4],
                    const float (&d)[4]) {
        float out[4];
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            float dot = ((a[ch] * w[ch][0] + b[ch] * w[ch][1]) + c[ch] * w[ch][2]) +
                        d[ch] * w[ch][3];
            out[ch] = silu(rounded(dot));
        }
        store4(dst, out);
    };

    int t = s.first + offset;
    const int end_t = t + length;
    for (; t + 4 <= end_t; t += 4) {
        const uint2 r0 = *reinterpret_cast<const uint2*>(proj + size_t(t + 0) * pitch + c0);
        const uint2 r1 = *reinterpret_cast<const uint2*>(proj + size_t(t + 1) * pitch + c0);
        const uint2 r2 = *reinterpret_cast<const uint2*>(proj + size_t(t + 2) * pitch + c0);
        const uint2 r3 = *reinterpret_cast<const uint2*>(proj + size_t(t + 3) * pitch + c0);
        auto unpack = [](uint2 v, float (&dst)[4]) {
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
            const float2 a = __bfloat1622float2(vp[0]);
            const float2 b = __bfloat1622float2(vp[1]);
            dst[0] = a.x;
            dst[1] = a.y;
            dst[2] = b.x;
            dst[3] = b.y;
        };
        float x0[4], x1[4], x2[4], x3[4];
        unpack(r0, x0);
        unpack(r1, x1);
        unpack(r2, x2);
        unpack(r3, x3);

        emit(values + size_t(t + 0) * channels + c0, win0, win1, win2, x0);
        emit(values + size_t(t + 1) * channels + c0, win1, win2, x0, x1);
        emit(values + size_t(t + 2) * channels + c0, win2, x0, x1, x2);
        emit(values + size_t(t + 3) * channels + c0, x0, x1, x2, x3);

#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            win0[ch] = x1[ch];
            win1[ch] = x2[ch];
            win2[ch] = x3[ch];
        }
    }
    for (; t < end_t; ++t) {
        float x[4];
        load4(proj + size_t(t) * pitch + c0, x);
        emit(values + size_t(t) * channels + c0, win0, win1, win2, x);
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            win0[ch] = win1[ch];
            win1[ch] = win2[ch];
            win2[ch] = x[ch];
        }
    }

    if constexpr (tiled) {
        if (offset)
            return;
        if (length < s.length) {
            load4(proj + size_t(s.first + s.length - 3) * pitch + c0, win0);
            load4(proj + size_t(s.first + s.length - 2) * pitch + c0, win1);
            load4(proj + size_t(s.first + s.length - 1) * pitch + c0, win2);
        }
    }
    store4(history + hist_base + size_t(0) * channels, win0);
    store4(history + hist_base + size_t(1) * channels, win1);
    store4(history + hist_base + size_t(2) * channels, win2);
}

// Fast warp-per-head path for dk == 128 and channels % 4 == 0.
// Grid: (n, ceil(kh / 8)), Block: 256 (8 warps, zero __syncthreads, zero SMEM).
// `QK = B` writes BF16 (half HBM traffic for FLA cp.async); `QK = float` writes FP32.
template <class QK = float>
__global__ void delta_inputs_128(const B* __restrict__ values, const B* __restrict__ proj,
                                 const float* __restrict__ alog, const float* __restrict__ bias,
                                 QK* __restrict__ qk, float2* __restrict__ gates, int kh, int vh,
                                 int vw, int channels, int pitch) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + warp;
    const int kw = kh * 128;

    if (h < kh) {
        const B* v = values + size_t(r) * channels + h * 128;
        const uint2 qv = reinterpret_cast<const uint2*>(v)[lane];
        const uint2 kv = reinterpret_cast<const uint2*>(v + kw)[lane];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qv);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const float2 qa = __bfloat1622float2(qp[0]), qb = __bfloat1622float2(qp[1]);
        const float2 ka = __bfloat1622float2(kp[0]), kb = __bfloat1622float2(kp[1]);
        const float q_sq = qa.x * qa.x + qa.y * qa.y + qb.x * qb.x + qb.y * qb.y;
        const float k_sq = ka.x * ka.x + ka.y * ka.y + kb.x * kb.x + kb.y * kb.y;
        const float qs = rsqrtf(warp_sum(q_sq) + 1e-6f) * rsqrtf(128.0f);
        const float ks = rsqrtf(warp_sum(k_sq) + 1e-6f);
        QK* dest = qk + size_t(r) * 2 * kw + h * 128;
        if constexpr (std::is_same_v<QK, B>) {
            uint2 qo, ko;
            __nv_bfloat162* qop = reinterpret_cast<__nv_bfloat162*>(&qo);
            __nv_bfloat162* kop = reinterpret_cast<__nv_bfloat162*>(&ko);
            qop[0] = __floats2bfloat162_rn(qa.x * qs, qa.y * qs);
            qop[1] = __floats2bfloat162_rn(qb.x * qs, qb.y * qs);
            kop[0] = __floats2bfloat162_rn(ka.x * ks, ka.y * ks);
            kop[1] = __floats2bfloat162_rn(kb.x * ks, kb.y * ks);
            reinterpret_cast<uint2*>(dest)[lane] = qo;
            reinterpret_cast<uint2*>(dest + kw)[lane] = ko;
        } else {
            reinterpret_cast<float4*>(dest)[lane] =
                make_float4(qa.x * qs, qa.y * qs, qb.x * qs, qb.y * qs);
            reinterpret_cast<float4*>(dest + kw)[lane] =
                make_float4(ka.x * ks, ka.y * ks, kb.x * ks, kb.y * ks);
        }
    }

    if (blockIdx.y == 0) {
        const B* b = proj + size_t(r) * pitch + channels + vw;
        for (int vhead = threadIdx.x; vhead < vh; vhead += blockDim.x) {
            const float a = f(b[vh + vhead]) + bias[vhead];
            const float softplus = fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a)));
            gates[size_t(r) * vh + vhead] =
                make_float2(expf(-expf(alog[vhead]) * softplus), rounded(sigmoid(f(b[vhead]))));
        }
    }
}

// Keep one value column of S in a warp's registers through a prompt chunk.
// State storage is transposed so consecutive lanes access consecutive keys.
// For words == 4 && dk == 128, uses 16B float4 loads/stores on S and vectorized Q/K loads.
template <int words, bool verify = false, class QK = float>
__global__ void delta_scan(const QK* qk, const B* values, const float2* gates, float* state,
                           B* out, const Segment* segments, int kh, int vh, int dk, int dv,
                           int channels, float* changes = nullptr, float* factors = nullptr,
                           int draft_depth = 0) {
    int lane = threadIdx.x % 32, v = blockIdx.x * 4 + threadIdx.x / 32, h = blockIdx.y;

    if (v >= dv)
        return;

    Segment s = segments[blockIdx.z];
    float* column = state + ((size_t(s.slot) * vh + h) * dv + v) * dk;
    // qat-model: llama.cpp tiles value heads over key heads (h % kh); HF groups them (h / (vh / kh)).
    const int kw = kh * dk, key_head = h % kh, vw = vh * dv;
    const size_t log_base = size_t(s.slot) * draft_depth;

    if constexpr (words == 4) {
        if (dk == 128 && (!verify || (vh & 3) == 0)) {
            const int i0 = lane << 2;
            float4 m =
                s.position ? *reinterpret_cast<const float4*>(column + i0) : make_float4(0, 0, 0, 0);
            if constexpr (verify) {
                for (int t = 0; t < s.accepted_drafts; ++t) {
                    const float* log = factors + size_t(s.accepted_journal + t) * (kw + vh);
                    const float decay = log[kw + h],
                                change = changes[(log_base + t) * vw + h * dv + v];
                    const float4 lv = *reinterpret_cast<const float4*>(log + key_head * 128 + i0);
                    m.x = fmaf(change, lv.x, m.x * decay);
                    m.y = fmaf(change, lv.y, m.y * decay);
                    m.z = fmaf(change, lv.z, m.z * decay);
                    m.w = fmaf(change, lv.w, m.w * decay);
                }
            }
            for (int t = s.first; t < s.first + s.length; ++t) {
                const QK* qp = qk + size_t(t) * 2 * kw + key_head * 128 + i0;
                float4 qv, kv;
                if constexpr (std::is_same_v<QK, B>) {
                    const uint2 qr = *reinterpret_cast<const uint2*>(qp);
                    const uint2 kr = *reinterpret_cast<const uint2*>(qp + kw);
                    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qr);
                    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
                    const float2 qa = __bfloat1622float2(q2[0]), qb = __bfloat1622float2(q2[1]);
                    const float2 ka = __bfloat1622float2(k2[0]), kb = __bfloat1622float2(k2[1]);
                    qv = make_float4(qa.x, qa.y, qb.x, qb.y);
                    kv = make_float4(ka.x, ka.y, kb.x, kb.y);
                } else {
                    qv = *reinterpret_cast<const float4*>(qp);
                    kv = *reinterpret_cast<const float4*>(qp + kw);
                }
                const float2 gate = gates[size_t(t) * vh + h];
                m.x *= gate.x;
                m.y *= gate.x;
                m.z *= gate.x;
                m.w *= gate.x;
                const float predicted = m.x * kv.x + m.y * kv.y + m.z * kv.z + m.w * kv.w;
                const float value = f(values[size_t(t) * channels + 2 * kw + h * dv + v]);
                const float change = (value - warp_sum(predicted)) * gate.y;
                m.x = fmaf(change, kv.x, m.x);
                m.y = fmaf(change, kv.y, m.y);
                m.z = fmaf(change, kv.z, m.z);
                m.w = fmaf(change, kv.w, m.w);
                const float y = warp_sum(m.x * qv.x + m.y * qv.y + m.z * qv.z + m.w * qv.w);
                if (!lane)
                    out[(size_t(t) * vh + h) * dv + v] = bf(y);
                if constexpr (verify) {
                    if (s.draft >= 0 && t == s.first) {
                        *reinterpret_cast<float4*>(column + i0) = m;
                    } else if (s.draft >= 0) {
                        const int offset = t - s.first - 1;
                        if (!lane)
                            changes[(log_base + offset) * vw + h * dv + v] = change;
                        if (!v) {
                            float* log = factors + size_t(s.draft + offset) * (kw + vh);
                            if (!lane)
                                log[kw + h] = gate.x;
                            if (h % (vh / kh) == 0)
                                *reinterpret_cast<float4*>(log + (h / (vh / kh)) * 128 + i0) = kv;
                        }
                    }
                }
            }
            if constexpr (verify) {
                if (s.draft >= 0)
                    return;
            }
            *reinterpret_cast<float4*>(column + i0) = m;
            return;
        }
    }

    float memory[words];

#pragma unroll
    for (int j = 0; j < words; ++j) {
        int i = lane + 32 * j;
        memory[j] = s.position && i < dk ? column[i] : 0;
    }

    if constexpr (verify) {
        for (int t = 0; t < s.accepted_drafts; ++t) {
            const float* log = factors + size_t(s.accepted_journal + t) * (kw + vh);
            const float decay = log[kw + h], change = changes[(log_base + t) * vw + h * dv + v];
#pragma unroll
            for (int j = 0; j < words; ++j) {
                int i = lane + 32 * j;
                if (i < dk)
                    memory[j] = fmaf(change, log[key_head * dk + i], memory[j] * decay);
            }
        }
    }

    for (int t = s.first; t < s.first + s.length; ++t) {
        const QK* q = qk + size_t(t) * 2 * kw + key_head * dk;
        float2 gate = gates[size_t(t) * vh + h];
        float keys[words], predicted = 0;

#pragma unroll
        for (int j = 0; j < words; ++j) {
            int i = lane + 32 * j;
            if constexpr (std::is_same_v<QK, B>)
                keys[j] = i < dk ? f(q[kw + i]) : 0;
            else
                keys[j] = i < dk ? q[kw + i] : 0;
            memory[j] *= gate.x;
            predicted += memory[j] * keys[j];
        }

        float value = f(values[size_t(t) * channels + 2 * kw + h * dv + v]);
        float change = (value - warp_sum(predicted)) * gate.y;
        float y = 0;

#pragma unroll
        for (int j = 0; j < words; ++j) {
            int i = lane + 32 * j;
            memory[j] += change * keys[j];

            if (i < dk) {
                if constexpr (std::is_same_v<QK, B>)
                    y += memory[j] * f(q[i]);
                else
                    y += memory[j] * q[i];
            }
        }

        y = warp_sum(y);

        if (!lane)
            out[(size_t(t) * vh + h) * dv + v] = bf(y);
        if constexpr (verify) {
            if (s.draft >= 0 && t == s.first) {
                for (int j = 0; j < words; ++j)
                    if (lane + 32 * j < dk)
                        column[lane + 32 * j] = memory[j];
            } else if (s.draft >= 0) {
                const int offset = t - s.first - 1;
                if (!lane)
                    changes[(log_base + offset) * vw + h * dv + v] = change;
                if (!v) {
                    float* log = factors + size_t(s.draft + offset) * (kw + vh);
                    if (!lane)
                        log[kw + h] = gate.x;
                    if (h % (vh / kh) == 0)
                        for (int j = 0; j < words; ++j)
                            if (lane + 32 * j < dk)
                                log[(h / (vh / kh)) * dk + lane + 32 * j] = keys[j];
                }
            }
        }
    }

    if constexpr (verify) {
        if (s.draft >= 0)
            return;
    }

#pragma unroll
    for (int j = 0; j < words; ++j)
        if (lane + 32 * j < dk)
            column[lane + 32 * j] = memory[j];
}

// Fast warp-per-head path for dv == 128 and channels/pitch % 4 == 0.
// Grid: (n, ceil(vh / 8)), Block: 256 (8 warps, zero __syncthreads, zero SMEM).
__global__ void gated_norm_128(B* __restrict__ values, const B* __restrict__ proj,
                               const float* __restrict__ weight, int vh, int pitch, int channels,
                               float eps) {
    const int r = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int h = blockIdx.y * 8 + warp;
    if (h >= vh)
        return;

    B* v = values + (size_t(r) * vh + h) * 128;
    const B* zp = proj + size_t(r) * pitch + channels + h * 128;
    const uint2 xv = reinterpret_cast<const uint2*>(v)[lane];
    const uint2 zv = reinterpret_cast<const uint2*>(zp)[lane];
    const float4 wv = reinterpret_cast<const float4*>(weight)[lane];
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* zp2 = reinterpret_cast<const __nv_bfloat162*>(&zv);
    const float2 xa = __bfloat1622float2(xp[0]), xb = __bfloat1622float2(xp[1]);
    const float2 za = __bfloat1622float2(zp2[0]), zb = __bfloat1622float2(zp2[1]);
    const float sq = xa.x * xa.x + xa.y * xa.y + xb.x * xb.x + xb.y * xb.y;
    const float scale = rsqrtf(warp_sum(sq) * (1.0f / 128.0f) + eps);
    uint2 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(rounded(xa.x * scale) * wv.x * silu(za.x),
                                  rounded(xa.y * scale) * wv.y * silu(za.y));
    op[1] = __floats2bfloat162_rn(rounded(xb.x * scale) * wv.z * silu(zb.x),
                                  rounded(xb.y * scale) * wv.w * silu(zb.y));
    reinterpret_cast<uint2*>(v)[lane] = ov;
}

struct Winner {
    float score;
    int id;
};
__device__ inline Winner best(Winner a, Winner b) {
    return (b.score > a.score || (b.score == a.score && b.id < a.id)) ? b : a;
}
__device__ inline Winner warp_best(Winner win) {
#pragma unroll
    for (int step = 16; step; step /= 2) {
        Winner other = {__shfl_down_sync(0xffffffff, win.score, step),
                        __shfl_down_sync(0xffffffff, win.id, step)};
        win = best(win, other);
    }
    return win;
}

// One winner per 256-thread block. Only thread zero consumes the returned winner.
__device__ inline Winner block_best(Winner win) {
    __shared__ Winner warp_winners[8];
    const int i = threadIdx.x;
    win = warp_best(win);
    if ((i & 31) == 0)
        warp_winners[i / 32] = win;
    __syncthreads();
    if (i < 32)
        return warp_best(i < 8 ? warp_winners[i] : Winner{-CUDART_INF_F, INT_MAX});
    return win;
}
__host__ __device__ inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
constexpr int sample_tile = 1024;
__device__ inline float add_gumbel(float logit, float temperature, uint64_t random) {
    double u = (double(random >> 12) + 0.5) * 0x1.0p-52;
    return logit - temperature * logf(float(-log(u)));
}

// qat-model: the logit type is a parameter, so FP32 logits can be sampled too.
template <bool prune = true, class L = B>
__global__ void sample_tiles(const L* logits, const Sample* samples, Winner* out, int vocab) {
    constexpr int thread_rows = sample_tile / 256;
    const int row = blockIdx.y, first = blockIdx.x * sample_tile + threadIdx.x;
    const Sample sample = samples[row];
    const bool stochastic = sample.temperature > 0;
    const Winner empty = {-CUDART_INF_F, INT_MAX};
    Winner winner = empty;
    float values[thread_rows];

#pragma unroll
    for (int i = 0; i < thread_rows; ++i) {
        const int token = first + 256 * i;
        float logit = token < vocab ? f(logits[size_t(row) * vocab + token]) : -CUDART_INF_F;
        values[i] = logit;
        if ((!stochastic || prune) && token < vocab)
            winner = best(winner, {logit, token});
    }

    if (stochastic) {
        float lower = -CUDART_INF_F;
        if constexpr (prune) {
            __shared__ float lower_bound;
            Winner highest = block_best(winner);
            if (!threadIdx.x)
                lower_bound = highest.id == INT_MAX
                                  ? -CUDART_INF_F
                                  : add_gumbel(highest.score, sample.temperature,
                                               mix64(sample.seed + highest.id));
            __syncthreads();
            lower = lower_bound;
        }
        winner = empty;
#pragma unroll
        for (int i = 0; i < thread_rows; ++i) {
            const int token = first + 256 * i;
            if (token >= vocab)
                continue;
            const uint64_t random = mix64(sample.seed + token);
            if constexpr (prune) {
                // With L leading ones, 1 - u is at least 2^(-L-1). Since -log(u)
                // is at least 1 - u, the Gumbel term cannot exceed (L+1) * log(2).
                // Use an upper-rounded bound and keep ties for the original token ordering.
                const float upper_noise = 0.7f * (min(__clzll(~random), 52) + 1);
                if (__fmaf_ru(sample.temperature, upper_noise, values[i]) < lower)
                    continue;
            }
            winner = best(winner, {add_gumbel(values[i], sample.temperature, random), token});
        }
    }

    winner = block_best(winner);
    if (!threadIdx.x)
        out[size_t(row) * gridDim.x + blockIdx.x] = winner;
}
__global__ void sample_final(const Winner* tiles, int* ids, int count) {
    Winner w = {-CUDART_INF_F, INT_MAX};

    for (int i = threadIdx.x; i < count; i += blockDim.x)
        w = best(w, tiles[size_t(blockIdx.x) * count + i]);

    w = block_best(w);

    if (!threadIdx.x)
        ids[blockIdx.x] = w.id;
}
} // namespace kernels
