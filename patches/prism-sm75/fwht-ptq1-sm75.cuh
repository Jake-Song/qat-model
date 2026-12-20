#pragma once

// Included in norm.cu after rms_norm_sumsq4 and rms_norm_row_scale.
#include "unary.cuh"

// Each warp covers 128 consecutive elements, four warps per 512-point FWHT.
template<int nt, bool mmq = false>
static __device__ __forceinline__ void store_fwht_ptq1_sm75(
        float4 v, float4 sign, char * out, int i, int n, float scale) {
    __shared__ float4 exchange[2][nt];
    const int t = threadIdx.x;
    // Preserve the original butterfly order. Only strides 128 and 256
    // need shared memory, with a separate buffer for each stage.
    const float a = v.x * scale * sign.x;
    const float b = v.y * scale * sign.y;
    const float c = v.z * scale * sign.z;
    const float d = v.w * scale * sign.w;
    float r[4] = { (a+b)+(c+d), (a-b)+(c-d), (a+b)-(c+d), (a-b)-(c-d) };
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float other = __shfl_xor_sync(0xffffffffu, r[j], h);
            r[j] = (t & h) ? other - r[j] : r[j] + other;
        }
    }
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int h = 32 << step;
        exchange[step][t] = make_float4(r[0], r[1], r[2], r[3]);
        __syncthreads();
        const float4 partner = exchange[step][t ^ h];
        const float p[4] = { partner.x, partner.y, partner.z, partner.w };
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r[j] = (t & h) ? p[j] - r[j] : r[j] + p[j];
        }
    }

    // Eight lanes form one Q8_1 block. The PT layout stores eight
    // 16-byte planes followed by (fp16 scale, exact int16 sum) pairs.
    const float amax = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(r[0]), fabsf(r[1])), fmaxf(fabsf(r[2]), fabsf(r[3]))));
    if constexpr (mmq) {
        // Match quantize_mmq_q8_1<D4>, including the order of the two divisions.
        const float inv = 127.0f / amax;
        const int block = (i/32)*gridDim.y + blockIdx.y;
        char * dst = out + block*144;
        ((char4 *) (dst + 16))[i%32] = make_char4(roundf(r[0]*inv), roundf(r[1]*inv),
                                                   roundf(r[2]*inv), roundf(r[3]*inv));
        if (i%8 == 0) {
            ((float *) dst)[(i%32)/8] = 1.0f / inv;
        }
        return;
    }
    const float qscale = amax / 127.0f;
    int8_t q[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        q[j] = amax == 0.0f ? 0 : roundf(r[j] / qscale);
    }
    const int plane = (i % 32)/4;
    const int kb = i/32;
    ((char4 *) out)[(plane*(n/128) + kb)*4 + i%4] = make_char4(q[0], q[1], q[2], q[3]);
    const int sum = warp_reduce_sum<8>((int) q[0] + q[1] + q[2] + q[3]);
    if (i % 8 == 0) {
        ((half2 *) (out + n))[i/8] = make_half2(__float2half(qscale), __short_as_half((short) sum));
    }
}

// The fused path owns the entire 2560-element row for the RMS reduction.
template<bool norm>
static __global__ void __launch_bounds__(norm ? 640 : 128) fwht_ptq1_sm75(
        const float4 * x, const float4 * signs, const float4 * weight, float4 * normed,
        char * out, int n, float eps, float scale) {
    constexpr int nt = norm ? 640 : 128;
    __shared__ float warp_sums[32];
    const int t = threadIdx.x;
    const int i = blockIdx.x*nt + t;
    float4 v = x[i];
    const float4 sign = signs[i];
    if constexpr (norm) {
        // The stock 1024-thread float4 reduction has 20 active warps and
        // 12 zeroes. block_reduce fills the same missing lanes with zero.
        const float4 w = weight[i];
        const float sum = block_reduce<block_reduce_method::SUM, nt>(rms_norm_sumsq4(v), warp_sums);
        const float r = rms_norm_row_scale(sum, 2560, eps);
        v.x = __fmul_rn(__fmul_rn(r, v.x), w.x);
        v.y = __fmul_rn(__fmul_rn(r, v.y), w.y);
        v.z = __fmul_rn(__fmul_rn(r, v.z), w.z);
        v.w = __fmul_rn(__fmul_rn(r, v.w), w.w);
        normed[i] = v; // also consumed by the recurrent alpha/beta projections
    }

    store_fwht_ptq1_sm75<nt>(v, sign, out, i, n, scale);
}

// GDN has 32 heads of width 128. Full attention has 16 width-256 gates
// interleaved with the query rows. Read both in the order required by FWHT.
template<bool gdn, bool mmq>
static __global__ void __launch_bounds__(128) attn_fwht_ptq1_sm75(
        const float4 * x, const float4 * gate, const float4 * weight, const float4 * signs,
        char * out, float eps, float scale) {
    const int i = blockIdx.x*128 + threadIdx.x;
    const int h = i / 32;
    const int lane = i % 32;
    const int src = gdn ? (h/2 + 16*(h%2))*32 + lane : i;
    const int col = mmq ? blockIdx.y : 0;
    const float4 z = gate[gdn ? col*1024 + src : col*2048 + (i/64)*128 + i%64];
    float4 v = x[col*1024 + src];
    if constexpr (gdn) {
        const float4 w = weight[lane];
        const float sum = warp_reduce_sum<32>(rms_norm_sumsq4(v));
        const float r = rms_norm_row_scale(sum, 128, eps);
        v.x = ggml_cuda_op_silu_single(z.x) * __fmul_rn(__fmul_rn(r, v.x), w.x);
        v.y = ggml_cuda_op_silu_single(z.y) * __fmul_rn(__fmul_rn(r, v.y), w.y);
        v.z = ggml_cuda_op_silu_single(z.z) * __fmul_rn(__fmul_rn(r, v.z), w.z);
        v.w = ggml_cuda_op_silu_single(z.w) * __fmul_rn(__fmul_rn(r, v.w), w.w);
    } else {
        v.x *= 1.0f / (1.0f + expf(-z.x));
        v.y *= 1.0f / (1.0f + expf(-z.y));
        v.z *= 1.0f / (1.0f + expf(-z.z));
        v.w *= 1.0f / (1.0f + expf(-z.w));
    }
    store_fwht_ptq1_sm75<128, mmq>(v, signs[i], out, i, 4096, scale);
}
