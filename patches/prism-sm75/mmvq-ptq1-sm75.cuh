#pragma once

#include "mmvq-ptq1_0.cuh"

// One thread per 128 weights. Flatten whole rows so a short K does not
// strand most of the block. Keep the planar Q8_1 and on-disk PTQ1_0 layouts.
template<int blocks, int rows, bool gate, int nt = ((blocks*rows + 31)/32)*32>
static __global__ void __launch_bounds__(nt, nt <= 128 ? 5 : 3) mul_mat_vec_ptq1_sm75(
        const block_ptq1_0 * x, const block_ptq1_0 * g, const char * y, const float * bias, float * dst) {
    static_assert(blocks % 4 == 0 && rows <= 8, "one warp reduces groups of four");
    constexpr int planes = gate ? 2 : 1;
    const int t = threadIdx.x;
    const int first = blockIdx.x * rows;
    __shared__ float partial[planes][rows*blocks];
    if (t < rows*blocks) {
        const char * col[] = { y };
#pragma unroll
        for (int p = 0; p < planes; ++p) {
            const block_ptq1_0 * src[] = { (p ? g : x) + first*blocks + t };
            float dot[1][1];
            ptq1_0_pt_block_dot<1, 1, true>(src, col, t % blocks, blocks, dot);
            partial[p][t] = dot[0][0];
        }
    }
    __syncthreads();

    // Match the original four accumulators and (s0+s1)+(s2+s3) exactly.
    // The first shuffle must pair adjacent lanes before the two halves.
    if (t < 4*rows) {
        constexpr unsigned mask = 0xffffffffu >> (32 - 4*rows);
        const int row = t / 4;
        const int lane = t % 4;
        float sum[planes] = {};
#pragma unroll
        for (int p = 0; p < planes; ++p) {
#pragma unroll
            for (int k = 0; k < blocks; k += 4) {
                sum[p] += partial[p][row*blocks + k + lane];
            }
            sum[p] += __shfl_xor_sync(mask, sum[p], 1, 4);
            sum[p] += __shfl_xor_sync(mask, sum[p], 2, 4);
        }
        if (lane == 0) {
            float value = sum[0];
            if (bias) {
                value += bias[first + row];
            }
            if constexpr (gate) {
                value *= ggml_cuda_op_silu_single(sum[1]);
            }
            dst[first + row] = value;
        }
    }
}

template<int blocks, int rows, bool gate = false>
static bool launch_ptq1_sm75(const void * x, const void * y, const ggml_cuda_mm_fusion_args_device & f,
                              float * dst, int nrows, cudaStream_t stream) {
    if (nrows % rows != 0) {
        return false;
    }
    constexpr int nt = ((blocks*rows + 31)/32)*32;
    mul_mat_vec_ptq1_sm75<blocks, rows, gate><<<nrows/rows, nt, 0, stream>>>(
        (const block_ptq1_0 *) x, (const block_ptq1_0 *) f.gate, (const char *) y, (const float *) f.x_bias, dst);
    return true;
}

static bool try_ptq1_sm75(const void * x, const void * y, const ggml_cuda_mm_fusion_args_device & f,
                           float * dst, int k, int nrows, int stride, cudaStream_t stream) {
    static const bool enabled = ggml_cuda_env_tristate("GGML_CUDA_PTQ1_SM75") != 0;
    if (!enabled || ((uintptr_t) x & 3) || ((uintptr_t) f.gate & 3) || ((uintptr_t) y & 15) ||
            ggml_cuda_batch_invariant() || stride != k/QK_PTQ1_0 || stride != ptq1_0_pt_nblk(k) ||
            f.gate_bias || f.x_scale || f.gate_scale || f.shared_up || f.shared_gate || f.shared_dst ||
            ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_TURING) {
        return false;
    }
    if (f.gate) {
        return k == 2560 && f.glu_op == GGML_GLU_OP_SWIGLU &&
               launch_ptq1_sm75<20, 6, true>(x, y, f, dst, nrows, stream);
    }
    switch (k) {
        case 2560:
            return nrows <= 1024 ? launch_ptq1_sm75<20, 4>(x, y, f, dst, nrows, stream) :
                                   launch_ptq1_sm75<20, 8>(x, y, f, dst, nrows, stream);
        case 4096: return launch_ptq1_sm75<32, 4>(x, y, f, dst, nrows, stream);
        case 9216: return launch_ptq1_sm75<72, 1>(x, y, f, dst, nrows, stream);
        default:   return false;
    }
}
