#pragma once

// One 128 x J tile, one warp per 32 x 32 outputs. Each iteration stages
// a single 128-weight K block and prefetches the next into registers.
// Keep the original stream-K partition (boundaries rounded down to pairs
// of K blocks) so the standard fixup kernel can consume the same partials.
template<int J, int P = ((J+31)/32)*32>
static __global__ void __launch_bounds__(4*P, P == 64 ? 2 : 1) mmq_ptq1_sm75(
        const block_ptq1_0 * __restrict__ x, const int * __restrict__ y,
        float * __restrict__ out, float * __restrict__ tmp,
        int rows, int blocks, int cols, int stride_x, int stride_out) {
    using namespace ggml_cuda_mma;
    using A = tile<16, 8, int>;
    using B = tile<8, 8, int>;
    using C = tile<16, 8, int>;
    constexpr int pitch = 36; // 32 packed int8 words and 4 scales or padding
    static_assert(sizeof(block_q8_1_mmq) == pitch*sizeof(int) && sizeof(block_ptq1_0) == 7*sizeof(int));
    // P rounds the warp grid up. Pad activations with zero, restrict
    // final stores to the actual column count and partials to width J.
    constexpr int threads = 4*P;
    constexpr int loads = (128*8 + threads - 1)/threads;
    __shared__ __align__(16) int sx[128*pitch];
    __shared__ __align__(16) int sy[P*pitch];
    const int t = threadIdx.y*32 + threadIdx.x;
    const int ri = (threadIdx.y % 4)*32;
    const int cj = (threadIdx.y / 4)*32;
    const int lane = t % 8;
    const int ntx = (cols+J-1)/J;
    const int work = ntx*(rows/128)*blocks;
    int at = (int) ((int64_t) blockIdx.x*work/gridDim.x) & ~1;
    const int end = (int) ((int64_t) (blockIdx.x + 1)*work/gridDim.x) & ~1;
    while (at < end) {
        const int id = at/blocks;
        const int i0 = (id/ntx)*128;
        const int j0 = (id%ntx)*J;
        const int valid = min(J, cols-j0);
        const int k0 = at - id*blocks;
        const int k1 = min(blocks, end - id*blocks);
        float result[4][2][4] = {};
        int4 buf[3];
        uint32_t words[loads];
        auto prefetch = [&](int kb) {
#pragma unroll
            for (int r = 0; r < loads; ++r) {
                const int i = t/8 + r*(threads/8);
                if (i >= 128) {
                    continue;
                }
                const auto w = (const uint32_t *) (x + (i0 + i)*stride_x + kb);
                words[r] = w[lane < 7 ? lane : 6];
            }
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                const int idx = a*threads + t;
                if (idx < P*pitch/4) {
                    const int4 * src = (const int4 *) (y + (kb*cols + j0)*pitch);
                    buf[a] = idx < valid*(pitch/4) ? src[idx] : make_int4(0, 0, 0, 0);
                }
            }
        };
        prefetch(k0);
#pragma unroll 1
        for (int kb = k0; kb < k1; ++kb) {
#pragma unroll
            for (int r = 0; r < loads; ++r) {
                const int i = t/8 + r*(threads/8);
                if (i >= 128) {
                    continue;
                }
                int * row = sx + i*pitch;
                const uint32_t lo = __byte_perm(words[r], 0, 0x4140);
                const uint32_t hi = lane < 6 ? __byte_perm(words[r], 0, 0x4342) : lo;
                uint32_t q[5], prev = 0, power = 1;
#pragma unroll
                for (int h = 0; h < 5; ++h) {
                    // F(h) = floor(byte*3^h / 256). Each byte of F(h)-3*F(h-1)
                    // is in [0,2], so subtracting the packed words cannot borrow.
                    power *= 3;
                    const uint32_t cur = __byte_perm(lo*power, hi*power, 0x7531);
                    q[h] = (cur - 3*prev + 0x7f7f7f7fu) ^ 0x80808080u;
                    prev = cur;
                    if (lane < 6) {
                        row[lane < 4 ? lane + 4*h : lane + 16 + 2*h] = q[h];
                    }
                }
                if (lane == 6) {
                    row[30] = __byte_perm(q[0], q[1], 0x5410);
                    row[31] = __byte_perm(q[2], q[3], 0x5410);
                    row[32] = __float_as_int(__half2float(__ushort_as_half(words[r] >> 16)));
                }
            }
#pragma unroll
            for (int a = 0; a < 3; ++a) {
                const int idx = a*threads + t;
                if (idx < P*pitch/4) {
                    ((int4 *) sy)[idx] = buf[a];
                }
            }
            __syncthreads();
            if (kb + 1 < k1) {
                prefetch(kb + 1);
            }

            A ax[2][4];
            float dx[2][2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    load_ldmatrix(ax[r][k], sx + (ri + r*16)*pitch + 8*k, pitch);
                }
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    dx[r][l] = __int_as_float(sx[(ri + r*16 + C::get_i(l*2))*pitch + 32]);
                }
            }
#pragma unroll
            for (int col = 0; col < 4; ++col) {
                const int * sb = sy + (cj + col*8)*pitch;
                const float4 d0 = *(const float4 *) (sb + C::get_j(0)*pitch);
                const float4 d1 = *(const float4 *) (sb + C::get_j(1)*pitch);
                const float dy[2][4] = { {d0.x, d0.y, d0.z, d0.w}, {d1.x, d1.y, d1.z, d1.w} };
                float acc[2][4] = {};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    B by;
                    load_ldmatrix(by, sb + 4 + k*8, pitch);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        // At 1.5*2^23 an FP32 ULP is 1 on both sides. The
                        // signed int8 dot has magnitude <= 32*128, so the
                        // biased integer MMA gives the exact float after subtraction.
                        C dot;
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            dot.x[l] = 0x4b400000;
                        }
                        mma(dot, ax[r][k], by);
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            const float val = __fsub_rn(__int_as_float(dot.x[l]), 12582912.0f);
                            acc[r][l] = __fmaf_rn(val, dy[l%2][k], acc[r][l]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        result[col][r][l] = __fmaf_rn(acc[r][l], dx[r][l/2], result[col][r][l]);
                    }
                }
            }
            __syncthreads();
        }
        const int stride = k1 == blocks ? stride_out : 128;
        float * dst = k1 == blocks ? out + (int64_t) j0*stride + i0 : tmp + blockIdx.x*128*J;
#pragma unroll
        for (int col = 0; col < 4; ++col) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int j = cj + col*8 + C::get_j(l);
                    if (j < (k1 == blocks ? valid : J)) {
                        dst[j*stride + ri + r*16 + C::get_i(l)] = result[col][r][l];
                    }
                }
            }
        }
        at = (id + 1)*blocks;
    }
}

template<int J>
static void launch_mmq_ptq1_sm75(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const int blocks = (int) args.ncols_x / QK_PTQ1_0;
    const int ntx = ((int) args.ncols_dst + J - 1)/J;
    const int tiles = ntx*((int) args.nrows_x/128);
    const int sms = ggml_cuda_info().devices[ctx.device].nsm;
    // Match launch_mul_mat_q: changing the number of CTAs also changes
    // the order in which the partial dot products are rounded.
    const int waves = (tiles + sms - 1)/sms;
    const int grid = 100*tiles/(sms*waves) >= 90 ? tiles : std::min(sms, tiles*(blocks/2));
    ggml_cuda_pool_alloc<float> tmp(ctx.pool());
    if (tiles % grid != 0) {
        tmp.alloc((size_t) grid*128*J);
    }
    constexpr int warps = 4*((J+31)/32);
    mmq_ptq1_sm75<J><<<grid, dim3(32, warps), 0, stream>>>((const block_ptq1_0 *) args.x, args.y, args.dst, tmp.ptr,
            (int) args.nrows_x, blocks, (int) args.ncols_dst, (int) args.stride_row_x, (int) args.nrows_dst);
    if (tmp.ptr) {
        CUDA_CHECK(cudaGetLastError());
        const uint3 one = init_fastdiv_values(1);
        mul_mat_q_stream_k_fixup<GGML_TYPE_PTQ1_0, J, false, GGML_PREC_Q8>
                <<<dim3(grid, 4), dim3(32, 4), 0, stream>>>(nullptr, nullptr, args.dst, tmp.ptr,
                        init_fastdiv_values(blocks), (int) args.nrows_x, (int) args.ncols_dst, (int) args.nrows_dst,
                        one, (int) args.stride_channel_dst, one, (int) args.stride_sample_dst, init_fastdiv_values(ntx));
    }
}

static bool try_mmq_ptq1_sm75(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    static const bool enabled = ggml_cuda_env_tristate("GGML_CUDA_PTQ1_SM75") != 0;
    if (!enabled || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_TURING || ggml_cuda_batch_invariant() ||
            args.fusion.gate || args.ncols_y != args.ncols_dst || ((uintptr_t) args.x & 3) ||
            args.nrows_x < 1024 || args.nrows_x != args.nrows_dst || args.nrows_x*args.ncols_dst > INT32_MAX ||
            (args.ncols_x != 2560 && args.ncols_x != 4096 && args.ncols_x != 9216) ||
            !ggml_cuda_mmq_pq2_j128_supported(args)) {
        return false;
    }
    switch (args.J_best) {
        case  64: launch_mmq_ptq1_sm75< 64>(ctx, args, stream); break;
        case  80: launch_mmq_ptq1_sm75< 80>(ctx, args, stream); break;
        case  96: launch_mmq_ptq1_sm75< 96>(ctx, args, stream); break;
        case 112: launch_mmq_ptq1_sm75<112>(ctx, args, stream); break;
        case 128: launch_mmq_ptq1_sm75<128>(ctx, args, stream); break;
        default: return false;
    }
    return true;
}
