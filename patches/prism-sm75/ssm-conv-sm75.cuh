#pragma once

// The SILU result can alias the projection in place. Save the three input
// rows needed at each tile boundary before *any* tile overwrites them.
static __global__ void gdn_conv_edges_sm75(const float * x, const int32_t * ids, int64_t row_stride,
        float * cache, int64_t dst_off, float * edges, int tokens) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y*16;
    edges += blockIdx.y*3*8192 + c;
    if (t == 0) {
        // This thread owns both the read and the update even when the cache
        // source and destination are the same row.
        const float * src = cache + ids[0]*row_stride + c*3;
        float * dst = cache + dst_off + c*3;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            edges[j*8192] = src[j];
            dst[j] = x[(tokens-3+j)*8192 + c];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            edges[j*8192] = x[(t-3+j)*8192 + c];
        }
    }
}

// One block covers 16 tokens and one head. The three-value sliding window
// reads the projection directly, without the transposed CONCAT tensor.
static __global__ void gdn_conv_sm75(const float * x, const float4 * w, const float * edges,
                                    float * y, float * l2, float eps, int tokens) {
    const int tid = threadIdx.x;
    const int c = blockIdx.x*128 + tid;
    const int t = blockIdx.y*16;
    const int valid = min(16, tokens - t);
    const float4 wt = w[c];
    edges += blockIdx.y*3*8192 + c;
    float a = edges[0], b = edges[8192], d = edges[16384];
    __shared__ float values[16][128];
    __shared__ float scales[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i >= valid) {
            break;
        }
        const float e = x[(t+i)*8192 + c];
        float sum = 0.0f;
        sum += a*wt.x;
        sum += b*wt.y;
        sum += d*wt.z;
        sum += e*wt.w;
        a = b;
        b = d;
        d = e;
        const float v = ggml_cuda_op_silu_single(sum + 0.0f);
        y[(t+i)*8192 + c] = v;
        if (c < 4096) {
            values[i][tid] = v;
        }
    }
    if (c >= 4096) {
        return; // entire V head
    }
    __syncthreads();
    const int lane = tid % 32;
#pragma unroll
    for (int i = tid/32; i < valid; i += 4) {
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = values[i][lane + 32*j];
            sum += v*v;
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            scales[i] = rsqrtf(fmaxf(sum, eps*eps));
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < valid; ++i) {
        l2[(t+i)*4096 + c] = values[i][tid] * scales[i];
    }
}

static void launch_gdn_conv_sm75(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_gdn_fused_args & a) {
    const int tiles = (a.n_t+15)/16;
    ggml_cuda_pool_alloc<float> edges(ctx.pool(), tiles*3*8192);
    gdn_conv_edges_sm75<<<dim3(32, tiles), 256, 0, ctx.stream()>>>(a.x, a.ids, a.row_stride,
            a.cache_dst, a.snap_offs[0], edges.get(), a.n_t);
    gdn_conv_sm75<<<dim3(64, tiles), 128, 0, ctx.stream()>>>(a.x, (const float4 *) a.w,
            edges.get(), a.y, a.l2, a.eps, a.n_t);
}
