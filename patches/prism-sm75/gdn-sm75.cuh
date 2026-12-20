#pragma once

// One warp advances eight columns of a 128 x 128 recurrent state. Four
// groups of eight lanes each share their Q/K values across two columns.
// Each lane keeps the four partial sums of lanes n, n+8, n+16, n+24 of
// gated_delta_net_cuda. gdn_l8_reduce restores its exact shuffle tree.
static __global__ void __launch_bounds__(32) gdn_sm75(
        const float * q, const float * k, const float * v, const float * g, const float * beta,
        const float * bias, const float * a, const float * input, float * attn, float * output,
        int tokens, const int32_t * ids, int64_t state_stride, float scale) {
    const int lane = threadIdx.x % 8;
    const int head = blockIdx.y;
    const int col = blockIdx.x*8 + (threadIdx.x/8)*2;
    const int offset = (head*128 + col)*128;
    input += offset + (ids ? ids[0]*state_stride : 0);
    output += offset;
    q += (head%16)*128;
    k += (head%16)*128;
    v += head*128 + col;
    attn += head*128 + col;
    float state[2][4][4];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                state[c][r][m] = input[c*128 + r*32 + lane + 8*m];
            }
        }
    }
    const float dt = bias[head];
    const float decay = a[head];
#pragma unroll 2
    for (int t = 0; t < tokens; ++t) {
        float qt[4][4], kt[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int i = t*4096 + r*32 + lane + 8*m;
                qt[r][m] = q[i];
                kt[r][m] = k[i];
            }
        }
        const int ix = t*32 + head;
        const float z = g[ix] + dt;
        const float gd = expf(decay * (z > 20.0f ? z : logf(1.0f + expf(z))));
        const float bt = 1.0f / (1.0f + expf(-beta[ix]));
        float val[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float kv[4] = {}, av[4] = {};
#pragma unroll
            for (int m = 0; m < 4; ++m) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    kv[m] += state[c][r][m] * kt[r][m];
                }
            }
            const float delta = (v[t*8192 + c] - gd*gdn_l8_reduce(kv)) * bt;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    // Rounding the other product first changes the recurrent state.
                    float & s = state[c][r][m];
                    s = __fmaf_rn(gd, s, __fmul_rn(kt[r][m], delta));
                    av[m] += s * qt[r][m];
                }
            }
            val[c] = gdn_l8_reduce(av) * scale;
        }
        if (lane == 0) {
            attn[t*4096] = val[0];
            attn[t*4096 + 1] = val[1];
        }
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                output[c*128 + r*32 + lane + 8*m] = state[c][r][m];
            }
        }
    }
}
