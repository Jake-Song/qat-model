// GGUF low-bit matrices. A lane consumes one 32-weight piece and its two int8 input sums.
// On upload, transpose the bits so each 32-bit shift yields four dp4a operands.
// The device keeps 2-bit codes, an optional INT3 bit plane, and separate metadata.
// TQ1_0's base-3 bytes expand to two bits per trit here, never FP16 weights.
#pragma once

namespace quant {
template <Weight W>
constexpr int device_block_bytes() {
    // 256 weights. Q3_K stores the 16 signed 6-bit subscales as int8 for aligned loads.
    return W == Weight::q3k ? 114 : W == Weight::q2k ? 84 : 66;
}

template <Weight W>
__global__ void repack(const uint8_t* src, uint8_t* dst, int blocks) {
    const int u = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = u / 8, g = u % 8;
    if (b >= blocks)
        return;
    const uint8_t* p = src + b * (W == Weight::q3k ? 110 : W == Weight::q2k ? 84 : 54);
    constexpr bool q3 = W == Weight::q3k;
    unsigned lo[2] = {}, hi = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        unsigned code;
        if constexpr (W == Weight::tq1) {
            const int j = 32 * g + i;
            const int off = j < 160 ? j % 32 : j < 240 ? 32 + j % 16 : 48 + j % 4;
            const int plane = j < 160 ? j / 32 : j < 240 ? (j - 160) / 16 : (j - 240) / 4;
            const unsigned pow3[] = {1, 3, 9, 27, 81};
            code = ((p[off] * pow3[plane] & 255) * 3) >> 8;
        } else {
            code = (p[(q3 ? 32 : 16) + (g / 4) * 32 + i] >> (2 * (g % 4))) & 3;
        }
        lo[i / 4 % 2] |= code << (8 * (i % 4) + 2 * (i / 8));
        if constexpr (q3)
            hi |= unsigned((p[i] >> g) & 1) << (8 * (i % 4) + i / 4);
    }
    reinterpret_cast<uint2*>(dst)[u] = make_uint2(lo[0], lo[1]);
    uint8_t* meta = dst + blocks * (q3 ? 96 : 64);
    if constexpr (q3) {
        reinterpret_cast<unsigned*>(dst + blocks * 64)[u] = hi;
        for (int j = 2 * g; j < 2 * g + 2; ++j) {
            const int l = (p[96 + j % 8] >> (4 * (j / 8))) & 15;
            const int h = (p[104 + j % 4] >> (2 * (j / 4))) & 3;
            meta[b * 16 + j] = uint8_t((l | (h << 4)) - 32);
        }
        if (!g)
            reinterpret_cast<uint16_t*>(meta + blocks * 16)[b] = *reinterpret_cast<const uint16_t*>(p + 108);
    } else if constexpr (W == Weight::q2k) {
        reinterpret_cast<uint16_t*>(meta)[u] = reinterpret_cast<const uint16_t*>(p)[g];
        if (!g)
            reinterpret_cast<unsigned*>(meta + blocks * 16)[b] = *reinterpret_cast<const unsigned*>(p + 80);
    } else if (!g) {
        reinterpret_cast<uint16_t*>(meta)[b] = *reinterpret_cast<const uint16_t*>(p + 52);
    }
}

template <Weight W, int K>
__device__ inline void lowbit_load(const Matrix& m, int row, int u, int4& code, int4& head) {
    const int blocks = m.rows * (K / 256);
    const int i = row * (K / 32) + u;
    const auto* bytes = static_cast<const uint8_t*>(m.data);
    const int2 lo = __ldg(reinterpret_cast<const int2*>(bytes) + i);
    code = make_int4(lo.x, lo.y, 0, 0);
    head = make_int4(0, 0, 0, 0);
    if constexpr (W == Weight::q3k)
        code.z = __ldg(reinterpret_cast<const int*>(bytes + blocks * 64) + i);
    const auto* meta = bytes + blocks * (W == Weight::q3k ? 96 : 64);
    if constexpr (W != Weight::tq1) {
        head.y = __ldg(reinterpret_cast<const unsigned short*>(meta) + i);
        meta += blocks * 16;
    }
    if constexpr (W == Weight::q2k)
        head.x = __ldg(reinterpret_cast<const int*>(meta) + i / 8);
    else
        head.x = __ldg(reinterpret_cast<const unsigned short*>(meta) + i / 8);
}

// Reuse the packed logits table for the tied embedding lookup.
template <Weight W, int K>
__global__ void embed_lowbit(const Row* rows, Matrix table, B* x) {
    for (int e = threadIdx.x; e < K; e += blockDim.x) {
        int4 code, head;
        lowbit_load<W, K>(table, rows[0].token, e / 32, code, head);
        const int i = e % 32, h = i / 16;
        const int shift = 8 * (i % 4) + 2 * (i / 8);
        const int q = ((i & 4 ? code.y : code.x) >> shift) & 3;
        const int sc = head.y >> (8 * h);
        const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&head.x));
        if constexpr (W == Weight::q3k) {
            const int high = (code.z >> (8 * (i % 4) + i / 4)) & 1;
            x[e] = bf(d.x * int8_t(sc) * (q + 4 * high - 4));
        } else if constexpr (W == Weight::q2k) {
            x[e] = bf(d.x * (sc & 15) * q - d.y * ((sc >> 4) & 15));
        } else {
            x[e] = bf(d.x * (q - 1));
        }
    }
}

template <Weight W>
__device__ inline float lowbit_dot(int u, int4 code, int4 head, const int8_t* q, const float2* ds) {
    const float2 d = __half22float2(*reinterpret_cast<const __half2*>(&head.x));
    float total = 0;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int4 v = *reinterpret_cast<const int4*>(q + 32 * u + 16 * h);
        const float2 s = ds[2 * u + h];
        const int x[] = {v.x, v.y, v.z, v.w};
        int dot = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int a = ((j % 2 ? code.y : code.x) >> (4 * h + 2 * (j / 2))) & 0x03030303;
            if constexpr (W == Weight::q3k)
                a |= ((unsigned(code.z) >> (4 * h + j)) & 0x01010101) << 2;
            dot = __dp4a(a, x[j], dot);
        }
        const int sc = head.y >> (8 * h);
        if constexpr (W == Weight::q2k)
            total += d.x * (sc & 15) * s.x * dot - d.y * ((sc >> 4) & 15) * s.y;
        else if constexpr (W == Weight::q3k)
            total += d.x * int8_t(sc) * (s.x * dot - 4 * s.y);
        else
            total += d.x * (s.x * dot - s.y);
    }
    return total;
}
} // namespace quant
