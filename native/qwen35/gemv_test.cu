// Check the Q4_K / Q8_0 GEMV on real tensors against ggml's dequantization with an FP64 dot
// product, then time each product and report the bandwidth over the weight bytes.
#include "gguf_model.hpp"

#include <cmath>
#include <cstdlib>
#include <random>

using quant::Out;
using quant::Weight;

// The reference covers the first `checked` rows; the timing covers the whole matrix.
constexpr int checked = 16384;

static std::vector<float> dequantize(const GgufTensor& t) {
    const int64_t rows = std::min<int64_t>(t.ne[1], checked);
    std::vector<float> w(size_t(t.ne[0]) * rows);
    ggml_get_type_traits(t.type)->to_float(t.data, w.data(), int64_t(w.size()));
    return w;
}

template <Weight W, int K, Out O, int L, bool Pre = false>
static void check(const char* label, const GgufFile& file, const std::string& name,
                  const std::string& up_name, DeviceArena& arena, int sms) {
    const GgufTensor& t = file.at(name);
    if (t.ne[0] != K)
        throw std::runtime_error(name + ": unexpected width");
    quant::Matrix m = W == Weight::q4k ? upload_q4k(arena, t) : upload_q8(arena, {&t});
    quant::Matrix up;
    std::vector<float> w = dequantize(t), wu;
    if constexpr (O == Out::swiglu) {
        up = upload_q4k(arena, file.at(up_name));
        wu = dequantize(file.at(up_name));
    }

    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<__nv_bfloat16> x(K);
    std::vector<float> xf(K);
    for (int i = 0; i < K; ++i) {
        x[i] = __float2bfloat16(normal(rng));
        xf[i] = __bfloat162float(x[i]);
    }
    auto* dx = arena.upload(x.data(), K);
    auto* pq = arena.alloc<int8_t>(K);
    auto* pds = arena.alloc<float2>(K / 16);
    quant::quantize<K><<<1, quant::gemv_threads>>>(dx, pq, pds);
    const bool f32 = O == Out::f32;
    void* dy = f32 ? static_cast<void*>(arena.alloc<float>(m.rows))
                   : static_cast<void*>(arena.alloc<__nv_bfloat16>(m.rows));

    int per_sm = 0;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, quant::gemv<W, K, O, L, Pre>,
                                                       quant::gemv_threads, 0));
    const int rows_per_block = quant::gemv_threads / L;
    const char* full = std::getenv("GRID_FULL");
    const int waves = full && *full == '1' ? 1 << 20 : sms * per_sm;
    const int grid = std::min((m.rows + rows_per_block - 1) / rows_per_block, waves);
    quant::gemv<W, K, O, L, Pre><<<grid, quant::gemv_threads>>>(m, up, dx, dy, pq, pds);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());

    std::vector<float> y(m.rows);
    if (f32) {
        CUDA(cudaMemcpy(y.data(), dy, m.rows * 4, cudaMemcpyDeviceToHost));
    } else {
        std::vector<__nv_bfloat16> yb(m.rows);
        CUDA(cudaMemcpy(yb.data(), dy, m.rows * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < m.rows; ++i)
            y[i] = __bfloat162float(yb[i]);
    }
    double err = 0, ref_norm = 0, worst = 0;
    const int n = std::min(m.rows, checked);
    for (int r = 0; r < n; ++r) {
        double a = 0, b = 0;
        for (int k = 0; k < K; ++k) {
            a += double(w[size_t(r) * K + k]) * xf[k];
            if constexpr (O == Out::swiglu)
                b += double(wu[size_t(r) * K + k]) * xf[k];
        }
        double ref = O == Out::swiglu ? a / (1 + std::exp(-a)) * b : a;
        err += (y[r] - ref) * (y[r] - ref);
        ref_norm += ref * ref;
        worst = std::max(worst, std::fabs(y[r] - ref));
    }
    worst /= std::sqrt(ref_norm / n);

    cudaEvent_t a, b;
    CUDA(cudaEventCreate(&a));
    CUDA(cudaEventCreate(&b));
    // Replay the launches from a CUDA graph, as the runner does, so launch gaps do not count.
    const int reps = 50;
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < reps; ++i)
        quant::gemv<W, K, O, L, Pre><<<grid, quant::gemv_threads, 0, stream>>>(m, up, dx, dy, pq, pds);
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    CUDA(cudaGraphLaunch(exec, stream));
    CUDA(cudaEventRecord(a, stream));
    CUDA(cudaGraphLaunch(exec, stream));
    CUDA(cudaEventRecord(b, stream));
    CUDA(cudaEventSynchronize(b));
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms, a, b));
    const double bytes = double(t.bytes) * (O == Out::swiglu ? 2 : 1);
    std::printf("%-28s L %2d pre %d rows %6d K %5d  rel L2 err %.2e  max/rms %.2e  %7.1f us  %6.1f GB/s  grid %d\n",
                label, L, int(Pre), m.rows, K, std::sqrt(err / ref_norm), worst, 1000 * ms / reps,
                bytes * reps / (ms * 1e6), grid);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: qwen35-gemv-test MODEL.gguf\n");
        return 2;
    }
    try {
        GgufFile file(argv[1]);
        DeviceArena arena;
        int sms = 0;
        CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        const std::string M = "blk.0.";
#define CHECK(W, K, O, L, label, name, up) \
    check<Weight::W, K, Out::O, L>(label, file, name, up, arena, sms); \
    check<Weight::W, K, Out::O, L, true>(label, file, name, up, arena, sms)
        CHECK(q8, 2560, bf16, 8, "Q8_0 attn_qkv", M + "attn_qkv.weight", "");
        CHECK(q8, 2560, bf16, 16, "Q8_0 attn_qkv", M + "attn_qkv.weight", "");
        CHECK(q8, 2560, bf16, 32, "Q8_0 attn_qkv", M + "attn_qkv.weight", "");
        CHECK(q8, 4096, bf16, 8, "Q8_0 ssm_out", M + "ssm_out.weight", "");
        CHECK(q8, 4096, bf16, 16, "Q8_0 ssm_out", M + "ssm_out.weight", "");
        CHECK(q8, 4096, bf16, 32, "Q8_0 ssm_out", M + "ssm_out.weight", "");
        CHECK(q4k, 2560, swiglu, 8, "Q4_K ffn_gate+up swiglu", M + "ffn_gate.weight", M + "ffn_up.weight");
        CHECK(q4k, 2560, swiglu, 16, "Q4_K ffn_gate+up swiglu", M + "ffn_gate.weight", M + "ffn_up.weight");
        CHECK(q4k, 2560, swiglu, 32, "Q4_K ffn_gate+up swiglu", M + "ffn_gate.weight", M + "ffn_up.weight");
        CHECK(q4k, 9216, bf16, 8, "Q4_K ffn_down", M + "ffn_down.weight", "");
        CHECK(q4k, 9216, bf16, 16, "Q4_K ffn_down", M + "ffn_down.weight", "");
        CHECK(q4k, 9216, bf16, 32, "Q4_K ffn_down", M + "ffn_down.weight", "");
        CHECK(q4k, 2560, f32, 8, "Q4_K token_embd (logits)", "token_embd.weight", "");
        CHECK(q4k, 2560, f32, 16, "Q4_K token_embd (logits)", "token_embd.weight", "");
        CHECK(q4k, 2560, f32, 32, "Q4_K token_embd (logits)", "token_embd.weight", "");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
