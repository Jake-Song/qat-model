// Check quantized GEMV on real tensors against ggml's dequantization with an FP64 dot
// product, then time each product and report the bandwidth over the weight bytes.
#include "gguf_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <random>
#include <type_traits>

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

// Rotate independent copies of the weights so that small matrices do not stay in L2
// during graph replay. Allocate and populate them outside the timed region.
static quant::Matrix replica(DeviceArena& arena, quant::Matrix m, size_t matrix_bytes) {
    const size_t elements = size_t(m.rows) * m.cols;
    const size_t bytes = m.scales ? elements : matrix_bytes;
    auto* data = arena.alloc<uint8_t>(bytes);
    CUDA(cudaMemcpy(data, m.data, bytes, cudaMemcpyDeviceToDevice));
    m.data = data;
    if (m.scales) {
        auto* scales = arena.alloc<__half>(elements / 32);
        CUDA(cudaMemcpy(scales, m.scales, elements / 32 * sizeof(__half), cudaMemcpyDeviceToDevice));
        m.scales = scales;
    }
    return m;
}

template <Weight W, int K, Out O, int L, bool Pre = false, int Threads = quant::gemv_threads>
static void check(const char* label, const GgufFile& file, const std::string& name,
                  const std::string& up_name, bool streaming, int sms) {
    DeviceArena arena;
    const GgufTensor& t = file.at(name);
    if (t.ne[0] != K)
        throw std::runtime_error(name + ": unexpected width");
    quant::Matrix m = upload_matrix(arena, {&t});
    const size_t matrix_bytes = arena.bytes;
    if (m.type != W)
        throw std::runtime_error("unexpected GEMV type");
    quant::Matrix up;
    std::vector<float> w = dequantize(t), wu;
    if constexpr (O == Out::swiglu) {
        up = upload_matrix(arena, {&file.at(up_name)});
        if (up.type != W || up.rows != m.rows || up.cols != m.cols)
            throw std::runtime_error("gate/up mismatch");
        wu = dequantize(file.at(up_name));
    }

    if constexpr (O == Out::f32 && W != Weight::q4k) {
        using B = __nv_bfloat16;
        auto* dx = arena.alloc<B>(K);
        std::vector<B> out(K);
        for (int token : {0, 1, 1234, m.rows - 1}) {
            Row row{token, 0, 0};
            quant::embed_lowbit<W, K><<<1, 256>>>(arena.upload(&row, 1), m, dx);
            CUDA(cudaMemcpy(out.data(), dx, K * sizeof(B), cudaMemcpyDeviceToHost));
            std::vector<float> ref(K);
            ggml_get_type_traits(t.type)->to_float(t.data + size_t(token) * (t.bytes / m.rows),
                                                  ref.data(), K);
            for (int j = 0; j < K; ++j)
                if (__bfloat162float(out[j]) != __bfloat162float(__float2bfloat16(ref[j])))
                    throw std::runtime_error("embedding lookup differs from ggml");
        }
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
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, quant::gemv<W, K, O, L, Pre, Threads>,
                                                       Threads, 0));
    const int rows_per_block = Threads / L;
    const char* full = std::getenv("GRID_FULL");
    if (const char* blocks = std::getenv("GRID_BLOCKS_PER_SM")) {
        per_sm = std::stoi(blocks);
        if (per_sm < 1 || per_sm > 32)
            throw std::runtime_error("GRID_BLOCKS_PER_SM must be in [1, 32]");
    }
    const int waves = full && *full == '1' ? 1 << 20 : sms * per_sm;
    const int grid = std::min((m.rows + rows_per_block - 1) / rows_per_block, waves);
    quant::gemv<W, K, O, L, Pre, Threads><<<grid, Threads>>>(m, up, dx, dy, pq, pds);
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
    if (!(std::sqrt(err / ref_norm) < .02))
        throw std::runtime_error(std::string(label) + ": relative L2 error exceeds 2%");

    cudaEvent_t a, b;
    CUDA(cudaEventCreate(&a));
    CUDA(cudaEventCreate(&b));
    // Replay the launches from a CUDA graph, as the runner does, so launch gaps do not count.
    const size_t bytes = matrix_bytes * (O == Out::swiglu ? 2 : 1);
    constexpr size_t working_set = 192 << 20;
    const int copies = streaming ? int((working_set + bytes - 1) / bytes) : 1;
    std::vector<quant::Matrix> weights{m}, gates{up};
    for (int i = 1; i < copies; ++i) {
        weights.push_back(replica(arena, m, matrix_bytes));
        if constexpr (O == Out::swiglu)
            gates.push_back(replica(arena, up, matrix_bytes));
    }
    const int reps = ((50 + copies - 1) / copies) * copies;
    cudaStream_t stream;
    CUDA(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < reps; ++i) {
        if constexpr (Pre) {
            if (streaming)
                quant::quantize<K><<<1, quant::gemv_threads, 0, stream>>>(dx, pq, pds);
        }
        quant::gemv<W, K, O, L, Pre, Threads><<<grid, Threads, 0, stream>>>(
            weights[i % copies], gates[i % gates.size()], dx, dy, pq, pds);
    }
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec, graph, 0));
    CUDA(cudaGraphLaunch(exec, stream));
    CUDA(cudaEventRecord(a, stream));
    CUDA(cudaGraphLaunch(exec, stream));
    CUDA(cudaEventRecord(b, stream));
    CUDA(cudaEventSynchronize(b));
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms, a, b));
    CUDA(cudaGraphExecDestroy(exec));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaEventDestroy(a));
    CUDA(cudaEventDestroy(b));
    std::printf("%-28s L %2d pre %d rows %6d K %5d  rel L2 err %.2e  max/rms %.2e  %7.1f us  %6.1f GB/s  grid %d\n",
                label, L, int(Pre), m.rows, K, std::sqrt(err / ref_norm), worst, 1000 * ms / reps,
                bytes * reps / (ms * 1e6), grid);
}

template <Weight W>
static void lowbit_tests(const GgufFile& file, bool streaming, int sms) {
    const auto& gate = file.at("blk.0.ffn_gate.weight");
    const std::string label = ggml_type_name(gate.type);
    const auto run = [&](auto lanes) {
        constexpr int L = decltype(lanes)::value;
        check<W, 2560, Out::swiglu, L>((label + " ffn_gate+up swiglu").c_str(), file,
                                       "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", streaming, sms);
        check<W, 9216, Out::bf16, L>((label + " ffn_down").c_str(), file,
                                      "blk.0.ffn_down.weight", "", streaming, sms);
    };
    run(std::integral_constant<int, 16>{});
    run(std::integral_constant<int, 32>{});
    if (file.at("token_embd.weight").type == gate.type) {
        check<W, 2560, Out::bf16, 32>((label + " attn_qkv").c_str(), file,
                                       "blk.0.attn_qkv.weight", "", streaming, sms);
        check<W, 4096, Out::bf16, 32>((label + " ssm_out").c_str(), file,
                                       "blk.0.ssm_out.weight", "", streaming, sms);
        check<W, 2560, Out::f32, 32>((label + " token_embd").c_str(), file,
                                      "token_embd.weight", "", streaming, sms);
    }
}

int main(int argc, char** argv) {
    const bool orin = argc == 3 && std::strcmp(argv[2], "--orin") == 0;
    const bool streaming = orin || (argc == 3 && std::strcmp(argv[2], "--stream") == 0);
    if (argc != 2 && !streaming) {
        std::fprintf(stderr, "usage: qwen35-gemv-test MODEL.gguf [--stream|--orin]\n");
        return 2;
    }
    try {
        GgufFile file(argv[1]);
        int sms = 0;
        CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        const std::string M = "blk.0.";
        switch (file.at(M + "ffn_gate.weight").type) {
            case GGML_TYPE_Q3_K: lowbit_tests<Weight::q3k>(file, streaming, sms); return 0;
            case GGML_TYPE_Q2_K: lowbit_tests<Weight::q2k>(file, streaming, sms); return 0;
            case GGML_TYPE_TQ1_0: lowbit_tests<Weight::tq1>(file, streaming, sms); return 0;
            default: break;
        }
        if (orin) {
            check<Weight::q8, 2560, Out::bf16, 32, false, 128>(
                "Q8_0 attn_qkv", file, M + "attn_qkv.weight", "", true, sms);
            check<Weight::q8, 4096, Out::bf16, 32>(
                "Q8_0 ssm_out", file, M + "ssm_out.weight", "", true, sms);
            check<Weight::q4k, 2560, Out::swiglu, 32, false, 128>(
                "Q4_K ffn_gate+up swiglu", file, M + "ffn_gate.weight", M + "ffn_up.weight", true, sms);
            check<Weight::q4k, 9216, Out::bf16, 32>(
                "Q4_K ffn_down", file, M + "ffn_down.weight", "", true, sms);
            check<Weight::q4k, 2560, Out::f32, 32, false, 128>(
                "Q4_K token_embd (logits)", file, "token_embd.weight", "", true, sms);
            return 0;
        }
#define CHECK(W, K, O, L, label, name, up) \
    check<Weight::W, K, Out::O, L>(label, file, name, up, streaming, sms); \
    check<Weight::W, K, Out::O, L, true>(label, file, name, up, streaming, sms)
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
