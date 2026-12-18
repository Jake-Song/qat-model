// Batch-1 decode of Qwen3.5-4B GGUFs (Q4_K/Q8_0, Q3_K, Q2_K and TQ1_0).
// One token per step: prompts are fed through the same step, so there is no prefill path yet.
//
//   qwen35-decode MODEL.gguf --bench TEACHER.kld [--prompt 2048] [--generate 256] [--repeats 1] [--eager] [--orin]
//   qwen35-decode MODEL.gguf --prompts token-ids.txt --generate 8
//   qwen35-decode MODEL.gguf --kl TEACHER.kld [--chunks N] [--out per-token.f32]
//
// TEACHER.kld is llama-perplexity's --kl-divergence-base file. It supplies the token IDs (so no
// tokenizer is needed) and, for --kl, the BF16 model's log-probabilities to compare against.
#include "gguf_model.hpp"
#include <cuda_profiler_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <sstream>

using kernels::B;
using quant::Matrix;
using quant::Out;
using quant::Weight;

namespace {

struct Config {
    int hidden, layers, heads, kvh, head_dim, rotary, ffn, key_heads, value_heads, dk, dv, conv,
        vocab;
    float eps, theta;
    std::vector<bool> recurrent;
    int qwidth() const { return heads * head_dim; }
    int kvwidth() const { return kvh * head_dim; }
    int channels() const { return 2 * key_heads * dk + value_heads * dv; }
    int vwidth() const { return value_heads * dv; }
};

struct Layer {
    bool full;
    float *attn_norm, *post_norm;
    Matrix in, out, gate, up, down;
    // Full attention.
    float *q_norm = nullptr, *k_norm = nullptr;
    B* cache = nullptr;
    // Gated DeltaNet.
    B *conv = nullptr, *history = nullptr;
    float *alog = nullptr, *bias = nullptr, *gated_norm = nullptr, *state = nullptr;
};

struct StepInput {
    Row row;
    Segment segment;
};

constexpr int attention_stage = 32;
// Key stages per attention block. A100: up to 2 blocks per SM.
constexpr int attention_span = 3;

// Persistent blocks: as many as fit on the GPU at once, each quantizing x once and then striding
// over its rows; on Turing this beat one block per row group for every matrix here.
template <Weight W, int K, Out O, int L, int Threads = quant::gemv_threads>
void resident_gemv(const Matrix& m, const Matrix& up, const B* x, void* y, cudaStream_t s) {
    static const int resident = [] {
        int sms = 0, per_sm = 0;
        CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
        CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, quant::gemv<W, K, O, L, false, Threads>,
                                                           Threads, 0));
        return sms * per_sm;
    }();
    const int rows_per_block = Threads / L;
    const int grid = std::min((m.rows + rows_per_block - 1) / rows_per_block, resident);
    quant::gemv<W, K, O, L, false, Threads><<<grid, Threads, 0, s>>>(m, up, x, y);
}

class Runner {
    DeviceArena arena;
    Config c{};
    std::vector<Layer> layers;
    Matrix embedding;
    float *final_norm, *inv_freq, *qk, *logits, *partial;
    float2 *gates, *stats;
    B *x, *normed, *proj, *branch, *act, *work, *context;
    int *pages, *sampled;
    StepInput *input, *host_input;
    int* host_sampled;
    kernels::QueryTile* tiles;
    Sample* samples;
    kernels::Winner* winners;
    int max_ctx, splits, page_stride;
    bool tensor_cores, l4, orin;
    int sms;
    cudaStream_t stream;
    cudaGraphExec_t graph = nullptr;
    bool use_graph;

    // L4 reaches streaming bandwidth with one warp per row and a small persistent grid.
    // The longer FFN down projection benefits from two blocks per SM. For the much larger
    // vocabulary projection, give each row group its own block instead.
    template <Weight W, int K, Out O, int DefaultLanes>
    void gemv(const Matrix& m, const Matrix& up, const B* x, void* y, cudaStream_t s) {
        // Orin has a small SM count and shares DRAM with the CPU. Use a resident grid,
        // one warp per output and four warps for K=2560. Keep eight warps for longer
        // inputs to limit the number of BF16 vectors each thread needs to quantize.
        if (orin)
            return resident_gemv<W, K, O, 32, K == 2560 ? 128 : 256>(m, up, x, y, s);
        if (!l4)
            return resident_gemv<W, K, O, DefaultLanes>(m, up, x, y, s);
        constexpr int lanes = 32, rows = quant::gemv_threads / lanes;
        const int full = (m.rows + rows - 1) / rows;
        const int grid = O == Out::f32 ? full : std::min(full, sms * (K == 9216 ? 2 : 1));
        quant::gemv<W, K, O, lanes><<<grid, quant::gemv_threads, 0, s>>>(m, up, x, y);
    }

    // Keep the original Q4_K/Q8_0 tuning. Low-bit matrices use a full warp per row.
    template <Weight Base, int K, Out O, int L>
    void projection(const Matrix& m, const Matrix& up, const B* in, void* out) {
        switch (m.type) {
            case Base: return gemv<Base, K, O, L>(m, up, in, out, stream);
            case Weight::q3k: return gemv<Weight::q3k, K, O, 32>(m, up, in, out, stream);
            case Weight::q2k: return gemv<Weight::q2k, K, O, 32>(m, up, in, out, stream);
            case Weight::tq1: return gemv<Weight::tq1, K, O, 32>(m, up, in, out, stream);
            default: throw std::runtime_error("unexpected projection type");
        }
    }

    void embed() {
        const Row* row = &input->row;
        switch (embedding.type) {
            case Weight::q4k:
                quant::embed_q4k<<<1, 256, 0, stream>>>(row,
                    static_cast<const quant::BlockQ4K*>(embedding.data), x, c.hidden);
                break;
            case Weight::q3k:
                quant::embed_lowbit<Weight::q3k, 2560><<<1, 256, 0, stream>>>(row, embedding, x);
                break;
            case Weight::q2k:
                quant::embed_lowbit<Weight::q2k, 2560><<<1, 256, 0, stream>>>(row, embedding, x);
                break;
            case Weight::tq1:
                quant::embed_lowbit<Weight::tq1, 2560><<<1, 256, 0, stream>>>(row, embedding, x);
                break;
            default: throw std::runtime_error("unsupported embedding type");
        }
    }

    float* vector(const GgufFile& file, const std::string& name, float shift = 0.0f) {
        std::vector<float> v = f32_vector(file.at(name));
        for (float& w : v)
            w += shift;
        return arena.upload(v.data(), v.size());
    }

public:
    Runner(const std::string& path, int max_ctx, bool use_graph, bool force_orin)
        : max_ctx(max_ctx), use_graph(use_graph) {
        GgufFile file(path);
        if (file.str("general.architecture") != "qwen35")
            throw std::runtime_error("expected a qwen35 GGUF");
        c.hidden = file.u32("qwen35.embedding_length");
        c.layers = file.u32("qwen35.block_count");
        c.heads = file.u32("qwen35.attention.head_count");
        c.kvh = file.u32("qwen35.attention.head_count_kv");
        c.head_dim = file.u32("qwen35.attention.key_length");
        c.rotary = file.u32("qwen35.rope.dimension_count");
        c.ffn = file.u32("qwen35.feed_forward_length");
        c.key_heads = file.u32("qwen35.ssm.group_count");
        c.value_heads = file.u32("qwen35.ssm.time_step_rank");
        c.dk = file.u32("qwen35.ssm.state_size");
        c.dv = file.u32("qwen35.ssm.inner_size") / c.value_heads;
        c.conv = file.u32("qwen35.ssm.conv_kernel");
        c.eps = file.f32("qwen35.attention.layer_norm_rms_epsilon");
        c.theta = file.f32("qwen35.rope.freq_base");
        c.recurrent = file.bools("qwen35.attention.recurrent_layers");
        c.vocab = int(file.at("token_embd.weight").ne[1]);
        // The kernels below are instantiated for these shapes.
        if (c.hidden != 2560 || c.ffn != 9216 || c.heads != 16 || c.kvh != 4 || c.head_dim != 256 ||
            c.rotary != 64 || c.key_heads != 16 || c.value_heads != 32 || c.dk != 128 ||
            c.dv != 128 || c.conv != 4 || int(c.recurrent.size()) != c.layers)
            throw std::runtime_error("expected Qwen3.5-4B shapes");
        if (max_ctx % (attention_stage * attention_span))
            throw std::runtime_error("context must be a multiple of 96");

        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop, 0));
        tensor_cores = prop.major >= 8;
        l4 = std::strcmp(prop.name, "NVIDIA L4") == 0;
        sms = prop.multiProcessorCount;
        orin = force_orin || (prop.major == 8 && prop.minor == 7);
        CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        // RMSNorm weights in the GGUF already include qwen.c's "1 +"; A_log is stored as -exp(A_log).
        embedding = upload_matrix(arena, {&file.at("token_embd.weight")});
        if (embedding.cols != c.hidden)
            throw std::runtime_error("unexpected embedding width");
        if (orin)
            file.discard_pages();
        final_norm = vector(file, "output_norm.weight", -1.0f);
        const int pitch_gdn = c.channels() + c.vwidth() + 2 * c.value_heads;
        page_stride = max_ctx / page_size;
        for (int i = 0; i < c.layers; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            Layer l;
            l.full = !c.recurrent[i];
            l.attn_norm = vector(file, p + "attn_norm.weight", -1.0f);
            l.post_norm = vector(file, p + "post_attention_norm.weight", -1.0f);
            l.gate = upload_matrix(arena, {&file.at(p + "ffn_gate.weight")});
            l.up = upload_matrix(arena, {&file.at(p + "ffn_up.weight")});
            l.down = upload_matrix(arena, {&file.at(p + "ffn_down.weight")});
            if (l.gate.type != l.up.type || l.gate.cols != c.hidden || l.gate.rows != c.ffn ||
                l.up.cols != c.hidden || l.up.rows != c.ffn || l.down.cols != c.ffn || l.down.rows != c.hidden)
                throw std::runtime_error("unexpected FFN shape or gate/up format mismatch");
            if (l.full) {
                l.in = upload_matrix(arena, {&file.at(p + "attn_q.weight"), &file.at(p + "attn_k.weight"),
                                         &file.at(p + "attn_v.weight")});
                l.out = upload_matrix(arena, {&file.at(p + "attn_output.weight")});
                l.q_norm = vector(file, p + "attn_q_norm.weight", -1.0f);
                l.k_norm = vector(file, p + "attn_k_norm.weight", -1.0f);
                l.cache = arena.alloc<B>(size_t(max_ctx) * 2 * c.kvwidth());
                if (l.in.rows != 2 * (c.qwidth() + c.kvwidth()))
                    throw std::runtime_error("unexpected attention projection");
            } else {
                l.in = upload_matrix(arena, {&file.at(p + "attn_qkv.weight"), &file.at(p + "attn_gate.weight"),
                                         &file.at(p + "ssm_beta.weight"), &file.at(p + "ssm_alpha.weight")});
                l.out = upload_matrix(arena, {&file.at(p + "ssm_out.weight")});
                if (l.in.rows != pitch_gdn)
                    throw std::runtime_error("unexpected GDN projection");
                std::vector<float> conv = f32_vector(file.at(p + "ssm_conv1d.weight"));
                std::vector<B> conv_bf(conv.size());
                for (size_t k = 0; k < conv.size(); ++k)
                    conv_bf[k] = __float2bfloat16_rn(conv[k]);
                l.conv = arena.upload(conv_bf.data(), conv_bf.size());
                std::vector<float> a = f32_vector(file.at(p + "ssm_a"));
                for (float& v : a)
                    v = std::log(-v);
                l.alog = arena.upload(a.data(), a.size());
                l.bias = vector(file, p + "ssm_dt.bias");
                l.gated_norm = vector(file, p + "ssm_norm.weight");
                l.state = arena.alloc<float>(size_t(c.value_heads) * c.dv * c.dk);
                l.history = arena.alloc<B>(size_t(c.conv - 1) * c.channels());
            }
            if (l.in.cols != c.hidden || l.out.cols != 4096 || l.out.rows != c.hidden)
                throw std::runtime_error("unexpected mixer shape");
            layers.push_back(l);
            if (orin)
                file.discard_pages();
        }

        std::vector<float> freq(c.rotary / 2);
        for (int j = 0; j < c.rotary / 2; ++j)
            freq[j] = float(std::pow(double(c.theta), -2.0 * j / c.rotary));
        inv_freq = arena.upload(freq.data(), freq.size());
        std::vector<int> identity(page_stride);
        std::iota(identity.begin(), identity.end(), 0);
        pages = arena.upload(identity.data(), identity.size());
        const kernels::QueryTile tile{0, 1};
        tiles = arena.upload(&tile, 1);
        const Sample greedy{0, 0.0f, 0};
        samples = arena.upload(&greedy, 1);

        const int pitch = std::max(pitch_gdn, 2 * (c.qwidth() + c.kvwidth()));
        x = arena.alloc<B>(c.hidden);
        normed = arena.alloc<B>(c.hidden);
        branch = arena.alloc<B>(c.hidden);
        proj = arena.alloc<B>(pitch);
        act = arena.alloc<B>(c.ffn);
        work = arena.alloc<B>(std::max(c.channels(), c.qwidth()));
        context = arena.alloc<B>(std::max(c.vwidth(), c.qwidth()));
        qk = arena.alloc<float>(2 * c.key_heads * c.dk);
        gates = arena.alloc<float2>(c.value_heads);
        splits = max_ctx / (attention_stage * attention_span);
        partial = arena.alloc<float>(size_t(c.kvh) * splits * (c.heads / c.kvh) * c.head_dim);
        stats = arena.alloc<float2>(size_t(c.kvh) * splits * (c.heads / c.kvh));
        logits = arena.alloc<float>(c.vocab);
        winners = arena.alloc<kernels::Winner>((c.vocab + kernels::sample_tile - 1) / kernels::sample_tile);
        sampled = arena.alloc<int>(1);
        input = arena.alloc<StepInput>(1);
        CUDA(cudaMallocHost(&host_input, sizeof(StepInput)));
        CUDA(cudaMallocHost(&host_sampled, sizeof(int)));
        if (orin)
            std::fprintf(stderr, "Orin GEMV, %d SMs, context %d, device buffers %.1f MiB\n",
                         sms, max_ctx, arena.bytes / 1048576.);
        if (tensor_cores)
            CUDA(cudaFuncSetAttribute(kernels::attention<256, true>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      kernels::attention_smem_bytes<256, true>()));
    }

    size_t buffer_bytes() const { return arena.bytes; }
    const Config& config() const { return c; }
    const float* device_logits() const { return logits; }
    cudaStream_t cuda_stream() const { return stream; }

    void delta(Layer& l) {
        const int pitch = c.channels() + c.vwidth() + 2 * c.value_heads;
        const Segment* segment = &input->segment;
        projection<Weight::q8, 2560, Out::bf16, 16>(l.in, {}, normed, proj);
        kernels::convolution_k4_vec4<false><<<dim3((c.channels() / 4 + 63) / 64, 1), 64, 0, stream>>>(
            proj, l.conv, l.history, work, segment, c.channels(), pitch);
        kernels::delta_inputs_128<float><<<dim3(1, (c.key_heads + 7) / 8), 256, 0, stream>>>(
            work, proj, l.alog, l.bias, qk, gates, c.key_heads, c.value_heads, c.vwidth(),
            c.channels(), pitch);
        kernels::delta_scan<4, false, float><<<dim3(c.dv / 4, c.value_heads, 1), 128, 0, stream>>>(
            qk, work, gates, l.state, context, segment, c.key_heads, c.value_heads, c.dk, c.dv,
            c.channels());
        kernels::gated_norm_128<<<dim3(1, (c.value_heads + 7) / 8), 256, 0, stream>>>(
            context, proj, l.gated_norm, c.value_heads, pitch, c.channels(), c.eps);
        projection<Weight::q8, 4096, Out::bf16, 8>(l.out, {}, context, branch);
    }

    void attention(Layer& l) {
        const int group = c.heads / c.kvh;
        const Row* row = &input->row;
        projection<Weight::q8, 2560, Out::bf16, 16>(l.in, {}, normed, proj);
        kernels::prepare_attention_256<<<dim3(1, (c.heads + c.kvh + 7) / 8), 256, 0, stream>>>(
            proj, row, pages, l.q_norm, l.k_norm, inv_freq, work, l.cache, c.heads, c.kvh, c.rotary,
            c.eps, page_stride);
        if (tensor_cores)
            kernels::attention<256, true><<<dim3(splits, c.kvh, 1), 32 * kernels::attention_warps,
                                            kernels::attention_smem_bytes<256, true>(), stream>>>(
                work, proj, row, tiles, pages, l.cache, context, partial, stats, c.kvh, group,
                page_stride, attention_span);
        else
            quant::attention_cuda_cores<256, 4, attention_span><<<dim3(splits, c.kvh), 256, 0, stream>>>(
                work, row, pages, l.cache, partial, stats, c.kvh, page_stride);
        kernels::merge_attention<<<dim3(1, c.heads), c.head_dim, 0, stream>>>(
            partial, stats, proj, row, context, c.kvh, group, splits, attention_span);
        projection<Weight::q8, 4096, Out::bf16, 8>(l.out, {}, context, branch);
    }

    // Everything after the input upload: embedding, 32 layers, logits and greedy sampling.
    void enqueue() {
        CUDA(cudaMemcpyAsync(input, host_input, sizeof(StepInput), cudaMemcpyHostToDevice, stream));
        embed();
        kernels::norm<<<1, 256, 0, stream>>>(x, layers[0].attn_norm, normed, c.hidden, c.eps);
        for (int i = 0; i < c.layers; ++i) {
            Layer& l = layers[i];
            if (l.full)
                attention(l);
            else
                delta(l);
            kernels::residual_norm<<<1, 256, 0, stream>>>(x, branch, l.post_norm, normed, c.hidden, c.eps);
            projection<Weight::q4k, 2560, Out::swiglu, 32>(l.gate, l.up, normed, act);
            projection<Weight::q4k, 9216, Out::bf16, 16>(l.down, {}, act, branch);
            const float* next = i + 1 < c.layers ? layers[i + 1].attn_norm : final_norm;
            kernels::residual_norm<<<1, 256, 0, stream>>>(x, branch, next, normed, c.hidden, c.eps);
        }
        projection<Weight::q4k, 2560, Out::f32, 32>(embedding, {}, normed, logits);
        const int tiles_n = (c.vocab + kernels::sample_tile - 1) / kernels::sample_tile;
        kernels::sample_tiles<true, float><<<dim3(tiles_n, 1), 256, 0, stream>>>(logits, samples, winners, c.vocab);
        kernels::sample_final<<<1, 256, 0, stream>>>(winners, sampled, tiles_n);
        CUDA(cudaMemcpyAsync(host_sampled, sampled, sizeof(int), cudaMemcpyDeviceToHost, stream));
    }

    // Run one token at `pos` and return the greedy next token. The first call runs directly; with
    // graphs on, the second captures the step, and later calls replay it (positions are read on
    // the device, so one graph serves every step). The step waits for the GPU, since the next
    // call rewrites the pinned input that the step's first copy reads.
    int step(int token, int pos) {
        if (token < 0 || token >= c.vocab)
            throw std::runtime_error("token outside vocabulary");
        if (pos >= max_ctx)
            throw std::runtime_error("context full");
        *host_input = {{token, 0, pos}, {0, 1, 0, pos}};
        if (graph) {
            CUDA(cudaGraphLaunch(graph, stream));
        } else if (use_graph && captured_once) {
            cudaGraph_t g;
            CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            enqueue();
            CUDA(cudaStreamEndCapture(stream, &g));
            CUDA(cudaGraphInstantiate(&graph, g, 0));
            CUDA(cudaGraphDestroy(g));
            CUDA(cudaGraphLaunch(graph, stream));
        } else {
            enqueue();
            captured_once = true;
        }
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(stream));
        return *host_sampled;
    }

private:
    bool captured_once = false;
};

struct Teacher {
    int ctx, vocab, chunks;
    std::vector<int> tokens;
    std::string path;
    size_t row_values() const { return size_t(vocab) + vocab % 2 + 4; }
    size_t rows_per_chunk() const { return size_t(ctx - 1 - ctx / 2); }
    size_t row_offset(int chunk, int j) const {
        return 20 + 4 * size_t(ctx) * chunks +
               (size_t(chunk) * rows_per_chunk() + j) * row_values() * sizeof(uint16_t);
    }
    explicit Teacher(const std::string& p) : path(p) {
        std::ifstream in(p, std::ios::binary);
        char magic[8];
        int head[3];
        if (!in.read(magic, 8) || std::string(magic, 8) != "_logits_" ||
            !in.read(reinterpret_cast<char*>(head), sizeof(head)))
            throw std::runtime_error("not a llama-perplexity KL base file: " + p);
        ctx = head[0];
        vocab = head[1];
        chunks = head[2];
        if (ctx < 3 || vocab <= 0 || chunks <= 0)
            throw std::runtime_error("invalid teacher dimensions");
        tokens.resize(size_t(ctx) * chunks);
        if (!in.read(reinterpret_cast<char*>(tokens.data()), tokens.size() * 4))
            throw std::runtime_error("truncated token IDs");
    }
};

double percentile(std::vector<float> v, double q) {
    std::sort(v.begin(), v.end());
    return v[std::min(v.size() - 1, size_t(q * (v.size() - 1) + 0.5))];
}

// One independent request per line. Position zero resets convolution and recurrent state.
// Return all N greedy IDs including the first prediction from the last prompt position.
int prompts(const std::string& model, const std::string& path, int generate, bool graphs, bool orin) {
    std::ifstream in(path);
    std::vector<std::vector<int>> requests;
    std::string line;
    int longest = 0;
    while (std::getline(in, line)) {
        auto& ids = requests.emplace_back();
        std::istringstream row(line);
        for (int t; row >> t;)
            ids.push_back(t);
        if (ids.empty() || !row.eof())
            throw std::runtime_error("expected one space-separated token sequence per line");
        longest = std::max(longest, int(ids.size()));
    }
    if (requests.empty())
        throw std::runtime_error("missing prompts");
    constexpr int unit = attention_stage * attention_span;
    Runner runner(model, (longest + generate + unit - 1) / unit * unit, graphs, orin);
    for (const auto& ids : requests) {
        int pos = 0, next = 0;
        for (int id : ids)
            next = runner.step(id, pos++);
        std::printf("[%d", next);
        for (int j = 1; j < generate; ++j) {
            next = runner.step(next, pos++);
            std::printf(",%d", next);
        }
        std::puts("]");
        std::fflush(stdout);
    }
    return 0;
}

void bench(Runner& runner, const Teacher& teacher, int prompt, int generate) {
    if (prompt > int(teacher.tokens.size()))
        throw std::runtime_error("not enough tokens in the teacher file");
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    int next = 0;
    for (int pos = 0; pos < prompt; ++pos)
        next = runner.step(teacher.tokens[pos], pos);
    const double prompt_s = std::chrono::duration<double>(clock::now() - t0).count();
    std::vector<double> ms;
    std::vector<int> out;
    cudaEvent_t begin, end;
    CUDA(cudaEventCreate(&begin));
    CUDA(cudaEventCreate(&end));
    // Nsight Compute in graph mode can count an entire token in a single range.
    // Collect counters in a separate run, as profiling changes wall-clock timing.
    const bool counters = std::getenv("QAT_NCU_STEPS") != nullptr;
    CUDA(cudaEventRecord(begin, runner.cuda_stream()));
    const auto wall0 = clock::now();
    for (int i = 0; i < generate; ++i) {
        const bool profile = counters && (i == 0 || i == generate / 2 || i == generate - 1);
        if (profile)
            CUDA(cudaProfilerStart());
        const auto a = clock::now();
        next = runner.step(next, prompt + i);
        ms.push_back(std::chrono::duration<double, std::milli>(clock::now() - a).count());
        if (profile)
            CUDA(cudaProfilerStop());
        out.push_back(next);
    }
    CUDA(cudaEventRecord(end, runner.cuda_stream()));
    CUDA(cudaEventSynchronize(end));
    const double wall_ms = std::chrono::duration<double, std::milli>(clock::now() - wall0).count();
    float event_ms = 0;
    CUDA(cudaEventElapsedTime(&event_ms, begin, end));
    CUDA(cudaEventDestroy(begin));
    CUDA(cudaEventDestroy(end));
    const double total = std::accumulate(ms.begin(), ms.end(), 0.0);
    std::vector<double> sorted = ms;
    std::sort(sorted.begin(), sorted.end());
    std::printf("{\"prompt_tokens\": %d, \"prompt_seconds\": %.3f, \"generated\": %d, "
                "\"decode_mean_ms\": %.4f, \"decode_p50_ms\": %.4f, \"decode_tok_s\": %.2f, "
                "\"gpu_clock_ms_per_token\": %.4f, \"host_clock_ms_per_token\": %.4f, "
                "\"device_buffer_bytes\": %zu, \"decode_p99_ms\": %.4f, \"first_tokens\":[",
                prompt, prompt_s, generate, total / generate, sorted[generate / 2],
                1000.0 * generate / total, event_ms / generate, wall_ms / generate,
                runner.buffer_bytes(), sorted[size_t(.99 * (generate - 1) + .5)]);
    for (int i = 0; i < std::min(generate, 16); ++i)
        std::printf("%s%d", i ? ", " : "", out[i]);
    std::printf("]}\n");
    std::fflush(stdout);
}

int compare(Runner& runner, const Teacher& teacher, int chunks, const std::string& out_path) {
    if (teacher.vocab != runner.config().vocab)
        throw std::runtime_error("teacher vocabulary differs");
    chunks = chunks ? std::min(chunks, teacher.chunks) : teacher.chunks;
    std::ifstream in(teacher.path, std::ios::binary);
    const size_t row_bytes = teacher.row_values() * sizeof(uint16_t);
    uint16_t* host_row;
    CUDA(cudaMallocHost(&host_row, row_bytes));
    DeviceArena arena;
    auto* base = arena.alloc<uint16_t>(teacher.row_values());
    auto* result = arena.alloc<quant::TokenKl>(1);
    quant::TokenKl host_result{};
    std::vector<float> kld;
    double nll = 0, nll_base = 0;
    long same = 0;
    const int first = teacher.ctx / 2;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int* tok = teacher.tokens.data() + size_t(chunk) * teacher.ctx;
        for (int pos = 0; pos < teacher.ctx - 1; ++pos) {
            runner.step(tok[pos], pos);
            if (pos < first)
                continue;
            in.seekg(std::streamoff(teacher.row_offset(chunk, pos - first)));
            if (!in.read(reinterpret_cast<char*>(host_row), std::streamsize(row_bytes)))
                throw std::runtime_error("truncated teacher log-probabilities");
            CUDA(cudaMemcpyAsync(base, host_row, row_bytes, cudaMemcpyHostToDevice, runner.cuda_stream()));
            quant::compare_logits<<<1, 1024, 0, runner.cuda_stream()>>>(
                runner.device_logits(), base, teacher.vocab, tok[pos + 1], result);
            CUDA(cudaMemcpyAsync(&host_result, result, sizeof(host_result), cudaMemcpyDeviceToHost,
                                 runner.cuda_stream()));
            CUDA(cudaStreamSynchronize(runner.cuda_stream()));
            kld.push_back(host_result.kld);
            nll += host_result.nll;
            nll_base += host_result.nll_base;
            same += host_result.same_top;
        }
        double sum = std::accumulate(kld.end() - teacher.rows_per_chunk(), kld.end(), 0.0);
        std::fprintf(stderr, "chunk %d/%d mean KL %.6f\n", chunk + 1, chunks, sum / teacher.rows_per_chunk());
    }
    if (!out_path.empty()) {
        std::ofstream out(out_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(kld.data()), std::streamsize(kld.size() * 4));
    }
    const double n = double(kld.size());
    std::printf("{\"tokens\": %zu, \"mean_kld\": %.6f, \"p999_kld\": %.6f, \"top1_pct\": %.3f, "
                "\"ppl\": %.5f, \"ppl_base\": %.5f}\n",
                kld.size(), std::accumulate(kld.begin(), kld.end(), 0.0) / n, percentile(kld, 0.999),
                100.0 * same / n, std::exp(nll / n), std::exp(nll_base / n));
    CUDA(cudaFreeHost(host_row));
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4)
            throw std::invalid_argument("usage");
        const std::string model = argv[1], mode = argv[2], teacher_path = argv[3];
        int prompt = 2048, generate = 256, chunks = 0, ctx = 0, repeats = 1;
        bool graphs = true, force_orin = false;
        std::string out;
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            auto value = [&] {
                if (i + 1 >= argc)
                    throw std::invalid_argument(a + " needs a value");
                return std::string(argv[++i]);
            };
            if (a == "--prompt")
                prompt = std::stoi(value());
            else if (a == "--generate")
                generate = std::stoi(value());
            else if (a == "--repeats")
                repeats = std::stoi(value());
            else if (a == "--chunks")
                chunks = std::stoi(value());
            else if (a == "--out")
                out = value();
            else if (a == "--orin")
                force_orin = true;
            else if (a == "--eager")
                graphs = false;
            else
                throw std::invalid_argument("unknown option " + a);
        }
        if (generate <= 0 || prompt <= 0 || chunks < 0 || repeats <= 0)
            throw std::invalid_argument("invalid token or chunk count");
        if (mode == "--prompts")
            return prompts(model, teacher_path, generate, graphs, force_orin);
        Teacher teacher(teacher_path);
        if (mode == "--bench")
            ctx = prompt + generate;
        else if (mode == "--kl")
            ctx = teacher.ctx;
        else
            throw std::invalid_argument("usage");
        const int unit = attention_stage * attention_span;
        Runner runner(model, (ctx + unit - 1) / unit * unit, graphs, force_orin);
        if (mode == "--kl")
            return compare(runner, teacher, chunks, out);
        for (int i = 0; i < repeats; ++i)
            bench(runner, teacher, prompt, generate);
        return 0;
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\nusage: qwen35-decode MODEL.gguf --bench TEACHER.kld [--prompt N] "
                             "[--generate N] [--repeats N] [--eager] [--orin]\n"
                             "       qwen35-decode MODEL.gguf --prompts token-ids.txt [--generate N]\n"
                             "       qwen35-decode MODEL.gguf --kl TEACHER.kld [--chunks N] [--out FILE] [--orin]\n",
                     e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
