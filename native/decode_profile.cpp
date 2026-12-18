// Batch-1 decode profile: prefill a prompt, then decode one token at a time under NVTX ranges.
// Tokens come from the corpus (teacher forcing) so every run does identical work; the
// argmax over the logits stays in the loop because a server samples on the CPU each step.
#include "llama.h"
#include "ggml-backend.h"
#include <cuda_profiler_api.h>
#include <cupti.h>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// With QAT_KERNELS=path, CUPTI records every kernel of the measured tokens as TSV:
// start_ns end_ns graph_id grid block name. Works where Nsight cannot read counters.
static FILE * kernel_log;

static void CUPTIAPI buffer_requested(uint8_t ** buffer, size_t * size, size_t * max_records) {
    *size = 8 << 20;
    *buffer = static_cast<uint8_t *>(aligned_alloc(8, *size));
    *max_records = 0;
}

static void CUPTIAPI buffer_completed(CUcontext, uint32_t, uint8_t * buffer, size_t, size_t valid) {
    CUpti_Activity * record = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        auto * k = reinterpret_cast<CUpti_ActivityKernel8 *>(record);
        std::fprintf(kernel_log, "%llu\t%llu\t%u\t%d\t%d\t%s\n", (unsigned long long) k->start,
                     (unsigned long long) k->end, k->graphId, k->gridX * k->gridY * k->gridZ,
                     k->blockX * k->blockY * k->blockZ, k->name);
    }
    std::free(buffer);
}

static void mark(const char * label) {
    // A zero-length marker kernel is not available here, so log CUPTI's clock instead.
    uint64_t t = 0;
    cuptiGetTimestamp(&t);
    if (kernel_log) std::fprintf(kernel_log, "%llu\t0\t0\t0\t0\t%s\n", (unsigned long long) t, label);
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "usage: qat-decode-profile MODEL CORPUS [PROMPT=2048] [GENERATE=256]\n";
        return 2;
    }
    const int prompt = argc > 3 ? std::stoi(argv[3]) : 2048;
    const int generate = argc > 4 ? std::stoi(argv[4]) : 256;
    const int warmup = 8;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 2048;
    cp.n_ubatch = 512;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::ifstream f(argv[2]);
    std::string text((std::istreambuf_iterator<char>(f)), {});
    std::vector<llama_token> tokens(text.size() + 8);
    const int count = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(),
                                     false, false);
    if (count < prompt + warmup + generate) return 1;

    auto b = llama_batch_init(prompt, 0, 1);
    auto add = [&](int pos, bool output) {
        const int i = b.n_tokens++;
        b.token[i] = tokens[pos];
        b.pos[i] = pos;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = output;
    };
    int argmax = 0;
    auto step = [&](int pos) {
        b.n_tokens = 0;
        add(pos, true);
        if (llama_decode(ctx, b)) return false;
        const float * logits = llama_get_logits_ith(ctx, -1);
        argmax = int(std::max_element(logits, logits + n_vocab) - logits);
        return true;
    };

    b.n_tokens = 0;
    for (int i = 0; i < prompt; ++i) add(i, i == prompt - 1);
    if (llama_decode(ctx, b)) return 1;
    llama_synchronize(ctx);
    for (int i = 0; i < warmup; ++i)
        if (!step(prompt + i)) return 1;

    std::vector<double> ms;
    if (const char * path = std::getenv("QAT_KERNELS")) {
        kernel_log = std::fopen(path, "w");
        if (!kernel_log || cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed) != CUPTI_SUCCESS ||
            cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) != CUPTI_SUCCESS) return 1;
    }
    if (cudaProfilerStart() != cudaSuccess) return 1;
    for (int i = 0; i < generate; ++i) {
        mark("@token");
        nvtxRangePushA("token");
        const auto t0 = std::chrono::steady_clock::now();
        if (!step(prompt + warmup + i)) return 1;
        ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        nvtxRangePop();
    }
    mark("@end");
    if (cudaProfilerStop() != cudaSuccess) return 1;
    if (kernel_log) {
        cuptiActivityFlushAll(1);
        std::fclose(kernel_log);
    }

    std::sort(ms.begin(), ms.end());
    double sum = 0;
    for (double x : ms) sum += x;
    std::printf("{\"tokens\": %d, \"mean_ms\": %.4f, \"p50_ms\": %.4f, \"tok_s\": %.2f, \"last_argmax\": %d}\n",
                generate, sum / generate, ms[generate / 2], 1000.0 * generate / sum, argmax);
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
