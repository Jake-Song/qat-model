// Replay fixed tokens with one sequence per decode row and NVTX-marked phases.
#include "llama.h"
#include "ggml-backend.h"
#include <cuda_profiler_api.h>
#include <nvtx3/nvToolsExt.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::cerr << "usage: qat-profile MODEL CORPUS\n";
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_batch = cp.n_ubatch = 2048;
    cp.n_ctx = 8192;
    cp.kv_unified = true;
    cp.n_seq_max = 128;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::ifstream f(argv[2]);
    std::string text((std::istreambuf_iterator<char>(f)), {});
    std::vector<llama_token> tokens(text.size() + 8);
    int count = llama_tokenize(llama_model_get_vocab(model), text.data(), text.size(),
                               tokens.data(), tokens.size(), true, false);
    if (count < 4096) return 1;
    auto b = llama_batch_init(2048, 0, 1);
    auto add = [&](int seq, int pos, int index, bool output) {
        const int i = b.n_tokens++;
        b.token[i] = tokens.at(index);
        b.pos[i] = pos;
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = seq;
        b.logits[i] = output;
    };
    auto submit = [&](const std::string & label) {
        if (!label.empty()) nvtxRangePushA(label.c_str());
        if (llama_decode(ctx, b)) throw std::runtime_error("decode failed " + label);
        llama_synchronize(ctx);
        if (!label.empty()) nvtxRangePop();
        b.n_tokens = 0;
    };
    auto reset = [&](int n) {
        llama_memory_clear(llama_get_memory(ctx), false);
        for (int s = 0; s < n; ++s)
            for (int i = 0; i < 16; ++i) add(s, i, 32*s+i, i == 15);
        if (n) submit("");
    };
    b.n_tokens = 0;
    reset(1);
    if (cudaProfilerStart() != cudaSuccess) return 1;
    for (int n : {1, 2, 4, 7, 8, 9, 12, 16, 32, 64, 128}) {
        reset(n);
        for (int i = 0; i < 7; ++i) {
            for (int s = 0; s < n; ++s) add(s, 16+i, 32*s+16+i, true);
            submit(i < 4 ? "" : "decode_" + std::to_string(n));
        }
    }
    for (int n : {0, 40}) {
        for (int i = -2; i < 3; ++i) {
            reset(n);
            for (int s = 0; s < n; ++s) add(s, 16, 32*s+16, true);
            for (int j = 0; j < 2048-n; ++j) add(n, j, j, j == 2047-n);
            submit(i < 0 ? "" : (n ? "mixed_40_2008" : "prefill_2048"));
        }
    }
    if (cudaProfilerStop() != cudaSuccess) return 1;
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
