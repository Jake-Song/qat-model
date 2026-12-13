// Separate, untimed forward pass. Read the exact token IDs from llama-perplexity.
#include "llama.h"
#include "ggml-backend.h"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct capture {
    std::string dir;
    int n;
    bool ok = true;
};

static bool collect(ggml_tensor * t, bool ask, void * user) {
    auto & state = *static_cast<capture *>(user);
    const std::string name(t->name);
    const bool hidden = name.rfind("l_out-", 0) == 0;
    const bool router = name.rfind("ffn_moe_topk-", 0) == 0;
    if (ask) return hidden || router;

    // The selected top-k IDs can be a strided view of the full argsort.
    if (t->type != (hidden ? GGML_TYPE_F32 : GGML_TYPE_I32) ||
        t->nb[0] != 4 || t->ne[1] != state.n || t->ne[2] != 1 || t->ne[3] != 1) {
        std::cerr << "Unexpected activation layout: " << name << '\n';
        state.ok = false;
        return false;
    }
    std::vector<char> buffer(ggml_nbytes(t));
    ggml_backend_tensor_get(t, buffer.data(), 0, buffer.size());
    std::ofstream file(state.dir + "/" + name + ".bin", std::ios::binary);
    for (int i = 0; i < state.n; ++i) {
        file.write(buffer.data() + i*t->nb[1], t->ne[0]*4);
    }
    file.close();
    state.ok = state.ok && file.good();
    return state.ok;
}

int main(int argc, char ** argv) {
    if (argc != 7) {
        std::cerr << "usage: probe MODEL KLD OUT N_TOKENS GPU_LAYERS THREADS\n";
        return 2;
    }
    capture state{argv[3], std::stoi(argv[4])};
    std::ifstream file(argv[2], std::ios::binary);
    char magic[8];
    int32_t header[3];
    file.read(magic, 8);
    file.read(reinterpret_cast<char *>(header), sizeof(header));
    if (!file || std::string(magic, 8) != "_logits_" || state.n < 1 || state.n > header[0]) return 2;
    std::vector<llama_token> tokens(state.n);
    file.read(reinterpret_cast<char *>(tokens.data()), state.n*sizeof(llama_token));
    if (!file) return 2;

    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = std::stoi(argv[5]);
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != header[1]) return 1;

    auto cp = llama_context_default_params();
    cp.n_batch = cp.n_ubatch = cp.n_ctx = state.n;
    cp.n_threads = cp.n_threads_batch = std::stoi(argv[6]);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = collect;
    cp.cb_eval_user_data = &state;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto batch = llama_batch_get_one(tokens.data(), state.n);
    std::vector<int8_t> all(state.n, 1);
    batch.logits = all.data(); // keep every token in the final layer too
    const int result = llama_decode(ctx, batch);
    llama_synchronize(ctx);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return result == 0 && state.ok ? 0 : 1;
}
