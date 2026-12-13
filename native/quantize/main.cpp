#include "quantize.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char ** argv) {
    if (argc != 7) {
        std::cerr << "usage: qat-quantize R0.gguf R2.gguf OUT.gguf reference|fp16|mse STEPS THREADS\n";
        return 2;
    }
    try {
        const std::string method = argv[4];
        qat::Options opts{qat::Mode::reference, std::stoi(argv[5]), std::stoi(argv[6])};
        if (method == "fp16") opts.mode = qat::Mode::fp16;
        else if (method == "mse") opts.mode = qat::Mode::mse;
        else if (method != "reference") throw std::invalid_argument("unknown method");
        if (opts.steps != 16 && opts.steps != 64 && opts.steps != 256)
            throw std::invalid_argument("steps must be 16, 64 or 256");
        if (opts.threads < 1 || opts.threads > 1024) throw std::invalid_argument("invalid thread count");

        using clock = std::chrono::steady_clock;
        const auto start = clock::now();
        const auto s = qat::convert(argv[1], argv[2], argv[3], opts);
        const double seconds = std::chrono::duration<double>(clock::now() - start).count();
        const auto n = s.blocks * qat::width;
        std::cout << std::setprecision(16)
                  << "{\"method\":\"" << method << "\",\"grid_steps\":"
                  << (opts.mode == qat::Mode::mse ? opts.steps : 0)
                  << ",\"seconds\":" << seconds << ",\"blocks\":" << s.blocks
                  << ",\"improved_blocks\":" << s.improved << ",\"changed_scales\":" << s.scales
                  << ",\"changed_codes\":" << s.codes << ",\"baseline_mse\":" << s.baseline_sse / n
                  << ",\"candidate_mse\":" << s.candidate_sse / n << "}\n";
    } catch (const std::exception & e) {
        std::cerr << "qat-quantize: " << e.what() << '\n';
        return 1;
    }
}
