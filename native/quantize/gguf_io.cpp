#include "quantize.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace qat {
namespace {

using Context = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
constexpr int chunk = 32768;

Context metadata(const std::string & path) {
    Context ctx(gguf_init_from_file(path.c_str(), {true, nullptr}), gguf_free);
    if (!ctx) throw std::runtime_error("invalid GGUF: " + path);
    return ctx;
}

int split_key(gguf_context * ctx, const char * key, int fallback) {
    const auto id = gguf_find_key(ctx, key);
    if (id < 0) return fallback;
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_UINT16) throw std::runtime_error(key);
    return gguf_get_val_u16(ctx, id);
}

struct Tensor {
    std::string path;
    size_t offset;
    ggml_type type;
    std::array<int64_t, GGML_MAX_DIMS> shape;
};

size_t offset(gguf_context * ctx, int64_t i, size_t filesize) {
    const size_t start = gguf_get_data_offset(ctx);
    const size_t relative = gguf_get_tensor_offset(ctx, i);
    if (start > filesize || relative > filesize - start ||
        gguf_get_tensor_size(ctx, i) > filesize - start - relative) {
        throw std::runtime_error("truncated GGUF");
    }
    return start + relative;
}

std::map<std::string, Tensor> index_source(const std::string & first) {
    std::map<std::string, Tensor> tensors;
    auto suffix = [](int shard, int count) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "-%05d-of-%05d.gguf", shard + 1, count);
        return std::string(buf);
    };
    std::string prefix;
    int count = 1;
    for (int shard = 0; shard < count; ++shard) {
        const auto path = shard == 0 ? first : prefix + suffix(shard, count);
        auto file = metadata(path);
        auto * ctx = file.get();
        const int parts = split_key(ctx, "split.count", 1);
        if (shard == 0 && parts > 1) {
            const auto tail = suffix(0, parts);
            if (path.size() < tail.size() || path.substr(path.size() - tail.size()) != tail)
                throw std::runtime_error("expected first GGUF shard " + tail);
            prefix = first.substr(0, first.size() - tail.size());
            count = parts;
        }
        if (count != parts || split_key(ctx, "split.no", 0) != shard)
            throw std::runtime_error("incorrect shard number: " + path);
        const size_t size = std::filesystem::file_size(path);
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
            Tensor t{path, offset(ctx, i, size), gguf_get_tensor_type(ctx, i), {}};
            std::copy_n(gguf_get_tensor_ne(ctx, i), GGML_MAX_DIMS, t.shape.begin());
            if (t.type != GGML_TYPE_F32 && t.type != GGML_TYPE_F16 && t.type != GGML_TYPE_BF16)
                throw std::runtime_error("expected unquantized source weights");
            if (!tensors.emplace(gguf_get_tensor_name(ctx, i), t).second)
                throw std::runtime_error("duplicate source tensor");
        }
    }
    return tensors;
}

// Publish only complete files. link() fails if the destination already exists.
struct Output {
    std::string tmp;
    FILE * file;
    explicit Output(const std::string & path) : tmp(path + ".tmp.XXXXXX") {
        if (std::filesystem::exists(path)) throw std::runtime_error("output exists: " + path);
        const int fd = mkstemp(tmp.data());
        if (fd < 0) throw std::runtime_error("cannot create output temporary file");
        file = fdopen(fd, "wb");
        if (!file) {
            close(fd);
            unlink(tmp.c_str());
            throw std::runtime_error("cannot open output stream");
        }
    }
    ~Output() {
        if (file) fclose(file);
        unlink(tmp.c_str());
    }
    void write(const void * src, size_t n) {
        if (fwrite(src, 1, n, file) != n) throw std::runtime_error("output write failed");
    }
    void finish(const std::string & path) {
        int rc = fclose(file);
        file = nullptr;
        if (rc || link(tmp.c_str(), path.c_str())) throw std::runtime_error("cannot publish " + path);
    }
};

template<class T>
void read(std::ifstream & in, T * data, size_t n) {
    if (!in.read(reinterpret_cast<char *>(data), n * sizeof(T)))
        throw std::runtime_error("incomplete tensor read");
}

void read_weights(std::ifstream & in, ggml_type type, float * dst, int n) {
    if (type == GGML_TYPE_F32) {
        read(in, dst, n);
    } else if (type == GGML_TYPE_BF16) {
        std::vector<ggml_bf16_t> raw(n);
        read(in, raw.data(), n);
        ggml_bf16_to_fp32_row(raw.data(), dst, n);
    } else {
        std::vector<ggml_fp16_t> raw(n);
        read(in, raw.data(), n);
        ggml_fp16_to_fp32_row(raw.data(), dst, n);
    }
}

} // namespace

Stats convert(const std::string & source, const std::string & baseline,
              const std::string & output, const Options & opts) {
    const auto tensors = index_source(source);
    auto file = metadata(baseline);
    auto * ctx = file.get();
    if (split_key(ctx, "split.count", 1) != 1 ||
        size_t(gguf_get_n_tensors(ctx)) != tensors.size())
        throw std::runtime_error("expected matching single-file R2");
    std::ifstream r2(baseline, std::ios::binary);
    const auto size = std::filesystem::file_size(baseline);
    Output out(output);
    std::vector<float> weights(chunk * width);
    std::vector<Block> blocks(chunk);
    std::vector<char> buf(1 << 20);
    size_t cursor = 0;
    auto copy_to = [&](size_t end) {
        if (end < cursor) throw std::runtime_error("invalid tensor order");
        while (cursor < end) {
            const size_t n = std::min(buf.size(), end - cursor);
            read(r2, buf.data(), n);
            out.write(buf.data(), n);
            cursor += n;
        }
    };
    Stats stats;
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
        const std::string name = gguf_get_tensor_name(ctx, i);
        const auto it = tensors.find(name);
        if (it == tensors.end() ||
            !std::equal(it->second.shape.begin(), it->second.shape.end(), gguf_get_tensor_ne(ctx, i)))
            throw std::runtime_error("source tensor mismatch: " + name);
        const Tensor & src = it->second;
        const size_t start = offset(ctx, i, size);
        if (gguf_get_tensor_type(ctx, i) != GGML_TYPE_Q8_0) continue;
        copy_to(start); // R2 metadata, untouched tensors and padding
        const size_t bytes = gguf_get_tensor_size(ctx, i);
        if (src.shape[0] % width || bytes % sizeof(Block)) throw std::runtime_error(name);
        std::ifstream in(src.path, std::ios::binary);
        in.seekg(src.offset);
        for (size_t left = bytes / sizeof(Block); left > 0;) {
            const int n = int(std::min<size_t>(left, chunk));
            read_weights(in, src.type, weights.data(), n * width);
            read(r2, blocks.data(), n);
            try {
                quantize(weights.data(), blocks.data(), n, opts, stats);
            } catch (const std::exception & e) {
                throw std::runtime_error(name + ": " + e.what());
            }
            out.write(blocks.data(), n * sizeof(Block));
            cursor += n * sizeof(Block);
            left -= n;
        }
    }
    if (!stats.blocks) throw std::runtime_error("no Q8_0 tensors");
    copy_to(size);
    out.finish(output);
    return stats;
}

} // namespace qat
