// Memory-mapped GGUF access and upload of the formats the runner reads.
#pragma once
#include "gguf.h"
#include "ggml.h"
#include "quant_kernels.cuh"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define CUDA(call)                                                                              \
    do {                                                                                        \
        cudaError_t err_ = (call);                                                              \
        if (err_ != cudaSuccess)                                                                \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err_));     \
    } while (0)

struct GgufTensor {
    ggml_type type;
    int64_t ne[GGML_MAX_DIMS];
    const uint8_t* data;
    size_t bytes;
};

class GgufFile {
    gguf_context* ctx = nullptr;
    void* map = MAP_FAILED;
    size_t size = 0;

public:
    std::map<std::string, GgufTensor> tensors;

    explicit GgufFile(const std::string& path) {
        ctx = gguf_init_from_file(path.c_str(), {true, nullptr});
        if (!ctx)
            throw std::runtime_error("invalid GGUF: " + path);
        const int fd = open(path.c_str(), O_RDONLY);
        struct stat st {};
        if (fd < 0 || fstat(fd, &st))
            throw std::runtime_error("cannot open " + path);
        size = size_t(st.st_size);
        map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (map == MAP_FAILED)
            throw std::runtime_error("cannot map " + path);
        const size_t start = gguf_get_data_offset(ctx);
        for (int64_t i = 0; i < gguf_get_n_tensors(ctx); ++i) {
            GgufTensor t{gguf_get_tensor_type(ctx, i), {}, nullptr, gguf_get_tensor_size(ctx, i)};
            std::memcpy(t.ne, gguf_get_tensor_ne(ctx, i), sizeof(t.ne));
            const size_t offset = start + gguf_get_tensor_offset(ctx, i);
            if (offset > size || t.bytes > size - offset)
                throw std::runtime_error("truncated GGUF");
            t.data = static_cast<const uint8_t*>(map) + offset;
            tensors.emplace(gguf_get_tensor_name(ctx, i), t);
        }
    }
    ~GgufFile() {
        if (map != MAP_FAILED)
            munmap(map, size);
        gguf_free(ctx);
    }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    // On shared-memory systems let Linux reclaim already copied GGUF pages during
    // loading. The read-only mapping stays valid, including pages shared by tensors.
    void discard_pages() const { madvise(map, size, MADV_DONTNEED); }

    const GgufTensor& at(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end())
            throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    int64_t key(const std::string& name) const {
        const int64_t id = gguf_find_key(ctx, name.c_str());
        if (id < 0)
            throw std::runtime_error("missing key " + name);
        return id;
    }
    uint32_t u32(const std::string& name) const { return gguf_get_val_u32(ctx, key(name)); }
    float f32(const std::string& name) const { return gguf_get_val_f32(ctx, key(name)); }
    std::string str(const std::string& name) const { return gguf_get_val_str(ctx, key(name)); }
    std::vector<bool> bools(const std::string& name) const {
        const int64_t id = key(name);
        const auto* data = static_cast<const int8_t*>(gguf_get_arr_data(ctx, id));
        std::vector<bool> out(gguf_get_arr_n(ctx, id));
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = data[i];
        return out;
    }
};

// Device allocations freed with the owner.
struct DeviceArena {
    std::vector<void*> blocks;
    size_t bytes = 0;
    template <class T>
    T* alloc(size_t n) {
        void* p = nullptr;
        CUDA(cudaMalloc(&p, n * sizeof(T)));
        blocks.push_back(p);
        bytes += n * sizeof(T);
        return static_cast<T*>(p);
    }
    template <class T>
    T* upload(const T* host, size_t n) {
        T* p = alloc<T>(n);
        CUDA(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    ~DeviceArena() {
        for (void* p : blocks)
            cudaFree(p);
    }
};

// A Q4_K matrix uploads as ggml stores it: ne[0] columns per row, ne[1] rows.
inline quant::Matrix upload_q4k(DeviceArena& arena, const GgufTensor& t) {
    if (t.type != GGML_TYPE_Q4_K || t.ne[0] % 256)
        throw std::runtime_error("expected a Q4_K matrix");
    quant::Matrix m;
    m.data = arena.upload(t.data, t.bytes);
    m.rows = int(t.ne[1]);
    m.cols = int(t.ne[0]);
    return m;
}

// Q8_0 matrices with equal columns, stacked by rows and split into codes and scales.
inline quant::Matrix upload_q8(DeviceArena& arena, const std::vector<const GgufTensor*>& parts) {
    struct Block {
        uint16_t d;
        int8_t q[32];
    };
    static_assert(sizeof(Block) == 34, "Q8_0 layout");
    const int cols = int(parts.at(0)->ne[0]);
    size_t rows = 0;
    for (const auto* t : parts) {
        if (t->type != GGML_TYPE_Q8_0 || t->ne[0] != cols || cols % 32)
            throw std::runtime_error("expected Q8_0 matrices with equal columns");
        rows += size_t(t->ne[1]);
    }
    std::vector<int8_t> codes(rows * cols);
    std::vector<uint16_t> scales(rows * cols / 32);
    size_t block = 0;
    for (const auto* t : parts) {
        const auto* src = reinterpret_cast<const Block*>(t->data);
        for (size_t i = 0; i < size_t(t->ne[1]) * cols / 32; ++i, ++block) {
            scales[block] = src[i].d;
            std::memcpy(&codes[block * 32], src[i].q, 32);
        }
    }
    quant::Matrix m;
    m.type = quant::Weight::q8;
    m.data = arena.upload(codes.data(), codes.size());
    m.scales = reinterpret_cast<const __half*>(arena.upload(scales.data(), scales.size()));
    m.rows = int(rows);
    m.cols = cols;
    return m;
}

template <quant::Weight W>
inline quant::Matrix upload_lowbit(DeviceArena& arena, const uint8_t* src, int rows, int cols) {
    const int blocks = rows * (cols / 256);
    auto* dst = arena.alloc<uint8_t>(size_t(blocks) * quant::device_block_bytes<W>());
    quant::repack<W><<<(8 * blocks + 255) / 256, 256>>>(src, dst, blocks);
    CUDA(cudaGetLastError());
    return {dst, nullptr, rows, cols, W};
}

// Concatenate input projections before repacking, so attention and GDN still use one GEMV.
inline quant::Matrix upload_matrix(DeviceArena& arena, const std::vector<const GgufTensor*>& parts) {
    const auto& first = *parts.at(0);
    int rows = 0;
    size_t bytes = 0;
    for (auto* t : parts) {
        if (t->type != first.type || t->ne[0] != first.ne[0] || t->ne[2] != 1 || t->ne[3] != 1)
            throw std::runtime_error("incompatible matrix types or shapes");
        rows += int(t->ne[1]);
        bytes += t->bytes;
    }
    if (first.type == GGML_TYPE_Q8_0)
        return upload_q8(arena, parts);
    if (first.type == GGML_TYPE_Q4_K && parts.size() == 1)
        return upload_q4k(arena, first);
    const int cols = int(first.ne[0]);
    if (cols % 256)
        throw std::runtime_error("expected a 256-aligned matrix");
    DeviceArena tmp;
    auto* src = tmp.alloc<uint8_t>(bytes);
    size_t offset = 0;
    for (auto* t : parts) {
        CUDA(cudaMemcpy(src + offset, t->data, t->bytes, cudaMemcpyHostToDevice));
        offset += t->bytes;
    }
    quant::Matrix matrix;
    switch (first.type) {
        case GGML_TYPE_Q3_K: matrix = upload_lowbit<quant::Weight::q3k>(arena, src, rows, cols); break;
        case GGML_TYPE_Q2_K: matrix = upload_lowbit<quant::Weight::q2k>(arena, src, rows, cols); break;
        case GGML_TYPE_TQ1_0: matrix = upload_lowbit<quant::Weight::tq1>(arena, src, rows, cols); break;
        default: throw std::runtime_error("unsupported matrix type");
    }
    CUDA(cudaDeviceSynchronize());
    return matrix;
}

inline std::vector<float> f32_vector(const GgufTensor& t) {
    if (t.type != GGML_TYPE_F32)
        throw std::runtime_error("expected an F32 tensor");
    std::vector<float> v(t.bytes / 4);
    std::memcpy(v.data(), t.data, t.bytes);
    return v;
}
