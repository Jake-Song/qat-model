// Memory-only proxies for one Qwen3.5-4B Q4_K_M step. No matrix arithmetic.
// nvcc -O3 -std=c++17 -arch=sm_89 decode_bandwidth.cu -o decode-bandwidth
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(call) do { cudaError_t status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); std::exit(1); \
} } while (0)

constexpr int threads = 256;
constexpr size_t q4(size_t n) { return n / 256 * 144; }
constexpr size_t q8(size_t n) { return n / 32 * 34; }
constexpr size_t state_bytes = 32 * 128 * 128 * sizeof(float);
constexpr size_t kv_row = 2 * 4 * 256 * 2;
constexpr size_t weights = q8((24ULL * 12352 + 8 * 10240 + 32 * 4096) * 2560)
                         + q4((96ULL * 9216 + 248320) * 2560);

__global__ void init(uint4* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        unsigned v = unsigned(i) * 2654435761u;
        p[i] = make_uint4(v, v ^ 0x96a2c0de, v * 73299u, ~v);
    }
}

// Force every 16-byte load to contribute to a visible result. One word per warp
// is written to the same small scratch buffer after each scan.
__global__ void scan(const uint4* __restrict__ p, int n, unsigned* __restrict__ out) {
    uint4 a = {};
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += 4 * stride) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int k = i + j * stride;
            if (k < n) {
                uint4 b = p[k];
                a.x += b.x;
                a.y += b.y;
                a.z += b.z;
                a.w += b.w;
            }
        }
    }
    unsigned v = a.x ^ a.y ^ a.z ^ a.w;
    for (int s = 16; s; s /= 2) v += __shfl_down_sync(0xffffffff, v, s);
    if (threadIdx.x % 32 == 0) out[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = v;
}

__global__ void update(uint4* p, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        uint4 v = p[i];
        p[i] = make_uint4(v.x + 1, v.y + 3, v.z + 5, v.w + 7);
    }
}

int main(int argc, char** argv) {
    const int past = argc == 2 ? std::atoi(argv[1]) : 2176;
    if (past <= 0 || past > 65536) return 2;
    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    const int grid = prop.multiProcessorCount * 6;
    std::printf("%s SMs=%d L2_bytes=%d past=%d\n", prop.name, prop.multiProcessorCount,
                prop.l2CacheSize, past);
    const size_t bytes = weights + 24 * state_bytes + 8 * kv_row * (past + 1);
    uint4* data;
    unsigned* out;
    CHECK(cudaMalloc(&data, bytes));
    CHECK(cudaMalloc(&out, grid * threads / 32 * sizeof(unsigned)));
    init<<<grid, threads>>>(data, int(bytes / 16));
    CHECK(cudaDeviceSynchronize());
    cudaStream_t s;
    cudaEvent_t start, stop;
    CHECK(cudaStreamCreate(&s));
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    for (int mode = 0; mode < 3; ++mode) {
        size_t pos = 0, traffic = 0;
        int launches = 0;
        auto touch = [&](size_t count, bool write = false) {
            if (count % 16 || pos + count > bytes) std::abort();
            int n = int(count / 16);
            if (write)
                update<<<std::min(grid, (n + threads - 1) / threads), threads, 0, s>>>(data + pos / 16, n);
            else
                scan<<<grid, threads, 0, s>>>(data + pos / 16, n, out);
            pos += count;
            traffic += count * (write ? 2 : 1);
            ++launches;
        };
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        if (!mode) {
            touch(weights);
        } else {
            for (int i = 0; i < 32; ++i) {
                bool attention = i % 4 == 3;
                touch(q8((attention ? 10240 : 12352) * 2560));
                if (mode == 2) {
                    if (attention) {
                        // Count one new row as a read-sized transfer in this bandwidth proxy.
                        touch(kv_row * (past + 1));
                    } else {
                        touch(state_bytes, true);
                    }
                }
                touch(q8(4096 * 2560));
                touch(q4(2 * 9216 * 2560));
                touch(q4(9216 * 2560));
            }
            touch(q4(248320 * 2560));
        }
        CHECK(cudaStreamEndCapture(s, &graph));
        if (pos != (mode == 2 ? bytes : weights)) std::abort();
        CHECK(cudaGraphInstantiate(&exec, graph, 0));
        for (int j = 0; j < 30; ++j) CHECK(cudaGraphLaunch(exec, s));
        std::vector<float> times;
        for (int j = 0; j < 15; ++j) {
            CHECK(cudaEventRecord(start, s));
            for (int k = 0; k < 10; ++k) CHECK(cudaGraphLaunch(exec, s));
            CHECK(cudaEventRecord(stop, s));
            CHECK(cudaEventSynchronize(stop));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, start, stop));
            times.push_back(ms / 10);
        }
        std::sort(times.begin(), times.end());
        const char* names[] = {"one_read", "weight_groups", "weights_state_kv"};
        std::printf("%s launches=%d bytes=%zu min_ms=%.5f median_ms=%.5f max_ms=%.5f GB/s=%.3f steps/s=%.3f\n",
                    names[mode], launches, traffic, times.front(), times[7], times.back(),
                    traffic / (times[7] * 1e6), 1000. / times[7]);
        CHECK(cudaGraphExecDestroy(exec));
        CHECK(cudaGraphDestroy(graph));
    }
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
    CHECK(cudaStreamDestroy(s));
    CHECK(cudaFree(data));
    CHECK(cudaFree(out));
}
