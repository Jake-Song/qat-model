// LD_PRELOAD library that records every CUDA kernel with CUPTI, for GPUs or systems where Nsight
// cannot (WSL2 here). QAT_KERNELS=path writes TSV rows: start_ns end_ns graph_id grid block name.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>

static FILE* kernel_log;

static void CUPTIAPI requested(uint8_t** buffer, size_t* size, size_t* max_records) {
    *size = 8 << 20;
    *buffer = static_cast<uint8_t*>(aligned_alloc(8, *size));
    *max_records = 0;
}

static void CUPTIAPI completed(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    CUpti_Activity* record = nullptr;
    while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
            continue;
        auto* k = reinterpret_cast<CUpti_ActivityKernel8*>(record);
        std::fprintf(kernel_log, "%llu\t%llu\t%u\t%d\t%d\t%s\n", (unsigned long long)k->start,
                     (unsigned long long)k->end, k->graphId, k->gridX * k->gridY * k->gridZ,
                     k->blockX * k->blockY * k->blockZ, k->name);
    }
    std::free(buffer);
}

__attribute__((constructor)) static void start() {
    const char* path = std::getenv("QAT_KERNELS");
    if (!path || !(kernel_log = std::fopen(path, "w")))
        return;
    cuptiActivityRegisterCallbacks(requested, completed);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}

__attribute__((destructor)) static void stop() {
    if (!kernel_log)
        return;
    cuptiActivityFlushAll(1);
    std::fclose(kernel_log);
}
