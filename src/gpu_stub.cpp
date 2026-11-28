// Fallback used by `make cpu-only` on machines without CUDA (e.g. macOS):
// every GPU call reports "no CUDA device" so the CPU baseline still runs.
#include "kmeans_gpu.h"

const char* gpu_variant_name(GpuVariant v) {
    switch (v) {
        case GpuVariant::Naive: return "naive";
        case GpuVariant::Const: return "const";
        case GpuVariant::Shared: return "shared";
        case GpuVariant::SoA: return "soa";
    }
    return "?";
}

bool gpu_variant_from_name(const std::string& s, GpuVariant& v) {
    if (s == "naive") v = GpuVariant::Naive;
    else if (s == "const") v = GpuVariant::Const;
    else if (s == "shared") v = GpuVariant::Shared;
    else if (s == "soa") v = GpuVariant::SoA;
    else return false;
    return true;
}

bool gpu_available(std::string& info) {
    info = "built without CUDA (cpu-only build)";
    return false;
}

void gpu_warmup() {}

KMeansResult kmeans_gpu(const Image&, int, int, GpuVariant, int) {
    KMeansResult r;
    r.ok = false;
    r.error = "built without CUDA";
    return r;
}
