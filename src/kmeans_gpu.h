// GPU K-Means color quantization (CUDA). Implemented in kmeans_gpu.cu;
// gpu_stub.cpp provides a fallback so the CPU path builds without CUDA.
#pragma once

#include <string>

#include "common.h"

// Each variant adds one optimization on top of the previous one.
enum class GpuVariant {
    Naive,   // v0: centroids in global memory, one global atomicAdd per pixel per channel
    Const,   // v1: centroids in __constant__ memory (broadcast to the warp)
    Shared,  // v2: v1 + per-block partial sums in shared memory, one global atomic per cluster per block
    SoA,     // v3: v2 + planar (SoA) pixel layout so every load is fully coalesced
};

const char* gpu_variant_name(GpuVariant v);   // "naive", "const", "shared", "soa"
bool gpu_variant_from_name(const std::string& s, GpuVariant& v);

// Fills `info` with a description of device 0. Returns false if no CUDA GPU.
bool gpu_available(std::string& info);

// Creates the CUDA context so it is not counted in the first timed run.
void gpu_warmup();

KMeansResult kmeans_gpu(const Image& img, int k, int iters, GpuVariant variant, int block_size);
