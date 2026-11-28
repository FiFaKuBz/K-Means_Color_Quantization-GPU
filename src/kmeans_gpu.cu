// CUDA K-Means color quantization.
//
// Only the assignment step runs on the GPU (it is ~all of the work). The image
// is uploaded once and stays on the device for every iteration; per iteration
// only the K centroids go host->device and the K sums/counts come back.
//
// Work division: one thread per pixel, `block_size` threads per block (default
// 256), 1D grid of ceil(N / block_size) blocks.
//
// Variants (each adds one optimization):
//   v0 naive  : centroids read from global memory; every thread does 4 global
//               atomicAdds (r, g, b, count) -> heavy contention on K addresses.
//   v1 const  : centroids in __constant__ memory. All threads of a warp read the
//               same centroid at the same time, which the constant cache
//               broadcasts in one transaction.
//   v2 shared : v1 + each block accumulates its sums in shared memory, then
//               issues one global atomic per cluster -> global atomics drop
//               from 4*N to about 4*K*(N/block_size).
//   v3 soa    : v2 + the image is de-interleaved once on the GPU into three
//               planes (RRR.. GGG.. BBB..) so neighboring threads read
//               neighboring bytes (fully coalesced loads).
#include "kmeans_gpu.h"

#include <cuda_runtime.h>

#include <chrono>
#include <climits>
#include <stdexcept>
#include <string>

static_assert(sizeof(unsigned long long) == sizeof(uint64_t), "64-bit sums expected");

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t e_ = (call);                                                          \
        if (e_ != cudaSuccess)                                                            \
            throw std::runtime_error(std::string(#call) + " failed: " + cudaGetErrorString(e_)); \
    } while (0)

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// Centroids for v1..v3 (K * 3 floats).
__constant__ float c_centroids[MAX_K * 3];

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
// Same arithmetic order as nearest_centroid_host(); __fmul_rn/__fadd_rn stop
// the compiler from fusing into FMA so the rounding matches the CPU exactly.
template <bool USE_CONST>
__device__ __forceinline__ int nearest_centroid_dev(float r, float g, float b,
                                                    const float* __restrict__ gc, int k) {
    int best = 0;
    float best_d = 3.4e38f;
    for (int j = 0; j < k; ++j) {
        float cr = USE_CONST ? c_centroids[3 * j + 0] : gc[3 * j + 0];
        float cg = USE_CONST ? c_centroids[3 * j + 1] : gc[3 * j + 1];
        float cb = USE_CONST ? c_centroids[3 * j + 2] : gc[3 * j + 2];
        float dr = r - cr, dg = g - cg, db = b - cb;
        float d = __fadd_rn(__fadd_rn(__fmul_rn(dr, dr), __fmul_rn(dg, dg)), __fmul_rn(db, db));
        if (d < best_d) { best_d = d; best = j; }
    }
    return best;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
// v0 (USE_CONST=false) and v1 (USE_CONST=true): global atomics per pixel.
template <bool USE_CONST>
__global__ void assign_global_atomics(const uint8_t* __restrict__ rgb, int n,
                                      const float* __restrict__ centroids, int k,
                                      uint8_t* __restrict__ labels,
                                      unsigned long long* __restrict__ sums,
                                      unsigned int* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int r = rgb[3 * (size_t)i + 0];
    unsigned int g = rgb[3 * (size_t)i + 1];
    unsigned int b = rgb[3 * (size_t)i + 2];
    int j = nearest_centroid_dev<USE_CONST>((float)r, (float)g, (float)b, centroids, k);
    labels[i] = (uint8_t)j;
    atomicAdd(&sums[3 * j + 0], (unsigned long long)r);
    atomicAdd(&sums[3 * j + 1], (unsigned long long)g);
    atomicAdd(&sums[3 * j + 2], (unsigned long long)b);
    atomicAdd(&counts[j], 1u);
}

// v2 (SOA=false, interleaved input) and v3 (SOA=true, planar input):
// per-block partial sums in shared memory, then one global atomic per cluster.
// A block covers at most 1024 pixels * 255 < 2^32, so 32-bit shared sums are exact.
template <bool SOA>
__global__ void assign_shared_atomics(const uint8_t* __restrict__ pix, int n, int k,
                                      uint8_t* __restrict__ labels,
                                      unsigned long long* __restrict__ sums,
                                      unsigned int* __restrict__ counts) {
    extern __shared__ unsigned int s_mem[];
    unsigned int* s_sum = s_mem;          // 3*k
    unsigned int* s_cnt = s_mem + 3 * k;  // k
    for (int t = threadIdx.x; t < 4 * k; t += blockDim.x) s_mem[t] = 0;
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned int r, g, b;
        if (SOA) {
            r = pix[i];
            g = pix[(size_t)n + i];
            b = pix[2 * (size_t)n + i];
        } else {
            r = pix[3 * (size_t)i + 0];
            g = pix[3 * (size_t)i + 1];
            b = pix[3 * (size_t)i + 2];
        }
        int j = nearest_centroid_dev<true>((float)r, (float)g, (float)b, nullptr, k);
        labels[i] = (uint8_t)j;
        atomicAdd(&s_sum[3 * j + 0], r);
        atomicAdd(&s_sum[3 * j + 1], g);
        atomicAdd(&s_sum[3 * j + 2], b);
        atomicAdd(&s_cnt[j], 1u);
    }
    __syncthreads();

    for (int t = threadIdx.x; t < k; t += blockDim.x) {
        unsigned int cnt = s_cnt[t];
        if (cnt == 0) continue;  // skip clusters this block never touched
        atomicAdd(&counts[t], cnt);
        atomicAdd(&sums[3 * t + 0], (unsigned long long)s_sum[3 * t + 0]);
        atomicAdd(&sums[3 * t + 1], (unsigned long long)s_sum[3 * t + 1]);
        atomicAdd(&sums[3 * t + 2], (unsigned long long)s_sum[3 * t + 2]);
    }
}

// One-time layout change for v3: RGBRGB... -> RRR...GGG...BBB...
__global__ void deinterleave_rgb(const uint8_t* __restrict__ rgb, uint8_t* __restrict__ planes, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    planes[i] = rgb[3 * (size_t)i + 0];
    planes[(size_t)n + i] = rgb[3 * (size_t)i + 1];
    planes[2 * (size_t)n + i] = rgb[3 * (size_t)i + 2];
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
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
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        cudaGetLastError();  // clear the sticky error
        info = "no CUDA device found";
        return false;
    }
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, 0);
    int rt = 0, drv = 0;
    cudaRuntimeGetVersion(&rt);
    cudaDriverGetVersion(&drv);
    char buf[512];
    snprintf(buf, sizeof(buf),
             "%s | compute capability %d.%d | %d SMs | %.1f GB global mem | %zu KB shared/block | "
             "CUDA runtime %d.%d, driver %d.%d",
             p.name, p.major, p.minor, p.multiProcessorCount, p.totalGlobalMem / 1073741824.0,
             p.sharedMemPerBlock / 1024, rt / 1000, (rt % 1000) / 10, drv / 1000, (drv % 1000) / 10);
    info = buf;
    return true;
}

void gpu_warmup() {
    auto t0 = Clock::now();
    CUDA_CHECK(cudaFree(0));  // forces CUDA context creation
    CUDA_CHECK(cudaDeviceSynchronize());
    LOG_I("GPU", "CUDA context created in %.1f ms (excluded from timings)", ms_since(t0));
}

// RAII device buffer; free() is called explicitly so it is inside the timed region,
// the destructor only cleans up after an error.
template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t count = 0;
    void alloc(size_t n) { count = n; CUDA_CHECK(cudaMalloc(&p, n * sizeof(T))); }
    void free() { if (p) { cudaFree(p); p = nullptr; } }
    size_t bytes() const { return count * sizeof(T); }
    ~DevBuf() { free(); }
};

KMeansResult kmeans_gpu(const Image& img, int k, int iters, GpuVariant variant, int block_size) {
    std::string tag_s = std::string("GPU:") + gpu_variant_name(variant);
    const char* TAG = tag_s.c_str();
    KMeansResult res;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    try {
        const size_t n_sz = img.pixels();
        if (n_sz > static_cast<size_t>(INT_MAX)) throw std::runtime_error("image too large for int indexing");
        const int n = static_cast<int>(n_sz);
        const int grid = (n + block_size - 1) / block_size;
        const bool use_shared = variant == GpuVariant::Shared || variant == GpuVariant::SoA;
        const size_t shmem = use_shared ? 4 * k * sizeof(unsigned int) : 0;

        auto t_total = Clock::now();
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));

        // ---- step 1: allocate ------------------------------------------------
        DevBuf<uint8_t> d_rgb, d_planes, d_labels;
        DevBuf<unsigned long long> d_sums;
        DevBuf<unsigned int> d_counts;
        DevBuf<float> d_centroids;
        d_rgb.alloc(n_sz * 3);
        if (variant == GpuVariant::SoA) d_planes.alloc(n_sz * 3);
        d_labels.alloc(n_sz);
        d_sums.alloc(3 * k);
        d_counts.alloc(k);
        if (variant == GpuVariant::Naive) d_centroids.alloc(3 * k);
        LOG_I(TAG, "step 1/7: allocated device memory: image %.2f MB%s, labels %.2f MB, sums/counts %zu B",
              d_rgb.bytes() / 1048576.0, variant == GpuVariant::SoA ? " (+ planar copy)" : "",
              d_labels.bytes() / 1048576.0, d_sums.bytes() + d_counts.bytes());

        // ---- step 2: upload image once -------------------------------------
        CUDA_CHECK(cudaEventRecord(ev0));
        CUDA_CHECK(cudaMemcpy(d_rgb.p, img.rgb.data(), d_rgb.bytes(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float h2d = 0;
        CUDA_CHECK(cudaEventElapsedTime(&h2d, ev0, ev1));
        res.h2d_ms = h2d;
        LOG_I(TAG, "step 2/7: copied image host->device (%.2f MB) in %.3f ms (%.2f GB/s)",
              d_rgb.bytes() / 1048576.0, h2d, d_rgb.bytes() / (h2d * 1e6));

        // ---- step 3: layout ------------------------------------------------
        const uint8_t* d_pix = d_rgb.p;
        if (variant == GpuVariant::SoA) {
            CUDA_CHECK(cudaEventRecord(ev0));
            deinterleave_rgb<<<grid, block_size>>>(d_rgb.p, d_planes.p, n);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float t = 0;
            CUDA_CHECK(cudaEventElapsedTime(&t, ev0, ev1));
            d_rgb.free();  // interleaved copy no longer needed
            d_pix = d_planes.p;
            LOG_I(TAG, "step 3/7: de-interleaved RGB -> R/G/B planes on GPU in %.3f ms", t);
        } else {
            LOG_I(TAG, "step 3/7: keep interleaved RGB layout (no conversion)");
        }

        // ---- step 4: initial centroids ---------------------------------------
        res.centroids.assign(3 * k, 0.0f);
        init_centroids(img, k, res.centroids.data());
        LOG_I(TAG, "step 4/7: picked %d initial centroids on host (same positions as CPU)", k);

        // ---- step 5: iterations ----------------------------------------------
        LOG_I(TAG, "step 5/7: run %d iterations | grid=%d blocks x %d threads | shared mem %zu B/block | %s",
              iters, grid, block_size, shmem,
              variant == GpuVariant::Naive ? "centroids in global memory, global atomics"
              : variant == GpuVariant::Const ? "centroids in constant memory, global atomics"
              : variant == GpuVariant::Shared ? "constant centroids, shared-memory block sums"
                                              : "constant centroids, shared-memory block sums, planar layout");
        std::vector<unsigned long long> h_sums(3 * k);
        std::vector<unsigned int> h_counts(k);
        for (int it = 0; it < iters; ++it) {
            auto t_it = Clock::now();
            CUDA_CHECK(cudaMemsetAsync(d_sums.p, 0, d_sums.bytes()));
            CUDA_CHECK(cudaMemsetAsync(d_counts.p, 0, d_counts.bytes()));
            if (variant == GpuVariant::Naive)
                CUDA_CHECK(cudaMemcpyAsync(d_centroids.p, res.centroids.data(), 3 * k * sizeof(float),
                                           cudaMemcpyHostToDevice));
            else
                CUDA_CHECK(cudaMemcpyToSymbolAsync(c_centroids, res.centroids.data(), 3 * k * sizeof(float), 0,
                                                   cudaMemcpyHostToDevice));

            CUDA_CHECK(cudaEventRecord(ev0));
            switch (variant) {
                case GpuVariant::Naive:
                    assign_global_atomics<false><<<grid, block_size>>>(d_pix, n, d_centroids.p, k, d_labels.p,
                                                                       d_sums.p, d_counts.p);
                    break;
                case GpuVariant::Const:
                    assign_global_atomics<true><<<grid, block_size>>>(d_pix, n, nullptr, k, d_labels.p,
                                                                      d_sums.p, d_counts.p);
                    break;
                case GpuVariant::Shared:
                    assign_shared_atomics<false><<<grid, block_size, shmem>>>(d_pix, n, k, d_labels.p,
                                                                              d_sums.p, d_counts.p);
                    break;
                case GpuVariant::SoA:
                    assign_shared_atomics<true><<<grid, block_size, shmem>>>(d_pix, n, k, d_labels.p,
                                                                             d_sums.p, d_counts.p);
                    break;
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev1));

            // Blocking copies: also wait for the kernel to finish.
            CUDA_CHECK(cudaMemcpy(h_sums.data(), d_sums.p, d_sums.bytes(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_counts.data(), d_counts.p, d_counts.bytes(), cudaMemcpyDeviceToHost));
            float kms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&kms, ev0, ev1));
            res.kernel_ms += kms;

            auto t_up = Clock::now();
            float shift = update_centroids(reinterpret_cast<const uint64_t*>(h_sums.data()), h_counts.data(), k,
                                           res.centroids.data());
            res.update_ms += ms_since(t_up);
            double it_ms = ms_since(t_it);
            res.iter_overhead_ms += it_ms - kms;
            LOG_D(TAG, "  iter %2d/%d: kernel %.3f ms, iteration total %.3f ms, max centroid shift %.4f",
                  it + 1, iters, kms, it_ms, shift);
        }

        // ---- step 6: download labels ---------------------------------------
        res.labels.resize(n_sz);
        CUDA_CHECK(cudaEventRecord(ev0));
        CUDA_CHECK(cudaMemcpy(res.labels.data(), d_labels.p, d_labels.bytes(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float d2h = 0;
        CUDA_CHECK(cudaEventElapsedTime(&d2h, ev0, ev1));
        res.d2h_ms = d2h;
        LOG_I(TAG, "step 6/7: copied labels device->host (%.2f MB) in %.3f ms", d_labels.bytes() / 1048576.0, d2h);

        // ---- step 7: free ----------------------------------------------------
        d_rgb.free(); d_planes.free(); d_labels.free(); d_sums.free(); d_counts.free(); d_centroids.free();
        CUDA_CHECK(cudaDeviceSynchronize());
        res.total_ms = ms_since(t_total);
        LOG_I(TAG, "step 7/7: freed device memory. total %.3f ms | kernels %.3f ms (%.3f ms/iter) | "
                   "H2D %.3f ms | D2H %.3f ms | per-iter copies+update %.3f ms",
              res.total_ms, res.kernel_ms, res.kernel_ms / iters, res.h2d_ms, res.d2h_ms, res.iter_overhead_ms);
    } catch (const std::exception& e) {
        res.ok = false;
        res.error = e.what();
        LOG_E(TAG, "%s", e.what());
    }
    if (ev0) cudaEventDestroy(ev0);
    if (ev1) cudaEventDestroy(ev1);
    return res;
}
