// CPU K-Means color quantization.
//   kmeans_cpu_sequential : single-threaded reference/baseline (trusted result)
//   kmeans_cpu_openmp     : multi-threaded baseline (per-thread partial sums)
#include "common.h"

#include <chrono>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

KMeansResult kmeans_cpu_sequential(const Image& img, int k, int iters) {
    const char* TAG = "CPU:seq";
    KMeansResult res;
    const size_t n = img.pixels();
    auto t_total = Clock::now();

    LOG_I(TAG, "step 1/4: allocate labels (%zu pixels) and centroid buffers (K=%d)", n, k);
    res.labels.assign(n, 0);
    res.centroids.assign(3 * k, 0.0f);
    std::vector<uint64_t> sums(3 * k);
    std::vector<uint32_t> counts(k);

    LOG_I(TAG, "step 2/4: pick %d initial centroids at fixed pixel positions", k);
    init_centroids(img, k, res.centroids.data());

    LOG_I(TAG, "step 3/4: run %d iterations of assignment + update", iters);
    const uint8_t* px = img.rgb.data();
    float* c = res.centroids.data();
    for (int it = 0; it < iters; ++it) {
        // Assignment: nearest centroid per pixel, accumulate exact integer sums.
        auto t0 = Clock::now();
        std::fill(sums.begin(), sums.end(), 0);
        std::fill(counts.begin(), counts.end(), 0);
        for (size_t i = 0; i < n; ++i) {
            uint8_t r = px[3 * i], g = px[3 * i + 1], b = px[3 * i + 2];
            int j = nearest_centroid_host(r, g, b, c, k);
            res.labels[i] = static_cast<uint8_t>(j);
            sums[3 * j] += r;
            sums[3 * j + 1] += g;
            sums[3 * j + 2] += b;
            counts[j] += 1;
        }
        double a_ms = ms_since(t0);
        res.assign_ms += a_ms;

        // Update: centroid = mean color of its cluster.
        auto t1 = Clock::now();
        float shift = update_centroids(sums.data(), counts.data(), k, c);
        double u_ms = ms_since(t1);
        res.update_ms += u_ms;
        LOG_D(TAG, "  iter %2d/%d: assign %.3f ms, update %.4f ms, max centroid shift %.4f",
              it + 1, iters, a_ms, u_ms, shift);
    }

    res.total_ms = ms_since(t_total);
    LOG_I(TAG, "step 4/4: done. total %.3f ms (assign %.3f ms, update %.3f ms)",
          res.total_ms, res.assign_ms, res.update_ms);
    return res;
}

bool cpu_openmp_available() {
#ifdef _OPENMP
    return true;
#else
    return false;
#endif
}

KMeansResult kmeans_cpu_openmp(const Image& img, int k, int iters) {
    const char* TAG = "CPU:omp";
    KMeansResult res;
#ifndef _OPENMP
    (void)img; (void)k; (void)iters;
    res.ok = false;
    res.error = "built without OpenMP";
    LOG_E(TAG, "%s", res.error.c_str());
    return res;
#else
    const size_t n = img.pixels();
    const int nthreads = omp_get_max_threads();
    auto t_total = Clock::now();

    LOG_I(TAG, "step 1/4: allocate labels and %d per-thread partial-sum buffers (K=%d)", nthreads, k);
    res.labels.assign(n, 0);
    res.centroids.assign(3 * k, 0.0f);
    std::vector<uint64_t> part_sums(static_cast<size_t>(nthreads) * 3 * k);
    std::vector<uint32_t> part_counts(static_cast<size_t>(nthreads) * k);
    std::vector<uint64_t> sums(3 * k);
    std::vector<uint32_t> counts(k);

    LOG_I(TAG, "step 2/4: pick %d initial centroids at fixed pixel positions", k);
    init_centroids(img, k, res.centroids.data());

    LOG_I(TAG, "step 3/4: run %d iterations with %d threads", iters, nthreads);
    const uint8_t* px = img.rgb.data();
    float* c = res.centroids.data();
    uint8_t* labels = res.labels.data();
    for (int it = 0; it < iters; ++it) {
        auto t0 = Clock::now();
        std::fill(part_sums.begin(), part_sums.end(), 0);
        std::fill(part_counts.begin(), part_counts.end(), 0);
#pragma omp parallel
        {
            int t = omp_get_thread_num();
            uint64_t* my_sums = part_sums.data() + static_cast<size_t>(t) * 3 * k;
            uint32_t* my_counts = part_counts.data() + static_cast<size_t>(t) * k;
#pragma omp for schedule(static)
            for (long long i = 0; i < static_cast<long long>(n); ++i) {
                uint8_t r = px[3 * i], g = px[3 * i + 1], b = px[3 * i + 2];
                int j = nearest_centroid_host(r, g, b, c, k);
                labels[i] = static_cast<uint8_t>(j);
                my_sums[3 * j] += r;
                my_sums[3 * j + 1] += g;
                my_sums[3 * j + 2] += b;
                my_counts[j] += 1;
            }
        }
        // Reduce the per-thread partial sums.
        std::fill(sums.begin(), sums.end(), 0);
        std::fill(counts.begin(), counts.end(), 0);
        for (int t = 0; t < nthreads; ++t) {
            for (int j = 0; j < 3 * k; ++j) sums[j] += part_sums[static_cast<size_t>(t) * 3 * k + j];
            for (int j = 0; j < k; ++j) counts[j] += part_counts[static_cast<size_t>(t) * k + j];
        }
        double a_ms = ms_since(t0);
        res.assign_ms += a_ms;

        auto t1 = Clock::now();
        float shift = update_centroids(sums.data(), counts.data(), k, c);
        double u_ms = ms_since(t1);
        res.update_ms += u_ms;
        LOG_D(TAG, "  iter %2d/%d: assign %.3f ms, update %.4f ms, max centroid shift %.4f",
              it + 1, iters, a_ms, u_ms, shift);
    }

    res.total_ms = ms_since(t_total);
    LOG_I(TAG, "step 4/4: done. total %.3f ms (assign %.3f ms, update %.3f ms)",
          res.total_ms, res.assign_ms, res.update_ms);
    return res;
#endif
}
