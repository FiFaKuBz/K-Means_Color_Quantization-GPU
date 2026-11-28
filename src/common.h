// Shared types, logging and helpers for the K-Means color quantization project.
// Everything here is plain C++ so it can be used by both the CPU and CUDA code.
#pragma once

#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

// Largest K we support. Labels are stored as uint8_t, so K must fit in a byte;
// it also bounds the constant/shared memory the GPU kernels reserve.
constexpr int MAX_K = 256;

// ---------------------------------------------------------------------------
// Image: interleaved 8-bit RGB (AoS layout: r0 g0 b0 r1 g1 b1 ...)
// ---------------------------------------------------------------------------
struct Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // size = width * height * 3
    size_t pixels() const { return static_cast<size_t>(width) * height; }
};

bool load_ppm(const std::string& path, Image& img, std::string& err);
bool save_ppm(const std::string& path, const Image& img, std::string& err);
// Deterministic synthetic test image (smooth color regions + noise), same bytes every run.
Image make_synthetic_image(int width, int height, uint32_t seed = 12345);

// ---------------------------------------------------------------------------
// Logger: every message is prefixed with elapsed time, level and a tag that
// names the stage, e.g. "[  12.345 s] [INFO ] [GPU:shared] copy image H2D".
// level 0 = quiet (errors only), 1 = steps, 2 = steps + per-iteration detail.
// ---------------------------------------------------------------------------
enum LogLevel { LOG_ERROR = 0, LOG_INFO = 1, LOG_DEBUG = 2 };

class Logger {
public:
    static Logger& get() { static Logger inst; return inst; }
    void set_level(int lvl) { level_ = lvl; }
    int level() const { return level_; }
    bool enabled(int lvl) const { return lvl <= level_; }

    void log(int lvl, const char* tag, const char* fmt, ...) const
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((format(printf, 4, 5)))
#endif
    {
        if (!enabled(lvl)) return;
        double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        const char* name = lvl == LOG_ERROR ? "ERROR" : (lvl == LOG_INFO ? "INFO " : "DEBUG");
        std::fprintf(stderr, "[%9.3f s] [%s] [%-11s] ", t, name, tag);
        va_list ap;
        va_start(ap, fmt);
        std::vfprintf(stderr, fmt, ap);
        va_end(ap);
        std::fputc('\n', stderr);
        std::fflush(stderr);
    }

private:
    Logger() : start_(std::chrono::steady_clock::now()) {}
    int level_ = LOG_INFO;
    std::chrono::steady_clock::time_point start_;
};

#define LOG_E(tag, ...) Logger::get().log(LOG_ERROR, tag, __VA_ARGS__)
#define LOG_I(tag, ...) Logger::get().log(LOG_INFO, tag, __VA_ARGS__)
#define LOG_D(tag, ...) Logger::get().log(LOG_DEBUG, tag, __VA_ARGS__)

// ---------------------------------------------------------------------------
// K-Means result + timing breakdown (all times in milliseconds)
// ---------------------------------------------------------------------------
struct KMeansResult {
    std::vector<float> centroids;   // k * 3 floats (r, g, b)
    std::vector<uint8_t> labels;    // one cluster id per pixel
    double total_ms = 0;            // wall-clock: alloc + transfers + all iterations + free
    double kernel_ms = 0;           // assignment kernel time only, summed over iterations (GPU)
    double h2d_ms = 0;              // image upload (GPU)
    double d2h_ms = 0;              // label download (GPU)
    double iter_overhead_ms = 0;    // per-iteration centroid/sum copies + host update (GPU)
    double assign_ms = 0;           // CPU assignment step time, summed over iterations
    double update_ms = 0;           // centroid update time, summed over iterations
    bool ok = true;
    std::string error;
};

// Picks K starting centroids at fixed, evenly spaced pixel positions so CPU and
// GPU runs always start from exactly the same place.
void init_centroids(const Image& img, int k, float* centroids);

// New centroid = cluster sum / cluster count. An empty cluster keeps its old
// centroid. Returns the largest per-channel centroid movement (for logging).
float update_centroids(const uint64_t* sums, const uint32_t* counts, int k, float* centroids);

// Squared RGB distance. The order of operations is fixed ((dr^2 + dg^2) + db^2)
// and the GPU uses __fmul_rn/__fadd_rn with the same order, so both sides
// round identically and pick the same nearest centroid.
inline int nearest_centroid_host(float r, float g, float b, const float* c, int k) {
    int best = 0;
    float best_d = 3.4e38f;
    for (int j = 0; j < k; ++j) {
        float dr = r - c[3 * j + 0];
        float dg = g - c[3 * j + 1];
        float db = b - c[3 * j + 2];
        float d = (dr * dr + dg * dg) + db * db;
        if (d < best_d) { best_d = d; best = j; }  // strict '<': lowest index wins ties
    }
    return best;
}

// Build the quantized image: every pixel takes its centroid's (rounded) color.
Image render_quantized(const Image& src, const KMeansResult& res, int k);
// Build a palette strip: K swatches, each `swatch` pixels wide/high.
Image render_palette(const std::vector<float>& centroids, int k, int swatch = 64);

// ---------------------------------------------------------------------------
// Verification of one result against the trusted CPU reference.
// ---------------------------------------------------------------------------
struct VerifyReport {
    double label_match_pct = 0;  // % of pixels with the same label
    float max_centroid_diff = 0; // largest |c_ref - c_test| over all channels
    int max_pixel_diff = 0;      // largest per-channel difference of output images
    bool pass = false;
};
VerifyReport verify_against(const KMeansResult& ref, const KMeansResult& test, const Image& src, int k,
                            double min_label_match_pct, float max_centroid_tol);

// CPU implementations (kmeans_cpu.cpp)
KMeansResult kmeans_cpu_sequential(const Image& img, int k, int iters);
KMeansResult kmeans_cpu_openmp(const Image& img, int k, int iters);
bool cpu_openmp_available();
