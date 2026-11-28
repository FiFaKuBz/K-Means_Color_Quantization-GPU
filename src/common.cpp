// Image I/O (binary PPM, P6), synthetic image generator, shared K-Means helpers
// and result verification.
#include "common.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>

// ---------------------------------------------------------------------------
// PPM I/O
// ---------------------------------------------------------------------------
static bool read_ppm_token(std::istream& in, std::string& tok) {
    tok.clear();
    int ch;
    while ((ch = in.get()) != EOF) {
        if (ch == '#') {  // comment until end of line
            while ((ch = in.get()) != EOF && ch != '\n') {}
            continue;
        }
        if (std::isspace(ch)) {
            if (!tok.empty()) return true;
            continue;
        }
        tok.push_back(static_cast<char>(ch));
    }
    return !tok.empty();
}

bool load_ppm(const std::string& path, Image& img, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { err = "cannot open " + path; return false; }
    std::string magic, w, h, maxv;
    if (!read_ppm_token(in, magic) || magic != "P6") { err = path + ": not a binary PPM (P6)"; return false; }
    if (!read_ppm_token(in, w) || !read_ppm_token(in, h) || !read_ppm_token(in, maxv)) {
        err = path + ": truncated header"; return false;
    }
    img.width = std::stoi(w);
    img.height = std::stoi(h);
    if (img.width <= 0 || img.height <= 0 || std::stoi(maxv) != 255) {
        err = path + ": unsupported size or max value (need 8-bit)"; return false;
    }
    img.rgb.resize(img.pixels() * 3);
    in.read(reinterpret_cast<char*>(img.rgb.data()), static_cast<std::streamsize>(img.rgb.size()));
    if (!in) { err = path + ": truncated pixel data"; return false; }
    return true;
}

bool save_ppm(const std::string& path, const Image& img, std::string& err) {
    std::ofstream out(path, std::ios::binary);
    if (!out) { err = "cannot write " + path; return false; }
    out << "P6\n" << img.width << " " << img.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(img.rgb.data()), static_cast<std::streamsize>(img.rgb.size()));
    if (!out) { err = "write failed: " + path; return false; }
    return true;
}

// ---------------------------------------------------------------------------
// Synthetic image: a few soft color blobs over a gradient, plus noise.
// Uses its own LCG so the output is identical on every platform.
// ---------------------------------------------------------------------------
Image make_synthetic_image(int width, int height, uint32_t seed) {
    Image img;
    img.width = width;
    img.height = height;
    img.rgb.resize(img.pixels() * 3);

    uint32_t state = seed;
    auto rnd = [&state]() {  // uniform in [0, 1)
        state = state * 1664525u + 1013904223u;
        return (state >> 8) * (1.0f / 16777216.0f);
    };

    const int nblobs = 12;
    float bx[nblobs], by[nblobs], br[nblobs], col[nblobs][3];
    for (int i = 0; i < nblobs; ++i) {
        bx[i] = rnd();
        by[i] = rnd();
        br[i] = 0.08f + 0.20f * rnd();
        for (int c = 0; c < 3; ++c) col[i][c] = 255.0f * rnd();
    }

    for (int y = 0; y < height; ++y) {
        float fy = (y + 0.5f) / height;
        for (int x = 0; x < width; ++x) {
            float fx = (x + 0.5f) / width;
            float rgb[3] = {60 + 120 * fx, 60 + 120 * fy, 180 - 100 * fx * fy};  // background gradient
            for (int i = 0; i < nblobs; ++i) {
                float dx = fx - bx[i], dy = fy - by[i];
                float wgt = std::exp(-(dx * dx + dy * dy) / (br[i] * br[i]));
                for (int c = 0; c < 3; ++c) rgb[c] = rgb[c] * (1 - wgt) + col[i][c] * wgt;
            }
            size_t p = (static_cast<size_t>(y) * width + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float v = rgb[c] + (rnd() - 0.5f) * 16.0f;  // +-8 levels of noise
                img.rgb[p + c] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, v)));
            }
        }
    }
    return img;
}

// ---------------------------------------------------------------------------
// K-Means helpers shared by every implementation
// ---------------------------------------------------------------------------
void init_centroids(const Image& img, int k, float* centroids) {
    const size_t n = img.pixels();
    for (int i = 0; i < k; ++i) {
        // Middle of the i-th of K equal slices of the pixel array.
        size_t idx = (static_cast<size_t>(2 * i + 1) * n) / (2 * static_cast<size_t>(k));
        for (int c = 0; c < 3; ++c) centroids[3 * i + c] = img.rgb[3 * idx + c];
    }
}

float update_centroids(const uint64_t* sums, const uint32_t* counts, int k, float* centroids) {
    float max_shift = 0;
    for (int j = 0; j < k; ++j) {
        if (counts[j] == 0) continue;  // empty cluster: keep previous centroid
        for (int c = 0; c < 3; ++c) {
            float nv = static_cast<float>(static_cast<double>(sums[3 * j + c]) / counts[j]);
            max_shift = std::max(max_shift, std::fabs(nv - centroids[3 * j + c]));
            centroids[3 * j + c] = nv;
        }
    }
    return max_shift;
}

Image render_quantized(const Image& src, const KMeansResult& res, int k) {
    Image out;
    out.width = src.width;
    out.height = src.height;
    out.rgb.resize(src.rgb.size());
    uint8_t lut[MAX_K][3];
    for (int j = 0; j < k; ++j)
        for (int c = 0; c < 3; ++c)
            lut[j][c] = static_cast<uint8_t>(std::lround(std::min(255.0f, std::max(0.0f, res.centroids[3 * j + c]))));
    const size_t n = src.pixels();
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) out.rgb[3 * i + c] = lut[res.labels[i]][c];
    return out;
}

Image render_palette(const std::vector<float>& centroids, int k, int swatch) {
    Image out;
    out.width = k * swatch;
    out.height = swatch;
    out.rgb.resize(out.pixels() * 3);
    for (int y = 0; y < out.height; ++y)
        for (int x = 0; x < out.width; ++x) {
            int j = x / swatch;
            for (int c = 0; c < 3; ++c)
                out.rgb[(static_cast<size_t>(y) * out.width + x) * 3 + c] =
                    static_cast<uint8_t>(std::lround(std::min(255.0f, std::max(0.0f, centroids[3 * j + c]))));
        }
    return out;
}

VerifyReport verify_against(const KMeansResult& ref, const KMeansResult& test, const Image& src, int k,
                            double min_label_match_pct, float max_centroid_tol) {
    VerifyReport r;
    const size_t n = src.pixels();
    size_t same = 0;
    for (size_t i = 0; i < n; ++i) same += (ref.labels[i] == test.labels[i]);
    r.label_match_pct = 100.0 * static_cast<double>(same) / static_cast<double>(n);

    for (int i = 0; i < 3 * k; ++i)
        r.max_centroid_diff = std::max(r.max_centroid_diff, std::fabs(ref.centroids[i] - test.centroids[i]));

    Image a = render_quantized(src, ref, k);
    Image b = render_quantized(src, test, k);
    for (size_t i = 0; i < a.rgb.size(); ++i)
        r.max_pixel_diff = std::max(r.max_pixel_diff, std::abs(int(a.rgb[i]) - int(b.rgb[i])));

    r.pass = r.label_match_pct >= min_label_match_pct && r.max_centroid_diff <= max_centroid_tol;
    return r;
}
