// kmeans_quant: run, verify and benchmark K-Means color quantization on CPU and GPU.
//
// Example:
//   ./build/kmeans_quant --input data/photo_1024.ppm --k 8 --iters 20 --impl all --runs 5 \
//       --out-dir results/images --csv results/bench.csv --log-level 1
//
// Logs (stderr) describe every step; the summary table goes to stdout.
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "common.h"
#include "kmeans_gpu.h"

namespace {

struct Options {
    std::string input;          // PPM path
    int synth_w = 0, synth_h = 0;  // --synthetic WxH
    std::string name;           // label for CSV / output files
    int k = 8;
    int iters = 20;
    std::string impls = "all";
    int runs = 5;
    int warmup = 1;
    int block = 256;
    std::string out_dir;        // empty = don't save images
    std::string csv;            // empty = no CSV
    int log_level = 1;
    bool verify = true;
    double tol_labels = 99.9;   // minimum % of matching labels
    float tol_centroid = 1.0f;  // max |centroid diff| in color levels (0..255)
};

void usage(const char* prog) {
    std::printf(
        "Usage: %s (--input IMG.ppm | --synthetic WxH) [options]\n"
        "  --k N             number of colors/clusters (1..%d, default 8)\n"
        "  --iters N         K-Means iterations (default 20)\n"
        "  --impl LIST       comma list of cpu,omp,naive,const,shared,soa | all | gpu (default all)\n"
        "  --runs N          timed runs per implementation, averaged (default 5)\n"
        "  --warmup N        untimed warm-up runs per implementation (default 1)\n"
        "  --block N         CUDA threads per block (default 256)\n"
        "  --name STR        label used in CSV rows and output file names\n"
        "  --out-dir DIR     save quantized image + palette (PPM) for each implementation\n"
        "  --csv FILE        append one summary row per implementation\n"
        "  --log-level N     0 errors only, 1 steps (default), 2 steps + every iteration\n"
        "  --no-verify       skip the comparison against the CPU reference\n"
        "  --tol-labels P    min %% matching labels to pass (default 99.9)\n"
        "  --tol-centroid X  max centroid difference to pass (default 1.0)\n",
        prog, MAX_K);
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", what); std::exit(2); }
            return argv[++i];
        };
        if (a == "--input") o.input = need("--input");
        else if (a == "--synthetic") {
            std::string s = need("--synthetic");
            if (std::sscanf(s.c_str(), "%dx%d", &o.synth_w, &o.synth_h) != 2) o.synth_w = o.synth_h = std::atoi(s.c_str());
        }
        else if (a == "--name") o.name = need("--name");
        else if (a == "--k") o.k = std::atoi(need("--k"));
        else if (a == "--iters") o.iters = std::atoi(need("--iters"));
        else if (a == "--impl") o.impls = need("--impl");
        else if (a == "--runs") o.runs = std::atoi(need("--runs"));
        else if (a == "--warmup") o.warmup = std::atoi(need("--warmup"));
        else if (a == "--block") o.block = std::atoi(need("--block"));
        else if (a == "--out-dir") o.out_dir = need("--out-dir");
        else if (a == "--csv") o.csv = need("--csv");
        else if (a == "--log-level") o.log_level = std::atoi(need("--log-level"));
        else if (a == "--no-verify") o.verify = false;
        else if (a == "--tol-labels") o.tol_labels = std::atof(need("--tol-labels"));
        else if (a == "--tol-centroid") o.tol_centroid = static_cast<float>(std::atof(need("--tol-centroid")));
        else if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); return false; }
    }
    if (o.input.empty() && o.synth_w <= 0) { usage(argv[0]); return false; }
    if (o.k < 1 || o.k > MAX_K) { std::fprintf(stderr, "--k must be in 1..%d\n", MAX_K); return false; }
    if (o.iters < 1 || o.runs < 1 || o.warmup < 0) { std::fprintf(stderr, "bad --iters/--runs/--warmup\n"); return false; }
    if (o.block < 32 || o.block > 1024 || o.block % 32) { std::fprintf(stderr, "--block must be a multiple of 32 in 32..1024\n"); return false; }
    return true;
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) if (!item.empty()) out.push_back(item);
    return out;
}

// mkdir -p: create every missing directory along `path`.
void make_dirs(const std::string& path) {
    for (size_t pos = 1; pos <= path.size(); ++pos) {
        if (pos == path.size() || path[pos] == '/') mkdir(path.substr(0, pos).c_str(), 0755);
    }
}

std::string parent_dir(const std::string& p) {
    size_t slash = p.find_last_of('/');
    return slash == std::string::npos ? "" : p.substr(0, slash);
}

std::string basename_noext(const std::string& p) {
    size_t slash = p.find_last_of("/\\");
    std::string b = slash == std::string::npos ? p : p.substr(slash + 1);
    size_t dot = b.find_last_of('.');
    return dot == std::string::npos ? b : b.substr(0, dot);
}

struct Stats { double mean = 0, std = 0, min = 0; };
Stats stats(const std::vector<double>& v) {
    Stats s;
    if (v.empty()) return s;
    s.min = v[0];
    for (double x : v) { s.mean += x; s.min = std::min(s.min, x); }
    s.mean /= v.size();
    for (double x : v) s.std += (x - s.mean) * (x - s.mean);
    s.std = std::sqrt(s.std / v.size());
    return s;
}

struct ImplRun {
    std::string impl;
    KMeansResult last;              // result of the last timed run (used for verification/output)
    std::vector<double> total, kernel, h2d, d2h, overhead;
    VerifyReport verify;
    bool verified = false;
    bool failed = false;
};

KMeansResult run_impl(const std::string& impl, const Image& img, const Options& o) {
    if (impl == "cpu") return kmeans_cpu_sequential(img, o.k, o.iters);
    if (impl == "omp") return kmeans_cpu_openmp(img, o.k, o.iters);
    GpuVariant v;
    gpu_variant_from_name(impl, v);
    return kmeans_gpu(img, o.k, o.iters, v, o.block);
}

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) return 2;
    Logger::get().set_level(o.log_level);
    const char* TAG = "MAIN";

    // ---- step 1: configuration ---------------------------------------------
    std::string gpu_info;
    bool have_gpu = gpu_available(gpu_info);
    std::vector<std::string> impls;
    if (o.impls == "all" || o.impls == "gpu") {
        if (o.impls == "all") {
            impls.push_back("cpu");
            if (cpu_openmp_available()) impls.push_back("omp");
        }
        if (have_gpu) for (const char* g : {"naive", "const", "shared", "soa"}) impls.push_back(g);
    } else {
        impls = split(o.impls, ',');
    }
    for (const auto& im : impls) {
        GpuVariant v;
        bool is_gpu = gpu_variant_from_name(im, v);
        if (im != "cpu" && im != "omp" && !is_gpu) { LOG_E(TAG, "unknown implementation '%s'", im.c_str()); return 2; }
        if (is_gpu && !have_gpu) { LOG_E(TAG, "'%s' needs a GPU: %s", im.c_str(), gpu_info.c_str()); return 2; }
        if (im == "omp" && !cpu_openmp_available()) { LOG_E(TAG, "'omp' requested but built without OpenMP"); return 2; }
    }
    std::string impl_list;
    for (const auto& im : impls) impl_list += (impl_list.empty() ? "" : ",") + im;
    LOG_I(TAG, "step 1/7: config K=%d iters=%d runs=%d warmup=%d block=%d impls=[%s]",
          o.k, o.iters, o.runs, o.warmup, o.block, impl_list.c_str());
    LOG_I(TAG, "          device: %s", gpu_info.c_str());

    // ---- step 2: load or generate the input image ----------------------------
    Image img;
    if (!o.input.empty()) {
        std::string err;
        if (!load_ppm(o.input, img, err)) { LOG_E(TAG, "%s", err.c_str()); return 1; }
        if (o.name.empty()) o.name = basename_noext(o.input);
        LOG_I(TAG, "step 2/7: loaded %s: %dx%d = %zu pixels (%.2f MB)", o.input.c_str(), img.width, img.height,
              img.pixels(), img.rgb.size() / 1048576.0);
    } else {
        img = make_synthetic_image(o.synth_w, o.synth_h);
        if (o.name.empty()) o.name = "synthetic_" + std::to_string(o.synth_w) + "x" + std::to_string(o.synth_h);
        LOG_I(TAG, "step 2/7: generated deterministic synthetic image %dx%d = %zu pixels", img.width, img.height,
              img.pixels());
    }

    if (have_gpu) {
        bool any_gpu = false;
        for (const auto& im : impls) { GpuVariant v; any_gpu |= gpu_variant_from_name(im, v); }
        if (any_gpu) gpu_warmup();
    }

    // ---- step 3: trusted CPU reference -----------------------------------------
    KMeansResult reference;
    bool cpu_in_list = false;
    for (const auto& im : impls) cpu_in_list |= (im == "cpu");
    if (o.verify && !cpu_in_list) {
        LOG_I(TAG, "step 3/7: computing CPU reference once for verification (not timed)");
        int saved = Logger::get().level();
        Logger::get().set_level(std::min(saved, (int)LOG_ERROR));
        reference = kmeans_cpu_sequential(img, o.k, o.iters);
        Logger::get().set_level(saved);
    } else {
        LOG_I(TAG, "step 3/7: CPU reference will come from the timed 'cpu' runs%s", o.verify ? "" : " (verification off)");
    }

    // ---- step 4: warm-up + timed runs ------------------------------------------
    std::vector<ImplRun> results;
    for (const auto& im : impls) {
        ImplRun r;
        r.impl = im;
        LOG_I(TAG, "step 4/7: === implementation '%s': %d warm-up + %d timed runs ===", im.c_str(), o.warmup, o.runs);
        int saved = Logger::get().level();
        for (int w = 0; w < o.warmup; ++w) {
            LOG_I(TAG, "  warm-up %d/%d (result discarded, logs muted)", w + 1, o.warmup);
            Logger::get().set_level(LOG_ERROR);
            KMeansResult tmp = run_impl(im, img, o);
            Logger::get().set_level(saved);
            if (!tmp.ok) { r.failed = true; break; }
        }
        for (int run = 0; run < o.runs && !r.failed; ++run) {
            // Show the full step-by-step log for the first run only; later runs log a one-line summary.
            if (run > 0) Logger::get().set_level(std::min(saved, (int)LOG_ERROR));
            KMeansResult res = run_impl(im, img, o);
            Logger::get().set_level(saved);
            if (!res.ok) { r.failed = true; LOG_E(TAG, "'%s' failed: %s", im.c_str(), res.error.c_str()); break; }
            bool is_cpu = (im == "cpu" || im == "omp");
            r.total.push_back(res.total_ms);
            r.kernel.push_back(is_cpu ? res.assign_ms : res.kernel_ms);
            r.h2d.push_back(res.h2d_ms);
            r.d2h.push_back(res.d2h_ms);
            r.overhead.push_back(res.iter_overhead_ms);
            LOG_I(TAG, "  run %d/%d: total %.3f ms, %s %.3f ms", run + 1, o.runs, res.total_ms,
                  is_cpu ? "assign" : "kernels", is_cpu ? res.assign_ms : res.kernel_ms);
            r.last = std::move(res);
        }
        if (im == "cpu" && !r.failed) reference = r.last;
        results.push_back(std::move(r));
    }

    // ---- step 5: verification against the CPU reference ------------------------
    bool all_pass = true;
    if (o.verify) {
        LOG_I(TAG, "step 5/7: verifying every implementation against the sequential CPU reference "
                   "(pass: labels >= %.2f%% equal and |centroid diff| <= %.3f)", o.tol_labels, o.tol_centroid);
        for (auto& r : results) {
            if (r.failed) { all_pass = false; continue; }
            r.verify = verify_against(reference, r.last, img, o.k, o.tol_labels, o.tol_centroid);
            r.verified = true;
            all_pass &= r.verify.pass;
            LOG_I(TAG, "  %-7s labels match %8.4f%% | max centroid diff %.5f | max pixel diff %d -> %s",
                  r.impl.c_str(), r.verify.label_match_pct, r.verify.max_centroid_diff, r.verify.max_pixel_diff,
                  r.verify.pass ? "PASS" : "FAIL");
        }
    } else {
        LOG_I(TAG, "step 5/7: verification skipped (--no-verify)");
    }

    // ---- step 6: summary ----------------------------------------------------------
    LOG_I(TAG, "step 6/7: summary (mean of %d runs; speedups vs sequential CPU)", o.runs);
    double cpu_total = 0, cpu_assign = 0;
    for (const auto& r : results)
        if (r.impl == "cpu" && !r.failed) { cpu_total = stats(r.total).mean; cpu_assign = stats(r.kernel).mean; }

    std::printf("\nImage %s (%dx%d, %zu px), K=%d, iters=%d, runs=%d\n", o.name.c_str(), img.width, img.height,
                img.pixels(), o.k, o.iters, o.runs);
    std::printf("%-7s %12s %10s %14s %10s %10s %10s %10s %10s %s\n", "impl", "total[ms]", "std", "compute[ms]",
                "H2D[ms]", "D2H[ms]", "spd_total", "spd_comp", "labels%", "verify");
    for (const auto& r : results) {
        if (r.failed) { std::printf("%-7s FAILED\n", r.impl.c_str()); continue; }
        Stats t = stats(r.total), kk = stats(r.kernel);
        double st = cpu_total > 0 ? cpu_total / t.mean : 0;
        double sk = cpu_assign > 0 ? cpu_assign / kk.mean : 0;
        std::printf("%-7s %12.3f %10.3f %14.3f %10.3f %10.3f %9.2fx %9.2fx %10.4f %s\n", r.impl.c_str(), t.mean, t.std,
                    kk.mean, stats(r.h2d).mean, stats(r.d2h).mean, st, sk,
                    r.verified ? r.verify.label_match_pct : NAN,
                    r.verified ? (r.verify.pass ? "PASS" : "FAIL") : "-");
    }
    std::printf("compute = CPU assignment step time / GPU kernel time (summed over iterations); "
                "total includes allocation, transfers and per-iteration copies.\n\n");
    std::fflush(stdout);

    // ---- step 7: outputs -----------------------------------------------------------
    if (!o.out_dir.empty()) {
        make_dirs(o.out_dir);
        LOG_I(TAG, "step 7/7: writing quantized images and palettes to %s/", o.out_dir.c_str());
        for (const auto& r : results) {
            if (r.failed) continue;
            std::string base = o.out_dir + "/" + o.name + "_k" + std::to_string(o.k) + "_" + r.impl;
            std::string err;
            if (!save_ppm(base + ".ppm", render_quantized(img, r.last, o.k), err) ||
                !save_ppm(base + "_palette.ppm", render_palette(r.last.centroids, o.k), err)) {
                LOG_E(TAG, "%s", err.c_str());
                all_pass = false;
            }
            else
                LOG_I(TAG, "  wrote %s.ppm and %s_palette.ppm", base.c_str(), base.c_str());
        }
    } else {
        LOG_I(TAG, "step 7/7: no --out-dir given, images not saved");
    }
    if (!o.csv.empty()) {
        if (!parent_dir(o.csv).empty()) make_dirs(parent_dir(o.csv));
        struct stat st;
        bool exists = stat(o.csv.c_str(), &st) == 0 && st.st_size > 0;
        std::ofstream csv(o.csv, std::ios::app);
        if (!csv) { LOG_E(TAG, "cannot write CSV %s", o.csv.c_str()); return 1; }
        if (!exists)
            csv << "image,width,height,pixels,k,iters,impl,block,runs,total_ms_mean,total_ms_std,total_ms_min,"
                   "compute_ms_mean,compute_ms_std,h2d_ms,d2h_ms,iter_overhead_ms,speedup_total,speedup_compute,"
                   "label_match_pct,max_centroid_diff,max_pixel_diff,verified\n";
        for (const auto& r : results) {
            if (r.failed) continue;
            Stats t = stats(r.total), kk = stats(r.kernel);
            csv << o.name << "," << img.width << "," << img.height << "," << img.pixels() << "," << o.k << ","
                << o.iters << "," << r.impl << "," << o.block << "," << o.runs << "," << t.mean << "," << t.std << ","
                << t.min << "," << kk.mean << "," << kk.std << "," << stats(r.h2d).mean << "," << stats(r.d2h).mean
                << "," << stats(r.overhead).mean << "," << (cpu_total > 0 ? cpu_total / t.mean : 0) << ","
                << (cpu_assign > 0 ? cpu_assign / kk.mean : 0) << ","
                << (r.verified ? r.verify.label_match_pct : -1) << ","
                << (r.verified ? r.verify.max_centroid_diff : -1) << ","
                << (r.verified ? r.verify.max_pixel_diff : -1) << ","
                << (r.verified ? (r.verify.pass ? "PASS" : "FAIL") : "SKIPPED") << "\n";
        }
        LOG_I(TAG, "          appended %zu rows to %s", results.size(), o.csv.c_str());
    }

    for (const auto& r : results) all_pass &= !r.failed;
    LOG_I(TAG, "finished: %s", all_pass ? "all implementations OK" : "SOME IMPLEMENTATIONS FAILED");
    return all_pass ? 0 : 1;
}
