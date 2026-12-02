# GPU-Accelerated K-Means Color Quantization for Images

Final project for CPE 393 GPU Programming. This program reduces an RGB image to K representative colors with K-Means. The assignment step runs on the GPU with CUDA, and every result is checked against a sequential C++ baseline.

Repository: https://github.com/FiFaKuBz/K-Means_Color_Quantization-GPU

## Team

| Student ID | Name | Contribution |
|---|---|---|
| 66070501019 | Nuttawut Simcharoen | Documentation: IEEE report, presentation slides and script |
| 66070501022 | Tanapat Namsomboon | Code: CPU baselines, CUDA kernels (v0 to v3), benchmarks and profiling |
| 66070501036 | Ponprathan Kuearung | Documentation: IEEE report, presentation slides and script |
| 66070501071 | Yanakorn Tangprakhon | Code: CPU baselines, CUDA kernels (v0 to v3), benchmarks and profiling |

## Implementations

| `--impl` | What it is |
|---|---|
| `cpu` | Sequential single-threaded C++ (`-O2`). This is the baseline and the trusted reference. |
| `omp` | The CPU version with OpenMP and per-thread partial sums. It is a second, fairer baseline. |
| `naive` | GPU v0. One thread per pixel, 256 threads/block, centroids in global memory, and 4 global `atomicAdd`s per pixel. |
| `const` | GPU v1. Centroids live in `__constant__` memory, which is broadcast because a whole warp reads the same centroid. |
| `shared` | GPU v2. v1 plus per-block cluster sums in shared memory, so each block makes one global atomic per cluster. That cuts global atomics from 4·N to about 4·K·N/256. |
| `soa` | GPU v3. v2 plus a one-time de-interleave on the GPU (RGBRGB… → RRR…GGG…BBB…), so pixel loads are fully coalesced. |

All versions:
- start from the same K centroids (fixed, evenly spaced pixel positions);
- accumulate exact integer sums (64-bit globally, 32-bit per block);
- compute the new means on the host;
- keep the old centroid when a cluster is empty.

The squared distance uses the same operation order on both sides. The GPU uses `__fmul_rn`/`__fadd_rn`, and the CPU is compiled with `-ffp-contract=off`. Because of this, the GPU labels are expected to match the CPU labels exactly.

The image is copied to the GPU once. Per iteration, only the K centroids go up and the K sums and counts come back.

## Requirements

- An NVIDIA GPU, a CUDA Toolkit with `nvcc` (11.6+ for `ARCH=native`), `make`, and `g++` with OpenMP
- Python 3 with `numpy pandas matplotlib pillow` and Jupyter for the scripts and the notebook
- Optional: Nsight Systems (`nsys`) and Nsight Compute (`ncu`) for profiling

## Build

```bash
make                  # build/kmeans_quant for the GPU in this machine
```

```bash
make ARCH=sm_75       # or pick the architecture explicitly (T4=sm_75, A100=sm_80, RTX 30xx=sm_86, L4/RTX 40xx=sm_89)
```

```bash
make cpu-only         # build/kmeans_quant_cpu without CUDA (CPU versions only, e.g. on macOS)
```

## Configure inputs

Put your photos in `img/` and edit [config.toml](config.toml). The `[input]` section chooses the images (all of `img/`, or a list), whether to use your photos, synthetic images or both, and the square sizes to resize to. The other sections set the demo image, K values, iterations, runs, block size, verification tolerances, profiling and export limit.

The notebook, `prepare_inputs.py --config` and `run_benchmarks.py --config` all read this file. With several photos, each one gets its own rows in the CSV and its own plot folder, `results/plots/<image>/`.

## Run

```bash
python3 scripts/prepare_inputs.py --config config.toml    # every image in img/ at every size -> data/*.ppm + data/inputs.json
```

```bash
./build/kmeans_quant --input data/synthetic_1024.ppm --k 8 --iters 20 --impl all --runs 5 --out-dir results/demo --log-level 2
```

Logs go to stderr, one line per step, with elapsed time and a tag such as `[GPU:shared] step 2/7: copied image host->device …`:

- `--log-level 1` shows the steps.
- `--log-level 2` also shows every iteration (kernel time, centroid shift).
- `--log-level 0` shows errors only.

A summary table goes to stdout. `--synthetic 4096` generates a deterministic test image in place of `--input`. Run `--help` to see every option.

## Verify

`--impl all` (the default) runs every implementation and compares each one with the sequential CPU result:

- the % of identical labels;
- the max centroid difference;
- the max output-pixel difference.

A run is reported as **PASS** when at least 99.9 % of labels match and the max |centroid diff| is ≤ 1.0 color level (`--tol-labels`, `--tol-centroid`). The exit code is non-zero if any implementation fails.

## Reproduce the benchmarks

```bash
python3 scripts/run_benchmarks.py --config config.toml   # every prepared input x K, settings from config.toml
```

```bash
python3 scripts/plot_results.py              # results/plots/*.png
```

```bash
bash scripts/profile.sh 4096 8               # Nsight Systems + Nsight Compute reports in results/profiling/
```

Or open **`kmeans_quantization.ipynb`** in Jupyter or Colab (GPU runtime) and run all the cells. It builds the code, prepares the inputs, runs a logged demo, shows the quantized images and palettes, and then runs the correctness checks, the benchmark sweep, the plots, a block-size experiment and profiling.

### Running on Colab from Antigravity / VS Code (remote kernel)

A remote Colab kernel can't read your local files, and the files it writes stay on Colab. The notebook works around this in both directions.

**Code up.** The notebook embeds `src/`, `scripts/`, `Makefile`, `README.md`, `config.toml` and the images in `img/`, and its first cells unpack them on the remote machine. Rebuild the notebook after every code change, config change or new image:

```bash
python3 scripts/build_notebook.py                        # embeds code, config.toml and the images in img/
```

**Results down.** The last cell (step 11) packs `results/` into the notebook's own output. Save the notebook (Ctrl/Cmd+S) so those outputs are written to your local `.ipynb`, then run:

```bash
python3 scripts/extract_results.py kmeans_quantization.ipynb
```

This recreates `results/` locally: CSVs, logs, plots, the demo images as PNG, and any profiler reports under 15 MB.

**Timing method.**

- CPU: `std::chrono` around the whole run.
- GPU compute: CUDA events around each assignment kernel, summed over the iterations.
- GPU total: wall-clock from the first `cudaMalloc` to after `cudaFree`. It includes the image upload, every iteration's centroid and sum copies, the host update and the label download.
- The CUDA context is created before timing, and one untimed warm-up run is done per implementation.

**Speedup** is calculated two ways:

- **total:** CPU total ÷ GPU total;
- **compute:** CPU assignment-loop time ÷ GPU kernel time.

## Report

The IEEE-format report is in `report/main.tex`. Its figures and tables are generated from `results/`:

```bash
python3 scripts/make_report_assets.py
```

Compile it on Overleaf (upload `report/` as a zip, pdfLaTeX) or locally with `tectonic main.tex` (or `latexmk -pdf main.tex`) inside `report/`. A compiled copy is in `report/main.pdf`.

## Layout

```
src/common.{h,cpp}     image I/O (PPM), logger, shared K-Means helpers, verification
src/kmeans_cpu.cpp     sequential + OpenMP baselines
src/kmeans_gpu.{h,cu}  CUDA kernels v0–v3 and host driver
src/gpu_stub.cpp       no-CUDA fallback for `make cpu-only`
src/main.cpp           CLI: run, verify, time, write images/CSV
config.toml            inputs and run settings
img/                   your input photos
scripts/               input preparation, benchmark sweep, plots, profiling,
                       notebook builder (build_notebook.py) and result extractor (extract_results.py)
kmeans_quantization.ipynb   generated by scripts/build_notebook.py; do not edit by hand
```

No external code or libraries are used in the C++/CUDA sources. Images are read and written as binary PPM, and Pillow converts photos to PPM.
