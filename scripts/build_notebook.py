#!/usr/bin/env python3
"""Generate kmeans_quantization.ipynb with the project sources embedded in it.

Remote kernels (Colab via Antigravity/VS Code) cannot read your local files,
so the notebook carries src/, scripts/, Makefile, README, config.toml and the
images selected in config.toml (default: everything in img/) as a compressed
payload and unpacks them on the remote machine. Re-run this script after every
code change, config change or new image so the notebook carries the latest version.

  python3 scripts/build_notebook.py
  python3 scripts/build_notebook.py --config other.toml

Results come back the other way: the notebook's last cell prints them as an
encoded archive, and scripts/extract_results.py unpacks it from the saved .ipynb.
"""
import argparse
import base64
import io
import logging
import sys
import tarfile
from pathlib import Path

import nbformat as nbf

log = logging.getLogger("build-nb")
ROOT = Path(__file__).resolve().parent.parent
BUNDLE = ["Makefile", "README.md", "src", "scripts"]
MAX_IMAGE_SIDE = 4096      # the largest benchmark size; bigger photos are shrunk before embedding
WARN_NOTEBOOK_MB = 60

sys.path.insert(0, str(ROOT / "scripts"))
from project_config import find_images, load_config  # noqa: E402


def add_bytes(tar, name, data: bytes):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def image_bytes(path: Path) -> bytes:
    """Original file if it is small enough, else a copy shrunk to MAX_IMAGE_SIDE (same format)."""
    from PIL import Image
    img = Image.open(path)
    if max(img.size) <= MAX_IMAGE_SIDE:
        return path.read_bytes()
    img = img.convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.LANCZOS)
    out = io.BytesIO()
    fmt = {"jpg": "JPEG", "jpeg": "JPEG", "tif": "TIFF"}.get(path.suffix.lower()[1:], path.suffix[1:].upper())
    img.save(out, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    log.info("    (shrunk %s to %dx%d for embedding)", path.name, *img.size)
    return out.getvalue()


def make_payload(config_path: Path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for item in BUNDLE:
            p = ROOT / item
            for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
                if f.is_file() and "__pycache__" not in f.parts:
                    tar.add(f, arcname=str(f.relative_to(ROOT)))
                    log.info("  + %s", f.relative_to(ROOT))
        # The config always travels as config.toml so the notebook finds it.
        add_bytes(tar, "config.toml", config_path.read_bytes())
        log.info("  + config.toml (from %s)", config_path.name)

        cfg = load_config(config_path)
        if cfg["input"]["source"] in ("images", "both"):
            images = find_images(cfg, ROOT)
            if not images:
                log.warning("  no images found in %s/ - the notebook will use synthetic images",
                            cfg["input"]["image_dir"])
            for img in images:
                rel = Path(cfg["input"]["image_dir"]) / img.name  # same place on the remote side
                data = image_bytes(img)
                add_bytes(tar, str(rel), data)
                log.info("  + %s (%.1f MB)", rel, len(data) / 2**20)
    return base64.b64encode(buf.getvalue()).decode()


def build(payload: str):
    nb = nbf.v4.new_notebook()
    C = []
    md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

    md(r"""
# GPU-Accelerated K-Means Color Quantization — run, verify, benchmark, profile

CPE 393 GPU Programming final project. Run all cells on a **GPU runtime** (Colab: *Runtime → Change runtime type → GPU*).

**Inputs and settings come from `config.toml`.** Put your photos in `img/`, edit `config.toml` if needed, then
rebuild this notebook on your machine with `python3 scripts/build_notebook.py` (it embeds the code, the config
and the images, so a remote Colab kernel has everything).

| Step | What it does |
|---|---|
| 0 | Unpack the embedded project (code, `config.toml`, `img/`) and load the config |
| 1 | Check the GPU, driver and CUDA toolkit |
| 2 | Build `build/kmeans_quant` with `make` |
| 3 | Prepare inputs: every image in `img/` (or synthetic) at every size in the config |
| 4 | Demo: one image, every implementation, **full step-by-step logs** |
| 5 | Show the original, quantized images and extracted palettes |
| 5b | Same image with every K (number of colors), for the report appendix |
| 6 | Correctness: GPU vs CPU reference for every image, size and K |
| 7 | Benchmark sweep (images × sizes × K) |
| 8 | Result tables and plots |
| 9 | Block-size experiment |
| 10 | Profiling with Nsight Systems / Nsight Compute |
| 11 | **Send results back**: pack `results/` into this notebook's output |

Implementations: `cpu` (sequential baseline, trusted reference), `omp` (OpenMP CPU), GPU `naive` (v0),
`const` (v1: centroids in constant memory), `shared` (v2: + per-block shared-memory sums),
`soa` (v3: + planar pixel layout).

**Getting results onto your computer:** after step 11, *save this notebook* (Ctrl/Cmd+S), then on your machine run
`python3 scripts/extract_results.py kmeans_quantization.ipynb`. The files land in `results/`.
""")

    md("## 0. Unpack the project and load the config\nThe next cell holds the embedded project (generated by `scripts/build_notebook.py`; do not edit it by hand).")
    code(f'PROJECT_PAYLOAD = "{payload}"')
    code(r'''
import base64, io, json, os, shlex, subprocess, sys, tarfile, time
from pathlib import Path

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] [notebook] {msg}", flush=True)

def run(cmd, check=True):
    """Run a shell command and stream its stdout+stderr (the program's step logs) live."""
    log(f"$ {cmd}")
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed with exit code {p.returncode}: {cmd}")
    return p.returncode

# Always unpack into a fresh folder so the code matches this notebook exactly.
PROJECT_DIR = (Path("/content") if Path("/content").exists() else Path.home()) / "kmeans_project"
if PROJECT_DIR.exists():
    import shutil
    shutil.rmtree(PROJECT_DIR / "img", ignore_errors=True)   # drop images from an older notebook version
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
data = base64.b64decode(PROJECT_PAYLOAD)
log(f"step 0: unpacking {len(data)/2**20:.2f} MB of project files into {PROJECT_DIR}")
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
    names = tar.getnames()
    try:
        tar.extractall(PROJECT_DIR, filter="data")
    except TypeError:  # Python < 3.12
        tar.extractall(PROJECT_DIR)
os.chdir(PROJECT_DIR)
for n in names:
    print("   ", n)

sys.path.insert(0, str(PROJECT_DIR / "scripts"))
import logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s", datefmt="%H:%M:%S", force=True)
from project_config import load_config, find_images, safe_name
CFG = load_config("config.toml")
log(f"step 0: config: {json.dumps(CFG, indent=1)}")
log(f"step 0: images in {CFG['input']['image_dir']}/: {[p.name for p in find_images(CFG)] or 'none'}")
''')

    md("## 1. Check GPU and CUDA toolkit")
    code(r'''
log("step 1: GPU / driver")
run("nvidia-smi")
log("step 1: CUDA compiler")
run("nvcc --version")
cc = subprocess.run("nvidia-smi --query-gpu=compute_cap --format=csv,noheader", shell=True,
                    capture_output=True, text=True).stdout.strip().splitlines()
ARCH = f"sm_{cc[0].replace('.', '')}" if cc and cc[0] else "native"
log(f"step 1: will compile for ARCH={ARCH}")
''')

    md("## 2. Build")
    code(r'''
log("step 2: clean build of build/kmeans_quant")
run(f"make clean && make ARCH={ARCH}")
run("./build/kmeans_quant --help")
''')

    md(r"""
## 3. Prepare input images
Uses `[input]` in `config.toml`: every selected image in `img/` (or synthetic images) is center-cropped to a
square and resized to each size. `data/inputs.json` lists the results.
""")
    code(r'''
run("python3 scripts/prepare_inputs.py --config config.toml")
INPUT_SETS = {name: {int(s): Path(p) for s, p in sizes.items()}
              for name, sizes in json.loads(Path("data/inputs.json").read_text()).items()}
SIZES = sorted(next(iter(INPUT_SETS.values())))

# Demo image: [demo].image from the config, else the first set.
want = CFG["demo"]["image"]
DEMO_NAME = safe_name(Path(want).stem) if want else next(iter(INPUT_SETS))
if DEMO_NAME not in INPUT_SETS:
    log(f"step 3: demo image {want!r} not found, using {next(iter(INPUT_SETS))!r}")
    DEMO_NAME = next(iter(INPUT_SETS))
INPUTS = INPUT_SETS[DEMO_NAME]
for name, sizes in INPUT_SETS.items():
    log(f"step 3: {name}: {[str(p) for p in sizes.values()]}")
log(f"step 3: demo image set = {DEMO_NAME}")
''')

    md(r"""
## 4. Demo run with full step-by-step logs
`--log-level 2` prints every step of every implementation (allocation, transfers, layout change,
each iteration's kernel time and centroid movement, verification, outputs).
Only the first timed run of each implementation is logged in detail.
""")
    code(r'''
DEMO_SIZE = CFG["demo"]["size"] if CFG["demo"]["size"] in INPUTS else SIZES[0]
DEMO_K = CFG["demo"]["k"]
B, V = CFG["benchmark"], CFG["verify"]
TOL = f"--tol-labels {V['min_label_match_pct']} --tol-centroid {V['max_centroid_diff']}"
run(f"./build/kmeans_quant --input {INPUTS[DEMO_SIZE]} --k {DEMO_K} --iters {B['iters']} --impl {B['impl']} "
    f"--block {B['block']} --runs 1 --warmup 1 {TOL} --log-level 2 --out-dir results/demo")
''')

    md("## 5. Original vs quantized images and extracted palettes")
    code(r'''
import matplotlib.pyplot as plt
from PIL import Image

impls = ["cpu", "omp", "naive", "const", "shared", "soa"]
demo_base = f"results/demo/{DEMO_NAME}_{DEMO_SIZE}_k{DEMO_K}"
found = [i for i in impls if Path(f"{demo_base}_{i}.ppm").exists()]
log(f"step 5: showing outputs for {found}")
if not found:
    log("step 5: no quantized images in results/demo - check the errors in the step 4 log")
fig, axes = plt.subplots(2, len(found) + 1, figsize=(3.2 * (len(found) + 1), 4.2), squeeze=False,
                         gridspec_kw={"height_ratios": [4, 1]})
axes[0][0].imshow(Image.open(INPUTS[DEMO_SIZE])); axes[0][0].set_title("original")
axes[1][0].axis("off")
for col, impl in enumerate(found, 1):
    axes[0][col].imshow(Image.open(f"{demo_base}_{impl}.ppm")); axes[0][col].set_title(f"{impl} (K={DEMO_K})")
    axes[1][col].imshow(Image.open(f"{demo_base}_{impl}_palette.ppm"))
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig(f"results/demo/{DEMO_NAME}_comparison.png", dpi=150)
plt.show()
''')

    md(r"""
## 5b. Effect of the number of colors K
The same demo image quantized with every K from `[benchmark].ks`, using GPU v2. The images and palettes go to
`results/demo_k/` and are used for the report's appendix figure.
""")
    code(r"""
for k in B["ks"]:
    log(f"step 5b: quantize {DEMO_NAME} at {DEMO_SIZE} with K={k} on GPU v2")
    run(f"./build/kmeans_quant --input {INPUTS[DEMO_SIZE]} --k {k} --iters {B['iters']} --impl shared "
        f"--block {B['block']} --runs 1 --warmup 0 --log-level 1 --no-verify --out-dir results/demo_k")
ks_ = B["ks"]
fig, axes = plt.subplots(2, len(ks_) + 1, figsize=(3.0 * (len(ks_) + 1), 4.6), squeeze=False,
                         gridspec_kw={"height_ratios": [6, 0.6]})
axes[0][0].imshow(Image.open(INPUTS[DEMO_SIZE])); axes[0][0].set_title("original")
axes[1][0].axis("off")
for col, k in enumerate(ks_, 1):
    base = f"results/demo_k/{DEMO_NAME}_{DEMO_SIZE}_k{k}_shared"
    axes[0][col].imshow(Image.open(base + ".ppm")); axes[0][col].set_title(f"K = {k}")
    axes[1][col].imshow(Image.open(base + "_palette.ppm"), aspect="auto")
for ax in axes.flat:
    ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
plt.savefig(f"results/demo_k/{DEMO_NAME}_k_gallery.png", dpi=150)
plt.show()
""")

    md(r"""
## 6. Correctness for every image, size and K
Every GPU result is compared with the sequential CPU result started from the same centroids, using the
`[verify]` tolerances from the config (default: ≥ 99.9 % identical labels, max |centroid difference| ≤ 1.0).
The distance is computed with the same rounding on both sides, so we expect 100 % / 0.0.
""")
    code(r'''
import pandas as pd
from IPython.display import display
KS = B["ks"]
corr_csv = Path("results/correctness.csv")
corr_csv.parent.mkdir(exist_ok=True)
corr_csv.unlink(missing_ok=True)
for name, sizes in INPUT_SETS.items():
    for s, path in sizes.items():
        for k in KS:
            log(f"step 6: verify {name} {s}^2 K={k}")
            run(f"./build/kmeans_quant --input {path} --k {k} --iters {B['iters']} --impl {B['impl']} "
                f"--block {B['block']} --runs 1 --warmup 0 {TOL} --log-level 0 --csv {corr_csv}", check=False)
corr = pd.read_csv(corr_csv)
display(corr[["image", "k", "impl", "label_match_pct", "max_centroid_diff", "max_pixel_diff", "verified"]])
log(f"step 6: {int((corr.verified == 'PASS').sum())}/{len(corr)} rows PASS")
''')

    md(r"""
## 7. Benchmark sweep
Uses `[benchmark]` from the config: every prepared input × every K, `warmup` untimed + `runs` timed runs per
implementation, mean ± std reported. GPU *total* time includes `cudaMalloc`, image upload, every iteration's
centroid/sum copies and host update, label download and `cudaFree`. *Compute* time is the assignment kernel
(GPU, CUDA events) or the assignment loop (CPU). The 4096² CPU runs dominate the wall time.
""")
    code(r'''
run("python3 scripts/run_benchmarks.py --config config.toml --csv results/bench.csv --log-dir results/logs")
''')

    md("## 8. Results")
    code(r'''
bench = pd.read_csv("results/bench.csv")
bench["source"] = bench.image.str.replace(r"_\d+(x\d+)?$", "", regex=True)
bench["size"] = (bench.pixels ** 0.5).round().astype(int).astype(str) + "²"
order = [i for i in impls if i in set(bench.impl)]
idx = ["source", "k", "size"]
log("step 8: mean total time [ms] (incl. transfers)")
display(bench.pivot_table(index=idx, columns="impl", values="total_ms_mean", sort=False)[order].round(2))
log("step 8: speedup vs sequential CPU, total time")
display(bench.pivot_table(index=idx, columns="impl", values="speedup_total", sort=False)[order].round(1))
log("step 8: speedup vs sequential CPU, compute only (kernel vs CPU assignment loop)")
display(bench.pivot_table(index=idx, columns="impl", values="speedup_compute", sort=False)[order].round(1))
''')
    code(r'''
run("python3 scripts/plot_results.py --csv results/bench.csv --out results/plots")
from IPython.display import Image as IPImage
for p in sorted(Path("results/plots").rglob("*.png")):
    log(f"plot: {p}")
    display(IPImage(filename=str(p)))
''')

    md(r"""
## 9. Block-size experiment
Same work, different threads per block (`[benchmark].block_sizes`), on the largest demo image. Larger blocks
mean fewer blocks and therefore fewer global atomics in the shared-memory variants, but more threads contending
on the same shared counters.
""")
    code(r'''
blk_csv = Path("results/block_sweep.csv"); blk_csv.unlink(missing_ok=True)
for b in B["block_sizes"]:
    log(f"step 9: block size {b}")
    run(f"./build/kmeans_quant --input {INPUTS[max(SIZES)]} --name block{b} --k {DEMO_K} --iters {B['iters']} "
        f"--impl naive,shared,soa --block {b} --runs {B['runs']} --log-level 0 --no-verify --csv {blk_csv}",
        check=False)
blk = pd.read_csv(blk_csv)
display(blk.pivot_table(index="block", columns="impl", values="compute_ms_mean").round(3))
''')

    md(r"""
## 10. Profiling
Nsight Systems gives the timeline (kernels vs memcpy); Nsight Compute gives per-kernel throughput, occupancy
and atomic traffic for each variant. Reports go to `results/profiling/`.
On Colab, `ncu` often lacks permission to read GPU counters; if it fails, run this section on a lab machine.
""")
    code(r'''
P = CFG["profile"]
PROF_SIZE = P["size"] if P["size"] in INPUTS else max(SIZES)
PROF_K = P["k"]
if P["enabled"]:
    run(f"bash scripts/profile.sh {PROF_SIZE} {PROF_K} {INPUTS[PROF_SIZE]}", check=False)
else:
    log("step 10: profiling disabled in config ([profile].enabled = false)")
''')
    code(r'''
import re
log("step 10: kernel summary from Nsight Systems")
stats = Path(f"results/profiling/nsys_{PROF_SIZE}_k{PROF_K}_stats.txt")
if stats.exists():
    txt = stats.read_text()
    m = re.search(r"cuda_gpu_kern_sum.*?(?=\n\s*\n\s*\*\* |\Z)", txt, re.S)
    print(m.group(0)[:4000] if m else txt[-4000:])
log("step 10: key Nsight Compute numbers per variant")
for v in ["naive", "const", "shared", "soa"]:
    p = Path(f"results/profiling/ncu_{v}_{PROF_SIZE}_k{PROF_K}.txt")
    if not p.exists():
        continue
    print(f"--- {v} ---")
    for line in p.read_text().splitlines():
        if re.search(r"Duration|Memory Throughput|DRAM Throughput|Compute \(SM\) Throughput|Achieved Occupancy|"
                     r"lts__t_sectors_op|shared_op_atom|global_red", line):
            print(line.strip())
''')

    md(r"""
## 11. Send results back to your computer
This cell packs `results/` (CSV files, logs, plots, demo images as PNG, profiler reports) into a compressed archive
and prints it as text, so it is stored **inside this notebook file**.

Then:
1. Save the notebook (Ctrl/Cmd+S).
2. On your machine, in the project folder, run:
   `python3 scripts/extract_results.py kmeans_quantization.ipynb`

Files larger than `[export].max_file_mb` in the config are skipped (listed in the log) to keep the notebook small.
""")
    code(r'''
MAX_FILE_MB = CFG["export"]["max_file_mb"]
for p in Path("results").rglob("*.ppm"):          # PPM is big; ship PNG copies instead
    Image.open(p).save(p.with_suffix(".png"))
buf = io.BytesIO()
added, skipped = 0, []
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for p in sorted(Path("results").rglob("*")):
        if not p.is_file() or p.suffix == ".ppm":
            continue
        if p.stat().st_size > MAX_FILE_MB * 2**20:
            skipped.append(f"{p} ({p.stat().st_size / 2**20:.1f} MB)")
            continue
        tar.add(p)
        added += 1
b64 = base64.b64encode(buf.getvalue()).decode()
log(f"step 11: packed {added} files, {len(buf.getvalue()) / 2**20:.2f} MB compressed")
for s in skipped:
    log(f"         skipped (too large): {s}")

# Print in throttled chunks: Jupyter drops output that arrives faster than ~1 MB/s.
CHUNK = 16384
print("=====KMEANS-RESULTS-BEGIN=====")
for i in range(0, len(b64), CHUNK):
    print(b64[i:i + CHUNK], flush=True)
    time.sleep(0.03)
print("=====KMEANS-RESULTS-END=====")
log("step 11: done. Save this notebook, then run `python3 scripts/extract_results.py kmeans_quantization.ipynb` locally.")
''')

    nb["cells"] = C
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                      "language_info": {"name": "python"}, "accelerator": "GPU"}
    return nb


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "config.toml", help="config to embed (as config.toml)")
    ap.add_argument("--out", type=Path, default=ROOT / "kmeans_quantization.ipynb")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")

    log.info("step 1: packing project files")
    payload = make_payload(args.config)
    log.info("step 2: payload %.2f MB (base64)", len(payload) / 2**20)
    if len(payload) > WARN_NOTEBOOK_MB * 2**20:
        log.warning("        the notebook will be large; consider fewer/smaller images in img/")
    nb = build(payload)
    nbf.validate(nb)
    nbf.write(nb, args.out)
    log.info("step 3: wrote %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
