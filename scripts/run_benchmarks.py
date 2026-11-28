#!/usr/bin/env python3
"""Run the benchmark sweep (images x sizes x K) and collect one CSV.

  python3 scripts/run_benchmarks.py --config config.toml   # images from data/inputs.json, settings from config
  python3 scripts/run_benchmarks.py                        # synthetic 512..4096, K=4,8,16,32, 5 runs
  python3 scripts/run_benchmarks.py --inputs data/cat_*.ppm --ks 8 16
  python3 scripts/run_benchmarks.py --quick                # 512/1024, K=8, 2 runs (smoke test)

Command-line flags override the config. Every configuration runs build/kmeans_quant,
which times each implementation, verifies it against the sequential CPU reference
and appends summary rows to the CSV. Full step logs go to results/logs/<config>.log.
"""
import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project_config import DEFAULTS, load_config  # noqa: E402

log = logging.getLogger("bench")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="config.toml with [benchmark] and [verify] settings")
    ap.add_argument("--manifest", type=Path, default=Path("data/inputs.json"),
                    help="input list written by prepare_inputs.py (used with --config)")
    ap.add_argument("--bin", default="build/kmeans_quant")
    ap.add_argument("--inputs", nargs="*", help="PPM files (overrides config/manifest)")
    ap.add_argument("--sizes", type=int, nargs="+", help="synthetic sizes when no inputs are given")
    ap.add_argument("--ks", type=int, nargs="+")
    ap.add_argument("--iters", type=int)
    ap.add_argument("--runs", type=int)
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--block", type=int)
    ap.add_argument("--impl")
    ap.add_argument("--csv", type=Path, default=Path("results/bench.csv"))
    ap.add_argument("--log-dir", type=Path, default=Path("results/logs"))
    ap.add_argument("--append", action="store_true", help="keep existing CSV rows")
    ap.add_argument("--quick", action="store_true", help="small smoke-test sweep")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config) if args.config else DEFAULTS
    b, v = cfg["benchmark"], cfg["verify"]
    ks = args.ks or b["ks"]
    iters = args.iters or b["iters"]
    runs = args.runs or b["runs"]
    warmup = b["warmup"] if args.warmup is None else args.warmup
    block = args.block or b["block"]
    impl = args.impl or b["impl"]
    sizes = args.sizes or cfg["input"]["sizes"]
    if args.quick:
        sizes, ks, runs = [512, 1024], [8], 2

    if not Path(args.bin).exists():
        log.error("binary %s not found - run `make` first", args.bin)
        return 1
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    if args.csv.exists() and not args.append:
        log.info("step 1: removing old %s (use --append to keep it)", args.csv)
        args.csv.unlink()

    if args.inputs:
        sources = [(Path(p).stem, ["--input", p]) for p in args.inputs]
    elif args.config and args.manifest.exists():
        manifest = json.loads(args.manifest.read_text())
        sources = [(Path(p).stem, ["--input", p])
                   for sets in manifest.values() for _, p in sorted(sets.items(), key=lambda kv: int(kv[0]))]
        log.info("step 1: %d input files from %s (%s)", len(sources), args.manifest, ", ".join(manifest))
    else:
        sources = [(f"synthetic_{s}", ["--synthetic", str(s)]) for s in sizes]

    configs = [(name, src, k) for name, src in sources for k in ks]
    log.info("step 2: %d configurations (%d inputs x %d K values), %d timed runs each, %d iterations, block %d",
             len(configs), len(sources), len(ks), runs, iters, block)

    failures = 0
    t_start = time.time()
    for i, (name, src, k) in enumerate(configs, 1):
        log_file = args.log_dir / f"{name}_k{k}.log"
        cmd = [args.bin, *src, "--name", name, "--k", str(k), "--iters", str(iters), "--runs", str(runs),
               "--warmup", str(warmup), "--block", str(block), "--impl", impl,
               "--tol-labels", str(v["min_label_match_pct"]), "--tol-centroid", str(v["max_centroid_diff"]),
               "--csv", str(args.csv), "--log-level", "1"]
        log.info("step 3: [%d/%d] %s K=%d -> %s", i, len(configs), name, k, log_file)
        t0 = time.time()
        with open(log_file, "w") as lf:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lf, text=True)
        print(proc.stdout, end="", flush=True)  # the summary table
        status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode}, see {log_file})"
        failures += proc.returncode != 0
        log.info("        finished in %.1f s: %s", time.time() - t0, status)

    log.info("step 4: sweep done in %.1f s, %d failure(s). Results in %s", time.time() - t_start, failures, args.csv)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
