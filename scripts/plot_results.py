#!/usr/bin/env python3
"""Make the report/presentation plots from results/bench.csv.

  python3 scripts/plot_results.py --csv results/bench.csv --out results/plots

With several input images, each one gets its own folder: results/plots/<image>/.

Plots (PNG):
  runtime_vs_size.png      total time vs pixels for every implementation (log-log), one panel per K
  speedup_vs_size.png      speedup over sequential CPU (total and compute-only) vs image size
  speedup_vs_k.png         speedup vs K at the largest image size
  runtime_vs_k.png         total time vs K (number of colors) at the largest image size
  speedup_vs_k_all_sizes.png  GPU v2 speedup vs K, one line per image size
  optimization_steps.png   GPU kernel time per variant (naive -> const -> shared -> soa)
  time_breakdown.png       where GPU total time goes (H2D, kernels, per-iteration copies, D2H)
"""
import argparse
import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

log = logging.getLogger("plot")
ORDER = ["cpu", "omp", "naive", "const", "shared", "soa"]
GPU = ["naive", "const", "shared", "soa"]
LABEL = {"cpu": "CPU sequential", "omp": "CPU OpenMP", "naive": "GPU v0 naive", "const": "GPU v1 const",
         "shared": "GPU v2 shared", "soa": "GPU v3 shared+SoA"}


def impls_in(df):
    return [i for i in ORDER if i in set(df.impl)]


def plot_one(df, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    ks = [int(k) for k in sorted(df.k.unique())]
    sizes = [int(p) for p in sorted(df.pixels.unique())]
    side = {p: int(round(p ** 0.5)) for p in sizes}
    log.info("        %d rows, K=%s, sizes=%s", len(df), ks, [f"{side[p]}^2" for p in sizes])

    # 1. runtime vs size
    log.info("step 2: runtime_vs_size.png")
    fig, axes = plt.subplots(1, len(ks), figsize=(4.2 * len(ks), 3.6), squeeze=False, sharey=True)
    for ax, k in zip(axes[0], ks):
        d = df[df.k == k]
        for impl in impls_in(d):
            s = d[d.impl == impl].sort_values("pixels")
            ax.errorbar(s.pixels, s.total_ms_mean, yerr=s.total_ms_std, marker="o", capsize=3, label=LABEL[impl])
        ax.set(xscale="log", yscale="log", title=f"K = {k}", xlabel="pixels")
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].set_ylabel("total time [ms] (mean of runs)")
    axes[0][-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "runtime_vs_size.png", dpi=150)
    plt.close(fig)

    # 2. speedup vs size
    log.info("step 3: speedup_vs_size.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    k_mid = 8 if 8 in ks else ks[len(ks) // 2]
    d = df[df.k == k_mid]
    for impl in [i for i in impls_in(d) if i != "cpu"]:
        s = d[d.impl == impl].sort_values("pixels")
        xs = [f"{side[p]}²" for p in s.pixels]
        axes[0].plot(xs, s.speedup_total, marker="o", label=LABEL[impl])
        axes[1].plot(xs, s.speedup_compute, marker="o", label=LABEL[impl])
    axes[0].set(title=f"Speedup incl. alloc + transfers (K={k_mid})", ylabel="x faster than CPU sequential",
                xlabel="image size", yscale="log")
    axes[1].set(title=f"Speedup, compute only (K={k_mid})", xlabel="image size", yscale="log")
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "speedup_vs_size.png", dpi=150)
    plt.close(fig)

    # 3. speedup vs K at the largest size
    log.info("step 4: speedup_vs_k.png")
    big = sizes[-1]
    d = df[df.pixels == big]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for impl in [i for i in impls_in(d) if i != "cpu"]:
        s = d[d.impl == impl].sort_values("k")
        ax.plot(s.k, s.speedup_total, marker="o", label=LABEL[impl])
    ax.set(title=f"Speedup (total) vs K, {side[big]}² image", xlabel="K", ylabel="x faster than CPU", xticks=ks,
           yscale="log")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "speedup_vs_k.png", dpi=150)
    plt.close(fig)

    # 3b. total time vs K (largest size) and v2 speedup vs K for every size
    log.info("step 4b: runtime_vs_k.png, speedup_vs_k_all_sizes.png")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for impl in impls_in(d):
        s = d[d.impl == impl].sort_values("k")
        ax.plot(s.k, s.total_ms_mean, marker="o", label=LABEL[impl])
    ax.set(title=f"Total time vs K (number of colors), {side[big]}\u00b2 image", xlabel="K", ylabel="total time [ms]",
           xscale="log", yscale="log", xticks=ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out / "runtime_vs_k.png", dpi=150)
    plt.close(fig)

    v2 = df[df.impl == "shared"]
    if not v2.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for ax, col, title in [(axes[0], "speedup_total", "GPU v2 speedup incl. transfers"),
                               (axes[1], "speedup_compute", "GPU v2 speedup, compute only")]:
            for p_ in sizes:
                s = v2[v2.pixels == p_].sort_values("k")
                ax.plot(s.k, s[col], marker="o", label=f"{side[p_]}\u00b2")
            ax.set(title=title, xlabel="K (number of colors)", ylabel="x faster than CPU sequential", xscale="log",
                   xticks=ks)
            ax.set_xticklabels([str(k) for k in ks])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "speedup_vs_k_all_sizes.png", dpi=150)
        plt.close(fig)

    # 4. optimization steps (kernel time per variant), largest image
    gpu_rows = d[d.impl.isin(GPU)]
    if not gpu_rows.empty:
        log.info("step 5: optimization_steps.png")
        fig, ax = plt.subplots(figsize=(7, 3.8))
        width = 0.8 / len(GPU)
        for i, impl in enumerate([g for g in GPU if g in set(gpu_rows.impl)]):
            s = gpu_rows[gpu_rows.impl == impl].sort_values("k")
            ax.bar([x + i * width for x in range(len(s))], s.compute_ms_mean, width, yerr=s.compute_ms_std,
                   capsize=2, label=LABEL[impl])
        ax.set_xticks([x + 0.4 - width / 2 for x in range(len(ks))], [f"K={k}" for k in ks])
        ax.set(title=f"GPU kernel time per optimization step ({side[big]}², {int(d.iters.iloc[0])} iters)",
               ylabel="kernel time [ms], all iterations")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / "optimization_steps.png", dpi=150)
        plt.close(fig)

        # 5. time breakdown of each GPU variant, largest image, mid K
        log.info("step 6: time_breakdown.png")
        s = gpu_rows[gpu_rows.k == k_mid].set_index("impl").reindex([g for g in GPU if g in set(gpu_rows.impl)])
        other = (s.total_ms_mean - s.h2d_ms - s.compute_ms_mean - s.iter_overhead_ms - s.d2h_ms).clip(lower=0)
        parts = [("H2D image", s.h2d_ms), ("kernels", s.compute_ms_mean),
                 ("per-iter copies + update", s.iter_overhead_ms), ("D2H labels", s.d2h_ms),
                 ("alloc/free/other", other)]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        bottom = pd.Series(0.0, index=s.index)
        for name, vals in parts:
            ax.bar([LABEL[i] for i in s.index], vals, bottom=bottom, label=name)
            bottom += vals
        ax.set(title=f"GPU total time breakdown ({side[big]}², K={k_mid})", ylabel="ms")
        ax.legend(fontsize=7)
        plt.setp(ax.get_xticklabels(), rotation=15)
        fig.tight_layout()
        fig.savefig(out / "time_breakdown.png", dpi=150)
        plt.close(fig)
    else:
        log.info("step 5-6: no GPU rows in CSV, skipping GPU-only plots")



def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("results/bench.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/plots"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")

    log.info("step 1: reading %s", args.csv)
    df = pd.read_csv(args.csv)
    # "cat_1024" -> source "cat": one set of plots per input image.
    df["source"] = df.image.str.replace(r"_\d+(x\d+)?$", "", regex=True)
    sources = sorted(df.source.unique())
    log.info("        %d rows from %d image set(s): %s", len(df), len(sources), sources)
    for src in sources:
        out = args.out / src if len(sources) > 1 else args.out
        log.info("=== plots for '%s' -> %s/", src, out)
        plot_one(df[df.source == src].copy(), out)
    log.info("done: plots in %s/", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
