#!/usr/bin/env python3
"""Build the report's figures (vector PDF) and LaTeX tables from results/.

  python3 scripts/make_report_assets.py            # -> report/figures/*.pdf, report/tables/*.tex

Inputs: results/bench.csv, results/block_sweep.csv, results/correctness.csv,
results/profiling/ncu_<variant>_<size>_k<k>.txt, results/demo/*, data/<image>_<size>.ppm.
Re-run after a new benchmark run so the report shows the new numbers.
"""
import argparse
import logging
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

log = logging.getLogger("report")
ORDER = ["cpu", "omp", "naive", "const", "shared", "soa"]
LABEL = {"cpu": "CPU seq.", "omp": "CPU OpenMP", "naive": "GPU v0 naive", "const": "GPU v1 const",
         "shared": "GPU v2 shared", "soa": "GPU v3 SoA"}
STYLE = {"cpu": ("k", "o", "-"), "omp": ("tab:gray", "s", "-"), "naive": ("tab:blue", "^", "-"),
         "const": ("tab:cyan", "v", "--"), "shared": ("tab:red", "D", "-"), "soa": ("tab:orange", "x", "--")}
COL_W = 3.45  # IEEE column width in inches

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "legend.fontsize": 6.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "lines.markersize": 3.5,
                     "lines.linewidth": 1.1})


def side(pixels):
    return int(round(pixels ** 0.5))


def save(fig, out: Path, name: str):
    fig.tight_layout(pad=0.3)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)
    log.info("  figure %s.pdf", name)


def ncu_metrics(path: Path) -> dict:
    """Pull the numbers we report out of an `ncu --page details` text dump."""
    want = {
        "Duration": "duration_ms", "Memory Throughput": "mem_pct", "DRAM Throughput": "dram_pct",
        "L1/TEX Cache Throughput": "l1_pct", "L2 Cache Throughput": "l2_pct",
        "Compute (SM) Throughput": "sm_pct", "Achieved Occupancy": "occ_pct", "L1/TEX Hit Rate": "l1_hit",
        "lts__t_sectors_op_red.sum": "l2_red", "smsp__sass_inst_executed_op_global_red.sum": "red_inst",
        "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_atom.sum": "shared_atom",
        "dram__bytes_read.sum": "dram_mb",
    }
    m = {}
    for line in path.read_text().splitlines():
        parts = re.split(r"\s{2,}", line.strip())
        if len(parts) < 2 or parts[0] not in want:
            continue
        key = want[parts[0]]
        if key in m:  # first occurrence only
            continue
        unit = parts[1] if len(parts) == 3 else ""
        val = float(parts[-1].replace(",", ""))
        if key == "mem_pct" and unit != "%":
            continue  # the absolute "Memory Throughput Gbyte/s" line
        if key == "dram_mb" and unit.lower().startswith("gbyte"):
            val *= 1024
        m[key] = val
    return m


def fmt_int(x):
    return f"{x/1e6:.2f}\\,M" if x >= 1e6 else f"{x/1e3:.0f}\\,k" if x >= 1e3 else f"{x:.0f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("report"))
    ap.add_argument("--image", help="image set for the report (default: first in bench.csv)")
    ap.add_argument("--k", type=int, default=8, help="K used for the size plots and Table II")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    figs, tabs = args.out / "figures", args.out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)

    log.info("step 1: reading %s", args.results / "bench.csv")
    b = pd.read_csv(args.results / "bench.csv")
    b["source"] = b.image.str.replace(r"_\d+(x\d+)?$", "", regex=True)
    src = args.image or b.source.iloc[0]
    b = b[b.source == src].copy()
    b["side"] = b.pixels.map(side)
    sizes = sorted(b.side.unique())
    ks = sorted(b.k.unique())
    K = args.k
    big = max(sizes)
    impls = [i for i in ORDER if i in set(b.impl)]
    log.info("        image set '%s': sizes %s, K %s, impls %s", src, sizes, ks, impls)

    # ---- Fig: quantization example ---------------------------------------------------
    log.info("step 2: figures")
    demo = sorted((args.results / "demo").glob(f"{src}_*_k*_shared.png"))
    if demo:
        q = demo[0]
        m = re.search(rf"{re.escape(src)}_(\d+)_k(\d+)_shared", q.name)
        dsize, dk = int(m.group(1)), int(m.group(2))
        orig = args.data / f"{src}_{dsize}.ppm"
        pal = q.with_name(q.stem + "_palette.png")
        fig, axes = plt.subplots(2, 2, figsize=(COL_W, 2.05), gridspec_kw={"height_ratios": [6, 0.55]})
        if orig.exists():
            axes[0][0].imshow(Image.open(orig))
        axes[0][0].set_title("(a) input")
        axes[0][1].imshow(Image.open(q))
        axes[0][1].set_title(f"(b) GPU v2 output, K = {dk}")
        axes[1][1].imshow(Image.open(pal), aspect="auto")
        axes[1][0].text(0.98, 0.5, "extracted palette", ha="right", va="center", fontsize=6.5,
                        transform=axes[1][0].transAxes)
        for ax in axes.flat:
            ax.set_xticks([]); ax.set_yticks([])
        axes[1][0].axis("off")
        save(fig, figs, "fig_quant")
    else:
        log.warning("  no demo output for %s, fig_quant skipped", src)

    d = b[b.k == K]
    # ---- Fig: runtime vs size ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    for impl in impls:
        s = d[d.impl == impl].sort_values("side")
        c, mk, ls = STYLE[impl]
        ax.errorbar(s.side, s.total_ms_mean, yerr=s.total_ms_std, color=c, marker=mk, ls=ls, capsize=2,
                    label=LABEL[impl])
    ax.set(xscale="log", yscale="log", xlabel="image side [pixels]", ylabel="total time [ms]")
    ax.set_xticks(sizes, [f"{s}$^2$" for s in sizes])
    ax.minorticks_off()
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6)
    save(fig, figs, "fig_runtime")

    # ---- Fig: speedup vs size ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.2), sharey=True)
    for ax, col, title in [(axes[0], "speedup_total", "(a) total (incl. transfers)"),
                           (axes[1], "speedup_compute", "(b) compute only")]:
        for impl in [i for i in impls if i != "cpu"]:
            s = d[d.impl == impl].sort_values("side")
            c, mk, ls = STYLE[impl]
            ax.plot(range(len(s)), s[col], color=c, marker=mk, ls=ls, label=LABEL[impl])
        ax.set_xticks(range(len(sizes)), [f"{s}$^2$" for s in sizes])
        ax.set(yscale="log", title=title, xlabel="image size")
        ax.grid(True, which="major", alpha=0.3)
    axes[0].set_ylabel(f"speedup vs CPU seq. (K={K})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False, fontsize=6)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.84))
    fig.savefig(figs / "fig_speedup.pdf")
    plt.close(fig)
    log.info("  figure fig_speedup.pdf")

    # ---- Fig: kernel time per iteration vs K at the largest size ------------------------
    dk_ = b[b.side == big]
    fig, ax = plt.subplots(figsize=(COL_W, 1.95))
    for impl in impls:
        s = dk_[dk_.impl == impl].sort_values("k")
        c, mk, ls = STYLE[impl]
        ax.plot(s.k, s.compute_ms_mean / s.iters, color=c, marker=mk, ls=ls, label=LABEL[impl])
    ax.set(xscale="log", yscale="log", xlabel="K (clusters)", ylabel="assignment time / iteration [ms]")
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.minorticks_off()
    ax.grid(True, which="major", alpha=0.3)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.3), frameon=False, fontsize=6)
    save(fig, figs, "fig_kernel_vs_k")

    # ---- Fig: time breakdown of GPU v2 by size --------------------------------------------
    s = d[d.impl == "shared"].sort_values("side").set_index("side")
    if not s.empty:
        other = (s.total_ms_mean - s.h2d_ms - s.compute_ms_mean - s.iter_overhead_ms - s.d2h_ms).clip(lower=0)
        parts = [("H2D image", s.h2d_ms, "tab:blue"), ("kernels", s.compute_ms_mean, "tab:red"),
                 ("per-iter. copies + update", s.iter_overhead_ms, "tab:olive"),
                 ("D2H labels", s.d2h_ms, "tab:purple"), ("alloc/free/other", other, "tab:gray")]
        fig, ax = plt.subplots(figsize=(COL_W, 1.9))
        bottom = pd.Series(0.0, index=s.index)
        xs = [f"{x}$^2$\n{t:.1f} ms" for x, t in zip(s.index, s.total_ms_mean)]
        for name, vals, color in parts:
            pct = 100 * vals / s.total_ms_mean
            ax.bar(xs, pct, bottom=bottom, label=name, color=color, width=0.6)
            bottom += pct
        ax.set(ylabel="share of total time [%]", ylim=(0, 100))
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False, fontsize=5.8)
        save(fig, figs, "fig_breakdown")

    # ---- Fig: block-size sweep ------------------------------------------------------------
    bs_path = args.results / "block_sweep.csv"
    if bs_path.exists():
        bs = pd.read_csv(bs_path)
        fig, ax = plt.subplots(figsize=(COL_W, 1.85))
        for impl in [i for i in ORDER if i in set(bs.impl)]:
            s = bs[bs.impl == impl].sort_values("block")
            c, mk, ls = STYLE[impl]
            ax.errorbar(s.block, s.compute_ms_mean / s.iters, yerr=s.compute_ms_std / s.iters, color=c, marker=mk,
                        ls=ls, capsize=2, label=LABEL[impl])
        ax.set(xscale="log", yscale="log", xlabel="threads per block", ylabel="kernel / iter. [ms]")
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        blocks = sorted(bs.block.unique())
        ax.set_xticks(blocks, [str(x) for x in blocks])
        ax.minorticks_off()
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=6)
        save(fig, figs, "fig_block")

    # ---- Fig: GPU v2 speedup vs K, one line per image size ------------------------------------
    v2 = b[b.impl == "shared"]
    if not v2.empty:
        fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.15))
        cmap = plt.get_cmap("viridis")
        for ax, col, title in [(axes[0], "speedup_total", "(a) total (incl. transfers)"),
                               (axes[1], "speedup_compute", "(b) compute only")]:
            for n_, sz in enumerate(sizes):
                s = v2[v2.side == sz].sort_values("k")
                ax.plot(s.k, s[col], marker="o", color=cmap(0.85 * n_ / max(1, len(sizes) - 1)),
                        label=f"{sz}$^2$")
            ax.set(xscale="log", title=title, xlabel="K (number of colors)", ylim=(0, None))
            ax.set_xticks(ks, [str(k) for k in ks])
            ax.minorticks_off()
            ax.grid(True, which="major", alpha=0.3)
        axes[0].set_ylabel("GPU v2 speedup vs CPU seq. [$\\times$]")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=len(sizes), loc="upper center", frameon=False, fontsize=6)
        fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.9))
        fig.savefig(figs / "fig_speedup_k.pdf")
        plt.close(fig)
        log.info("  figure fig_speedup_k.pdf")

    # ---- Fig: the same image quantized with every K ---------------------------------------------
    # Uses results/demo_k/<image>_<size>_k<K>_<impl>.(png|ppm), preferring the GPU v2 output.
    gal_dir = args.results / "demo_k"
    found = {}
    for p in sorted(gal_dir.glob(f"{src}_*_k*_*.*")) if gal_dir.exists() else []:
        m = re.fullmatch(rf"{re.escape(src)}_(\d+)_k(\d+)_([a-z]+)\.(png|ppm)", p.name)
        if not m:
            continue  # palettes and other files
        size_, k_, impl_ = int(m.group(1)), int(m.group(2)), m.group(3)
        rank = {"shared": 0, "soa": 1, "naive": 2, "const": 3, "cpu": 4, "omp": 5}.get(impl_, 9)
        if k_ not in found or rank < found[k_][0]:
            found[k_] = (rank, size_, p)
    if found:
        gk = sorted(found)
        size_ = found[gk[0]][1]
        orig = args.data / f"{src}_{size_}.ppm"
        panels = ([("input", orig, None)] if orig.exists() else []) + [
            (f"K = {k}", found[k][2], found[k][2].with_name(found[k][2].stem + "_palette" + found[k][2].suffix))
            for k in gk]
        first = Image.open(panels[0][1])
        aspect = first.height / first.width
        n = len(panels)
        width = 7.16  # IEEE text width (two columns)
        fig, axes = plt.subplots(2, n, figsize=(width, width / n * aspect + 0.45), squeeze=False,
                                 gridspec_kw={"height_ratios": [aspect * 10, 0.9], "wspace": 0.04, "hspace": 0.05})
        for col, (title, img_path, pal_path) in enumerate(panels):
            axes[0][col].imshow(Image.open(img_path))
            axes[0][col].set_title(title)
            if pal_path is not None and pal_path.exists():
                axes[1][col].imshow(Image.open(pal_path), aspect="auto")
            else:
                axes[1][col].axis("off")
        for ax in axes.flat:
            ax.set_xticks([]); ax.set_yticks([])
        fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.01)
        fig.savefig(figs / "fig_k_gallery.pdf", dpi=200)
        plt.close(fig)
        log.info("  figure fig_k_gallery.pdf (K = %s, %s)", gk, ", ".join(sorted({found[k][2].stem.rsplit('_', 1)[1] for k in gk})))
    else:
        log.info("  no %s/ outputs, fig_k_gallery skipped (run the notebook's step 5b)", gal_dir)

    # ---- Fig: output of every implementation for the demo image --------------------------------
    demo_dir = args.results / "demo"
    outs = {}
    for p in sorted(demo_dir.glob(f"{src}_*_k*_*.png")) if demo_dir.exists() else []:
        m = re.fullmatch(rf"{re.escape(src)}_(\d+)_k(\d+)_([a-z]+)\.png", p.name)
        if m and m.group(3) in ORDER:
            outs.setdefault((int(m.group(1)), int(m.group(2))), {})[m.group(3)] = p
    if outs:
        (size_, k_), byimpl = max(outs.items(), key=lambda kv: len(kv[1]))
        orig = args.data / f"{src}_{size_}.ppm"
        panels = ([("input", orig, None)] if orig.exists() else []) + [
            (LABEL[i], byimpl[i], byimpl[i].with_name(byimpl[i].stem + "_palette.png")) for i in ORDER if i in byimpl]
        first = Image.open(panels[0][1])
        aspect = first.height / first.width
        n = len(panels)
        width = 7.16
        fig, axes = plt.subplots(2, n, figsize=(width, width / n * aspect + 0.45), squeeze=False,
                                 gridspec_kw={"height_ratios": [aspect * 10, 0.9], "wspace": 0.04, "hspace": 0.05})
        for col, (title, img_path, pal_path) in enumerate(panels):
            axes[0][col].imshow(Image.open(img_path))
            axes[0][col].set_title(title, fontsize=7)
            if pal_path is not None and pal_path.exists():
                axes[1][col].imshow(Image.open(pal_path), aspect="auto")
            else:
                axes[1][col].axis("off")
        for ax in axes.flat:
            ax.set_xticks([]); ax.set_yticks([])
        fig.subplots_adjust(left=0.005, right=0.995, top=0.93, bottom=0.01)
        fig.savefig(figs / "fig_impl_gallery.pdf", dpi=200)
        plt.close(fig)
        log.info("  figure fig_impl_gallery.pdf (%d^2, K=%d, %d implementations)", size_, k_, len(byimpl))

    # ---- Table: K=8 times -------------------------------------------------------------------
    log.info("step 3: tables")
    rows = []
    for sz in sizes:
        cells = []
        for impl in impls:
            r = d[(d.side == sz) & (d.impl == impl)]
            cells.append(f"{r.total_ms_mean.iloc[0]:.2f}\\,$\\pm$\\,{r.total_ms_std.iloc[0]:.2f}" if len(r) else "--")
        rows.append(f"{sz}$^2$ & " + " & ".join(cells) + " \\\\")
    sp_rows = []
    for sz in sizes:
        cells = []
        for impl in impls[1:]:
            r = d[(d.side == sz) & (d.impl == impl)]
            cells.append(f"{r.speedup_total.iloc[0]:.1f} / {r.speedup_compute.iloc[0]:.1f}" if len(r) else "--")
        sp_rows.append(f"{sz}$^2$ & -- & " + " & ".join(cells) + " \\\\")
    head = " & ".join(LABEL[i].replace("GPU ", "") for i in impls)
    (tabs / "tab_times.tex").write_text(
        "\\begin{table*}[t]\n\\centering\n"
        f"\\caption{{Total time (mean\\,$\\pm$\\,std of {int(d.runs.iloc[0])} runs, ms) and speedup over the "
        f"sequential CPU (total\\,/\\,compute-only), K\\,=\\,{K}, {int(d.iters.iloc[0])} iterations. GPU total time "
        "includes allocation, all transfers and the host-side centroid update.}\n\\label{tab:times}\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        f"\\begin{{tabular}}{{l{'r' * len(impls)}}}\n\\toprule\n"
        f"Image & {head} \\\\\n\\midrule\n"
        f"\\multicolumn{{{len(impls) + 1}}}{{l}}{{\\emph{{Total time [ms]}}}} \\\\\n" + "\n".join(rows) + "\n\\midrule\n"
        f"\\multicolumn{{{len(impls) + 1}}}{{l}}{{\\emph{{Speedup, total / compute-only [$\\times$]}}}} \\\\\n"
        + "\n".join(sp_rows) + "\n\\bottomrule\n\\end{tabular}\n\\end{table*}\n")
    log.info("  table tab_times.tex")

    # Speedup of the best GPU version for every size x K
    lines = []
    for sz in sizes:
        cells = []
        for k in ks:
            r = b[(b.side == sz) & (b.k == k) & (b.impl == "shared")]
            cells.append(f"{r.speedup_total.iloc[0]:.0f} / {r.speedup_compute.iloc[0]:.0f}" if len(r) else "--")
        lines.append(f"{sz}$^2$ & " + " & ".join(cells) + " \\\\")
    (tabs / "tab_speedup_k.tex").write_text(
        "\\begin{table}[t]\n\\centering\n"
        "\\caption{Speedup of GPU v2 over the sequential CPU for every size and K (total\\,/\\,compute-only).}\n"
        "\\label{tab:speedupk}\n"
        f"\\begin{{tabular}}{{l{'r' * len(ks)}}}\n\\toprule\n"
        "Image & " + " & ".join(f"K\\,=\\,{k}" for k in ks) + " \\\\\n\\midrule\n" + "\n".join(lines)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    log.info("  table tab_speedup_k.tex")

    # Profiler table
    prof = {v: ncu_metrics(p) for v in ["naive", "const", "shared", "soa"]
            for p in sorted((args.results / "profiling").glob(f"ncu_{v}_*_k*.txt"))[:1]}
    if prof:
        cols = [v for v in ["naive", "const", "shared", "soa"] if v in prof]
        spec = [("Duration under profiler [ms]", "duration_ms", "{:.2f}"),
                ("Global RED instructions (warp)", "red_inst", "int"),
                ("L2 RED sectors", "l2_red", "int"),
                ("Shared-mem. atomic wavefronts", "shared_atom", "int"),
                ("DRAM read [MB]", "dram_mb", "{:.1f}"),
                ("Memory throughput [\\%]", "mem_pct", "{:.1f}"),
                ("L1/TEX throughput [\\%]", "l1_pct", "{:.1f}"),
                ("DRAM throughput [\\%]", "dram_pct", "{:.1f}"),
                ("SM throughput [\\%]", "sm_pct", "{:.1f}"),
                ("L1/TEX hit rate [\\%]", "l1_hit", "{:.1f}"),
                ("Achieved occupancy [\\%]", "occ_pct", "{:.1f}")]
        body = []
        for name, key, f in spec:
            vals = []
            for v in cols:
                x = prof[v].get(key)
                vals.append("--" if x is None else fmt_int(x) if f == "int" else f.format(x))
            body.append(f"{name} & " + " & ".join(vals) + " \\\\")
        m = re.search(r"_(\d+)_k(\d+)\.txt$", str(next((args.results / "profiling").glob("ncu_*_k*.txt"))))
        (tabs / "tab_ncu.tex").write_text(
            "\\begin{table}[t]\n\\centering\n"
            f"\\caption{{Nsight Compute metrics for one assignment-kernel launch ({m.group(1)}$^2$ image, "
            f"K\\,=\\,{m.group(2)}). Nsight Compute locks clocks and replays the kernel, so durations are longer "
            "than in normal runs; counts and ratios are what we compare.}\n\\label{tab:ncu}\n"
            "\\setlength{\\tabcolsep}{3pt}\n"
            f"\\resizebox{{\\columnwidth}}{{!}}{{%\n\\begin{{tabular}}{{l{'r' * len(cols)}}}\n\\toprule\n"
            "Metric & " + " & ".join(f"v{['naive', 'const', 'shared', 'soa'].index(v)} {v}" for v in cols)
            + " \\\\\n\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")
        log.info("  table tab_ncu.tex")

    # Correctness summary
    cpath = args.results / "correctness.csv"
    if cpath.exists():
        c = pd.read_csv(cpath)
        c = c[c.impl != "cpu"]
        (tabs / "correctness_summary.tex").write_text(
            f"% generated: {len(c)} implementation runs checked\n"
            f"\\newcommand{{\\CorrRuns}}{{{len(c)}}}\n"
            f"\\newcommand{{\\CorrPass}}{{{int((c.verified == 'PASS').sum())}}}\n"
            f"\\newcommand{{\\CorrMinMatch}}{{{c.label_match_pct.min():.4g}}}\n"
            f"\\newcommand{{\\CorrMaxCentroid}}{{{c.max_centroid_diff.max():.3g}}}\n"
            f"\\newcommand{{\\CorrMaxPixel}}{{{int(c.max_pixel_diff.max())}}}\n")
        log.info("  macros correctness_summary.tex")

    log.info("done: %s and %s", figs, tabs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
