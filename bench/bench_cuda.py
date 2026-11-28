#!/usr/bin/env python3
"""
CUDA scaling: run an already compiled cuda-mcts for every number of rollouts
per iteration M and plot the metrics.

On the GPU the number of processors is not chosen: M sets the grid, one thread
per rollout in blocks of 256 threads, so blocks = ceil(M / 256). M is therefore
the scaling axis (the x axis shows both M and the number of blocks); K only
decides how these rollouts are split among the leaves.

Every run searches the same N_POSITIONS positions with the same number of
rollouts per search, so it does the same work for every M. Every configuration
is run several times and the run with the median T is kept; the program is
pinned to the fast CPU cores, because the tree runs on one host thread.

Three studies, one line per value of the parameter that varies (at most one
of them may take several values; M is always the x axis):
  - M only, one line:            --K 16   (the default)
  - K, leaves per iteration:     --K 1 4 16 64 256
  - board size: several executables built with make cuda-mcts-8x9 ..., e.g.
    ./cuda-mcts ./cuda-mcts-8x9 ./cuda-mcts-10x11
    (a rollout is longer on a larger board: compare how each board scales
    with M, not the absolute throughput)

Usage:
  ./bench/bench_cuda.py EXE [EXE ...] [--K K [K ...]] [--M M [M ...]]
                        [--rollouts R] [--repeat N] [--cpus C [C ...]] [--out-dir DIR]

  EXE         compiled program(s), e.g. ./cuda-mcts
  --K         leaves per iteration (default 16; each K must divide every M)
  --M         rollouts per iteration (default 768 3072 12288 49152 196608:
              3, 12, 48, 192 and 768 blocks)
  --rollouts  rollouts per search (default 25165824: long enough for the
              3 decimals printed by the program)
  --repeat    runs per configuration (default 5)
  --cpus      CPU cores the program runs on (default 0 1 2 3, the Zen 5 cores
              of the Ryzen AI 9 HX 370)
  --out-dir   where to save metrics.txt and the plots (default: bench/results/cuda)

Each run is:  EXE K M R
The program prints "Elapsed time" T (searches only, including the
host<->device copies of every iteration), "Overhead time" (one-off setup +
copies of every iteration), "Total time" (the whole run) and "Kernel time"
(launch + rollouts).

Metrics, for each line and each M:
  wall-clock time           T
  throughput                rollouts / T                (rollouts/s)
  throughput incl. overhead rollouts / Total time
  iterations/s              tree iterations / T
  serial time               selection + backpropagation time [s]: the part
                            done by the host while the GPU waits
  overhead                  "Overhead time": everything the GPU version needs
                            besides the work of the algorithm [s], the one-off
                            setup plus the host<->device copies of every
                            iteration
  total time                the time of the whole run

Plots (x axis: M and blocks, log scale): cuda_time, cuda_throughput,
cuda_throughput_total, cuda_iterations, cuda_overhead (.png).
Summary plots, with at least two lines only (x axis: the parameter that
varies, K or board; one line for each of the two largest M):
cuda_by_<param>_throughput, cuda_by_<param>_iterations, cuda_by_<param>_overhead (.png).

Before the measures, the first configuration is run once, untimed: the first
run after compiling also compiles the GPU code for your GPU.

Example:
  ./bench/bench_cuda.py ./cuda-mcts --out-dir results/cuda-M
  ./bench/bench_cuda.py ./cuda-mcts --K 1 4 16 64 256 --out-dir results/cuda-K
  ./bench/bench_cuda.py ./cuda-mcts ./cuda-mcts-8x9 ./cuda-mcts-10x11 --out-dir results/cuda-board
"""

import argparse
import math
import os
import re
import statistics
import subprocess
from pathlib import Path

# Reference palette: one fixed color per line, in order (never cycled).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK2 = "#52514e"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
BLKDIM = 256                                    # threads per block in cuda-mcts.cu
MIN_TIME = 0.1                                  # below it, 3 decimals give > 1% error
MAX_SPREAD = 0.1                                # above it, the runs were disturbed

def tick_label(v, _):
    """Plain numbers (0.5, 20, 300) or a x 10^n for the large and small ones."""
    if 1e-3 <= v < 1e5:
        return f"{v:g}"
    e = math.floor(math.log10(v) + 1e-9)
    m = round(v / 10 ** e, 3)
    return rf"$10^{{{e}}}$" if m == 1 else rf"${m:g}\times10^{{{e}}}$"


def set_log_y(ax):
    """Log y axis with labels only on 1, 2, 5 per decade (or on every
    decade, if the values span many of them); the minor ticks have no
    label, so no two labels overlap. Call it after plotting."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    span = hi / lo
    subs = (1.0,) if span > 1e4 else (1.0, 2.0, 5.0) if span > 10 else (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
    ticks = [m * 10.0 ** e for e in range(math.floor(math.log10(lo)) - 1, math.ceil(math.log10(hi)) + 1)
             for m in subs]
    ax.set_ylim(max(t for t in ticks if t <= lo), min(t for t in ticks if t >= hi))   # a label at both ends
    ax.yaxis.set_major_formatter(FuncFormatter(tick_label))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(colors=INK2, length=3)


def legend_above(ax):
    """Legend above the plot area, so it never covers a line; it reads
    left to right, as many columns as the length of the labels allows."""
    handles, labels = ax.get_legend_handles_labels()
    longest = max(map(len, labels))
    ncol = min(len(labels), 3 if longest <= 22 else 2 if longest <= 40 else 1)
    order = [i for c in range(ncol) for i in range(c, len(labels), ncol)]   # matplotlib fills columns
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.02), ncol=ncol, borderaxespad=0, columnspacing=1.5)


def run(exe, k, m, rollouts):
    """Run the program; return the parsed output."""
    if os.path.isfile(exe):                 # "cuda-mcts" in the current folder, not in PATH
        exe = os.path.abspath(exe)
    out = subprocess.run([exe, str(k), str(m), str(rollouts)],
                         capture_output=True, text=True, check=True).stdout

    def grab(label, conv=float):
        m_ = re.search(rf"^{label}\s+(\S+)", out, re.M)
        if m_ is None:
            raise SystemExit(f"no '{label}' in the output of {exe}")
        return conv(m_.group(1))

    return {"time": grab("Elapsed time"), "overhead": grab("Overhead time"),
            "total": grab("Total time"), "selection": grab("Selection time"),
            "backprop": grab("Backpropagation time"),
            "kernel": grab("Kernel time"), "rollouts": grab("Rollouts", int),
            "iterations": grab("Iterations", int), "board": grab(r"Board\.*", str)}


def median_run(exe, k, m, rollouts, repeat):
    """Run the program `repeat` times; return the run with the median T."""
    runs = sorted((run(exe, k, m, rollouts) for _ in range(repeat)), key=lambda r: r["time"])
    r = runs[len(runs) // 2]
    r["spread"] = (runs[-1]["time"] - runs[0]["time"]) / statistics.median(x["time"] for x in runs)
    return r


def report(lines):
    out = []
    for ln in lines:
        out.append(f"\n{ln['label']}  (K = {ln['k']}, board {ln['board']}, "
                   f"rollouts/search {ln['rollouts']:,})")
        out.append(f"{'M':>7} {'blocks':>6} {'iters':>7} {'T [s]':>9} {'spread':>7} {'overhead [s]':>13} "
                   f"{'total [s]':>10} {'kernel [s]':>10} {'rollouts/s':>12} {'incl. ovh':>12} "
                   f"{'iters/s':>10} {'serial [s]':>10}")
        for r in ln["rows"]:
            out.append(f"{r['m']:>7} {r['blocks']:>6} {r['iterations']:>7} {r['time']:>9.3f} {r['spread']:>7.3f} "
                       f"{r['overhead']:>13.3f} {r['total']:>10.3f} {r['kernel']:>10.3f} "
                       f"{r['throughput']:>12.4e} {r['throughput_total']:>12.4e} {r['iters_s']:>10.1f} "
                       f"{r['serial']:>10.4f}")
    return "\n".join(out)


def style(ax, xlabel, ylabel):
    """Common look of every plot."""
    ax.figure.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlabel(xlabel, color=INK2, labelpad=6)
    ax.set_ylabel(ylabel, color=INK2, labelpad=6)
    ax.minorticks_off()
    ax.tick_params(colors=INK2, length=3)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def save(f, out_dir, name, plt):
    f.tight_layout()
    f.savefig(out_dir / f"{name}.png", dpi=150)
    plt.close(f)
    print(f"plot: {out_dir / (name + '.png')}")


def plot(lines, dim, out_dir):
    """Metrics as a function of M (and of the number of blocks)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("plots skipped: pip install --user matplotlib")
        return
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "legend.fontsize": 10})
    x = sorted({r["m"] for ln in lines for r in ln["rows"]})

    def fig(name, ylabel, key, log_y=False, y_top=None):
        f, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.set_xscale("log", base=2)                # M grows by a factor of 4
        style(ax, "rollouts per iteration M  (blocks of 256 threads)", ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m:,}\n({(m + BLKDIM - 1) // BLKDIM})" for m in x])
        ax.minorticks_off()
        for ln, color in zip(lines, COLORS):
            ax.plot([r["m"] for r in ln["rows"]], [r[key] for r in ln["rows"]], "-o",
                    color=color, linewidth=2.2, markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=ln["label"])
        if log_y:                               # values span several orders of magnitude
            set_log_y(ax)
        else:
            ax.set_ylim(0, y_top)
        legend_above(ax)
        save(f, out_dir, name, plt)

    fig("cuda_time", "wall-clock time T [s]", "time", log_y=True)
    fig("cuda_throughput", "throughput [rollouts/s]", "throughput", log_y=True)
    fig("cuda_throughput_total", "throughput incl. overhead [rollouts/s]", "throughput_total", log_y=True)
    fig("cuda_iterations", "tree iterations/s", "iters_s", log_y=True)
    fig("cuda_overhead", "overhead [s]", "overhead", log_y=True)
    if len(lines) > 1:
        summary(lines, dim, out_dir, plt, x[-2:])


def summary(lines, dim, out_dir, plt, ms):
    """Metrics at fixed M (the two largest) as a function of the parameter
    that varies (K or board): one line per M."""
    xlabel = {"K": "leaves per iteration K", "board": "board"}[dim]
    if dim == "board":                          # categorical: one tick per board, in order
        xs = list(range(len(lines)))
        ticks = [ln["board"] for ln in lines]
    else:
        xs = [ln["k"] for ln in lines]
        ticks = [str(k) for k in xs]
    log_x = dim != "board" and max(xs) / min(xs) > 32

    def fig(name, key, ylabel, log_y=False, y_top=None):
        f, ax = plt.subplots(figsize=(7.5, 4.6))
        if log_x:
            ax.set_xscale("log", base=2)
        style(ax, xlabel, ylabel)
        ax.set_xticks(xs)
        ax.set_xticklabels(ticks)
        ax.minorticks_off()
        for m, color in zip(ms, COLORS):
            pts = [(x, r[key]) for x, ln in zip(xs, lines) for r in ln["rows"] if r["m"] == m]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=color, linewidth=2.2,
                    markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5,
                    label=f"M = {m:,} ({(m + BLKDIM - 1) // BLKDIM} blocks)")
        if log_y:
            set_log_y(ax)
        else:
            ax.set_ylim(0, y_top)
        legend_above(ax)
        save(f, out_dir, f"cuda_by_{dim}_{name}", plt)

    fig("throughput", "throughput", "throughput [rollouts/s]", log_y=True)
    fig("iterations", "iters_s", "tree iterations/s", log_y=True)
    fig("overhead", "overhead", "overhead [s]", log_y=True)


LINE_HEAD = re.compile(r"^(.+?)  \(K = (\d+), board (\S+), rollouts/search ([\d,]+)\)")
COLUMNS = ("m", "blocks", "iterations", "time", "spread", "overhead", "total", "kernel",
           "throughput", "throughput_total", "iters_s", "serial")


def replot(out_dir):
    """Draw the plots again from out_dir/metrics.txt, without running anything."""
    text = (out_dir / "metrics.txt").read_text().splitlines()
    dim = text[0].split("one line per ")[1].strip()
    lines = []
    for s in text:
        h = LINE_HEAD.match(s)
        if h:
            lines.append({"label": h[1], "k": int(h[2]), "board": h[3],
                          "rollouts": int(h[4].replace(",", "")), "rows": []})
            continue
        cells = s.split()
        if lines and len(cells) == len(COLUMNS) and cells[0].isdigit():
            r = dict(zip(COLUMNS, map(float, cells)))
            r["m"] = int(r["m"])
            lines[-1]["rows"].append(r)
    plot(lines, dim, out_dir)


def main():
    ap = argparse.ArgumentParser(description="CUDA scaling",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("exe", nargs="*", help="compiled program(s), e.g. ./cuda-mcts")
    ap.add_argument("--K", type=int, nargs="+", default=[16], help="leaves per iteration")
    ap.add_argument("--M", type=int, nargs="+", default=[768, 3072, 12288, 49152, 196608],
                    help="rollouts per iteration")
    ap.add_argument("--rollouts", type=int, default=25165824, help="rollouts per search")
    ap.add_argument("--repeat", type=int, default=5, help="runs per configuration")
    ap.add_argument("--cpus", type=int, nargs="+", default=[0, 1, 2, 3], help="CPU cores to run on")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results" / "cuda"),
                    help="where to save metrics.txt and the plots")
    ap.add_argument("--replot", action="store_true",
                    help="only draw the plots again from the metrics in --out-dir")
    args = ap.parse_args()
    if args.replot:
        replot(Path(args.out_dir))
        return
    if not args.exe:
        ap.error("the following arguments are required: exe")

    # one line per value of the parameter that varies: board (executables) or K
    varying = [d for d, v in (("board", args.exe), ("K", args.K)) if len(v) > 1]
    if len(varying) > 1:
        raise SystemExit("board and K vary: only one of executables (board), --K may")
    dim = varying[0] if varying else "K"
    series = [(exe, k) for exe in args.exe for k in args.K]
    if len(series) > len(COLORS):
        raise SystemExit(f"{len(series)} lines: at most {len(COLORS)} (one color each)")
    for _, k in series:
        for m in args.M:
            if m % k:
                raise SystemExit(f"K = {k} does not divide M = {m}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    os.sched_setaffinity(0, args.cpus)          # inherited by the program
    args.M.sort()

    for exe in args.exe:                        # untimed warm-up, one per executable
        run(exe, args.K[0], max(args.M), max(args.M))

    lines = []
    for exe, k in series:
        ln = {"k": k, "rollouts": args.rollouts, "rows": []}
        for m in args.M:
            r = median_run(exe, k, m, args.rollouts, args.repeat)
            ln["board"] = r["board"]
            t = r["time"]
            r.update({"m": m, "blocks": (m + BLKDIM - 1) // BLKDIM,
                      "throughput": r["rollouts"] / t if t else float("nan"),
                      "throughput_total": r["rollouts"] / r["total"] if r["total"] else float("nan"),
                      "iters_s": r["iterations"] / t if t else float("nan"),
                      "serial": r["selection"] + r["backprop"]})
            print(f"board {r['board']:<6} K={k:<4} M={m:<7} T = {t:.3f} s  ({r['iterations']} iterations)")
            ln["rows"].append(r)
        ln["label"] = {"board": f"board {ln['board']}", "K": f"K = {k}"}[dim]
        lines.append(ln)

    text = (f"CUDA scaling: {', '.join(args.exe)}; one line per {dim}\n"
            f"throughput = rollouts / T; incl. overhead = rollouts / Total time; "
            f"serial = selection + backpropagation time [s]; blocks = ceil(M / {BLKDIM})\n"
            f"overhead = one-off setup (context, kernel loading, allocation) + copies of every iteration; "
            f"total = time of the whole run\n"
            f"spread = (max T - min T) / median T over {args.repeat} runs; pinned to CPUs {args.cpus}\n"
            f"{report(lines)}\n")
    short = [(ln["label"], r["m"]) for ln in lines for r in ln["rows"] if r["time"] < MIN_TIME]
    if short:
        text += (f"\nNOTE: T < {MIN_TIME} s for " + ", ".join(f"{l} M={m:,}" for l, m in short) +
                 ": the program prints 3 decimals, so the error is above 1%; increase --rollouts.\n")
    noisy = [(ln["label"], r["m"]) for ln in lines for r in ln["rows"] if r["spread"] > MAX_SPREAD]
    if noisy:
        text += (f"\nNOTE: spread > {MAX_SPREAD} for " + ", ".join(f"{l} M={m:,}" for l, m in noisy) +
                 ": the runs were disturbed, measure these points again.\n")
    (out_dir / "metrics.txt").write_text(text)
    print("\n" + text + f"\nmetrics: {out_dir / 'metrics.txt'}")
    plot(lines, dim, out_dir)


if __name__ == "__main__":
    main()
