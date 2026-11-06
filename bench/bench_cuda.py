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
host<->device copies of every iteration), "Overhead time" (context creation,
kernel loading, device allocation, once per run), "Total time" (their sum),
and the time spent in "Copy" (per iteration) and "Kernel" (launch + rollouts).

Metrics, for each line and each M:
  wall-clock time           T
  throughput                rollouts / T                (rollouts/s)
  throughput incl. overhead rollouts / Total time
  iterations/s              tree iterations / T
  relative speedup          S(M) = throughput(M) / throughput(M_min)
                            (ideal: M / M_min, same time per iteration)
  relative efficiency       E(M) = S(M) / (M / M_min)
  serial share              (selection + backpropagation time) / T: the part
                            done by the host while the GPU waits
  copy share                copy time / T: overhead of every iteration
  overhead                  one-off overhead time, in the table

Plots (x axis: M and blocks, log scale): cuda_time, cuda_throughput,
cuda_throughput_total, cuda_iterations, cuda_speedup, cuda_efficiency,
cuda_serial_share, cuda_copy_share (.png).
Summary plots, with at least two lines only (x axis: the parameter that
varies, K or board; one line for each of the two largest M):
cuda_by_<param>_throughput, cuda_by_<param>_iterations, cuda_by_<param>_serial,
cuda_by_<param>_copy (.png).

Before the measures, the first configuration is run once, untimed: the first
run after compiling also compiles the GPU code for your GPU.

Example:
  ./bench/bench_cuda.py ./cuda-mcts --out-dir results/cuda-M
  ./bench/bench_cuda.py ./cuda-mcts --K 1 4 16 64 256 --out-dir results/cuda-K
  ./bench/bench_cuda.py ./cuda-mcts ./cuda-mcts-8x9 ./cuda-mcts-10x11 --out-dir results/cuda-board
"""

import argparse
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
            "backprop": grab("Backpropagation time"), "copy": grab("Copy time"),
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
                   f"{'total [s]':>10} {'copy [s]':>9} {'kernel [s]':>10} {'rollouts/s':>12} {'incl. ovh':>12} "
                   f"{'iters/s':>10} {'S(M)':>7} {'E(M)':>6} {'serial':>7} {'copy':>6}")
        for r in ln["rows"]:
            out.append(f"{r['m']:>7} {r['blocks']:>6} {r['iterations']:>7} {r['time']:>9.3f} {r['spread']:>7.3f} "
                       f"{r['overhead']:>13.3f} {r['total']:>10.3f} {r['copy']:>9.3f} {r['kernel']:>10.3f} "
                       f"{r['throughput']:>12.4e} {r['throughput_total']:>12.4e} {r['iters_s']:>10.1f} "
                       f"{r['speedup']:>7.2f} {r['efficiency']:>6.3f} {r['serial']:>7.3f} {r['copy_share']:>6.3f}")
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

    def fig(name, ylabel, key, log_y=False, y_top=None, ideal=False):
        f, ax = plt.subplots(figsize=(7.5, 4.6))
        ax.set_xscale("log", base=2)                # M grows by a factor of 4
        style(ax, "rollouts per iteration M  (blocks of 256 threads)", ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{m:,}\n({(m + BLKDIM - 1) // BLKDIM})" for m in x])
        ax.minorticks_off()
        if ideal:
            ax.plot(x, [m / x[0] for m in x], "--", color=INK2, linewidth=1.2, label="ideal")
        for ln, color in zip(lines, COLORS):
            ax.plot([r["m"] for r in ln["rows"]], [r[key] for r in ln["rows"]], "-o",
                    color=color, linewidth=2.2, markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=ln["label"])
        if log_y:                               # values span several orders of magnitude
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, y_top)
        ax.legend(frameon=False, loc="best")
        save(f, out_dir, name, plt)

    fig("cuda_time", "wall-clock time T [s]", "time", log_y=True)
    fig("cuda_throughput", "throughput [rollouts/s]", "throughput", log_y=True)
    fig("cuda_throughput_total", "throughput incl. overhead [rollouts/s]", "throughput_total", log_y=True)
    fig("cuda_iterations", "tree iterations/s", "iters_s", log_y=True)
    fig("cuda_speedup", "relative speedup S(M)", "speedup", log_y=True, ideal=True)
    fig("cuda_efficiency", "relative efficiency E(M)", "efficiency")   # can exceed 1
    fig("cuda_serial_share", "serial share of T", "serial", y_top=1.0)
    fig("cuda_copy_share", "copy share of T", "copy_share", y_top=1.0)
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
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, y_top)
        ax.legend(frameon=False, loc="best")
        save(f, out_dir, f"cuda_by_{dim}_{name}", plt)

    fig("throughput", "throughput", "throughput [rollouts/s]", log_y=True)
    fig("iterations", "iters_s", "tree iterations/s", log_y=True)
    fig("serial", "serial", "serial share of T", y_top=1.0)
    fig("copy", "copy_share", "copy share of T", y_top=1.0)


def main():
    ap = argparse.ArgumentParser(description="CUDA scaling",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("exe", nargs="+", help="compiled program(s), e.g. ./cuda-mcts")
    ap.add_argument("--K", type=int, nargs="+", default=[16], help="leaves per iteration")
    ap.add_argument("--M", type=int, nargs="+", default=[768, 3072, 12288, 49152, 196608],
                    help="rollouts per iteration")
    ap.add_argument("--rollouts", type=int, default=25165824, help="rollouts per search")
    ap.add_argument("--repeat", type=int, default=5, help="runs per configuration")
    ap.add_argument("--cpus", type=int, nargs="+", default=[0, 1, 2, 3], help="CPU cores to run on")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results" / "cuda"),
                    help="where to save metrics.txt and the plots")
    args = ap.parse_args()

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
    args.M.sort()                               # M_min first: reference of S(M), E(M)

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
                      "serial": (r["selection"] + r["backprop"]) / t if t else float("nan"),
                      "copy_share": r["copy"] / t if t else float("nan")})
            ref = ln["rows"][0] if ln["rows"] else r    # smallest M of this line
            r["speedup"] = r["throughput"] / ref["throughput"]
            r["efficiency"] = r["speedup"] / (m / ref["m"])
            print(f"board {r['board']:<6} K={k:<4} M={m:<7} T = {t:.3f} s  ({r['iterations']} iterations)")
            ln["rows"].append(r)
        ln["label"] = {"board": f"board {ln['board']}", "K": f"K = {k}"}[dim]
        lines.append(ln)

    text = (f"CUDA scaling: {', '.join(args.exe)}; one line per {dim}\n"
            f"throughput = rollouts / T; incl. overhead = rollouts / Total time; "
            f"serial = (selection + backpropagation) / T; copy = copy time / T; blocks = ceil(M / {BLKDIM})\n"
            f"S(M) = throughput(M) / throughput(M_min); E(M) = S(M) / (M / M_min); "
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
