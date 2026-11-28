#!/usr/bin/env python3
"""
OpenMP scaling: run an already compiled omp-mcts with
p = 1, 2, 4, 6, 8, ..., T threads (every 2) and plot the metrics.

Every run searches the same N_POSITIONS positions with the same number of
rollouts per search, so it does the same work for every p.

Three studies, one line per value of the parameter that varies (exactly one
of them may take several values):
  - M, rollouts per iteration:   --M 384 1536 6144 24576   (the default)
  - K, leaves per iteration:     --K 1 4 8 12 16 24 --M 1536
  - board size: several executables built with make omp-mcts-8x9 ..., e.g.
    ./omp-mcts ./omp-mcts-8x9 ./omp-mcts-10x11 --M 1536
    (a rollout is longer on a larger board: compare the boards by speedup and
    efficiency, each against its own T(1), not by throughput)

Usage:
  ./bench/bench_omp.py EXE [EXE ...] [--T T] [--K K [K ...]] [--M M [M ...]]
                       [--rollouts R] [--weak] [--out-dir DIR]

  EXE         compiled program(s), e.g. ./omp-mcts
  --T         maximum number of threads (default 24)
  --K         leaves per iteration (default 16; each K must divide every M)
  --M         rollouts per iteration (default 384 1536 6144 24576: 16, 64,
              256 and 1024 rollouts per thread at 24 threads)
  --rollouts  rollouts per search (default 786432)
  --weak      weak scaling instead: rollouts per search = R * p
  --out-dir   where to save metrics.txt and the plots (default: bench/results/omp)

Each run is:  OMP_NUM_THREADS=p OMP_PROC_BIND=close OMP_PLACES=cores EXE K M R
and T(p) is the "Elapsed time" printed by the program (searches only).

Metrics, for each line (T_serial = T(1), the program run with 1 thread):
  wall-clock time   T(p)
  speedup           S(p) = T(1) / T(p)
  efficiency        E(p) = T(1) / (p * T(p))
  overhead          O(p) = T(p) - T(1) / p     (estimated)
  throughput        rollouts / T(p)            (rollouts/s)
  serial time       selection + backpropagation time [s]: the part done by one thread
With --weak (R rollouts per thread): weak efficiency Ew(p) = T(1) / T(p).

Plots (x axis: threads p): omp_time, omp_speedup, omp_efficiency,
omp_overhead, omp_throughput (.png); with --weak:
omp_weak_time, omp_weak_efficiency, omp_weak_throughput. The plots mark where
SMT starts (more threads than physical cores).
Summary plots, strong scaling with at least two lines only (x axis: the
parameter that varies, M, K or board; one line for p = physical cores and one
for p = T): omp_by_<param>_speedup, omp_by_<param>_throughput (.png).

Example:
  ./bench/bench_omp.py ./omp-mcts --out-dir results/omp-M
  ./bench/bench_omp.py ./omp-mcts --K 1 4 8 12 16 24 --M 1536 --out-dir results/omp-K
  ./bench/bench_omp.py ./omp-mcts ./omp-mcts-8x9 ./omp-mcts-10x11 --M 1536 --out-dir results/omp-board
"""

import argparse
import os
import re
import subprocess
from pathlib import Path

# Reference palette: one fixed color per line, in order (never cycled).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, INK2 = "#0b0b0b", "#52514e"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"


def legend_above(ax):
    """Legend above the plot area, so it never covers a line; it reads
    left to right, as many columns as the length of the labels allows."""
    handles, labels = ax.get_legend_handles_labels()
    longest = max(map(len, labels))
    ncol = min(len(labels), 3 if longest <= 22 else 2 if longest <= 40 else 1)
    order = [i for c in range(ncol) for i in range(c, len(labels), ncol)]   # matplotlib fills columns
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, loc="lower left",
              bbox_to_anchor=(0, 1.02), ncol=ncol, borderaxespad=0, columnspacing=1.5)


def thread_list(t_max):
    """1, then every 2 threads (2, 4, 6, 8, ...) up to t_max (always included)."""
    ts = [1] + list(range(2, t_max + 1, 2))
    if ts[-1] != t_max:
        ts.append(t_max)
    return ts


def physical_cores():
    """Number of physical cores (from lscpu); beyond it, threads share a core (SMT)."""
    try:
        out = subprocess.run(["lscpu", "-p=CORE,SOCKET"], capture_output=True, text=True).stdout
        cores = {l for l in out.splitlines() if l and not l.startswith("#")}
        return len(cores) or os.cpu_count()
    except OSError:
        return os.cpu_count()


def run(exe, p, k, m, rollouts):
    """Run the program with p threads; return the parsed output.
    Threads are pinned, one per physical core: without it the OS moves them
    around and T(p) varies a lot from run to run."""
    env = dict(os.environ, OMP_NUM_THREADS=str(p), OMP_PROC_BIND="close", OMP_PLACES="cores")
    if os.path.isfile(exe):                 # "omp-mcts" in the current folder, not in PATH
        exe = os.path.abspath(exe)
    out = subprocess.run([exe, str(k), str(m), str(rollouts)],
                         env=env, capture_output=True, text=True, check=True).stdout

    def grab(label, conv=float):
        m_ = re.search(rf"^{label}\s+(\S+)", out, re.M)
        if m_ is None:
            raise SystemExit(f"no '{label}' in the output of {exe}")
        return conv(m_.group(1))

    return {"time": grab("Elapsed time"), "selection": grab("Selection time"),
            "backprop": grab("Backpropagation time"), "rollouts": grab("Rollouts", int), "board": grab(r"Board\.*", str)}


def report(lines, weak):
    out = []
    for ln in lines:
        out.append(f"\n{ln['label']}  (K = {ln['k']}, M = {ln['m']}, board {ln['board']}, "
                   f"rollouts/search {ln['rollouts']:,}{' per thread' if weak else ''})")
        if weak:
            out.append(f"{'p':>4} {'T(p) [s]':>10} {'weak eff.':>10} {'rollouts/s':>12}")
            for r in ln["rows"]:
                out.append(f"{r['p']:>4} {r['time']:>10.4f} {r['efficiency']:>10.3f} "
                           f"{r['throughput']:>12.4e}")
        else:
            out.append(f"{'p':>4} {'T(p) [s]':>10} {'speedup':>8} {'efficiency':>10} {'overhead [s]':>12} "
                       f"{'rollouts/s':>12} {'serial [s]':>10}")
            for r in ln["rows"]:
                out.append(f"{r['p']:>4} {r['time']:>10.4f} {r['speedup']:>8.3f} {r['efficiency']:>10.3f} "
                           f"{r['overhead']:>12.4f} {r['throughput']:>12.4e} {r['serial']:>10.4f}")
    return "\n".join(out)


def plot(lines, dim, out_dir, weak):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("plots skipped: pip install --user matplotlib")
        return
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "legend.fontsize": 10})
    x_all = sorted({r["p"] for ln in lines for r in ln["rows"]})
    phys = physical_cores()

    def fig(name, ylabel, key, ideal=None, ylim_bottom=0, ylim_top=None):
        f, ax = plt.subplots(figsize=(7.5, 4.6))
        f.patch.set_facecolor(SURFACE)
        ax.set_facecolor(SURFACE)
        ax.set_xlabel("threads p", color=INK2, labelpad=6)
        ax.set_ylabel(ylabel, color=INK2, labelpad=6)
        ax.set_xticks(x_all)
        ax.set_xlim(min(x_all) - 0.6, max(x_all) + 0.6)
        ax.tick_params(colors=INK2, length=3)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        if ideal is not None:
            ax.plot(x_all, ideal(x_all), "--", color=INK2, linewidth=1.3, zorder=2, label="ideal")
        for ln, color in zip(lines, COLORS):
            ax.plot([r["p"] for r in ln["rows"]], [r[key] for r in ln["rows"]], "-o",
                    color=color, linewidth=2.2, markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, zorder=3, label=ln["label"])
        if phys < max(x_all):               # right of this line, threads share a core
            ax.axvline(phys, color=INK, linestyle="-.", linewidth=1.4, zorder=5,
                       label=f"SMT starts ({phys} physical cores)")
        if ylim_bottom is not None:
            ax.set_ylim(bottom=ylim_bottom, top=ylim_top)
        legend_above(ax)
        f.tight_layout()
        f.savefig(out_dir / f"{name}.png", dpi=150)
        plt.close(f)
        print(f"plot: {out_dir / (name + '.png')}")

    if weak:
        fig("omp_weak_time", "wall-clock time [s]", "time")
        fig("omp_weak_efficiency", "weak efficiency", "efficiency", ideal=lambda x: [1] * len(x))
        fig("omp_weak_throughput", "throughput [rollouts/s]", "throughput")
        return
    min_overhead = min(r["overhead"] for ln in lines for r in ln["rows"])
    fig("omp_time", "wall-clock time [s]", "time")
    fig("omp_speedup", "speedup", "speedup", ideal=lambda x: x)
    fig("omp_efficiency", "efficiency", "efficiency", ideal=lambda x: [1] * len(x))
    fig("omp_overhead", "overhead [s]", "overhead", ylim_bottom=min(0, min_overhead * 1.1))
    fig("omp_throughput", "throughput [rollouts/s]", "throughput")
    if len(lines) > 1:
        summary(lines, dim, out_dir, plt, [p for p in (phys, max(x_all)) if p in x_all])


def summary(lines, dim, out_dir, plt, ps):
    """Metrics at fixed p (physical cores and T) as a function of the
    parameter that varies (M, K or board): one line per p."""
    xlabel = {"M": "rollouts per iteration M", "K": "leaves per iteration K", "board": "board"}[dim]
    if dim == "board":                          # categorical: one tick per board, in order
        xs = list(range(len(lines)))
        ticks = [ln["board"] for ln in lines]
    else:
        xs = [ln[dim.lower()] for ln in lines]
        ticks = [f"{x:,}" for x in xs]
    log_x = dim != "board" and max(xs) / min(xs) > 32

    def fig(key, ylabel, ylim_top=None):
        f, ax = plt.subplots(figsize=(7.5, 4.6))
        f.patch.set_facecolor(SURFACE)
        ax.set_facecolor(SURFACE)
        ax.set_xlabel(xlabel, color=INK2, labelpad=6)
        ax.set_ylabel(ylabel, color=INK2, labelpad=6)
        if log_x:
            ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(ticks)
        ax.minorticks_off()
        ax.tick_params(colors=INK2, length=3)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        y_max = 0
        for p, color in zip(ps, COLORS):
            ys = [next(r[key] for r in ln["rows"] if r["p"] == p) for ln in lines]
            y_max = max(y_max, max(ys))
            ax.plot(xs, ys, "-o", color=color, linewidth=2.2, markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=f"p = {p}")
        ax.set_ylim(bottom=0, top=ylim_top or 1.1 * y_max)     # room for the legend
        legend_above(ax)
        f.tight_layout()
        name = f"omp_by_{dim}_{key}"
        f.savefig(out_dir / f"{name}.png", dpi=150)
        plt.close(f)
        print(f"plot: {out_dir / (name + '.png')}")

    fig("speedup", "speedup")
    fig("throughput", "throughput [rollouts/s]")


LINE_HEAD = re.compile(r"^(.+?)  \(K = (\d+), M = (\d+), board (\S+), rollouts/search ([\d,]+)")


def replot(out_dir, weak):
    """Draw the plots again from the metrics file in out_dir, without running anything."""
    text = (out_dir / ("weak_metrics.txt" if weak else "metrics.txt")).read_text().splitlines()
    dim = text[0].split("one line per ")[1].strip()
    columns = ("p", "time", "efficiency", "throughput") if weak else \
              ("p", "time", "speedup", "efficiency", "overhead", "throughput", "serial")
    lines = []
    for s in text:
        h = LINE_HEAD.match(s)
        if h:
            lines.append({"label": h[1], "k": int(h[2]), "m": int(h[3]), "board": h[4],
                          "rollouts": int(h[5].replace(",", "")), "rows": []})
            continue
        cells = s.split()
        if lines and len(cells) == len(columns) and cells[0].isdigit():
            r = dict(zip(columns, map(float, cells)))
            r["p"] = int(r["p"])
            lines[-1]["rows"].append(r)
    plot(lines, dim, out_dir, weak)


def main():
    ap = argparse.ArgumentParser(description="OpenMP scaling",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("exe", nargs="*", help="compiled program(s), e.g. ./omp-mcts")
    ap.add_argument("--T", type=int, default=24, help="maximum number of threads")
    ap.add_argument("--K", type=int, nargs="+", default=[16], help="leaves per iteration")
    ap.add_argument("--M", type=int, nargs="+", default=[384, 1536, 6144, 24576],
                    help="rollouts per iteration")
    ap.add_argument("--rollouts", type=int, default=786432, help="rollouts per search")
    ap.add_argument("--weak", action="store_true", help="rollouts per search = R * p")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results" / "omp"),
                    help="where to save metrics.txt and the plots")
    ap.add_argument("--replot", action="store_true",
                    help="only draw the plots again from the metrics in --out-dir")
    args = ap.parse_args()
    if args.replot:
        replot(Path(args.out_dir), args.weak)
        return
    if not args.exe:
        ap.error("the following arguments are required: exe")

    # one line per value of the parameter that varies: board (executables), M or K
    varying = [d for d, v in (("board", args.exe), ("M", args.M), ("K", args.K)) if len(v) > 1]
    if len(varying) > 1:
        raise SystemExit(f"{' and '.join(varying)} vary: only one of executables (board), --M, --K may")
    dim = varying[0] if varying else "M"
    series = [(exe, m, k) for exe in args.exe for m in args.M for k in args.K]
    if len(series) > len(COLORS):
        raise SystemExit(f"{len(series)} lines: at most {len(COLORS)} (one color each)")
    for _, m, k in series:
        if m % k:
            raise SystemExit(f"K = {k} does not divide M = {m}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    for exe, m, k in series:
        ln = {"k": k, "m": m, "rollouts": args.rollouts, "rows": []}
        for p in thread_list(args.T):
            budget = args.rollouts * p if args.weak else args.rollouts
            res = run(exe, p, k, m, budget)
            ln["board"] = res["board"]
            print(f"board {res['board']:<6} K={k:<4} M={m:<7} p={p:<3} T(p) = {res['time']:.4f} s")
            ln["rows"].append({"p": p, "time": res["time"],
                               "throughput": res["rollouts"] / res["time"] if res["time"] else float("nan"),
                               "serial": res["selection"] + res["backprop"]})
        ln["label"] = {"board": f"board {ln['board']}", "M": f"M = {m:,}", "K": f"K = {k}"}[dim]
        t1 = ln["rows"][0]["time"]                   # T_serial = T(1)
        for r in ln["rows"]:
            p = r["p"]
            if args.weak:
                r["efficiency"] = t1 / r["time"] if r["time"] else float("nan")
            else:
                r["speedup"] = t1 / r["time"] if r["time"] else float("nan")
                r["efficiency"] = r["speedup"] / p
                r["overhead"] = r["time"] - t1 / p
        lines.append(ln)

    if args.weak:
        head = ("OpenMP weak scaling: rollouts per search = R * p; weak efficiency = T(1)/T(p)")
    else:
        head = ("T_serial = T(1); speedup = T(1)/T(p); efficiency = T(1)/(p*T(p)); "
                "overhead = T(p) - T(1)/p; serial = selection + backpropagation time [s]")
    text = (f"OpenMP scaling: {', '.join(args.exe)}; one line per {dim}\n{head}\n"
            f"{report(lines, args.weak)}\n")
    name = "weak_metrics.txt" if args.weak else "metrics.txt"
    (out_dir / name).write_text(text)
    print(text + f"\nmetrics: {out_dir / name}")
    plot(lines, dim, out_dir, args.weak)


if __name__ == "__main__":
    main()
