#!/usr/bin/env python3
"""
Compare OpenMP and CUDA using the results already produced by bench_omp.py,
bench_cuda.py and bench_match.py (their metrics files). Nothing is run.

Usage:
  ./bench/bench_compare.py --omp DIR [DIR ...] --cuda DIR [DIR ...]
                           [--match DIR] [--out-dir DIR]

  --omp      folders with an OpenMP metrics.txt  (e.g. results/omp-M results/omp-K)
  --cuda     folders with a CUDA metrics.txt     (e.g. results/cuda-M results/cuda-K)
  --match    folder with a match_metrics.txt     (optional, e.g. results/match)
  --out-dir  where to save compare_metrics.txt and the plots
             (default: bench/results/compare)

Only runs with the same board, K, M and rollouts per search are compared, so
bench_omp.py must be run with --rollouts equal to the CUDA one and with values
of M used by CUDA: the search depends on them, also the length of the rollouts.
OpenMP is taken with p = 1, 12, 24 threads and with the best p (fastest T(p));
"max p" is the largest p measured.

Three comparisons, each made when at least two values are in common:
  by M      (for one board and K)   plots compare_*
  by K      (for one board and M)   plots compare_by_K_*
  by board  (for one K and M)       plots compare_by_board_*

Metrics:
  CUDA speedup                 T_omp(p) / T_cuda
  CUDA speedup incl. overhead  T_omp(p) / total CUDA time (T_cuda + one-off setup)
  throughput                   rollouts / T, for CUDA and for each OpenMP p
  leaves/s                     throughput * K / M: how fast the tree grows
  scaling                      throughput relative to the first value of the
                               x axis, each platform against itself
  overhead                     OpenMP O(p) = T(p) - T(1)/p; CUDA one-off setup +
                               copies of every iteration [s]
  score                        with --match: win rate of engine A, per time per
                               move, with its 95% Wilson interval

Plots: compare_speedup, compare_speedup_total, compare_throughput,
compare_leaves, compare_scaling, compare_overhead; compare_by_<K|board>_speedup,
_throughput, _scaling, _overhead; compare_winrate (.png).

Example:
  ./bench/bench_compare.py --omp results/omp-M results/omp-K results/omp-board \\
      --cuda results/cuda-M results/cuda-K results/cuda-board \\
      --match results/match --out-dir results/compare
"""

import argparse
import math
import re
from pathlib import Path

REF_P = [1, 12, 24]                               # OpenMP reference thread counts
REF_COLORS = {1: "#2a78d6", 12: "#1baf7a", 24: "#eda100", "best": "#e87ba4"}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
CUDA_COLOR = "#eb6834"
OMP_COLOR = "#2a78d6"
INK2 = "#52514e"
SURFACE, GRID, AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
HEADER = re.compile(r"\(K = (\d+), (?:M = (\d+), )?board (\S+), rollouts/search ([\d,]+)")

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


# ---------------------------------------------------------------------------
# reading the metrics
# ---------------------------------------------------------------------------

def read_omp(dirs):
    """{(board, K, M, rollouts): {p: {"time", "overhead", "throughput"}}}."""
    data = {}
    for d in dirs:
        key = None
        for line in open(Path(d) / "metrics.txt"):
            h = HEADER.search(line)
            if h:
                key = (h.group(3), int(h.group(1)), int(h.group(2)), int(h.group(4).replace(",", "")))
                data[key] = {}
                continue
            cells = line.split()
            if key is not None and len(cells) == 7 and cells[0].isdigit():
                data[key][int(cells[0])] = {"time": float(cells[1]), "overhead": float(cells[4]),
                                            "throughput": float(cells[5])}
    if not data:
        raise SystemExit(f"no OpenMP results found in {dirs}")
    return data


def read_cuda(dirs):
    """{(board, K, M, rollouts): {"time", "overhead", "total", "throughput"}}."""
    data = {}
    for d in dirs:
        head = None
        for line in open(Path(d) / "metrics.txt"):
            h = HEADER.search(line)
            if h:
                head = (h.group(3), int(h.group(1)), int(h.group(4).replace(",", "")))
                continue
            cells = line.split()
            if head is not None and len(cells) == 12 and cells[0].isdigit():
                board, k, rollouts = head
                data[(board, k, int(cells[0]), rollouts)] = {
                    "time": float(cells[3]), "overhead": float(cells[5]), "total": float(cells[6]),
                    "throughput": float(cells[8])}
    if not data:
        raise SystemExit(f"no CUDA results found in {dirs}")
    return data


def read_match(d):
    lines = (Path(d) / "match_metrics.txt").read_text().splitlines()
    fields = [f.strip() for f in lines[0].split("|")]
    rows = []
    for line in lines[1:]:
        r = dict(zip(fields, (c.strip() for c in line.split("|"))))
        for f in fields:
            if f not in ("a", "b", "board"):
                r[f] = float(r[f])
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------

def make_row(key, o, c):
    """All the metrics of one configuration measured on both platforms."""
    board, k, m, rollouts = key
    best_p, max_p = min(o, key=lambda p: o[p]["time"]), max(o)
    refs = {p: o[p] for p in REF_P if p in o}
    refs["best"], refs["max"] = o[best_p], o[max_p]
    row = {"board": board, "k": k, "m": m, "rollouts": rollouts, "best_p": best_p, "max_p": max_p,
           "c": c, "cuda_leaves": c["throughput"] * k / m}
    for name, r in refs.items():
        row[f"time_{name}"] = r["time"]
        row[f"throughput_{name}"] = r["throughput"]
        row[f"leaves_{name}"] = r["throughput"] * k / m
        row[f"speedup_{name}"] = r["time"] / c["time"] if c["time"] else None
        row[f"speedup_total_{name}"] = r["time"] / c["total"] if c["total"] else None
    row["omp_overhead"] = refs["max"]["overhead"]
    return row


def groups(rows, axis):
    """Rows grouped by everything except `axis`, sorted along it; keep only the
    group with the most values (at least two)."""
    fixed = [f for f in ("board", "k", "m") if f != axis]
    by = {}
    for r in rows:
        by.setdefault(tuple(r[f] for f in fixed), []).append(r)
    if not by:
        return []
    best = max(by.values(), key=len)            # the first one, with ties
    area = lambda b: tuple(map(int, b.split("x")))
    return sorted(best, key=lambda r: area(r["board"]) if axis == "board" else r[axis]) if len(best) > 1 else []


def references(rows):
    """[(key, label)] of the OpenMP references to draw. If the best p is the
    same reference for every row, it is merged into that reference's label."""
    present = [p for p in REF_P if all(f"time_{p}" in r for r in rows)]
    best = {r["best_p"] for r in rows}
    merged = best.pop() if len(best) == 1 and next(iter(best)) in present else None
    refs = [(p, f"OpenMP {p} thread{'s' if p > 1 else ''}" + (" (= best)" if p == merged else ""))
            for p in present]
    if merged is None:
        per = ", ".join(str(r["best_p"]) for r in rows)        # in the order of the x axis
        refs.append(("best", f"OpenMP best p ({per})"))
    return refs


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def report(title, axis, rows, refs):
    f = lambda v, spec: "NA" if v is None else format(v, spec)
    r0 = rows[0]
    fixed = ", ".join(f"{n} = {r0[n.lower()]}" for n in ("board", "K", "M") if n.lower() != axis)
    out = [f"\n{title}  ({fixed}, rollouts/search {r0['rollouts']:,}; OpenMP max p = {r0['max_p']})"]
    head = f"{axis:>7} {'best p':>6} {'T_cuda':>8} {'ovh':>6}"
    for k, _ in refs:
        head += f" {'T_omp(' + str(k) + ')':>12} {'S(' + str(k) + ')':>9} {'S_tot(' + str(k) + ')':>11}"
    out.append(head)
    for r in rows:
        line = f"{r[axis]:>7} {r['best_p']:>6} {r['c']['time']:>8.3f} {r['c']['overhead']:>6.3f}"
        for k, _ in refs:
            line += (f" {r[f'time_{k}']:>12.3f} {f(r[f'speedup_{k}'], '.2f'):>9}"
                     f" {f(r[f'speedup_total_{k}'], '.2f'):>11}")
        out.append(line)
    out.append(f"{axis:>7} {'thr_cuda':>11} {'thr_omp':>11} {'leaves_cuda':>12} {'leaves_omp':>11} "
               f"{'O(p) [s]':>9} {'ovh_cuda':>9}")
    for r in rows:
        c = r["c"]
        out.append(f"{r[axis]:>7} {c['throughput']:>11.3e} {r['throughput_max']:>11.3e} "
                   f"{r['cuda_leaves']:>12.3e} {r['leaves_max']:>11.3e} {r['omp_overhead']:>9.3f} "
                   f"{c['overhead']:>9.3f}")
    return "\n".join(out)


def report_match(rows):
    out = ["\nWin rate of engine A, 95% Wilson interval"]
    for r in rows:
        out.append(f"{r['a']} vs {r['b']}, board {r['board']}, {r['ms']:.0f} ms/move, {r['games']:.0f} games: "
                   f"W {r['wins']:.0f} D {r['draws']:.0f} L {r['losses']:.0f}, score {r['score']:.3f} "
                   f"[{r['lo']:.3f}, {r['hi']:.3f}]; rollouts/move {r['rollouts_a']:.3g} vs {r['rollouts_b']:.3g}; "
                   f"ms/move {r['ms_a']:.1f} vs {r['ms_b']:.1f}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------

def load_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("plots skipped: pip install --user matplotlib")
        return None
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "legend.fontsize": 10})
    return plt


def figure(plt, out_dir, name, xlabel, ylabel, xs, ticks, series, log_x=False, log_y=False, hline=None,
           y_range=None):
    """series: [(label, ys, color)]; a point without a value is skipped. y_range
    (lo, hi): values the y axis must also cover, so that related plots share it."""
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
    if hline is not None:
        ax.axhline(hline[0], color=INK2, linestyle="--", linewidth=1.2, label=hline[1])
    for label, ys, color in series:
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=color, linewidth=2.2, markersize=7,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
    if y_range is not None:
        if log_y:
            ax.set_yscale("log")                # limits on the scale they will be drawn on
        lo, hi = ax.get_ylim()
        ax.set_ylim(min(lo, y_range[0]), max(hi, y_range[1]))
    if log_y:                                   # values span orders of magnitude
        set_log_y(ax)
    else:
        ax.set_ylim(bottom=0)
    legend_above(ax)
    f.tight_layout()
    f.savefig(out_dir / f"{name}.png", dpi=150)
    plt.close(f)
    print(f"plot: {out_dir / (name + '.png')}")


def plot_study(plt, out_dir, axis, rows, refs, speedup_range=None):
    """prefix compare_ (axis M) or compare_by_<axis>_ (K, board)."""
    prefix = "compare_" if axis == "m" else f"compare_by_{'K' if axis == 'k' else axis}_"
    xlabel = {"m": "rollouts per iteration M", "k": "leaves per iteration K", "board": "board"}[axis]
    if axis == "board":                         # categorical: one tick per board, in order
        xs = list(range(len(rows)))
        ticks = [r["board"] for r in rows]
        log_x = False
    else:
        xs = [r[axis] for r in rows]
        ticks = [f"{x:,}" for x in xs]
        log_x = max(xs) / min(xs) > 32
    p_max = rows[0]["max_p"]

    def fig(name, ylabel, series, log_y=False, hline=None, y_range=None):
        figure(plt, out_dir, prefix + name, xlabel, ylabel, xs, ticks, series, log_x, log_y, hline, y_range)

    even = (1, "CUDA = OpenMP")
    fig("speedup", "CUDA speedup", [(lb, [r[f"speedup_{k}"] for r in rows], REF_COLORS[k]) for k, lb in refs],
        log_y=True, hline=even, y_range=speedup_range)
    thr = [("CUDA", [r["c"]["throughput"] for r in rows], CUDA_COLOR)]
    thr += [(lb, [r[f"throughput_{k}"] for r in rows], REF_COLORS[k]) for k, lb in refs]
    fig("throughput", "throughput [rollouts/s]", thr, log_y=True)
    c0, o0 = rows[0]["c"]["throughput"], rows[0]["throughput_max"]
    fig("scaling", f"throughput relative to the first {xlabel.split()[-1]}",
        [("CUDA", [r["c"]["throughput"] / c0 for r in rows], CUDA_COLOR),
         (f"OpenMP {p_max} threads", [r["throughput_max"] / o0 for r in rows], OMP_COLOR)],
        log_y=True)
    fig("overhead", "overhead [s]",
        [("CUDA: setup + copies", [r["c"]["overhead"] for r in rows], CUDA_COLOR),
         (f"OpenMP {p_max} threads: O(p)", [r["omp_overhead"] for r in rows], OMP_COLOR)], log_y=True)
    if axis == "m":
        fig("speedup_total", "CUDA speedup incl. overhead",
            [(lb, [r[f"speedup_total_{k}"] for r in rows], REF_COLORS[k]) for k, lb in refs],
            log_y=True, hline=even, y_range=speedup_range)
        fig("leaves", "leaves selected per second",
            [("CUDA", [r["cuda_leaves"] for r in rows], CUDA_COLOR),
             (f"OpenMP {p_max} threads", [r["leaves_max"] for r in rows], OMP_COLOR)], log_y=True)


def plot_match(plt, out_dir, rows):
    """Score against the time per move, one line per pair."""
    pairs = list(dict.fromkeys((r["a"], r["b"]) for r in rows))
    if len(pairs) > len(COLORS):
        print(f"compare_winrate skipped: {len(pairs)} pairs, at most {len(COLORS)} (one color each)")
        return
    f, ax = plt.subplots(figsize=(7.5, 4.6))
    f.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlabel("time per move [ms]", color=INK2, labelpad=6)
    ax.set_ylabel("score of the first engine", color=INK2, labelpad=6)
    xs = sorted({r["ms"] for r in rows})
    ax.set_xscale("log")
    ax.set_xlim(min(xs) / 1.5, max(xs) * 1.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{x:g}" for x in xs])
    ax.minorticks_off()
    ax.tick_params(colors=INK2, length=3)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.axhline(0.5, color=INK2, linestyle="--", linewidth=1.2, label="even")
    for i, (pair, color) in enumerate(zip(pairs, COLORS)):
        rs = sorted((r for r in rows if (r["a"], r["b"]) == pair), key=lambda r: r["ms"])
        shift = 1.03 ** (i - (len(pairs) - 1) / 2)      # side by side, so the intervals do not overlap
        ys = [r["score"] for r in rs]
        err = [[y - r["lo"] for y, r in zip(ys, rs)], [r["hi"] - y for y, r in zip(ys, rs)]]
        ax.errorbar([r["ms"] * shift for r in rs], ys, yerr=err, fmt="-o", color=color, linewidth=2.2,
                    markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, capsize=3, elinewidth=1.2,
                    label=f"{pair[0]} vs {pair[1]}")
    ax.set_ylim(0, 1.0)
    legend_above(ax)
    f.tight_layout()
    f.savefig(out_dir / "compare_winrate.png", dpi=150)
    plt.close(f)
    print(f"plot: {out_dir / 'compare_winrate.png'}")


def main():
    ap = argparse.ArgumentParser(description="OpenMP vs CUDA comparison",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--omp", nargs="+", required=True, help="folders with an OpenMP metrics.txt")
    ap.add_argument("--cuda", nargs="+", required=True, help="folders with a CUDA metrics.txt")
    ap.add_argument("--match", help="folder with a match_metrics.txt")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results" / "compare"),
                    help="where to save compare_metrics.txt and the plots")
    args = ap.parse_args()

    omp, cuda = read_omp(args.omp), read_cuda(args.cuda)
    rows = [make_row(key, omp[key], cuda[key]) for key in sorted(set(omp) & set(cuda))]
    if not rows:
        raise SystemExit("no configuration in common (same board, K, M, rollouts): OpenMP has "
                         f"{sorted(omp)}, CUDA has {sorted(cuda)}")
    match = read_match(args.match) if args.match else []

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    studies = [(a, groups(rows, a)) for a in ("m", "k", "board")]
    studies = [(a, g, references(g)) for a, g in studies if g]
    if not studies and not match:
        raise SystemExit("nothing to compare: every study needs at least two values in common")

    text = (f"OpenMP vs CUDA: {', '.join(args.omp)} vs {', '.join(args.cuda)}\n"
            "S(p) = T_omp(p) / T_cuda; S_tot(p) = T_omp(p) / total CUDA time (T_cuda + one-off setup); "
            "ovh, ovh_cuda = CUDA overhead (one-off setup + copies); thr = rollouts/s; "
            "thr_omp, leaves_omp, O(p): OpenMP max p\n")
    titles = {"m": "By M", "k": "By K", "board": "By board"}
    for a, g, refs in studies:
        text += report(titles[a], a, g, refs) + "\n"
    if match:
        text += report_match(match) + "\n"
    (out_dir / "compare_metrics.txt").write_text(text)
    print(text + f"\nmetrics: {out_dir / 'compare_metrics.txt'}")

    plt = load_plt()
    if plt is None:
        return
    # one y range for the speedup plots of every study, so that they can be compared
    speedups = [r[f"{s}_{k}"] for _, g, refs in studies for r in g for k, _ in refs
                for s in ("speedup", "speedup_total") if r.get(f"{s}_{k}") is not None]
    speedup_range = (min(speedups), max(speedups)) if speedups else None
    for a, g, refs in studies:
        plot_study(plt, out_dir, a, g, refs, speedup_range)
    if match:
        plot_match(plt, out_dir, match)


if __name__ == "__main__":
    main()
