#!/usr/bin/env python3
"""
Play games between compiled engines and measure the win rate: the referee keeps
the board, asks each engine for its move (program mode "serve") and detects the
end of the game. Both engines have the same time per move and never search at
the same time, so they do not disturb each other.

Each pair plays GAMES games for every time per move. Games come in couples: a
random opening of 2 moves, played once with each engine moving first after it.

Usage:
  ./bench/bench_match.py --pair A B [--pair A B ...] [--ms MS [MS ...]]
                         [--games G] [--cpus C [C ...]] [--out-dir DIR]

  --pair     two engines, written as EXE[@T]:K:M, e.g. ./cuda-mcts:16:49152
             or ./omp-mcts@24:16:12288 (T = OpenMP threads, default 24).
             The serial engine is ./omp-mcts@1:1:1
  --ms       milliseconds per move (default 10 100)
  --games    games per pair and per time (even, default 100)
  --cpus     CPU cores of the CUDA engines (default 0 1 2 3)
  --out-dir  where to save match_metrics.txt (default: bench/results/match)

Metrics, from the point of view of engine A:
  score          (wins + draws/2) / games, with its 95% Wilson interval
  rollouts/move  mean rollouts per move of each engine
  ms/move        mean time per move of each engine: a search stops at the end
                 of an iteration, so with a large M it can exceed the time given

Time: a game lasts about 40 moves, e.g. 100 games at 100 ms are about 7 minutes.

Example:
  ./bench/bench_match.py --pair ./cuda-mcts:16:49152 ./omp-mcts@24:16:12288 \\
                         --pair ./cuda-mcts:16:49152 ./omp-mcts@1:1:1 --out-dir results/match
"""

import argparse
import math
import os
import random
import subprocess
from pathlib import Path

OPENING_PLIES = 2
SEED = 17


class Engine:
    """A running program in "serve" mode."""

    def __init__(self, spec, ms, cpus):
        exe_t, k, m = spec.rsplit(":", 2)
        exe, _, t = exe_t.partition("@")
        self.gpu = "cuda" in Path(exe).name
        self.label = f"CUDA K={k} M={m}" if self.gpu else f"OpenMP p={t or 24} K={k} M={m}"
        env = dict(os.environ, OMP_NUM_THREADS=t or "24", OMP_PROC_BIND="close", OMP_PLACES="cores")
        pin = (lambda: os.sched_setaffinity(0, cpus)) if self.gpu else None
        self.proc = subprocess.Popen([os.path.abspath(exe), "serve", k, m, str(ms)], env=env, text=True,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, preexec_fn=pin)
        self.board = self.proc.stdout.readline().strip()
        self.rollouts = self.seconds = self.moves = 0
        self.ask([])                            # untimed warm-up
        self.rollouts = self.seconds = self.moves = 0

    def ask(self, moves):
        self.proc.stdin.write(" ".join(map(str, moves)) + "\n")
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline().split()
        if len(reply) != 3:
            raise SystemExit(f"{self.label} died (exit {self.proc.wait()}) after the moves {moves}")
        move, rollouts, seconds = reply
        self.rollouts += int(rollouts)
        self.seconds += float(seconds)
        self.moves += 1
        return int(move)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


class Board:
    def __init__(self, size):
        self.rows, self.cols = map(int, size.split("x"))
        self.grid = [[0] * self.cols for _ in range(self.rows)]     # row 0 is the bottom
        self.heights = [0] * self.cols
        self.moves = []

    def valid(self):
        return [c for c in range(self.cols) if self.heights[c] < self.rows]

    def play(self, col):
        """Play in `col`; return True if this move wins."""
        player = len(self.moves) % 2 + 1
        r = self.heights[col]
        self.grid[r][col] = player
        self.heights[col] += 1
        self.moves.append(col)
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            n = 1
            for s in (1, -1):
                y, x = r + s * dr, col + s * dc
                while 0 <= y < self.rows and 0 <= x < self.cols and self.grid[y][x] == player:
                    n += 1
                    y, x = y + s * dr, x + s * dc
            if n >= 4:
                return True
        return False


def opening(rng, size):
    """Moves of a random opening that does not end the game."""
    b = Board(size)
    for _ in range(OPENING_PLIES):
        b.play(rng.choice(b.valid()))
    return b.moves


def game(first, second, size, start):
    """Play from the opening `start`: return the winning engine, or None for a draw."""
    b = Board(size)
    for col in start:
        b.play(col)
    engines = (first, second)
    while b.valid():
        turn = engines[(len(b.moves) - len(start)) % 2]
        col = turn.ask(b.moves)
        if col not in b.valid():
            raise SystemExit(f"{turn.label} played the invalid column {col}")
        if b.play(col):
            return turn
    return None


def wilson(score, n, z=1.96):
    """95% Wilson interval of a proportion (draws count as half a win)."""
    d = 1 + z * z / n
    c = (score + z * z / (2 * n)) / d
    h = z * math.sqrt(score * (1 - score) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def match(spec_a, spec_b, ms, games, cpus, rng):
    a, b = Engine(spec_a, ms, cpus), Engine(spec_b, ms, cpus)
    if a.board != b.board:
        raise SystemExit(f"different boards: {a.board} and {b.board}")
    wins = draws = losses = 0
    for g in range(0, games, 2):
        start = opening(rng, a.board)
        for first, second in ((a, b), (b, a)):
            w = game(first, second, a.board, start)
            wins += w is a
            draws += w is None
            losses += w is b
        print(f"{a.label} vs {b.label}, {ms} ms: {g + 2}/{games} games, W {wins} D {draws} L {losses}", flush=True)
    a.close()
    b.close()
    score = (wins + draws / 2) / games
    lo, hi = wilson(score, games)
    return {"a": a.label, "b": b.label, "board": a.board, "ms": ms, "games": games, "wins": wins,
            "draws": draws, "losses": losses, "score": score, "lo": lo, "hi": hi,
            "rollouts_a": a.rollouts / a.moves, "rollouts_b": b.rollouts / b.moves,
            "ms_a": 1000 * a.seconds / a.moves, "ms_b": 1000 * b.seconds / b.moves}


FIELDS = ["a", "b", "board", "ms", "games", "wins", "draws", "losses", "score", "lo", "hi",
          "rollouts_a", "rollouts_b", "ms_a", "ms_b"]


def main():
    ap = argparse.ArgumentParser(description="Win rate between engines",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A", "B"),
                    help="two engines, EXE[@T]:K:M")
    ap.add_argument("--ms", type=int, nargs="+", default=[10, 100], help="milliseconds per move")
    ap.add_argument("--games", type=int, default=100, help="games per pair and per time (even)")
    ap.add_argument("--cpus", type=int, nargs="+", default=[0, 1, 2, 3], help="CPU cores of the CUDA engines")
    ap.add_argument("--out-dir", default=str(Path(__file__).parent / "results" / "match"),
                    help="where to save match_metrics.txt")
    args = ap.parse_args()
    if args.games % 2:
        raise SystemExit("--games must be even: every opening is played twice")

    rng = random.Random(SEED)
    rows = [match(a, b, ms, args.games, args.cpus, rng) for a, b in args.pair for ms in args.ms]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    text = " | ".join(FIELDS) + "\n"
    for r in rows:
        text += " | ".join(f"{r[f]:.3f}" if isinstance(r[f], float) else str(r[f]) for f in FIELDS) + "\n"
    (out_dir / "match_metrics.txt").write_text(text)
    print("\n" + text + f"\nmetrics: {out_dir / 'match_metrics.txt'}")


if __name__ == "__main__":
    main()
