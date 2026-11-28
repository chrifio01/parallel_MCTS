# Parallel MCTS for Connect Four (OpenMP and CUDA)

Monte Carlo Tree Search for Connect Four, parallelized with OpenMP on the CPU
and with CUDA on the GPU. Both versions share one design: every iteration
selects `K` leaves of the tree (with virtual loss) and runs `M` random
simulations from them in parallel (`M/K` per leaf). The serial algorithm is
the OpenMP version with 1 thread, `K = 1` and `M = 1`.

| File | Content |
|---|---|
| `mcts-serial.c` | original serial program (play against the computer) |
| `omp-mcts.c` | OpenMP version |
| `cuda-mcts.cu` | CUDA version |
| `hpc.h` | timing and CUDA error-check helpers |
| `bench/` | Python scripts that run the benchmarks and make the plots |
| `results/` | measured results (`metrics.txt`) and plots |

## Requirements

- Linux
- `make` and `gcc` with OpenMP support (C99)
- An NVIDIA GPU with the CUDA Toolkit (`nvcc`), for the CUDA version
- Python 3, for the benchmark scripts, with `matplotlib` for the plots
  (`pip install matplotlib`; without it the scripts still write the metrics)

The results in `results/` were measured with gcc 16.2.1, CUDA 13.5 and driver
620.70.06 on Fedora 44, with an AMD Ryzen AI 9 HX 370 and a GeForce RTX 4060
Laptop GPU.

## Build

```bash
make                      # mcts-serial, omp-mcts, cuda-mcts
make omp                  # only the OpenMP version (no CUDA needed)
make -B BENCH=1           # for the benchmarks: no CUDA error checks
make omp-mcts-8x9 cuda-mcts-8x9   # other board sizes, ROWSxCOLS
make clean
```

## Run

Play against the serial program:

```bash
./mcts-serial
```

Benchmark one configuration: `K` leaves per iteration, `M` simulations per
iteration (`K` must divide `M`), `ROLLOUTS` simulations per search. The program
searches 5 fixed positions and prints the times.

```bash
OMP_NUM_THREADS=24 OMP_PROC_BIND=close OMP_PLACES=cores ./omp-mcts 16 12288 25165824
./cuda-mcts 16 49152 25165824
OMP_NUM_THREADS=1 ./omp-mcts 1 1 1000000        # the serial algorithm
```

## Reproduce the results

Each script prints its options with `--help`. Build with `make -B BENCH=1`
(and the 8x9 and 10x11 versions) first. The OpenMP studies take a little more
than 1 hour, the CUDA ones about 20 minutes, the matches about 30 minutes.

```bash
R=25165824

# CUDA (5 runs per configuration; --cpus sets the cores the program runs on)
python3 bench/bench_cuda.py ./cuda-mcts --out-dir results/cuda-M
python3 bench/bench_cuda.py ./cuda-mcts --K 1 4 16 64 256 --out-dir results/cuda-K
python3 bench/bench_cuda.py ./cuda-mcts ./cuda-mcts-8x9 ./cuda-mcts-10x11 --out-dir results/cuda-board

# OpenMP (1 to 24 threads)
python3 bench/bench_omp.py ./omp-mcts --M 768 3072 12288 49152 196608 --rollouts $R --out-dir results/omp-M
python3 bench/bench_omp.py ./omp-mcts --K 1 4 16 64 256 --M 49152 --rollouts $R --out-dir results/omp-K
python3 bench/bench_omp.py ./omp-mcts ./omp-mcts-8x9 ./omp-mcts-10x11 --M 12288 --rollouts $R --out-dir results/omp-board

# Matches: 100 games per pair, at 10 and 100 ms per move
python3 bench/bench_match.py \
  --pair ./cuda-mcts:16:49152 ./omp-mcts@24:16:12288 \
  --pair ./cuda-mcts:16:49152 ./omp-mcts@1:1:1 \
  --pair ./omp-mcts@24:16:12288 ./omp-mcts@1:1:1 \
  --pair ./cuda-mcts:1:49152 ./cuda-mcts:16:49152 \
  --ms 10 100 --out-dir results/match

# OpenMP vs CUDA comparison (reads the results above, runs nothing)
python3 bench/bench_compare.py \
  --omp results/omp-M results/omp-K results/omp-board \
  --cuda results/cuda-M results/cuda-K results/cuda-board \
  --match results/match --out-dir results/compare
```

To redraw the plots from the saved metrics without running anything:

```bash
python3 bench/bench_omp.py --replot --out-dir results/omp-M
python3 bench/bench_cuda.py --replot --out-dir results/cuda-M
```

The default `--cpus 0 1 2 3` of `bench_cuda.py` are the fast cores of the CPU
used here; change them on another machine.
