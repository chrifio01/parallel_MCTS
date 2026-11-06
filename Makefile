CC      = gcc
NVCC    = nvcc
CFLAGS  = -std=c99 -Wall -Wpedantic -O2
NVFLAGS = -O2
LDLIBS  = -lm

# Benchmark mode: `make BENCH=1` disables the CUDA error checks. Use
# `make -B BENCH=1`: make does not rebuild when only the flags change.
ifdef BENCH
NVFLAGS += -DNO_CUDA_CHECK_ERROR
endif

EXES = mcts-serial omp-mcts cuda-mcts

.PHONY: all serial omp cuda clean

all: $(EXES)

serial: mcts-serial

omp: omp-mcts

cuda: cuda-mcts

mcts-serial: mcts-serial.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

omp-mcts: omp-mcts.c hpc.h
	$(CC) $(CFLAGS) -fopenmp $< -o $@ $(LDLIBS)

cuda-mcts: cuda-mcts.cu hpc.h
	$(NVCC) $(NVFLAGS) $< -o $@

# Other board sizes, ROWSxCOLS: e.g. `make omp-mcts-8x9 cuda-mcts-8x9`
board = -DROWS=$(word 1,$(subst x, ,$*)) -DCOLS=$(word 2,$(subst x, ,$*))

omp-mcts-%: omp-mcts.c hpc.h
	$(CC) $(CFLAGS) -fopenmp $(board) $< -o $@ $(LDLIBS)

cuda-mcts-%: cuda-mcts.cu hpc.h
	$(NVCC) $(NVFLAGS) $(board) $< -o $@

clean:
	rm -f $(EXES) omp-mcts-*x* cuda-mcts-*x* *.o
