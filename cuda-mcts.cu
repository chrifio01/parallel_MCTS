/****************************************************************************
 *
 * cuda-mcts.cu -- CUDA implementation of Monte Carlo Tree Search (MCTS)
 * for Connect 4.
 *
 * The serial MCTS (mcts-serial.c), on which this version is built, is
 * based on c4.c by jSwords91, "mcts-c: a pure C implementation of Monte
 * Carlo Tree Search", <https://github.com/jSwords91/mcts-c>.
 *
 * Parallel version: Christian Joseph Fiore (chrifio01), University of Bologna.
 *
 * --------------------------------------------------------------------------
 *
 * Parallel version of mcts-serial.c.
 * The tree stays on the host and is updated serially; the simulations
 * (rollouts) run on the GPU. Every iteration selects K leaves and runs M
 * rollouts in total (M/K per leaf):
 *   - K = 1: leaf parallelization, M rollouts from the same leaf;
 *   - K > 1: K different leaves, selected with virtual loss.
 *
 * Compile with:
 *
 *      nvcc -O2 cuda-mcts.cu -o cuda-mcts
 *
 * Run with:
 *
 *      ./cuda-mcts K M ROLLOUTS
 *      ./cuda-mcts serve K M MS       (engine for bench_match.py)
 *
 *      K         leaves selected per iteration
 *      M         rollouts per iteration (M/K per leaf)
 *      ROLLOUTS  rollouts per search (same work for every run)
 *      MS        milliseconds per move
 *
 * Example:
 *
 *      ./cuda-mcts 16 4096 1000000
 *
 * Compile-time options: -DROWS=r -DCOLS=c (board size, default 6x7),
 * -DVIRTUAL_LOSS=n (default 1), -DNO_CUDA_CHECK_ERROR (no error check
 * and device synchronization after each kernel, see hpc.h).
 *
 * Output: "Elapsed time" is the wall-clock time of the searches
 * from N_POSITIONS fixed positions (after one untimed warm-up search),
 * comparable with omp-mcts; it includes the host<->device copies of
 * every iteration. "Kernel time" is the time of the kernels (launch and
 * rollouts). "Overhead time" is everything the GPU version needs besides
 * the work of the algorithm, none of which exists in the OpenMP version:
 * the one-off setup of the GPU (context creation, kernel loading, device
 * memory allocation) plus the host<->device copies of every iteration.
 * "Total time" is the time of the whole run, searches and setup.
 *
 ****************************************************************************/

/* Enable POSIX extensions which are required for making function
   `clock_gettime()` (used in "hpc.h") visible. The following
   `#define` must come at the very beginning, before including
   anything else.
*/
#if _XOPEN_SOURCE < 600
#define _XOPEN_SOURCE 600
#endif

#include "hpc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <assert.h>
#include <limits.h>

// ----- CONFIGURATION -----
#ifndef ROWS
#define ROWS 6
#endif
#ifndef COLS
#define COLS 7
#endif
#ifndef VIRTUAL_LOSS
#define VIRTUAL_LOSS 1              // Virtual visits (lost) added to a selected path
#endif
#define EXPLORATION_PARAM 1.414     // sqrt(2) — balances exploration/exploitation
#define SEED 17                     // Seed of rand() (tree) and of the rollout streams
#define N_POSITIONS 5               // Positions searched by the benchmark
#define BLKDIM 256                  // Number of CUDA threads per block

/* The game logic runs both on the host (tree) and on the device
   (rollouts): the functions of the serial version are compiled for both
   with __host__ __device__. */
#define HD __host__ __device__

// ----- GAME STATE STRUCT -----
typedef struct {
    char board[ROWS][COLS];
    char currentPlayer;             // 'X' or 'O'
} GameState;

// ----- MCTS NODE STRUCT -----
typedef struct Node {
    GameState state;                // The board configuration at this node
    struct Node* parent;            // Parent in the tree
    struct Node** children;         // Dynamically allocated child array
    int childCount;
    int visitCount;                 // Includes virtual visits while a batch is pending
    double totalScore;              // Cumulative value from rollouts
    int winCount;                   // Convenience metric for debugging
    int* untriedMoves;              // Legal moves yet to be expanded
    int untriedMovesCount;
    int moveThatLedHere;            // Column index (0–6) that produced this state
    char playerJustMoved;           // Who played that move
} Node;

// ----- ENGINE -----
typedef struct {
    int n_leaves;                   // K: leaves selected per iteration
    int n_rollouts;                 // M: rollouts per iteration (M/K per leaf)
} Engine;

/* Statistics accumulated over all the searches. */
double time_selection;              // Selection + expansion [s]
double time_copy;                   // Host<->device copies [s]
double time_kernel;                 // Kernel launch + rollouts [s]
double time_backprop;               // Backpropagation [s]
long total_rollouts;
long total_iterations;
uint64_t n_batches;                 // Iterations so far: selects the rollout streams

/* Buffers allocated once (setup) and reused at every iteration. */
GameState *h_states, *d_states;     // [K] states of the selected leaves
int *h_results, *d_results;         // [3K] score, X wins, O wins of every leaf


/* A safe version of `malloc()` that aborts if memory allocation
   fails. */
void *safe_malloc(size_t size)
{
    void *result = malloc(size);
    assert(result != NULL);
    return result;
}


// ==========================================================
//                    GAME LOGIC HELPERS
// ==========================================================

GameState createInitialState() {
    GameState state;
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < COLS; c++)
            state.board[r][c] = ' ';
    state.currentPlayer = 'X';
    return state;
}

HD bool isFull(GameState state) {
    for (int c = 0; c < COLS; c++)
        if (state.board[0][c] == ' ')   // Pieces stack from the bottom: top row empty => column not full
            return false;
    return true;
}

HD bool isWinningLine(char a, char b, char c, char d) {
    return a != ' ' && a == b && b == c && c == d;
}

HD char getWinner(GameState state) {
    for (int r = 0; r < ROWS; r++)
        for (int c = 0; c < COLS; c++) {
            if (c + 3 < COLS && isWinningLine(state.board[r][c], state.board[r][c + 1],
                                              state.board[r][c + 2], state.board[r][c + 3]))
                return state.board[r][c];
            if (r + 3 < ROWS && isWinningLine(state.board[r][c], state.board[r + 1][c],
                                              state.board[r + 2][c], state.board[r + 3][c]))
                return state.board[r][c];
            if (r + 3 < ROWS && c + 3 < COLS && isWinningLine(state.board[r][c], state.board[r + 1][c + 1],
                                                              state.board[r + 2][c + 2], state.board[r + 3][c + 3]))
                return state.board[r][c];
            if (r + 3 < ROWS && c - 3 >= 0 && isWinningLine(state.board[r][c], state.board[r + 1][c - 1],
                                                            state.board[r + 2][c - 2], state.board[r + 3][c - 3]))
                return state.board[r][c];
        }
    return ' ';
}

HD bool isGameOver(GameState state) {
    return getWinner(state) != ' ' || isFull(state);
}

/* Changed from the serial version: the moves are written into an array
   of COLS elements given by the caller, instead of an array returned by
   malloc(). On the device, malloc() allocates from a small global heap
   shared by all the threads, which is slow; a local array of COLS ints
   stays in registers or in the thread's local memory. */
HD int getValidMoves(GameState state, int* moves) {
    int moveCount = 0;
    for (int c = 0; c < COLS; c++)
        if (state.board[0][c] == ' ')
            moves[moveCount++] = c;
    return moveCount;
}

HD bool applyMove(GameState* state, int col) {
    for (int r = ROWS - 1; r >= 0; r--) {
        if (state->board[r][col] == ' ') {
            state->board[r][col] = state->currentPlayer;
            state->currentPlayer = (state->currentPlayer == 'X') ? 'O' : 'X';
            return true;
        }
    }
    return false;
}


// ==========================================================
//                    RANDOM NUMBERS
// ==========================================================

/* rand() is not available on the device, so it is used only by the
   tree, on the host. The rollouts use SplitMix64 [Steele et al., OOPSLA
   2014], a counter-based generator: rollout j of iteration b gets its
   own stream, computed from (b, j) in a few instructions. No generator
   state has to be kept in device memory between launches, as it would
   for one stateful generator per thread (e.g. cuRAND XORWOW). */

/* Mixing function of SplitMix64. */
__device__ uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* Next number of the stream `state`. */
__device__ uint64_t nextRandom(uint64_t* state) {
    *state += 0x9E3779B97F4A7C15ULL;
    return mix64(*state);
}

/* Initial state of the stream of rollout j of iteration `batch`. */
__device__ uint64_t rolloutSeed(uint64_t batch, long j) {
    return mix64((SEED + batch) ^ mix64((uint64_t)j + 1));
}


// ==========================================================
//                 MCTS CORE FUNCTIONS
// ==========================================================

// ---------- NODE CREATION ----------
Node* createNode(GameState state, Node* parent, int moveThatLedHere) {
    Node* node = (Node*)safe_malloc(sizeof(Node));
    node->state = state;
    node->parent = parent;
    node->children = NULL;
    node->childCount = 0;
    node->visitCount = 0;
    node->totalScore = 0.0;
    node->winCount = 0;
    node->untriedMoves = (int*)safe_malloc(COLS * sizeof(int));
    node->untriedMovesCount = getValidMoves(state, node->untriedMoves);
    node->moveThatLedHere = moveThatLedHere;
    node->playerJustMoved = (state.currentPlayer == 'X') ? 'O' : 'X';
    return node;
}


// ---------- SELECTION ----------
// Traverses the tree until we reach a node with untried moves or a terminal state.
// Uses the UCB1 formula:  Q_i + c * sqrt( ln(N) / n_i )
// The counts include the virtual visits of the leaves already selected in this iteration.
Node* selectChild(Node* node) {
    Node* bestChild = NULL;
    double bestScore = -INFINITY;
    const double lnN = log((double)node->visitCount + 1.0);  // total visits of parent

    for (int i = 0; i < node->childCount; i++) {
        Node* child = node->children[i];

        // If a child is unvisited, pick it immediately (encourages exploration)
        if (child->visitCount == 0) {
            return child;
        }

        // Exploitation term: mean score from rollouts
        const double exploit = child->totalScore / (double)child->visitCount;
        // Exploration term: encourages visiting less explored nodes
        const double explore = EXPLORATION_PARAM * sqrt(lnN / (double)child->visitCount);

        const double score = exploit + explore;

        if (score > bestScore) {
            bestScore = score;
            bestChild = child;
        }
    }
    return bestChild;
}


// ---------- EXPANSION ----------
// Pick one untried move from the node, apply it, and create a child node.
// Runs on the host, serially.
Node* expandNode(Node* node) {
    if (node->untriedMovesCount == 0) return NULL;

    // Randomly choose an untried move
    int idx = rand() % node->untriedMovesCount;
    int move = node->untriedMoves[idx];

    // Remove chosen move from list
    node->untriedMoves[idx] = node->untriedMoves[node->untriedMovesCount - 1];
    node->untriedMovesCount--;

    // Apply move to create a new game state
    GameState newState = node->state;
    applyMove(&newState, move);

    // Create a new node and link it as a child
    Node* child = createNode(newState, node, move);
    node->children = (Node**)realloc(node->children, (node->childCount + 1) * sizeof(Node*));
    node->children[node->childCount++] = child;
    return child;
}


// ---------- VIRTUAL LOSS ----------
/* Same as omp-mcts.c: pretend that `vl` rollouts through the path from
   `node` to the root have already been played and lost, so that the
   next selections of the same iteration pick other leaves; removed,
   exactly, before the real results are added. */
void applyVirtualLoss(Node* node, int vl) {
    while (node) {
        node->visitCount += vl;
        node->totalScore -= vl;
        node = node->parent;
    }
}

void undoVirtualLoss(Node* node, int vl) {
    while (node) {
        node->visitCount -= vl;
        node->totalScore += vl;
        node = node->parent;
    }
}


// ---------- SIMULATION ----------
// From the newly expanded state, play random moves until the game ends.
// Return +1 if X wins, -1 if O wins, or 0 for draw.
// Changed from the serial version: random numbers from the stream `rng`
// (see rolloutSeed()) and moves in a local array (see getValidMoves()).
__device__ double simulateRandomPlayout(GameState state, uint64_t rng) {
    int validMoves[COLS];
    while (!isGameOver(state)) {
        int moveCount = getValidMoves(state, validMoves);
        if (moveCount == 0)
            break;
        int move = validMoves[nextRandom(&rng) % moveCount];
        applyMove(&state, move);
    }

    char winner = getWinner(state);
    if (winner == 'X') return 1.0;
    if (winner == 'O') return -1.0;
    return 0.0;
}

/* Data parallelism by rollout: the grid has one thread per rollout
   (gindex = j, 0 <= j < K * M/K); thread j plays rollout j from leaf
   j / perLeaf (same work as one iteration of the OpenMP loop).
   - The leaf states are only read.
   - results: score, X wins and O wins of each leaf. Each block adds to
     a private copy (local, in shared memory, zeroed at the start of the
     kernel); threads of the same block share it, so they use atomicAdd
     on shared memory. After __syncthreads() (the barrier) each block
     adds its copy to `results` with one atomicAdd per value: the
     equivalent of the OpenMP reduction. The results are integers, so
     the sums do not depend on the order. */
__global__ void simulate_kernel( const GameState *states, int *results,
                                 int n_leaves, int perLeaf, uint64_t batch )
{
    extern __shared__ int local[];                  // 3 * n_leaves ints
    const int lindex = threadIdx.x;                 // local thread index
    const long gindex = threadIdx.x + (long)blockIdx.x * blockDim.x;   // global index: rollout j

    // zero the block-local sums
    for (int k = lindex; k < 3 * n_leaves; k += blockDim.x)
        local[k] = 0;
    __syncthreads();

    if (gindex < (long)n_leaves * perLeaf) {
        const int k = gindex / perLeaf;
        const double result = simulateRandomPlayout(states[k], rolloutSeed(batch, gindex));
        atomicAdd(&local[k], (int)result);
        if (result == 1.0) atomicAdd(&local[n_leaves + k], 1);
        if (result == -1.0) atomicAdd(&local[2 * n_leaves + k], 1);
    }
    __syncthreads();                                // barrier

    // merge the block sums into the global ones
    for (int k = lindex; k < 3 * n_leaves; k += blockDim.x)
        if (local[k] != 0)
            atomicAdd(&results[k], local[k]);
}


// ---------- BACKPROPAGATION ----------
// Propagate the results of n rollouts from the same leaf up the tree, at once.
// `score` is their sum from X's point of view; xWins and oWins count the wins.
// The sign of the score is flipped at each level depending on who just moved.
void backpropagate(Node* node, int n, double score, int xWins, int oWins) {
    while (node) {
        node->visitCount += n;
        // Flip perspective: a win for X is a loss for O and vice versa.
        node->totalScore += (node->playerJustMoved == 'X') ? score : -score;
        node->winCount += (node->playerJustMoved == 'X') ? xWins : oWins;
        node = node->parent;
    }
}


// ---------- MEMORY CLEANUP ----------
void freeNode(Node* node) {
    if (!node) return;
    for (int i = 0; i < node->childCount; i++)
        freeNode(node->children[i]);
    free(node->children);
    free(node->untriedMoves);
    free(node);
}


// ---------- MAIN MCTS LOOP ----------
// Run iterations of (selection -> expansion -> simulation -> backpropagation)
// until `budget` rollouts are done or the time `deadline` is reached, and return
// the move with the highest visit count.
int getBestMove(GameState state, const Engine* e, long budget, double deadline) {
    Node* root = createNode(state, NULL, -1);

    const int n_leaves = e->n_leaves;
    const int per_leaf = e->n_rollouts / n_leaves;
    const long total = (long)n_leaves * per_leaf;        // rollouts per iteration
    const int vl = (n_leaves > 1) ? VIRTUAL_LOSS : 0;   // K = 1: nothing to spread
    const int n_blocks = (total + BLKDIM - 1) / BLKDIM; // rounded up to cover every rollout
    const size_t shmem = 3 * n_leaves * sizeof(int);    // block-local sums
    Node** leaves = (Node**)safe_malloc(n_leaves * sizeof(*leaves));
    long rollouts = 0;
    bool stop = false;

    /* Every iteration has the same three phases as omp-mcts.c; the
       barriers are the end of the kernel and the blocking copies. */
    while (!stop) {
        // (1) SELECTION + (2) EXPANSION, K times, with virtual loss in between
        const double t0 = hpc_gettime();
        for (int k = 0; k < n_leaves; k++) {
            Node* node = root;
            while (node->untriedMovesCount == 0 &&
                   node->childCount > 0 &&
                   !isGameOver(node->state))
                node = selectChild(node);
            if (!isGameOver(node->state) && node->untriedMovesCount > 0)
                node = expandNode(node);
            applyVirtualLoss(node, vl);
            leaves[k] = node;
            h_states[k] = node->state;
        }
        n_batches++;
        const double t1 = hpc_gettime();
        time_selection += t1 - t0;

        // (3) SIMULATION: play out to the end randomly
        /* Only the K leaf states go to the device, and only 3K integers
           come back: the tree never leaves the host. */
        cudaSafeCall( cudaMemcpy(d_states, h_states, n_leaves * sizeof(*d_states), cudaMemcpyHostToDevice) );
        cudaSafeCall( cudaMemset(d_results, 0, 3 * n_leaves * sizeof(*d_results)) );
        const double t_launch = hpc_gettime();
        simulate_kernel<<<n_blocks, BLKDIM, shmem>>>(d_states, d_results, n_leaves, per_leaf, n_batches);
        cudaCheckError();
        cudaSafeCall( cudaDeviceSynchronize() );        // the kernel runs asynchronously: wait for it
        const double t_done = hpc_gettime();
        cudaSafeCall( cudaMemcpy(h_results, d_results, 3 * n_leaves * sizeof(*h_results), cudaMemcpyDeviceToHost) );
        const double t2 = hpc_gettime();
        time_copy += (t_launch - t1) + (t2 - t_done);
        time_kernel += t_done - t_launch;

        // (4) BACKPROPAGATION: remove the virtual loss, add the real results
        for (int k = 0; k < n_leaves; k++) {
            undoVirtualLoss(leaves[k], vl);
            backpropagate(leaves[k], per_leaf, h_results[k], h_results[n_leaves + k], h_results[2 * n_leaves + k]);
        }
        const double t3 = hpc_gettime();
        time_backprop += t3 - t2;
        total_iterations++;
        rollouts += total;
        stop = (rollouts >= budget || t3 >= deadline);
    }
    total_rollouts += rollouts;

    /* Every rollout reached the root, and no virtual loss is left. */
    assert(root->visitCount == rollouts);

    // Final decision: choose the move with the most visits (robust criterion)
    Node* bestChild = NULL;
    int bestVisits = -1;
    for (int i = 0; i < root->childCount; i++) {
        Node* c = root->children[i];
        if (c->visitCount > bestVisits) {
            bestVisits = c->visitCount;
            bestChild = c;
        }
    }

    int bestMove = bestChild ? bestChild->moveThatLedHere : -1;
    if (bestMove == -1) {
        // Fallback: random valid move (shouldn't happen often)
        int validMoves[COLS];
        int moveCount = getValidMoves(state, validMoves);
        if (moveCount > 0)
            bestMove = validMoves[rand() % moveCount];
    }

    free(leaves);
    freeNode(root);
    return bestMove;
}


// ==========================================================
//                    BENCHMARK
// ==========================================================

/* A non-terminal position reached with `plies` random moves. */
GameState randomPosition(int plies) {
    while (1) {
        GameState state = createInitialState();
        bool ok = true;
        for (int i = 0; i < plies && ok; i++) {
            int validMoves[COLS];
            int moveCount = getValidMoves(state, validMoves);
            applyMove(&state, validMoves[rand() % moveCount]);
            ok = !isGameOver(state);
        }
        if (ok) return state;
    }
}

/* Search N_POSITIONS fixed positions with `budget` rollouts each, after
   one untimed warm-up search (same as omp-mcts.c). */
void benchmark(const Engine* e, long budget, double setup) {
    GameState positions[N_POSITIONS];
    positions[0] = createInitialState();
    for (int p = 1; p < N_POSITIONS; p++)
        positions[p] = randomPosition(4 + 2 * p);

    getBestMove(positions[0], e, budget, INFINITY);     // warm-up
    time_selection = time_copy = time_kernel = time_backprop = 0.0;
    total_rollouts = total_iterations = 0;

    printf("Main loop starts\n\n");
    const double tstart = hpc_gettime();
    for (int p = 0; p < N_POSITIONS; p++) {
        const double t0 = hpc_gettime();
        const int move = getBestMove(positions[p], e, budget, INFINITY);
        printf("Search %d, move = %d, time = %.3f\n", p, move + 1, hpc_gettime() - t0);
    }
    const double elapsed = hpc_gettime() - tstart;

    printf("\nMain loop completed\n");
    printf("Elapsed time %.3f\n", elapsed);             /* searches only, comparable with OpenMP */
    printf("Overhead time %.3f\n", setup + time_copy);  /* setup + copies */
    printf("Total time %.3f\n", elapsed + setup);       /* the whole run */
    printf("Selection time %.3f\n", time_selection);
    printf("Simulation time %.3f\n", time_copy + time_kernel);
    printf("Kernel time %.3f\n", time_kernel);
    printf("Backpropagation time %.3f\n", time_backprop);
    printf("Rollouts %ld\n", total_rollouts);
    printf("Iterations %ld\n\n", total_iterations);
}

// ==========================================================
//                    PLAY MODE (for bench_match.py)
// ==========================================================

/* Answer one position per line of stdin (the columns played so far,
   0-based and separated by spaces; an empty line is the empty board)
   with "move rollouts seconds". The first line printed is the board
   size. A search lasts `seconds`, checked at the end of every iteration. */
void serve(const Engine* e, double seconds) {
    char line[1024];

    printf("%dx%d\n", ROWS, COLS);
    fflush(stdout);
    while (fgets(line, sizeof(line), stdin)) {
        GameState state = createInitialState();
        for (char* tok = strtok(line, " \n"); tok; tok = strtok(NULL, " \n"))
            applyMove(&state, atoi(tok));
        const long done = total_rollouts;
        const double t0 = hpc_gettime();
        const int move = getBestMove(state, e, LONG_MAX, t0 + seconds);
        printf("%d %ld %.3f\n", move, total_rollouts - done, hpc_gettime() - t0);
        fflush(stdout);
    }
}

// ==========================================================
//                           MAIN
// ==========================================================
int main(int argc, char* argv[]) {
    const bool play = (argc == 5 && !strcmp(argv[1], "serve"));
    if (argc != 4 && !play) {
        fprintf(stderr, "Usage: %s K M ROLLOUTS\n"
                        "       %s serve K M MS\n", argv[0], argv[0]);
        return EXIT_FAILURE;
    }
    char** args = argv + play;

    srand(SEED); /* Deterministic initialization of the PRNG. */

    Engine e;
    e.n_leaves = atoi(args[1]);
    e.n_rollouts = atoi(args[2]);
    const long budget = atol(args[3]);        // or milliseconds per move
    if (e.n_leaves < 1 || e.n_rollouts < e.n_leaves || budget < 1) {
        fprintf(stderr, "FATAL: need K >= 1, M >= K and ROLLOUTS (or MS) >= 1\n");
        return EXIT_FAILURE;
    }

    if (!play) {
        printf("\nBoard............ %dx%d\n", ROWS, COLS);
        printf("Leaves (K)....... %d\n", e.n_leaves);
        printf("Rollouts/iter (M) %d (%d per leaf)\n", e.n_rollouts, e.n_rollouts / e.n_leaves);
        printf("Virtual loss..... %d\n", e.n_leaves > 1 ? VIRTUAL_LOSS : 0);
        printf("Rollouts/search.. %ld\n\n", budget);
    }

    /* Setup: the one-off part of the overhead, i.e. context creation
       and kernel loading (at the first CUDA call) and the allocation of
       the buffers. None of it exists in the OpenMP version. Kernels are loaded eagerly, at context creation, so that
       the searches do not pay for it at the first launch. */
    setenv("CUDA_MODULE_LOADING", "EAGER", 0);
    const double tsetup = hpc_gettime();
    cudaSafeCall( cudaMalloc((void**)&d_states, e.n_leaves * sizeof(*d_states)) );
    cudaSafeCall( cudaMalloc((void**)&d_results, 3 * e.n_leaves * sizeof(*d_results)) );
    h_states = (GameState*)safe_malloc(e.n_leaves * sizeof(*h_states));
    h_results = (int*)safe_malloc(3 * e.n_leaves * sizeof(*h_results));
    const double setup = hpc_gettime() - tsetup;

    if (play)
        serve(&e, budget / 1000.0);
    else
        benchmark(&e, budget, setup);

    cudaFree(d_states);
    cudaFree(d_results);
    free(h_states);
    free(h_results);

    return EXIT_SUCCESS;
}
