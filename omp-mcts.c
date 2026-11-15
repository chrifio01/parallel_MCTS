/****************************************************************************
 *
 * omp-mcts.c -- OpenMP implementation of Monte Carlo Tree Search (MCTS)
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
 * Parallel version of mcts-serial.c. The tree is updated by one thread;
 * the simulations (rollouts) are shared among all threads. Every
 * iteration selects K leaves and runs M rollouts in total (M/K per leaf):
 *   - K = 1: leaf parallelization, M rollouts from the same leaf;
 *   - K > 1: K different leaves, selected with virtual loss.
 * With 1 thread, K = 1 and M = 1 it is the serial algorithm.
 *
 * Compile with:
 *
 *      gcc -std=c99 -Wall -Wpedantic -O2 -fopenmp omp-mcts.c -o omp-mcts -lm
 *
 * Run with (the number of threads is set by OMP_NUM_THREADS):
 *
 *      OMP_NUM_THREADS=T ./omp-mcts K M ROLLOUTS
 *      OMP_NUM_THREADS=T ./omp-mcts serve K M MS       (engine for bench_match.py)
 *
 *      K         leaves selected per iteration
 *      M         rollouts per iteration (M/K per leaf)
 *      ROLLOUTS  rollouts per search (same work for every run)
 *      MS        milliseconds per move
 *
 * Example:
 *
 *      OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores ./omp-mcts 16 4096 1000000
 *
 * Compile-time options: -DROWS=r -DCOLS=c (board size, default 6x7),
 * -DVIRTUAL_LOSS=n (default 1), -DCHUNK=n (rollouts per chunk of the
 * dynamic schedule, default 16).
 *
 * Output: "Elapsed time" is the wall-clock time of the searches
 * from N_POSITIONS fixed positions (after one untimed warm-up search),
 * measured with hpc_gettime() (omp_get_wtime()); "Selection time",
 * "Simulation time" and "Backpropagation time" split it by phase.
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
#include <stdbool.h>
#include <math.h>
#include <assert.h>
#include <limits.h>
#include <omp.h>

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
#ifndef CHUNK
#define CHUNK 16                    // Rollouts per chunk of the dynamic schedule
#endif
#define EXPLORATION_PARAM 1.414     // sqrt(2) — balances exploration/exploitation
#define SEED 17                     // Seed of rand() (tree); the rollout seeds are drawn from it
#define N_POSITIONS 5               // Positions searched by the benchmark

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
double time_simulation;             // Rollouts [s]
double time_backprop;               // Backpropagation [s]
long total_rollouts;
long total_iterations;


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

bool isFull(GameState state) {
    for (int c = 0; c < COLS; c++)
        if (state.board[0][c] == ' ')   // Pieces stack from the bottom: top row empty => column not full
            return false;
    return true;
}

bool isWinningLine(char a, char b, char c, char d) {
    return a != ' ' && a == b && b == c && c == d;
}

char getWinner(GameState state) {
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

bool isGameOver(GameState state) {
    return getWinner(state) != ' ' || isFull(state);
}

int* getValidMoves(GameState state, int* moveCount) {
    int* moves = safe_malloc(COLS * sizeof(int));
    *moveCount = 0;
    for (int c = 0; c < COLS; c++)
        if (state.board[0][c] == ' ')
            moves[(*moveCount)++] = c;
    return moves;
}

bool applyMove(GameState* state, int col) {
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

/* Portable PRNG (splitmix64). Unlike rand(), whose sequence depends on
   the C library, it produces the same numbers on every platform. */
typedef struct {
    uint64_t state;
} rng_t;

uint64_t rng_next( rng_t *r )
{
    uint64_t z = (r->state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}


// ==========================================================
//                 MCTS CORE FUNCTIONS
// ==========================================================

// ---------- NODE CREATION ----------
Node* createNode(GameState state, Node* parent, int moveThatLedHere) {
    Node* node = safe_malloc(sizeof(Node));
    node->state = state;
    node->parent = parent;
    node->children = NULL;
    node->childCount = 0;
    node->visitCount = 0;
    node->totalScore = 0.0;
    node->winCount = 0;
    node->untriedMoves = getValidMoves(state, &node->untriedMovesCount);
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
// Called only by the tree thread (rand() is not thread-safe).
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
    node->children = realloc(node->children, (node->childCount + 1) * sizeof(Node*));
    node->children[node->childCount++] = child;
    return child;
}


// ---------- VIRTUAL LOSS ----------
/* Pretend that `vl` rollouts through the path from `node` to the root
   have already been played, and lost from the point of view of every
   node (the score is stored from the point of view of playerJustMoved,
   the player who chose the node). The next selections of the same
   iteration then see this path as worse and pick other leaves. The
   virtual loss is removed, exactly, before the real results are added
   (TreeP with virtual loss in Liu et al., "Watch the Unobserved", ICLR
   2020, Appendix E). */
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
// Changed from the serial version: rng_next(rng) instead of rand(), with
// the generator of the calling thread (see RANDOM NUMBERS).
double simulateRandomPlayout(GameState state, rng_t* rng) {
    while (!isGameOver(state)) {
        int moveCount = 0;
        int* validMoves = getValidMoves(state, &moveCount);
        if (moveCount == 0) {
            free(validMoves);
            break;
        }
        int move = validMoves[rng_next(rng) % moveCount];
        free(validMoves);
        applyMove(&state, move);
    }

    char winner = getWinner(state);
    if (winner == 'X') return 1.0;
    if (winner == 'O') return -1.0;
    return 0.0;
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


// ---------- PARALLEL SIMULATION ----------
/* Phase (3) of getBestMove: the K * per_leaf rollouts of one iteration,
   shared among the threads of the enclosing parallel region. Each thread adds
   to private copies of score, xWins and oWins (initialized to 0), and
   the reduction sums them at the end of the loop, so no atomic is
   needed; the results are integers, so the sums do not depend on the
   order. schedule(dynamic): the length of a rollout varies, and the
   cores are not equally fast (4 Zen 5 + 8 Zen 5c), so static blocks
   would leave the fast threads waiting at the barrier.
   The loop is in a function of its own because GCC allocates the
   private copies of a reduction over array sections on the stack of
   the enclosing function, at every execution of the `for`, and frees
   them only when that function returns. Inside the parallel region
   the stack would grow at every iteration of the search; here it is freed at every return. */
void simulateLeaves(Node** leaves, int n_leaves, int per_leaf,
                    int* score, int* xWins, int* oWins, rng_t* rng) {
    const long total = (long)n_leaves * per_leaf;
#pragma omp for schedule(dynamic, CHUNK) reduction(+:score[:n_leaves], xWins[:n_leaves], oWins[:n_leaves])
    for (long j = 0; j < total; j++) {
        const int k = j / per_leaf;
        const double result = simulateRandomPlayout(leaves[k]->state, rng);
        score[k] += (int)result;
        xWins[k] += (result == 1.0);
        oWins[k] += (result == -1.0);
    }
}


// ---------- MAIN MCTS LOOP ----------
// Run iterations of (selection -> expansion -> simulation -> backpropagation)
// until `budget` rollouts are done or the time `deadline` is reached, and return
// the move with the highest visit count.
int getBestMove(GameState state, const Engine* e, long budget, double deadline) {
    Node* root = createNode(state, NULL, -1);

    const int n_leaves = e->n_leaves;
    const int per_leaf = e->n_rollouts / n_leaves;
    const long total = (long)n_leaves * per_leaf;       // rollouts per iteration
    const int vl = (n_leaves > 1) ? VIRTUAL_LOSS : 0;   // K = 1: nothing to spread
    Node** leaves = safe_malloc(n_leaves * sizeof(*leaves));
    int* score = safe_malloc(n_leaves * sizeof(*score));    // sum of the results, X's view
    int* xWins = safe_malloc(n_leaves * sizeof(*xWins));
    int* oWins = safe_malloc(n_leaves * sizeof(*oWins));
    long rollouts = 0;
    bool stop = false;
    double tsim = 0.0;
    const unsigned int base_seed = rand();              // different rollouts at every search

    /* One parallel region for the whole search: the threads are created
       once, not at every iteration. Every iteration has three phases,
       separated by the implicit barriers of `single` and `for`:
       - (1)+(2) selection and expansion: `single`. The tree is changed
         by one thread at a time, so it needs no lock. The K leaves are
         selected one after the other, each with its virtual loss, so
         that every selection sees the previous ones.
       - (3) simulation: `for` over the K * M/K rollouts, with a
         reduction of the results (see simulateLeaves). The leaves are
         only read.
       - (4) backpropagation: `single`, like (1). It also decides whether
         to stop; the barrier at its end makes every thread see the same
         `stop`, so all of them leave the loop together.
       The generator of the rollouts (rng) is declared inside the region,
       so it is private: every thread keeps its own across all the
       iterations, on its own stack (no shared state, no false sharing).
       Its initial state is base_seed in the high 32 bits and the thread
       number in the low ones: a different starting point for each
       thread, and the mixing function of SplitMix64 makes the sequences
       of nearby states unrelated. */
#pragma omp parallel default(none) shared(root, leaves, score, xWins, oWins, n_leaves, per_leaf, total, vl, rollouts, stop, tsim, budget, deadline, base_seed, time_selection, time_simulation, time_backprop, total_iterations)
    {
        rng_t rng = { ((uint64_t)base_seed << 32) | (uint64_t)omp_get_thread_num() };

        while (1) {
            // (1) SELECTION + (2) EXPANSION, K times, with virtual loss in between
#pragma omp single
            {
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
                    score[k] = xWins[k] = oWins[k] = 0;
                }
                tsim = hpc_gettime();
                time_selection += tsim - t0;
            }
            // implicit barrier

            // (3) SIMULATION: play out to the end randomly
            simulateLeaves(leaves, n_leaves, per_leaf, score, xWins, oWins, &rng);
            // implicit barrier (at the end of the `for` in simulateLeaves)

            // (4) BACKPROPAGATION: remove the virtual loss, add the real results
#pragma omp single
            {
                const double t2 = hpc_gettime();
                time_simulation += t2 - tsim;
                for (int k = 0; k < n_leaves; k++) {
                    undoVirtualLoss(leaves[k], vl);
                    backpropagate(leaves[k], per_leaf, score[k], xWins[k], oWins[k]);
                }
                const double t3 = hpc_gettime();
                time_backprop += t3 - t2;
                total_iterations++;
                rollouts += total;
                stop = (rollouts >= budget || t3 >= deadline);
            }
            // implicit barrier

            if (stop) break;
        }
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
        int moveCount = 0;
        int* validMoves = getValidMoves(state, &moveCount);
        if (moveCount > 0)
            bestMove = validMoves[rand() % moveCount];
        free(validMoves);
    }

    free(leaves);
    free(score);
    free(xWins);
    free(oWins);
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
            int moveCount = 0;
            int* validMoves = getValidMoves(state, &moveCount);
            applyMove(&state, validMoves[rand() % moveCount]);
            free(validMoves);
            ok = !isGameOver(state);
        }
        if (ok) return state;
    }
}

/* Search N_POSITIONS fixed positions with `budget` rollouts each. The
   first search is repeated once, untimed, before the measure: it lets
   the cores reach their boost clock and the runtime create its threads. */
void benchmark(const Engine* e, long budget) {
    GameState positions[N_POSITIONS];
    positions[0] = createInitialState();
    for (int p = 1; p < N_POSITIONS; p++)
        positions[p] = randomPosition(4 + 2 * p);

    getBestMove(positions[0], e, budget, INFINITY);     // warm-up
    time_selection = time_simulation = time_backprop = 0.0;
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
    printf("Elapsed time %.3f\n", elapsed);
    printf("Selection time %.3f\n", time_selection);
    printf("Simulation time %.3f\n", time_simulation);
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

    if (play) {
        serve(&e, budget / 1000.0);
        return EXIT_SUCCESS;
    }

    printf("\nBoard............ %dx%d\n", ROWS, COLS);
    printf("Threads (T)...... %d\n", omp_get_max_threads());
    printf("Leaves (K)....... %d\n", e.n_leaves);
    printf("Rollouts/iter (M) %d (%d per leaf)\n", e.n_rollouts, e.n_rollouts / e.n_leaves);
    printf("Virtual loss..... %d\n", e.n_leaves > 1 ? VIRTUAL_LOSS : 0);
    printf("Rollouts/search.. %ld\n\n", budget);

    benchmark(&e, budget);

    return EXIT_SUCCESS;
}
