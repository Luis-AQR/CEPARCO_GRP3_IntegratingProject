/*
 * sw_cuda.cu - CUDA Smith-Waterman (anti-diagonal and tiled wavefront; Week 12 timing)
 * CEPARCO Integrating Project, Group 3
 *
 * This file implements the GPU version of the Smith-Waterman algorithm.
 * It uses either one launch per cell anti-diagonal or a tiled wavefront.
 * The core logic and scoring are based on the sequential C implementation (sw_seq.c).
 *
 * Dependencies: CUDA Toolkit (nvcc).
 * Compile: nvcc -O3 sw_cuda.cu -o sw_cuda
 * Run: ./sw_cuda data/bench_1000.fasta --kernel tiled --time --repeat 10 --csv
*/
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 199309L
#endif

#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>

// Week 11: every CUDA call is checked, so a failure (for example running out of GPU memory)
// stops the program with a message and a non-zero exit code instead of printing a wrong result.
#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,      \
                    cudaGetErrorString(err_));                                    \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#endif

// Default scoring logic
#define DEFAULT_MATCH 1
#define DEFAULT_MISMATCH 1
#define DEFAULT_GAP 2
#define PRINT_LIMIT 40
#define MAX_SEQ_LEN 46000
#define ALIGN_LINE 60
#define MAX_REPEAT 1000
#define TILE_SIZE 32
#define IDX(i, j, ncols) ((size_t)(i) * (size_t)(ncols) + (size_t)(j))

// Taken from sw_seq.c to hold scoring parameters
typedef struct {
    int match;
    int mismatch;
    int gap;
} Scoring;

// Taken from sw_seq.c to hold the results of the matrix fill
typedef struct {
    int score;
    int i, j;
    unsigned long long checksum;
} FillResult;

// Taken from sw_seq.c to hold the reconstructed traceback alignment
typedef struct {
    char *buf_a;
    char *buf_b;
    char *a_aln;
    char *b_aln;
    int len;
    int i_start, i_end;
    int j_start, j_end;
    int matches, mismatches, gaps;
} Alignment;

// Tracking execution times
typedef struct {
    double alloc, memset, h2d, kernel, reduce, d2h, free_device;
    double fill, trace, total;
} RunTime;

typedef enum { KERNEL_DIAG, KERNEL_TILED } KernelMode;

// From sw_seq.c: High-res timer
static double now_seconds(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, now;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

// From sw_seq.c: Reads exactly two sequences from a FASTA file into allocated buffers
static int read_fasta_pair(const char *path, char **out_a, char **out_b) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "error: cannot open '%s'\n", path);
        return -1;
    }
    char *seq[2] = {NULL, NULL};
    size_t len[2] = {0, 0}, cap[2] = {0, 0};
    int nrec = 0;
    int cur = -1;
    size_t buf_size = 4096;
    char *line = (char *)malloc(buf_size);
    if (!line) { fclose(f); return -1; }

    for (;;) {
        size_t used = 0;
        int got_any = 0;
        for (;;) {
            if (used + 2 > buf_size) {
                buf_size *= 2;
                char *tmp = (char *)realloc(line, buf_size);
                if (!tmp) { free(line); free(seq[0]); free(seq[1]); fclose(f); return -1; }
                line = tmp;
            }
            if (!fgets(line + used, (int)(buf_size - used), f)) break;
            got_any = 1;
            used += strlen(line + used);
            if (used > 0 && line[used - 1] == '\n') break;
        }
        if (!got_any) break;
        while (used > 0 && (line[used - 1] == '\n' || line[used - 1] == '\r' ||
                            line[used - 1] == ' ' || line[used - 1] == '\t'))
            line[--used] = '\0';
        if (used == 0) continue;

        if (line[0] == '>') {
            if (nrec == 2) goto fail;
            cur = nrec++;
            continue;
        }
        if (cur < 0) goto fail;
        for (size_t k = 0; k < used; k++) {
            unsigned char ch = (unsigned char)line[k];
            if (!isalpha(ch)) goto fail;
            if (len[cur] + 2 > cap[cur]) {
                cap[cur] = cap[cur] ? cap[cur] * 2 : 1024;
                char *tmp = (char *)realloc(seq[cur], cap[cur]);
                if (!tmp) goto fail;
                seq[cur] = tmp;
            }
            seq[cur][len[cur]++] = (char)toupper(ch);
            seq[cur][len[cur]] = '\0';
        }
    }
    if (nrec != 2 || len[0] == 0 || len[1] == 0) goto fail;
    free(line); fclose(f);
    *out_a = seq[0]; *out_b = seq[1];
    return 0;
fail:
    free(line); free(seq[0]); free(seq[1]); fclose(f);
    return -1;
}

// --- CUDA Kernels ---
// Computes a single anti-diagonal (wavefront) of the scoring matrix in parallel.
__global__ void fill_diag(const char *a, const char *b, int N, int d, int i_min, int count,
                          int *H, int match, int mismatch, int gap)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x; // Calculate global thread ID
    if (t >= count) return; // Prevent out-of-bounds execution for this diagonal

    // Map thread ID to cell coordinates (i, j) on the current anti-diagonal 'd'
    int i = i_min + t, j = d - i;
    size_t nc = (size_t)N + 1;

    // Calculate the dynamic programming candidates (match/mismatch, gap up, gap left)
    int s    = (a[i - 1] == b[j - 1]) ? match : -mismatch;
    int diag = H[(size_t)(i - 1) * nc + (j - 1)] + s;
    int up   = H[(size_t)(i - 1) * nc + j] - gap;
    int left = H[(size_t)i * nc + (j - 1)] - gap;

    // Store the max of (0, diag, up, left) in the global memory matrix
    H[(size_t)i * nc + j] = max(max(0, diag), max(up, left));
}

// Computes one wave of tiles. A block owns one tile and walks its local
// anti-diagonals with block barriers; separate launches order tile waves.
__global__ void fill_tile_wave(const char *a, const char *b, int N,
                               int tile_d, int tile_i_min, int tile_count,
                               int M, int *H,
                               int match, int mismatch, int gap)
{
    int tile_i = tile_i_min + (int)blockIdx.x;
    if ((int)blockIdx.x >= tile_count) return;
    int tile_j = tile_d - tile_i;
    int i0 = tile_i * TILE_SIZE + 1;
    int j0 = tile_j * TILE_SIZE + 1;
    int height = min(TILE_SIZE, M - i0 + 1);
    int width = min(TILE_SIZE, N - j0 + 1);
    size_t nc = (size_t)N + 1;

    for (int ld = 0; ld < height + width - 1; ++ld) {
        int li_min = max(0, ld - (width - 1));
        int li_max = min(height - 1, ld);
        int li = li_min + (int)threadIdx.x;
        if (li <= li_max) {
            int lj = ld - li;
            int i = i0 + li, j = j0 + lj;
            int s = (a[i - 1] == b[j - 1]) ? match : -mismatch;
            int diag = H[(size_t)(i - 1) * nc + (j - 1)] + s;
            int up = H[(size_t)(i - 1) * nc + j] - gap;
            int left = H[(size_t)i * nc + (j - 1)] - gap;
            H[(size_t)i * nc + j] = max(max(0, diag), max(up, left));
        }
        __syncthreads();
    }
}

// Performs a parallel reduction using shared memory to find the highest score and total checksum.
__global__ void reduce_best(const int *H, size_t cells, unsigned long long *best_key,
                            unsigned long long *sum)
{
    __shared__ unsigned long long s_key[256], s_sum[256]; // Shared memory for block-level reduction
    unsigned long long key = 0, acc = 0;

    // Grid-stride loop
    for (size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x; k < cells;
         k += (size_t)gridDim.x * blockDim.x) {
        int h = H[k];
        acc += (unsigned)h;
        if (h > 0) {
            // Pack the score and cell index into a single 64-bit integer to find the *first* max safely
            unsigned long long kk = ((unsigned long long)h << 32) | (unsigned)(~(unsigned)k);
            if (kk > key) key = kk;
        }
    }
    s_key[threadIdx.x] = key;
    s_sum[threadIdx.x] = acc;
    __syncthreads(); // Wait for all threads in the block to finish loading shared memory

    // Tree-based reduction within the block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            if (s_key[threadIdx.x + s] > s_key[threadIdx.x]) s_key[threadIdx.x] = s_key[threadIdx.x + s];
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // If thread 0 writes the blocks final reduced values to global memory
    if (threadIdx.x == 0) { atomicMax(best_key, s_key[0]); atomicAdd(sum, s_sum[0]); }
}

// --- GPU Execution Wrapper ---
// Manages device memory, executes kernel launches, and retrieves final results to the host.
static FillResult fill_matrix_cuda(const char *a, int M, const char *b, int N, int *h_H,
                                   Scoring sc, KernelMode mode, RunTime *timing) {
    char *d_a, *d_b;
    int *d_H;
    unsigned long long *d_best_key, *d_sum;
    size_t num_cells = (size_t)(M + 1) * (N + 1);
    memset(timing, 0, sizeof(*timing));

    double t = now_seconds();
    CUDA_CHECK(cudaMalloc((void**)&d_a, M));
    CUDA_CHECK(cudaMalloc((void**)&d_b, N));
    cudaError_t merr = cudaMalloc((void**)&d_H, num_cells * sizeof(int));
    if (merr != cudaSuccess) {
        fprintf(stderr, "error: cannot allocate %.1f MB for the score matrix on the GPU (%s)\n",
                (double)num_cells * sizeof(int) / (1024.0 * 1024.0), cudaGetErrorString(merr));
        exit(1);
    }
    CUDA_CHECK(cudaMalloc((void**)&d_best_key, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc((void**)&d_sum, sizeof(unsigned long long)));
    timing->alloc += now_seconds() - t;

    t = now_seconds();
    CUDA_CHECK(cudaMemset(d_H, 0, num_cells * sizeof(int)));
    CUDA_CHECK(cudaMemset(d_best_key, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaMemset(d_sum, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaDeviceSynchronize());
    timing->memset += now_seconds() - t;

    t = now_seconds();
    CUDA_CHECK(cudaMemcpy(d_a, a, M, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, N, cudaMemcpyHostToDevice));
    timing->h2d = now_seconds() - t;

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));
    CUDA_CHECK(cudaEventRecord(ev_start));
    if (mode == KERNEL_DIAG) {
        for (int d = 2; d <= M + N; d++) {
            int i_min = max(1, d - N);
            int i_max = min(M, d - 1);
            int count = i_max - i_min + 1;
            if (count > 0) {
                int threads = 256;
                int blocks = (count + threads - 1) / threads;
                fill_diag<<<blocks, threads>>>(d_a, d_b, N, d, i_min, count, d_H,
                                                sc.match, sc.mismatch, sc.gap);
            }
        }
    } else {
        int tile_rows = (M + TILE_SIZE - 1) / TILE_SIZE;
        int tile_cols = (N + TILE_SIZE - 1) / TILE_SIZE;
        for (int td = 0; td < tile_rows + tile_cols - 1; ++td) {
            int ti_min = max(0, td - tile_cols + 1);
            int ti_max = min(tile_rows - 1, td);
            int count = ti_max - ti_min + 1;
            fill_tile_wave<<<count, TILE_SIZE>>>(d_a, d_b, N, td, ti_min, count,
                                                  M, d_H, sc.match,
                                                  sc.mismatch, sc.gap);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));
    timing->kernel = (double)kernel_ms / 1000.0;

    CUDA_CHECK(cudaEventRecord(ev_start));
    int red_threads = 256;
    int red_blocks = min(1024, (int)((num_cells + red_threads - 1) / red_threads));
    reduce_best<<<red_blocks, red_threads>>>(d_H, num_cells, d_best_key, d_sum);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float reduce_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&reduce_ms, ev_start, ev_stop));
    timing->reduce = (double)reduce_ms / 1000.0;
    timing->fill = timing->kernel + timing->reduce;

    t = now_seconds();
    unsigned long long h_best_key, h_sum;
    CUDA_CHECK(cudaMemcpy(&h_best_key, d_best_key, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_sum, d_sum, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_H, d_H, num_cells * sizeof(int), cudaMemcpyDeviceToHost));
    timing->d2h = now_seconds() - t;

    t = now_seconds();
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_H));
    CUDA_CHECK(cudaFree(d_best_key));
    CUDA_CHECK(cudaFree(d_sum));
    timing->free_device = now_seconds() - t;
    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    // Unpack the best score and coordinates from the 64-bit reduction key
    FillResult r;
    r.score = (int)(h_best_key >> 32);
    if (r.score > 0) {
        unsigned int complement = (unsigned int)(h_best_key & 0xFFFFFFFFULL) ^ UINT_MAX;
        size_t k = (size_t)complement;
        r.i = (int)(k / (N + 1));
        r.j = (int)(k % (N + 1));
    } else {
        r.i = 0;
        r.j = 0;
    }
    r.checksum = h_sum;
    return r;
}

// --- Independent Host Traceback and Printing ---
// From sw_seq.c: Frees the traceback buffers
static void free_alignment(Alignment *al) {
    free(al->buf_a); free(al->buf_b);
    al->buf_a = al->buf_b = al->a_aln = al->b_aln = NULL;
}

// From sw_seq.c: Traces back from the best cell to reconstruct the optimal alignment path on the CPU
static int traceback(const char *a, const char *b, int M, int N, const int *H,
                     Scoring sc, int bi, int bj, Alignment *out) {
    const int ncols = N + 1;
    const size_t cap = (size_t)M + (size_t)N + 1;
    memset(out, 0, sizeof *out);
    out->buf_a = (char *)malloc(cap + 1);
    out->buf_b = (char *)malloc(cap + 1);
    if (!out->buf_a || !out->buf_b) { free_alignment(out); return -1; }
    size_t pos = cap;
    out->buf_a[pos] = '\0'; out->buf_b[pos] = '\0';
    int i = bi, j = bj;
    out->i_end = bi; out->j_end = bj;

    while (H[IDX(i, j, ncols)] > 0) {
        const int h = H[IDX(i, j, ncols)];
        if (i > 0 && j > 0) {
            int s = (a[i - 1] == b[j - 1]) ? sc.match : -sc.mismatch;
            if (h == H[IDX(i - 1, j - 1, ncols)] + s) {
                --pos; out->buf_a[pos] = a[i - 1]; out->buf_b[pos] = b[j - 1];
                if (a[i - 1] == b[j - 1]) out->matches++; else out->mismatches++;
                i--; j--; continue;
            }
        }
        if (i > 0 && h == H[IDX(i - 1, j, ncols)] - sc.gap) {
            --pos; out->buf_a[pos] = a[i - 1]; out->buf_b[pos] = '-'; out->gaps++; i--; continue;
        }
        if (j > 0 && h == H[IDX(i, j - 1, ncols)] - sc.gap) {
            --pos; out->buf_a[pos] = '-'; out->buf_b[pos] = b[j - 1]; out->gaps++; j--; continue;
        }
        free_alignment(out); return -1;
    }
    out->i_start = i + 1; out->j_start = j + 1;
    out->len = (int)(cap - pos);
    out->a_aln = out->buf_a + pos; out->b_aln = out->buf_b + pos;
    return 0;
}

// From sw_seq.c: Independently verifies the traceback sequence strings match the computed max score
static int rescore_alignment(const Alignment *al, const char *a, const char *b, Scoring sc) {
    if (!al->a_aln || !al->b_aln) return INT_MIN;
    if ((int)strlen(al->a_aln) != al->len || (int)strlen(al->b_aln) != al->len) return INT_MIN;
    int score = 0, ia = al->i_start - 1, jb = al->j_start - 1;
    for (int k = 0; k < al->len; k++) {
        char x = al->a_aln[k], y = al->b_aln[k];
        if (x == '-' && y == '-') return INT_MIN;
        if (x == '-') { if (b[jb] != y) return INT_MIN; jb++; score -= sc.gap; }
        else if (y == '-') { if (a[ia] != x) return INT_MIN; ia++; score -= sc.gap; }
        else { if (a[ia] != x || b[jb] != y) return INT_MIN; ia++; jb++; score += (x == y) ? sc.match : -sc.mismatch; }
    }
    if (ia != al->i_end || jb != al->j_end) return INT_MIN;
    return score;
}

// From sw_seq.c: Prints the aligned sequences to stdout
static void print_alignment(const Alignment *al) {
    printf("Alignment: length %d (%d matches, %d mismatches, %d gaps)\n", al->len, al->matches, al->mismatches, al->gaps);
    printf("Range    : a[%d..%d], b[%d..%d]\n", al->i_start, al->i_end, al->j_start, al->j_end);
    int ia = al->i_start, jb = al->j_start;
    for (int k = 0; k < al->len; k += ALIGN_LINE) {
        int n = al->len - k < ALIGN_LINE ? al->len - k : ALIGN_LINE;
        printf("\n  a %6d  %.*s\n            ", ia, n, al->a_aln + k);
        for (int c = 0; c < n; c++) { char x = al->a_aln[k + c], y = al->b_aln[k + c]; putchar((x == y && x != '-') ? '|' : ' '); }
        printf("\n  b %6d  %.*s\n", jb, n, al->b_aln + k);
        for (int c = 0; c < n; c++) { if (al->a_aln[k + c] != '-') ia++; if (al->b_aln[k + c] != '-') jb++; }
    }
    printf("\n");
}

// From sw_seq.c: Prints the full dynamic programming matrix
static void print_matrix(const char *b, int N, const char *a, int M, const int *H) {
    const int ncols = N + 1;
    printf("\nScore matrix H (%d x %d):\n\n      ", M + 1, N + 1);
    for (int j = 0; j <= N; j++) printf("%4d", j);
    printf("\n      %4s", "");
    for (int j = 1; j <= N; j++) printf("%4c", b[j - 1]);
    printf("\n");
    for (int i = 0; i <= M; i++) {
        printf("%3d %c ", i, i == 0 ? ' ' : a[i - 1]);
        for (int j = 0; j <= N; j++) printf("%4d", H[IDX(i, j, ncols)]);
        printf("\n");
    }
}

// Parses string arguments to ensure they are valid positive integers
static int parse_positive(const char *text, int *out) {
    char *end = NULL; errno = 0;
    long v = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || v < 1 || v > 1000000) return -1;
    *out = (int)v; return 0;
}

// From sw_seq.c: Safely zero memory without compiler optimizations dropping the call
static void *(*volatile zero_memory_fn)(void *, int, size_t) = memset;
static void zero_memory(void *p, size_t n) { zero_memory_fn(p, 0, n); }

// Helper for qsort to sort doubles
static int cmp_double(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y; return (a > b) - (a < b);
}

// Calculates statistics from benchmark timing array
static void stats(double *v, int n, double *mn, double *med, double *mean) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    double sum = 0.0; for (int k = 0; k < n; k++) sum += v[k];
    *mn = v[0]; *med = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); *mean = sum / n;
}

static void base_name(const char *path, char *out, size_t cap) {
    const char *name = strrchr(path, '/');
    const char *win = strrchr(path, '\\');
    if (!name || (win && win > name)) name = win;
    name = name ? name + 1 : path;
    snprintf(out, cap, "%s", name);
    char *dot = strrchr(out, '.');
    if (dot) *dot = '\0';
}

// Main
int main(int argc, char **argv) {
    if (argc < 2 || strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0) return 2;

    Scoring sc = {DEFAULT_MATCH, DEFAULT_MISMATCH, DEFAULT_GAP};
    int show_matrix = 1, do_traceback = 1, repeat = 1, warmup = 0, want_csv = 0, want_time = 0;
    KernelMode kernel_mode = KERNEL_TILED;
    for (int k = 2; k < argc; k++) {
        int *target = NULL;
        if (strcmp(argv[k], "--no-matrix") == 0) { show_matrix = 0; continue; }
        else if (strcmp(argv[k], "--no-traceback") == 0) { do_traceback = 0; continue; }
        else if (strcmp(argv[k], "--time") == 0) { want_time = 1; continue; }
        else if (strcmp(argv[k], "--warmup") == 0) { warmup = 1; continue; }
        else if (strcmp(argv[k], "--csv") == 0) { want_csv = 1; continue; }
        else if (strcmp(argv[k], "--kernel") == 0) {
            if (k + 1 >= argc) return 2;
            if (strcmp(argv[++k], "tiled") == 0) kernel_mode = KERNEL_TILED;
            else if (strcmp(argv[k], "anti") == 0) kernel_mode = KERNEL_DIAG;
            else { fprintf(stderr, "error: --kernel must be 'tiled' or 'anti'\n"); return 2; }
            continue;
        }
        else if (strcmp(argv[k], "--repeat") == 0) target = &repeat;
        else if (strcmp(argv[k], "--match") == 0) target = &sc.match;
        else if (strcmp(argv[k], "--mismatch") == 0) target = &sc.mismatch;
        else if (strcmp(argv[k], "--gap") == 0) target = &sc.gap;
        else { fprintf(stderr, "error: unknown option '%s'\n", argv[k]); return 2; }
        if (k + 1 >= argc || parse_positive(argv[k + 1], target) != 0) return 2;
        k++;
    }
    const int show_timing = want_time || want_csv || warmup || repeat > 1;

    char *a = NULL, *b = NULL;
    if (read_fasta_pair(argv[1], &a, &b) != 0) return 1;

    size_t Ms = strlen(a), Ns = strlen(b);
    if (Ms > MAX_SEQ_LEN || Ns > MAX_SEQ_LEN) {   // same limit and message as sw_seq.c
        fprintf(stderr, "error: sequences longer than %d are not supported\n", MAX_SEQ_LEN);
        free(a);
        free(b);
        return 1;
    }
    int M = (int)Ms, N = (int)Ns;
    size_t cells = (size_t)(M + 1) * (size_t)(N + 1);
    double mb = (double)cells * sizeof(int) / (1024.0 * 1024.0);

    int status = 0, printed = 0;
    FillResult first = {0, 0, 0, 0};
    RunTime times[MAX_REPEAT + 1];

    for (int run = warmup ? 0 : 1; run <= repeat; run++) {
        double t0 = now_seconds();

        // Host allocation
        int *h_H = (int *)malloc(cells * sizeof(int));
        if (!h_H) {
            fprintf(stderr, "error: cannot allocate %.1f MB for the matrix\n", mb);
            free(a);
            free(b);
            return 1;
        }
        double host_alloc_done = now_seconds();
        zero_memory(h_H, cells * sizeof(int));
        double host_memset_done = now_seconds();

        // Execute the CUDA kernel pipeline
        FillResult res = fill_matrix_cuda(a, M, b, N, h_H, sc, kernel_mode, &times[run]);
        times[run].alloc += host_alloc_done - t0;
        times[run].memset += host_memset_done - host_alloc_done;

        double t2 = now_seconds();

        Alignment al; int have_al = 0, tb_failed = 0;

        // Perform sequential CPU traceback
        if (res.score > 0 && do_traceback) {
            if (traceback(a, b, M, N, h_H, sc, res.i, res.j, &al) == 0) have_al = 1;
            else tb_failed = 1;
        }
        double t3 = now_seconds();

        // Record metrics
        times[run].trace = t3 - t2;
        times[run].total = t3 - t0;

        if (tb_failed) status = 1;

        if (!printed) {
            printed = 1;
            first = res;
            printf("Smith-Waterman (CUDA Colab Version)\n");
            printf("File     : %s\nLengths  : M = %d (rows), N = %d (columns)\n", argv[1], M, N);
            printf("Scoring  : match +%d, mismatch -%d, gap -%d\n", sc.match, sc.mismatch, sc.gap);
            printf("Matrix   : %llu cells, %.1f MB\n", (unsigned long long)cells, mb);

            if (show_matrix && M <= PRINT_LIMIT && N <= PRINT_LIMIT) print_matrix(b, N, a, M, h_H);

            printf("\nMax score: %d\n", res.score);
            if (res.score > 0) printf("Max cell : H(%d, %d)\n", res.i, res.j);
            else printf("Max cell : none (no local alignment, every cell is 0)\n");

            if (have_al) {
                printf("\n"); print_alignment(&al);
                int rs = rescore_alignment(&al, a, b, sc);
                if (rs == res.score) printf("Re-score : %d (OK)\n", rs);
                else { printf("Re-score : %d (MISMATCH, expected %d)\n", rs, res.score); status = 1; }
            }
            printf("Checksum : %llu (sum of all matrix cells)\n", res.checksum);
        }
        if (have_al) free_alignment(&al);
        free(h_H);
    }

    if (show_timing && printed) {
        double v[MAX_REPEAT], mn, med, mean;
        printf("\nTiming   : %d run(s), kernel=%s\n", repeat,
               kernel_mode == KERNEL_TILED ? "tiled" : "anti");
        printf("  run      alloc   memset      H2D   kernel  reduce      D2H     free     fill traceback    total (seconds)\n");
        for (int run = warmup ? 0 : 1; run <= repeat; run++)
            printf("  %-4d %8.6f %8.6f %8.6f %8.6f %8.6f %8.6f %8.6f %8.6f %9.6f %9.6f\n",
                   run, times[run].alloc, times[run].memset, times[run].h2d,
                   times[run].kernel, times[run].reduce, times[run].d2h,
                   times[run].free_device, times[run].fill, times[run].trace,
                   times[run].total);
        if (repeat >= 1) {
            for (int k = 0; k < repeat; k++) v[k] = times[1 + k].fill;
            stats(v, repeat, &mn, &med, &mean);
            printf("  fill      min %.6f  median %.6f  mean %.6f\n", mn, med, mean);
        }
        if (want_csv) {
            char name[256];
            base_name(argv[1], name, sizeof name);
            printf("CSV,input,M,N,run,kernel,alloc_s,memset_s,h2d_s,kernel_s,reduce_s,d2h_s,free_s,fill_s,traceback_s,total_s,score,cell_i,cell_j,checksum\n");
            for (int run = warmup ? 0 : 1; run <= repeat; run++)
                printf("CSV,%s,%d,%d,%d,%s,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%d,%d,%d,%llu\n",
                       name, M, N, run, kernel_mode == KERNEL_TILED ? "tiled" : "anti",
                       times[run].alloc, times[run].memset, times[run].h2d,
                       times[run].kernel, times[run].reduce, times[run].d2h,
                       times[run].free_device, times[run].fill, times[run].trace,
                       times[run].total, first.score, first.i, first.j, first.checksum);
        }
    }
    free(a);
    free(b);
    return status;
}
