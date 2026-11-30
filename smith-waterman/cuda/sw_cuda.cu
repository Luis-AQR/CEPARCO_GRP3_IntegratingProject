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