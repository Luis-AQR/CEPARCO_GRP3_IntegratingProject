# Smith-Waterman: Full Alignment Reconstruction, C vs CUDA
## Weekly Progress Report (through Week 12, tiled wavefront and profiling)

**Course:** Advanced Computer Architecture 1 (CEPARCO), Integrating Project
**Group 3:** Alcasid, Aizy; Bilanes, Kendrick; Corpuz, Gerald; Roa, Luis

This project builds on the Smith-Waterman local alignment algorithm [1] and on earlier work that
accelerated it with SIMD instructions and graphics processors [2][3][5]. Following that line of work,
it implements the algorithm twice, a sequential **C** baseline and a **CUDA** version that fills the
scoring matrix one anti-diagonal at a time (since Week 12 also with a tiled wavefront), and compares
them on identical inputs
(`Speedup = T_sequentialC / T_CUDA`). It is a course project: it does not propose a new method and is
not a replacement for the optimised tools in the literature. Algorithm and parallelisation approach:
see the project proposal.

---

## Background: the Smith-Waterman algorithm

### What it is

Smith-Waterman, introduced by Temple Smith and Michael Waterman in 1981 [1], is a
dynamic-programming algorithm for **local sequence alignment**. It adapts the earlier global
alignment method of Needleman and Wunsch [6] so that, given two sequences, it
finds the pair of subsequences, one from each, that are most similar to each other, even
when the sequences as a whole are not similar. The matching regions do not have to be
identical; mismatches and gaps (insertions and deletions) are allowed but penalised. It was
first developed for finding common molecular subsequences in DNA, RNA and protein [1], and, as
described in the literature [4], it is guaranteed to return the best local alignment under the
chosen scoring scheme.

A *global* alignment, the problem addressed by Needleman and Wunsch [6], forces the whole of both
sequences to line up. That is the wrong question when only a part of each sequence is related,
which is why a local method is used here.

### How it works

As defined in [1] and described in [4], the algorithm builds a scoring matrix `H` of `(M+1) x (N+1)` cells, where `H(i,j)` is the best
score of any alignment that ends at the i-th symbol of sequence *a* and the j-th symbol of
sequence *b*. It has three steps:

1. **Initialisation.** Row 0 and column 0 are set to 0.
2. **Matrix filling.** Each remaining cell is the maximum of four candidates:

   ```
   H(i,j) = max( 0,
                 H(i-1,j-1) + s(a_i, b_j),     diagonal: match (+m) or mismatch (-mu)
                 H(i-1,j)   - d,               up:       gap in b (deletion)
                 H(i,j-1)   - d )              left:     gap in a (insertion)
   ```

   The `0` is the "reset". A badly scoring prefix is dropped and a fresh alignment can start
   at any cell, so scores never go negative. This one term is what makes the alignment local
   rather than global.
3. **Traceback.** Start at the highest-scoring cell and follow the choices that produced each
   cell back to a 0. The path read in order is the aligned pair of subsequences, with `-` where
   a gap was inserted.

Example (this project's test case `test_paper`, with +1 / -1 / -2): `AGCT` against `ATGCT`
gives a maximum score of 3 at H(4,5), and the traceback returns `GCT` / `GCT`. The leading `A`
of `AGCT` and the leading `AT` of `ATGCT` are not part of the best local alignment and are left out.
The complete matrix for this example is shown under *Test sequences and expected results*.

### Why it needs parallelising

Every cell of the matrix is computed, so both running time and memory grow with `M x N`
(the full matrix is kept for the traceback). A 10,000 x 10,000 comparison is 100 million cells.
This cost is why heuristic search tools such as BLAST [7] were developed: they skip most of the
matrix to run faster, but they can miss the optimal alignment. A second line of research keeps the
exact algorithm and makes it faster: Farrar's striped SIMD implementation for CPUs [2], Smith-Waterman
on single and multiple graphics processors [3], and, more recently, CUDASW++ 4.0 for GPU-based protein
database search [5]. This project follows that second line and processes the full matrix to keep maximum
sensitivity, but at a much smaller scale: a plain anti-diagonal CUDA kernel, not the optimised designs
of [2], [3] and [5].

Parallelism is possible because `H(i,j)` depends only on its left, upper and upper-left
neighbours. All cells on the same anti-diagonal (`i + j` constant) therefore do not depend on
each other and can be computed at the same time by GPU threads. Processing the matrix along its
anti-diagonals (a wavefront) is a well-known way to expose this parallelism, and the CUDA version in
this project does exactly that, one anti-diagonal per kernel launch.

### Use cases

The algorithm was introduced for molecular sequences [1], and that remains the setting for which it
is still being optimised [2][5]. The same question, "which parts of these two sequences are alike,
even if the rest is not?", also arises in other fields where the sequences can contain small
differences; the proposal names the examples below:

| Field | What is compared | What a local alignment finds |
|-------|------------------|------------------------------|
| **Bioinformatics / genetics** | DNA, RNA or protein sequences; a query against a large sequence database [2][5] | shared genes, conserved regions or motifs between otherwise different sequences |
| **Plagiarism detection** | words in sentences or documents; notes in songs | copied or lightly reworded passages and melodies, even with words or notes inserted, removed or changed |
| **Cybersecurity** | malware binaries | shared code fragments and attack patterns between samples, even when the surrounding code differs |

Exactness matters in these settings: a missed match can be a missed gene, an undetected copied
passage or an unrecognised malware variant.

---

## Progress at a glance

| Week | Milestone (from the proposal) | Status |
|------|-------------------------------|--------|
| 7 | Finalise scoring parameters and test sequences; set up Colab notebook and GitHub repository | **Done** - Colab confirmed; merged into `main` |
| **8** | Sequential C: input reading, matrix filling, score tracking | **Done** (see *Week 8 report*) - C output matches the Python reference on all 6 inputs checked |
| 9 | C traceback; record baseline execution times | **Done** - C traceback verified against the Python reference; baseline times recorded on Colab (T4 session, 13 Nov 2026), and the Colab correctness and sanitizer checks passed (see *Week 9 report*) |
| 10 | Mid-project demo: C baseline + working CUDA matrix filling | Working CUDA matrix fill **done** - the team's Colab run of `sw_cuda` reproduces the C score, cell, range, counts and checksum on all three benchmarks (recorded in the *Week 11 report*; no separate Week 10 report was written) |
| 11 | CUDA traceback and alignment reconstruction; compare with C | **Code and checks performed; Colab confirmed** - most of the milestone was already implemented in Weeks 8-10 (see *Week 11 report*); Week 11 added the C-vs-CUDA comparison script, CUDA error checks and the Week 11 notebook |
| **12** | Larger inputs, `nsys` profiling, speedup; tiled wavefront if launch overhead is high | **Done** - the profile showed launch overhead, so a 32 x 32 tiled wavefront was added; paired C/CUDA timings on 1,000 to 20,000-base inputs and Nsight Systems profiles recorded on Colab (T4, 1 Dec 2026). Tiled fill is 1.7x to 10.2x faster than C; end to end it is 1.09x to 1.32x from 5,000 up (see *Week 12 report*) |
| 13 | Documentation and demo | Not started |

---

## Week 12 report

**Milestone:** Larger inputs, `nsys` profiling, speedup; tiled wavefront if launch overhead is high.
**Deliverable:** paired C/CUDA timings with speedups, Nsight Systems profiles, and the tiled wavefront kernel (`cuda/sw_cuda.cu`, `scripts/run_week12.py`, `colab/SW_Week12_Performance.ipynb`, `results/week12_results/`).

### What was done

| # | Task | Result |
|---|------|--------|
| 1 | Tiled wavefront | `fill_tile_wave` splits the matrix into 32 x 32 tiles (`TILE_SIZE`). Tiles on the same tile anti-diagonal do not depend on each other and run together, one block per tile; inside a block the tile's own anti-diagonals are computed with barriers. One launch per tile anti-diagonal replaces one launch per cell anti-diagonal: 625 launches instead of 19,999 at 10,000 x 10,000. `--kernel tiled` (the default) and `--kernel anti` (the Week 10 kernel, kept for comparison) select the version. |
| 2 | Timing fields and CSV | `sw_cuda --time` reports allocation, zeroing, host-to-device copy, matrix kernel, `reduce_best`, device-to-host copy, device cleanup, traceback and total separately. `fill_s` is the CUDA event time of the matrix kernels plus `reduce_best`; `total_s` is the wall time of allocation, zeroing, copies, fill and the CPU traceback. Reading the FASTA file and printing are not timed. `--csv` now prints one `CSV,` row per run (the Week 11 limitation). |
| 3 | Larger inputs | `bench_15000` and `bench_20000`, from the same generator and seed 1 (`scripts/gen_sequences.py`), in `data/`. A 20,000 x 20,000 matrix needs about 1.49 GiB on the host and on the GPU. |
| 4 | Paired timing and correctness | `scripts/run_week12.py` runs C and both CUDA kernels on each of the five benchmarks (warm-up + 3 timed runs, medians) and stops if any CUDA run differs from C in score, best cell or checksum. |
| 5 | Profiling | Nsight Systems (`nsys`) on `bench_10000` for both kernels (`--no-matrix --no-traceback`); reports and stats in `results/week12_results/nsys/`. Profiling is kept separate from the timed runs because the profiler adds overhead. |
| 6 | Colab notebook | `colab/SW_Week12_Performance.ipynb`: environment record, build, the Week 8, 9 and 11 checks, C baseline re-run, 15k and 20k inputs, paired timing, `nsys` profiles. The notebook writes to `results/week12/`; the committed copy is `results/week12_results/`. |

### Environment

One Colab session, 1 Dec 2026: Tesla T4 (15360 MiB), driver 580.82.07, CUDA 13.0 (`nvcc` 13.0.88), Intel Xeon @ 2.00 GHz with 2 logical CPUs, gcc 13.3.0 (`-std=c99 -O2 -Wall -Wextra`), Python 3.13.16, Nsight Systems 2025.3.1. CUDA built with `nvcc -O3 -lineinfo`.

### Correctness

* All 40 paired rows (5 inputs x 2 kernels x warm-up + 3 runs) reproduce the C score, best cell and checksum; `run_week12.py` would have stopped otherwise.
* In the same session `check_expected.py` printed `All checks passed.`, `check_c_week9.py --all` printed `All C results match the reference.`, and `check_cuda_week11.py --all` (default tiled kernel) ended with `All CUDA results match the C baseline and the reference.` This covers the four small inputs and the four custom-scoring cases that were pending in the Week 11 report.
* `bench_15000` and `bench_20000` are checked against C only; there is no Python reference for them, and `bench_10000` is also C vs CUDA only.

### Results

Scoring +1 / -1 / -2. Medians of 3 timed runs after a warm-up, in seconds. Fill speedup = C fill / CUDA fill (matrix kernels + `reduce_best`); total speedup = C total / CUDA total (end to end, including allocation, zeroing, copies and the CPU traceback). The C times are the ones measured alongside each CUDA run in `run_week12.py`. Full table, with kernel-only and reduction times: `results/week12_results/week12_cuda.md`; per-run data: `week12_cuda.csv`.

| Input | Kernel | C fill | CUDA fill | Fill speedup | C total | CUDA total | Total speedup |
|-------|--------|--------|-----------|--------------|---------|------------|---------------|
| `bench_1000` | anti | 0.0021 | 0.0073 | 0.29x | 0.0023 | 0.0092 | 0.24x |
| `bench_1000` | tiled | 0.0021 | 0.0012 | **1.70x** | 0.0023 | 0.0041 | **0.56x** |
| `bench_5000` | anti | 0.0534 | 0.0297 | 1.80x | 0.0979 | 0.1019 | 0.96x |
| `bench_5000` | tiled | 0.0534 | 0.0074 | **7.23x** | 0.0979 | 0.0790 | **1.24x** |
| `bench_10000` | anti | 0.2057 | 0.0601 | 3.43x | 0.3934 | 0.3436 | 1.14x |
| `bench_10000` | tiled | 0.2057 | 0.0242 | **8.50x** | 0.3934 | 0.3614 | **1.09x** |
| `bench_15000` | anti | 0.4544 | 0.1101 | 4.13x | 0.8851 | 0.7377 | 1.20x |
| `bench_15000` | tiled | 0.4544 | 0.0445 | **10.20x** | 0.8851 | 0.6703 | **1.32x** |
| `bench_20000` | anti | 0.8309 | 0.2070 | 4.01x | 1.5905 | 1.3100 | 1.21x |
| `bench_20000` | tiled | 0.8309 | 0.0932 | **8.92x** | 1.5905 | 1.2132 | **1.31x** |

**What the numbers show**

* **Launch overhead was the problem, and tiling addresses it.** The anti-diagonal kernel is slower than C on the fill at 1,000 (0.29x), and tiled is 2.2x to 5.9x faster than anti at every size. This is the case the Week 11 plan expected.
* **The fill speedup is 7x to 10x from 5,000 up, but the end-to-end speedup is only 1.09x to 1.32x.** At 10,000 x 10,000 (tiled), the 0.361 s total is about 0.237 s zeroing, 0.099 s device-to-host copy of the matrix and 0.024 s fill (kernels + reduction), so the fill is under 7% of the total. Further kernel tuning would barely change the end-to-end number.
* **At 1,000 x 1,000 the GPU does not pay off end to end** (tiled 0.56x, anti 0.24x): the matrix is too small to amortise zeroing and the copy back.
* **The fill speedup peaks at 15,000 (10.2x) and is lower at 20,000 (8.9x).** The cause was not investigated.
* **At 10,000, anti has the better total (1.14x vs 1.09x) even though its fill is 2.5x slower.** The difference is in the zeroing time (0.196 s vs 0.237 s), which neither kernel affects, so with 3 runs it should be read as run-to-run variation, not as anti being better end to end.

### Profile (Nsight Systems, `bench_10000`, `--no-matrix --no-traceback`)

| | `anti` | `tiled` |
|---|---|---|
| Matrix kernel launches | 19,999 (`fill_diag`) | 625 (`fill_tile_wave`) |
| Average matrix kernel duration | 5.1 us | 58.0 us |
| Total matrix kernel time | 101.3 ms | 36.2 ms |
| `cudaLaunchKernel` calls (incl. `reduce_best`) | 20,000 | 626 |
| `cudaLaunchKernel` average / total | 5.9 us / 118.7 ms | 4.7 us / 2.9 ms |
| `reduce_best` | 2.0 ms | 2.1 ms |
| `cudaMemcpy` total (5 calls) | 96.0 ms | 85.6 ms |

In the anti-diagonal run the average `cudaLaunchKernel` call (5.9 us) is longer than the average kernel (5.1 us) and the launch calls add up to more than the GPU kernel time, so the run is bound by launching, as the Week 11 timings suggested. The tiled run has 32 times fewer launches (625 vs 19,999) with kernels about 11 times longer, and its launch cost drops to 2.9 ms. Profiler overhead inflates the times (the timed runs give 58 ms and 22 ms for the anti and tiled kernels at 10,000), so the profile is used for launch counts and ratios, not for absolute times. Only `bench_10000` was profiled.

### Technical decisions

* **The speedup is reported both ways**, fill vs fill and total vs total, as decided in Week 9. Zeroing and the matrix copy are reported but not optimised (no pinned memory, pooling or unified memory), since that is outside the scope of the proposal.
* **Same tie-breaking and traceback as before.** The tiled kernel changes only the order in which cells are computed; the traceback stays on the CPU and the results are compared with C by score, cell and checksum on every run.
* **The C baseline for the speedups is the one measured with each CUDA run.** The baseline re-run in this session (`results/week12_results/session_baseline/`) was noisy at 1,000 and 5,000 (fill medians 0.0106 s and 0.1296 s, against 0.0020 s and 0.0495 s in Week 9, with wide min-max ranges), so it is not used for any speedup.

### Limitations / not yet done

* Only 3 timed runs per case on a shared Colab session; differences of a few percent are within noise.
* `bench_10000`, `bench_15000` and `bench_20000` are verified against C but not against the Python reference.
* The profile covers `bench_10000` only. The Nsight NVTX summaries were skipped because the programs contain no NVTX ranges.
* The drop in fill speedup at 20,000 is not explained, and the sizes are limited by GPU memory (20,000 x 20,000 is about 1.49 GiB per matrix).

### Reproducing the Week 12 results

On Colab (official results), open `colab/SW_Week12_Performance.ipynb`, set `REPO_URL` and `BRANCH` to the checkout that holds the Week 12 files, select a GPU runtime, and run the cells in order. Or from the project folder in a Colab shell:

```bash
cd /content/sw_repo/smith-waterman
mkdir -p bin results/week12
gcc -std=c99 -O2 -Wall -Wextra -o bin/sw_seq c/sw_seq.c
nvcc -O3 -lineinfo -o bin/sw_cuda cuda/sw_cuda.cu
python3 scripts/gen_sequences.py --length 15000 --seed 1 --out data/bench_15000.fasta
python3 scripts/gen_sequences.py --length 20000 --seed 1 --out data/bench_20000.fasta
python3 scripts/run_week12.py --c-exe bin/sw_seq --cuda-exe bin/sw_cuda --repeat 3 --out-dir results/week12
nsys profile --trace=cuda,nvtx,osrt --stats=true -o results/week12/nsys/tiled_10000 \
    ./bin/sw_cuda data/bench_10000.fasta --no-matrix --no-traceback --kernel tiled
```

To time one kernel directly: `./bin/sw_cuda data/bench_10000.fasta --no-matrix --time --repeat 3 --kernel anti` (or `--kernel tiled`, the default). Take C and CUDA timings in the same session; do not mix them with another session or with local runs.

---

## Week 11 report

**Milestone:** Add traceback and alignment reconstruction to the CUDA version; compare its output with the C version.
**Deliverable:** CUDA program that outputs the full alignment, with a correctness comparison against C (`cuda/sw_cuda.cu`, `scripts/check_cuda_week11.py`, `results/week11_cuda_vs_c.txt`).

### Already implemented in earlier weeks

Most of what the Week 11 milestone asks for already existed before Week 11 started. `sw_cuda.cu` reuses the C code from Weeks 8 and 9 (the traceback, re-score and output routines are copied from `sw_seq.c`) and adds the GPU fill from Week 10, so none of the items below was re-implemented in Week 11.

| What the milestone needs | Implemented in | Where it is |
|--------------------------|----------------|-------------|
| Fill the whole matrix on the GPU, one anti-diagonal per kernel launch | Week 10 | `fill_diag` kernel, launched for `d = 2 .. M+N` in `fill_matrix_cuda()` |
| Best score and its cell, first maximum in row-major order | Week 8 (C), Week 10 (CUDA) | C: strict `>` in `fill_matrix()`. CUDA: `reduce_best` packs the score and the complement of the cell index into one 64-bit key and takes `atomicMax`, so the lower index wins a tie |
| Checksum of all cells, to compare large matrices without printing them | Week 8 (C), Week 10 (CUDA) | `Checksum :` line in both programs; `reduce_best` adds the cells with `atomicAdd` |
| Copy the completed matrix back to the CPU (the traceback stays on the CPU, proposal Section IV) | Week 10 | `cudaMemcpy(h_H, d_H, ...)` at the end of `fill_matrix_cuda()` |
| Traceback: diagonal, then up, then left | Week 9 | `traceback()` in `sw_seq.c`, copied into `sw_cuda.cu` |
| Aligned strings, gap positions, 1-based ranges, match / mismatch / gap counts, 60-column output | Week 9 | `print_alignment()`; the output format is the same in both programs |
| Independent re-score of the alignment | Week 9 | `rescore_alignment()`; prints `Re-score : <n> (OK)` and the program exits with 1 on a mismatch |
| Same command-line options | Weeks 8-9 (C), Week 10 (CUDA) | `--no-matrix`, `--no-traceback`, `--match`, `--mismatch`, `--gap`, `--time`, `--repeat`, `--warmup` |
| Time split into alloc / fill / traceback / total | Week 9 (C), Week 10 (CUDA) | `RunTime` records in both programs |
| Python reference with the same tie-breaking | Weeks 7 and 9 | `check_expected.py`, `check_c_week9.py` |
| Scoring parameters, conventions, test and benchmark inputs | Week 7 | `data/`, *Scoring parameters* |
| A CUDA run that reproduces the C results on the benchmarks | Week 10 | the team's Colab run of `sw_cuda` on `bench_1000`, `bench_5000` and `bench_10000` (see *Results*) |

What was still missing, and is the actual Week 11 work, was a repeatable, scripted comparison of the CUDA output with C and with the Python reference on every input and with custom scoring, checks on the error paths of the CUDA program, and the notebook and documentation for it.

### What was done

| # | Task | Result |
|---|------|--------|
| 1 | Comparison script | `scripts/check_cuda_week11.py` runs `sw_seq` and `sw_cuda` on all seven inputs and compares score, best cell, checksum, alignment length, match / mismatch / gap counts, coordinates, aligned strings, the `Re-score` line and, for inputs up to 40 x 40, the whole printed matrix. Where the Python reference is fast (the four small inputs and `bench_1000`; `bench_5000` with `--all`) it also compares the CUDA result with the Python traceback and re-scores the CUDA strings in Python. It exits with 1 on any difference. |
| 2 | Custom scoring | The same comparison with `--match / --mismatch / --gap`: `test_paper` +2/-3/-1, `test_gap` +2/-1/-3, `test_identical` +3/-1/-2, `bench_1000` +3/-2/-1. |
| 3 | Error checks in the CUDA program | `CUDA_CHECK` around every CUDA call and a kernel-launch check, so a failure (for example running out of GPU memory) stops with a message and exit code 1 instead of printing a wrong result. The 46,000 length limit (`MAX_SEQ_LEN`, defined but not enforced) is now enforced with the same message and exit code as `sw_seq`, and a failed host allocation is reported. The kernels are unchanged: compiling the file before and after the change to PTX gives identical device code. |
| 4 | Colab notebook | `colab/SW_Week11_CUDA.ipynb`: environment record, build of both programs, the Week 7-9 checks, the Week 11 comparison, a full CUDA alignment, the length-limit check, optional `compute-sanitizer` (memcheck and racecheck), and saving `results/week11_cuda_vs_c.txt`. |

### Results

Scoring +1 / -1 / -2. Values printed by the CUDA program in the team's Colab run (`sw_cuda --time --repeat 10`); each equals the C result of Week 9.

| File | Max score at cell | Range | Alignment | Re-score | Checksum | Same as C |
|------|-------------------|-------|-----------|----------|----------|-----------|
| `bench_1000` | 160 at H(784,995) | a[566..784], b[776..995] | length 225 (198 matches, 16 mismatches, 11 gaps) | 160 OK | 1,563,453 | yes |
| `bench_5000` | 805 at H(2313,1448) | a[1298..2313], b[439..1448] | length 1043 (954 matches, 29 mismatches, 60 gaps) | 805 OK | 1,445,075,095 | yes |
| `bench_10000` | 1536 at H(5403,9807) | a[3387..5403], b[7808..9807] | length 2069 (1863 matches, 85 mismatches, 121 gaps) | 1536 OK | 1,009,197,635 | yes |

The four small inputs, the custom-scoring cases and the full `check_cuda_week11.py --all` run were pending the Colab run (see *Open items*); they passed in the Week 12 Colab session (see *Week 12 report*, *Correctness*). The values to reproduce for the small inputs are those of the Week 9 table.

### Technical decisions

* **The traceback stays on the CPU** (proposal Section IV, step 5). The full matrix is copied back, so host and device each hold one matrix (about 381 MB each at 10,000 x 10,000); a GPU traceback is not planned.
* **Identical output is expected, not just equal scores.** C and CUDA trace back through the same matrix, from the same best cell, with the same priority, so the aligned strings, coordinates and counts must be identical. That is a stricter test than "both re-score to the max score".
* **Whole-matrix equality** is checked directly only for inputs up to 40 x 40 (both programs print the matrix). For larger inputs the check relies on the best cell, the checksum and the alignment, which depends on many cells. A checksum alone could miss errors that cancel, which is why the small inputs and the Python matrix comparison matter.
* **Custom scoring** is chosen so that the winning alignment changes, for example `bench_1000` +3/-2/-1 aligns a[1..797] with b[85..1000] instead of a[566..784] with b[776..995].
* **Checks can fail.** The comparison script was tested before use. Fed the real CUDA output of the three benchmarks above, with the other cases run through a CPU stand-in of `sw_cuda.cu` (the same `main()`, parser, traceback, re-score and printing, with the GPU fill replaced by a CPU fill), every line was `ok`. Four deliberately wrong copies of the stand-in were each rejected with exit status 1: a wrong left-gap penalty in the fill, a wrong match counter, a checksum one too large, and a traceback that prefers up over diagonal (the same kind of bug `check_c_week9.py` caught in Week 9). The CUDA kernels themselves were not run here; they are exercised by the Colab run.

### Limitations / not yet done

* `--csv` is accepted by `sw_cuda` but prints no `CSV,` lines yet (the C program does, and `run_baseline.py` reads them); it is needed for the Week 12 timing runs (implemented in Week 12).
* The CUDA fill time covers the anti-diagonal loop and the `reduce_best` pass (best cell and checksum over the whole matrix), whereas the C fill tracks the maximum inline. The Week 12 speedup must say what is compared. The device-to-host copy of the matrix is outside the fill time.
* Performance is not addressed in Week 11 (this week is about correctness); see *Plan for Week 12*.
* `compute-sanitizer` has not been run yet (optional notebook cell).

### Open items

- [ ] Colab run of `SW_Week11_CUDA.ipynb` (GPU runtime, one session). Expected: `check_cuda_week11.py --all` ends with `All CUDA results match the C baseline and the reference.`; the length-limit check prints the error and exit code 1; the optional sanitizer lines report 0 errors / 0 hazards. Record the GPU, driver and `nvcc` version shown by the first cell.
- [ ] Commit `cuda/sw_cuda.cu` (Week 11 version), `scripts/check_cuda_week11.py`, `colab/SW_Week11_CUDA.ipynb` and, after the Colab run, `results/week11_cuda_vs_c.txt`.
- [ ] Merge the Week 11 branch into `main`.

### Plan for Week 12

* Take the CUDA timings in the same Colab session as the baseline (re-run `run_baseline.py` there), and report fill vs kernel and total vs total, with allocation, memset, copies and kernel time separate.
* Profile with `nsys`. In the team's Colab run the CUDA fill took about 3 to 4 µs per kernel launch at every size (0.0079 s for 1,999 launches at 1,000; 0.0306 s for 9,999 at 5,000; 0.0787 s for 19,999 at 10,000), which suggests that launch overhead dominates; profiling decides whether the tiled wavefront is needed.
* Larger inputs, limited by GPU memory (4 bytes per cell), and `--csv` output from `sw_cuda`.

### Reproducing the Week 11 checks

On Colab (official results), open `colab/SW_Week11_CUDA.ipynb`, select a GPU runtime, and run the
cells in order. The notebook finds the project folder automatically, builds both programs, runs
the correctness checks, exercises the length-limit error path, and saves the output to
`results/week11_cuda_vs_c.txt`.

For a local Linux/Colab shell, from the repository root:

```bash
cd /content/sw_repo/smith-waterman
mkdir -p bin
gcc -std=c99 -O2 -Wall -Wextra -o bin/sw_seq c/sw_seq.c
nvcc -O3 -o bin/sw_cuda cuda/sw_cuda.cu
python3 scripts/check_cuda_week11.py          # add --all to compare bench_5000 with Python
```

The expected final line is `All CUDA results match the C baseline and the reference.` `--all`
also checks `bench_5000` against the Python traceback.

On a Windows machine with an NVIDIA GPU (development only), open an x64 Native Tools prompt,
change to `smith-waterman/`, and build the two executables:

```bat
mkdir bin
cl /nologo /O2 /W4 /Fobin\ /Febin\sw_seq.exe c\sw_seq.c
nvcc -O3 -o bin\sw_cuda.exe cuda\sw_cuda.cu
python scripts\check_cuda_week11.py
```

With MinGW-w64 instead of MSVC, build the C baseline with
`gcc -std=c99 -O2 -Wall -Wextra -o bin\sw_seq.exe c\sw_seq.c`.
The comparison script finds `bin\sw_seq.exe` and `bin\sw_cuda.exe` automatically; use
`--c-exe PATH` or `--cuda-exe PATH` to select executables in another location.

To inspect one CUDA alignment directly:

```bash
./bin/sw_cuda data/test_gap.fasta
./bin/sw_cuda data/bench_1000.fasta --no-matrix
./bin/sw_cuda data/bench_1000.fasta --no-matrix --time --repeat 10
```

The CUDA and C executables accept the same `--no-matrix`, `--no-traceback`, `--match`,
`--mismatch`, `--gap`, `--time`, `--repeat`, `--warmup`, and `--csv` options. For a
correctness-only run, keep `--no-matrix` for the benchmark inputs to avoid printing the full
matrix.

---

## Week 9 report (completed)

**Milestone:** C traceback; record baseline execution times.
**Deliverable:** verified C program with traceback, and baseline execution times (`results/week9_baseline.csv`, `results/week9_baseline.md`).

### What was done

| # | Task | Result |
|---|------|--------|
| 1 | Traceback | `traceback()` starts at the best cell and follows diagonal, then up, then left, until a 0. Moves are recomputed from `H` and the sequences, so no direction matrix is stored. The aligned strings are built backwards in buffers of `M + N + 1`. |
| 2 | Alignment output | Prints the length (matches / mismatches / gaps), the 1-based ranges `a[i1..i2]`, `b[j1..j2]`, and the aligned pair in 60-column blocks with match bars. |
| 3 | Independent re-score | `rescore_alignment()` scores the aligned strings only (it does not read `H`), and checks that the un-gapped strings equal `a[i1..i2]` and `b[j1..j2]`. The program prints `Re-score : <n> (OK)` and exits with 1 if it differs from the max score. |
| 4 | Flags | `--no-traceback` gives exactly the Week 8 output (checked against the Week 8 build on `test_paper`, `test_nomatch`, `bench_1000`). |
| 5 | Verification script | `scripts/check_c_week9.py` runs `sw_seq` and compares score, cell, aligned strings and ranges with the Python traceback in `check_expected.py` (same priority), and re-scores the parsed strings in Python. |
| 6 | Timing code | `sw_seq` times allocation, fill and traceback separately with a monotonic clock; opt-in flags `--time`, `--repeat N`, `--warmup`, `--csv` (the default output is unchanged). |
| 7 | Baseline run | `scripts/run_baseline.py` and `colab/SW_Week9_Timing.ipynb` take the official timings in one Colab session and write the results files. |

### Results

Scoring +1 / -1 / -2. Every alignment re-scores to the max score.

| File | Max score at cell | Range | Alignment | Re-score |
|------|-------------------|-------|-----------|----------|
| `test_paper` | 3 at H(4,5) | a[2..4], b[3..5] | `GCT` / `GCT` | 3 OK |
| `test_identical` | 8 at H(8,8) | a[1..8], b[1..8] | whole 8-mers | 8 OK |
| `test_nomatch` | 0, no cell | n/a | "No local alignment", traceback skipped | n/a |
| `test_gap` | 10 at H(12,13) | a[1..12], b[1..13] | `ACGTCA-TGCATG` / `ACGTCACTGCATG` | 10 OK |
| `bench_1000` | 160 at H(784,995) | a[566..784], b[776..995] | length 225 (198 matches, 16 mismatches, 11 gaps) | 160 OK |
| `bench_5000` | 805 at H(2313,1448) | a[1298..2313], b[439..1448] | length 1043 (954 matches, 29 mismatches, 60 gaps) | 805 OK |
| `bench_10000` | 1536 at H(5403,9807) | a[3387..5403], b[7808..9807] | length 2069 (1863 matches, 85 mismatches, 121 gaps) | 1536 OK (C only) |

`check_c_week9.py --all` ends with `All C results match the reference.` (strings and ranges equal the
Python traceback on all five inputs it covers); `check_c_week8.py --all` still passes, so the fill and
checksums are unchanged. Custom scoring also re-scores correctly (`test_gap --match 2 --mismatch 1
--gap 3`: 21; `bench_1000 --match 3 --mismatch 2 --gap 1`: 1337).

### Technical decisions

* **Priority** diagonal, then up (gap in b), then left (gap in a); the CUDA traceback (Week 11) must use the same order.
* **Validity** is judged by the re-score and the coordinates. String equality with the Python reference is also checked because both sides use the same fixed priority.
* **Checks can fail.** A scratch build whose traceback prefers up over diagonal on a tie was caught by `check_c_week9.py` on `bench_1000` (strings differ, re-score still OK); a wrong gap penalty in the re-score was caught as `MISMATCH`. Swapping only up and left changed nothing on these inputs, because an up/left tie hardly ever occurs once the diagonal is tried first.

### Baseline timing (official, Colab)

C is the timing baseline for `Speedup = T_sequentialC / T_CUDA`; the Python reference decides correctness for both C and CUDA. The baseline is a plain, single-threaded C implementation, not a SIMD-optimised one like the striped method of [2], so the speedups measured here compare this project's GPU version with that plain baseline and should not be set against speedups published for optimised CPU or GPU implementations [2][3][5]. All official timings come from **one Colab session**, so the whole team uses the same environment and the CUDA timings can be taken on the same kind of machine. Local Windows runs are for development only and are not reported.

**Environment** (recorded in `results/week9_baseline.md`): 13 Nov 2026 12:14; Linux 6.6.159, glibc 2.39; Intel Xeon @ 2.00 GHz, 2 logical CPUs (the C code is single-threaded); Tesla T4, 15360 MiB, driver 580.82.07; gcc 13.3.0, `-std=c99 -O2 -Wall -Wextra`; Python 3.13.16.

**Method**

* **What is timed** (per run): `alloc` = `malloc` + zeroing the whole matrix (so the page faults are charged here, not to the fill; the zeroing goes through a volatile pointer because GCC otherwise turns `malloc` + `memset` into a lazy `calloc`), `fill` = `fill_matrix()` only, `traceback` = `traceback()` only, `total` = the three added. Reading the FASTA file and printing are not timed.
* **Protocol:** warm-up run (run 0, not in the statistics) + 5 timed runs for 1,000 and 5,000, warm-up + 3 for 10,000, each with and without the traceback. The script stops if any run does not reproduce the verified score, cell and checksum; none did.
* **Timer:** `clock_gettime(CLOCK_MONOTONIC)` on Linux/Colab, `QueryPerformanceCounter` on Windows.

**Results** (seconds, median of the timed runs; full = fill + traceback)

| Input | Cells | Runs | Fill median (min - max) | Alloc + zero | Traceback | Total |
|-------|-------|------|-------------------------|--------------|-----------|-------|
| `bench_1000` | 1,002,001 | 5 | **0.0020** (0.0020 - 0.0021) | 0.0001 | 0.000003 | **0.0021** |
| `bench_5000` | 25,010,001 | 5 | **0.0495** (0.0485 - 0.0512) | 0.0464 | 0.000049 | **0.0960** |
| `bench_10000` | 100,020,001 | 3 | **0.2111** (0.2072 - 0.2159) | 0.1925 | 0.000092 | **0.4086** |

Fill-only runs (`--no-traceback`): fill 0.0019 / 0.0508 / 0.1980 s and total 0.0021 / 0.0998 / 0.3859 s for 1,000 / 5,000 / 10,000, within a few percent of the full runs, which confirms the traceback is negligible.

**What the numbers show**

* The fill costs about 2 ns per cell at every size (2.0, 1.98 and 2.11 ns), so the time grows linearly with `M x N`, as expected for a full-matrix method.
* Allocating and zeroing the matrix is not small: at 5,000 and 10,000 it is about as long as the fill (95 MB and 381 MB of page faults). The CUDA timings must therefore report `cudaMalloc`, any memset, copies and kernel time separately, and the speedup must say what it compares: **fill vs kernel** (the part that is parallelised) and **total vs total** (end to end). The denominators are the Fill and Total columns above.
* The spread between runs is within about 5%, so the medians are stable enough to quote to two significant figures.
* These numbers are for this Colab machine only. Do not mix them with the laptop numbers or with a later session; if the baseline is re-run, re-run the CUDA timings in the same session.
* **The 1,000 alloc time is a warm-memory effect.** The per-run `alloc` of `bench_1000` is 0.0017 s and 0.0014 s for runs 0 and 1, then about 0.00014 s from run 2 on; the 0.0001 in the table is the median of the timed runs 1 to 5. The first runs page-fault at about 2 GB/s, the same rate as `bench_5000` (95 MB in 0.046 s) and `bench_10000` (381 MB in 0.19 s). From run 2 on, the 4 MB matrix is most likely served from memory that glibc keeps on its heap after the first `free` (it raises its mmap threshold, up to 32 MB, after freeing a large block), so the zeroing runs at about 30 GB/s. The 95 MB and 381 MB matrices are above that limit, so they page-fault again in every run. This explanation was **not measured** (it can be checked with the minor page-fault counts from `/usr/bin/time -v`). Consequence: the 1,000 total is a warm figure and slightly optimistic; the 5,000 and 10,000 figures include the full cold allocation cost.
* **Scope: memory allocation is reported, not optimised.** The proposal does not specify optimising GPU memory allocation, and the extensive performance engineering in published GPU implementations [3][5] is outside the scope of this project, so it is not tuned here (no pinned host memory, no allocation pooling or reuse, no unified memory, no asynchronous allocation). Host and device allocation, copies and kernel time are measured and reported separately, so their effect on the result is visible and the speedup can be stated both ways (fill vs kernel, total vs total). Optimisation effort goes to the matrix fill, and to the tiled wavefront in Week 12 if profiling shows that launch overhead limits the speedup.

### Open items

- [x] Colab run of `SW_Week9_Timing.ipynb` (same session as the timings): `check_expected.py` printed `All checks passed.`; `check_c_week8.py --all` and `check_c_week9.py --all` each ended with `All C results match the reference.` (six inputs, `bench_5000` included, same scores, cells and checksums as the local runs); the AddressSanitizer + UndefinedBehaviorSanitizer build ran `test_paper`, `test_identical`, `test_nomatch`, `test_gap` and `bench_1000` with `--repeat 2 --warmup`, every alignment re-scored OK, and the cell ended with `sanitizer run finished: no reports`.
- [x] Merge the Week 7, Week 8 and Week 9 branches into `main`: the Week 7 and Week 8 branches were already in `main`; the Week 9 branch is merged with this commit.

### Reproducing the Week 9 checks

From `smith-waterman/`, after building `bin\sw_seq.exe` as in the Week 8 section:

```bat
bin\sw_seq.exe data\test_gap.fasta --no-matrix       :: alignment, ranges, Re-score line
python scripts\check_c_week9.py                       :: C traceback vs Python (add --all for bench_5000)
bin\sw_seq.exe data\bench_1000.fasta --no-matrix --repeat 5 --warmup --csv   :: timing (development only)
```

On Colab (official timings), open `colab/SW_Week9_Timing.ipynb`, or from `smith-waterman/`:

```bash
gcc -std=c99 -O2 -Wall -Wextra -o bin/sw_seq c/sw_seq.c
python3 scripts/run_baseline.py --exe bin/sw_seq      # writes results/week9_baseline.csv / .md
```

---

## Week 8 report

**Milestone:** sequential C: input reading, matrix filling, score tracking.
**Deliverable:** a working C program that outputs the score matrix and the maximum score (`c/sw_seq.c`).

### What was done

| # | Task | Result |
|---|------|--------|
| 1 | FASTA reader | `read_fasta_pair()` accepts exactly two records, upper-cases letters, handles multi-line records, blank lines and CRLF, and rejects non-letters, missing/extra records and empty sequences with an error message. |
| 2 | Matrix filling | `fill_matrix()` computes `H(i,j) = max(0, diag, up, left)` row by row with the Week 7 scoring (+1 / -1 / -2). The matrix is `calloc`-ed, so row 0 and column 0 are the required 0s. |
| 3 | Score tracking | Maximum score and its cell are updated with a strict `>`, so the reported cell is the **first** maximum in row-major order (the shared C/CUDA convention). If every cell is 0 the program reports "no local alignment". |
| 4 | Output | Prints file, lengths, scoring, matrix size in MB, the full matrix for inputs up to 40 x 40, then `Max score` and `Max cell`. `--no-matrix` suppresses the matrix. |
| 5 | Verification against the Python reference | `scripts/check_c_week8.py` runs the compiled program and compares score and best cell with `check_expected.py` on `test_paper`, `test_identical`, `test_nomatch`, `test_gap`, `bench_1000` and (with `--all`) `bench_5000`; the full matrix is compared for the four small tests. |

### Results

Scoring +1 / -1 / -2. Every row below was produced by `sw_seq`; "Python" is the independent reference.

| File | Size (M x N) | Matrix | C: max score at cell | Python: score at cell | Match |
|------|--------------|--------|----------------------|-----------------------|-------|
| `test_paper` | 4 x 5 | 30 cells | **3** at H(4,5) | 3 at (4,5) | yes (matrix compared) |
| `test_identical` | 8 x 8 | 81 cells | **8** at H(8,8) | 8 at (8,8) | yes (matrix compared) |
| `test_nomatch` | 8 x 8 | 81 cells | **0**, no cell | 0 at (0,0) | yes (matrix compared) |
| `test_gap` | 12 x 13 | 182 cells | **10** at H(12,13) | 10 at (12,13) | yes (matrix compared) |
| `bench_1000` | 1,000 x 1,000 | 3.8 MB | **160** at H(784,995) | 160 at (784,995) | yes |
| `bench_5000` | 5,000 x 5,000 | 95.4 MB | **805** at H(2313,1448) | 805 at (2313,1448) | yes |
| `bench_10000` | 10,000 x 10,000 | 381.5 MB | **1536** at H(5403,9807) | not run (pure Python is too slow) | C only |

The `test_paper` matrix printed by the C program is identical to the expected matrix in the
*Test sequences* section below, including H(4,2) = 1.

These scores and cells are the values the CUDA version must reproduce in Week 10-11. No timings
were recorded this week (planned for Week 9).

### Technical decisions

* **Row-major, single pass.** Cells are computed in the order the traceback and the CUDA
  comparison need; no optimisation beyond `-O2` since this is the baseline for the speedup.
* **Full matrix in memory** (`int`, 4 bytes per cell), as planned for traceback: 381.5 MB at 10,000 x 10,000.
* **Size guard.** Sequences longer than 46,000 are rejected so `(M+1) x (N+1) x 4` bytes stays under about 8 GB, and an allocation failure is reported instead of crashing.
* **Scoring** lives in a `Scoring` struct filled from `DEFAULT_MATCH` / `DEFAULT_MISMATCH` / `DEFAULT_GAP` `#define`s, so the CUDA code can use the same values; `--match`, `--mismatch`, `--gap` override them at run time.
* **Checksum.** The program also prints the sum of all matrix cells, so the Week 10 CUDA matrix can be compared with the C matrix on the large inputs without printing them: `bench_1000` 1,563,453; `bench_5000` 1,445,075,095; `bench_10000` 1,009,197,635 (`test_paper` 8, `test_identical` 100, `test_nomatch` 0, `test_gap` 222).

### Limitations / not yet done

* No traceback, so no aligned strings or alignment coordinates yet (Week 9).
* No timing code yet; baseline times come in Week 9.
* `bench_10000` was run in C only. The matrix comparison is limited to inputs up to 40 x 40; larger inputs are compared by score and cell.
* `bench_5000` is only checked when `check_c_week8.py` is run with `--all`.

### Open items

- [ ] Run `check_c_week8.py` on Windows with your compiler and confirm it ends with `All C results match the reference.`
- [ ] Compile and run `sw_seq` on Colab (step 7 of the notebook); the Week 8 results above were produced locally
- [x] Merge the Week 7 and Week 8 branches into `main` (done, both are in `main`)
- [ ] Update Figures 7 and 8 in the proposal (H(4,2) = 1)
- [ ] Move the 23 MB pitch video out of the repository (`git rm --cached "CEPARCO Integrating Project Pitch.mp4"`) and link it here: `<video link>`

### Plan for Week 9

**Deliverable:** verified C program with traceback, and baseline execution times.

* add traceback from the best cell to a 0 (diagonal, then up, then left)
* print the aligned pair and its coordinates; re-score the alignment to confirm it equals the max score
* check against the expected alignments (`test_paper`: `GCT` / `GCT`; `test_gap`: `ACGTCA-TGCATG` / `ACGTCACTGCATG`)
* time the matrix fill on `bench_1000/5000/10000` with repeated runs, and record the machine/GPU session

### Reproducing the Week 8 checks

From `smith-waterman/`:

```bat
mkdir bin
gcc -std=c99 -O2 -Wall -Wextra -o bin\sw_seq.exe c\sw_seq.c         :: MinGW-w64
cl /nologo /O2 /W4 /Fobin\ /Febin\sw_seq.exe c\sw_seq.c             :: or MSVC (x64 Native Tools Command Prompt)
bin\sw_seq.exe data\test_paper.fasta                 :: matrix + max score 3 at H(4, 5) + checksum
bin\sw_seq.exe data\bench_10000.fasta --no-matrix    :: score, cell and checksum only
python scripts\check_c_week8.py                      :: C vs Python reference (add --all for bench_5000)
```

`check_c_week8.py` looks for `bin\sw_seq.exe` (use `--exe PATH` otherwise) and should end with
`All C results match the reference.` Options: `--no-matrix`, `--match N`, `--mismatch N`, `--gap N`
(positive integers, defaults 1 / 1 / 2; the checks use the defaults). Do not commit `bin/`.

---

## Week 7 report (completed)

**Milestone:** finalise scoring parameters and test sequences; set up the Colab notebook and GitHub repository.
**Deliverable:** GitHub repository with README and sample input files.

### What was done

| # | Task | Result |
|---|------|--------|
| 1 | Scoring parameters finalised | match **+1**, mismatch **-1**, gap **-2** (linear). These are the proposal's worked-example values (Section III), so the demo can reproduce that example exactly. |
| 2 | Comparison conventions fixed | Same rules for C and CUDA so outputs can be compared (listed below). |
| 3 | Test sequences prepared | 4 small hand-checkable inputs and 3 benchmark inputs (1,000 / 5,000 / 10,000 bases, the sizes in the proposal) in `data/`. |
| 4 | Expected results derived and independently checked | Hand-derived values for the 4 small inputs, confirmed by an independent pure-Python implementation (`scripts/check_expected.py`) written directly from the recurrence. |
| 5 | Benchmark inputs made reproducible | `scripts/gen_sequences.py` regenerates all three files from a fixed seed; output was compared byte-for-byte with the committed files. |
| 6 | Colab notebook set up | `colab/SW_Week7_Setup.ipynb`: GPU / `nvcc` check, CUDA smoke test, clone, validation of the inputs, environment record. |
| 7 | GitHub repository set up | Branch `build/week7-requirements` with README, sample inputs, scripts and notebook. |

### Technical decisions

* **Scoring:** the standard Smith-Waterman recurrence [1], `H(i,j) = max(0, H(i-1,j-1)+s, H(i-1,j)-d, H(i,j-1)-d)`, with `s = +1` on a match and `-1` on a mismatch, `d = 2`, and row 0 / column 0 equal to 0 (Eq. 1 and Eq. 2 of the proposal). Run time does not depend on these values, so they are not a performance variable.
* **Matrix:** `(M+1) x (N+1)`; sequence *a* down the rows, sequence *b* across the columns.
* **Best cell:** the *first* cell in row-major order holding the maximum score, so C and CUDA report the same cell.
* **Traceback:** from the best cell until a 0 is reached; at each cell try diagonal, then up (gap in *b*), then left (gap in *a*), as in the proposal's pseudocode.
* **Validity of an alignment:** several optimal alignments can exist, so results are compared by score, coordinates, and by re-scoring the reconstructed alignment (Section IV of the proposal), not by string equality alone.
* **Data types:** 32-bit scores, full matrix kept for traceback; a 10,000 x 10,000 input needs about 380 MB.
* **Input:** FASTA with exactly two records, letters only; sequence 1 runs down the rows.

### Test sequences and expected results

| File | Purpose | Expected (+1 / -1 / -2) |
|------|---------|-------------------------|
| `test_paper.fasta` | the proposal's worked example, `AGCT` (rows) vs `ATGCT` (columns) | score **3** at H(4,5); `GCT` / `GCT`; a[2..4], b[3..5] |
| `test_identical.fasta` | identical 8-mers | score **8** at H(8,8); whole sequences align |
| `test_nomatch.fasta` | `AAAAAAAA` vs `CCCCCCCC` | score **0**; no local alignment |
| `test_gap.fasta` | `ACGTCATGCATG` vs the same with one extra `C` | score **10** at H(12,13); `ACGTCA-TGCATG` / `ACGTCACTGCATG` (12 matches, 1 gap) |
| `bench_1000/5000/10000.fasta` | random DNA with a planted, mutated shared region (20% of the length, 10% mutations) | scored by the C baseline in Week 9 |

Expected score matrix for `test_paper.fasta`:

```
        0  1  2  3  4  5
           A  T  G  C  T
  0     0  0  0  0  0  0
  1 A   0  1  0  0  0  0
  2 G   0  0  0  1  0  0
  3 C   0  0  0  0  2  0
  4 T   0  0  1  0  0  3
```

### Verification

| Check | Where | Result |
|-------|-------|--------|
| 4 small inputs vs hand-derived scores, coordinates, alignments, and the full worked-example matrix (`check_expected.py`) | local, Python 3 | pass |
| `check_expected.py` fails when a parameter is changed (gap 2 -> 1) | local | fails (as intended) |
| 3 benchmark files regenerate identically from seed 1 | Google Colab | pass (`identical` x 3) |
| `check_expected.py` on Colab | Google Colab | **to confirm** |
| CUDA smoke test prints `-> OK` | Google Colab | **to confirm** |

### Issues found and how they were resolved

1. **Error in the proposal's Figure 7.** The figure shows 0 at H(4,2); the correct value is **1** (a[4] = T matches b[2] = T and H(3,1) = 0). The maximum score and the `GCT` alignment are unaffected. *Action:* correct Figures 7 and 8 in the proposal; the matrix above is the corrected one.
2. **Colab notebook bug.** The benchmark-regeneration cell used a `for` loop with `!` shell commands; Colab did not expand the loop variable, so the generator received an empty `--length` and every file was wrongly reported as `DIFFERENT`. *Fix:* the cell is now a `%%bash` cell; all three files report `identical`.
3. **Repository layout.** The project folder was copied into the repository as `smith-waterman/smith-waterman/`, so `scripts/check_expected.py` was not found from the clone root. *Fix:* the notebook now locates the project root automatically. *Recommended:* flatten the layout so `data/`, `scripts/`, `colab/` sit at the repository root.

### Open items to close Week 7

- [x] Colab environment recorded (12 Nov 2026): Tesla T4 (15360 MiB), driver 580.82.07, CUDA 13.0 (`nvcc` 13.0.88), Python 3.13.16, gcc 13.3.0
- [x] `check_expected.py` prints `All checks passed.` and the CUDA smoke test prints `-> OK` on Colab
- [x] Merge `build/week7-requirements` into `main` (done)
- [ ] Update Figures 7 and 8 in the proposal (H(4,2) = 1)
- [ ] Optional: flatten the repository layout

### Risks and notes

* **Colab GPU varies** between sessions (usually a T4). The GPU model is recorded with every set of timings, and all final timings come from a single session so C and CUDA run on the same machine.
* **Memory:** the full matrix is stored for traceback (about 380 MB at 10,000 x 10,000), so larger inputs are limited by GPU memory.
* **Baseline is correct and timed.** The C score/cell results are verified (Week 8) and the baseline times were recorded on Colab in Week 9 (see the Week 9 report).
* **Speedup is not yet known.** One kernel launch per anti-diagonal adds launch overhead; the tiled wavefront approach is the planned fallback in Week 12 if profiling shows it limits speedup. Optimised GPU implementations [3][5] are the reference point for what is achievable; the goal here is a correct, measured C-versus-CUDA comparison of a basic wavefront kernel, not record speed.

## Repository contents (as of Week 12)

```
data/                      test_*.fasta (hand-checkable) and bench_*.fasta (1k / 5k / 10k / 15k / 20k)
scripts/gen_sequences.py   reproducible generator for the benchmark inputs
scripts/check_expected.py  independent Python check of the expected results
scripts/check_c_week8.py   compares the C program with the Python reference (score, cell, matrix)
scripts/check_c_week9.py   compares the C traceback with the Python reference (alignment, ranges, re-score)
c/sw_seq.c                 sequential C baseline (Week 8: input, matrix filling, score tracking; Week 9: traceback)
cuda/sw_cuda.cu            CUDA version (Week 10: anti-diagonal matrix fill; reuses the Week 9 traceback; Week 11: CUDA error checks; Week 12: tiled wavefront kernel, separated timing, `--csv`)
scripts/check_cuda_week11.py compares the CUDA full alignment with the C program and the Python reference
scripts/run_baseline.py    records the baseline C times (CSV + markdown summary in results/)
scripts/run_week12.py      paired C/CUDA timing, correctness comparison, speedups and CSV/Markdown results
colab/SW_Week7_Setup.ipynb Colab notebook: GPU / nvcc check, clone, validate inputs
colab/SW_Week9_Timing.ipynb Colab notebook: build, correctness checks, sanitizers, baseline timings
colab/SW_Week11_CUDA.ipynb Colab notebook: build C and CUDA, compare the CUDA alignment with C, error checks, compute-sanitizer
colab/SW_Week12_Performance.ipynb Colab notebook: paired C/CUDA timings, 15k / 20k inputs, Nsight Systems profiles
results/                   week9_baseline.* (Week 9), week11_results/ (Week 11), week12_results/ (Week 12: paired timings, session baseline, nsys profiles)
```

## Reproducing the Week 7 checks

```bat
python scripts\check_expected.py                       :: expect: All checks passed.
python scripts\gen_sequences.py --length 10000 --seed 1 --out b10k.fasta
fc b10k.fasta data\bench_10000.fasta
del b10k.fasta
```

Or open `colab/SW_Week7_Setup.ipynb` in Google Colab with a GPU runtime and run all cells.
The Week 8 commands are listed under *Reproducing the Week 8 checks*, the Week 9 commands under *Reproducing the Week 9 checks*, the Week 11 commands under *Reproducing the Week 11 checks* and the Week 12 commands under *Reproducing the Week 12 results*.

## References

Numbering of [1]-[5] follows the project proposal; [6] and [7] were added to cite the earlier work
mentioned in the Background.

[1] T. F. Smith and M. S. Waterman, "Identification of common molecular subsequences,"
J. Mol. Biol., vol. 147, no. 1, pp. 195-197, Mar. 1981, doi: 10.1016/0022-2836(81)90087-5.

[2] M. Farrar, "Striped Smith-Waterman speeds database searches six times over other SIMD
implementations," Bioinformatics, vol. 23, no. 2, pp. 156-161, Jan. 2007,
doi: 10.1093/bioinformatics/btl582.

[3] A. Khajeh-Saeed, S. Poole, and J. B. Perot, "Acceleration of the Smith-Waterman algorithm
using single and multiple graphics processors," J. Comput. Phys., vol. 229, no. 11,
pp. 4247-4258, Jun. 2010, doi: 10.1016/j.jcp.2010.02.009.

[4] A. Coghlan, "The Smith-Waterman algorithm," Wellcome Trust Sanger Institute, SlideShare.
[Online]. Available: https://www.slideshare.net/slideshow/the-smith-waterman-algorithm/16572305

[5] B. Schmidt, F. Kallenborn, A. Chacon, and C. Hundt, "CUDASW++4.0: Ultra-fast GPU-based
Smith-Waterman protein sequence database search," BMC Bioinformatics, vol. 25, Art. no. 342,
Nov. 2024, doi: 10.1186/s12859-024-05965-6.

[6] S. B. Needleman and C. D. Wunsch, "A general method applicable to the search for similarities
in the amino acid sequence of two proteins," J. Mol. Biol., vol. 48, no. 3, pp. 443-453, Mar. 1970.

[7] S. F. Altschul, W. Gish, W. Miller, E. W. Myers, and D. J. Lipman, "Basic local alignment search
tool," J. Mol. Biol., vol. 215, no. 3, pp. 403-410, Oct. 1990.