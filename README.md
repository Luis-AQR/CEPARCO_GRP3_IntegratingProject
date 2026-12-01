# Smith-Waterman: Full Alignment Reconstruction, C vs CUDA

**Course:** Advanced Computer Architecture 1 (CEPARCO), Integrating Project
**Group 3:** Alcasid, Aizy; Bilanes, Kendrick; Corpuz, Gerald; Roa, Luis

This project builds on the Smith-Waterman local alignment algorithm [1] and on earlier work that
accelerated it with SIMD instructions and graphics processors [2][3][5]. Following that line of work,
it implements the algorithm twice, a sequential **C** baseline and a **CUDA** version that fills the
scoring matrix along anti-diagonals (one kernel launch per anti-diagonal, plus a 32 x 32 tiled
wavefront added in Week 12), and compares them on identical inputs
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

A _global_ alignment, the problem addressed by Needleman and Wunsch [6], forces the whole of both
sequences to line up. That is the wrong question when only a part of each sequence is related,
which is why a local method is used here.

### How it works

As defined in [1] and described in [4], the algorithm builds a scoring matrix `H` of `(M+1) x (N+1)` cells, where `H(i,j)` is the best
score of any alignment that ends at the i-th symbol of sequence _a_ and the j-th symbol of
sequence _b_. It has three steps:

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
The complete matrix for this example is shown under _Test sequences and expected results_.

### Why it needs parallelising

Every cell of the matrix is computed, so both running time and memory grow with `M x N`
(the full matrix is kept for the traceback). A 10,000 x 10,000 comparison is 100 million cells.
This cost is why heuristic search tools such as BLAST [7] were developed: they skip most of the
matrix to run faster, but they can miss the optimal alignment. A second line of research keeps the
exact algorithm and makes it faster: Farrar's striped SIMD implementation for CPUs [2], Smith-Waterman
on single and multiple graphics processors [3], and, more recently, CUDASW++ 4.0 for GPU-based protein
database search [5]. This project follows that second line and processes the full matrix to keep maximum
sensitivity, but at a much smaller scale: a plain anti-diagonal CUDA kernel and a simple tiled variant of it, not the optimised designs
of [2], [3] and [5].

Parallelism is possible because `H(i,j)` depends only on its left, upper and upper-left
neighbours. All cells on the same anti-diagonal (`i + j` constant) therefore do not depend on
each other and can be computed at the same time by GPU threads. Processing the matrix along its
anti-diagonals (a wavefront) is a well-known way to expose this parallelism, and the CUDA version in
this project does exactly that, one anti-diagonal per kernel launch (or, in the tiled variant, one tile
anti-diagonal per launch).

### Use cases

The algorithm was introduced for molecular sequences [1], and that remains the setting for which it
is still being optimised [2][5]. The same question, "which parts of these two sequences are alike,
even if the rest is not?", also arises in other fields where the sequences can contain small
differences; the proposal names the examples below:

| Field                         | What is compared                                                                | What a local alignment finds                                                                            |
| ----------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| **Bioinformatics / genetics** | DNA, RNA or protein sequences; a query against a large sequence database [2][5] | shared genes, conserved regions or motifs between otherwise different sequences                         |
| **Plagiarism detection**      | words in sentences or documents; notes in songs                                 | copied or lightly reworded passages and melodies, even with words or notes inserted, removed or changed |
| **Cybersecurity**             | malware binaries                                                                | shared code fragments and attack patterns between samples, even when the surrounding code differs       |

Exactness matters in these settings: a missed match can be a missed gene, an undetected copied
passage or an unrecognised malware variant.

---

## Progress at a glance

| Week   | Milestone (from the proposal)                                                               | Status                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ------ | ------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 7      | Finalise scoring parameters and test sequences; set up Colab notebook and GitHub repository | **Done** - Colab confirmed; merged into `main`                                                                                                                                                                                                                                                                                                                                                                                                           |
| **8**  | Sequential C: input reading, matrix filling, score tracking                                 | **Done** (see _Week 8 report_) - C output matches the Python reference on all 6 inputs checked                                                                                                                                                                                                                                                                                                                                                           |
| 9      | C traceback; record baseline execution times                                                | **Done** - C traceback verified against the Python reference; baseline times recorded on Colab (T4 session, 13 Nov 2026), and the Colab correctness and sanitizer checks passed (see _Week 9 report_)                                                                                                                                                                                                                                                    |
| 10     | Mid-project demo: C baseline + working CUDA matrix filling                                  | **Done** - demo presented ([video](https://drive.google.com/file/d/1oX8Yn2ChGQtHUBQ02EoN5NlSAoPRj2Sp/view?usp=sharing), [slides](https://canva.link/hcmo1tbl0zlwjjb); copies in the repository root as `[CEPARCO] Group 3 Mid-project demo.mp4` / `.pdf`). The team's Colab run of `sw_cuda` reproduces the C score, cell, range, counts and checksum on all three benchmarks (recorded in the _Week 11 report_; no separate Week 10 report was written) |
| 11     | CUDA traceback and alignment reconstruction; compare with C                                 | **Done** - Colab run confirmed (30 Nov 2026, Tesla T4) and recorded in `results/week11_cuda_vs_c.txt`: all 7 default and 4 custom-scoring comparisons passed, the 46,000-base limit failed with exit code 1, and `compute-sanitizer` reported 0 errors / 0 hazards (see _Week 11 report_)                                                                                                                                                                |
| **12** | Larger inputs, `nsys` profiling, speedup; tiled wavefront if launch overhead is high        | **Done** - Colab run completed (1 Dec 2026, Tesla T4) and recorded in `results/week12/`: 32 x 32 tiled wavefront (`fill_tile_wave`) achieves up to **10.20x** fill speedup (`15k`) and **1.32x** end-to-end speedup over sequential C, and `nsys` confirms a **40.7x** drop in host `cudaLaunchKernel` API time on `bench_10000` (see _Week 12 report_)                                                                                                  |
| 13     | Documentation and demo                                                                      | **Done** - root and `smith-waterman/` READMEs merged into this one file. The slides and the demonstration video is saved in the project root.                                                                                                                                                                                                                                                                                                            |

---

## Using the code

This part describes the code as it is now. The weekly reports below record how it got there.

### Repository contents

```
README.md                        this file (the only README with content; smith-waterman/README.md points here)
proposal/                        project proposal (PDF) and pitch video
[CEPARCO] Group 3 Mid-project demo.mp4 / .pdf   mid-project demo video and slides (Week 10)
smith-waterman/
  c/sw_seq.c                     sequential C baseline (Week 8: input, matrix fill, score tracking; Week 9: traceback, re-score, timing)
  cuda/sw_cuda.cu                CUDA version (Week 10: anti-diagonal fill; Week 11: CPU traceback, CUDA error checks;
                                 Week 12: 32 x 32 tiled wavefront (default), --kernel, detailed CSV timing)
  cuda/sw_cuda.ipynb             Week 10 Colab notebook with the original matrix-fill-only CUDA program (superseded by sw_cuda.cu)
  data/test_*.fasta              four hand-checkable inputs
  data/bench_*.fasta             benchmarks: 1,000 / 5,000 / 10,000 / 15,000 / 20,000 bases (seed 1)
  scripts/gen_sequences.py       reproducible generator for the benchmark inputs
  scripts/check_expected.py      independent Python reference; checks the expected results of the test inputs
  scripts/check_c_week8.py       C vs Python: score, cell, matrix
  scripts/check_c_week9.py       C vs Python: alignment, ranges, re-score
  scripts/check_cuda_week11.py   CUDA vs C vs Python: full alignment, checksum, custom scoring
  scripts/run_baseline.py        C baseline timings -> results/week9_baseline.csv / .md
  scripts/run_week12.py          paired C/CUDA timings and speedups -> results/week12/week12_cuda.csv / .md
  colab/SW_Week7_Setup.ipynb     GPU / nvcc check, clone, input validation
  colab/SW_Week9_Timing.ipynb    C checks, sanitizers, baseline timings
  colab/SW_Week11_CUDA.ipynb     C vs CUDA comparison, length limit, compute-sanitizer
  colab/SW_Week12_Performance.ipynb  paired timings on 1k-20k, Nsight Systems profiles
  results/week9_baseline.*       Week 9 C baseline (13 Nov 2026)
  results/week11_cuda_vs_c.txt   Week 11 comparison output (30 Nov 2026)
  results/week12/                Week 12 timings, session baseline and nsys profiles (1 Dec 2026)
  results/week13_page_faults.txt page-fault counts behind the Week 9 allocation explanation (1 Dec 2026)
  bin/                           compiled sw_seq / sw_cuda (created by the build; do not commit)
```

### Scoring parameters and conventions

Linear gap penalty, exactly Eq. 1 and Eq. 2 of the proposal, with the standard recurrence [1]
`H(i,j) = max(0, H(i-1,j-1)+s, H(i-1,j)-d, H(i,j-1)-d)`:

| Parameter      | Value                    |
| -------------- | ------------------------ |
| match, _m_     | +1                       |
| mismatch, _mu_ | -1                       |
| gap, _d_       | -2 (once per gap column) |

These are the values of the proposal's worked example (Section III), so the demo can reproduce that example exactly.
Run time does not depend on them, so they are not a performance variable. Both programs accept `--match N`,
`--mismatch N` and `--gap N` (positive integers) to change them at run time; the defaults are used for every
documented result and check unless stated otherwise.

Conventions shared by the C and CUDA programs, so their outputs can be compared:

- **Matrix:** `(M+1) x (N+1)`, sequence _a_ (length M) down the rows, sequence _b_ (length N) across the columns; row 0 and column 0 are 0.
- **Best cell:** the _first_ cell in row-major order holding the maximum score.
- **Traceback:** start at the best cell, stop at a 0; at each cell try diagonal, then up (gap in _b_), then left (gap in _a_), the order of the proposal's pseudocode.
- **Several optimal alignments** can exist, so a result is judged by score, coordinates and by re-scoring the reconstructed alignment (proposal Section IV), not by string equality alone.
- **Integers:** 32-bit scores; the full matrix is kept for the traceback, so a 10,000 x 10,000 input needs about 381 MiB (400 MB), and 20,000 x 20,000 about 1.49 GiB, on the host and again on the GPU.
- **Input:** a FASTA file with **exactly two** records. Sequence 1 runs down the rows, sequence 2 across the columns. Letters only (case-insensitive); multi-line records, blank lines and CRLF line endings are fine. Sequences longer than 46,000 are rejected.

### Test sequences and expected results

Expected values for the four small inputs were derived by hand from the recurrence and are re-checked by
`scripts/check_expected.py`.

| File                          | Purpose                                                                                                      | Expected (+1 / -1 / -2)                                                         |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| `test_paper.fasta`            | the proposal's worked example, `AGCT` (rows) vs `ATGCT` (columns)                                            | score **3** at H(4,5); `GCT` / `GCT`; a[2..4], b[3..5]                          |
| `test_identical.fasta`        | identical 8-mers                                                                                             | score **8** at H(8,8); whole sequences align                                    |
| `test_nomatch.fasta`          | `AAAAAAAA` vs `CCCCCCCC`                                                                                     | score **0**; no local alignment                                                 |
| `test_gap.fasta`              | `ACGTCATGCATG` vs the same with one extra `C`                                                                | score **10** at H(12,13); `ACGTCA-TGCATG` / `ACGTCACTGCATG` (12 matches, 1 gap) |
| `bench_1000/5000/10000.fasta` | random DNA with a planted, mutated shared region (20% of the length, 10% mutations); sizes from the proposal | scored by the C baseline (_Week 8 report_, _Week 9 report_)                     |
| `bench_15000/20000.fasta`     | same generator and seed, added in Week 12                                                                    | score 2365 / 3174 (_Week 12 report_)                                            |

Expected score matrix for `test_paper.fasta` (H(4,2) = 1 corrects Figure 7 of the proposal; see the _Week 7 report_):

```
        0  1  2  3  4  5
           A  T  G  C  T
  0     0  0  0  0  0  0
  1 A   0  1  0  0  0  0
  2 G   0  0  0  1  0  0
  3 C   0  0  0  0  2  0
  4 T   0  0  1  0  0  3
```

### What the programs do

- **`sw_seq` (C).** Reads the FASTA pair and rejects non-letters, missing or extra records and empty sequences. Fills the matrix row by row and tracks the first maximum ("no local alignment" if every cell is 0). Prints the matrix for inputs up to 40 x 40, then `Max score`, `Max cell` and a checksum (the sum of all cells, so large matrices can be compared without printing them). Then it traces back, prints the alignment (length, matches / mismatches / gaps, 1-based ranges, 60-column blocks) and re-scores it independently of the matrix (`Re-score : <n> (OK)`, exit code 1 if it differs).
- **`sw_cuda` (CUDA).** Same input, options and output format. Fills the matrix on the GPU with either the 32 x 32 tiled wavefront (`fill_tile_wave`, default: one launch per tile anti-diagonal, one 32-thread block per tile) or the original one-launch-per-anti-diagonal kernel (`fill_diag`, `--kernel anti`). `reduce_best` finds the best score and cell (score and complement of the cell index packed in one 64-bit key, `atomicMax`) and the checksum (`atomicAdd`). The matrix is copied back and the traceback and re-score run on the CPU (proposal Section IV). Every CUDA call is checked, so a failure such as running out of GPU memory stops with a message and exit code 1.

### Command-line options

| Option                                 | `sw_seq` | `sw_cuda` | Meaning                                                              |
| -------------------------------------- | :------: | :-------: | -------------------------------------------------------------------- |
| `--no-matrix`                          |    ✓     |     ✓     | don't print the matrix (it is only printed for inputs up to 40 x 40) |
| `--no-traceback`                       |    ✓     |     ✓     | skip the traceback (Week 8 output)                                   |
| `--match N`, `--mismatch N`, `--gap N` |    ✓     |     ✓     | scoring override (positive integers; defaults 1 / 1 / 2)             |
| `--time`                               |    ✓     |     ✓     | print the time breakdown of one run                                  |
| `--repeat N`                           |    ✓     |     ✓     | N timed runs; print min / median / mean                              |
| `--warmup`                             |    ✓     |     ✓     | add an extra run 0 that is left out of the statistics                |
| `--csv`                                |    ✓     |     ✓     | also print machine-readable `CSV,...` lines, one per run             |
| `--kernel tiled\|anti`                 |          |     ✓     | fill kernel (default `tiled`)                                        |
| `--help`                               |          |     ✓     | usage                                                                |

Use the optimised builds below for anything timed.

### Build, run and check

**On Colab (official results).** All reported timings come from Colab, with C and CUDA timed in the same session.

1. Open the notebook and choose _Runtime -> Change runtime type -> GPU_ (usually a T4; the GPU is recorded by the first cell).
2. In the clone cell, set `REPO_URL` and `BRANCH` (normally `main`).
3. Run all cells top to bottom in one session.
4. Download the results zip from the last cell and commit its files under `smith-waterman/results/` at the paths below. Do not commit results from a session that was not on Colab.

| Notebook                            | What it does                                                                                 | Writes                               |
| ----------------------------------- | -------------------------------------------------------------------------------------------- | ------------------------------------ |
| `colab/SW_Week7_Setup.ipynb`        | GPU / `nvcc` check, CUDA smoke test, clone, input validation                                 | n/a                                  |
| `colab/SW_Week9_Timing.ipynb`       | C build, Week 7-9 checks, AddressSanitizer / UBSan run, C baseline timings                   | `results/week9_baseline.csv` / `.md` |
| `colab/SW_Week11_CUDA.ipynb`        | C and CUDA build, C vs CUDA vs Python comparison, length-limit check, `compute-sanitizer`    | `results/week11_cuda_vs_c.txt`       |
| `colab/SW_Week12_Performance.ipynb` | Week 7-11 checks, same-session C baseline, 15k / 20k inputs, paired timings, `nsys` profiles | `results/week12/`                    |

**From a shell (Colab terminal, Linux or WSL with an NVIDIA GPU).** From `smith-waterman/` (on Colab, `cd /content/sw_repo/smith-waterman`):

```bash
mkdir -p bin
gcc -std=c99 -O2 -Wall -Wextra -o bin/sw_seq c/sw_seq.c
nvcc -O3 -lineinfo -o bin/sw_cuda cuda/sw_cuda.cu

python3 scripts/check_expected.py            # All checks passed.
python3 scripts/check_c_week8.py --all       # All C results match the reference.
python3 scripts/check_c_week9.py --all       # All C results match the reference.
python3 scripts/check_cuda_week11.py --all   # All CUDA results match the C baseline and the reference.

python3 scripts/run_baseline.py --exe bin/sw_seq                       # C baseline -> results/week9_baseline.csv / .md
python3 scripts/run_week12.py --repeat 3 --out-dir results/week12       # paired C/CUDA timings -> results/week12/week12_cuda.csv / .md
```

`--all` adds `bench_5000` to the Python comparisons. Every check exits with 1 and marks the input with `FAIL`
if anything differs. `run_week12.py` stops with an error if any paired C/CUDA run differs in score, best cell
or checksum.

Single runs:

```bash
./bin/sw_cuda data/test_gap.fasta                                     # full output, matrix included
./bin/sw_cuda data/bench_1000.fasta --no-matrix --time --repeat 10
./bin/sw_cuda data/bench_10000.fasta --no-matrix --kernel tiled --time --repeat 10 --csv
./bin/sw_cuda data/bench_10000.fasta --no-matrix --kernel anti  --time --repeat 10 --csv
```

Profiling (as in the Week 12 notebook; kept separate from the timing runs because instrumentation adds overhead):

```bash
mkdir -p results/week12/nsys
nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt --stats=true -o results/week12/nsys/tiled_10000 \
    ./bin/sw_cuda data/bench_10000.fasta --no-matrix --no-traceback --kernel tiled
nsys stats --force-export=true --report cuda_api_sum,cuda_gpu_kern_sum results/week12/nsys/tiled_10000.nsys-rep
```

**On Windows (development only; not used for reported timings).** From `smith-waterman/`, in an _x64 Native Tools
Command Prompt for VS_ for MSVC / `nvcc`:

```bat
mkdir bin
gcc -std=c99 -O2 -Wall -Wextra -o bin\sw_seq.exe c\sw_seq.c         :: MinGW-w64
cl /nologo /O2 /W4 /Fobin\ /Febin\sw_seq.exe c\sw_seq.c             :: or MSVC
nvcc -O3 -o bin\sw_cuda.exe cuda\sw_cuda.cu                         :: needs an NVIDIA GPU + CUDA Toolkit
python scripts\check_expected.py
python scripts\check_c_week8.py
python scripts\check_c_week9.py
python scripts\check_cuda_week11.py
bin\sw_seq.exe data\bench_1000.fasta --no-matrix --repeat 5 --warmup --csv
```

The check scripts find `bin\sw_seq(.exe)` and `bin\sw_cuda(.exe)` automatically; use `--exe PATH`
(`check_c_week8.py`, `check_c_week9.py`, `run_baseline.py`) or `--c-exe PATH` / `--cuda-exe PATH`
(`check_cuda_week11.py`) for executables elsewhere. Use `python3` instead of `python` if that is what your
machine has.

**Regenerating the benchmark inputs.** All benchmark files come from one generator with seed 1, and the
committed files are byte-identical to its output:

```bash
python3 scripts/gen_sequences.py --length 10000 --seed 1 --out /tmp/b10k.fasta
cmp /tmp/b10k.fasta data/bench_10000.fasta && echo identical      # Windows: fc b10k.fasta data\bench_10000.fasta
```

Use `--length 1000`, `5000`, `15000` or `20000` for the others.

### Expected output

`python3 scripts/check_cuda_week11.py --all` (the Colab run of 30 Nov 2026, `results/week11_cuda_vs_c.txt`):

```
Default scoring (+1 / -1 / -2): C vs CUDA on every input, CUDA vs Python where it is fast
  ok   test_paper       score 3 at (4, 5)  len 3 range (2, 4, 3, 5)  C = CUDA = Python  (matrix compared)
  ok   test_identical   score 8 at (8, 8)  len 8 range (1, 8, 1, 8)  C = CUDA = Python  (matrix compared)
  ok   test_nomatch     score 0 at (0, 0)  no alignment  C = CUDA = Python  (matrix compared)
  ok   test_gap         score 10 at (12, 13)  len 13 range (1, 12, 1, 13)  C = CUDA = Python  (matrix compared)
  ok   bench_1000       score 160 at (784, 995)  len 225 range (566, 784, 776, 995)  C = CUDA = Python
  ok   bench_5000       score 805 at (2313, 1448)  len 1043 range (1298, 2313, 439, 1448)  C = CUDA = Python
  ok   bench_10000      score 1536 at (5403, 9807)  len 2069 range (3387, 5403, 7808, 9807)  C = CUDA (Python not run)

Custom scoring (+match / -mismatch / -gap): C vs CUDA and Python
  ok   test_paper       +2/-3/-1  score 7 at (4, 5)  len 5 range (1, 4, 1, 5)  C = CUDA = Python  (matrix compared)
  ok   test_gap         +2/-1/-3  score 21 at (12, 13)  len 13 range (1, 12, 1, 13)  C = CUDA = Python  (matrix compared)
  ok   test_identical   +3/-1/-2  score 24 at (8, 8)  len 8 range (1, 8, 1, 8)  C = CUDA = Python  (matrix compared)
  ok   bench_1000       +3/-2/-1  score 1337 at (797, 1000)  len 1028 range (1, 797, 85, 1000)  C = CUDA = Python

All CUDA results match the C baseline and the reference.
```

The end of `./bin/sw_cuda data/test_gap.fasta` (identical for `sw_seq`):

```
Max score: 10
Max cell : H(12, 13)

Alignment: length 13 (12 matches, 0 mismatches, 1 gaps)
Range    : a[1..12], b[1..13]

  a      1  ACGTCA-TGCATG
            |||||| ||||||
  b      1  ACGTCACTGCATG

Re-score : 10 (OK)
Checksum : 222 (sum of all matrix cells)
```

---

## Week 12 report (completed)

**Milestone:** Larger inputs, `nsys` profiling and speedup; tiled wavefront if launch overhead is high.
**Deliverable:** CUDA program with a tiled wavefront and detailed timing, a paired C/CUDA timing script, a Colab notebook that collects the measurements, and recorded timings and `nsys` profiles (`cuda/sw_cuda.cu`, `scripts/run_week12.py`, `colab/SW_Week12_Performance.ipynb`, `results/week12/`).

**Status:** completed on Google Colab (1 Dec 2026, Tesla T4). All paired C/CUDA timings across 1k to 20k bases and Nsight Systems profiles for both kernels on `bench_10000` are recorded in `results/week12/`.

### Why a tiled wavefront

The Week 11 Colab timings showed the CUDA fill taking about 3 to 4 µs per kernel launch at every size (0.0079 s for 1,999 launches at 1,000; 0.0306 s for 9,999 at 5,000; 0.0787 s for 19,999 at 10,000), which suggests that launch overhead dominates. The tiled path was added to test that: it needs one launch per tile anti-diagonal instead of one per cell anti-diagonal (625 instead of 19,999 launches at 10,000 x 10,000). `nsys` profiling is what confirms or rejects the explanation.

### What was done

| #   | Task                        | Result                                                                                                                                                                                                                                                                                                                                                                                                      |
| --- | --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Tiled wavefront kernel      | `fill_tile_wave` computes 32 x 32 tiles (`TILE_SIZE`); the tiles on one tile anti-diagonal run as one launch (one block per tile, 32 threads per block), and each block computes its tile's local diagonals with block barriers. `--kernel tiled` is the default; `--kernel anti` keeps the original `fill_diag` path for comparison and profiling.                                                         |
| 2   | Detailed timing and `--csv` | `sw_cuda` reports allocation, memset, host-to-device copy, matrix kernel, `reduce_best`, device-to-host copy, device cleanup, traceback and total separately. `fill_s` is the CUDA-event time of the matrix kernel plus the reduction; `total_s` includes allocation, copies, zeroing, fill and the CPU traceback (FASTA reading and printing are outside the timed region). `--csv` emits one row per run. |
| 3   | Paired timing script        | `scripts/run_week12.py` runs `sw_seq` and `sw_cuda` (both `anti` and `tiled`) on 1k, 5k, 10k, 15k and 20k with a warm-up run, stops with an error if the score, best cell or checksum of any paired run differs, and writes `results/week12/week12_cuda.csv` and `week12_cuda.md`. Warm-up rows are left out of the summary.                                                                                |
| 4   | Larger inputs               | `bench_15000` and `bench_20000` from `gen_sequences.py` with the same generator and seed 1 as the earlier benchmarks (generated by the notebook; also present in `data/`).                                                                                                                                                                                                                                  |
| 5   | Colab notebook              | `colab/SW_Week12_Performance.ipynb`: environment record, clone and build, the Week 7-11 checks, a re-run of the C baseline in the same session (written to `results/week12/session_baseline`), the 15k / 20k inputs, the paired timing run, `nsys` profiles of both kernels on `bench_10000`, and a zip of the results for download.                                                                        |

### Results

**Colab environment** (recorded in `SW_Week12_Performance.ipynb`): 1 Dec 2026 00:52 PHT (UTC+8); Linux 6.6.159, Intel Xeon @ 2.00 GHz (2 logical CPUs); Tesla T4 (15360 MiB), driver 580.82.07, CUDA 13.0 (`nvcc` V13.0.88), `gcc 13.3.0`, Python 3.13.16, NVIDIA Nsight Systems 2025.3.1.0.

#### Paired C vs CUDA timings (`results/week12/week12_cuda.md`)

Scoring +1 / -1 / -2. Warm-up excluded; values are medians in seconds across 3 measured runs per input. Every CUDA run reproduced the sequential C score, best cell, and matrix checksum (`bench_15000`: score 2365 at H(8843,8956), checksum 27,161,009,719; `bench_20000`: score 3174 at H(19900,7730), checksum 6,793,558,534).

`CUDA fill` is the GPU event time for the matrix fill kernel (`fill_diag` or `fill_tile_wave`) plus `reduce_best`. `CUDA total` is the end-to-end wall time including host/device allocation, matrix zeroing, host-to-device and device-to-host copies, fill, and CPU traceback (`Fill speedup = C fill / CUDA fill`; `Total speedup = C total / CUDA total`).

| Input         | C fill (s) | CUDA fill, `anti` (s) | CUDA fill, `tiled` (s) | Fill speedup (`anti` / `tiled`) | C total (s) | CUDA total, `anti` (s) | CUDA total, `tiled` (s) | Total speedup (`anti` / `tiled`) |
| ------------- | ---------- | --------------------- | ---------------------- | ------------------------------- | ----------- | ---------------------- | ----------------------- | -------------------------------- |
| `bench_1000`  | 0.002111   | 0.007317              | 0.001241               | 0.29x / **1.70x**               | 0.002258    | 0.009219               | 0.004055                | 0.24x / **0.56x**                |
| `bench_5000`  | 0.053400   | 0.029684              | 0.007385               | 1.80x / **7.23x**               | 0.097928    | 0.101941               | 0.078999                | 0.96x / **1.24x**                |
| `bench_10000` | 0.205746   | 0.060070              | 0.024218               | 3.43x / **8.50x**               | 0.393393    | 0.343586               | 0.361372                | 1.14x / **1.09x**                |
| `bench_15000` | 0.454355   | 0.110127              | 0.044540               | 4.13x / **10.20x**              | 0.885100    | 0.737739               | 0.670319                | 1.20x / **1.32x**                |
| `bench_20000` | 0.830857   | 0.206992              | 0.093172               | 4.01x / **8.92x**               | 1.590540    | 1.309988               | 1.213177                | 1.21x / **1.31x**                |

**Key findings from the timing runs:**

- **Tiling confirms the launch-overhead hypothesis.** The 32 x 32 tiled wavefront (`fill_tile_wave`) outperforms the un-tiled anti-diagonal kernel (`fill_diag`) on fill time at every problem size, reaching **7.23x–10.20x** fill speedup over sequential C for `bench_5000` through `bench_20000` (and turning `bench_1000` fill from a `0.29x` slowdown into a `1.70x` speedup).
- **End-to-end speedup is bounded by unoptimised memory operations.** While `tiled` cuts `bench_20000` fill time from `0.831 s` down to `0.093 s`, end-to-end speedup peaks at **1.32x** (`bench_15000`) and **1.31x** (`bench_20000`) because host matrix zeroing (`~0.76 s` of page faults on `bench_20000`) and the full-matrix Device-to-Host `cudaMemcpy` (`~0.34 s` for ~1.49 GiB needed by the CPU traceback) dominate `total_s`.
- **At `bench_10000`, `tiled` is slower end to end than `anti` (1.09x vs 1.14x)** even though its fill is 2.5x faster. Host zeroing was noisy in the `tiled` runs (`memset_s` 0.19 / 0.38 / 0.24 s across the three runs, against about 0.20 s for `anti`), and that step, not the kernel, decides the total at this size.
- **Which C times are used.** The speedups use the C times that `run_week12.py` measured right next to each CUDA run; they agree with the Week 9 baseline (fill 0.0021 / 0.0534 / 0.2057 s vs 0.0020 / 0.0495 / 0.2111 s at 1k / 5k / 10k). The separate re-run of `run_baseline.py` earlier in the same session (`results/week12/session_baseline/`) was noisy at 1k and 5k (fill medians 0.0106 and 0.1296 s, with wide min-max ranges), most likely a busy shared Colab VM at that moment, so it is kept only as a record.

#### Nsight Systems profile (`bench_10000`, `--no-matrix --no-traceback`)

Recorded separately in `results/week12/nsys/` so profiler overhead does not affect the timing tables above. The API and kernel figures are from `anti_10000_stats.txt` and `tiled_10000_stats.txt`; the GPU-side D2H copy times (sum of the device-to-host memcpy activity) come from the committed `.sqlite` exports, since the stats text files only contain the API and kernel summaries:

| Metric (`bench_10000`)                               | `--kernel anti` (`fill_diag`)                   | `--kernel tiled` (`fill_tile_wave`)          | Change (`anti` -> `tiled`)            |
| ---------------------------------------------------- | ----------------------------------------------- | -------------------------------------------- | ------------------------------------- |
| Matrix kernel launches                               | 19,999                                          | 625                                          | **32.0x fewer launches**              |
| Total `cudaLaunchKernel` calls (incl. `reduce_best`) | 20,000                                          | 626                                          | **31.9x fewer calls**                 |
| Host `cudaLaunchKernel` API time                     | 118.71 ms (27.2% of API time; avg 5.94 µs/call) | 2.92 ms (0.9% of API time; avg 4.66 µs/call) | **40.7x reduction** (-115.79 ms)      |
| GPU matrix fill kernel time                          | 101.34 ms (avg 5.07 µs/launch)                  | 36.23 ms (avg 57.97 µs/launch)               | **2.80x faster** (-65.10 ms)          |
| GPU `reduce_best` kernel time                        | 2.04 ms (1 launch)                              | 2.09 ms (1 launch)                           | Unchanged (~2.0–2.1 ms)               |
| `cudaMalloc` API time (cold first allocation)        | 212.61 ms (48.7% of API time)                   | 188.95 ms (59.6% of API time)                | Dominant one-time setup cost          |
| `cudaMemcpy` API / GPU D2H time (400.08 MB)          | 95.95 ms API / 95.46 ms D2H                     | 85.61 ms API / 85.23 ms D2H                  | Unchanged (~85–96 ms for full matrix) |

**What the `nsys` profiles show:**

- **Launch gaps eliminated:** With `anti`, 19,999 tiny launches (5.07 µs average GPU duration) spend more cumulative time in host `cudaLaunchKernel` API calls (118.71 ms) than executing on the GPU (101.34 ms). Tiling groups work into 625 launches of 57.97 µs average duration, dropping host launch API overhead to 2.92 ms (0.9% of CUDA API time).
- **Remaining non-kernel bottlenecks:** Once launch overhead is removed, `cudaMalloc` (189–213 ms on a cold process) and the 400.08 MB Device-to-Host `cudaMemcpy` (85.2–95.5 ms) account for over 85% of CUDA API time, confirming why end-to-end speedup is much smaller than kernel fill speedup.

### Technical decisions

- **Two speedups are reported.** Fill speedup is `C fill / (CUDA kernel + reduction)`; total speedup is `C total / CUDA total`, so allocation, zeroing, copies and the CPU traceback stay visible. Kernel-only and reduction times are kept in the CSV.
- **The anti-diagonal kernel is kept.** The tiled path is the default, but `--kernel anti` stays available so the two can be timed and profiled side by side on the same inputs.
- **Profiling is separate from timing.** `nsys` instrumentation changes execution time, so the `nsys` runs (`--no-matrix --no-traceback`, `bench_10000`, both kernels) are not used for the timing tables.
- **Correctness gate.** Every paired run must reproduce the C score, best cell and checksum; a mismatch aborts the script instead of producing a table.
- **Memory limits the largest input.** The full integer matrix uses 4 bytes per cell on both host and GPU: about 1.49 GiB each at 20,000 x 20,000, plus sequences, temporary allocations and runtime overhead. The program's own 46,000 length limit is a separate check.
- **Memory allocation is reported, not optimised** (unchanged from Week 9): no pinned or unified memory and no allocation reuse.

### Week 13 report (completed)

**Milestone:** Documentation and Recording of the CUDA implementation for the Smith-Waterman algorithm.

**Deliverable:** A final up-to-date README.md containing the documentation of the program. A video demonstration summarizing what was accomplished in Milestone #3 and the entire journey of the Integrating Project (AHA moments, design and methodology, etc).

### Reproducing the Week 12 results

Run `colab/SW_Week12_Performance.ipynb`, or `run_week12.py` and the `nsys` commands from a shell; see _Build, run and check_.

---

## Week 11 report (completed)

**Milestone:** Add traceback and alignment reconstruction to the CUDA version; compare its output with the C version.
**Deliverable:** CUDA program that outputs the full alignment, with a correctness comparison against C (`cuda/sw_cuda.cu`, `scripts/check_cuda_week11.py`, `results/week11_cuda_vs_c.txt`).

### Already implemented in earlier weeks

Most of what the Week 11 milestone asks for already existed before Week 11 started. `sw_cuda.cu` reuses the C code from Weeks 8 and 9 (the traceback, re-score and output routines are copied from `sw_seq.c`) and adds the GPU fill from Week 10, so none of the items below was re-implemented in Week 11.

| What the milestone needs                                                                        | Implemented in                | Where it is                                                                                                                                                                         |
| ----------------------------------------------------------------------------------------------- | ----------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Fill the whole matrix on the GPU, one anti-diagonal per kernel launch                           | Week 10                       | `fill_diag` kernel, launched for `d = 2 .. M+N` in `fill_matrix_cuda()`                                                                                                             |
| Best score and its cell, first maximum in row-major order                                       | Week 8 (C), Week 10 (CUDA)    | C: strict `>` in `fill_matrix()`. CUDA: `reduce_best` packs the score and the complement of the cell index into one 64-bit key and takes `atomicMax`, so the lower index wins a tie |
| Checksum of all cells, to compare large matrices without printing them                          | Week 8 (C), Week 10 (CUDA)    | `Checksum :` line in both programs; `reduce_best` adds the cells with `atomicAdd`                                                                                                   |
| Copy the completed matrix back to the CPU (the traceback stays on the CPU, proposal Section IV) | Week 10                       | `cudaMemcpy(h_H, d_H, ...)` at the end of `fill_matrix_cuda()`                                                                                                                      |
| Traceback: diagonal, then up, then left                                                         | Week 9                        | `traceback()` in `sw_seq.c`, copied into `sw_cuda.cu`                                                                                                                               |
| Aligned strings, gap positions, 1-based ranges, match / mismatch / gap counts, 60-column output | Week 9                        | `print_alignment()`; the output format is the same in both programs                                                                                                                 |
| Independent re-score of the alignment                                                           | Week 9                        | `rescore_alignment()`; prints `Re-score : <n> (OK)` and the program exits with 1 on a mismatch                                                                                      |
| Same command-line options                                                                       | Weeks 8-9 (C), Week 10 (CUDA) | `--no-matrix`, `--no-traceback`, `--match`, `--mismatch`, `--gap`, `--time`, `--repeat`, `--warmup`                                                                                 |
| Time split into alloc / fill / traceback / total                                                | Week 9 (C), Week 10 (CUDA)    | `RunTime` records in both programs                                                                                                                                                  |
| Python reference with the same tie-breaking                                                     | Weeks 7 and 9                 | `check_expected.py`, `check_c_week9.py`                                                                                                                                             |
| Scoring parameters, conventions, test and benchmark inputs                                      | Week 7                        | `data/`, _Scoring parameters_                                                                                                                                                       |
| A CUDA run that reproduces the C results on the benchmarks                                      | Week 10                       | the team's Colab run of `sw_cuda` on `bench_1000`, `bench_5000` and `bench_10000` (see _Results_)                                                                                   |

What was still missing, and is the actual Week 11 work, was a repeatable, scripted comparison of the CUDA output with C and with the Python reference on every input and with custom scoring, checks on the error paths of the CUDA program, and the notebook and documentation for it.

### What was done

| #   | Task                             | Result                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| --- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Comparison script                | `scripts/check_cuda_week11.py` runs `sw_seq` and `sw_cuda` on all seven inputs and compares score, best cell, checksum, alignment length, match / mismatch / gap counts, coordinates, aligned strings, the `Re-score` line and, for inputs up to 40 x 40, the whole printed matrix. Where the Python reference is fast (the four small inputs and `bench_1000`; `bench_5000` with `--all`) it also compares the CUDA result with the Python traceback and re-scores the CUDA strings in Python. It exits with 1 on any difference.                              |
| 2   | Custom scoring                   | The same comparison with `--match / --mismatch / --gap`: `test_paper` +2/-3/-1, `test_gap` +2/-1/-3, `test_identical` +3/-1/-2, `bench_1000` +3/-2/-1.                                                                                                                                                                                                                                                                                                                                                                                                          |
| 3   | Error checks in the CUDA program | `CUDA_CHECK` around every CUDA call and a kernel-launch check, so a failure (for example running out of GPU memory) stops with a message and exit code 1 instead of printing a wrong result. The 46,000 length limit (`MAX_SEQ_LEN`, defined but not enforced) is now enforced with the same message and exit code as `sw_seq`, and a failed host allocation is reported. The kernels were unchanged by this change: compiling the file before and after it to PTX gives identical device code. (Week 12 later added the tiled kernel and made it the default.) |
| 4   | Colab notebook                   | `colab/SW_Week11_CUDA.ipynb`: environment record, build of both programs, the Week 7-9 checks, the Week 11 comparison, a full CUDA alignment, the length-limit check, optional `compute-sanitizer` (memcheck and racecheck), and saving `results/week11_cuda_vs_c.txt`.                                                                                                                                                                                                                                                                                         |

### Results

**Colab environment** (recorded in `results/week11_cuda_vs_c.txt`): 30 Nov 2026; Tesla T4 (15360 MiB), driver 580.82.07, CUDA 13.0 (`nvcc` V13.0.88), `gcc 13.3.0`, Python 3.13.16.

Scoring +1 / -1 / -2. Every CUDA run reproduces the Week 9 C baseline (`C = CUDA = Python` on the four small tests, `bench_1000` and `bench_5000`; `C = CUDA` on `bench_10000`):

| File             | Max score at cell    | Range                        | Alignment                                           | Re-score | Checksum      | Same as C |
| ---------------- | -------------------- | ---------------------------- | --------------------------------------------------- | -------- | ------------- | --------- |
| `test_paper`     | 3 at H(4,5)          | a[2..4], b[3..5]             | `GCT` / `GCT`                                       | 3 OK     | 8             | yes       |
| `test_identical` | 8 at H(8,8)          | a[1..8], b[1..8]             | whole 8-mers                                        | 8 OK     | 100           | yes       |
| `test_nomatch`   | 0, no cell           | n/a                          | "No local alignment", traceback skipped             | n/a      | 0             | yes       |
| `test_gap`       | 10 at H(12,13)       | a[1..12], b[1..13]           | `ACGTCA-TGCATG` / `ACGTCACTGCATG`                   | 10 OK    | 222           | yes       |
| `bench_1000`     | 160 at H(784,995)    | a[566..784], b[776..995]     | length 225 (198 matches, 16 mismatches, 11 gaps)    | 160 OK   | 1,563,453     | yes       |
| `bench_5000`     | 805 at H(2313,1448)  | a[1298..2313], b[439..1448]  | length 1043 (954 matches, 29 mismatches, 60 gaps)   | 805 OK   | 1,445,075,095 | yes       |
| `bench_10000`    | 1536 at H(5403,9807) | a[3387..5403], b[7808..9807] | length 2069 (1863 matches, 85 mismatches, 121 gaps) | 1536 OK  | 1,009,197,635 | yes       |

Additional checks recorded in `results/week11_cuda_vs_c.txt`:

- **Custom scoring:** All four overrides (`test_paper` +2/-3/-1, `test_gap` +2/-1/-3, `test_identical` +3/-1/-2, `bench_1000` +3/-2/-1) passed (`C = CUDA = Python`).
- **Length-limit error path:** An input exceeding the 46,000-base limit was rejected with exit code `1` by both `sw_cuda` and `sw_seq`.
- **Sanitizer:** `compute-sanitizer` passed with `0 errors` (`memcheck`) and `0 hazards` (`racecheck`).

### Technical decisions

- **The traceback stays on the CPU** (proposal Section IV, step 5). The full matrix is copied back, so host and device each hold one matrix (about 381 MB each at 10,000 x 10,000); a GPU traceback is not planned.
- **Identical output is expected, not just equal scores.** C and CUDA trace back through the same matrix, from the same best cell, with the same priority, so the aligned strings, coordinates and counts must be identical. That is a stricter test than "both re-score to the max score".
- **Whole-matrix equality** is checked directly only for inputs up to 40 x 40 (both programs print the matrix). For larger inputs the check relies on the best cell, the checksum and the alignment, which depends on many cells. A checksum alone could miss errors that cancel, which is why the small inputs and the Python matrix comparison matter.
- **Custom scoring** is chosen so that the winning alignment changes, for example `bench_1000` +3/-2/-1 aligns a[1..797] with b[85..1000] instead of a[566..784] with b[776..995].
- **Checks can fail.** The comparison script was tested before use. Fed the real CUDA output of the three benchmarks above, with the other cases run through a CPU stand-in of `sw_cuda.cu` (the same `main()`, parser, traceback, re-score and printing, with the GPU fill replaced by a CPU fill), every line was `ok`. Four deliberately wrong copies of the stand-in were each rejected with exit status 1: a wrong left-gap penalty in the fill, a wrong match counter, a checksum one too large, and a traceback that prefers up over diagonal (the same kind of bug `check_c_week9.py` caught in Week 9). The CUDA kernels themselves were not run here; they are exercised by the Colab run.

### Reproducing the Week 11 checks

Run `colab/SW_Week11_CUDA.ipynb`, or `python3 scripts/check_cuda_week11.py --all` from a shell; see _Build, run and check_ and, for the expected output, _Expected output_.

---

## Week 9 report (completed)

**Milestone:** C traceback; record baseline execution times.
**Deliverable:** verified C program with traceback, and baseline execution times (`results/week9_baseline.csv`, `results/week9_baseline.md`).

### What was done

| #   | Task                 | Result                                                                                                                                                                                                                                             |
| --- | -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Traceback            | `traceback()` starts at the best cell and follows diagonal, then up, then left, until a 0. Moves are recomputed from `H` and the sequences, so no direction matrix is stored. The aligned strings are built backwards in buffers of `M + N + 1`.   |
| 2   | Alignment output     | Prints the length (matches / mismatches / gaps), the 1-based ranges `a[i1..i2]`, `b[j1..j2]`, and the aligned pair in 60-column blocks with match bars.                                                                                            |
| 3   | Independent re-score | `rescore_alignment()` scores the aligned strings only (it does not read `H`), and checks that the un-gapped strings equal `a[i1..i2]` and `b[j1..j2]`. The program prints `Re-score : <n> (OK)` and exits with 1 if it differs from the max score. |
| 4   | Flags                | `--no-traceback` gives exactly the Week 8 output (checked against the Week 8 build on `test_paper`, `test_nomatch`, `bench_1000`).                                                                                                                 |
| 5   | Verification script  | `scripts/check_c_week9.py` runs `sw_seq` and compares score, cell, aligned strings and ranges with the Python traceback in `check_expected.py` (same priority), and re-scores the parsed strings in Python.                                        |
| 6   | Timing code          | `sw_seq` times allocation, fill and traceback separately with a monotonic clock; opt-in flags `--time`, `--repeat N`, `--warmup`, `--csv` (the default output is unchanged).                                                                       |
| 7   | Baseline run         | `scripts/run_baseline.py` and `colab/SW_Week9_Timing.ipynb` take the official timings in one Colab session and write the results files.                                                                                                            |

### Results

Scoring +1 / -1 / -2. Every alignment re-scores to the max score.

| File             | Max score at cell    | Range                        | Alignment                                           | Re-score         |
| ---------------- | -------------------- | ---------------------------- | --------------------------------------------------- | ---------------- |
| `test_paper`     | 3 at H(4,5)          | a[2..4], b[3..5]             | `GCT` / `GCT`                                       | 3 OK             |
| `test_identical` | 8 at H(8,8)          | a[1..8], b[1..8]             | whole 8-mers                                        | 8 OK             |
| `test_nomatch`   | 0, no cell           | n/a                          | "No local alignment", traceback skipped             | n/a              |
| `test_gap`       | 10 at H(12,13)       | a[1..12], b[1..13]           | `ACGTCA-TGCATG` / `ACGTCACTGCATG`                   | 10 OK            |
| `bench_1000`     | 160 at H(784,995)    | a[566..784], b[776..995]     | length 225 (198 matches, 16 mismatches, 11 gaps)    | 160 OK           |
| `bench_5000`     | 805 at H(2313,1448)  | a[1298..2313], b[439..1448]  | length 1043 (954 matches, 29 mismatches, 60 gaps)   | 805 OK           |
| `bench_10000`    | 1536 at H(5403,9807) | a[3387..5403], b[7808..9807] | length 2069 (1863 matches, 85 mismatches, 121 gaps) | 1536 OK (C only) |

`check_c_week9.py --all` ends with `All C results match the reference.` (strings and ranges equal the
Python traceback on all five inputs it covers); `check_c_week8.py --all` still passes, so the fill and
checksums are unchanged. Custom scoring also re-scores correctly (`test_gap --match 2 --mismatch 1
--gap 3`: 21; `bench_1000 --match 3 --mismatch 2 --gap 1`: 1337).

**Colab checks** (`SW_Week9_Timing.ipynb`, same session as the timings): `check_expected.py` printed `All checks passed.`; `check_c_week8.py --all` and `check_c_week9.py --all` each ended with `All C results match the reference.` (six inputs, `bench_5000` included, same scores, cells and checksums as the local runs); the AddressSanitizer + UndefinedBehaviorSanitizer build ran `test_paper`, `test_identical`, `test_nomatch`, `test_gap` and `bench_1000` with `--repeat 2 --warmup`, every alignment re-scored OK, and the cell ended with `sanitizer run finished: no reports`.

### Technical decisions

- **Priority** diagonal, then up (gap in b), then left (gap in a); the CUDA traceback (Week 11) must use the same order.
- **Validity** is judged by the re-score and the coordinates. String equality with the Python reference is also checked because both sides use the same fixed priority.
- **Checks can fail.** A scratch build whose traceback prefers up over diagonal on a tie was caught by `check_c_week9.py` on `bench_1000` (strings differ, re-score still OK); a wrong gap penalty in the re-score was caught as `MISMATCH`. Swapping only up and left changed nothing on these inputs, because an up/left tie hardly ever occurs once the diagonal is tried first.

### Baseline timing (official, Colab)

C is the timing baseline for `Speedup = T_sequentialC / T_CUDA`; the Python reference decides correctness for both C and CUDA. The baseline is a plain, single-threaded C implementation, not a SIMD-optimised one like the striped method of [2], so the speedups measured here compare this project's GPU version with that plain baseline and should not be set against speedups published for optimised CPU or GPU implementations [2][3][5]. All official timings come from **one Colab session**, so the whole team uses the same environment and the CUDA timings can be taken on the same kind of machine. Local Windows runs are for development only and are not reported.

**Environment** (recorded in `results/week9_baseline.md`): 13 Nov 2026 12:14; Linux 6.6.159, glibc 2.39; Intel Xeon @ 2.00 GHz, 2 logical CPUs (the C code is single-threaded); Tesla T4, 15360 MiB, driver 580.82.07; gcc 13.3.0, `-std=c99 -O2 -Wall -Wextra`; Python 3.13.16.

**Method**

- **What is timed** (per run): `alloc` = `malloc` + zeroing the whole matrix (so the page faults are charged here, not to the fill; the zeroing goes through a volatile pointer because GCC otherwise turns `malloc` + `memset` into a lazy `calloc`), `fill` = `fill_matrix()` only, `traceback` = `traceback()` only, `total` = the three added. Reading the FASTA file and printing are not timed.
- **Protocol:** warm-up run (run 0, not in the statistics) + 5 timed runs for 1,000 and 5,000, warm-up + 3 for 10,000, each with and without the traceback. The script stops if any run does not reproduce the verified score, cell and checksum; none did.
- **Timer:** `clock_gettime(CLOCK_MONOTONIC)` on Linux/Colab, `QueryPerformanceCounter` on Windows.

**Results** (seconds, median of the timed runs; full = fill + traceback)

| Input         | Cells       | Runs | Fill median (min - max)      | Alloc + zero | Traceback | Total      |
| ------------- | ----------- | ---- | ---------------------------- | ------------ | --------- | ---------- |
| `bench_1000`  | 1,002,001   | 5    | **0.0020** (0.0020 - 0.0021) | 0.0001       | 0.000003  | **0.0021** |
| `bench_5000`  | 25,010,001  | 5    | **0.0495** (0.0485 - 0.0512) | 0.0464       | 0.000049  | **0.0960** |
| `bench_10000` | 100,020,001 | 3    | **0.2111** (0.2072 - 0.2159) | 0.1925       | 0.000092  | **0.4086** |

Fill-only runs (`--no-traceback`): fill 0.0019 / 0.0508 / 0.1980 s and total 0.0021 / 0.0998 / 0.3859 s for 1,000 / 5,000 / 10,000, within a few percent of the full runs, which confirms the traceback is negligible.

**What the numbers show**

* The fill costs about 2 ns per cell at every size (2.0, 1.98 and 2.11 ns), so the time grows linearly with `M x N`, as expected for a full-matrix method.
* Allocating and zeroing the matrix is not small: at 5,000 and 10,000 it is about as long as the fill (95 MB and 381 MB of page faults). The CUDA timings must therefore report `cudaMalloc`, any memset, copies and kernel time separately, and the speedup must say what it compares: **fill vs kernel** (the part that is parallelised) and **total vs total** (end to end). The denominators are the Fill and Total columns above.
* The spread between runs is within about 5%, so the medians are stable enough to quote to two significant figures.
* These numbers are for this Colab machine only. Do not mix them with the laptop numbers or with a later session; if the baseline is re-run, re-run the CUDA timings in the same session.
* **The 1,000 alloc time is a warm-memory effect.** The per-run `alloc` of `bench_1000` is 0.0017 s and 0.0014 s for runs 0 and 1, then about 0.00014 s from run 2 on; the 0.0001 in the table is the median of the timed runs 1 to 5. The first runs page-fault at about 2 GB/s, the same rate as `bench_5000` (95 MB in 0.046 s) and `bench_10000` (381 MB in 0.19 s). From run 2 on, the 4 MB matrix is served from memory that glibc keeps on its heap after the first `free` (it raises its mmap threshold, up to 32 MB, after freeing a large block), so the zeroing runs at about 30 GB/s. The 95 MB and 381 MB matrices are above that limit, so they page-fault again in every run. **Measured in Week 13** (`results/week13_page_faults.txt`, minor page faults from `/usr/bin/time` for 2 vs 6 runs of `sw_seq`): `bench_1000` takes no new page faults after its first two runs, while `bench_5000` and `bench_10000` take exactly one fault per 4 KB page of the matrix in every run (24,424 and 97,676 per run). Consequence: the 1,000 total is a warm figure and slightly optimistic; the 5,000 and 10,000 figures include the full cold allocation cost.
* **Scope: memory allocation is reported, not optimised.** The proposal does not specify optimising GPU memory allocation, and the extensive performance engineering in published GPU implementations [3][5] is outside the scope of this project, so it is not tuned here (no pinned host memory, no allocation pooling or reuse, no unified memory, no asynchronous allocation). Host and device allocation, copies and kernel time are measured and reported separately, so their effect on the result is visible and the speedup can be stated both ways (fill vs kernel, total vs total). Optimisation effort goes to the matrix fill, and to the tiled wavefront in Week 12 if profiling shows that launch overhead limits the speedup.

### Open items

- [x] Colab run of `SW_Week9_Timing.ipynb` (same session as the timings): `check_expected.py` printed `All checks passed.`; `check_c_week8.py --all` and `check_c_week9.py --all` each ended with `All C results match the reference.` (six inputs, `bench_5000` included, same scores, cells and checksums as the local runs); the AddressSanitizer + UndefinedBehaviorSanitizer build ran `test_paper`, `test_identical`, `test_nomatch`, `test_gap` and `bench_1000` with `--repeat 2 --warmup`, every alignment re-scored OK, and the cell ended with `sanitizer run finished: no reports`.
- [x] Merge the Week 7, Week 8 and Week 9 branches into `main`: the Week 7 and Week 8 branches were already in `main`; the Week 9 branch is merged with this commit.

### Reproducing the Week 9 checks

Run `colab/SW_Week9_Timing.ipynb`, or `check_c_week9.py --all` and `run_baseline.py` from a shell; see _Build, run and check_.

---

## Week 8 report

**Milestone:** sequential C: input reading, matrix filling, score tracking.
**Deliverable:** a working C program that outputs the score matrix and the maximum score (`c/sw_seq.c`).

### What was done

| #   | Task                                      | Result                                                                                                                                                                                                                                                                            |
| --- | ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | FASTA reader                              | `read_fasta_pair()` accepts exactly two records, upper-cases letters, handles multi-line records, blank lines and CRLF, and rejects non-letters, missing/extra records and empty sequences with an error message.                                                                 |
| 2   | Matrix filling                            | `fill_matrix()` computes `H(i,j) = max(0, diag, up, left)` row by row with the Week 7 scoring (+1 / -1 / -2). The matrix is `calloc`-ed, so row 0 and column 0 are the required 0s.                                                                                               |
| 3   | Score tracking                            | Maximum score and its cell are updated with a strict `>`, so the reported cell is the **first** maximum in row-major order (the shared C/CUDA convention). If every cell is 0 the program reports "no local alignment".                                                           |
| 4   | Output                                    | Prints file, lengths, scoring, matrix size in MB, the full matrix for inputs up to 40 x 40, then `Max score` and `Max cell`. `--no-matrix` suppresses the matrix.                                                                                                                 |
| 5   | Verification against the Python reference | `scripts/check_c_week8.py` runs the compiled program and compares score and best cell with `check_expected.py` on `test_paper`, `test_identical`, `test_nomatch`, `test_gap`, `bench_1000` and (with `--all`) `bench_5000`; the full matrix is compared for the four small tests. |

### Results

Scoring +1 / -1 / -2. Every row below was produced by `sw_seq`; "Python" is the independent reference.

| File             | Size (M x N)    | Matrix    | C: max score at cell     | Python: score at cell             | Match                 |
| ---------------- | --------------- | --------- | ------------------------ | --------------------------------- | --------------------- |
| `test_paper`     | 4 x 5           | 30 cells  | **3** at H(4,5)          | 3 at (4,5)                        | yes (matrix compared) |
| `test_identical` | 8 x 8           | 81 cells  | **8** at H(8,8)          | 8 at (8,8)                        | yes (matrix compared) |
| `test_nomatch`   | 8 x 8           | 81 cells  | **0**, no cell           | 0 at (0,0)                        | yes (matrix compared) |
| `test_gap`       | 12 x 13         | 182 cells | **10** at H(12,13)       | 10 at (12,13)                     | yes (matrix compared) |
| `bench_1000`     | 1,000 x 1,000   | 3.8 MB    | **160** at H(784,995)    | 160 at (784,995)                  | yes                   |
| `bench_5000`     | 5,000 x 5,000   | 95.4 MB   | **805** at H(2313,1448)  | 805 at (2313,1448)                | yes                   |
| `bench_10000`    | 10,000 x 10,000 | 381.5 MB  | **1536** at H(5403,9807) | not run (pure Python is too slow) | C only                |

The `test_paper` matrix printed by the C program is identical to the expected matrix under
_Test sequences and expected results_ (in _Using the code_), including H(4,2) = 1.

These scores and cells are the values the CUDA version must reproduce in Week 10-11. No timings
were recorded this week (planned for Week 9).

### Technical decisions

- **Row-major, single pass.** Cells are computed in the order the traceback and the CUDA
  comparison need; no optimisation beyond `-O2` since this is the baseline for the speedup.
- **Full matrix in memory** (`int`, 4 bytes per cell), as planned for traceback: 381.5 MB at 10,000 x 10,000.
- **Size guard.** Sequences longer than 46,000 are rejected so `(M+1) x (N+1) x 4` bytes stays under about 8 GB, and an allocation failure is reported instead of crashing.
- **Scoring** lives in a `Scoring` struct filled from `DEFAULT_MATCH` / `DEFAULT_MISMATCH` / `DEFAULT_GAP` `#define`s, so the CUDA code can use the same values; `--match`, `--mismatch`, `--gap` override them at run time.
- **Checksum.** The program also prints the sum of all matrix cells, so the Week 10 CUDA matrix can be compared with the C matrix on the large inputs without printing them: `bench_1000` 1,563,453; `bench_5000` 1,445,075,095; `bench_10000` 1,009,197,635 (`test_paper` 8, `test_identical` 100, `test_nomatch` 0, `test_gap` 222).

### Plan for Week 9

**Deliverable:** verified C program with traceback, and baseline execution times.

- add traceback from the best cell to a 0 (diagonal, then up, then left)
- print the aligned pair and its coordinates; re-score the alignment to confirm it equals the max score
- check against the expected alignments (`test_paper`: `GCT` / `GCT`; `test_gap`: `ACGTCA-TGCATG` / `ACGTCACTGCATG`)
- time the matrix fill on `bench_1000/5000/10000` with repeated runs, and record the machine/GPU session

### Reproducing the Week 8 checks

Build `sw_seq` and run `check_c_week8.py --all`; see _Build, run and check_. `bin/sw_seq data/test_paper.fasta` prints the matrix shown under _Test sequences and expected results_.

---

## Week 7 report (completed)

**Milestone:** finalise scoring parameters and test sequences; set up the Colab notebook and GitHub repository.
**Deliverable:** GitHub repository with README and sample input files.

### What was done

| #   | Task                                               | Result                                                                                                                                                                 |
| --- | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Scoring parameters finalised                       | match **+1**, mismatch **-1**, gap **-2** (linear). These are the proposal's worked-example values (Section III), so the demo can reproduce that example exactly.      |
| 2   | Comparison conventions fixed                       | Same rules for C and CUDA so outputs can be compared (listed below).                                                                                                   |
| 3   | Test sequences prepared                            | 4 small hand-checkable inputs and 3 benchmark inputs (1,000 / 5,000 / 10,000 bases, the sizes in the proposal) in `data/`.                                             |
| 4   | Expected results derived and independently checked | Hand-derived values for the 4 small inputs, confirmed by an independent pure-Python implementation (`scripts/check_expected.py`) written directly from the recurrence. |
| 5   | Benchmark inputs made reproducible                 | `scripts/gen_sequences.py` regenerates all three files from a fixed seed; output was compared byte-for-byte with the committed files.                                  |
| 6   | Colab notebook set up                              | `colab/SW_Week7_Setup.ipynb`: GPU / `nvcc` check, CUDA smoke test, clone, validation of the inputs, environment record.                                                |
| 7   | GitHub repository set up                           | Branch `build/week7-requirements` with README, sample inputs, scripts and notebook.                                                                                    |

### Technical decisions and test sequences

The scoring parameters, the C/CUDA comparison conventions (matrix layout, first-maximum best cell, traceback
priority, validity by re-score, 32-bit scores, input format) and the test inputs with their expected results
were fixed this week. They are still in force and are listed once, under _Scoring parameters and conventions_
and _Test sequences and expected results_ in _Using the code_.

### Verification

| Check                                                                                                                    | Where           | Result                 |
| ------------------------------------------------------------------------------------------------------------------------ | --------------- | ---------------------- |
| 4 small inputs vs hand-derived scores, coordinates, alignments, and the full worked-example matrix (`check_expected.py`) | local, Python 3 | pass                   |
| `check_expected.py` fails when a parameter is changed (gap 2 -> 1)                                                       | local           | fails (as intended)    |
| 3 benchmark files regenerate identically from seed 1                                                                     | Google Colab    | pass (`identical` x 3) |
| `check_expected.py` on Colab                                                                                             | Google Colab    | pass (12 Nov 2026)     |
| CUDA smoke test prints `-> OK`                                                                                           | Google Colab    | pass (12 Nov 2026)     |

### Issues found and how they were resolved

1. **Error in the proposal's Figure 7.** The figure shows 0 at H(4,2); the correct value is **1** (a[4] = T matches b[2] = T and H(3,1) = 0). The maximum score and the `GCT` alignment are unaffected. _Action:_ correct Figures 7 and 8 in the proposal; the matrix under _Test sequences and expected results_ is the corrected one.
2. **Colab notebook bug.** The benchmark-regeneration cell used a `for` loop with `!` shell commands; Colab did not expand the loop variable, so the generator received an empty `--length` and every file was wrongly reported as `DIFFERENT`. _Fix:_ the cell is now a `%%bash` cell; all three files report `identical`.
3. **Repository layout.** The project folder was copied into the repository as `smith-waterman/smith-waterman/`, so `scripts/check_expected.py` was not found from the clone root. _Fix:_ the notebook now locates the project root automatically, and the extra level was later removed: the code now sits in a single `smith-waterman/` folder.

### Risks and notes

- **Colab GPU varies** between sessions (usually a T4). The GPU model is recorded with every set of timings, and all final timings come from a single session so C and CUDA run on the same machine.
- **Memory:** the full matrix is stored for traceback (about 380 MB at 10,000 x 10,000), so larger inputs are limited by GPU memory.
- **Baseline is correct and timed.** The C score/cell results are verified (Week 8) and the baseline times were recorded on Colab in Week 9 (see the Week 9 report).
- **Colab speedup and Nsight results recorded (Week 12).** Both `anti` and 32 x 32 `tiled` kernels were timed and profiled in a single Tesla T4 Colab session (`results/week12/`), confirming up to `10.20x` fill speedup and `1.32x` end-to-end speedup over sequential C.

### Reproducing the Week 7 checks

Run `colab/SW_Week7_Setup.ipynb`, or `check_expected.py` and the benchmark regeneration from a shell; see _Build, run and check_.

---

## AI Declaration

Claude was used as a helper tool in the analysis and breakdown of related literature and researches.

Claude was also used to generate code and documents in this repository: the independent Python reference and
input generator (`scripts/check_expected.py`, `scripts/gen_sequences.py`), the Week 11 comparison script and
notebook (`scripts/check_cuda_week11.py`, `colab/SW_Week11_CUDA.ipynb`), the CUDA error checks added to
`cuda/sw_cuda.cu` in Week 11, the Colab setup notebook, and drafts of the text and structure of the READMEs.

Copilot was used as a helper tool in the formatting of the README document.

---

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
