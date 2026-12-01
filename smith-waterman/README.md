# Smith-Waterman: Full Alignment Reconstruction, C vs CUDA

CEPARCO Integrating Project, Group 3 (Alcasid, Bilanes, Corpuz, Roa)

This project implements the Smith-Waterman local sequence alignment algorithm twice,
a sequential **C** baseline and a **CUDA** version that fills the scoring matrix one
anti-diagonal at a time, and compares them on identical inputs
(`Speedup = T_sequentialC / T_CUDA`). See the project proposal for the algorithm and the
parallelisation approach.

## Contents

```
data/                      test_*.fasta  hand-checkable inputs
                           bench_*.fasta 1,000 / 5,000 / 10,000 / 15,000 / 20,000-base benchmark inputs
scripts/gen_sequences.py   reproducible generator for the benchmark inputs
scripts/check_expected.py  independent Python check of the expected results below
scripts/check_c_week8.py   compares the C program with the Python reference (score, cell, matrix)
scripts/check_c_week9.py   compares the C traceback with the Python reference (alignment, ranges, re-score)
scripts/run_baseline.py    records the baseline C times (CSV + markdown summary in results/)
scripts/check_cuda_week11.py compares the CUDA full alignment with the C program and the Python reference
scripts/run_week12.py      paired C/CUDA timing, correctness comparison, speedups and CSV/Markdown results
c/sw_seq.c                 sequential C baseline (Week 8: input, matrix filling, score tracking; Week 9: traceback, timing)
cuda/sw_cuda.cu            CUDA version (Week 10: anti-diagonal matrix fill; Week 11: traceback on the CPU, CUDA error checks; Week 12: tiled wavefront kernel, separated timing, `--csv`)
bin/                       compiled sw_seq and sw_cuda (created by the build commands below; do not commit)
colab/SW_Week7_Setup.ipynb Colab notebook: GPU / nvcc check, clone, validate inputs, build the C program
colab/SW_Week9_Timing.ipynb Colab notebook: build, correctness checks, sanitizers, baseline timings
colab/SW_Week11_CUDA.ipynb Colab notebook: build C and CUDA, compare the CUDA alignment with C, error checks, compute-sanitizer
colab/SW_Week12_Performance.ipynb Colab notebook: paired timings, larger inputs, Nsight Systems profiles
results/                   week9_baseline.csv / .md (Week 9); week11_results/ (Week 11); week12_results/ (Week 12: paired timings, session baseline, nsys profiles)
```

## Scoring parameters (final)

Linear gap penalty, exactly Eq. 1 and Eq. 2 of the proposal:

| Parameter | Value |
|-----------|-------|
| match, *m* | +1 |
| mismatch, *mu* | -1 |
| gap, *d* | -2 (once per gap column) |

These are the values of the proposal's worked example (Section III), so the demo can
reproduce that example exactly. Run time does not depend on the parameter values, so they
are not a performance variable. Both implementations must use the same values on every run.
The C and CUDA programs also accept `--match N`, `--mismatch N` and `--gap N` (positive integers) to change
them at run time, since the proposal lists the scoring parameters as inputs; the defaults above
are used for every documented result and every check.

Conventions both implementations will follow (so their outputs can be compared):

* **Matrix:** `(M+1) x (N+1)`, sequence *a* (length M) down the rows, sequence *b*
  (length N) across the columns; row 0 and column 0 are 0.
* **Best cell:** the *first* cell in row-major order holding the maximum score.
* **Traceback:** start at the best cell, stop at a 0; at each cell try diagonal, then up
  (gap in *b*), then left (gap in *a*) - the order of the proposal's pseudocode.
* **Several optimal alignments:** the strings may legitimately differ, so a result is
  judged by score, coordinates, and by re-scoring the reconstructed alignment (Section IV).
* **Integers:** 32-bit scores; the full matrix is kept for traceback, so a 10,000 x 10,000
  input needs about 381 MiB (400 MB).

## Input format

A FASTA file with **exactly two** records. Sequence 1 runs down the rows, sequence 2 across
the columns. Letters only (case-insensitive); multi-line records and CRLF line endings are fine.

## Test sequences

Expected values below were derived by hand from the recurrence and are re-checked by
`python3 scripts/check_expected.py`.

| File | Purpose | Expected (match +1, mismatch -1, gap -2) |
|------|---------|------------------------------------------|
| `test_paper.fasta` | proposal's worked example: `AGCT` (rows) vs `ATGCT` (columns) | max score **3** at H(4,5); alignment `GCT` / `GCT`; a[2..4], b[3..5] |
| `test_identical.fasta` | identical 8-mers | score **8** at H(8,8); whole sequences align |
| `test_nomatch.fasta` | `AAAAAAAA` vs `CCCCCCCC` | score **0**; no local alignment |
| `test_gap.fasta` | `ACGTCATGCATG` vs the same with one extra `C` inserted | score **10** at H(12,13); `ACGTCA-TGCATG` / `ACGTCACTGCATG` (12 matches, 1 gap) |
| `bench_1000.fasta`, `bench_5000.fasta`, `bench_10000.fasta` | random DNA with a planted, mutated shared region (20% of the length, 10% mutations); sizes from the proposal | scored by the C baseline in Week 8, see *Week 8 results* |
| `bench_15000.fasta`, `bench_20000.fasta` | same generator and seed; generated by the Week 12 notebook | checked against C during paired Colab timings |

Expected score matrix for `test_paper.fasta` (rows A, G, C, T; columns A, T, G, C, T):

```
        0  1  2  3  4  5
           A  T  G  C  T
  0     0  0  0  0  0  0
  1 A   0  1  0  0  0  0
  2 G   0  0  0  1  0  0
  3 C   0  0  0  0  2  0
  4 T   0  0  1  0  0  3
```

**Correction to the proposal's Figure 7:** the figure shows 0 at H(4,2), but it is **1**
(a[4] = T matches b[2] = T and H(3,1) = 0). The maximum score and the `GCT` alignment are
unchanged. Figures 7 and 8 should be updated.

The benchmark inputs are reproducible:

```bash
python3 scripts/gen_sequences.py --length 10000 --seed 1 --out data/bench_10000.fasta
```

## Setup

**Google Colab** (all final timings come from here, in one session, so C and CUDA are compared
on the same machine): open `colab/SW_Week7_Setup.ipynb`, choose Runtime -> Change runtime type
-> GPU (usually a T4; the exact GPU depends on availability, so record which one you got),
and run the cells. It checks the GPU and `nvcc`, compiles a tiny CUDA test, clones this
repository, validates the inputs, and (Week 8) builds and checks the C program.
`colab/SW_Week9_Timing.ipynb` takes the official baseline timings, and `colab/SW_Week11_CUDA.ipynb`
builds the C and CUDA programs and runs the Week 11 comparison.
Environment of the recorded Week 9 baseline (13 Nov 2026, Colab): Tesla T4 (15360 MiB), driver 580.82.07,
Linux 6.6.159, gcc 13.3.0, Python 3.13.16 (`results/week9_baseline.md`). The GPU and `nvcc` version of the
Week 11 run are recorded in `results/week11_cuda_vs_c.txt`.

**GitHub** (once, by one member):

```bash
git init
git add .
git commit -m "Week 7: project setup, scoring parameters, test sequences, Colab notebook"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

Then add the other members under Settings -> Collaborators, and put the repository URL
into the `REPO_URL` cell of the notebook. Members with an NVIDIA GPU may also build locally
(Visual Studio 2019/2022 + CUDA Toolkit), but final timings come from Colab only.

## Build and run the C baseline (Week 8)

`sw_seq.c` is portable C99 (timing uses `clock_gettime` on Linux/Colab and `QueryPerformanceCounter` on Windows), so it builds with gcc on Linux and with MSVC or MinGW-w64 on Windows.
From `smith-waterman/`, with one compiler on `PATH` (for MSVC use the *x64 Native Tools Command Prompt for VS*):

```bat
mkdir bin
gcc -std=c99 -O2 -Wall -Wextra -o bin\sw_seq.exe c\sw_seq.c
```

or with MSVC:

```bat
mkdir bin
cl /nologo /O2 /W4 /Fobin\ /Febin\sw_seq.exe c\sw_seq.c
```

Run and check (use `python3` instead of `python` if that is what your machine has):

```bat
bin\sw_seq.exe data\test_paper.fasta                 :: prints the matrix (inputs up to 40 x 40), max score, the alignment (Week 9) and checksum
bin\sw_seq.exe data\bench_1000.fasta --no-matrix     :: larger inputs: score, cell and checksum only
python scripts\check_expected.py                     :: Week 7 check of the expected results
python scripts\check_c_week8.py                      :: C vs Python reference (add --all for bench_5000)
```

`check_c_week8.py` looks for `bin\sw_seq.exe`; use `--exe PATH` if the program is somewhere else, and
`--all` to include `bench_5000`. It should end with `All C results match the reference.` The program
itself accepts `--no-matrix`, `--no-traceback`, `--match N`, `--mismatch N`, `--gap N`, `--time`,
`--repeat N`, `--warmup` and `--csv`. Use the optimised build (`-O2` / `/O2`) for anything timed, and
take final timings on Colab only.

Expected for `test_paper.fasta`: max score 3 at H(4, 5), and the matrix shown above.

### What the program does

* reads a FASTA file with exactly two records and rejects non-letters, missing or extra records and empty sequences;
* fills the `(M+1) x (N+1)` matrix row by row with `H(i,j) = max(0, diag, up, left)` and tracks the maximum score and its cell (the *first* maximum in row-major order; "no local alignment" if every cell is 0);
* prints the matrix for inputs up to 40 x 40, then `Max score`, `Max cell` and a **checksum** (the sum of all cells), which lets the CUDA matrix be compared with this one on the large inputs without printing them (since Week 9 the alignment is printed as well; `--no-traceback` prints no alignment lines);
* rejects sequences longer than 46,000 (about 8.5 GB of matrix) and reports an allocation failure instead of crashing.

### Week 8 results

Scoring +1 / -1 / -2. Every result equals the independent Python reference (`scripts/check_expected.py`).

| File | M x N | C: max score at cell | Checksum | Python agrees |
|------|-------|----------------------|----------|---------------|
| `test_paper` | 4 x 5 | **3** at H(4,5) | 8 | yes (whole matrix) |
| `test_identical` | 8 x 8 | **8** at H(8,8) | 100 | yes (whole matrix) |
| `test_nomatch` | 8 x 8 | **0**, no cell | 0 | yes (whole matrix) |
| `test_gap` | 12 x 13 | **10** at H(12,13) | 222 | yes (whole matrix) |
| `bench_1000` | 1,000 x 1,000 | **160** at H(784,995) | 1,563,453 | yes |
| `bench_5000` | 5,000 x 5,000 | **805** at H(2313,1448) | 1,445,075,095 | yes (`--all`) |
| `bench_10000` | 10,000 x 10,000 | **1536** at H(5403,9807) | 1,009,197,635 | not run (pure Python is too slow) |

These are the values the CUDA version has to reproduce (see *Week 11 results*).

## Traceback and baseline timings (Week 9)

`sw_seq.c` also reconstructs the optimal local alignment (`traceback()`): from the best cell it follows
diagonal, then up (gap in *b*), then left (gap in *a*), until a 0 is reached. The moves are recomputed from
the matrix and the sequences, so no direction matrix is stored. `rescore_alignment()` then scores the aligned
strings only (it does not read the matrix) and checks that the un-gapped strings equal `a[i1..i2]` and
`b[j1..j2]`; the program prints `Re-score : <n> (OK)` and exits with 1 if the re-score differs from the max score.
The program prints the alignment length (matches / mismatches / gaps), the 1-based ranges and the aligned pair in
60-column blocks with match bars.

Run and check (same build as in the Week 8 section):

```bat
bin\sw_seq.exe data\test_gap.fasta --no-matrix       :: alignment, ranges, Re-score line
python scripts\check_c_week9.py                       :: C traceback vs Python (add --all for bench_5000)
bin\sw_seq.exe data\bench_1000.fasta --no-matrix --time --repeat 5 --warmup   :: timing (development only)
```

`check_c_week9.py` compares score, cell, aligned strings and ranges with the Python traceback in
`check_expected.py` (same priority) and re-scores the parsed strings in Python. It should end with
`All C results match the reference.` The timing flags are opt-in: `--time` prints the times of one run,
`--repeat N` repeats fill + traceback N times and prints min / median / mean, `--warmup` adds an extra run 0 that is
left out of the statistics, and `--csv` also prints machine-readable `CSV,...` lines.

### Week 9 results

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

### Baseline timings (official, Colab)

C is the timing baseline for `Speedup = T_sequentialC / T_CUDA`. All official timings come from **one Colab
session** (13 Nov 2026, 12:14; Intel Xeon @ 2.00 GHz, 2 logical CPUs, the C code is single-threaded; Tesla T4;
gcc 13.3.0, `-std=c99 -O2 -Wall -Wextra`), recorded in `results/week9_baseline.md`; local Windows runs are for
development only and are not reported. Each input is run once as a warm-up (not in the statistics) and then 5 times
(3 for 10,000). `alloc` is `malloc` plus zeroing the matrix, `fill` is the matrix fill only, `traceback` is the
traceback only. Reading the file and printing are not timed. Every run reproduced the verified score, cell and checksum.

Seconds, median of the timed runs (full = fill + traceback):

| Input | Cells | Runs | Fill median (min - max) | Alloc + zero | Traceback | Total |
|-------|-------|------|-------------------------|--------------|-----------|-------|
| `bench_1000` | 1,002,001 | 5 | **0.0020** (0.0020 - 0.0021) | 0.0001 | 0.000003 | **0.0021** |
| `bench_5000` | 25,010,001 | 5 | **0.0495** (0.0485 - 0.0512) | 0.0464 | 0.000049 | **0.0960** |
| `bench_10000` | 100,020,001 | 3 | **0.2111** (0.2072 - 0.2159) | 0.1925 | 0.000092 | **0.4086** |

Fill-only runs (`--no-traceback`) give fill 0.0019 / 0.0508 / 0.1980 s, so the traceback is negligible. Allocating and
zeroing the matrix is not small at 5,000 and 10,000 (about as long as the fill), so the CUDA timings must report
allocation, copies and kernel time separately and say what the speedup compares: fill vs kernel, or total vs total.

To reproduce, open `colab/SW_Week9_Timing.ipynb` on a GPU runtime, or from the project root on Colab:

```bash
mkdir -p bin
gcc -std=c99 -O2 -Wall -Wextra -o bin/sw_seq c/sw_seq.c
python3 scripts/run_baseline.py --exe bin/sw_seq      # writes results/week9_baseline.csv / .md
```

## Build and run the CUDA version (Weeks 10-11)

`cuda/sw_cuda.cu` needs an NVIDIA GPU and the CUDA toolkit; official runs are on Colab (Runtime -> Change runtime
type -> GPU). From the project root:

```bash
mkdir -p bin
nvcc -O3 -o bin/sw_cuda cuda/sw_cuda.cu
bin/sw_cuda data/test_gap.fasta                              # full alignment, same output format as sw_seq
bin/sw_cuda data/bench_1000.fasta --no-matrix --time --repeat 10
```

On Windows with an NVIDIA GPU (development only), from the x64 Native Tools Command Prompt for VS:
`nvcc -O3 -o bin\sw_cuda.exe cuda\sw_cuda.cu`.

### Week 12: timing, tiled wavefront, and profiling

The default `--kernel tiled` computes 32 x 32 tiles. Tiles on one tile anti-diagonal run together;
each block computes its tile's local diagonals with barriers. `--kernel anti` selects the original
one-kernel-launch-per-cell-anti-diagonal implementation for comparison.

CUDA timing output separates allocation, host/device zeroing, host-to-device copy, matrix kernel,
best-cell/checksum reduction, device-to-host copy, device cleanup, traceback, and total. `fill_s` is
the CUDA event duration for matrix kernels plus reduction. `total_s` includes allocations, copies,
zeroing, fill, and CPU traceback; FASTA reading and result printing are outside the timed region.
`--csv` emits one row per run. Compare C fill with CUDA fill and C total with CUDA total; the report
script also records kernel-only duration and reduction separately.

Run `colab/SW_Week12_Performance.ipynb` on a GPU runtime after configuring its repository URL and
branch. It reruns the C baseline in that Colab session, generates 15k and 20k FASTA inputs, checks
every paired C/CUDA score, best cell, and checksum, writes `results/week12/week12_cuda.csv` and `.md` (committed as `results/week12_results/`),
and profiles both kernels with Nsight Systems when available. The 20k square score matrix alone needs
about 1.49 GiB on both host and GPU; leave room for CUDA allocations and the runtime. Profiling results
are separate from timed results because instrumentation adds overhead.

### What the program does

* reads the same FASTA input and accepts the same options as `sw_seq` (`--no-matrix`, `--no-traceback`, `--match`, `--mismatch`, `--gap`, `--time`, `--repeat`, `--warmup`), and prints the same output format;
* fills the matrix on the GPU one anti-diagonal at a time (`fill_diag`, `d = 2 .. M+N`, one kernel launch per diagonal; launches in the same stream run in order, so a diagonal starts only after the previous one is complete);
* finds the best score, its cell (the *first* maximum in row-major order: `reduce_best` packs the score and the complement of the cell index into one 64-bit key and takes `atomicMax`) and the checksum (`atomicAdd`);
* copies the matrix back and runs the Week 9 traceback and re-score on the CPU (proposal Section IV: the traceback stays on the CPU);
* Week 11: every CUDA call is checked, so a failure (for example running out of GPU memory) stops with a message and exit code 1; the 46,000 length limit is enforced with the same message and exit code as `sw_seq`, and a failed host allocation is reported.

### Reproducing the Week 11 results

The Week 11 files must be in the repository: `cuda/sw_cuda.cu`, `scripts/check_cuda_week11.py` and
`colab/SW_Week11_CUDA.ipynb`, together with `c/` and the `scripts/` and `data/` folders from Weeks 7-9.

**On Colab (official results)**

1. Open `colab/SW_Week11_CUDA.ipynb` and choose a GPU runtime (Runtime -> Change runtime type).
2. In the clone cell set `BRANCH` to the branch that holds the Week 11 files (and `REPO_URL` if the repository moved).
3. Run all cells, top to bottom, in one session: environment record, clone, build of `sw_seq` and `sw_cuda`, the Week 7-9 checks, the Week 11 comparison, a full CUDA alignment, the length-limit check, optional `compute-sanitizer`, and saving the results.
4. The last cells write `results/week11_cuda_vs_c.txt` (environment + comparison) and download `week11_results.zip`. Copy the file into the repository's `results/` folder and commit it. Do not commit results from a session that was not on Colab.

**By hand** (Colab terminal, or any Linux / WSL machine with an NVIDIA GPU), from the project root:

```bash
mkdir -p bin
gcc -std=c99 -O2 -Wall -Wextra -o bin/sw_seq c/sw_seq.c
nvcc -O3 -o bin/sw_cuda cuda/sw_cuda.cu
python3 scripts/check_expected.py                # expect: All checks passed.
python3 scripts/check_c_week9.py --all           # expect: All C results match the reference.
python3 scripts/check_cuda_week11.py --all       # the Week 11 comparison
```

On Windows with an NVIDIA GPU (development only), build `bin\sw_seq.exe` as in the Week 8 section and `bin\sw_cuda.exe`
as above, then run `python scripts\check_cuda_week11.py` (add `--all`). The script finds `bin\sw_seq.exe` and
`bin\sw_cuda.exe`; use `--c-exe PATH` and `--cuda-exe PATH` if they are elsewhere.

`check_cuda_week11.py` runs both programs on all seven inputs and compares score, best cell, checksum, alignment
length, match / mismatch / gap counts, coordinates, aligned strings, the `Re-score` line and, for inputs up to
40 x 40, the whole printed matrix. Where the Python reference is fast (the four small inputs and `bench_1000`;
`bench_5000` with `--all`) it also compares the CUDA result with the Python traceback and re-scores the CUDA strings in
Python. It then repeats the comparison with custom scoring (`--match / --mismatch / --gap`). It exits with 0 if
everything matches and with 1 otherwise, and a `FAIL` line names what differs. Expected output (the paths on the first
two lines are the full paths of the two programs):

```
C    : .../bin/sw_seq
CUDA : .../bin/sw_cuda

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

A single CUDA run of the worked gap case, `bin/sw_cuda data/test_gap.fasta`, ends with:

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

### Week 11 results

Scoring +1 / -1 / -2. Values printed by the CUDA program in the team's Colab run (`sw_cuda --time --repeat 10`); each equals the C result of Week 9.

| File | Max score at cell | Range | Alignment | Re-score | Checksum | Same as C |
|------|-------------------|-------|-----------|----------|----------|-----------|
| `bench_1000` | 160 at H(784,995) | a[566..784], b[776..995] | length 225 (198 matches, 16 mismatches, 11 gaps) | 160 OK | 1,563,453 | yes |
| `bench_5000` | 805 at H(2313,1448) | a[1298..2313], b[439..1448] | length 1043 (954 matches, 29 mismatches, 60 gaps) | 805 OK | 1,445,075,095 | yes |
| `bench_10000` | 1536 at H(5403,9807) | a[3387..5403], b[7808..9807] | length 2069 (1863 matches, 85 mismatches, 121 gaps) | 1536 OK | 1,009,197,635 | yes |

The four small inputs, the four custom-scoring cases, and the complete `check_cuda_week11.py --all` were pending
the Colab run; they passed in the Week 12 session (see *Week 12 results*).
The comparison script was tested before use: it passes with the real CUDA output of the three benchmarks above (the
other cases run through a CPU stand-in of `sw_cuda.cu`), and it rejects four deliberately wrong versions (a wrong
gap penalty in the fill, a wrong match counter, a wrong checksum, and a traceback that prefers up over diagonal).

### Week 12 results

Colab session of 1 Dec 2026: Tesla T4 (15360 MiB), driver 580.82.07, CUDA 13.0 (`nvcc` 13.0.88), Intel Xeon @ 2.00 GHz
(2 logical CPUs), gcc 13.3.0 (`-O2`), Python 3.13.16, Nsight Systems 2025.3.1. Files: `results/week12_results/week12_cuda.csv`
and `.md`, `nsys/`, `session_baseline/`.

**Correctness.** In the same session `check_expected.py` passed, `check_c_week9.py --all` and `check_cuda_week11.py --all`
(default tiled kernel) ended with their "All ... match" lines, and all 40 paired rows (5 inputs x 2 kernels x warm-up + 3 runs)
reproduced the C score, best cell and checksum (`run_week12.py` stops otherwise). `bench_10000`, `bench_15000` and
`bench_20000` are compared with C only, not with Python.

**Timings** (scoring +1 / -1 / -2; medians of 3 timed runs after a warm-up, seconds). Fill speedup = C fill / CUDA fill
(kernels + `reduce_best`); total speedup = C total / CUDA total (allocation, zeroing, copies, fill, CPU traceback).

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

* Tiled is 2.2x to 5.9x faster than anti on the fill at every size.
* The fill is not where the end-to-end time goes: at 10,000 (tiled) the 0.361 s total is about 0.237 s zeroing, 0.099 s
  device-to-host copy and 0.024 s fill. Zeroing and the copy are reported but not optimised (outside the proposal's scope).
* At 1,000 the GPU is slower than C end to end. At 10,000 anti has the better total (1.14x vs 1.09x), but the difference is
  in the zeroing time (0.196 s vs 0.237 s), which neither kernel affects, so it is run-to-run variation.
* The C times are those measured alongside each CUDA run. The baseline re-run in this session (`session_baseline/`) was noisy
  at 1,000 and 5,000 (fill medians 0.0106 s and 0.1296 s against 0.0020 s and 0.0495 s in Week 9), so it is not used for speedups.

**Nsight Systems profile** (`bench_10000`, `--no-matrix --no-traceback`):

| | `anti` | `tiled` |
|---|---|---|
| Matrix kernel launches | 19,999 | 625 |
| Average matrix kernel duration | 5.1 us | 58.0 us |
| Total matrix kernel time | 101.3 ms | 36.2 ms |
| `cudaLaunchKernel` average / total | 5.9 us / 118.7 ms | 4.7 us / 2.9 ms |

For `anti`, a launch call (5.9 us) takes longer than the average kernel (5.1 us), so the run is bound by launch overhead, as the
Week 11 timings suggested; tiling cuts the launches 32-fold. Profiler overhead inflates the times (the timed runs give 58 ms and
22 ms for the two kernels), so use the profile for counts and ratios only. Only `bench_10000` was profiled.

**Limitations.** 3 timed runs per case on a shared Colab session; the drop in fill speedup from 15,000 (10.2x) to 20,000 (8.9x)
was not investigated.

## Plan

| Week | Milestone | Deliverable |
|------|-----------|-------------|
| 7 | Finalise parameters and test sequences; Colab + GitHub setup | repository with README and sample inputs (done) |
| 8 | Sequential C: input reading, matrix filling, score tracking | C program that prints the score matrix and max score (done) |
| 9 | C traceback; baseline execution times | verified C program, baseline timings (done; recorded on Colab) |
| 10 | Mid-project demo | C baseline + working CUDA matrix filling (done; CUDA output equals C on the benchmarks in the team's Colab run) |
| 11 | CUDA traceback and alignment reconstruction; compare with C | full CUDA alignment with correctness comparison (done; `check_cuda_week11.py --all` passed in the Week 12 Colab session) |
| 12 | Larger inputs, `nsys` profiling, speedup; tiled wavefront if launch overhead is high | **this repository**: tiled kernel, `run_week12.py`, paired timing CSV/Markdown, Nsight Systems profiles and the Week 12 notebook (done; measured on Colab, see *Week 12 results*) |
| 13 | Documentation and demo | final submission |

## AI Declaration

Claude was used as a helper tool in the analysis and breakdown of related literature and researches.

Claude was also used to generate code and documents in this repository: the independent Python reference and
input generator (`scripts/check_expected.py`, `scripts/gen_sequences.py`), the Week 11 comparison script and
notebook (`scripts/check_cuda_week11.py`, `colab/SW_Week11_CUDA.ipynb`), the CUDA error checks added to
`cuda/sw_cuda.cu` in Week 11, the Colab setup notebook, and drafts of the text and structure of this README.

Copilot was used as a helper tool in the formatting of the README document.

## Reference

[1] T. F. Smith and M. S. Waterman, "Identification of common molecular subsequences,"
J. Mol. Biol., vol. 147, no. 1, pp. 195-197, 1981.
