# Week 9 baseline: sequential C execution times

Scoring +1 / -1 / -2. Times in seconds. Statistics exclude the warm-up run (run 0). `alloc` = malloc + zeroing the matrix; reading the file is not timed.

## Environment

- **date:** 2026-12-01 01:01
- **platform:** Linux-6.6.159+-x86_64-with-glibc2.39
- **cpu:** Intel(R) Xeon(R) CPU @ 2.00GHz
- **logical_cpus:** 2
- **gpu:** Tesla T4, 15360 MiB, 580.82.07
- **compiler:** gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- **flags:** -std=c99 -O2 -Wall -Wextra
- **python:** 3.13.16

## Summary (full = fill + traceback)

| Input | Runs | Fill median | Fill min-max | Traceback median | Alloc median | Total median |
|---|---|---|---|---|---|---|
| bench_1000 | 5 | 0.0106 | 0.0059 - 0.0116 | 0.000005 | 0.0002 | 0.0108 |
| bench_5000 | 5 | 0.1296 | 0.0926 - 0.1618 | 0.000086 | 0.0714 | 0.1964 |
| bench_10000 | 3 | 0.1986 | 0.1984 - 0.2117 | 0.000087 | 0.1860 | 0.3847 |

## Fill-only runs (`--no-traceback`), to confirm the traceback is negligible

| Input | Runs | Fill median | Total median |
|---|---|---|---|
| bench_1000 | 5 | 0.0045 | 0.0047 |
| bench_5000 | 5 | 0.0494 | 0.0951 |
| bench_10000 | 3 | 0.1967 | 0.3817 |

Every run reproduced the verified score, best cell and checksum.
