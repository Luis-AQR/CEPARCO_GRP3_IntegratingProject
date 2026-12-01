# Week 12 paired C/CUDA timings

Scoring +1/-1/-2. Warm-up excluded; values are medians in seconds. Each CUDA run was checked against C for score, best cell, and checksum.

CUDA `fill` is the GPU event time for matrix kernels plus the best-cell/checksum reduction. CUDA `total` is the measured wall time for allocation + zeroing + copies + fill + CPU traceback.

| Input | Kernel | C fill | CUDA kernel | CUDA reduction | CUDA fill | Fill speedup | C total | CUDA total | Total speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bench_1000 | anti | 0.002111 | 0.007285 | 0.000033 | 0.007317 | 0.29x | 0.002258 | 0.009219 | 0.24x |
| bench_1000 | tiled | 0.002111 | 0.001211 | 0.000029 | 0.001241 | 1.70x | 0.002258 | 0.004055 | 0.56x |
| bench_5000 | anti | 0.053400 | 0.029237 | 0.000450 | 0.029684 | 1.80x | 0.097928 | 0.101941 | 0.96x |
| bench_5000 | tiled | 0.053400 | 0.006942 | 0.000447 | 0.007385 | 7.23x | 0.097928 | 0.078999 | 1.24x |
| bench_10000 | anti | 0.205746 | 0.058264 | 0.001804 | 0.060070 | 3.43x | 0.393393 | 0.343586 | 1.14x |
| bench_10000 | tiled | 0.205746 | 0.022321 | 0.001896 | 0.024218 | 8.50x | 0.393393 | 0.361372 | 1.09x |
| bench_15000 | anti | 0.454355 | 0.105931 | 0.004188 | 0.110127 | 4.13x | 0.885100 | 0.737739 | 1.20x |
| bench_15000 | tiled | 0.454355 | 0.040341 | 0.004196 | 0.044540 | 10.20x | 0.885100 | 0.670319 | 1.32x |
| bench_20000 | anti | 0.830857 | 0.199416 | 0.007587 | 0.206992 | 4.01x | 1.590540 | 1.309988 | 1.21x |
| bench_20000 | tiled | 0.830857 | 0.085528 | 0.007627 | 0.093172 | 8.92x | 1.590540 | 1.213177 | 1.31x |

Nsight Systems profiling is intentionally separate from timing runs; profiler overhead must not be included in these measurements. See `colab/SW_Week12_Performance.ipynb`.
