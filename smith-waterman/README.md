# Smith-Waterman, C vs CUDA: implementation folder

This folder holds the code, inputs, scripts, notebooks and results of the CEPARCO Group 3 integrating project.

**All documentation is in the [root README](../README.md):** progress, weekly reports, results, and how to
build, run and check the programs (see *Using the code* there). This file used to be a second README; its
content was merged into the root one in Week 13.

Quick start (Colab or Linux, from this folder):

```bash
mkdir -p bin
gcc -std=c99 -O2 -Wall -Wextra -o bin/sw_seq c/sw_seq.c
nvcc -O3 -lineinfo -o bin/sw_cuda cuda/sw_cuda.cu
python3 scripts/check_cuda_week11.py --all
```
