#!/usr/bin/env python3
"""Paired C/CUDA Week 12 timing, correctness, and speedup report."""
import argparse
import csv
import os
import statistics
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_INPUTS = ["bench_1000", "bench_5000", "bench_10000", "bench_15000", "bench_20000"]
CSV_FIELDS = ["input", "M", "N", "mode", "run", "warmup", "alloc_s", "memset_s",
              "h2d_s", "kernel_s", "reduce_s", "d2h_s", "free_s", "fill_s",
              "traceback_s", "total_s", "score", "cell_i", "cell_j", "checksum"]


def run(exe, args):
    p = subprocess.run([exe] + args, cwd=ROOT, capture_output=True, text=True, timeout=3600)
    if p.returncode:
        raise RuntimeError(f"{os.path.basename(exe)} failed ({p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    rows = []
    for line in p.stdout.splitlines():
        if line.startswith("CSV,") and not line.startswith("CSV,input,"):
            rows.append(line.split(","))
    if not rows:
        raise RuntimeError(f"{os.path.basename(exe)} produced no CSV rows")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--c-exe", default="bin/sw_seq")
    ap.add_argument("--cuda-exe", default="bin/sw_cuda")
    ap.add_argument("--inputs", nargs="+", default=DEFAULT_INPUTS)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out-dir", default="results/week12")
    ns = ap.parse_args()
    c_exe = os.path.abspath(os.path.join(ROOT, ns.c_exe)) if not os.path.isabs(ns.c_exe) else ns.c_exe
    cuda_exe = os.path.abspath(os.path.join(ROOT, ns.cuda_exe)) if not os.path.isabs(ns.cuda_exe) else ns.cuda_exe
    out_dir = os.path.abspath(ns.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    all_rows = []
    for name in ns.inputs:
        fasta = os.path.join("data", name + ".fasta")
        if not os.path.isfile(os.path.join(ROOT, fasta)):
            raise RuntimeError(f"input not found: {fasta}")
        print(f"paired timing: {name} ({ns.repeat} measured runs + warm-up)", flush=True)
        c_rows = run(c_exe, [fasta, "--no-matrix", "--repeat", str(ns.repeat), "--warmup", "--csv"])
        c_by_run = {int(row[4]): row for row in c_rows}
        for mode in ("anti", "tiled"):
            g_rows = run(cuda_exe, [fasta, "--no-matrix", "--kernel", mode,
                                    "--repeat", str(ns.repeat), "--warmup", "--csv"])
            for row in g_rows:
                # CUDA CSV: CSV,input,M,N,run,kernel,alloc,memset,H2D,kernel,reduce,D2H,free,fill,trace,total,score,i,j,checksum
                run_no = int(row[4])
                c_row = c_by_run.get(run_no)
                if c_row is None:
                    raise RuntimeError(f"{name}/{mode}: C did not produce run {run_no}")
                c_result = (int(c_row[9]), int(c_row[10]), int(c_row[11]), int(c_row[12]))
                g_result = (int(row[16]), int(row[17]), int(row[18]), int(row[19]))
                if c_result != g_result:
                    raise RuntimeError(f"{name}/{mode}/run {run_no}: C {c_result} != CUDA {g_result}")
                all_rows.append({
                    "input": name, "M": int(row[2]), "N": int(row[3]), "mode": mode,
                    "run": run_no, "warmup": int(run_no == 0), "alloc_s": float(row[6]),
                    "memset_s": float(row[7]), "h2d_s": float(row[8]),
                    "kernel_s": float(row[9]), "reduce_s": float(row[10]),
                    "d2h_s": float(row[11]), "free_s": float(row[12]),
                    "fill_s": float(row[13]), "traceback_s": float(row[14]),
                    "total_s": float(row[15]),
                    "score": g_result[0], "cell_i": g_result[1],
                    "cell_j": g_result[2], "checksum": g_result[3],
                    "c_fill_s": float(c_row[6]), "c_total_s": float(c_row[8]),
                })

    csv_path = os.path.join(out_dir, "week12_cuda.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS + ["c_fill_s", "c_total_s"])
        writer.writeheader()
        writer.writerows(all_rows)

    md_path = os.path.join(out_dir, "week12_cuda.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Week 12 paired C/CUDA timings\n\n")
        f.write("Scoring +1/-1/-2. Warm-up excluded; values are medians in seconds. "
                "Each CUDA run was checked against C for score, best cell, and checksum.\n\n")
        f.write("CUDA `fill` is the GPU event time for matrix kernels plus the best-cell/checksum reduction. "
                "CUDA `total` is the measured wall time for allocation + zeroing + copies + fill + CPU "
                "traceback.\n\n")
        f.write("| Input | Kernel | C fill | CUDA kernel | CUDA reduction | CUDA fill | Fill speedup | "
                "C total | CUDA total | Total speedup |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for name in ns.inputs:
            for mode in ("anti", "tiled"):
                rs = [r for r in all_rows if r["input"] == name and r["mode"] == mode and not r["warmup"]]
                if not rs:
                    continue
                med = lambda key: statistics.median(r[key] for r in rs)
                cfill, gfill, ctotal = med("c_fill_s"), med("fill_s"), med("c_total_s")
                gtotal = med("total_s")
                f.write(f"| {name} | {mode} | {cfill:.6f} | {med('kernel_s'):.6f} | "
                        f"{med('reduce_s'):.6f} | {gfill:.6f} | {cfill/gfill:.2f}x | "
                        f"{ctotal:.6f} | {gtotal:.6f} | {ctotal/gtotal:.2f}x |\n")
        f.write("\nNsight Systems profiling is intentionally separate from timing runs; profiler overhead "
                "must not be included in these measurements. See `colab/SW_Week12_Performance.ipynb`.\n")
    print(f"wrote {csv_path}\nwrote {md_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"error: {exc}")
