"""
check_cuda_week11.py - Week 11: compare the CUDA program's full-alignment output with the
sequential C baseline and with the independent pure-Python reference (check_expected.py).

For every input it runs BOTH programs and checks that

  * both exit with 0 and the CUDA program prints "Re-score : <score> (OK)";
  * score, best cell, checksum (sum of all matrix cells), alignment length and the
    match / mismatch / gap counts, the coordinates and the aligned strings are identical
    between C and CUDA (same traceback priority: diagonal, then up, then left);
  * for inputs up to 40 x 40 the whole score matrix printed by the two programs is identical;
  * where the Python reference is fast enough, the CUDA score, cell, checksum, strings and
    coordinates also equal the Python traceback, and the aligned strings re-score (in Python,
    from the strings only) to the maximum score and are slices of the input sequences.
test_nomatch must report "No local alignment" in both programs and print no alignment.

The same comparison is repeated with custom scoring parameters (--match / --mismatch / --gap).
bench_10000 is compared C vs CUDA only (pure Python is too slow for 100 million cells).

Usage (from the repo root, after building bin/sw_seq and bin/sw_cuda):
    python scripts/check_cuda_week11.py              tests + bench_1000 vs Python; all inputs C vs CUDA
    python scripts/check_cuda_week11.py --all        also compare bench_5000 with Python (slower)
    python scripts/check_cuda_week11.py --c-exe PATH --cuda-exe PATH
On Windows use bin\\sw_seq.exe and bin\\sw_cuda.exe (found automatically).
"""
import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_expected  # noqa: E402
from check_expected import read_fasta_pair, smith_waterman  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.path.join(ROOT, "data")
PRINT_LIMIT = 40          # both programs print the matrix only up to 40 x 40

DEFAULT_INPUTS = ["test_paper", "test_identical", "test_nomatch", "test_gap",
                  "bench_1000", "bench_5000", "bench_10000"]
PYTHON_FAST = ["test_paper", "test_identical", "test_nomatch", "test_gap", "bench_1000"]
# (input, match, mismatch, gap): small tests and bench_1000 (also compared with Python)
CUSTOM_CASES = [("test_paper", 2, 3, 1), ("test_gap", 2, 1, 3),
                ("test_identical", 3, 1, 2), ("bench_1000", 3, 2, 1)]


# --------------------------------------------------------------------------------------
# locating and running the programs
# --------------------------------------------------------------------------------------
def find_exe(explicit, stem, label):
    candidates = [explicit] if explicit else [
        os.path.join(ROOT, "bin", stem + ".exe"),
        os.path.join(ROOT, "bin", stem),
    ]
    for c in candidates:
        if c and os.path.isfile(c):
            return os.path.abspath(c)
    sys.exit(f"error: {label} program not found (looked for bin/{stem}[.exe]). "
             f"Build it first, or pass --{'c' if stem == 'sw_seq' else 'cuda'}-exe PATH.")


def parse_output(text):
    """Parse the output shared by sw_seq and sw_cuda (same print routines)."""
    info = {}
    m = re.search(r"Max score:\s*(-?\d+)", text)
    info["score"] = int(m.group(1)) if m else None
    m = re.search(r"Max cell\s*:\s*H\((\d+), (\d+)\)", text)
    info["cell"] = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    info["no_alignment"] = bool(re.search(r"Max cell\s*:\s*none", text)) or "No local alignment" in text
    m = re.search(r"Alignment:\s*length (\d+) \((\d+) matches, (\d+) mismatches, (\d+) gaps\)", text)
    info["counts"] = tuple(int(g) for g in m.groups()) if m else None
    m = re.search(r"Range\s*:\s*a\[(\d+)\.\.(\d+)\], b\[(\d+)\.\.(\d+)\]", text)
    info["range"] = tuple(int(g) for g in m.groups()) if m else None
    a_parts, b_parts = [], []
    for line in text.splitlines():
        m = re.match(r"^\s+([ab])\s+\d+\s+(\S+)\s*$", line)
        if m:
            (a_parts if m.group(1) == "a" else b_parts).append(m.group(2))
    info["a_aln"], info["b_aln"] = "".join(a_parts), "".join(b_parts)
    m = re.search(r"Re-score\s*:\s*(-?\d+) \((OK|MISMATCH)", text)
    info["rescore"] = (int(m.group(1)), m.group(2)) if m else None
    m = re.search(r"Checksum\s*:\s*(\d+)", text)
    info["checksum"] = int(m.group(1)) if m else None
    rows, lines = [], text.splitlines()
    for k, line in enumerate(lines):
        if line.startswith("Score matrix"):
            for row in lines[k + 4:]:
                if not row.strip():
                    break
                vals = [t for t in row.split()[1:] if re.fullmatch(r"-?\d+", t)]
                rows.append([int(v) for v in vals])
            break
    info["matrix"] = rows
    return info


def run_program(exe, name, scoring):
    path = os.path.join(DATA, name + ".fasta")
    a, b = read_fasta_pair(path)
    args = [exe, path]
    if len(a) > PRINT_LIMIT or len(b) > PRINT_LIMIT:
        args.append("--no-matrix")
    if scoring:
        args += ["--match", str(scoring[0]), "--mismatch", str(scoring[1]), "--gap", str(scoring[2])]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=900)
    info = parse_output(proc.stdout)
    info["exit"] = proc.returncode
    info["stderr"] = proc.stderr.strip()
    return info


# --------------------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------------------
def rescore(al_a, al_b, m, mu, d):
    """Score an alignment from the two aligned strings only."""
    if len(al_a) != len(al_b):
        return None
    total = 0
    for x, y in zip(al_a, al_b):
        if x == "-" and y == "-":
            return None
        total += -d if (x == "-" or y == "-") else (m if x == y else -mu)
    return total


def compare_c_cuda(c, g):
    """Return a list of problems comparing C output `c` with CUDA output `g`."""
    problems = []
    if c["exit"] != 0:
        problems.append(f"C exit code {c['exit']}")
    if g["exit"] != 0:
        problems.append(f"CUDA exit code {g['exit']}" + (f" ({g['stderr']})" if g["stderr"] else ""))
    for key, label in (("score", "score"), ("cell", "best cell"), ("checksum", "checksum"),
                       ("no_alignment", "'no alignment' flag"), ("counts", "length/match/mismatch/gap counts"),
                       ("range", "coordinates"), ("a_aln", "aligned string a"), ("b_aln", "aligned string b")):
        if c[key] != g[key]:
            cv, gv = c[key], g[key]
            if isinstance(cv, str) and len(cv) > 40:
                cv, gv = f"{cv[:20]}... (len {len(c[key])})", f"{gv[:20]}... (len {len(g[key])})"
            problems.append(f"{label}: C {cv} vs CUDA {gv}")
    if not c["no_alignment"] and g["rescore"] != (g["score"], "OK"):
        problems.append(f"CUDA re-score line {g['rescore']}")
    if c["matrix"] and g["matrix"] and c["matrix"] != g["matrix"]:
        problems.append("score matrix differs between C and CUDA")
    if bool(c["matrix"]) != bool(g["matrix"]):
        problems.append("only one program printed the matrix")
    return problems


def compare_python(g, a, b, ref, scoring):
    """Compare CUDA output `g` with the Python reference `ref` (a smith_waterman() result)."""
    H, score, cell, start, ref_a, ref_b = ref
    m, mu, d = scoring
    problems = []
    if g["score"] != score:
        problems.append(f"score: CUDA {g['score']} vs Python {score}")
    if g["cell"] != cell:
        problems.append(f"best cell: CUDA {g['cell']} vs Python {cell}")
    if g["checksum"] != sum(sum(r) for r in H):
        problems.append(f"checksum: CUDA {g['checksum']} vs Python {sum(sum(r) for r in H)}")
    if g["matrix"] and len(a) <= PRINT_LIMIT and len(b) <= PRINT_LIMIT and g["matrix"] != H:
        problems.append("score matrix differs from the Python matrix")
    if score == 0:
        if not g["no_alignment"] or g["a_aln"] or g["b_aln"]:
            problems.append("expected 'No local alignment' and no alignment")
        return problems
    ref_range = (start[0], cell[0], start[1], cell[1])
    if (g["a_aln"], g["b_aln"]) != (ref_a, ref_b):
        problems.append("aligned strings differ from the Python traceback")
    if g["range"] != ref_range:
        problems.append(f"coordinates: CUDA {g['range']} vs Python {ref_range}")
    rs = rescore(g["a_aln"], g["b_aln"], m, mu, d)
    if rs != score:
        problems.append(f"Python re-score of the CUDA strings {rs} != {score}")
    if g["range"]:
        i1, i2, j1, j2 = g["range"]
        if g["a_aln"].replace("-", "") != a[i1 - 1:i2]:
            problems.append("CUDA alignment a is not a[i1..i2]")
        if g["b_aln"].replace("-", "") != b[j1 - 1:j2]:
            problems.append("CUDA alignment b is not b[j1..j2]")
    return problems


def python_reference(a, b, scoring):
    """Run the Python reference with the given (match, mismatch, gap) scoring."""
    saved = (check_expected.M_SCORE, check_expected.MU, check_expected.D)
    check_expected.M_SCORE, check_expected.MU, check_expected.D = scoring
    try:
        return smith_waterman(a, b)
    finally:
        check_expected.M_SCORE, check_expected.MU, check_expected.D = saved


def run_case(c_exe, cuda_exe, name, scoring, use_python):
    """Run one input with one scoring; return (line_text, problems)."""
    custom = scoring != (1, 1, 2)
    flags = scoring if custom else None
    a, b = read_fasta_pair(os.path.join(DATA, name + ".fasta"))
    c = run_program(c_exe, name, flags)
    g = run_program(cuda_exe, name, flags)
    problems = compare_c_cuda(c, g)
    ref = None
    if use_python:
        ref = python_reference(a, b, scoring)
        problems += compare_python(g, a, b, ref, scoring)
    if g["no_alignment"]:
        detail = "no alignment"
    else:
        detail = f"len {g['counts'][0] if g['counts'] else '?'} range {g['range']}"
    who = "C = CUDA = Python" if use_python else "C = CUDA (Python not run)"
    extras = "  (matrix compared)" if (c["matrix"] and g["matrix"]) else ""
    line = f"score {g['score']} at {g['cell']}  {detail}  {who}{extras}"
    return line, problems


def main():
    ap = argparse.ArgumentParser(description="Compare the CUDA full alignment with the C baseline and Python.")
    ap.add_argument("--all", action="store_true", help="also compare bench_5000 with the Python reference")
    ap.add_argument("--c-exe", help="path to the compiled sw_seq executable")
    ap.add_argument("--cuda-exe", help="path to the compiled sw_cuda executable")
    args = ap.parse_args()

    c_exe = find_exe(args.c_exe, "sw_seq", "C")
    cuda_exe = find_exe(args.cuda_exe, "sw_cuda", "CUDA")
    python_set = PYTHON_FAST + (["bench_5000"] if args.all else [])

    print(f"C    : {c_exe}\nCUDA : {cuda_exe}\n")
    bad = 0

    print("Default scoring (+1 / -1 / -2): C vs CUDA on every input, CUDA vs Python where it is fast")
    for name in DEFAULT_INPUTS:
        line, problems = run_case(c_exe, cuda_exe, name, (1, 1, 2), name in python_set)
        print(f"  {'ok  ' if not problems else 'FAIL'} {name:16s} {line}"
              + (f"\n       problems: {'; '.join(problems)}" if problems else ""))
        bad += bool(problems)

    print("\nCustom scoring (+match / -mismatch / -gap): C vs CUDA and Python")
    for name, m, mu, d in CUSTOM_CASES:
        line, problems = run_case(c_exe, cuda_exe, name, (m, mu, d), True)
        print(f"  {'ok  ' if not problems else 'FAIL'} {name:16s} +{m}/-{mu}/-{d}  {line}"
              + (f"\n       problems: {'; '.join(problems)}" if problems else ""))
        bad += bool(problems)

    print("\nAll CUDA results match the C baseline and the reference." if not bad
          else f"\n{bad} mismatch(es).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
