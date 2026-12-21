"""Run each test module in its own Python process.

This is a test-orchestration helper. It does not set KMP_DUPLICATE_LIB_OK and
does not alter the code under test. Each module receives a fresh interpreter so
the GCN/torch test imports cannot contaminate NumPy-only modules.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/m2_tests"
SUMMARY_RE = re.compile(r"(?:(\d+) passed)?(?:,?\s*(\d+) failed)?(?:,?\s*(\d+) skipped)?(?:,?\s*(\d+) xfailed)?(?:,?\s*(\d+) xpassed)?")


def counts(stdout: str, stderr: str):
    text = stdout + "\n" + stderr
    passed = failed = skipped = xfailed = xpassed = 0
    for line in reversed(text.splitlines()):
        if not any(word in line for word in ("passed", "failed", "skipped", "xfailed", "xpassed")):
            continue
        passed = int(re.search(r"(\d+) passed", line).group(1)) if re.search(r"(\d+) passed", line) else 0
        failed = int(re.search(r"(\d+) failed", line).group(1)) if re.search(r"(\d+) failed", line) else 0
        skipped = int(re.search(r"(\d+) skipped", line).group(1)) if re.search(r"(\d+) skipped", line) else 0
        xfailed = int(re.search(r"(\d+) xfailed", line).group(1)) if re.search(r"(\d+) xfailed", line) else 0
        xpassed = int(re.search(r"(\d+) xpassed", line).group(1)) if re.search(r"(\d+) xpassed", line) else 0
        break
    if passed == failed == skipped == xfailed == xpassed == 0:
        for line in text.splitlines():
            marker = re.search(r"^([.FsiXx]+)\s+\[\d+%\]", line.strip())
            if not marker:
                continue
            symbols = marker.group(1)
            passed = symbols.count(".")
            failed = symbols.count("F")
            skipped = symbols.count("s")
            xfailed = symbols.count("x")
            xpassed = symbols.count("X")
            break
    return dict(passed=passed, failed=failed, skipped=skipped, xfailed=xfailed, xpassed=xpassed)


def run(path: Path, index: int, basetemp_root: Path, root: Path, out: Path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    for key in ("KMP_DUPLICATE_LIB_OK", "KMP_INIT_AT_FORK", "MKL_SERVICE_FORCE_INTEL"):
        env.pop(key, None)
    env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    started = time.perf_counter()
    basetemp = basetemp_root / f"{index:02d}"
    basetemp.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "--basetemp", str(basetemp),
                           str(path.relative_to(root))],
                          cwd=root, env=env, text=True, capture_output=True)
    stdout_path = out / f"{path.stem}.stdout.txt"
    stderr_path = out / f"{path.stem}.stderr.txt"
    stdout_path.write_text(proc.stdout, encoding="utf-8")
    stderr_path.write_text(proc.stderr, encoding="utf-8")
    text = proc.stdout + "\n" + proc.stderr
    runtime_abort = "Fatal Python error: Aborted" in text or proc.returncode < 0
    library_hint = any(token in text for token in ("OMP: Error", "libiomp", "libomp", "mkl_rt", "OpenMP"))
    return dict(file=path.relative_to(root).as_posix(), exit_code=proc.returncode,
                duration_seconds=time.perf_counter() - started, **counts(proc.stdout, proc.stderr),
                runtime_abort=runtime_abort, runtime_library_hint=library_hint,
                stdout=stdout_path.relative_to(out).as_posix(),
                stderr=stderr_path.relative_to(out).as_posix(),
                basetemp=str(basetemp))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--basetemp-root", type=Path,
                        default=ROOT / ".test_tmp" / "isolated")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    basetemp_root = args.basetemp_root.resolve()
    basetemp_root.mkdir(parents=True, exist_ok=True)
    results = [run(path, i, basetemp_root, root, out)
               for i, path in enumerate(sorted((root / "tests").glob("test_*.py")))]
    report = dict(python=sys.version, tests=len(results), results=results,
                  all_pass=(all(x["exit_code"] == 0 for x in results)))
    (out / "isolation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in results:
        print(row["file"], row["exit_code"], row["passed"], row["failed"], row["skipped"],
              "runtime_abort=" + str(row["runtime_abort"]), flush=True)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
