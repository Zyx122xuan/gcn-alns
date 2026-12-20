"""H: development-only frozen v1.1 replay. Run from repository root in a fresh result directory."""
from regression import f, tr, worker, key, write_json, check
from gcnalns.data.links import pair_factors
from gcnalns.config import load_config, FROZEN_CONFIG_PATH
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import time, os, sys

OUT = Path("results/frozen_v11")
MAIN = Path("config/frozen/rc_alns_v11.yaml")
DEV = Path("config/rc_alns_v11_dev.yaml")


def selected(stage, path=FROZEN_CONFIG_PATH):
    if stage == 0:
        return load_config(path)
    check(stage == 2, stage)
    config = load_config(MAIN)
    if path == f.frozen.variant("no_cache"):
        config = deepcopy(config)
        config["alns"]["verification_cache"] = False
    else:
        check(path == FROZEN_CONFIG_PATH or path == f.frozen.MAIN, path)
    return config


def replay(job):
    original, fresh = f.frozen.solve, tr.bp.fresh

    def solve(*args):
        pair_factors.cache_clear()
        return original(*args)

    def cold(case):
        pair_factors.cache_clear()
        return fresh(case)

    with patch.object(f, "cfg", selected), patch.object(tr, "cfg", selected), \
         patch.object(f.frozen, "solve", solve), patch.object(tr.bp, "fresh", cold):
        row, = worker(job)
    check(all(os.environ[k]=="1" for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS",
                                         "OMP_NUM_THREADS","NUMEXPR_NUM_THREADS")), "threads")
    return [row]


def main():
    t = time.monotonic()
    check(f.file_hash(FROZEN_CONFIG_PATH) ==
          "334a74a6c31819d71f889eb124bb5ab4c7c60ff981532d69c70dd244e4ef9376", "v1")
    check(f.file_hash(MAIN) ==
          "ab1f5b09cb13a2dd45f89993cba01f0f8c4062ba5666ab59ce76867540f2a5d7", "v1.1")
    new = load_config(MAIN).data
    changes = dict(verifier_impl="v1.1", verifier_e1=True)
    check(new == load_config(DEV).data == dict(load_config(FROZEN_CONFIG_PATH).data, **changes),
          "config delta")
    f.OUT = OUT
    f.frozen.check_configs()
    jobs, identity = f.frozen.panel()
    summary = dict(config=f.file_hash(MAIN), changes=changes, panel=identity, workers=26,
                   threads=1, python=sys.version)
    for name, tasks, n in [("frozen2", [(2, x) for x in jobs], 975),
                           ("trajectory", tr.jobs(), 360)]:
        rows = f.run(name, replay, [(name, job) for job in tasks], n)
        check(len({key(name, r) for r in rows}) == n, "identities")
        if name == "frozen2":
            summary.update(frozen=len(rows), feasible=sum(int(r["feasible"]) for r in rows),
                           paired=sum(bool(r["B"]) for r in rows))
            check(summary["paired"]==195, "no-cache")
        else:
            summary.update(trajectories=len(rows), records=sum(r["records"] for r in rows))
            check(summary["records"]==493984, "steps")
    summary["wall"] = time.monotonic()-t
    write_json(OUT/"summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
