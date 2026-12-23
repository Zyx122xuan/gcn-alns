"""Corrected A1 trajectories on the locked panel (declared protocol deviation).

python -B scripts/run_ablation_a1.py results/formal_panel/lock.json
python -B scripts/run_ablation_a1.py results/formal_dry_dev_r3/lock.json   # development check

The executed A1 equalled RC-ALNS-B. This entry reuses the locked inputs, configuration,
budgets, offsets, clocks and final verification of run_ablation.py and only installs the
adapter that applies the registered A1 definition. It refuses to run anything but A1.
"""
import argparse
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import run_ablation as base
from scripts import run_formal as f
from gcnalns.ablations import v12, v12_a1

FILES = ("scripts/run_ablation_a1.py", "src/gcnalns/ablations/v12_a1.py")


def trajectory(job):
    f.require(job["base"] == "A1", "only A1")
    kept = []

    @contextmanager
    def corrected(cfg, name):
        with v12_a1.variant(cfg, name) as traces:
            yield
        kept.extend(traces)

    with patch.object(v12, "variant", corrected):
        result = base.trajectory(job)
    f.require(len(kept) == len(result["history"]["rounds"]), "A1 trace count")
    f.require(all(t["search_calls"] == 0 and t["end_requests"] <= 1 for t in kept), "A1 not effective")
    result["history"]["a1_traces"] = kept
    return result


def child(job, attempt, path, run_provenance=None):
    with patch.object(f, "trajectory", trajectory):
        base.original_child(job, attempt, path, run_provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    dev = args.lock == base.DEV/"lock.json"
    f.require(dev or args.lock == f.FORMAL/"lock.json", "lock path")
    cases, registration = f.locked(args.lock)
    f.require_provenance(formal=not dev)
    if not dev:
        locked = f.json.loads(args.lock.read_bytes())["ablations"]
        f.require(locked == base.identity(), "ablation identity")
        registration["ablations"] = locked
    registration["a1_correction"] = {p: f.sha(f.git("cat-file", "blob", "HEAD:"+p)) for p in FILES}
    jobs = [dict(case=r, base="A1", offset=o) for r in sorted(cases, key=lambda r: r["iid"]) for o in f.OFFSETS]
    f.random.Random(2026).shuffle(jobs)
    f.require(len(jobs) == (51 if dev else 855), "job count")
    out = args.output or (base.DEV/"ablation_a1" if dev else Path("results/formal_ablation_a1_corrected"))
    with patch.object(f, "child", child), patch.object(f, "labels", lambda j: [j["base"]]):
        f.execute(jobs, out, registration)


if __name__ == "__main__":
    main()
