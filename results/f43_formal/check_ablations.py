"""Reproduce the controls on one Task U training example and a synthetic reset case.

Only this diagnostic script observes round-local calls. Stop after four
complete rounds, including the first V3.3 recovery round. Keep the frozen
iteration limits, operators and CPU clock. Never load a formal instance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
from itertools import islice
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if __name__ == "__main__":
    for var in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[var] = "1"
    sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from gcnalns.algorithms.rc_alns_v32 import RCALNSV32
from gcnalns.algorithms.rc_alns_v33 import RCALNSV33
from gcnalns.config import load_f43_config
from gcnalns.core.model import Continuum, Instance, Node, Task, Workflow
from gcnalns.data.capacity import DEV_TRACE
from gcnalns.data.instance_builder import load_instance
from gcnalns.utils.provenance import config_hash, content_hash, file_hash
from results.f43_formal.ablations import METHODS, scheduler

IID = "train_Epigenomics_small_medium_r4_tight_draw1_real"
SEED = 1201
TAKE = 4
ARCHIVE = ROOT / "results/f43_dev/baseline_pilot"


def development():
    plan = json.loads((ARCHIVE / "manifest.json").read_bytes())
    path = ROOT / "data/protocols/real_v1_gcn3/train" / (IID + ".json")
    assert file_hash(path) == plan["inputs"][IID]["sha"]
    j = plan["jobs"].index(dict(iid=IID, method="V3.3", seed=SEED))
    job = ARCHIVE / "raw" / f"{j:03d}.json.gz"
    audit = json.loads((ARCHIVE / "audit.json").read_bytes())
    assert file_hash(job) == audit["raw_sha256"][job.name]
    row, = json.loads(gzip.decompress(job.read_bytes()))["rows"]
    assert row["iid"] == IID and row["seed"] == SEED and row["method"] == "V3.3"
    assert row["external_retry"] == "file"
    old = [{k: v for k, v in e.items() if k != "cpu"} for e in row["log"] if e["round"] < TAKE]
    loader = load_f43_config()
    loader["resources"]["trace_path"] = DEV_TRACE
    inst = load_instance(path, loader)
    assert inst.iid == IID and inst.meta["role"] == "train"
    return inst, old, dict(input_sha256=file_hash(path), archive=job.relative_to(ROOT).as_posix(),
                           archive_sha256=file_hash(job), matching_events=len(old))


def synthetic():
    """The single-task boundary from test_v33, with unmodified proposals.

    The cheapest worker misses D by 0.001. A cheap infeasible state can
    persist long enough for the 50-step return to a verified incumbent.
    """
    workers = [(2., 5.), (1., 1.), (.5, .1)]
    nodes = {k: Node(k, speed, 16., 16., 0., 0., 0., price, "edge", str(k),
                     cpu_util=0., mem_util=0.) for k, (speed, price) in enumerate(workers)}
    wf = Workflow("tiny", {0: Task(0, 4., ranku=4.)}, [], {})
    fields = dict(revision="4.2", output_mb={"0": 0.}, external={"0": []}, resident_mem={"0": .1})
    inst = Instance("tiny", wf, Continuum(nodes, {}), 11.501, 100., {"f4": fields})
    return inst, None, dict(speed_price=[list(x) for x in workers], workload=4.,
                            deadline=inst.deadline, recovery_window=inst.recovery_window)


def placement(sol):
    # Keep insertion order as well as the order of a task's replicas.
    return None if sol is None else [(i, ks, sol.mode[i]) for i, ks in sol.placement.items()]


class Observer:
    """Read actual proposals and pool penalties without drawing random numbers."""

    def __init__(self):
        self.steps = []
        self.counts = Counter(joint=0, ordinary_hits=0, ordinary_penalties=0,
                              recovery_hits=0, recovery_penalties=0)
        self.pending = None

    def flush(self):
        if self.pending is None:
            return
        kind, e, original, key = self.pending
        self.pending = None
        assert e[6] == key
        if original != (e[0], e[5]):
            self.counts[kind + "_penalties"] += 1

    def watch(self, current, index):
        propose, joint, pooled = current._proposal, current._joint, current.pooled
        kind = "recovery" if getattr(current.info, "regression", False) else "ordinary"

        def observe_proposal(inst, fac, cur, cur_e, names, weights):
            candidate, picks = propose(inst, fac, cur, cur_e, names, weights)
            self.steps.append(dict(round=index, step=current.event_step,
                                   stage=picks[-1] if picks else current.stage,
                                   operators=list(picks), current=content_hash(placement(cur)),
                                   proposal=content_hash(placement(candidate))))
            return candidate, picks

        def observe_joint(*args):
            self.counts["joint"] += 1
            return joint(*args)

        def observe_pool(*args):
            self.flush()
            excess, key = pooled(*args)
            if excess > 1e-9:
                # Both the nested V3 check() and V33Round._check use local e.
                # Save its pre-update objective and violation, then observe
                # the same list after the caller applies its feedback rule.
                e = sys._getframe(1).f_locals["e"]
                assert e[2] is args[2] and key is not None
                self.counts[kind + "_hits"] += 1
                self.pending = (kind, e, (e[0], e[5]), key)
            return excess, key

        current._proposal = observe_proposal
        current._joint = observe_joint
        current.pooled = observe_pool

    def trace(self, run, inst, version="v33"):
        original = run._plan

        def prefix(instance):
            for index, (mode, current) in enumerate(islice(original(instance), TAKE)):
                if index:
                    self.watch(current, index)
                yield mode, current
                self.flush()

        run._plan = prefix
        final = run.schedule(inst)
        info = final.meta[version]
        rounds = info["rounds"]
        assert len(rounds) == TAKE and all(r["completed"] for r in rounds)
        assert len(self.steps) == info["search_iterations"]
        assert self.counts["joint"] == sum("joint" in s["operators"] for s in self.steps)
        for field in ("wide_joint_moves", "scarcity_attempts", "chain_attempts", "group_moves",
                      "regression", "early_r1_calls", "resets"):
            self.counts[field] = sum(r.get(field, 0) for r in rounds)
        events = []
        for index, record in enumerate(run.rounds):
            for cpu, _, price, sol, step in record.events:
                assert cpu <= run.clock.limits[-1]
                layout = dict(placement=sol.placement, order=sol.order, mode=sol.mode)
                events.append(dict(round=index, step=step, cost=price, layout=content_hash(layout),
                                   backups=sum(sol.mode.values()), stage=sol.meta[version + "_source"]))
        summary = dict(counts=dict(self.counts), proposals=len(self.steps), events=len(events),
                       proposal_sha256=content_hash(self.steps), event_sha256=content_hash(events),
                       v3=asdict(run.v3), policy=asdict(run.policy))
        return summary, self.steps, events


def first_difference(a, b, *, placements=False):
    for i, (x, y) in enumerate(zip(a, b)):
        if (any(x[k] != y[k] for k in ("current", "proposal")) if placements else x != y):
            return dict(index=i, reference=x, variant=y)
    return None


def prove(case):
    inst, archive, provenance = case()
    cfg = load_f43_config()
    traces = {}
    for method in (*METHODS, "direct_v33", "direct_v32"):
        print(f"Checking {method} on {inst.iid}, seed {SEED}", flush=True)
        if method == "direct_v33":
            run = RCALNSV33(cfg, seed=SEED)
        elif method == "direct_v32":
            run = RCALNSV32(cfg, seed=SEED)
        else:
            run = scheduler(method, cfg, SEED)
        traces[method] = Observer().trace(run, inst, "v32" if method == "direct_v32" else "v33")

    base, steps, events = traces["V3.3"]
    assert (steps, events) == traces["direct_v33"][1:]
    assert traces["A5"][1:] == traces["direct_v32"][1:]
    if archive is not None:
        assert content_hash(events) == content_hash(archive)
        assert base["counts"]["wide_joint_moves"] > 0 and base["counts"]["early_r1_calls"] > 0
    else:
        assert base["counts"]["resets"] > 0
    counts = {method: traces[method][0]["counts"] for method in METHODS}
    for key in ("joint", "chain_attempts", "scarcity_attempts", "group_moves",
                "ordinary_penalties", "recovery_penalties", "regression"):
        assert base["counts"][key] > 0, key
    assert counts["A1"]["joint"] == counts["A1"]["wide_joint_moves"] == 0
    assert counts["A2"]["joint"] > 0
    for method in ("A1", "A2"):
        assert counts[method]["chain_attempts"] == counts[method]["scarcity_attempts"] == 0
    assert counts["A3"]["group_moves"] == 0
    for kind in ("ordinary", "recovery"):
        assert counts["A4"][kind + "_hits"] > 0 and counts["A4"][kind + "_penalties"] == 0
    assert counts["A5"]["regression"] == counts["A5"]["early_r1_calls"] == counts["A5"]["resets"] == 0

    differences = {}
    for method in METHODS[1:]:
        _, proposed, accepted = traces[method]
        delta = first_difference(steps, proposed, placements=True)
        if archive is None or method != "A5":
            assert delta is not None, method
        differences[method] = dict(proposal=delta, event=first_difference(events, accepted))
    return dict(iid=inst.iid, seed=SEED, external_retry="file", config_hash=config_hash(cfg),
                complete_rounds=TAKE, control=provenance, excluded=["cpu", "wall"],
                methods={k: r[0] for k, r in traces.items()}, first_differences=differences)


def save(case):
    evidence = prove(case)
    target = HERE / f"ablation_{case.__name__}.json"
    if target.exists():
        assert json.loads(target.read_bytes()) == evidence, "Ablation trace changed"
    else:
        target.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n",
                          encoding="utf8", newline="\n")
    print(f"Verified controls and ablations in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("synthetic", "development", "both"), default="both")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    for case in (synthetic, development):
        if args.case in ("both", case.__name__):
            save(case)
