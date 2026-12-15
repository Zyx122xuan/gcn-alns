"""Training-only v4 pilot and paired oracle experiment. No learning or test entry point."""
import argparse
import math
import random
import time
from collections import ChainMap, Counter
from pathlib import Path

from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.algorithms.alns.operators import REPAIR_OPS, _q, _strip, congested_node_removal
from gcnalns.algorithms.alns.solver import ALNS, deployment_key
from gcnalns.algorithms.alns.worst_node import worst_node, rank_candidates, EPS
from gcnalns.config import load_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.protection import check_protection_policy
from gcnalns.core.recovery import effective_budget, check_resource_feasibility
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.eval import metrics
from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import content_hash, code_version, file_hash, write_manifest
from scripts.v4_cache import CFG, V3, PROTOCOL3, OUT, WORKERS, run_tasks

UP = OUT / "upper"
PILOT = {"low": 0, "medium": 7, "high": 6}
DEV = {"low": 90, "medium": 72, "high": 107}
METHODS = ("plain", "enhanced", "oracle")
SOURCE = "774efde051a4d1d30cbec1ce9e3cdcce49142012e6367eed3a7651ecd3313885"


def training():
    lock, doc = load_json(V3 / "freeze.json"), load_json(PROTOCOL3)
    sha = doc.pop("sha256")
    if sha != content_hash(doc) or sha != lock["protocol_sha256"] or file_hash(CFG) != lock["selected_config_sha256"]:
        raise ValueError("Protocol/config changed")
    rows = doc["splits"]["train"]
    hours, snapshots = Counter(), Counter()
    for row in rows:
        p = (PROTOCOL3.parent / row["path"]).resolve()
        if (p.parent != (PROTOCOL3.parent / "train").resolve() or not row["iid"].startswith("train_")
                or file_hash(p) != row["sha256"]):
            raise ValueError("Wrong split/hash")
        raw = load_json(p)
        m = raw["meta"]
        if raw["iid"] != row["iid"] or m["role"] != "train" or m["schedule_order"] != "ranku":
            raise ValueError("Unexpected training instance")
        load, hour = m["load"], m["window"]
        hours[load, hour] += 1
        snapshots[row["content_sha256"], hour] += 1
        row.update(load=load, hour=hour, sla=m["sla_scenario"], dag=m["file"], seed=m["seed"])
    if (len({r["iid"] for r in rows}) != 810 or len(hours) != 18 or set(hours.values()) != {45}
            or len(snapshots) != 270 or set(snapshots.values()) != {3}):
        raise ValueError("Incomplete hours or snapshots")
    for load in PILOT:
        group = sorted(h for l, h in hours if l == load)
        if len(group) != 6 or (group[0], group[-1]) != (PILOT[load], DEV[load]):
            raise ValueError(group)
    for field in ("resource_sha256", "content_sha256", "seed", "hour"):
        dev = {r[field] for r in rows if r["hour"] == DEV[r["load"]]}
        fit = {r[field] for r in rows if r["hour"] != DEV[r["load"]]}
        if dev & fit:
            raise ValueError("Shared " + field)
    return rows


def sample_steps(steps, total):
    chosen = []
    for quarter in range(4):
        block = [i for i in steps if 4 * (i - 1) // total == quarter]
        chosen.extend(block if len(block) <= 2 else (block[0], block[-1]))
    pool = [i for i in steps if i not in chosen]
    chosen.extend(random.Random(2026).sample(pool, min(len(pool), 8 - len(chosen))))
    return sorted(chosen)


def winner(values):
    best = min(values)
    return next(j for j, v in enumerate(values) if v <= best + EPS)


def promote(tasks, j):
    return [tasks[j]] + tasks[:j] + tasks[j+1:]


def passes(oracle, enhanced, plain):
    return (oracle - enhanced) * 100 >= 3 * 675 and oracle >= plain


def describe(inst, sol, fac, cfg, base, res):
    return dict(key=deployment_key(sol), c=base.cmax, r=res.r_max, b=res.r_eff,
                v=max(0., res.r_max - res.r_eff), feasible=res.feasible,
                worst=min(k for k, v in res.per_fault.items() if v == res.r_max),
                cost=compute_cost(inst, sol, base, fac, cfg, recovery_cost=res.recovery_cost).total)


class Probe(ALNS):
    """Observe v4 or promote exactly one task. All other decisions belong to ALNS."""
    def __init__(self, cfg, seed, offline):
        super().__init__(cfg, seed)
        self.offline = offline
        self.counts = Counter()
        self.branch_seconds = 0.
        self.states = []
        self.pending = {}
        self.seen = set()
        self.overlay = {}
        self.branch_factory = None

    def _roulette(self, names, weights):
        selected = super()._roulette(names, weights)
        if selected in REPAIR_OPS:
            self.repair = selected
        return selected

    def _search(self, inst):
        solution = super()._search(inst)
        if self.offline:
            for step in sample_steps(list(self.pending), self.counts["steps"]):
                self.compare(inst, step, *self.pending[step])
        self.pending.clear()
        self.overlay.clear()
        return solution

    def _destroy(self, name, instance, cand, factory, gcn_score):
        self.counts["steps"] += 1
        if name != "worst_node":
            return super()._destroy(name, instance, cand, factory, gcn_score)
        self.counts["worst"] += 1
        base = compute_schedule(instance, cand, factory, self.cfg)
        res = self._verify_deployment(instance, cand, factory, base)
        node = worst_node(cand, res)
        if node is None:
            self.last_worst_node = None, 0
            self.counts["fallback"] += 1
            return congested_node_removal(instance, cand, self.cfg, self.rng)
        ranked = rank_candidates(instance, cand, base, res, node, factory, self.cfg, self.ablation)
        tasks = [x.task for x in ranked]
        self.last_worst_node = node, len(tasks)
        q = _q(instance, self.cfg, self.rng)
        top = tasks[:6]
        step = self.counts["steps"]
        if not math.isfinite(res.r_max):
            self.counts["infinite"] += 1
        elif base.cmax > instance.deadline + EPS:
            self.counts["late"] += 1
        elif len(top) < 2:
            self.counts["singleton"] += 1
        elif self.offline:
            key = deployment_key(cand), node, self.repair
            if key not in self.seen:
                self.seen.add(key)
                self.pending[step] = (cand.clone(), base, res, node, self.repair, top, q)
                self.counts["unique"] += 1
            else:
                self.counts["duplicate"] += 1
        elif q < len(top):
            j = self.compare(instance, step, cand, base, res, node, self.repair, top, q)
            tasks = promote(tasks, j)
        else:
            self.counts["fixed_set"] += 1
        removed = tasks[:q]
        _strip(cand, removed)
        return removed

    def compare(self, inst, step, sol, base, res, node, repair, top, q):
        t0 = time.perf_counter()
        if self.branch_factory is None:
            self.branch_factory = get_factory(inst, self.cfg)
        fac = self.branch_factory
        budget = max(effective_budget(inst, min(base.cmax, inst.deadline)), 0.)
        prior = self._verification_cache
        hits, misses = self.verification_hits, self.verification_misses
        self._verification_cache = ChainMap(self.overlay, prior)
        values, branches = [], []
        if self.offline:
            initial = describe(inst, sol, fac, self.cfg, base, res)
        try:
            for task in top:
                trial = sol.clone()
                _strip(trial, [task])
                engine = Repairer(inst, fac, self.cfg, budget, None, ablation=self.ablation, gcn_mode=None)
                REPAIR_OPS[repair](inst, trial, [task], engine, self.m_max)
                sched = compute_schedule(inst, trial, fac, self.cfg)
                before = self.verification_hits
                result = self._verify_deployment(inst, trial, fac, sched)
                valid = (sched.feasible and math.isfinite(result.r_max)
                         and check_resource_feasibility(inst, trial)
                         and check_protection_policy(inst, trial, self.ablation, self.m_max))
                value = max(0., result.r_max - result.r_eff) if valid else math.inf
                values.append(value)
                self.counts["invalid"] += int(not valid)
                if self.offline:
                    record = describe(inst, trial, fac, self.cfg, sched, result)
                    changed = set(record["key"]) - set(initial["key"])
                    record.update(task=task, valid=valid, hit=self.verification_hits > before,
                                  changed=len(changed), gain=initial["v"] - value if valid else None,
                                  reinsert=trial.placement.get(task))
                    branches.append(record)
        finally:
            self._verification_cache = prior
            self.counts["extra_hits"] += self.verification_hits - hits
            self.counts["extra_misses"] += self.verification_misses - misses
            self.verification_hits, self.verification_misses = hits, misses
        j = winner(values)
        self.counts["events"] += 1
        self.counts["queries"] += len(top)
        self.counts["changed_first"] += int(j > 0)
        self.counts["changed_set"] += int(j >= q)
        self.counts["single" if q == 1 else "multi"] += 1
        self.counts["changed_single" if q == 1 else "changed_multi"] += int(j >= q)
        if self.offline:
            self.states.append(dict(step=step, repair=repair, node=node, q=q, winner=j,
                                    initial=initial, branches=branches))
        self.branch_seconds += time.perf_counter() - t0
        return j


def measure(entry, rep, method):
    path = PROTOCOL3.parent / entry["path"]
    if file_hash(path) != entry["sha256"] or not entry["iid"].startswith("train_"):
        raise ValueError("Training entry changed")
    cfg = load_config(CFG)
    cfg["alns"].update(verification_cache=True, worst_node_removal=method != "plain")
    inst = load_instance(path, cfg)
    fac = get_factory(inst, cfg)
    probe = method in ("pilot", "oracle")
    solver = Probe(cfg, rep, method == "pilot") if probe else ALNS(cfg, rep)
    if solver.max_iter != 1000 or inst.iid != entry["iid"]:
        raise ValueError("Unexpected configuration")
    start = time.perf_counter()
    sol = solver.schedule(inst)
    assert solver._verification_cache is None
    row = metrics.evaluate(inst, sol, cfg, "ALNS", fac, solver, rep)
    elapsed = time.perf_counter() - start
    counts = solver.counts if probe else Counter()
    assert counts["extra_hits"] + counts["extra_misses"] == counts["queries"]
    return dict(iid=inst.iid, rep=rep, method=method, feasible=row["feasible"], cost=row["cost_total"],
                rmax=row["r_max"], seconds=elapsed, extra_s=solver.branch_seconds if probe else 0.,
                hits=solver.verification_hits, misses=solver.verification_misses, final_s=row["verify_time"],
                deployment=deployment_key(sol), counts=counts, states=solver.states if probe else [])


def work(task):
    stage, entry, rep, offset = task
    path = UP / stage / "runs" / f"{entry['iid']}_{rep}.json"
    methods = ("pilot",) if stage == "pilot" else METHODS[offset:] + METHODS[:offset]
    if not path.exists():
        runs = [measure(entry, rep, m) for m in methods]
        write_manifest(dict(entry=entry, runs=runs), path)
    payload = load_json(path)
    if (payload["entry"] != entry or tuple(r["method"] for r in payload["runs"]) != methods
            or any(r["rep"] != rep or r["iid"] != entry["iid"] for r in payload["runs"])):
        raise ValueError("Resume mismatch")
    return path.name, file_hash(path)


def main(stage):
    rows = training()
    selected = PILOT if stage == "pilot" else DEV
    entries = [r for r in rows if r["hour"] == selected[r["load"]]]
    version = code_version()
    if version["sha256"] != SOURCE or len(entries) != 135:
        raise ValueError("Changed v4 inputs")
    folder = UP / stage
    (folder / "runs").mkdir(exist_ok=True, parents=True)
    (folder / "runs" / ".gitignore").write_text("*\n")
    spec = dict(stage=stage, script=file_hash(__file__), source=SOURCE, train=content_hash(rows),
                hours=selected, inputs=content_hash(entries), config=file_hash(CFG), workers=WORKERS,
                plan=file_hash(OUT / "PLAN_ZH.md"), reps=1 if stage == "pilot" else 5)
    if stage == "online":
        check = load_json(UP / "pilot" / "complete.json")
        if len(check["files"]) != 135 or check["spec"]["script"] != spec["script"]:
            raise ValueError("Missing pilot")
    manifest = folder / "manifest.json"
    if manifest.exists():
        if load_json(manifest)["spec"] != spec:
            raise ValueError("Provenance mismatch")
    else:
        write_manifest(dict(spec=spec, git=version["git_commit"], start=time.time()), manifest)
    tasks = [(stage, r, rep, (i + rep) % 3) for i, r in enumerate(entries) for rep in range(spec["reps"])]
    t0 = time.perf_counter()
    files = dict(run_tasks(tasks, work))
    if len(files) != len(tasks):
        raise ValueError("Missing pairs")
    seconds = time.perf_counter() - t0
    write_manifest(dict(spec=spec, files=dict(sorted(files.items())), seconds=seconds), folder / "complete.json")
    print(stage, len(files), seconds, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "online"])
    main(parser.parse_args().stage)
