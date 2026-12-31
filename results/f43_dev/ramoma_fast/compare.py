"""Task V §1.1. Compare the two real RAMOMAF2 objective paths on fixed deployments."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
import random
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from dev import ROOT, cases, config, save
from accept import random_solution
from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.core.model import Solution
from gcnalns.core.recovery_ct import valid_structure
from gcnalns.core.recovery_f4 import F4Result, fault_peaks
from gcnalns.core.resources_f4 import fits_f4
from gcnalns.core.schedule_eval import check_resource_feasibility
from gcnalns.data.instance_builder import load_instance
from gcnalns.reproductions import ra_moma_f2 as ra
from gcnalns.utils.provenance import content_hash


def inputs():
    # Use high-load training snapshots so every family admits a real overload
    # without changing a single capacity, task demand or SLA.
    chosen = {}
    for iid, case in sorted(cases().items()):
        if case["sla"] != "tight" or "_high_" not in iid:
            continue
        if case["group"] == "small" and "_draw1_" not in iid:
            continue
        chosen.setdefault((case["group"], case["workflow"]), case)
    assert set(chosen) == {(size, family) for size in ("small", "medium60")
                           for family in ("CyberShake", "Epigenomics", "LIGO", "Montage", "SIPHT")}
    return list(chosen.values())


def overloaded(inst, seed, copies):
    """Co-locate all primaries. Give a varying subset an isolated backup."""
    rng = random.Random(seed)
    tasks, nodes = list(inst.workflow.tasks), inst.continuum.nodes
    host = rng.choice([k for k in nodes if not fits_f4(inst, k, tasks)])
    others = [k for k in nodes if nodes[k].fault_domain != nodes[host].fault_domain]
    active = set(rng.sample(tasks, copies))
    sol = Solution()
    for i in tasks:
        sol.placement[i] = [host, rng.choice(others)] if i in active else [host]
        sol.mode[i] = i in active
    assert not check_resource_feasibility(inst, sol)
    return sol


class Probe(ra.RAMOMAF2):
    """Let the production driver set up decoding, timing and independent caches."""

    def measure(self, inst, fixtures):
        self.fixtures, self.rows = fixtures, []
        self.generations = 0  # evaluate a fixed initial population, no search
        with patch.object(ra, "fault_peaks", self.observe_peak):
            self.schedule(inst)
        assert self.evaluations == len(self.rows) == len(fixtures)
        assert self.verifier.verification_hits == 2
        assert self.verifier.verification_misses == len(fixtures) - 2
        assert self.rows[-2:] == self.rows[:2]
        return self.rows[:-2]

    def _init_population(self, n):
        return [self._genes(sol) for _, _, sol in self.fixtures]

    def observe_peak(self, ctx, fault):
        label = fault.label()
        assert label not in self.peaks
        self.peaks[label] = fault_peaks(ctx, fault)
        return self.peaks[label]

    def _verify_candidate(self, sol, sched):
        self.report = super()._verify_candidate(sol, sched)
        return self.report

    def _objectives(self, sol):
        kind, seed, original = self.fixtures[len(self.rows)]
        assert sol.placement == original.placement and sol.mode == original.mode
        assert valid_structure(self.instance, sol, self.cfg)
        self.peaks, self.report = {}, None
        ev = super()._objectives(sol)
        (nominal, price, delay), feasible, violation, cost = ev
        r = self.report
        assert delay == r.r_max and price == cost and feasible == r.feasible
        invalid = not check_resource_feasibility(self.instance, sol)
        assert invalid == (kind == "overload")
        if invalid:
            assert r.c_worst == r.r_max == math.inf and not feasible
            assert 0. < violation < math.inf
        repeat = len(self.rows) >= len(self.fixtures) - 2
        if self.fast:
            assert not isinstance(r, F4Result)
            assert bool(self.peaks) == (not invalid and not repeat)
        else:
            assert isinstance(r, F4Result) and not r.screened
            assert r.n_faults == len(r.per_fault) == len(r.per_fault_cmax)
            if not repeat:
                self.peaks = {key: (r.per_fault_cmax[key], v) for key, v in r.per_fault.items()}
        # The last two evaluations must hit cache, without repeating fault work.
        if repeat:
            assert not self.peaks
            cold = self.rows[len(self.rows) - (len(self.fixtures) - 2)]
            objects, digest = cold["faults"], cold["peaks_sha256"]
        else:
            objects, digest = len(self.peaks), content_hash(self.peaks)
            assert bool(objects) != invalid
        row = dict(source=kind, seed=seed, external_retry=self.cfg.get("f4.external_retry"),
                   placement_sha256=content_hash(sol.placement), backups=sum(sol.mode.values()),
                   invalid_capacity=invalid, feasible=feasible, c_base=nominal, cost=cost,
                   c_worst=r.c_worst, r_max=delay, r_eff=r.r_eff, recovery_cost=r.recovery_cost,
                   violation=violation, faults=objects, peaks_sha256=digest)
        assert not any(isinstance(v, float) and math.isnan(v) for v in row.values())
        self.rows.append(row)
        return ev


def compare(job):
    case, block, seed = job
    cfg = config("file")
    inst = load_instance(case["path"], cfg)
    assert inst.iid == case["iid"] and inst.meta["role"] == "train"
    fixtures = [("random", s, random_solution(inst, cfg, random.Random(s)))
                for s in range(seed, seed + 10)]
    fixtures.append(("overload", seed + 10, overloaded(inst, seed + 10, block + 1)))
    if block == 0:
        fixtures.extend((name, None, ba_heft(inst, cfg, backup=backup))
                        for name, backup in (("HEFT", False), ("BA-HEFT", True)))
    fixtures.extend(fixtures[:2])
    out = []
    for policy in ("request", "file"):
        # Both policies use the same input data, schedule and limits.
        slow, fast = [Probe(config(policy), fast=flag, pop_size=len(fixtures)).measure(inst, fixtures)
                      for flag in (False, True)]
        for expected, actual in zip(slow, fast, strict=True):
            # JSON preserves round-trip floats and distinguishes signed zero.
            if expected != actual or content_hash(expected) != content_hash(actual):
                raise AssertionError((inst.iid, expected, actual))
        out.extend(slow)
    return inst.iid, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20, choices=range(1, 30))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O")
    selected = inputs()
    jobs = [(case, block, 450000 + 1000 * index + 20 * block)
            for block in range(10) for index, case in enumerate(selected)]
    results = {c["iid"]: [] for c in selected}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, (iid, rows) in enumerate(pool.map(compare, jobs), 1):
            results[iid].extend(rows)
            if n % 10 == 0:
                print(f"{n}/{len(jobs)} batches matched", flush=True)
    summary = {}
    for case in selected:
        iid = case["iid"]
        summary[iid] = dict(input_sha256=case["sha"], group=case["group"], family=case["workflow"])
        for policy in ("request", "file"):
            rows = [r for r in results[iid] if r["external_retry"] == policy]
            assert Counter(r["source"] for r in rows) == {
                "random": 100, "overload": 10, "HEFT": 1, "BA-HEFT": 1}
            assert len({r["placement_sha256"] for r in rows}) == len(rows)
            summary[iid][policy] = dict(exact=len(rows), feasible=sum(r["feasible"] for r in rows),
                                        capacity_invalid=sum(r["invalid_capacity"] for r in rows),
                                        faults=sum(r["faults"] for r in rows), cache_hits_per_path=20)
    files = [Path(__file__), HERE.parent / "accept.py", HERE.parent / "dev.py", Path(ra.__file__)]
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(
        p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}
    save(HERE / "compare.json", dict(code_sha256_lf=hashes, summary=summary, matched=results))
    print("Matched", sum(map(len, results.values())), "deployment/policy pairs", flush=True)


if __name__ == "__main__":
    main()
