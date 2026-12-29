"""Read-only T0 link-object audit. Run from the repository root with python -B.

Distinguish the Task T effective-consumer contract from the optional all-replicas
contract. Each transfer key is (producer task, consumer task, source, target).
No optimization, training, archived-result replacement or data generation.
"""
import t0_env  # noqa: F401  use isolated Task T sources

import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from gcnalns.config import load_config
from gcnalns.core import recovery_ct as ct
from gcnalns.core.cost import compute_cost
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import get_factory
from gcnalns.utils.provenance import file_hash
from results.v2_dev import panel_run as pr

CFG = ct.with_critical_times(load_config("config/frozen/rc_alns_v12_r3.yaml"))
PANEL = Path("results/v23_dev/panel.jsonl.gz")
SHA = "488d970327b3570c8a5582c2a6c18f599cc7c90b7e3098d7aaf2fe155bdc7436"
EPS = 1e-9


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def objects(c):
    """Rebuild each earliest delivery independently of Context.src."""
    emitted = [(f.i, f.j, f.k, f.l) for f in build_fault_set(c.inst, c.sol, c.base)
               if f.kind == "link"]
    require(len(set(emitted)) == len(emitted), "duplicate link label")
    effective, expanded, routed = set(), set(), set()
    phantom, relabel = [], []
    for i, j in c.inst.workflow.edges:
        for target in c.sol.placement[j]:
            data = c.inst.workflow.data.get((i, j), 0.0)
            arrivals = [(c.base.finish[i, q] + c.fac.comm_delay(q, target, data), p, q)
                        for p, q in enumerate(c.sol.placement[i])]
            arrival, _, source = min(arrivals)
            require(source == c.src[j, target, i] and arrival <= c.base.start[j, target]+EPS,
                    "source or causality")
            if source != target:
                route = (i, j, source, target)
                expanded.add(route)
                if target == c.base.eff_node[j]:
                    effective.add(route)
    for key in emitted:
        i, j, k, l = key
        q = c.src[j, l, i]
        if l == q:
            phantom.append(key)
        else:
            routed.add((i, j, q, l))
            if k != q:
                relabel.append(key)
    return dict(emitted=sorted(emitted), actual_effective=sorted(effective),
                phantom_local=sorted(phantom), relabeled_nonlocal=sorted(relabel),
                missing_effective=sorted(effective-routed),
                extra_scope=sorted(expanded-effective))


def link_fault(key):
    return Fault("link", i=key[0], j=key[1], k=key[2], l=key[3])


class ExactDelays:
    """Hand cases in seconds. Local access is free in these fixtures only."""
    def __init__(self, delays):
        self.delays = delays

    def comm_delay(self, k, l, size):
        return 0.0 if k == l else float(self.delays[tuple(sorted((k, l)))])


def fixture(work, speed, placements, delays):
    tasks = {i: Task(i, w, ranku=len(work)-i) for i, w in enumerate(work)}
    edges = [(i, i+1) for i in range(len(work)-1)]
    wf = Workflow("link", tasks, edges, {e: 1. for e in edges})
    nodes = {k: Node(k, rate, 100, 100, 0, 0, 0, 1, "cloud", f"d{k}")
             for k, rate in enumerate(speed)}
    inst = Instance("hand", wf, Continuum(nodes, {}), 1000., 1000.)
    sol = Solution(dict(enumerate(placements)), {i: len(v) > 1 for i, v in enumerate(placements)})
    fac = ExactDelays(delays)
    return ct.Context(inst, sol, compute_schedule(inst, sol, fac, CFG), fac, CFG)


def traced(c, key):
    """Observe the slow replay without modifying the submitted simulator."""
    captured = {}

    def trace(frame, event, arg):
        if event == "return" and frame.f_code is ct.replay.__code__:
            captured.update(t=frame.f_locals["t"], fin=frame.f_locals["fin"])
        return trace

    before = sys.gettrace()
    try:
        sys.settrace(trace)
        end = ct.simulate(c, link_fault(key), ct.replay)
    finally:
        sys.settrace(before)
    require(end == ct.simulate(c, link_fault(key)), "fast replay mismatch")
    if captured:
        for (i, k), s in c.base.start.items():
            if s < captured["t"] - EPS:
                require(captured["fin"][i][k] == c.base.finish[i, k], "changed past")
    return dict(key=key, time=captured.get("t"), finish=end,
                copy_end=captured.get("fin"))


def hand():
    # Producer finishes at 10 and 12. Its earliest delivery to node 2 is at 13
    # from node 1, not 18 from node 0. Retry arrives at 13+2+1=16.
    c = fixture([60., 6.], [6., 5., 6.], [[0, 1], [2]], {(0, 2): 8, (1, 2): 1})
    a = objects(c)
    a.update(base=c.base.cmax, replay=traced(c, a["emitted"][0]))
    require(a["relabeled_nonlocal"] == [(0, 1, 0, 2)] and a["actual_effective"] == [(0, 1, 1, 2)]
            and (a["base"], a["replay"]["time"], a["replay"]["finish"]) == (14, 13, 17),
            "remote hand case")
    # Node 1 consumes its local copy at 12, before the remote one arrives at 18.
    c = fixture([60., 5.], [6., 5.], [[0, 1], [1]], {(0, 1): 8})
    b = objects(c)
    b.update(base=c.base.cmax, replay=traced(c, b["emitted"][0]))
    require(b["phantom_local"] == [(0, 1, 0, 1)] and not b["actual_effective"]
            and b["replay"]["time"] is None and b["base"] == b["replay"]["finish"] == 13,
            "phantom hand case")
    # 0 -> 1 on nodes 1 and 2 -> 2 on node 2. The slower consumer
    # supplies the successor locally and blocks its queue when delayed.
    c = fixture([1., 1., 1.], [1., 1., 1.], [[0], [1, 2], [2]],
                {(0, 1): 1, (0, 2): 2, (1, 2): 10})
    d = objects(c)
    d.update(base=c.base.cmax, emitted_runs=[traced(c, key) for key in d["emitted"]],
             expanded_run=traced(c, d["extra_scope"][0]))
    require(d["extra_scope"] == [(0, 1, 0, 2)] and not d["missing_effective"]
            and d["base"] == max(x["finish"] for x in d["emitted_runs"]) == 5
            and d["expanded_run"]["finish"] == 9, "scope hand case")
    return dict(mislabeled=a, phantom=b, optional_nonwinning_consumer=d)


def panel():
    require(file_hash(PANEL) == SHA, "unexpected development archive")
    cases = {r["iid"]: r for r in pr.read_panel()}
    remaining = {(iid, o) for iid in cases for o in (960, 961, 962)}
    counts, jobs, ids, examples = Counter(), Counter(), {}, {}
    phantom_impact = []
    with gzip.open(PANEL, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            job, row = record["job"], record["rows"][-1]
            if job["method"] != "V2.2-floor":
                continue
            iid, offset = job["iid"], job["offset"]
            remaining.remove((iid, offset))
            case = cases[iid]
            require(row["c"] == 2 and row["feasible"] and case["sha"] == job["sha"], iid)
            payload = record["deployments"][row["solution"]]
            sol = Solution(**{field: {int(k): v for k, v in xs.items()} for field, xs in payload.items()})
            require(pr.deployment(sol) == row["solution"], iid)
            inst = load_instance(case["path"], CFG)
            fac = get_factory(inst, CFG)
            base = compute_schedule(inst, sol, fac, CFG)
            require(abs(base.cmax-row["c_base"]) <= EPS, "base mismatch")
            c = ct.Context(inst, sol, base, fac, CFG)
            categories = objects(c)
            categories["wrong_source_union"] = categories["phantom_local"] + categories["relabeled_nonlocal"]
            # The optional scope concerns only extra incoming transfers to other consumers.
            # Check their individual time cost, without treating them as a new solver run.
            limit = min(inst.deadline, base.cmax+inst.recovery_window)
            extended = []
            for key in categories["extra_scope"]:
                e = ct.simulate(c, link_fault(key))
                require(abs(e-ct.simulate(c, link_fault(key), ct.replay)) <= EPS, "extra mismatch")
                extended.append((key, e))
            categories["extra_scope_delayed"] = [key for key, e in extended if e > base.cmax+EPS]
            categories["extra_scope_over_limit"] = [key for key, e in extended if e > limit+EPS]
            for key in categories["phantom_local"]:
                require(ct.simulate(c, link_fault(key)) == base.cmax, "phantom delay")
            if categories["phantom_local"]:
                v = verify(inst, sol, fac, CFG, base)
                drop = len(categories["phantom_local"])
                n = v.n_faults
                require(n > drop and all(v.per_fault[link_fault(x).label()] == 0.
                        for x in categories["phantom_local"]), "unexpected phantom contribution")
                if v.feasible:
                    # Removing zero-delay placeholders changes only the denominator.
                    orig = compute_cost(inst, sol, base, fac, CFG, recovery_cost=v.avg_recovery)
                    corrected = v.avg_recovery * n / (n-drop)
                    updated = compute_cost(inst, sol, base, fac, CFG, recovery_cost=corrected)
                    phantom_impact.append(dict(iid=iid, offset=offset, emitted_count=n,
                                               local_placeholders=drop, avg_before=v.avg_recovery,
                                               avg_without=corrected, total_cost_increase_pct=
                                               (updated.total/orig.total-1)*100.))
            for key in categories["relabeled_nonlocal"]:
                i, j, k, l = key
                actual = i, j, c.src[j, l, i], l
                require(ct.simulate(c, link_fault(key)) == ct.simulate(c, link_fault(actual)),
                        "wrong remote timing")
            for tag, keys in categories.items():
                counts[tag] += len(keys)
                jobs[tag] += bool(keys)
                ids.setdefault(tag, set())
                if keys:
                    ids[tag].add(iid)
                    examples.setdefault(tag, [iid, offset, keys[0]])
    require(not remaining, "missing jobs")
    impact = dict(eligible_critical_times=len(phantom_impact),
                  changed=sum(x["total_cost_increase_pct"] > 0 for x in phantom_impact),
                  largest=max(phantom_impact, key=lambda x:x["total_cost_increase_pct"], default=None))
    return dict(archive_sha256=SHA, method="V2.2-floor", c=2, jobs=720, instances=len(cases),
                eligible_phantom_sensitivity=impact,
                objects=dict(counts), jobs_affected=dict(jobs),
                instances_affected={k: len(v) for k, v in ids.items()}, example=examples)


if __name__ == "__main__":
    require(CFG.get("recovery.model") == "critical_times", "model")
    out = dict(hand=hand(), archived=panel())
    result = json.dumps(out, indent=2, sort_keys=True, allow_nan=False)+"\n"
    Path(__file__).with_name("links.json").write_text(result, encoding="utf8", newline="\n")
    print(result)
