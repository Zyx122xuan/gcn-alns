"""T0: independent constraints/queue oracle for Claude's fault replay.

Run from the repo root with python -B results/v3_t0/reference_audit.py.
Only constructed inputs are used. Neither a panel nor a scheduler is loaded.
The oracle shares plain inputs and link delays with the implementation. It
derives the nominal timeline, selected data sources, recovery placement, and
machine queues before solving timing constraints by dependency propagation.
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import t0_env  # noqa: F401  - isolated Task T overlay
from gcnalns.config import Config, load_config
from gcnalns.core import recovery_ct as ct
from gcnalns.core.fault_set import Fault
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import LinkFactory

CFG = ct.with_critical_times(load_config("config/frozen/rc_alns_v12_r3.yaml"))
EPS = 1e-9
SEED = 29062026
INF = float("inf")


def fixture(name, lengths, hosts, speed, edges=None, cap=None, wait=None, fee=None,
            memory=None, demand=None, hazard=None):
    # Integer IDs in descending priority, each edge i -> j has i < j.
    n, m = len(lengths), len(speed)
    tasks = {i: Task(i, lengths[i], mem=(demand or [1]*n)[i], criticality=(i+1)/(n+1),
                     ranku=n-i) for i in range(n)}
    edges = edges or {}
    assert all(i < j for i, j in edges)
    nodes = {k: Node(k, speed[k], (cap or [100]*m)[k], (memory or [100]*m)[k],
                     0.0, 0.0, (hazard or [0.]*m)[k], (fee or [1]*m)[k],
                     "cloud", f"domain{k}", (wait or [0]*m)[k]) for k in range(m)}
    wf = Workflow(name, tasks, list(edges), edges)
    inst = Instance(name, wf, Continuum(nodes, {}), 1000., 1000.)
    sol = Solution(dict(enumerate(hosts)), {i: len(v) > 1 for i, v in enumerate(hosts)})
    return inst, sol, LinkFactory(nodes, CFG)


class Oracle:
    """One independently derived placement and one queue-constraint solver.

    Assumptions: a completed output remains readable. A copy fault does not
    destroy its machine (a new reservation is required even on that machine).
    Time t is the left limit with Task T's 1e-9 equality convention.
    """

    def __init__(self, inst, sol, links, cfg=CFG):
        self.tasks = inst.workflow.tasks
        self.nodes = inst.continuum.nodes
        self.ids = list(range(len(self.tasks)))
        self.copies = sol.placement
        self.delay = links.comm_delay
        self.w = cfg["rec_cost"]
        self.rc = cfg["recovery"]
        self.inputs = {i: {p: d for (p, j), d in inst.workflow.data.items() if j == i}
                       for i in self.ids}
        self.jobs = [(i, k) for i in self.ids for k in self.copies[i]]
        self.run = {(i, k): self.tasks[i].workload/n.compute
                    for k, n in self.nodes.items() for i in self.ids}
        self.left = {k: [node.res_cpu, node.res_mem] for k, node in self.nodes.items()}
        for i, k in self.jobs:
            self.left[k][0] -= self.tasks[i].resource
            self.left[k][1] -= self.tasks[i].mem
        assert all(x >= -EPS for v in self.left.values() for x in v)
        nominal = {k: [j for j in self.jobs if j[1] == k] for k in self.nodes}
        self.start, self.finish = self.propagate(nominal, self.copies, 0., {}, {}, set(), None, {})
        self.winner = {i: min(self.copies[i], key=lambda k: self.finish[i, k]) for i in self.ids}
        self.src = {(p, i, k): min(self.copies[p],
                                    key=lambda q: self.finish[p, q]+self.delay(q, k, d))
                    for i, k in self.jobs for p, d in self.inputs[i].items()}

    def propagate(self, queues, hosts, t, fixed, moved, removed, link, last):
        """Order by unresolved queue/data dependencies, not one pass in task order."""
        prev = {cur: pre for q in queues.values() for pre, cur in zip(q, q[1:])}
        starts, finishes = {}, dict(fixed)
        waiting = {job for q in queues.values() for job in q}
        switch = t + self.rc["delta_detect"] + self.rc["delta_switch"] + self.rc["delta_sync"]
        while waiting:
            ready = [(i, k) for i, k in sorted(waiting)
                     if ((i, k) not in prev or prev[i, k] in finishes)
                     and all((p, a) in finishes for p in self.inputs[i] for a in hosts[p])]
            if not ready:
                raise AssertionError("Cyclic resource or input dependency")
            for i, k in ready:
                release = finishes[prev[i, k]] if (i, k) in prev else last.get(k, 0.)
                queue_time = 0.
                if i in moved:
                    release = max(release, t + self.rc["delta_detect"] + self.rc["delta_replan"])
                    queue_time = self.nodes[k].queue_wait
                for p, d in self.inputs[i].items():
                    key = p, i, k
                    if link == key:
                        arrival = t + self.rc["delta_link_rec"] + self.delay(self.src[key], k, d)
                    else:
                        switched = (removed and i not in moved and p not in moved
                                    and (p, self.src[key]) in removed)
                        arrival = min(max(finishes[p, a], switch if switched else 0.)
                                      + self.delay(a, k, d) for a in hosts[p])
                    release = max(release, arrival)
                starts[i, k] = release + queue_time
                finishes[i, k] = starts[i, k] + self.run[i, k]
                waiting.remove((i, k))
        return starts, finishes

    def rec_score(self, i, k, hosts):
        w, n, length = self.w, self.nodes[k], self.run[i, k]
        communication = sum(min(self.delay(a, k, d) for a in hosts[p])
                            for p, d in self.inputs[i].items())
        risk = self.tasks[i].criticality * (1.-math.exp(-length*n.failure_rate))
        return (w["theta1"]*n.queue_wait + w["theta3"]*length +
                w["theta5"]*n.cost_coef*length + w["theta4"]*risk
                + w["theta2"]*communication)

    def solve(self, t, *, node=None, copy=None, link=None):
        removed = {a for a in self.jobs if a == copy or
                   (a[1] == node and self.finish[a] >= t-EPS)}
        fixed = {a: self.finish[a] for a in self.jobs if a not in removed
                 and self.start[a] < t-EPS and (not link or a != link[1:])}
        # Lock started work; first determine where every surviving task will run.
        hosts = {i: [k for k in self.copies[i] if (i, k) not in removed] for i in self.ids}
        left = {k: list(v) for k, v in self.left.items()}
        moved = {}
        for i in self.ids:
            if hosts[i]:
                continue
            task = self.tasks[i]
            feasible = [k for k in self.nodes if k != node and left[k][0]+EPS >= task.resource
                        and left[k][1]+EPS >= task.mem]
            if not feasible:
                return INF, {}, moved, removed, fixed
            k = min(feasible, key=lambda h: self.rec_score(i, h, hosts))
            moved[i] = k
            left[k][0] -= task.resource
            left[k][1] -= task.mem
            hosts[i] = [k]
        queues = {k: [(i, k) for i in self.ids if k in hosts[i] and (i, k) not in fixed]
                  for k in self.nodes}
        last = {k: max([t if copy and copy[1] == k else 0.]
                       + [end for (_, a), end in fixed.items() if a == k]) for k in queues}
        _, finishes = self.propagate(queues, hosts, t, fixed, moved, removed, link, last)
        ends = {i: min(finishes[i, k] for k in hosts[i]) for i in self.ids}
        for i, k in removed:
            if i not in moved and self.winner[i] == k:
                ends[i] = max(ends[i], t + sum(self.rc[a] for a in
                              ("delta_detect", "delta_switch", "delta_sync")))
        return max(ends.values()), finishes, moved, removed, fixed


def observe(c, t, kw):
    """Capture internal end events without modifying the package."""
    state = {}

    def event(frame, typ, result):
        if frame.f_code is ct.replay.__code__ and typ == "return":
            local = frame.f_locals
            state["ends"] = {(i, k): end for i, row in local["fin"].items() for k, end in row.items()}
            state["moved"] = {i: next(iter(local["fin"][i])) for i in local["recovered"]}
            state["removed"] = local["lost"]

    previous = sys.getprofile()
    try:
        sys.setprofile(event)
        cmax = ct.replay(c, t, **kw)
    finally:
        sys.setprofile(previous)
    return cmax, state


def equal(x, y):
    return x == y or abs(x-y) <= EPS


def map_equal(a, b):
    return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)


def number(n):
    return "infeasible" if n == INF else n


class Audit:
    def __init__(self):
        self.counts = Counter()
        self.mismatches = Counter()
        self.examples = {}
        self.manual = []

    def load(self, built):
        inst, sol, fac = built
        self.oracle = Oracle(*built)
        self.name = inst.iid
        base = compute_schedule(inst, sol, fac, CFG)
        self.ctx = ct.Context(inst, sol, base, fac, CFG)
        self.counts["fixtures"] += 1
        self.counts["nominal_copies"] += len(self.oracle.jobs)
        if not (map_equal(base.start, self.oracle.start) and map_equal(base.finish, self.oracle.finish)
                and self.oracle.winner == base.eff_node
                and all(self.ctx.src[i, k, p] == q for (p, i, k), q in self.oracle.src.items())):
            raise AssertionError(f"nominal mismatch: {self.name}")

    def check(self, t, expected=None, **kw):
        x, end, moved, removed, fixed = self.oracle.solve(t, **kw)
        slow, trace = observe(self.ctx, t, kw)
        # The fast API takes exactly one fault. Only the slow API supports
        # a no-fault call, used here to check the nominal event timeline.
        fast = ct.replay_fast(self.ctx, t, **kw) if kw else None
        self.counts["fast_checks"] += int(bool(kw))
        key = next(iter(kw), "no_fault")
        self.counts["replays"] += 1
        self.counts[key] += 1
        self.counts["lost_copies_checked"] += len(removed)
        self.counts["placements_checked"] += len(moved)
        failed = []
        if expected is not None:
            self.manual.append(dict(name=self.name, fault=kw, time=t, expected=number(expected),
                                    oracle=number(x), replay=number(slow), fast=number(fast)))
            if not equal(x, expected):
                failed.append("hand_calculation")
        if not equal(x, slow):
            failed.append("slow_cmax")
        if fast is not None and not equal(x, fast):
            failed.append("fast_cmax")
        if trace["moved"] != moved:
            failed.append("recovery_host")
        if trace["removed"] != removed:
            failed.append("lost_set")
        if x == INF:
            self.counts["unrecoverable"] += 1
        else:
            self.counts["finish_events_checked"] += len(end)
            self.counts["locked_events_checked"] += len(fixed)
            if not map_equal(trace["ends"], end):
                failed.append("finish_events")
            if any(not equal(trace["ends"].get(k, INF), v) for k, v in fixed.items()):
                failed.append("changed_past")
        if failed:
            self.mismatches.update(failed)
            for category in failed:
                self.examples.setdefault(category, dict(name=self.name, fault=kw, time=t,
                        oracle=number(x), replay=number(slow), fast=number(fast),
                        differing_ends=[(k, end.get(k), trace["ends"].get(k))
                                       for k in sorted(set(end) | set(trace["ends"]))
                                       if not equal(end.get(k, INF), trace["ends"].get(k, INF))][:5]))


def hand_cases(a):
    a.load(fixture("passive", [10], [[0]], [1, 1]))
    a.check(10., 21.5, node=0)
    a.check(10., 21.5, copy=(0, 0))
    a.check(10.+1e-6, 10., node=0)
    a.load(fixture("active", [10], [[0, 1]], [1, 2]))
    a.check(10., 5., node=0)
    a.check(5., 10., node=1)
    a.load(fixture("switch_floor", [10], [[0, 1]], [1, 1]))
    a.check(10., 12., copy=(0, 0))
    a.load(fixture("busy_target", [10, 20], [[0], [1]], [1, 1]))
    a.check(10., 30., node=0)
    a.load(fixture("serial_recoveries", [2, 2], [[0], [0]], [1, 1]))
    a.check(2., 7.5, node=0)
    a.check(4., 7.5, node=0)
    a.load(fixture("second_recovery_no_cpu", [2, 2], [[0], [0]], [1, 1], cap=[2, 1]))
    a.check(2., INF, node=0)
    a.load(fixture("no_memory", [3], [[0]], [1, 1], memory=[2, 1], demand=[2]))
    a.check(3., INF, node=0)
    a.load(fixture("link", [4, 1], [[0], [1]], [1, 1], edges={(0, 1): 6.}))
    d = a.oracle.delay(0, 1, 6.)
    a.check(4.+d, 4.+d+2.+d+1., link=(0, 1, 1))
    a.load(fixture("failure_of_chosen_source", [3, 2], [[0, 1], [2]], [1, 1, 1],
                   edges={(0, 1): 4.}))
    lost = a.oracle.src[0, 1, 2]
    a.check(3., 3.+2.+a.oracle.delay(1-lost, 2, 4.)+2., node=lost)


def random_case(rng, j):
    n, m = rng.randint(3, 8), rng.randint(2, 5)
    hosts = [rng.sample(range(m), 1 + (rng.random() < .45)) for i in range(n)]
    lengths = [rng.randint(1, 20) for i in range(n)]
    speed = [rng.choice([1., 1.5, 2., 3.]) for k in range(m)]
    edges = {(i, h): rng.choice([0., 1., 25., 120.])
             for h in range(1, n) for i in range(h) if rng.random() < .35}
    demand = [rng.randint(1, 4) for i in range(n)]
    cap = [sum(k in row for row in hosts)+rng.randint(0, 3) for k in range(m)]
    mem = [sum(demand[i] for i, row in enumerate(hosts) if k in row)+rng.randint(0, 6)
           for k in range(m)]
    return fixture(f"random_{j}", lengths, hosts, speed, edges, cap,
                   [rng.choice([0., 0.5, 2.]) for k in range(m)],
                   [rng.choice([1., 2., 3.]) for k in range(m)], mem, demand,
                   [rng.choice([0., .001, .01]) for k in range(m)])


def random_grid(a):
    r = a.oracle
    a.check(0.)
    a.check(max(r.finish.values())+1.)
    for key, t in r.finish.items():
        a.check(t, copy=key)
    for k in sorted({k for _, k in r.jobs}):
        ends = [f for (_, host), f in r.finish.items() if host == k]
        events = {s for s in r.start.values() if s <= max(ends)} | set(ends)
        grid = sorted(events)
        points = {t+eps for t in events for eps in (-1e-6, 0., 1e-6) if t+eps >= 0.}
        points.update((s+t)/2 for s, t in zip(grid, grid[1:]))
        for t in sorted(points):
            a.check(t, node=k)
    for key, q in r.src.items():
        p, i, k = key
        if q != k:
            a.check(r.finish[p, q]+r.delay(q, k, r.inputs[i][p]), link=key)


def cache_probe():
    """Changing only a recovery constant must not reuse the prior protocol."""
    results = []
    for param, val, f in (("delta_detect", 5., Fault("node", k=0)),
                          ("delta_link_rec", 40., Fault("link", i=0, j=1, k=0, l=1))):
        inst, sol, fac = fixture("cache", [4, 1], [[0], [1]], [1, 1], edges={(0, 1): 6.})
        altered = Config(deepcopy(CFG.data))
        altered.data["recovery"][param] = val
        base = compute_schedule(inst, sol, fac, CFG)
        a = ct.simulate_fault(inst, sol, base, f, fac, CFG)
        b = ct.simulate_fault(inst, sol, base, f, fac, altered)
        fresh = compute_schedule(inst, sol, fac, altered)
        c = ct.simulate_fault(inst, sol, fresh, f, fac, altered)
        d = ct.simulate(ct.Context(inst, sol, base, fac, altered), f)
        inst.deadline = 12.
        official = {}
        for impl in ("v1", "v1.1"):
            old = Config(dict(CFG.data, verifier_impl=impl, verifier_e1=False))
            new = Config(dict(altered.data, verifier_impl=impl, verifier_e1=False))
            shared = compute_schedule(inst, sol, fac, old)
            r0 = verify(inst, sol, fac, old, shared)
            r1 = verify(inst, sol, fac, new, shared)
            r2 = verify(inst, sol, fac, new, compute_schedule(inst, sol, fac, new))
            official[impl] = {key: dict(worst=result.c_worst, feasible=bool(result.feasible),
                                        fault_end=result.per_fault_cmax[f.label()])
                              for key, result in zip(("first", "reused", "fresh"), (r0, r1, r2))}
        results.append(dict(parameter=param, old=CFG["recovery"][param], new=val,
                            first=a, stale_candidate=b, fresh_schedule=c, fresh_context=d,
                            discrepancy=not equal(b, c), fresh_agree=equal(c, d),
                            deadline=inst.deadline, verify=official))
    return results


def main():
    a = Audit()
    hand_cases(a)
    rng = random.Random(SEED)
    for j in range(100):
        a.load(random_case(rng, j))
        random_grid(a)
    result = dict(seed=SEED, random_dags=100, atol=EPS, counts=a.counts,
                  hand_calculations=a.manual, mismatch_counts=a.mismatches,
                  first_examples=a.examples, config_cache_probes=cache_probe())
    with Path(__file__).with_name("reference.json").open("w", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("Reference checks", a.counts, "discrepancies", a.mismatches)
    print("Recovery parameter cache", result["config_cache_probes"])


if __name__ == "__main__":
    main()
