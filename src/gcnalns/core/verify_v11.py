"""Exact recovery acceleration. The indexed view is local to verification."""

from dataclasses import replace
from functools import lru_cache
from heapq import heappop, heappush

from .model import Workflow
from .schedule_eval import exec_time


@lru_cache(maxsize=16)
def adjacency(edges):
    # Snapshot the edge sequence, including duplicates. Tasks/ranks and
    # schedule order are never cached across calls.
    pred, succ = {}, {}
    for i, j in edges:
        pred.setdefault(j, []).append(i)
        succ.setdefault(i, []).append(j)
    return pred, succ


class IndexedWorkflow(Workflow):
    def predecessors(self, tid):
        return self.pred.get(tid, []).copy()

    def successors(self, tid):
        return self.succ.get(tid, []).copy()


class Rejected:
    """Negative certificate only. No fabricated makespan, price or fault map."""

    feasible = False
    feasibility_only = True


def scenario_key(solution, fault):
    if fault.kind == "node":
        return ("node", fault.k)
    a = solution.placement[fault.i].index(fault.k)
    if fault.kind == "task":
        return ("task", fault.i, a)
    b = solution.placement[fault.j].index(fault.l)
    return ("link", fault.i, fault.j, a, b)


def priority(solution, faults, pool):
    """Yield indices, so repeated edges and the original reduction order survive."""
    used = set()
    if pool:
        positions = {scenario_key(solution, f): i for i, f in enumerate(faults)}
        for key in pool:
            if key in positions:
                i = positions[key]
                used.add(i)
                yield i
                if len(used) == 10:
                    break
    for kind in ("node", "task", "link"):
        for i, f in enumerate(faults):
            if f.kind == kind and i not in used:
                yield i


def indexed(instance):
    wf = instance.workflow
    view = IndexedWorkflow(wf.name, wf.tasks, wf.edges, wf.data)
    view.pred, view.succ = adjacency(tuple((i, j) for i, j in wf.edges))
    return replace(instance, workflow=view)


# Derived from results/scale_diag_dev/links_offline.py. The healthy timeline
# uses the effective sender, not the earliest arrival over all senders used
# by compute_schedule. Both queue edges and data edges can carry changes.
class LinkReplay:
    """One reference pass per deployment, using simulate_fault's sender semantics."""

    def __init__(self, inst, sol, base, fac, cfg, order):
        wf = inst.workflow
        self.base = base
        self.sol = sol
        self.fac = fac
        self.rc = cfg["recovery"]
        self.nodes = sol.placement
        self.order = order
        self.rank = {i: n for n, i in enumerate(self.order)}
        self.pred = {i: wf.predecessors(i) for i in order}
        self.succ = {i: wf.successors(i) for i in order}
        self.prev = {}
        self.next = {}
        self.duration = {}
        self.finish = {}
        self.effective = {}
        self.data = wf.data
        tail = {}
        for i in self.order:
            for k in self.nodes[i]:
                prev = tail.get(k)
                self.prev[i, k] = prev
                tail[k] = i
                if prev is not None:
                    self.next[prev, k] = i
                self.duration[i, k] = exec_time(inst, i, k)
                self.finish[i, k] = self.end(i, k, {}, {}, None, None)
            self.effective[i] = self.winner(i, self.finish)
        self.latest = sorted(
            self.order, key=lambda t: self.effective[t][0], reverse=True
        )

    def winner(self, i, fin):
        k = min(self.nodes[i], key=lambda k: fin[i, k])
        return fin[i, k], k

    def end(self, i, k, fin, eff, fault, t):
        prev = self.prev[i, k]
        key = (prev, k)
        start = fin.get(key, self.finish.get(key, 0.0))
        for p in self.pred[i]:
            fp, kp = eff.get(p, self.effective[p])
            d = self.data.get((p, i), 0.0)
            arrival = fp + self.fac.comm_delay(kp, k, d)
            if fault == (p, i):
                arrival = (
                    max(fp, t)
                    + self.rc["delta_link_rec"]
                    + self.fac.comm_delay(kp, k, d)
                )
            start = max(start, arrival)
        finish = start + self.duration[i, k]
        if fault is not None and fault[1] == i and self.sol.is_active(i):
            finish = max(
                finish,
                t
                + self.rc["delta_detect"]
                + self.rc["delta_switch"]
                + self.rc["delta_sync"],
            )
        return finish

    def propagate(self, i, j, k, l):
        """Recompute only reached DAG/queue successors, once in rank order."""
        t = self.base.finish[i, k] + self.fac.comm_delay(
            k, l, self.data.get((i, j), 0.0)
        )
        fin, eff = {}, {}
        seen = {j}
        todo = [self.rank[j]]

        def enqueue(task):
            if task not in seen:
                seen.add(task)
                heappush(todo, self.rank[task])

        while todo:
            u = self.order[heappop(todo)]
            for a in self.nodes[u]:
                f = self.end(u, a, fin, eff, (i, j), t)
                fin[u, a] = f
                if f != self.finish[u, a] and (u, a) in self.next:
                    enqueue(self.next[u, a])
            eff[u] = self.winner(u, fin)
            if eff[u] != self.effective[u]:
                for v in self.succ[u]:
                    enqueue(v)
        other = next((self.effective[u][0] for u in self.latest if u not in seen), 0.0)
        cmax = max(other, max(f for f, _ in eff.values()))
        return cmax
