"""Worst-node destroy ranking. No changes to the acceptance verifier."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

from ...core.dag import schedule_order
from ...core.fault_set import Fault
from ...core.recovery import _choose_recovery_node, _fault_time
from ...core.schedule_eval import exec_time

EPS = 1e-9


@dataclass(frozen=True)
class NodeCandidate:
    task: int
    global_drop: float
    node_drop: float
    downstream: int  # -1: off the binding path, 0: final task

    def rank(self):
        return (-self.global_drop, self.downstream < 0, -self.node_drop,
                -self.downstream, self.task)


def worst_node(sol, result):
    """All nodes have the same budget. Break ties by ascending node id."""
    hosts = sorted({k for repl in sol.placement.values() for k in repl})
    if not hosts:
        return None
    def value(k):
        return result.per_fault[Fault("node", k=k).label()]
    k = max(hosts, key=value)
    return k if value(k) > max(0., result.r_eff) + EPS else None


def _replay(instance, sol, base, node, factory, cfg, ablation, spared=None):
    """Single-node diagnostic, optionally letting one host replica survive.

    The failed node remains barred from recovery placement. Binding edges
    include both data arrivals and same-node serialization, including
    serialization by a non-effective backup. Never used to certify feasibility.
    """
    if cfg.get("recovery.model") == "f4":
        raise ValueError("The legacy worst_node diagnostic does not support F4 recovery rules")
    wf = instance.workflow
    nodes = instance.continuum.nodes
    rc = cfg["recovery"]
    event = _fault_time(Fault("node", k=node), base, instance, factory)
    switch = event + rc["delta_detect"] + rc["delta_switch"] + rc["delta_sync"]
    replan = event + rc["delta_detect"] + rc["delta_replan"]
    cpu, mem = Counter(), Counter()
    for i, replicas in sol.placement.items():
        for k in replicas:
            cpu[k] += wf.tasks[i].resource
            mem[k] += wf.tasks[i].mem
    ends, hosts = {}, {}
    # Each finish carries distances from downstream-binding failed-host tasks.
    free = {k: (0., {}) for k in nodes}
    paths = {}

    def merge(events):
        latest = max(end for end, _ in events)
        result = {}
        if spared is None:
            for end, path in events:
                if end >= latest - EPS:
                    for task, depth in path.items():
                        result[task] = max(result.get(task, -1), depth)
        return latest, result

    def ready(i, k, floor):
        events = [free[k], (floor, {})]
        for p in wf.predecessors(i):
            d = wf.data.get((p, i), 0.)
            events.append((ends[p] + factory.comm_delay(hosts[p], k, d), paths[p]))
        return merge(events)

    for i in schedule_order(wf, cfg):
        repl = sol.replicas(i)
        active = sol.is_active(i)
        survivors = {}
        affected = False
        for k in repl:
            start, path = ready(i, k, 0.)
            end = start + exec_time(instance, i, k)
            if k == node and i != spared and end > event + EPS:
                affected = True
                continue
            survivors[k] = (end, path)
        if not survivors:
            domains = {nodes[k].fault_domain for k in repl}
            allowed = None if ablation.get("dynamic_resched", True) else domains
            k = _choose_recovery_node(instance, sol, i, {node}, domains if active else set(),
                                      cpu, mem, ends, hosts, factory, cfg, allowed_domains=allowed)
            if k is None:
                return math.inf, {}
            start, path = ready(i, k, replan)
            end = start + nodes[k].queue_wait + exec_time(instance, i, k)
            survivors[k] = (end, path)
            cpu[k] += wf.tasks[i].resource
            mem[k] += wf.tasks[i].mem
        elif affected and active:
            for k, (end, path) in survivors.items():
                survivors[k] = max(switch, end), ({} if switch > end + EPS else path)
        for k, (end, path) in survivors.items():
            propagated = {tid: depth + 1 for tid, depth in path.items()}
            if affected and spared is None:
                propagated[i] = 0
            free[k] = end, propagated
        k = min(survivors, key=lambda host: survivors[host][0])
        hosts[i] = k
        ends[i], paths[i] = free[k]
    return merge([(end, paths[i]) for i, end in ends.items()])


def _drop(old, new):
    return 0. if old == new else old - new


def rank_candidates(instance, sol, base, result, node, factory, cfg, ablation):
    """Estimate a replica's marginal effect on the worst global and node delay."""
    label = Fault("node", k=node).label()
    node_delay = result.per_fault[label]
    other = max((v for key, v in result.per_fault.items() if key != label), default=0.)
    finish, distances = _replay(instance, sol, base, node, factory, cfg, ablation)
    expected = result.per_fault_cmax[label]
    if finish != expected and not abs(finish - expected) <= EPS:
        raise ValueError("Worst-node replay disagrees with exact verifier")
    candidates = []
    for i, replicas in sol.placement.items():
        if node not in replicas:
            continue
        end, _ = _replay(instance, sol, base, node, factory, cfg, ablation, spared=i)
        delay = max(0., end - base.cmax)
        candidates.append(NodeCandidate(i, _drop(result.r_max, max(other, delay)),
                                        _drop(node_delay, delay), distances.get(i, -1)))
    return sorted(candidates, key=NodeCandidate.rank)
