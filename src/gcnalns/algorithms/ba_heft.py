"""Backup-aware HEFT: Algorithm 1 of Qin et al., IEEE TPDS 34(4):1343-1361, 2023.

Tasks are taken in the evaluator's rank order. The primary copy goes to the node with the
earliest finish time, then the backup goes to the node with the earliest finish time among
nodes in another fault domain. ``cheap`` gives the minimum-cost seeds s3/s4 of the paper.
Adaptation: a fixed node set with capacities replaces the elastic pool of rented VMs. A backup
is skipped when the cores it takes would be needed for the primaries of the remaining tasks.
With separate utilization the guard also checks memory and indivisible task slots.
F4 instead reserves a complete primary placement and releases each reservation
as the task is placed, accounting for resident memory and serial execution.
"""
from __future__ import annotations

from math import floor

from ..core.dag import schedule_order
from ..core.model import Solution
from ..core.schedule_eval import exec_time, require_utilization
from ..data.capacity import separate_utilization
from ..data.links import get_factory
from .base import topo_node_order
from .placement import PlacementLoad, candidate_f4


def _ba_f4(instance, cfg, backup, cheap):
    nodes = instance.continuum.nodes
    load = PlacementLoad(instance)
    if backup:
        primary = _ba_f4(instance, cfg, False, cheap)
        load.reserve(primary)
    sol = Solution()
    free, commits = dict.fromkeys(nodes, 0.0), {}
    for i in schedule_order(instance.workflow, cfg):
        if backup:
            load.remove(i, primary.placement[i][0])
        commits[i] = {}
        domains = set()
        for _ in range(1 + bool(backup)):
            best = None
            for k, n in nodes.items():
                if n.fault_domain in domains or not load.fits(i, k):
                    continue
                c = candidate_f4(instance, cfg, i, k, commits)
                end = c.finish(free[k])
                key = (c.price, end) if cheap else (end,)
                if best is None or key < best[0]:
                    best = key, k, end
            if best is None:
                break
            _, k, end = best
            load.add(i, k)
            domains.add(nodes[k].fault_domain)
            commits[i][k] = free[k] = end
        if not commits[i]:
            raise RuntimeError(f"no capacity for task {i}")
        sol.placement[i] = list(commits[i])
        sol.mode[i] = len(commits[i]) > 1
    sol.order = topo_node_order(instance, sol, cfg)
    return sol


def ba_heft(instance, cfg, *, backup=True, cheap=False) -> Solution:
    wf, nodes, fac = instance.workflow, instance.continuum.nodes, get_factory(instance, cfg)
    require_utilization(instance, cfg)
    if cfg.get("recovery.model") == "f4":
        return _ba_f4(instance, cfg, backup, cheap)
    free = {k: 0.0 for k in nodes}
    cpu, mem = dict(free), dict(free)
    finish, sol = {}, Solution()
    spare = sum(n.res_cpu for n in nodes.values())-sum(t.resource for t in wf.tasks.values())
    separate = separate_utilization(cfg)
    spare_mem = slots = float("inf")
    if separate and backup:
        spare_mem = sum(n.res_mem for n in nodes.values())-sum(t.mem for t in wf.tasks.values())
        demands = {(t.resource, t.mem) for t in wf.tasks.values()}
        if len(demands) == 1:
            cores, memory = next(iter(demands))
            if cores > 0 and memory > 0:
                slots = sum(min(floor((n.res_cpu+1e-9)/cores), floor((n.res_mem+1e-9)/memory))
                            for n in nodes.values()) - len(wf.tasks)
    for t in schedule_order(wf, cfg):
        task, placed, done = wf.tasks[t], [], {}
        parents = [(p, wf.data.get((p, t), 0.0)) for p in wf.predecessors(t)]
        for copy in range(1+bool(backup)):
            if copy and (spare < task.resource-1e-9 or spare_mem < task.mem-1e-9 or slots < 1):
                break
            used = {nodes[k].fault_domain for k in placed}
            best = None
            for k, node in nodes.items():
                if (node.fault_domain in used or cpu[k]+task.resource > node.res_cpu+1e-9
                        or mem[k]+task.mem > node.res_mem+1e-9):
                    continue
                ready = max((min(f+fac.comm_delay(q, k, d) for q, f in finish[p].items())
                             for p, d in parents), default=0.0)
                run = exec_time(instance, t, k)
                end = max(ready, free[k])+run
                key = (node.cost_coef*run, end) if cheap else (end,)
                if best is None or key < best[0]:
                    best = key, k, end
            if best is None:
                break
            _, k, end = best
            placed.append(k)
            done[k] = free[k] = end
            cpu[k] += task.resource
            mem[k] += task.mem
            spare -= task.resource if copy else 0.0
            if copy and separate:
                spare_mem -= task.mem
                slots -= 1
        if not placed:
            if separate and backup:
                # Heterogeneous demands can fragment a pool despite both sums.
                # Retry once without optional copies, still subject to verification.
                fallback = ba_heft(instance, cfg, backup=False, cheap=cheap)
                fallback.meta["ba_primary_only_retry"] = True
                return fallback
            raise RuntimeError(f"no capacity for task {t}")
        finish[t] = done
        sol.placement[t], sol.mode[t] = placed, len(placed) > 1
    sol.order = topo_node_order(instance, sol, cfg)
    return sol
