"""Backup-aware HEFT: Algorithm 1 of Qin et al., IEEE TPDS 34(4):1343-1361, 2023.

Tasks are taken in the evaluator's rank order. The primary copy goes to the node with the
earliest finish time, then the backup goes to the node with the earliest finish time among
nodes in another fault domain. ``cheap`` gives the minimum-cost seeds s3/s4 of the paper.
Adaptation: a fixed node set with capacities replaces the elastic pool of rented VMs. A backup
is skipped when the cores it takes would be needed for the primaries of the remaining tasks.
"""
from __future__ import annotations

from ..core.dag import schedule_order
from ..core.model import Solution
from ..core.schedule_eval import exec_time
from ..data.links import get_factory
from .base import topo_node_order


def ba_heft(instance, cfg, *, backup=True, cheap=False) -> Solution:
    wf, nodes, fac = instance.workflow, instance.continuum.nodes, get_factory(instance, cfg)
    free = {k: 0.0 for k in nodes}
    cpu, mem = dict(free), dict(free)
    finish, sol = {}, Solution()
    spare = sum(n.res_cpu for n in nodes.values())-sum(t.resource for t in wf.tasks.values())
    for t in schedule_order(wf, cfg):
        task, placed, done = wf.tasks[t], [], {}
        parents = [(p, wf.data.get((p, t), 0.0)) for p in wf.predecessors(t)]
        for copy in range(1+bool(backup)):
            if copy and spare < task.resource-1e-9:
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
        if not placed:
            raise RuntimeError(f"no capacity for task {t}")
        finish[t] = done
        sol.placement[t], sol.mode[t] = placed, len(placed) > 1
    sol.order = topo_node_order(instance, sol, cfg)
    return sol
