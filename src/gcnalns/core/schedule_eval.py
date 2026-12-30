"""No-fault schedule evaluation (Modeling doc sec.5, Spec sec.11.1-2).

For F4, finish includes synchronous output commit. F4.1 and F4.2 additionally
identify the producer for cache hits, same-tier traffic and edge storage
of device outputs. External inputs can start arriving from time zero.
The direct peer delays below apply to the earlier profiles.

Given an Instance and a Solution (placement + mode), compute a deterministic
no-fault schedule by topological list-scheduling with per-node serialization:

* execution time      p_ik = w_i / c_k
* per-replica start    s_ik = max(node_free[k], max_pred data_arrival)
* per-replica finish   f_ik = s_ik + p_ik
* effective finish     F_i  = min_{replicas} f_ik   (active backup => earliest)
* precedence           data_arrival(p -> k) = min_q (f_{p,q} + comm(node_q, k))

The execution order O on each node is the topological order restricted to that
node, which is always a valid linear extension of the DAG.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..config import Config, F4_HOST_REVISIONS
from ..data.capacity import separate_utilization
from ..data.links import LinkFactory
from .dag import schedule_order
from .model import Instance, Solution


# All critical-time models record the actual sender.
CRITICAL_TIME_MODELS = ("f2", "f3", "f4")


@dataclass
class ScheduleResult:
    start: dict[tuple[int, int], float] = field(default_factory=dict)   # (i,k) -> start
    finish: dict[tuple[int, int], float] = field(default_factory=dict)  # (i,k) -> finish
    eff_finish: dict[int, float] = field(default_factory=dict)          # i -> F_i
    eff_node: dict[int, int] = field(default_factory=dict)              # i -> earliest replica node
    node_free: dict[int, float] = field(default_factory=dict)           # k -> free time
    cmax: float = 0.0
    feasible: bool = True
    # task -> latest finish time given THIS schedule's makespan (for slack)
    sched_lft: dict[int, float] = field(default_factory=dict)
    sched_slack: dict[int, float] = field(default_factory=dict)
    # Actual producer for each consumer copy, including local reads.
    input_sources: dict[tuple[int, int, int], int] | None = None

    def exec_time(self, i: int, k: int, instance: Instance) -> float:
        return instance.workflow.tasks[i].workload / instance.continuum.nodes[k].compute


def exec_time(instance: Instance, i: int, k: int) -> float:
    return instance.workflow.tasks[i].workload / instance.continuum.nodes[k].compute


def require_f4_revision(instance: Instance, cfg: Config) -> None:
    """The same revision must drive the fault set, schedule and bill."""
    revision = cfg.get("f4.revision")
    if revision not in (None, *F4_HOST_REVISIONS) or instance.meta["f4"].get("revision") != revision:
        raise ValueError("F4 revision mismatch. Reload the instance with the matching configuration")


def require_utilization(instance: Instance, cfg: Config) -> None:
    """An explicit resource policy must match how the nodes were loaded."""
    if ("f4" in instance.meta) != (cfg.get("recovery.model") == "f4"):
        raise ValueError("F4 inputs and F4 configuration must be used together")
    if "f4" in instance.meta:
        require_f4_revision(instance, cfg)
        if cfg.get("resources.utilization") != "separate":
            raise ValueError("F4 requires separate CPU and memory measurements")
    if separate_utilization(cfg):
        for k, n in instance.continuum.nodes.items():
            if n.cpu_util is None or n.mem_util is None:
                raise ValueError(f"Node {k} lacks cpu_util or mem_util. Reload with resources.utilization=separate")
    elif cfg.get("resources.utilization") == "shared":
        for k, n in instance.continuum.nodes.items():
            if n.cpu_util is not None or n.mem_util is not None:
                raise ValueError(f"Node {k} uses separate utilization. Reload with resources.utilization=shared")


def compute_schedule(instance: Instance, solution: Solution, factory: LinkFactory,
                     cfg: Config | None = None) -> ScheduleResult:
    """Compute the no-fault schedule for ``solution``."""
    cfg = cfg if cfg is not None else factory.cfg
    require_utilization(instance, cfg)
    wf = instance.workflow
    order = schedule_order(wf, cfg)
    pred = {t: wf.predecessors(t) for t in wf.tasks}

    res = ScheduleResult()
    durable = cfg.get("recovery.model") == "f4"
    if durable:
        from .f4_io import read_io, write_io
        external = instance.meta["f4"]["external"]
        nodes = instance.continuum.nodes
    if cfg.get("recovery.model") in CRITICAL_TIME_MODELS:
        res.input_sources = {}
    node_free: dict[int, float] = {k: 0.0 for k in instance.continuum.nodes}

    for i in order:
        replicas = solution.replicas(i)
        if not replicas:
            res.feasible = False
            continue
        # earliest data-ready time at each candidate replica node
        for k in replicas:
            ready = node_free[k]
            if durable:
                for item in external.get(str(i), ()):
                    ready = max(ready, read_io(instance, item["layer"], k, item["mb"], cfg).seconds)
            for p in pred[i]:
                # data volume on edge (p, i)
                best = float("inf")
                d = wf.data.get((p, i), 0.0)
                for q in solution.replicas(p):
                    delay = (read_io(instance, nodes[q].layer, k, d, cfg, source_node=q).seconds if durable
                             else factory.comm_delay(q, k, d))
                    arrive = res.finish[(p, q)] + delay
                    if arrive < best:
                        best = arrive
                        if res.input_sources is not None:
                            res.input_sources[p, i, k] = q
                ready = max(ready, best)
            p_ik = exec_time(instance, i, k)
            if durable:
                p_ik += write_io(instance, i, k, cfg).seconds
            res.start[(i, k)] = ready
            res.finish[(i, k)] = ready + p_ik
            node_free[k] = ready + p_ik
        # effective finish = earliest finishing replica
        eff_k = min(replicas, key=lambda k: res.finish[(i, k)])
        res.eff_finish[i] = res.finish[(i, eff_k)]
        res.eff_node[i] = eff_k

    res.node_free = node_free
    res.cmax = max(res.eff_finish.values()) if res.eff_finish else 0.0

    _compute_sched_slack(instance, solution, res, factory, order, cfg)
    return res


def _compute_sched_slack(instance: Instance, solution: Solution,
                         res: ScheduleResult, factory: LinkFactory, order: list[int],
                         cfg: Config | None = None) -> None:
    """Latest finish time / slack for each task w.r.t. this schedule's makespan.

    slack_i = LFT_i - F_i where LFT is computed backward from C_max using the
    effective placement comm delays.
    """
    wf = instance.workflow
    succ = {t: wf.successors(t) for t in wf.tasks}
    lft: dict[int, float] = {}
    for i in reversed(order):
        if not succ[i]:
            lft[i] = res.cmax
        else:
            vals = []
            ki = res.eff_node.get(i)
            for j in succ[i]:
                kj = res.eff_node.get(j)
                if cfg is not None and cfg.get("recovery.model") == "f4" and kj is not None:
                    from .f4_io import read_io
                    q = res.input_sources.get((i, j, kj))
                    comm = (read_io(instance, instance.continuum.nodes[q].layer, kj,
                                    wf.data.get((i, j), 0.), cfg, source_node=q).seconds
                            if q is not None else 0.)
                    p_j = res.finish[j, kj] - res.start[j, kj]
                else:
                    comm = factory.comm_delay(ki, kj, wf.data.get((i, j), 0.0)) if ki is not None and kj is not None else 0.0
                    p_j = exec_time(instance, j, kj) if kj is not None else 0.0
                vals.append(lft[j] - p_j - comm)
            lft[i] = min(vals) if vals else res.cmax
    for i in wf.tasks:
        res.sched_lft[i] = lft.get(i, res.cmax)
        res.sched_slack[i] = max(lft.get(i, res.cmax) - res.eff_finish.get(i, 0.0), 0.0)


def check_resource_feasibility(instance: Instance, solution: Solution) -> bool:
    """Verify capacities under the instance's resource lifetime policy."""
    if "f4" in instance.meta:
        from .resources_f4 import fits_f4
        hosted = {}
        for i, hosts in solution.placement.items():
            for k in hosts:
                hosted.setdefault(k, []).append(i)
        return all(fits_f4(instance, k, tasks) for k, tasks in hosted.items())
    used_cpu: dict[int, float] = {k: 0.0 for k in instance.continuum.nodes}
    used_mem: dict[int, float] = {k: 0.0 for k in instance.continuum.nodes}
    for i, nodes in solution.placement.items():
        task = instance.workflow.tasks[i]
        for k in nodes:
            used_cpu[k] += task.resource
            used_mem[k] += task.mem
    for k, node in instance.continuum.nodes.items():
        if used_cpu[k] > node.res_cpu + 1e-9 or used_mem[k] > node.res_mem + 1e-9:
            return False
    return True


def check_fault_domain(instance: Instance, solution: Solution) -> bool:
    """Active-backup replicas of a task must lie in distinct fault domains."""
    for i, nodes in solution.placement.items():
        if not solution.is_active(i):
            continue
        domains = [instance.continuum.nodes[k].fault_domain for k in nodes]
        if len(set(domains)) != len(domains):
            return False
    return True
