"""Sequential insertion engine + InsertCost (Spec sec.13, sec.15).

The :class:`Repairer` rebuilds a schedule in topological order, deciding the
placement / fault-tolerance mode of *removed* tasks while keeping the fixed
placement of the others. It maintains tentative start/finish, node availability
and per-node resource usage so candidate actions can be screened and scored
incrementally, without a full re-evaluation per candidate.

InsertCost(i,k) = w1*ECT + w2*Cost + w3*Risk + w4*RecRisk + w5*Load - w6*GCN
Fast pre-screen prunes candidates that violate capacity, fault-domain
isolation, the no-fault deadline, or the recovery-risk hard bound.
"""
from __future__ import annotations

import math
from typing import Callable

from ...config import Config
from ...core.dag import schedule_order
from ...core.model import Instance, Solution
from ...core.schedule_eval import exec_time
from ...data.links import LinkFactory
from ..placement import PlacementLoad, candidate_f4

GCNScoreFn = Callable[[int, int], float]


class Repairer:
    def __init__(self, instance: Instance, factory: LinkFactory, cfg: Config,
                 budget: float, gcn_score: GCNScoreFn | None = None,
                 ablation: dict | None = None,
                 gcn_mode: GCNScoreFn | None = None):
        self.inst = instance
        self.factory = factory
        self.cfg = cfg
        self.budget = budget
        self.gcn_score = gcn_score
        # optional learned P(active) hook (Part C mode head); None if the loaded
        # model has no mode head or the gcn_mode ablation switch is off.
        self.gcn_mode = gcn_mode
        self.ablation = ablation or {}
        self.w = cfg["insert_cost"]
        self.normalize = bool(self.w.get("normalize", True))
        self.rcv = cfg["recovery"]
        self.order = schedule_order(instance.workflow, cfg)
        self.pred = {t: instance.workflow.predecessors(t) for t in instance.workflow.tasks}
        # counters for pruning ratio
        self.n_eval = 0
        self.n_pruned = 0
        self.screened_inputs = None
        self.reset_placement()

    def reset_placement(self):
        self.load = PlacementLoad(self.inst)
        self.commits = {}
        self._scores_f4 = {}
        return self.load

    def candidate(self, i, k):
        # Only score a task after all of its predecessors have been placed.
        # Commits do not change again during this topological insertion.
        if (i, k) not in self._scores_f4:
            self._scores_f4[i, k] = candidate_f4(self.inst, self.cfg, i, k, self.commits)
        return self._scores_f4[i, k]

    # -- per-candidate quantities -------------------------------------------
    def _comm_in(self, i: int, k: int, where: dict[int, int],
                 finish: dict[int, float] | None = None) -> tuple[float, float]:
        """Return (earliest_input_ready, total_input_comm_delay) for (i,k).

        ``ready`` requires predecessor finish times; when ``finish`` is None the
        caller only needs ``comm_in`` (e.g. slack-based ``rec_risk``), and
        ``ready`` is returned as 0.0 to avoid a misleading empty-dict argument.
        """
        if self.load.f4:
            c = self.candidate(i, k)
            return (c.ready if finish is not None else 0.), c.read_time
        if self.screened_inputs is not None and finish is not None:
            known = self.screened_inputs.get((i, k))
            if known is not None:
                return known
        ready = 0.0
        comm = 0.0
        for p in self.pred[i]:
            d = self.inst.workflow.data.get((p, i), 0.0)
            kp = where.get(p)
            if kp is None:
                continue
            cd = self.factory.comm_delay(kp, k, d)
            comm += cd
            if finish is not None:
                ready = max(ready, finish.get(p, 0.0) + cd)
        if self.screened_inputs is not None and finish is not None:
            self.screened_inputs[i, k] = ready, comm
        return ready, comm

    def _pfail(self, i: int, k: int) -> float:
        node = self.inst.continuum.nodes[k]
        p_ik = exec_time(self.inst, i, k)
        return 1.0 - math.exp(-node.failure_rate * p_ik)

    def rec_risk(self, i: int, k: int, comm_in: float) -> float:
        """Estimated passive recovery risk (Spec sec.13)."""
        if self.load.f4:
            # Local heuristic for a passive copy. Concurrent reads bound
            # restart in F4/F4.1. In F4.2 approximate a process failure just
            # before commit, assuming an immediate in-place retry once ready.
            # Exact verification accounts for relocation, queues and sources.
            restart = self.rcv["delta_detect"] + self.rcv["delta_replan"] + comm_in
            if self.cfg.get("f4.revision") == "4.2":
                return restart + self.candidate(i, k).duration
            return restart
        node = self.inst.continuum.nodes[k]
        p_ik = exec_time(self.inst, i, k)
        slack = self.inst.workflow.tasks[i].slack
        return max(0.0, self.rcv["delta_detect"] + node.queue_wait + comm_in + p_ik - slack)

    # -- InsertCost components (Spec sec.13, sec.15) ------------------------
    _COMPONENTS = ("ect", "cost", "risk", "recrisk", "load")

    def insert_cost_components(self, i: int, k: int, where, finish, node_free,
                               used_cpu) -> dict[str, float]:
        """Return the raw InsertCost component values for candidate (i, k)."""
        node = self.inst.continuum.nodes[k]
        ready, comm_in = self._comm_in(i, k, where, finish)
        start = max(node_free.get(k, 0.0), ready)
        p_ik = exec_time(self.inst, i, k)
        if self.load.f4:
            c = self.candidate(i, k)
            ect, cost = start + c.duration, c.price
        else:
            ect = start + p_ik
            comm_cost = self.cfg["cost"]["comm_cost_coef"] * sum(
                self.inst.workflow.data.get((p, i), 0.0)
                for p in self.pred[i]
                if where.get(p) is not None and where.get(p) != k
            )
            cost = node.cost_coef * p_ik + comm_cost
        risk = self.inst.workflow.tasks[i].criticality * self._pfail(i, k)
        recrisk = self.rec_risk(i, k, comm_in)
        load = used_cpu.get(k, 0.0) / max(node.cpu_cap, 1e-9)
        gcn = self.gcn_score(i, k) if self.gcn_score else 0.0
        return {"ect": ect, "cost": cost, "risk": risk,
                "recrisk": recrisk, "load": load, "gcn": gcn}

    def insert_scores(self, i: int, cands: list[int], where, finish, node_free,
                      used_cpu) -> dict[int, float]:
        """Score every candidate node for task ``i`` with InsertCost.

        Components are min-max normalised *within the candidate set* so the
        otherwise large ECT/Cost magnitudes do not drown the [0,1] GCN reward.
        The GCN term is weighted by the task's structural criticality h_i
        (Modeling doc sec.14): ``- w6 * h_i * gcn``. Lower score = preferred.
        """
        comps = {k: self.insert_cost_components(i, k, where, finish, node_free,
                                                used_cpu) for k in cands}
        w = self.w
        h_i = self.inst.workflow.tasks[i].criticality
        use_risk = self.ablation.get("deployment_risk", True)
        keys = (*self._COMPONENTS, "gcn")
        if self.normalize:
            lo = {key: min(comps[k][key] for k in cands) for key in keys}
            hi = {key: max(comps[k][key] for k in cands) for key in keys}

            def nz(key: str, val: float) -> float:
                span = hi[key] - lo[key]
                return (val - lo[key]) / span if span > 1e-12 else 0.0
        else:
            def nz(key: str, val: float) -> float:
                return val

        scores: dict[int, float] = {}
        for k in cands:
            c = comps[k]
            risk_term = w["w3"] * nz("risk", c["risk"]) if use_risk else 0.0
            scores[k] = (w["w1"] * nz("ect", c["ect"])
                         + w["w2"] * nz("cost", c["cost"])
                         + risk_term
                         + w["w4"] * nz("recrisk", c["recrisk"])
                         + w["w5"] * nz("load", c["load"])
                         - w["w6"] * h_i * nz("gcn", c["gcn"]))
        return scores

    def insert_cost(self, i: int, k: int, where, finish, node_free, used_cpu) -> float:
        """Single-candidate InsertCost (no candidate-set normalisation)."""
        return self.insert_scores(i, [k], where, finish, node_free, used_cpu)[k]

    # -- screening ----------------------------------------------------------
    def feasible_node(self, i: int, k: int, used_cpu, used_mem,
                      where, finish, node_free, forbid_domains=None) -> bool:
        self.n_eval += 1
        task = self.inst.workflow.tasks[i]
        node = self.inst.continuum.nodes[k]
        fits = (self.load.fits(i, k) if self.load.f4 else
                (used_cpu.get(k, 0.) + task.resource <= node.res_cpu + 1e-9 and
                 used_mem.get(k, 0.) + task.mem <= node.res_mem + 1e-9))
        if not fits:
            self.n_pruned += 1
            return False
        if forbid_domains and node.fault_domain in forbid_domains:
            self.n_pruned += 1
            return False
        # no-fault deadline pre-screen: eft is a lower bound on i's finish
        ready, _ = self._comm_in(i, k, where, finish)
        duration = self.candidate(i, k).duration if self.load.f4 else exec_time(self.inst, i, k)
        eft = max(node_free.get(k, 0.0), ready) + duration
        if eft > self.inst.deadline + 1e-9:
            self.n_pruned += 1
            return False
        return True

    @property
    def prune_ratio(self) -> float:
        return self.n_pruned / self.n_eval if self.n_eval else 0.0


def _apply_place(repairer: Repairer, sol: Solution, i: int, nodes: list[int],
                 active: bool, where, finish, node_free, used_cpu, used_mem) -> None:
    """Commit a placement for task i and update tentative state."""
    inst = repairer.inst
    fins = {}
    for k in nodes:
        ready, _ = repairer._comm_in(i, k, where, finish)
        start = max(node_free.get(k, 0.0), ready)
        duration = (repairer.candidate(i, k).duration if repairer.load.f4
                    else exec_time(inst, i, k))
        fin = start + duration
        fins[k] = fin
        node_free[k] = fin
        if repairer.load.f4:
            repairer.load.add(i, k)
        else:
            task = inst.workflow.tasks[i]
            used_cpu[k] = used_cpu.get(k, 0.) + task.resource
            used_mem[k] = used_mem.get(k, 0.) + task.mem
    if repairer.load.f4:
        repairer.commits[i] = fins
    eff_k = min(fins, key=lambda k: fins[k])
    finish[i] = fins[eff_k]
    where[i] = eff_k
    sol.placement[i] = list(nodes)
    sol.mode[i] = active
