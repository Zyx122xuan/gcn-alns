"""Cost model (Modeling doc sec.10).

F4 uses nominal compute + durable storage + cross-tier communication.
F4.1 and F4.2 include same-tier remote transfers, device uploads and local cache hits.
The reserve and mean-delay charges below apply to the earlier profiles.

Through F3: C_total = C_compute + C_comm + C_reserve + C_recovery.
F4: C_total = C_compute + C_comm + C_storage. This includes all nominal
replica commits and input reads, and the actual inter-tier data transfers.
Recovery timing is constrained separately and carries no nominal surcharge.

* C_compute  = sum over all deployed instances rho_k * p_ik
               (this already covers active-backup replicas, since every deployed
               instance is counted; C_backup is therefore NOT added to the total
               to avoid double-counting active-backup replica cost)
* C_backup   = sum over active-backup tasks, over their instances rho_k * p_ik
               (informational breakdown only; excluded from C_total)
* C_comm     = transfer rate times billed remote MB. Historical "all_pairs"
               bills every cross-node producer/consumer pair. "selected_source"
               bills the first arrival for each input of each consumer replica.
               Both exclude local reads and charge for nominal traffic only.
* C_reserve  = rho_res * sum over passive tasks sigma_i. A fixed protection
               fee per unit of passive CPU demand, with no host locked by this fee.
* C_recovery = recovery_cost_weight times the mean extra workflow duration
               across fault objects (worst time per node under F2/F3). This
               delay penalty uses equal weights, irrespective of fault rates.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import Config
from ..data.links import LinkFactory
from .f4_io import read_io, write_io
from .model import Instance, Solution
from .schedule_eval import ScheduleResult, exec_time, require_f4_revision


@dataclass
class CostBreakdown:
    compute: float = 0.0
    backup: float = 0.0
    comm: float = 0.0
    reserve: float = 0.0
    recovery: float = 0.0
    storage: float | None = None  # None preserves the historical output schema.

    @property
    def deployment(self) -> float:
        """Nominal charges before the recovery delay penalty."""
        subtotal = self.compute + self.comm + self.reserve
        return subtotal if self.storage is None else subtotal + self.storage

    @property
    def total(self) -> float:
        # NOTE: backup is intentionally excluded. ``compute`` already sums over
        # every deployed instance (active-backup replicas included), so adding
        # ``backup`` here would double-count active-backup replica cost.
        return self.deployment + self.recovery

    def as_dict(self) -> dict:
        return {
            "compute": self.compute,
            "backup": self.backup,
            "comm": self.comm,
            "reserve": self.reserve,
            "recovery": self.recovery,
            **({"storage": self.storage} if self.storage is not None else {}),
            "total": self.total,
        }


def _selected_source(sched: ScheduleResult, factory: LinkFactory, senders: list[int],
                     i: int, j: int, k: int, size: float) -> int:
    routes = getattr(sched, "input_sources", None)
    if routes is not None:
        source = routes.get((i, j, k))
        if source not in senders:
            raise ValueError(f"Missing or invalid input source for {i} -> {j} on node {k}")
        return source

    # A schedule without a routing map still records per-copy finish times.
    # min preserves deployment order on a tie, as in compute_schedule.
    if not senders:
        raise ValueError(f"No producer for {i} -> {j} on node {k}")
    try:
        return min(senders, key=lambda q: sched.finish[i, q] + factory.comm_delay(q, k, size))
    except KeyError as exc:
        raise ValueError(f"Incomplete route data for {i} -> {j} on node {k}") from exc


def _durable_charges(inst: Instance, sol: Solution, sched: ScheduleResult | None,
                     cfg: Config, bd: CostBreakdown) -> None:
    if sched is None or sched.input_sources is None:
        raise ValueError("F4 durable billing requires the nominal schedule and input sources")
    if "f4" not in inst.meta:
        raise ValueError("F4 durable billing requires F4 input metadata")
    require_f4_revision(inst, cfg)
    external = inst.meta["f4"]["external"]
    nodes = inst.continuum.nodes
    bd.storage = 0.
    for i, hosts in sol.placement.items():
        for k in hosts:
            write = write_io(inst, i, k, cfg)
            bd.storage += write.storage
            bd.comm += write.network
            for item in external.get(str(i), []):
                read = read_io(inst, item["layer"], k, item["mb"], cfg)
                bd.storage += read.storage
                bd.comm += read.network
    for i, j in inst.workflow.edges:
        size = inst.workflow.data.get((i, j), 0.)
        for k in sol.replicas(j):
            q = sched.input_sources.get((i, j, k))
            if q not in sol.replicas(i):
                raise ValueError(f"Missing or invalid F4 input source for {i} -> {j} on node {k}")
            read = read_io(inst, nodes[q].layer, k, size, cfg, source_node=q)
            bd.storage += read.storage
            bd.comm += read.network


def compute_cost(instance: Instance, solution: Solution, sched: ScheduleResult | None,
                 factory: LinkFactory, cfg: Config,
                 recovery_cost: float = 0.0) -> CostBreakdown:
    """Price the nominal schedule. Only legacy profiles charge for mean delay."""
    wf = instance.workflow
    nodes = instance.continuum.nodes
    cc = cfg["cost"]
    billing = cc.get("communication_billing", "all_pairs")
    if billing not in ("all_pairs", "selected_source", "durable"):
        raise ValueError(f"Unknown cost.communication_billing: {billing!r}")
    if (billing == "durable") != (cfg.get("recovery.model") == "f4"):
        raise ValueError("F4 requires cost.communication_billing='durable' and vice versa")
    if "f4" in instance.meta and billing != "durable":
        raise ValueError("Cannot apply historical billing to F4 inputs")
    if billing == "selected_source" and sched is None:
        raise ValueError("selected_source billing requires a nominal schedule")

    bd = CostBreakdown()

    # compute + backup
    for i, repl in solution.placement.items():
        active = solution.is_active(i)
        for k in repl:
            c = nodes[k].cost_coef * exec_time(instance, i, k)
            bd.compute += c
            if active:
                bd.backup += c

    if billing == "durable":
        _durable_charges(instance, solution, sched, cfg, bd)
        return bd

    coef = cc["comm_cost_coef"]
    for (i, j) in wf.edges:
        d = wf.data.get((i, j), 0.0)
        if d == 0.0:
            continue
        senders = solution.replicas(i)
        if billing == "selected_source":
            for kj in solution.replicas(j):
                if _selected_source(sched, factory, senders, i, j, kj, d) != kj:
                    bd.comm += coef * d
        else:
            # Keep the original pair and summation order for archived runs.
            for ki in senders:
                for kj in solution.replicas(j):
                    if ki != kj:
                        bd.comm += coef * d

    # Fixed passive protection fee. "reserve" is the historical field name.
    rho_res = cc["reserve_cost_coef"]
    for i in solution.placement:
        if not solution.is_active(i):
            bd.reserve += rho_res * wf.tasks[i].resource

    bd.recovery = cc["recovery_cost_weight"] * recovery_cost
    return bd
