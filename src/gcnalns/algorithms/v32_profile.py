"""Placement-independent necessary conditions for F4.2 single-copy tasks."""
from __future__ import annotations

from math import ulp

from ..config import Config
from ..core.f4_io import read_io, write_io
from ..core.model import Instance, Solution
from ..core.recovery_f4 import EPS
from ..core.resources_f4 import fits_f4
from ..core.schedule_eval import check_resource_feasibility, exec_time, require_utilization
from .base import topo_node_order


class RecoveryProfile:
    """One table per schedule call. Never certify a proposal from this table."""

    def __init__(self, inst: Instance, cfg: Config):
        if cfg.get("recovery.model") != "f4" or cfg.get("f4.revision") != "4.2":
            raise ValueError("RecoveryProfile requires F4.2")
        require_utilization(inst, cfg)
        self.inst, self.cfg = inst, cfg
        nodes = inst.continuum.nodes
        self.duration, self.price, self.lower = {}, {}, {}
        self.hosts, self.recovery = {}, {}
        recovery = cfg["recovery"]
        setup = recovery["delta_detect"] + recovery["delta_replan"]
        external = inst.meta["f4"]["external"]
        # Compare conservatively: a replay subtracts two absolute times.
        margin = EPS + 16 * ulp(max(inst.deadline, inst.recovery_window))
        for i in inst.workflow.tasks:
            hosts, targets = [], []
            reads = {}
            for k, node in nodes.items():
                run = exec_time(inst, i, k)
                self.duration[i, k] = run + write_io(inst, i, k, cfg).seconds
                self.price[i, k] = run * node.cost_coef
                # An external input has no local cache. Delays depend on tier.
                if node.layer not in reads:
                    reads[node.layer] = max(
                        (read_io(inst, x["layer"], k, x["mb"], cfg).seconds
                         for x in external.get(str(i), ())), default=0.)
                bound = setup + reads[node.layer] + self.duration[i, k]
                self.lower[i, k] = bound
                if fits_f4(inst, k, [i]):
                    hosts.append(k)
                    if bound <= inst.recovery_window + margin:
                        targets.append(k)
            self.hosts[i] = tuple(hosts)
            self.recovery[i] = tuple(sorted(targets, key=lambda k: (self.lower[i, k], k)))
        self.mandatory = frozenset(i for i, ks in self.recovery.items() if not ks)
        self.constrained = tuple(i for i, ks in self.recovery.items() if len(ks) <= 1)

    def deadline_witness(self) -> dict | None:
        """Optional diagnostic only. A locked two-edge path can rule out D.

        For a -> b -> c with a zero-volume b -> c edge, every replica of c
        selects the same nominal b copy (same delay and deterministic ties).
        That copy has one designated a source. Delay its external read at
        the end of the longest retry unit from the left. No copy is lost in a read fault,
        so the two source choices persist. Dropping queues and internal I/O
        yields a placement-independent lower bound. None means unknown.
        """
        inst, cfg = self.inst, self.cfg
        wf, rc = inst.workflow, cfg["recovery"]
        if not all(self.hosts.values()):
            return None
        fastest = {i: min(self.duration[i, k] for k in ks) for i, ks in self.hosts.items()}
        reads = {}
        for i, ks in self.hosts.items():
            for index, item in enumerate(inst.meta["f4"]["external"].get(str(i), ())):
                if item["mb"] > 0:
                    files = item.get("files_bytes") if cfg.get("f4.external_retry") == "file" else None
                    retry_mb = max(files) / 1e6 if files else item["mb"]

                    # Both reads go to the same host. Minimize their sum over
                    # hosts before choosing the strongest external witness.
                    def durations(k):
                        full = read_io(inst, item["layer"], k, item["mb"], cfg).seconds
                        again = (read_io(inst, item["layer"], k, retry_mb, cfg).seconds
                                 if files else full)
                        return full + again, full

                    total, seconds = min(map(durations, ks))
                    if seconds > 0 and (i not in reads or total > reads[i][0]):
                        reads[i] = total, seconds, index
        best = None
        for b, c in wf.edges:
            if wf.data.get((b, c), 0.) != 0.:
                continue
            for a in wf.predecessors(b):
                if a not in reads:
                    continue
                total, seconds, index = reads[a]
                retry = total + rc["delta_detect"] + rc["delta_link_rec"]
                bound = retry + fastest[a] + fastest[b] + fastest[c]
                if bound <= inst.deadline + EPS + 16 * ulp(bound):
                    continue
                if best is None or bound > best["lower_s"]:
                    best = dict(path=[a, b, c], external_index=index, read_s=seconds,
                                lower_s=bound, deadline_s=inst.deadline)
        return best

    def allowed_single(self, i: int, k: int) -> bool:
        # A pre-commit node failure rules out retry on k itself. A retry can
        # use a different host in the same domain, unlike an active pair.
        targets = self.recovery[i]
        return bool(targets) and (len(targets) > 1 or targets[0] != k) and k in self.hosts[i]

    def forbidden(self, sol: Solution):
        """Singles ruled out by W even if all other tasks disappeared."""
        for i in self.constrained:
            hosts = sol.replicas(i)
            if len(hosts) == 1 and not self.allowed_single(i, hosts[0]):
                yield i

    def trial(self, sol: Solution, changes: dict[int, list[int]]) -> Solution | None:
        """Apply a small joint proposal atomically, leaving its parent untouched."""
        nodes = self.inst.continuum.nodes
        if not any(sol.placement.get(i) != ks for i, ks in changes.items()):
            return None
        for i, ks in changes.items():
            if i not in self.hosts or not 1 <= len(ks) <= 2 or any(k not in nodes for k in ks):
                return None
            if len(ks) == 1 and not self.allowed_single(i, ks[0]):
                return None
            if len(ks) == 2 and nodes[ks[0]].fault_domain == nodes[ks[1]].fault_domain:
                return None
        trial = sol.clone()
        trial.meta.clear()
        for i, ks in changes.items():
            trial.placement[i] = list(ks)
            trial.mode[i] = len(ks) == 2
        if not check_resource_feasibility(self.inst, trial):
            return None
        trial.order = topo_node_order(self.inst, trial, self.cfg)
        return trial

    def protect(self, sol: Solution) -> Solution | None:
        """Try to complete impossible singles on starts, restarts and repairs.

        Keep existing hosts. Prefer a companion with similar execution time.
        Failure of this greedy repair is not a certificate of infeasibility.
        """
        missing = list(self.forbidden(sol))
        if not missing:
            return sol
        nodes = self.inst.continuum.nodes
        placed = {k: [] for k in nodes}
        trial = sol.clone()
        trial.meta.clear()
        for i, ks in trial.placement.items():
            for k in ks:
                placed[k].append(i)
        for i in missing:
            k = trial.placement[i][0]
            other = min((q for q in self.hosts[i]
                         if nodes[q].fault_domain != nodes[k].fault_domain
                         and fits_f4(self.inst, q, [*placed[q], i])),
                        key=lambda q: (abs(self.duration[i, k] - self.duration[i, q]),
                                       self.price[i, q], q), default=None)
            if other is None:
                return None
            trial.placement[i].append(other)
            trial.mode[i] = True
            placed[other].append(i)
        trial.order = topo_node_order(self.inst, trial, self.cfg)
        return trial
