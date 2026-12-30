"""Controllable single-point fault set Omega(S) (Modeling doc sec.3, Spec sec.10).

    Omega(S) = Omega^task(S) U Omega^node(S) U Omega^link(S)

Only objects actually occupied by the solution are included:
* task-instance faults: one per deployed (task, node) replica
* node faults: one per node hosting >= 1 instance
* link faults: one per cross-node dependency transfer under the *effective*
  placement (eff_node of producer != eff_node of consumer)

F4 covers every receiving copy's selected positive cross-tier reads,
including external inputs. Its fault is a single interrupted read request.
F4.1 and F4.2 additionally cover same-tier network reads and device uploads.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import F4_HOST_REVISIONS
from .model import Instance, Solution
from .schedule_eval import ScheduleResult


@dataclass(frozen=True)
class Fault:
    kind: str                 # 'task' | 'node' | 'link' | 'external' | 'upload' | 'domain'
    i: int = -1               # task id (task/link producer) or external-input index
    j: int = -1               # consumer task (link)
    k: int = -1               # node id (task/node/link producer node)
    l: int = -1               # consumer node (link)
    domain: str = ""          # fault-domain label (kind == 'domain': whole domain fails)

    def label(self) -> str:
        if self.kind == "upload":
            return f"upload(t{self.i}@n{self.k}->edge)"
        if self.kind == "external":
            return f"external(input{self.i}->t{self.j}@n{self.l})"
        if self.kind == "task":
            return f"task(t{self.i}@n{self.k})"
        if self.kind == "node":
            return f"node(n{self.k})"
        if self.kind == "domain":
            return f"domain({self.domain})"
        return f"link(t{self.i}->t{self.j}, n{self.k}->n{self.l})"


def build_fault_set(instance: Instance, solution: Solution,
                    sched: ScheduleResult) -> list[Fault]:
    faults: list[Fault] = []

    # task-instance faults (one per replica)
    for i, repl in solution.placement.items():
        for k in repl:
            faults.append(Fault(kind="task", i=i, k=k))

    # node faults (nodes hosting >= 1 instance)
    hosting: set[int] = set()
    for repl in solution.placement.values():
        hosting.update(repl)
    for k in sorted(hosting):
        faults.append(Fault(kind="node", k=k))

    if "f4" in instance.meta:
        # Failures are per request. Only local cache hits bypass the F4.1/F4.2
        # network. External input sources are separate endpoints.
        nodes = instance.continuum.nodes
        inputs = instance.meta["f4"]
        host_aware = inputs.get("revision") in F4_HOST_REVISIONS
        ext = inputs["external"]
        for j, ks in solution.placement.items():
            for k in ks:
                if (host_aware and nodes[k].layer == "device"
                        and inputs["output_mb"].get(str(j), 0.) > 0):
                    faults.append(Fault("upload", i=j, k=k))
                for a, item in enumerate(ext.get(str(j), ())):
                    if item["mb"] > 0 and (host_aware or item["layer"] != nodes[k].layer):
                        faults.append(Fault("external", i=a, j=j, l=k))
                for i in instance.workflow.predecessors(j):
                    q = sched.input_sources[i, j, k]
                    remote = q != k if host_aware else nodes[q].layer != nodes[k].layer
                    if instance.workflow.data.get((i, j), 0.) > 0 and remote:
                        faults.append(Fault("link", i=i, j=j, k=q, l=k))
        return faults

    # link faults (cross-node effective dependency transfers)
    for (i, j) in instance.workflow.edges:
        kj = sched.eff_node.get(j)
        ki = (sched.eff_node.get(i) if sched.input_sources is None
              else sched.input_sources.get((i, j, kj)))
        if ki is None or kj is None or ki == kj:
            continue
        faults.append(Fault(kind="link", i=i, j=j, k=ki, l=kj))

    return faults


def build_domain_faults(instance: Instance, solution: Solution) -> list[Fault]:
    """Domain-level (correlated) faults: one per fault domain hosting >= 1 instance.

    A domain fault fails ALL nodes in that domain simultaneously (shared root
    cause: rack/power/switch/AZ). NOT part of the default single-point Omega
    (build_fault_set) -- used only by the fault-domain-isolation robustness study
    so existing single-point verification stays byte-identical.
    """
    hosting_domains: set[str] = set()
    for repl in solution.placement.values():
        for k in repl:
            hosting_domains.add(instance.continuum.nodes[k].fault_domain)
    return [Fault(kind="domain", domain=d) for d in sorted(hosting_domains)]
