"""Capacity and F4 candidate scoring shared by construction and repair."""
from __future__ import annotations

from dataclasses import dataclass

from ..core.resources_f4 import fits_f4, usage_f4
from ..core.schedule_eval import exec_time, require_f4_revision


class PlacementLoad:
    """Tentative assignments, including any primaries reserved ahead of time."""

    def __init__(self, instance):
        self.inst = instance
        self.f4 = "f4" in instance.meta
        self.cpu = dict.fromkeys(instance.continuum.nodes, 0.0)
        self.mem = self.cpu.copy()
        if self.f4:
            self.hosted = {k: [] for k in self.cpu}

    def fits(self, i, k):
        if self.f4:
            return fits_f4(self.inst, k, (*self.hosted[k], i))
        n, t = self.inst.continuum.nodes[k], self.inst.workflow.tasks[i]
        return (self.cpu[k] + t.resource <= n.res_cpu + 1e-9
                and self.mem[k] + t.mem <= n.res_mem + 1e-9)

    def add(self, i, k):
        if self.f4:
            self.hosted[k].append(i)
            self.cpu[k], self.mem[k] = usage_f4(self.inst, self.hosted[k])
        else:
            t = self.inst.workflow.tasks[i]
            self.cpu[k] += t.resource
            self.mem[k] += t.mem

    def remove(self, i, k):
        if self.f4:
            self.hosted[k].remove(i)
            self.cpu[k], self.mem[k] = usage_f4(self.inst, self.hosted[k])
        else:
            t = self.inst.workflow.tasks[i]
            self.cpu[k] -= t.resource
            self.mem[k] -= t.mem

    def reserve(self, sol, skip=()):
        for i, repl in sol.placement.items():
            if i not in skip:
                for k in repl:
                    self.add(i, k)


@dataclass(frozen=True)
class Candidate:
    ready: float
    read_time: float
    duration: float
    price: float

    def finish(self, free):
        return max(free, self.ready) + self.duration


def candidate_f4(inst, cfg, i, k, commits):
    """Evaluate one copy given predecessor -> {node: committed time}."""
    from ..core.f4_io import read_io, write_io

    require_f4_revision(inst, cfg)
    wf, nodes = inst.workflow, inst.continuum.nodes
    run = exec_time(inst, i, k)
    write = write_io(inst, i, k, cfg)
    price = nodes[k].cost_coef * run + write.network + write.storage
    ready = reads = 0.0
    for entry in inst.meta["f4"]["external"].get(str(i), ()):
        io = read_io(inst, entry["layer"], k, entry["mb"], cfg)
        ready = max(ready, io.seconds)
        reads = max(reads, io.seconds)
        price += io.network + io.storage
    for p in wf.predecessors(i):
        size = wf.data.get((p, i), 0.0)
        # Earliest input per dependency; ties preserve deployment order.
        choices = ((f, read_io(inst, nodes[q].layer, k, size, cfg, source_node=q))
                   for q, f in commits[p].items())
        f, io = min(choices, key=lambda pair: pair[0] + pair[1].seconds)
        ready = max(ready, f + io.seconds)
        reads = max(reads, io.seconds)
        price += io.network + io.storage
    return Candidate(ready, reads, run + write.seconds, price)
