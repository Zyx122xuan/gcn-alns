"""F4 resource accounting for one serial queue, including recovery copies."""
from __future__ import annotations

import math
from typing import Iterable

from .model import Instance


def usage_f4(instance: Instance, tasks: Iterable[int]) -> tuple[float, float]:
    """Each allocation is resident. At most one working set runs at once.

    The iterable enumerates allocations. The caller reuses the existing entry
    on a same-host retry. Distinct allocations are never deduplicated here.
    """
    resident = instance.meta["f4"]["resident_mem"]
    cpu = working = 0.0
    pinned = []
    for i in tasks:
        task = instance.workflow.tasks[i]
        mem = resident[str(i)]
        if any(not math.isfinite(x) or x < 0 for x in (mem, task.resource, task.mem)):
            raise ValueError(f"Invalid F4 resource demand for task {i}")
        pinned.append(mem)
        cpu = max(cpu, task.resource)
        working = max(working, task.mem)
    return cpu, math.fsum(pinned) + working


def fits_f4(instance: Instance, k: int, tasks: Iterable[int]) -> bool:
    node = instance.continuum.nodes[k]
    cpu, mem = usage_f4(instance, tasks)
    return cpu <= node.res_cpu + 1e-9 and mem <= node.res_mem + 1e-9
