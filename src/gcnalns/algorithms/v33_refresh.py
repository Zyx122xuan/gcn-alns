"""Full F4.2 fault sweep for search feedback, independent of certification."""
from __future__ import annotations

from ..core.fault_set import build_fault_set
from ..core.recovery_f4 import EPS, FastReplay
from ..core.verify_v11 import scenario_key


def refresh_pool(rnd, inst, sol, sched) -> tuple[float, tuple | None, int]:
    """Return the worst fault excess, its pool key if representable, and event count.

    The caller handles nominal lateness separately. Reads and uploads can win
    the sweep but only task/node failures can guide the existing pool operators.
    A clean sweep does not certify a solution or write a journal entry.
    """
    rnd.clock.read()
    replay = FastReplay(rnd.view, sol, sched, rnd.cfg)
    worst, key, events = 0., None, 0
    ranked = []
    for fault in build_fault_set(rnd.view, sol, sched):
        rnd.clock.read()
        excess = 0.
        for t, right in replay.screen_grid(fault):
            event = replay.at(fault, t, right)
            events += 1
            excess = max(excess, event.end - inst.deadline,
                         replay.window_value(event) - inst.recovery_window)
        if excess <= EPS:
            continue
        pool_key = None
        if fault.kind in ("task", "node"):
            pool_key = scenario_key(sol, fault)
            ranked.append((excess, pool_key))
        if excess > worst:
            worst, key = excess, pool_key

    # Stable ties follow the fault enumeration. Publish only after the final
    # budget check so an interrupted sweep leaves all shared state untouched.
    ranked.sort(key=lambda item: item[0], reverse=True)
    pool = getattr(rnd._verification_cache, "pool", None)
    rnd.clock.read()
    if pool is not None:
        for _, candidate in reversed(ranked[:5]):
            pool[candidate] = None
            pool.move_to_end(candidate, last=False)
        while len(pool) > 10:
            pool.popitem(last=True)
    rnd.vio.clear()
    rnd._vio_pool_version.clear()
    if ranked:
        rnd.last_fault = sol, sched, ranked[0][1]
    return worst, key, events
