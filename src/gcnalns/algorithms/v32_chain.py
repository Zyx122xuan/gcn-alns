"""Trade time on a binding predecessor for a cheaper downstream placement."""
from __future__ import annotations

from ..core.dag import schedule_order
from ..core.f4_io import read_io
from ..core.model import Solution
from ..core.schedule_eval import ScheduleResult
from .placement import candidate_f4
from .v32_profile import RecoveryProfile


def _trace(profile, sched, previous, copy):
    """Trace at most three binding arrivals on the *actual* replica path."""
    inst, cfg = profile.inst, profile.cfg
    wf, nodes = inst.workflow, inst.continuum.nodes
    path = [copy]
    for _ in range(3):
        i, k = path[-1]
        start = sched.start[i, k]
        for p in wf.predecessors(i):
            q = sched.input_sources[p, i, k]
            read = read_io(inst, nodes[q].layer, k, wf.data.get((p, i), 0.),
                           cfg, source_node=q)
            if abs(sched.finish[p, q] + read.seconds - start) <= 1e-9:
                path.append((p, q))
                break
        else:
            # An external read can be the sole cause of waiting. Do not
            # invent a predecessor when the previous slot finished earlier.
            prev = previous.get((i, k))
            if prev is None or abs(sched.finish[prev] - start) > 1e-9:
                break
            path.append(prev)
    return path


def _hosts(profile, sol, copy):
    i, old = copy
    nodes = profile.inst.continuum.nodes
    others = {nodes[k].fault_domain for k in sol.replicas(i) if k != old}
    for k in profile.hosts[i]:
        if k == old or nodes[k].fault_domain in others:
            continue
        if others or profile.allowed_single(i, k):
            yield k


def _replace(sol, copy, dest):
    i, old = copy
    return [dest if k == old else k for k in sol.replicas(i)]


def _pick(options, rng):
    """Sample among the best three with a bias toward the best."""
    options.sort()
    return options[min(int(rng.integers(min(3, len(options)))) for _ in range(2))]


def chain_move(profile: RecoveryProfile, sol: Solution, sched: ScheduleResult, rng,
               *, focus: int | None = None) -> Solution | None:
    """Relocate a blocker and, when possible, discount the next task.

    Routing and timing estimates only rank proposals. The caller evaluates
    the resulting deployment with the ordinary F4.2 verifier and bill.
    """
    inst, wf = profile.inst, profile.inst.workflow
    if not sched.feasible or not sched.eff_finish or sched.input_sources is None:
        return None
    order = schedule_order(wf, profile.cfg)
    previous, last = {}, {}
    for i in order:
        for k in sol.replicas(i):
            if k in last:
                previous[i, k] = last[k]
            last[k] = (i, k)

    if focus is not None:
        if focus not in sched.eff_node:
            return None
        root = focus, sched.eff_node[focus]
    elif rng.random() < .5:
        end = max(order, key=sched.eff_finish.get)
        root = end, sched.eff_node[end]
    else:
        priced = [(-profile.price[i, k], i, k) for i in order for k in sol.replicas(i)
                  if (i, k) in previous or wf.predecessors(i)]
        if not priced:
            return None
        _, i, k = _pick(priced, rng)
        root = i, k

    path = _trace(profile, sched, previous, root)
    if len(path) < 2:
        return None
    # A low-cost exit task often hides the expensive operation just before it.
    index = 0 if focus is not None else int(rng.integers(len(path) - 1))
    child, blocker = path[index:index + 2]
    j = child[0]
    i, a = blocker

    # Earlier slots are fixed. Drop the departing blocker from the child's
    # queue estimate so even a swap on nearly full hosts can be proposed.
    free = {}
    for t in order:
        if t == i:
            before = free.copy()
        if t == j:
            break
        for k in sol.replicas(t):
            if (t, k) != blocker:
                free[k] = sched.finish[t, k]

    commits = {p: {q: sched.finish[p, q] for q in sol.replicas(p)}
               for p in wf.predecessors(i)}
    ready = candidate_f4(inst, profile.cfg, i, a, commits).ready
    serial = (previous.get(child) == blocker and
              abs(sched.start[child] - sched.finish[blocker]) <= 1e-9)
    fast = []
    for k in _hosts(profile, sol, blocker):
        finish = max(ready, before.get(k, 0.)) + profile.duration[i, k]
        if serial or finish < sched.finish[blocker]:
            fast.append((finish, profile.price[i, k], k))
    if not fast:
        return None
    finish, _, dest = _pick(fast, rng)
    changes = {i: _replace(sol, blocker, dest)}

    # For a single copy, reserve an optimistic retry in the ranking only.
    # A faster upstream commit can buy time for a cheaper downstream host.
    gain = profile.duration[blocker] if serial else sched.finish[blocker] - finish
    release = max(0., sched.start[child] - gain)
    retry = (profile.lower[j, profile.recovery[j][0]]
             if not sol.is_active(j) and profile.recovery[j] else 0.)
    downstream = max(0., sched.cmax - sched.finish[child] - sched.sched_slack.get(j, 0.))
    latest = inst.deadline - retry - downstream
    cheap = []
    for k in _hosts(profile, sol, child):
        if profile.price[j, k] >= profile.price[child]:
            continue
        end = max(release, free.get(k, 0.), finish if k == dest else 0.) + profile.duration[j, k]
        cheap.append((max(0., end - latest), profile.price[j, k], end, k))
    if cheap:
        *_, k = _pick(cheap, rng)
        trial = profile.trial(sol, {**changes, j: _replace(sol, child, k)})
        if trial is not None:
            return trial
    return profile.trial(sol, changes)
