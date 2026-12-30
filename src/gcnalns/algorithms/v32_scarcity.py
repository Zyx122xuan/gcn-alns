"""Move a task to one copy while freeing a scarce F4.2 retry destination.

The scores below guide a bounded proposal only. They neither reserve a host
in the returned deployment nor override the verifier's actual retry choice.
"""
from __future__ import annotations

from itertools import combinations
from math import fsum

from ..core.dag import schedule_order
from ..core.model import Solution
from ..core.resources_f4 import fits_f4
from ..core.schedule_eval import ScheduleResult
from .v32_profile import RecoveryProfile


def _sites(profile, sol, task):
    """Rank a few retry hosts by the static work remaining after the move."""
    sites = []
    for k in profile.recovery[task][:4]:
        others = [i for i, hosts in sol.placement.items() if i != task and k in hosts]
        blocker = max(others, key=lambda i: profile.duration[i, k], default=None)
        if blocker is not None:
            others.remove(blocker)
        if not fits_f4(profile.inst, k, [*others, task]):
            continue
        load = fsum(profile.duration[i, k] for i in others)
        score = (profile.cfg["rec_cost"]["theta3"] * profile.duration[task, k]
                 + profile.cfg["f4"]["recovery_load_weight"] * load)
        sites.append((score, k, blocker))
    return sorted(sites)


def _shortlist(profile, sol, sched, i, reserve, pair, excluded, order, rng):
    """Fast slots, affordable slots, retained hosts and one random alternative."""
    nodes = profile.inst.continuum.nodes
    ready = min(sched.start[i, k] for k in sol.placement[i])
    busy = {}
    for j in order:
        if j == i:
            break
        if j not in excluded:
            for k in sol.placement[j]:
                busy[k] = sched.finish[j, k]
    finish = {k: max(ready, busy.get(k, 0.)) + profile.duration[i, k]
              for k in profile.hosts[i]
              if k != reserve and (pair or profile.allowed_single(i, k))}
    if not finish:
        return {}
    fast = sorted(finish, key=finish.get)
    latest = profile.inst.deadline - sched.cmax + sched.sched_lft[i]
    cheap = sorted(finish, key=lambda k: (max(0., finish[k] - latest), profile.price[i, k]))
    pool = fast[:4] + cheap[:2] + sol.placement[i] + [fast[int(rng.integers(len(fast)))]]
    if pair:
        # The fastest few machines may all belong to a single domain.
        other = [k for k in fast if nodes[k].fault_domain != nodes[fast[0]].fault_domain]
        pool.extend(other[:1])
    return {k: finish[k] for k in pool if k in finish}


def _choices(profile, sol, sched, task, reserve, blocker, order, rng):
    """Estimate changes to deadline slack, handover skew and compute price."""
    inst = profile.inst
    retry = profile.lower[task, reserve]
    slack = inst.deadline - sched.cmax
    target_due = slack + sched.sched_lft[task] - retry
    removed = {task, blocker}
    primary = _shortlist(profile, sol, sched, task, reserve, False, removed, order, rng)
    if not primary:
        return
    if blocker is None:
        for k, end in primary.items():
            yield max(0., end - target_due), profile.price[task, k], {task: [k]}
        return

    pair = len(sol.placement[blocker]) == 2
    ends = _shortlist(profile, sol, sched, blocker, reserve, pair, removed, order, rng)
    replacements = combinations(ends, 2) if pair else ((k,) for k in ends)
    # Only propagate a shift along dependencies leading to the target.
    ancestors = {task}
    for i in reversed(order):
        if i in ancestors:
            ancestors.update(inst.workflow.predecessors(i))
    earlier = order.index(blocker) < order.index(task)
    for hosts in replacements:
        if pair and (inst.continuum.nodes[hosts[0]].fault_domain ==
                     inst.continuum.nodes[hosts[1]].fault_domain):
            continue
        early, late = min(ends[k] for k in hosts), max(ends[k] for k in hosts)
        penalty = (max(0., early - sched.sched_lft[blocker] - slack)
                   + max(0., late - early - inst.recovery_window))
        shift = max(0., early - sched.eff_finish[blocker]) if blocker in ancestors else 0.
        price = sum(profile.price[blocker, k] for k in hosts)
        for k, end in primary.items():
            if earlier and k in hosts:
                end = max(end + shift, ends[k] + profile.duration[task, k])
            else:
                end += shift
            yield (penalty + max(0., end - target_due), price + profile.price[task, k],
                   {task: [k], blocker: list(hosts)})


def scarcity_move(profile: RecoveryProfile, sol: Solution, sched: ScheduleResult, rng,
                  *, focus: int | None = None) -> Solution | None:
    """Relocate the largest static load on a promising retry host, if any."""
    def priority(i):
        return (len(profile.recovery[i]), -len(sol.placement[i]),
                -sum(profile.price[i, k] for k in sol.placement[i]))

    if focus is None:
        targets = sorted((i for i in sol.placement if i not in profile.mandatory
                          and profile.recovery[i]), key=priority)
        if not targets:
            return None
        focus = targets[0] if rng.random() < .7 else targets[int(rng.integers(min(3, len(targets))))]
    if focus not in sol.placement or focus in profile.mandatory:
        return None
    order = schedule_order(profile.inst.workflow, profile.cfg)
    sites = _sites(profile, sol, focus)
    if len(sites) > 1 and rng.random() < .25:
        sites[0], sites[1] = sites[1], sites[0]
    for _, reserve, blocker in sites[:2]:
        choices = sorted(_choices(profile, sol, sched, focus, reserve, blocker, order, rng),
                         key=lambda entry: entry[:2])
        if len(choices) > 1 and rng.random() < .3:
            j = int(rng.integers(min(4, len(choices))))
            choices[0], choices[j] = choices[j], choices[0]
        for _, _, changes in choices[:4]:
            trial = profile.trial(sol, changes)
            if trial is not None:
                return trial
    return None
