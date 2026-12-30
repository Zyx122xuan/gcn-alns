"""Critical-time recovery models adapted from the Task T replay.

Select ``recovery.model: f2`` or ``recovery.model: f3``. The default model is unchanged.

A fault object is a deployed task copy, a node, or the transfer that feeds an effective
consumer copy. simulate(...) returns the largest post-fault makespan over the critical times
of that object:
  task copy  just before it finishes (all of its work is lost);
  node       worst over local finishes and global starts through the last local finish;
  link       when the transfer would have completed.
What the fault cannot change is kept. At fault time t:
  * a copy on a healthy node that has started keeps its start and finish;
  * a copy on the failed node survives only if it finished before t, and its output stays readable;
  * every other copy is rescheduled in the fixed task order behind the kept copies of its node.
Data are read from the copy that delivers first, as in compute_schedule, so a replay without a
fault returns the base schedule. If the copy a consumer was reading from is lost, a surviving copy
serves it no earlier than t + detect + switch + sync. A task without a surviving copy is recomputed
on the node of lowest RecCost, no earlier than t + detect + replan.

F3 additionally stops all new task starts during detection, even at t=0.
When recovery selects a new host, each positive-size remote input starts
transmission no earlier than the placement decision. Local producers and
inputs already at the original host remain usable. There is no speculative
prefetch to new hosts or cache reuse across different dependency edges.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from copy import deepcopy

from ..config import Config
from .dag import schedule_order
from .schedule_eval import exec_time, require_utilization

INF, EPS = float("inf"), 1e-9


def with_f2(cfg):
    """Copy of a configuration with this model switched on."""
    data = deepcopy(cfg.data)
    data["recovery"]["model"] = "f2"
    return Config(data)


def with_f3(cfg):
    """Enable F3 timing on a copy, leaving capacity and billing settings untouched."""
    data = deepcopy(cfg.data)
    data["recovery"]["model"] = "f3"
    return Config(data)


def valid_structure(inst, sol, cfg):
    """Structural hard constraints, before comparing objectives or retaining events."""
    tasks, nodes = inst.workflow.tasks, inst.continuum.nodes
    if sol.placement.keys() != tasks.keys() or sol.mode.keys() != tasks.keys():
        return False
    limit = int(cfg.get("alns.m_max", 2))
    for i, ks in sol.placement.items():
        if (not 1 <= len(ks) <= limit or sol.mode[i] is not (len(ks)>1)
                or any(k not in nodes for k in ks)
                or len({nodes[k].fault_domain for k in ks}) != len(ks)):
            return False
    if sol.order:
        from ..algorithms.base import topo_node_order
        if sol.order != topo_node_order(inst, sol, cfg):
            return False
    return True


class Context:
    """Everything about one deployment that does not depend on the fault."""

    def __init__(self, inst, sol, base, fac, cfg, plan=None):
        if cfg.get("recovery.model") == "f4":
            raise ValueError("Use recovery_f4.Replay for F4 scenarios")
        require_utilization(inst, cfg)
        # plan = (instance, links) used to choose recovery nodes. Robustness runs pass the nominal
        # ones, so that the choice cannot see the perturbed times.
        self.plan_inst, self.plan_fac = plan or (inst, fac)
        wf, self.nodes = inst.workflow, inst.continuum.nodes
        self.inst, self.sol, self.base, self.fac = inst, sol, base, fac
        self.order = schedule_order(wf, cfg)
        self.pred = {i: [] for i in self.order}
        for i, j in dict.fromkeys(map(tuple, wf.edges)):
            self.pred[j].append((i, wf.data.get((i, j), 0.0)))
        self.rc, self.w = cfg["recovery"], cfg["rec_cost"]
        self.f3 = self.rc.get("model") == "f3"
        self.copies = {i: list(sol.replicas(i)) for i in self.order}
        self.hosted = {}
        self.cpu, self.mem = dict.fromkeys(self.nodes, 0.0), dict.fromkeys(self.nodes, 0.0)
        self.src = {}
        for i in self.order:
            for k in self.copies[i]:
                self.hosted.setdefault(k, []).append(i)
                self.cpu[k] += wf.tasks[i].resource
                self.mem[k] += wf.tasks[i].mem
                for p, d in self.pred[i]:
                    self.src[i, k, p] = (base.input_sources[p, i, k] if base.input_sources is not None
                        else min(self.copies[p], key=lambda q: base.finish[p, q]+fac.comm_delay(q, k, d)))
        self.static = {}
        # Used only by replay_fast. Copies on one node have the same rank order and start order.
        self.rank = {i: r for r, i in enumerate(self.order)}
        if self.f3:
            # A detection pause can affect even tasks *before* the failed task
            # in the priority order, on machines unrelated to the recovery.
            events = sorted((s, self.rank[i]) for (i, _), s in base.start.items())
            self.start_times = [s for s, _ in events]
            self.start_ranks = [r for _, r in events]
        self.run = {(i, k): exec_time(inst, i, k) for i in self.order for k in self.copies[i]}
        self.ranks = {k: [self.rank[i] for i in v] for k, v in self.hosted.items()}
        self.starts = {k: [base.start[i, k] for i in v] for k, v in self.hosted.items()}
        self.done = {i: {k: base.finish[i, k] for k in self.copies[i]} for i in self.order}
        self.ends = sorted(((min(v.values()), i) for i, v in self.done.items()), reverse=True)
        self.ranked = {}
        # If two distinct grid boundaries are indistinguishable under EPS,
        # the real-arithmetic interval argument cannot be used as is.
        self.near_ties = None

    def static_cost(self, i):
        if i not in self.static:
            out, w, h = {}, self.w, self.plan_inst.workflow.tasks[i].criticality
            for k, n in self.plan_inst.continuum.nodes.items():
                run = exec_time(self.plan_inst, i, k)
                out[k] = (w["theta1"]*n.queue_wait+w["theta3"]*run+w["theta5"]*n.cost_coef*run
                          + w["theta4"]*h*(1.0-math.exp(-n.failure_rate*run)))
            self.static[i] = out
        return self.static[i]


def replay(c, t, *, copy=None, node=None, link=None):
    """Makespan after one fault at time t, taken as the limit from the left."""
    base, fac, nodes, rc = c.base, c.fac, c.nodes, c.rc
    switch = t+rc["delta_detect"]+rc["delta_switch"]+rc["delta_sync"]
    replan = t+rc["delta_detect"]+rc["delta_replan"]
    pause = c.f3 and (copy is not None or node is not None or link is not None)
    resume = t+rc["delta_detect"] if pause else 0.0
    fin, lost, free = {}, set(), dict.fromkeys(nodes, 0.0)
    todo = []
    for i in c.order:
        keep = {}
        for k in c.copies[i]:
            s, f = base.start[i, k], base.finish[i, k]
            if (i, k) == copy or (k == node and f >= t-EPS):
                lost.add((i, k))
                if k != node:
                    free[k] = max(free[k], t)
            elif s < t-EPS and (link is None or (i, k) != link[1:]):
                keep[k] = f
                free[k] = max(free[k], f)
            else:
                todo.append((i, k))
        fin[i] = keep
    pending = {}
    for i, k in todo:
        pending.setdefault(i, []).append(k)
    cpu, mem = {}, {}
    cmax = 0.0

    def ready(i, k, moved):
        at = 0.0
        for p, d in c.pred[i]:
            if link == (p, i, k):
                a = t+rc["delta_link_rec"]+fac.comm_delay(c.src[i, k, p], k, d)
            elif c.f3 and moved and d > 0 and k not in c.copies[i]:
                # Apply the send bound to each remote producer before choosing
                # the first arrival. A local copy need not be sent at all.
                a = min((max(f, replan) if q != k else f)+fac.comm_delay(q, k, d)
                        for q, f in fin[p].items())
            else:
                # floor only when the copy this consumer was reading from is gone
                floor = switch if (not moved and (p, c.src[i, k, p]) in lost
                                   and p not in recovered) else 0.0
                a = min(max(f, floor)+fac.comm_delay(q, k, d) for q, f in fin[p].items())
            at = max(at, a)
        return at

    recovered = set()
    for i in c.order:
        for k in pending.get(i, ()):
            s = max(free[k], ready(i, k, False), resume)
            fin[i][k] = free[k] = s+exec_time(c.inst, i, k)
        if not fin[i]:
            task, static = c.inst.workflow.tasks[i], c.static_cost(i)
            banned = ({nodes[k].fault_domain for k in c.copies[i]} if len(c.copies[i]) > 1 else ())
            best, kp = INF, None
            for k, n in nodes.items():
                if (static[k] >= best or k == node or n.fault_domain in banned
                        or c.cpu[k]+cpu.get(k, 0.0)+task.resource > n.res_cpu+EPS
                        or c.mem[k]+mem.get(k, 0.0)+task.mem > n.res_mem+EPS):
                    continue
                v = static[k]+c.w["theta2"]*sum(
                    min(c.plan_fac.comm_delay(q, k, d) for q in fin[p]) for p, d in c.pred[i])
                if v < best:
                    best, kp = v, k
            if kp is None:
                return INF
            s = max(free[kp], ready(i, kp, True), replan)
            fin[i][kp] = free[kp] = s+nodes[kp].queue_wait+exec_time(c.inst, i, kp)
            cpu[kp] = cpu.get(kp, 0.0)+task.resource
            mem[kp] = mem.get(kp, 0.0)+task.mem
            recovered.add(i)
        end = min(fin[i].values())
        if i not in recovered and (i, base.eff_node[i]) in lost:
            end = max(end, switch)
        cmax = max(cmax, end)
    return cmax


def replay_fast(c, t, *, copy=None, node=None, link=None, targets=None):
    """Bitwise the same result as replay. Entries the fault cannot reach keep their base values.

    A node is clean while its queue still follows the base schedule and dirty otherwise."""
    base, fac, nodes, rc = c.base, c.fac, c.nodes, c.rc
    bs, bf, run, src, order, cut = base.start, base.finish, c.run, c.src, c.order, t-EPS
    switch = t+rc["delta_detect"]+rc["delta_switch"]+rc["delta_sync"]
    replan = t+rc["delta_detect"]+rc["delta_replan"]
    if copy is not None:
        lost, first = {copy}, c.rank[copy[0]]
    elif node is not None:
        lost = {(i, node) for i in c.hosted[node] if bf[i, node] >= cut}
        first = min(c.rank[i] for i, _ in lost) if lost else len(order)
    elif link is not None:
        lost, first = set(), c.rank[link[1]]
    else:
        return base.cmax
    resume = t+rc["delta_detect"] if c.f3 else 0.0
    if c.f3:
        # Only starts in [cut, resume) are delayed directly. Changes then
        # propagate to later tasks by dependency or by the local queue.
        left = bisect_left(c.start_times, cut)
        right = bisect_left(c.start_times, resume)
        if left < right:
            first = min(first, min(c.start_ranks[left:right]))
    fin, recovered, free, cpu, mem, cmax = {}, set(), {}, {}, {}, 0.0

    def tail(k, r):
        """Time node k is free for the task of rank r."""
        if k in free:
            return free[k]
        host = c.hosted.get(k)
        if not host:
            return 0.0
        n = max(bisect_left(c.ranks[k], r), bisect_left(c.starts[k], cut))
        return bf[host[n-1], k] if n else 0.0

    def ready(i, k, moved):
        at = 0.0
        for p, d in c.pred[i]:
            if link == (p, i, k):
                a = t+rc["delta_link_rec"]+fac.comm_delay(src[i, k, p], k, d)
            elif c.f3 and moved and d > 0 and k not in c.copies[i]:
                a = min((max(f, replan) if q != k else f)+fac.comm_delay(q, k, d)
                        for q, f in (fin[p] if p in fin else c.done[p]).items())
            else:
                floor = switch if (not moved and p in fin and p not in recovered
                                   and (p, src[i, k, p]) in lost) else 0.0
                a = min(max(f, floor)+fac.comm_delay(q, k, d)
                        for q, f in (fin[p] if p in fin else c.done[p]).items())
            if a > at:
                at = a
        return at

    for r in range(first, len(order)):
        i = order[r]
        reached = link is not None and link[1] == i
        for p, _ in c.pred[i]:
            if p in fin:
                reached = True
                break
        out, changed = {}, False
        for k in c.copies[i]:
            if (i, k) in lost:
                changed = True
                if k != node:
                    free[k] = max(t, tail(k, r))
            elif (bs[i, k] < cut and (link is None or (i, k) != link[1:])
                  or not reached and k not in free and bs[i, k] >= resume):
                out[k] = bf[i, k]
            else:
                f = max(tail(k, r), ready(i, k, False), resume)+run[i, k]
                out[k] = f
                if f == bf[i, k]:
                    free.pop(k, None)
                else:
                    free[k], changed = f, True
        if not out:
            task = c.inst.workflow.tasks[i]
            if i not in c.ranked:
                static = c.static_cost(i)
                c.ranked[i] = sorted((v, n, k) for n, (k, v) in enumerate(static.items()))
            banned = ({nodes[k].fault_domain for k in c.copies[i]} if len(c.copies[i]) > 1 else ())
            sources = [((fin[p] if p in fin else c.done[p]), d) for p, d in c.pred[i]]
            best, kp = (INF, -1), None
            for v, pos, k in c.ranked[i]:
                if v > best[0]:
                    break
                n = nodes[k]
                if (k == node or n.fault_domain in banned
                        or c.cpu[k]+cpu.get(k, 0.0)+task.resource > n.res_cpu+EPS
                        or c.mem[k]+mem.get(k, 0.0)+task.mem > n.res_mem+EPS):
                    continue
                key = v+c.w["theta2"]*sum(min(c.plan_fac.comm_delay(q, k, d) for q in s)
                                          for s, d in sources), pos
                if key < best:
                    best, kp = key, k
            if kp is None:
                return INF
            if targets is not None:
                targets.add(kp)
            s = max(tail(kp, r), ready(i, kp, True), replan)
            out[kp] = free[kp] = s+nodes[kp].queue_wait+exec_time(c.inst, i, kp)
            cpu[kp] = cpu.get(kp, 0.0)+task.resource
            mem[kp] = mem.get(kp, 0.0)+task.mem
            recovered.add(i)
        if changed:
            fin[i] = out
            end = min(out.values())
            if i not in recovered and (i, base.eff_node[i]) in lost:
                end = max(end, switch)
            cmax = max(cmax, end)
    return max(cmax, next((e for e, i in c.ends if i not in fin), 0.0))


def times(c, fault):
    """F1 lower bound, never sufficient to certify the deployment."""
    return sorted({c.base.finish[i, fault.k] for i in c.hosted[fault.k]})


def grid(c, k):
    local = {c.base.finish[i, k] for i in c.hosted[k]}
    last = max(local)
    return sorted(local | {0.0} | {s for s in c.base.start.values() if s <= last + EPS})


def simulate_all_times(c, k, replay=replay_fast):
    """Unpruned critical-time grid including time zero."""
    return max(replay(c, t, node=k) for t in grid(c, k))


def _screen_node(c, f, stop=None):
    if c.f3:
        # The global dispatch pause invalidates F2's destination-only pruning.
        # Test zero first for early rejection, then cover the entire grid.
        return replay_fast(c, 0., node=f.k), grid(c, f.k)[1:]
    # F2: Between consecutive host finishes, the identities of the lost copies,
    # surviving locations and RecCost placements are constant. Only freezing
    # a job on a recovery destination can change the insertion queue. A
    # nominally started job elsewhere only used data already produced, and
    # all its local predecessors have already started. Omitting its freeze
    # leaves it unchanged by induction in rank order. The remaining end times
    # are nondecreasing between queue changes. See F2_ZH.md.
    k, dest, peak = f.k, set(), 0.
    local = times(c, f)
    for t in local:
        peak = max(peak, replay_fast(c, t, node=k, targets=dest))
        if stop is not None and stop(peak):
            return peak, ()
    if math.isinf(peak):
        return peak, ()
    if c.near_ties is None:
        boundaries = sorted({0.} | set(c.base.start.values()) | set(c.base.finish.values()))
        c.near_ties = any(a >= b-EPS for a, b in zip(boundaries, boundaries[1:]))
    if c.near_ties:
        return peak, sorted(set(grid(c, k)).difference(local))
    last = local[-1]
    starts = {s for q in dest for s in c.starts.get(q, ()) if s <= last+EPS}
    # Guard the two horizon boundaries and near-ties under EPS comparison.
    starts.add(0.)
    starts.update(s for s in c.base.start.values() if last < s <= last+EPS)
    return peak, sorted(starts.difference(local))


def _finish_node(c, k, peak, extra, stop=None):
    for t in extra:
        peak = max(peak, replay_fast(c, t, node=k))
        if stop is not None and stop(peak):
            break
    return peak


def simulate(c, fault, replay=replay_fast):
    b = c.base
    if fault.kind == "task":
        return replay(c, b.finish[fault.i, fault.k], copy=(fault.i, fault.k))
    if fault.kind == "node":
        if replay is not replay_fast:
            return simulate_all_times(c, fault.k, replay)
        peak, extra = _screen_node(c, fault)
        return _finish_node(c, fault.k, peak, extra)
    if fault.kind == "link":
        d = next(d for p, d in c.pred[fault.j] if p == fault.i)
        q = c.src[fault.j, fault.l, fault.i]
        if q != fault.k or q == fault.l:
            raise ValueError(f"{'F3' if c.f3 else 'F2'} link does not match the actual remote source")
        return replay(c, b.finish[fault.i, q]+c.fac.comm_delay(q, fault.l, d),
                      link=(fault.i, fault.j, fault.l))
    raise ValueError(fault.kind)


def simulate_fault(inst, sol, base, fault, fac, cfg, ablation=None):
    """No caching on base or solution. Changes to L/T cannot read stale state."""
    if not (ablation or {}).get("dynamic_resched", True):
        raise ValueError(f"{cfg.get('recovery.model', 'f2').upper()} has no local-recovery ablation")
    return simulate(Context(inst, sol, base, fac, cfg), fault)


def all_ends(inst, sol, base, factory, cfg, faults, pool, r_eff, *, reference=False):
    """Pool witnesses, initial node/task/link checks, then remaining events.
    Only a feasibility-only caller supplies a pool and may receive None.
    The successful result is always complete, with one worst time per object.
    """
    from .verify_v11 import priority, scenario_key
    c = Context(inst, sol, base, factory, cfg)
    if reference:
        return [simulate(c, f, replay) for f in faults]
    ends, pending = [None]*len(faults), []
    # Keep screening and final acceptance identical even at an FP boundary.
    stop = (lambda end: max(0., end-base.cmax) > r_eff+EPS) if pool is not None else None

    def reject(f, end):
        if stop is None or not stop(end):
            return False
        key = scenario_key(sol, f)
        pool[key] = None
        pool.move_to_end(key, last=False)
        return True

    for pos in priority(sol, faults, pool):
        f = faults[pos]
        if f.kind == "node":
            end, extra = _screen_node(c, f, stop)
            if reject(f, end):
                return None
            if extra:
                if pool and scenario_key(sol, f) in pool:
                    end = _finish_node(c, f.k, end, extra, stop)
                else:
                    pending.append((pos,extra))
        else:
            end = simulate(c, f)
        if reject(f, end):
            return None
        ends[pos] = end
    for pos,extra in pending:
        f = faults[pos]
        ends[pos] = _finish_node(c, f.k, ends[pos], extra, stop)
        if reject(f, ends[pos]):
            return None
    return ends
