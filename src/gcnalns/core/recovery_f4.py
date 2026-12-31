"""F4 single-fault verification with durable outputs and delayed detection.

Full reports evaluate both one-sided limits. F4.2 screening only needs
right endpoints from the left and the node pre-dispatch event. Completion, task
delay, resumption and result wait can have different witnesses. F4.2
bounds the extra time to the first committed result of an interrupted
task. F4.3 keeps this clock and adds file boundaries to external reads.
See docs/MODEL_F42_ZH.md and docs/MODEL_F43_ZH.md.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from itertools import accumulate
import math
from weakref import proxy

from ..config import F4_HOST_REVISIONS, external_retry
from .dag import schedule_order
from .f4_io import read_io, upload_seconds, write_io
from .fault_set import Fault, build_fault_set
from .fast_f42 import Incremental
from .protection import check_protection_policy
from .recovery import RecoveryResult
from .recovery_ct import valid_structure
from .resources_f4 import fits_f4
from .schedule_eval import (check_resource_feasibility, compute_schedule,
                            exec_time, require_utilization)
from .verify_v11 import Rejected, scenario_key

EPS = 1e-9
INF = math.inf


@dataclass
class F4Result(RecoveryResult):
    # r_max, per_fault and by_kind always refer to the constrained clock.
    # worst_delay is the workflow makespan increase, even under F4.2.
    worst_delay: float = 0.
    worst_resumption: float = 0.
    worst_result_wait: float = 0.
    events: int = 0
    witnesses: dict = field(default_factory=dict)
    screened: bool = False  # one-sided D/W peaks only, never a diagnostic report
    external_retry: str = "request"

    def rejection(self):
        """Keep the retry policy even on a negative, early-exit certificate."""
        rejected = Rejected()
        rejected.external_retry = self.external_retry
        return rejected


@dataclass(frozen=True)
class Outcome:
    end: float
    resume: float
    result_wait: float
    task_delay: float = 0.
    delay_task: int | None = None


@dataclass
class _FileBatch:
    """One external request. Only a full report needs all its prefix times."""

    layer: str
    node: int
    files: list[int]
    end: float
    ends: list[float] | None = None
    largest: tuple[float, int] | None = None

    def boundaries(self, read):
        if self.ends is None:
            self.ends = [read(self.layer, self.node, n / 1e6) for n in accumulate(self.files)]
        return self.ends

    def largest_end(self, read):
        # Avoid building hundreds of prefix times on the screening path.
        if self.largest is None:
            size = max(self.files)
            prefix = sum(self.files[:self.files.index(size) + 1])
            self.largest = read(self.layer, self.node, prefix / 1e6), size
        return self.largest[0]

    def retry(self, read, t, right, wait):
        if not right and self.largest is not None and t == self.largest[0]:
            boundary, size = self.largest
        else:
            ends = self.boundaries(read)
            j = (bisect_right if right else bisect_left)(ends, t)
            boundary, size = ends[j], self.files[j]
        mb = size / 1e6
        # t + wait + r_j + (z - b_j), grouped so equal file sizes
        # give bit-identical peaks in any order. Guard against a sub-ulp
        # speedup at a left endpoint if both wait and latency are zero.
        peak = self.end + (wait + read(self.layer, self.node, mb))
        return max(self.end, peak - (boundary - t)), mb


class Replay:
    """Context and deterministic, placement-local caches for a single plan."""

    def __init__(self, inst, sol, sched, cfg):
        require_utilization(inst, cfg)
        if cfg.get("recovery.model") != "f4" or cfg.get("cost.communication_billing") != "durable":
            raise ValueError("Use the complete F4 profile")
        self.inst, self.sol, self.b, self.cfg = inst, sol, sched, cfg
        self.nodes, self.rc = inst.continuum.nodes, cfg["recovery"]
        for name in ("delta_detect", "delta_link_rec", "delta_switch", "delta_sync", "delta_replan"):
            if not math.isfinite(self.rc[name]) or self.rc[name] < 0:
                raise ValueError(f"Invalid {name} in F4")
        wf = inst.workflow
        self.order = schedule_order(wf, cfg)
        self.pred = {i: [(p, wf.data.get((p, i), 0.)) for p in wf.predecessors(i)]
                     for i in self.order}
        self.hosted = {}
        self.external = {}
        self.batches = {} if external_retry(cfg) == "file" else None
        for i in self.order:
            self.external[i] = [(row["layer"], row["mb"]) for row in
                                inst.meta["f4"]["external"].get(str(i), ())]
            for k in sol.placement[i]:
                self.hosted.setdefault(k, []).append(i)
        self.shifted = {s - self.rc["delta_detect"] for s in sched.start.values()}
        self.reads, self.durations, self.candidates = {}, {}, {}
        self.host_io = cfg.get("f4.revision") in F4_HOST_REVISIONS
        self.bound_task_delay = cfg.get("f4.revision") == "4.2"
        self.load_weight = cfg["f4"]["recovery_load_weight"] if self.host_io else 0.
        if not math.isfinite(self.load_weight) or self.load_weight < 0:
            raise ValueError("Invalid recovery_load_weight")
        # Nominal slot occupation is independent of fault time. Never use
        # a moving queue tail in RecCost, even though it does delay startup.
        self.planned_load = {k: math.fsum(self.duration(i, k) for i in tasks)
                             for k, tasks in self.hosted.items()} if self.host_io else {}

    def window_value(self, event: Outcome) -> float:
        """Single definition shared by full checks, early rejection and feedback."""
        return event.task_delay if self.bound_task_delay else event.resume

    def read(self, layer, k, size, q=None):
        # Under F4.1 and F4.2, a device input from a producer resides at the edge
        # unless we can use its local copy. Device capture is a different route.
        key = layer, self.nodes[k].layer, size, q is None, q == k
        if key not in self.reads:
            self.reads[key] = read_io(self.inst, layer, k, size, self.cfg, source_node=q).seconds
        return self.reads[key]

    def duration(self, i, k):
        if (i, k) not in self.durations:
            self.durations[i, k] = (exec_time(self.inst, i, k)
                                    + write_io(self.inst, i, k, self.cfg).seconds)
        return self.durations[i, k]

    def read_interval(self, f):
        """Fault window of a read request or the network phase of an upload."""
        if f.kind == "upload":
            start = self.b.start[f.i, f.k] + exec_time(self.inst, f.i, f.k)
            duration = upload_seconds(self.inst, f.i, f.k, self.cfg)
            if duration <= 0:
                raise ValueError("No interruptible device upload for this copy")
            return start, start + duration
        if f.kind == "external":
            layer, mb = self.external[f.j][f.i]
            return 0., self.read(layer, f.l, mb)
        if f.kind != "link":
            raise ValueError(f"Unsupported F4 fault: {f.kind}")
        start = self.b.finish[f.i, f.k]
        mb = self.inst.workflow.data[f.i, f.j]
        return start, start + self.read(self.nodes[f.k].layer, f.l, mb, f.k)

    def file_batch(self, f):
        if self.batches is None or f.kind != "external":
            return None
        if f not in self.batches:
            item = self.inst.meta["f4"]["external"][str(f.j)][f.i]
            files = item.get("files_bytes")
            self.batches[f] = (_FileBatch(item["layer"], f.l, files, self.read_interval(f)[1])
                               if files else None)
        return self.batches[f]

    def grid(self, f: Fault):
        """Yield (time, right_limit). No epsilon shift or time discretization."""
        b = self.b
        cuts = set(self.shifted)
        if f.kind == "node":
            lo = 0.
            hi = max(b.finish[i, f.k] for i in self.hosted[f.k])
            for i in self.hosted[f.k]:
                cuts.update((b.start[i, f.k], b.finish[i, f.k], b.eff_finish[i]))
            # Failure at time zero before any initial dispatch.
            yield 0., False
        elif f.kind == "task":
            lo, hi = b.start[f.i, f.k], b.finish[f.i, f.k]
            cuts.add(b.eff_finish[f.i])
        else:
            lo, hi = self.read_interval(f)
            batch = self.file_batch(f)
            if batch is not None:
                cuts.update(batch.boundaries(self.read))
            if self.bound_task_delay and f.kind == "upload":
                # A different copy can commit inside this upload window.
                cuts.add(b.eff_finish[f.i])
        cuts.update((lo, hi))
        for t in sorted(x for x in cuts if lo <= x <= hi):
            if lo < t:
                yield t, False
            if t < hi:
                yield t, True

    def ranked(self, i, finish, assigned=None):
        """Cache only static scores. Earlier retries belong to this replay alone."""
        sources = tuple(tuple(finish[p]) for p, _ in self.pred[i])
        key = i, sources
        if key not in self.candidates:
            w, task = self.cfg["rec_cost"], self.inst.workflow.tasks[i]

            def score(k):
                node = self.nodes[k]
                run = exec_time(self.inst, i, k)
                reads = sum(self.read(layer, k, size) for layer, size in self.external[i])
                for p, size in self.pred[i]:
                    reads += min(self.read(self.nodes[q].layer, k, size, q) for q in finish[p])
                risk = task.criticality * (1. - math.exp(-node.failure_rate * run))
                return (w["theta2"] * reads + w["theta3"] * self.duration(i, k)
                        + w["theta4"] * risk + w["theta5"] * node.cost_coef * run
                        + self.load_weight * self.planned_load.get(k, 0.))

            scores = {k: score(k) for k in self.nodes}
            self.candidates[key] = scores, sorted(scores, key=lambda k: (scores[k], k))
        scores, priority = self.candidates[key]
        if not assigned or not self.load_weight:
            return priority
        return sorted(priority, key=lambda k: (scores[k] + self.load_weight * assigned.get(k, 0.), k))

    def at(self, f: Fault, t: float, right: bool = False, *, trace=None) -> Outcome:
        """Replay at t- or t+. An optional trace exposes queue/commit history."""
        b, nodes, rc = self.b, self.nodes, self.rc
        dead = f.k if f.kind == "node" else None
        hit = (f.i, f.k) if f.kind == "task" else None
        link = f.kind in ("link", "external")
        target = (f.j, f.l) if link else None
        upload = (f.i, f.k) if f.kind == "upload" else None
        td = t + rc["delta_detect"]
        tr = td + rc["delta_replan"]
        ts = td + rc["delta_switch"] + rc["delta_sync"]

        def before(x):
            return x <= t if right else x < t

        retry = resume = wait = task_delay = 0.
        retry_mb = None
        delay_task = None
        if link or upload is not None:
            a, z = self.read_interval(f)
            retry_after = rc["delta_detect"] + rc["delta_link_rec"]
            batch = self.file_batch(f)
            if batch is not None:
                retry, retry_mb = batch.retry(self.read, t, right, retry_after)
            else:
                transfer = (write_io(self.inst, f.i, f.k, self.cfg).seconds
                            if upload is not None else z - a)
                retry = t + (retry_after + transfer)
                # Only F4 and F4.1 constrain a read request's own resumption.
                if not self.bound_task_delay:
                    resume, wait = retry_after, retry_after + transfer

        # Until detection, a worker follows the old queue, waiting at the
        # first missing nominal input. A failed process blocks its worker.
        lost, blocked, frozen, interrupted = set(), set(), set(), set()
        start, finish, tail = {}, {i: {} for i in self.order}, {}
        for i in self.order:
            for k in self.sol.placement[i]:
                pair = i, k
                if pair == hit or (k == dead and not before(b.finish[pair])):
                    lost.add(pair)
                    blocked.add(k)
                    if before(b.start[pair]) and not before(b.eff_finish[i]):
                        interrupted.add(i)
                    continue
                if pair == upload:
                    # This worker retains the computed bytes and the slot.
                    # No consumer may use the unconfirmed nominal result.
                    if self.bound_task_delay and not before(b.eff_finish[i]):
                        interrupted.add(i)
                    frozen.add(pair)
                    blocked.add(k)
                    start[pair] = b.start[pair]
                    finish[i][k] = tail[k] = retry
                    continue
                if (k in blocked or pair == target
                        or not before(b.start[pair] - rc["delta_detect"])
                        or any((p, b.input_sources[p, i, k]) not in frozen
                               or (p, b.input_sources[p, i, k]) == upload for p, _ in self.pred[i])):
                    blocked.add(k)
                    continue
                frozen.add(pair)
                start[pair] = b.start[pair]
                finish[i][k] = tail[k] = b.finish[pair]

        recovery_reads = []

        def record_read(layer, k, size, q=None):
            if trace is not None:
                recovery_reads.append((layer, k, size, q) if self.host_io else (layer, k, size))

        def ready(i, k, moved):
            # Restarted copies reread all inputs after assignment, even on
            # the original machine. Healthy copies retain authorized reads.
            bound = tr if moved else td
            for a, (layer, size) in enumerate(self.external[i]):
                if f.kind == "external" and target == (i, k) and f.i == a:
                    arrival = retry
                    record_read(layer, k, size if retry_mb is None else retry_mb)
                else:
                    arrival = (tr if moved else 0.) + self.read(layer, k, size)
                    if moved:
                        record_read(layer, k, size)
                bound = max(bound, arrival)
            for p, size in self.pred[i]:
                if f.kind == "link" and target == (i, k) and f.i == p:
                    arrival = retry
                    record_read(nodes[f.k].layer, k, size, f.k)
                else:
                    source = None if moved else b.input_sources[p, i, k]
                    if moved or (p, source) in lost:
                        gate = tr if moved or p in recovered else ts
                        arrival, sender = min((max(done, gate) + self.read(nodes[q].layer, k, size, q), q)
                                              for q, done in finish[p].items())
                        record_read(nodes[sender].layer, k, size, sender)
                    else:
                        arrival = finish[p][source] + self.read(nodes[source].layer, k, size, source)
                bound = max(bound, arrival)
            return bound

        recovered, extra, assigned = {}, {}, {}
        queue_wait = {}
        end = 0.
        for i in self.order:
            todo = [k for k in self.sol.placement[i] if (i, k) not in lost and (i, k) not in frozen]
            if not finish[i] and not todo:
                for k in self.ranked(i, finish, assigned):
                    if k == dead:
                        continue
                    # A retry reuses an existing resident environment in place.
                    if k not in self.sol.placement[i]:
                        occupied = [*self.hosted.get(k, ()), *extra.get(k, ()), i]
                        if not fits_f4(self.inst, k, occupied):
                            continue
                        extra.setdefault(k, []).append(i)
                    recovered[i] = k
                    if self.load_weight:
                        assigned[k] = assigned.get(k, 0.) + self.duration(i, k)
                    todo.append(k)
                    break
                else:
                    if not self.bound_task_delay:
                        return Outcome(INF, INF, INF)
                    # A failed worker has one serial slot. If its interrupted
                    # job has already been placed, failure to place a later
                    # queued job breaks delivery without changing the W clock.
                    end = INF
                    if i in interrupted:
                        resume = wait = task_delay = INF
                        delay_task = i
                    break
            for k in todo:
                release = ready(i, k, i in recovered)
                s = max(tail.get(k, 0.), release)
                if trace is not None and i in recovered:
                    queue_wait[i] = s - release
                start[i, k] = s
                finish[i][k] = tail[k] = s + self.duration(i, k)
            done = min(finish[i].values())
            end = max(end, done)
            if i in interrupted:
                if self.bound_task_delay:
                    # Both clocks use the logical task's FIRST commit across
                    # replicas, irrespective of which replica failed.
                    delay = max(0., done - b.eff_finish[i])
                    if delay_task is None or delay > task_delay:
                        task_delay, delay_task = delay, i
                if upload is not None:
                    # A healthy copy may commit before retransmission begins.
                    resume = max(resume, min(retry_after, done - t))
                else:
                    first = min(start[i, k] for k in finish[i])
                    restored = first if i in recovered else min(done, max(ts, first))
                    resume = max(resume, restored - t)
                wait = max(wait, done - t)
        if trace is not None:
            trace.update(start=start, finish=finish, frozen=frozen, lost=lost,
                         interrupted=interrupted, recovered=recovered, recovery_reads=recovery_reads)
            if self.host_io:
                trace.update(retry_uploads=[] if upload is None else [upload],
                             recovery_queue_wait=queue_wait, assigned_load=assigned)
        return Outcome(end, resume, wait, task_delay, delay_task)


class FastReplay(Replay):
    """F4.2 sparse replay. Detailed traces always use the reference transition."""

    def __init__(self, inst, sol, sched, cfg):
        super().__init__(inst, sol, sched, cfg)
        self.engine = Incremental(proxy(self), Outcome) if self.bound_task_delay else None

    reference_at = Replay.at

    def at(self, f, t, right=False, *, trace=None):
        if trace is not None or self.engine is None:
            return self.reference_at(f, t, right, trace=trace)
        return self.engine.at(f, t, right)

    def screen_grid(self, f):
        for t in self.engine.right_ends(f):
            yield t, False


def fault_peaks(ctx, fault):
    """Exact D/W feedback. The caller can reuse one index across pool entries."""
    end = peak = 0.
    grid = ctx.screen_grid(fault) if ctx.bound_task_delay else ctx.grid(fault)
    for t, right in grid:
        result = ctx.at(fault, t, right)
        end = max(end, result.end)
        peak = max(peak, ctx.window_value(result))
    return end, peak


def simulate_fault_f4(inst, sol, sched, fault, fac, cfg):
    replay = FastReplay if cfg.get("f4.revision") == "4.2" else Replay
    return fault_peaks(replay(inst, sol, sched, cfg), fault)


def _priority_faults(ctx, faults, pool):
    """Previously failing objects first, then exposed tasks with long work."""
    keys = {key: n for n, key in enumerate(pool or ())}
    b = ctx.b
    def priority(f):
        if f.kind in ("node", "task"):
            key = scenario_key(ctx.sol, f)
            if key in keys:
                return -1, keys[key]
        if f.kind == "task":
            return (0 if len(ctx.sol.placement[f.i]) == 1 else 3,
                    b.start[f.i, f.k] - b.finish[f.i, f.k])
        if f.kind == "node":
            return (1, -len(ctx.hosted[f.k]))
        return (2 if f.kind == "upload" else 4, 0)
    return sorted(faults, key=priority)


def verify_f4(inst, sol, fac, cfg, ablation=None, feasibility_only=False, pool=None, *, fast=True):
    """Rebuild the nominal schedule so a cached F3 timeline can never certify F4."""
    require_utilization(inst, cfg)
    if not (ablation or {}).get("dynamic_resched", True):
        raise ValueError("F4 requires dynamic rescheduling")
    d, w = inst.deadline, inst.recovery_window
    if not (math.isfinite(d) and d > 0 and math.isfinite(w) and w >= 0):
        raise ValueError("Invalid F4 deadline or recovery window")
    r = F4Result(r_eff=w, by_kind={k: [] for k in ("node", "task", "link", "external")},
                 external_retry=external_retry(cfg))
    if cfg.get("f4.revision") in F4_HOST_REVISIONS:
        r.by_kind["upload"] = []
    if (not inst.workflow.tasks or not valid_structure(inst, sol, cfg)
            or not check_protection_policy(inst, sol, ablation, cfg.get("alns.m_max", 2))
            or not check_resource_feasibility(inst, sol)):
        if feasibility_only:
            return r.rejection()
        r.c_base = r.avg_recovery = INF
        r.c_worst = r.r_max = r.worst_resumption = r.worst_result_wait = r.worst_delay = INF
        r.margin = -INF
        return r
    base = compute_schedule(inst, sol, fac, cfg)
    r.c_base = r.c_worst = base.cmax
    if feasibility_only and base.cmax > d + EPS:
        return r.rejection()
    accelerated = fast and cfg.get("f4.revision") == "4.2"
    screen = accelerated and feasibility_only
    ctx = (FastReplay if accelerated else Replay)(inst, sol, base, cfg)
    faults = build_fault_set(inst, sol, base)
    if screen:
        faults = _priority_faults(ctx, faults, pool)
        r.screened = True
    r.n_faults = len(faults)
    delays = []
    for f in faults:
        label = f.label()
        if label in r.per_fault:
            raise ValueError(f"Duplicate F4 fault: {label}")
        end = peak = 0.
        grid = ctx.screen_grid(f) if screen else ctx.grid(f)
        for t, right in grid:
            z = ctx.at(f, t, right)
            measured = ctx.window_value(z)
            if feasibility_only and (z.end > d + EPS or measured > w + EPS):
                rejection = r.rejection()
                key = scenario_key(sol, f) if f.kind in ("node", "task") else None
                rejection.failure_key = key
                if pool is not None and key is not None:
                    pool[key] = None
                    pool.move_to_end(key, last=False)
                    while len(pool) > 10:
                        pool.popitem(last=True)
                return rejection
            r.events += 1
            end, peak = max(end, z.end), max(peak, measured)
            if screen:
                continue
            values = (("completion", z.end), ("resumption", z.resume), ("result_wait", z.result_wait))
            if ctx.bound_task_delay:
                if z.delay_task is not None:
                    values += (("task_delay", z.task_delay),)
                else:
                    # An empty interruption set has no task-level witness.
                    values = values[:1]
            for name, value in values:
                if name not in r.witnesses or value > r.witnesses[name]["value"]:
                    r.witnesses[name] = dict(fault=label, time=t,
                                             side="right" if right else "left", value=value)
                    if name == "task_delay":
                        r.witnesses[name]["task"] = z.delay_task
            r.worst_resumption = max(r.worst_resumption, z.resume)
            r.worst_result_wait = max(r.worst_result_wait, z.result_wait)
        r.c_worst = max(r.c_worst, end)
        r.r_max = max(r.r_max, peak)
        r.by_kind[f.kind].append(peak)
        r.per_fault[label] = peak
        r.per_fault_cmax[label] = end
        delays.append(max(0., end - base.cmax))
    r.worst_delay = r.c_worst - base.cmax
    r.avg_recovery = math.fsum(delays) / len(delays)
    r.margin = min(d - r.c_worst, w - r.r_max)
    r.feasible = base.feasible and r.c_worst <= d + EPS and r.r_max <= w + EPS
    return r
