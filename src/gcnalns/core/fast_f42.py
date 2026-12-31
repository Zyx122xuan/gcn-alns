"""Incremental F4.2 event replay, with placement-local state only.

Replica slots are numbered in priority order. A bit in a work list means
that a start can have changed. The two outgoing edge types are selected
input reads and the next operation on the same worker. On migration, reuse
the lost slot ID, splice it into the destination queue after the actually
frozen prefix, and repair only the selected inputs that lost their source.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from math import exp, inf

from .f4_io import write_io
from .resources_f4 import fits_f4


def indices(bits):
    while bits:
        low = bits & -bits
        yield low.bit_length() - 1
        bits ^= low


class Incremental:
    def __init__(self, c, outcome):
        self.c, self.outcome = c, outcome
        b = c.b
        pairs = [(i, k) for i in c.order for k in c.sol.placement[i]]
        self.pairs = pairs
        self.slot = slot = {pair: j for j, pair in enumerate(pairs)}
        self.orig = {i: {k: slot[i, k] for k in c.sol.placement[i]} for i in c.order}
        self.queues = {k: [slot[i, k] for i in tasks] for k, tasks in c.hosted.items()}
        self.detect = c.rc["delta_detect"]
        self.replan = c.rc["delta_replan"]
        self.switch = c.rc["delta_switch"]
        self.sync = c.rc["delta_sync"]
        self.link_wait = self.detect + c.rc["delta_link_rec"]
        self.start = [b.start[p] for p in pairs]
        self.finish = [b.finish[p] for p in pairs]
        self.duration = [c.duration(*p) for p in pairs]
        self.ends = sorted(((b.eff_finish[i], tuple(v.values())) for i, v in self.orig.items()),
                           reverse=True)
        self.commits = {k: [self.finish[j] for j in q] for k, q in self.queues.items()}
        self.shifts = {k: [self.start[j] - self.detect for j in q] for k, q in self.queues.items()}
        # Subtracting detection then adding it back can push an independent
        # unfrozen copy by one ulp. Handle that exact event with the oracle.
        self.roundoff = {s - self.detect for s in self.start
                         if s >= self.detect and s - self.detect + self.detect > s}
        self.alt = []
        self.prev = [-1] * len(pairs)
        self.follow = [0] * len(pairs)
        self.children = [0] * len(pairs)
        self.reads, self.external = [], []
        for q in self.queues.values():
            for a, z in zip(q, q[1:]):
                self.prev[z] = a
                self.follow[a] = 1 << z
        for j, (i, k) in enumerate(pairs):
            self.alt.append(next((s for s in self.orig[i].values() if s != j), -1))
            self.external.append(max((c.read(layer, k, size) for layer, size in c.external[i]),
                                     default=0.))
            deps = []
            for p, size in c.pred[i]:
                q = b.input_sources[p, i, k]
                a = slot[p, q]
                self.children[a] |= 1 << j
                deps.append((a, c.read(c.nodes[q].layer, k, size, q)))
            self.reads.append(deps)
        self.edges = [a | b for a, b in zip(self.children, self.follow)]
        self.reach = [1 << j for j in range(len(pairs))]
        for a in reversed(range(len(pairs))):
            for z in indices(self.edges[a]):
                self.reach[a] |= self.reach[z]
        self.fault = None
        self.first = None
        self.supported = all(len(v) <= 2 for v in self.orig.values())
        self.no_change = outcome(b.cmax, 0., 0.)
        self.worker_data = [(k, n.layer, n.compute, n.failure_rate, n.cost_coef,
                             c.load_weight * c.planned_load.get(k, 0.)) for k, n in c.nodes.items()]
        self.write_times = {}

    def ranked(self, i, sources, assigned):
        """F4.1 static score with shared I/O for equivalent destinations.

        Only a host that actually holds a parent can use the local cache.
        All other hosts on a tier have identical read and commit times.
        Keep the original order of additions, including Python's sum for
        external reads. Prior retries are local to one lost suffix.
        """
        c = self.c
        parents = c.pred[i]
        ids = tuple(tuple(sources[p]) for p, _ in parents)
        key = i, ids
        cached = c.candidates.get(key)
        if cached is None:
            local = {k for ks in ids for k in ks}
            w, task = c.cfg["rec_cost"], c.inst.workflow.tasks[i]
            w2, w3, w4, w5 = (w[x] for x in ("theta2", "theta3", "theta4", "theta5"))
            scores, inputs = {}, {}
            for k, layer, speed, failure_rate, price, load in self.worker_data:
                route = k if k in local else layer
                if route not in inputs:
                    reads = sum(c.read(a, k, size) for a, size in c.external[i])
                    for p, size in parents:
                        reads += min(c.read(c.nodes[q].layer, k, size, q) for q in sources[p])
                    if (i, layer) not in self.write_times:
                        self.write_times[i, layer] = write_io(c.inst, i, k, c.cfg).seconds
                    inputs[route] = w2 * reads, self.write_times[i, layer]
                read, write = inputs[route]
                run = task.workload / speed
                risk = task.criticality * (1. - exp(-failure_rate * run))
                scores[k] = read + w3 * (run + write) + w4 * risk + w5 * price * run + load
            cached = scores, sorted(scores, key=lambda k: (scores[k], k))
            c.candidates[key] = cached
        scores, order = cached
        if not assigned or not c.load_weight:
            return order
        return sorted(order, key=lambda k: (scores[k] + c.load_weight * assigned.get(k, 0.), k))

    def prepare(self, f):
        self.fault, self.first = f, None
        self.upload = f.kind == "upload"
        if f.kind == "node":
            self.q = self.queues[f.k]
            self.ends_k = self.commits[f.k]
        elif f.kind == "task":
            self.hit = self.slot[f.i, f.k]
        else:
            a, z = self.c.read_interval(f)
            self.batch = self.c.file_batch(f)
            if self.upload:
                self.target = self.slot[f.i, f.k]
                length = write_io(self.c.inst, f.i, f.k, self.c.cfg).seconds
            else:
                self.target = self.slot[f.j, f.l]
                length = z - a
            self.retry_time = self.link_wait + length

    def prepare_loss(self, first, dead):
        """Membership and dispatch are invariant while the lost suffix is fixed."""
        c = self.c
        self.first = first
        lost = [first] if dead is None else self.q[bisect_left(self.q, first):]
        self.lost = lost
        self.dead = dead
        sources = self.orig.copy()
        moved, extra, assigned = {}, {}, {}
        self.unplaced = False
        for j in lost:
            i, k = self.pairs[j]
            sources[i] = self.orig[i].copy()
            del sources[i][k]
            if sources[i]:
                continue
            for dest in self.ranked(i, sources, assigned):
                if dest == dead:
                    continue
                if dest != k:
                    occupied = [*c.hosted.get(dest, ()), *extra.get(dest, ()), i]
                    if not fits_f4(c.inst, dest, occupied):
                        continue
                    extra.setdefault(dest, []).append(i)
                moved[j] = dest
                sources[i] = {dest: j}
                assigned[dest] = assigned.get(dest, 0.) + c.duration(i, dest)
                break
            else:
                # Infeasible layouts are rare. Preserve the oracle's partial
                # progress and diagnostics before the first unschedulable job.
                self.unplaced = True
                return
        self.moved = moved
        self.copies = sources
        self.removed = [j for j in lost if j not in moved]
        self.mask = sum(1 << j for j in lost)
        self.roots = 0
        self.special = {}
        self.splices = []
        self.bypass = {}
        self.base_durations = self.duration.copy()
        # A failed process frees the original slot at detection. If the
        # retry is local it occupies that same slot again.
        if dead is None and moved.get(first) != self.pairs[first][1] and self.follow[first]:
            nxt = self.follow[first].bit_length() - 1
            self.bypass[nxt] = -1
            self.roots |= 1 << nxt
        for j in lost:
            self.roots |= self.children[j]
        for j, dest in moved.items():
            i, k = self.pairs[j]
            self.base_durations[j] = c.duration(i, dest)
            if dest != k:
                q = self.queues.get(dest, ())
                at = bisect_left(q, j)
                # All nominal starts after a missing input/queue predecessor
                # are blocked even when their start time precedes detection.
                stop = next((n for n, x in enumerate(q) if self.reach[first] & (1 << x)), len(q))
                self.splices.append((j, dest, q, at, stop))
        self.roots &= ~self.mask
        for j in moved:
            self.roots |= 1 << j
        # Precompute read instructions. Only moved copies reread everything.
        for j in indices(self.roots):
            i, k = self.pairs[j]
            retry = j in moved
            if retry:
                k = moved[j]
            plain, gated = [], []
            for n, (p, size) in enumerate(c.pred[i]):
                src, seconds = self.reads[j][n]
                if not retry and not self.mask & (1 << src):
                    plain.append((src, seconds))
                else:
                    gate = 1 if retry or src in moved else 2
                    options = [(s, c.read(c.nodes[q].layer, k, size, q)) for q, s in sources[p].items()]
                    gated.append((gate, options))
            ext = (max((c.read(layer, k, size) for layer, size in c.external[i]), default=0.)
                   if retry else self.external[j])
            self.special[j] = (retry, ext, plain, gated)
        self.roots_fixed = self.roots

    def right_ends(self, f):
        """Sufficient left limits for D and W only, never for diagnostics.

        A detection crossing outside a retry destination cannot alter the
        queue. A blocked copy is never frozen. An unrelated copy simply
        reproduces its nominal times on either side. Retain all crossings
        on destinations and all changes of loss or interruption status.
        """
        if not self.supported or self.roundoff:
            for t, right in self.c.grid(f):
                if not right:
                    yield t
            return
        self.prepare(f)
        b = self.c.b
        if f.kind in ("external", "link", "upload"):
            if self.batch is not None:
                # At b_j- only the file's own retry duration varies. The
                # receiving replica and its dependents can only be delayed.
                yield self.batch.largest_end(self.c.read)
                return
            lo, hi = self.c.read_interval(f)
            if self.upload and lo < b.eff_finish[f.i] < hi:
                yield b.eff_finish[f.i]
            if lo < hi:
                yield hi
            return
        if f.kind == "node":
            yield 0.  # before the initial dispatch
            lo, queue, dead = 0., self.q, f.k
        else:
            lo, queue, dead = self.start[self.hit], (self.hit,), None
        for j in queue:
            hi = self.finish[j]
            if hi <= lo:
                continue
            if self.first != j:
                self.prepare_loss(j, dead)
            cuts = {self.start[j], b.eff_finish[self.pairs[j][0]]}
            if self.unplaced:
                cuts.update(self.c.shifted)
            else:
                for _, dest, _, _, _ in self.splices:
                    cuts.update(self.shifts.get(dest, ()))
            for t in sorted(cuts):
                if lo < t < hi:
                    yield t
            yield hi
            lo = hi

    def at(self, f, t, right):
        c = self.c
        if not self.supported or (not right and t in self.roundoff):
            return c.reference_at(f, t, right)
        if self.fault is not f:
            self.prepare(f)
        if f.kind not in ("task", "node"):
            return self.transfer(t, right)
        if f.kind == "node":
            n = (bisect_right if right else bisect_left)(self.ends_k, t)
            if n == len(self.q):
                return self.no_change
            first, dead = self.q[n], f.k
        else:
            first, dead = self.hit, None
        if self.first != first:
            self.prepare_loss(first, dead)
        if self.unplaced:
            return c.reference_at(f, t, right)
        return self.loss(first, t, right)

    def transfer(self, t, right):
        """A read retry or upload can only delay its original dependents."""
        j, b = self.target, self.c.b
        if self.batch is not None:
            retry, _ = self.batch.retry(self.c.read, t, right, self.link_wait)
        else:
            retry = t + self.retry_time
        resume = wait = delay = 0.
        task = None
        if self.upload:
            new = retry
            # At a zero-wait upload's lower boundary, (s+p)+U may round
            # below s+(p+U). Monotone propagation needs a real nondecrease.
            if new < self.finish[j]:
                return self.c.reference_at(self.fault, t, right)
            i = self.pairs[j][0]
            due = b.eff_finish[i]
            if t < due or (not right and t == due):
                task = i
                alt = self.alt[j]
                done = min(retry, self.finish[alt]) if alt != -1 else retry
                wait = max(0., done - t)
                resume = min(self.link_wait, wait)
                delay = max(0., done - due)
        elif retry <= self.start[j]:
            return self.no_change
        else:
            new = retry + self.duration[j]
        # Independent serial queues and selected reads are the only paths
        # along which the delay can travel. Stop at every absorbed delay.
        finish = self.finish.copy()
        finish[j] = new
        other = self.alt[j]
        end = max(b.cmax, min(new, finish[other]) if other != -1 else new)
        todo = self.edges[j]
        while todo:
            bit = todo & -todo
            todo ^= bit
            x = bit.bit_length() - 1
            start = self.start[x]
            prev = self.prev[x]
            if prev != -1 and finish[prev] > start:
                start = finish[prev]
            for a, d in self.reads[x]:
                v = finish[a] + d
                if v > start:
                    start = v
            if start > self.start[x]:
                finish[x] = value = start + self.duration[x]
                other = self.alt[x]
                if other != -1 and finish[other] < value:
                    value = finish[other]
                if value > end:
                    end = value
                todo |= self.edges[x]
        return self.outcome(end, resume, wait, delay, task)

    def loss(self, first, t, right):
        td = t + self.detect
        tr = td + self.replan
        ts = td + self.switch + self.sync
        prev = self.prev
        todo = self.roots_fixed
        if self.bypass or self.splices:
            prev = prev.copy()
            for j, p in self.bypass.items():
                prev[j] = p
            last = {}
            for j, k, queue, at, stop in self.splices:
                frozen = (bisect_right if right else bisect_left)(self.shifts.get(k, ()), t)
                pos = max(at, min(frozen, stop))
                p = queue[pos-1] if pos else -1
                earlier = last.get(k)
                if earlier and earlier[0] == pos:
                    p = earlier[1]
                prev[j] = p
                last[k] = pos, j
                if pos < len(queue):
                    x = queue[pos]
                    prev[x] = j
                    todo |= 1 << x
        finish = self.finish.copy()
        changed = self.mask
        for j in self.removed:
            finish[j] = inf
        alt_first = self.alt[first]
        start_alt = self.start[alt_first] if alt_first != -1 else 0.
        starts_first = 0.
        # Remove lost worker slots from nominal propagation. A migrated
        # slot's new successor has already been queued by the splice.
        while todo:
            bit = todo & -todo
            todo ^= bit
            j = bit.bit_length() - 1
            p = prev[j]
            s = td if p == -1 or finish[p] < td else finish[p]
            if j in self.special:
                moved, ext, deps, gated = self.special[j]
                release = tr + ext if moved else ext
                if release > s:
                    s = release
                for gate, options in gated:
                    floor = tr if gate == 1 else ts
                    best = inf
                    for src, seconds in options:
                        v = (finish[src] if finish[src] > floor else floor) + seconds
                        if v < best:
                            best = v
                    if best > s:
                        s = best
            else:
                deps = self.reads[j]
                if self.external[j] > s:
                    s = self.external[j]
            for src, seconds in deps:
                v = finish[src] + seconds
                if v > s:
                    s = v
            if j == first:
                starts_first = s
            elif j == alt_first:
                start_alt = s
            value = s + self.base_durations[j]
            finish[j] = value
            if value != self.finish[j]:
                changed |= bit
                todo |= self.edges[j] & ~self.mask
        end = 0.
        for old, slots in self.ends:
            if old <= end:
                break
            if not changed & (1 << slots[0]) and (len(slots) == 1 or not changed & (1 << slots[1])):
                end = old
                break
        for j in indices(changed):
            alt = self.alt[j]
            value = min(finish[j], finish[alt]) if alt != -1 else finish[j]
            if value > end:
                end = value
        i = self.pairs[first][0]
        due = self.c.b.eff_finish[i]
        if (self.start[first] <= t < due if right else self.start[first] < t <= due):
            alt = self.alt[first]
            if alt == -1:
                done = finish[first]
                restored = starts_first
            else:
                done = finish[alt]
                restored = min(done, max(ts, start_alt))
            return self.outcome(end, max(0., restored - t), max(0., done - t), max(0., done - due), i)
        return self.outcome(end, 0., 0.)
