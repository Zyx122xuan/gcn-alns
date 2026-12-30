"""Independent event simulation on a fixed F4 fork/join with serial workers.

All releases and processing times are multiples of 1/4 s. Probe both sides
every 1/8 s, including interval interiors, without using the production grid.
The oracle uses explicit arrivals/commits and recursively solves queue and DAG
constraints. It shares no timing, placement or resource helpers with Replay.
"""
from collections import defaultdict
from functools import cache

import pytest

from gcnalns.config import load_f4_config
from gcnalns.core.fault_set import Fault
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.recovery_f4 import Replay
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


HOSTS = {0: [0, 1], 1: [2], 2: [1], 3: [0, 2], 4: [1]}
WORK = (6, 2, 1, 1, 3)
SPEED = (2, 1, 1)
LAYERS = ("cloud", "edge", "device")
OUTPUT = (4, 6, 2, 4, 0)
EDGES = {(0, 2): 4, (1, 2): 2, (1, 3): 4, (2, 4): 2, (3, 4): 4}
PRICE = (3., 1., .5)


def fixture(detect):
    cfg = load_f4_config()
    cfg["recovery"].update(delta_detect=detect, delta_switch=.5, delta_sync=.5,
                           delta_replan=.5, delta_link_rec=2.)
    for store in cfg["f4"]["io"]["stores"].values():
        store.update(read_latency_s=.25, write_latency_s=.25, read_mb_s=8., write_mb_s=8.)
    for pair in cfg["links"]["table"].values():
        pair.update(lat=.25, bw=8.)
    tasks = {i: Task(i, work, resource=2. if i == 2 else 1., ranku=5-i)
             for i, work in enumerate(WORK)}
    wf = Workflow("fork", tasks, list(EDGES), EDGES)
    nodes = {k: Node(k, SPEED[k], 1. if k == 0 else 2., 10., 0., 0., 0., PRICE[k],
                     layer, str(k), cpu_util=0., mem_util=0.) for k, layer in enumerate(LAYERS)}
    fields = {"external": {"0": [{"layer": "device", "mb": 2.}]},
              "output_mb": {str(i): d for i, d in enumerate(OUTPUT)},
              "resident_mem": {str(i): .5 for i in HOSTS}}
    inst = Instance("fork", wf, Continuum(nodes, {}), 100., 50., {"f4": fields})
    sol = Solution(HOSTS, {i: len(v) == 2 for i, v in HOSTS.items()})
    return inst, sol, cfg


def duration(i, k):
    return WORK[i] / SPEED[k] + .25 + OUTPUT[i] / 8


def read(q, k, size):
    # One store access, plus one equal-duration transfer across tiers.
    return (.25 + size / 8) * (1 + (q != k))


def plan():
    """Nominal event stream. Simultaneous commits precede arrivals and launches."""
    slots, inputs, stream, ranges = {}, defaultdict(list), [], {}
    previous, queue = {}, {}
    for i, ks in HOSTS.items():
        for k in ks:
            pair = i, k
            previous[pair] = queue.get(k)
            if i == 0:
                inputs[pair].append((None, 2, 2, Fault("external", i=0, j=i, l=k)))
            for (p, j), size in EDGES.items():
                if j == i:
                    q = min(HOSTS[p], key=lambda h: slots[p, h][1] + read(h, k, size))
                    inputs[pair].append((p, q, size, Fault("link", i=p, k=q, j=i, l=k)))
            start = slots[queue[k]][1] if k in queue else 0.
            for p, q, size, f in inputs[pair]:
                a = 0. if p is None else slots[p, q][1]
                b = a + read(q, k, size)
                if q != k:
                    ranges[f] = a, b
                stream.append((b, 1, pair, f))
                start = max(start, b)
            end = start + duration(i, k)
            slots[pair] = ranges[Fault("task", i=i, k=k)] = start, end
            ranges[Fault("node", k=k)] = 0., end
            stream.extend([(start, 2, pair, None), (end, 0, pair, None)])
            queue[k] = pair
    return slots, previous, inputs, sorted(stream, key=lambda e: e[:2]), ranges


def oracle(plan_data, f, t, right, detect):
    slots, previous, inputs, stream, ranges = plan_data
    # Inject the fault before/after simultaneous nominal events. Halt the
    # original dispatch stream at detection, retaining actual launches only.
    td = t + detect
    phase = 3 if right else -2
    events = [*stream, (t, phase, None, None), (td, phase+1, None, None)]
    launched, committed, delivered, lost = set(), set(), set(), set()
    for _, action, pair, packet in sorted(events, key=lambda e: e[:2]):
        if action == phase:
            lost = {x for x in slots if ((f.kind == "node" and x[1] == f.k and x not in committed)
                                         or (f.kind == "task" and x == (f.i, f.k)))}
            interrupted = {i for i, k in lost & launched} - {i for i, k in committed}
            launched -= lost
        elif action == phase + 1:
            break
        elif action == 0 and pair in launched:
            committed.add(pair)
        elif action == 1 and packet != f:
            if packet.kind == "external" or (packet.i, packet.k) in committed:
                delivered.add(packet)
        elif action == 2 and pair not in lost and (previous[pair] is None or previous[pair] in committed):
            if all(item[-1] in delivered for item in inputs[pair]):
                launched.add(pair)

    # A down worker cannot launch after the fault even when idle at failure.
    frozen = launched - lost
    hosts, recovered = {}, {}
    for i, assigned in HOSTS.items():
        hosts[i] = [k for k in assigned if (i, k) not in lost]
        if not hosts[i]:
            # All working sets fit. Only task 2 exceeds host 0's CPU.
            options = [k for k in range(3) if not (f.kind == "node" and k == f.k)
                       and (i, k) != (2, 0)]

            def score(k):
                reads = read(2, k, 2) if i == 0 else 0.
                for (p, j), size in EDGES.items():
                    if j == i:
                        reads += min(read(q, k, size) for q in hosts[p])
                return reads + duration(i, k) + .2 * PRICE[k] * WORK[i] / SPEED[k]

            recovered[i] = min(options, key=score)
            hosts[i] = [recovered[i]]

    # New queues start with the launched prefix. Solve each dependent release
    # recursively, including any inserted predecessor on the same worker.
    prev = {}
    for k in range(3):
        line = sorted([i for i in HOSTS if k in hosts[i]], key=lambda i: ((i, k) not in frozen, i))
        prev.update({(j, k): i for i, j in zip(line, line[1:])})
    retry = detect + 2. if f.kind in ("external", "link") else 0.
    wait = retry + (ranges[f][1] - ranges[f][0]) if retry else 0.

    @cache
    def times(i, k):
        if (i, k) in frozen:
            return slots[i, k]
        release = [td + (.5 if i in recovered else 0.)]
        if (i, k) in prev:
            release.append(times(prev[i, k], k)[1])
        old = HOSTS[i][0] if i in recovered else k
        for p, q, size, packet in inputs[i, old]:
            if f == packet:
                release.append(t + wait)
            elif p is None:
                release.append((td + .5 if i in recovered else 0.) + read(q, k, size))
            elif i not in recovered and (p, q) not in lost:
                release.append(times(p, q)[1] + read(q, k, size))
            else:
                gate = td + (.5 if i in recovered or p in recovered else 1.)
                release.append(min(max(times(p, h)[1], gate) + read(h, k, size) for h in hosts[p]))
        start = max(release)
        return start, start + duration(i, k)

    actual = {(i, k): times(i, k) for i in hosts for k in hosts[i]}
    done = {i: min(actual[i, k][1] for k in hosts[i]) for i in hosts}
    resume = retry
    for i in interrupted:
        # With at most two copies, there is exactly one survivor or retry.
        start, end = actual[i, hosts[i][0]]
        ack = start if i in recovered else min(end, max(start, td + 1.))
        resume = max(resume, ack - t)
        wait = max(wait, end - t)
    return frozen, lost, recovered, actual, (max(done.values()), resume, wait)


@pytest.mark.parametrize("detect", [0., 1.5])
def test_replay_matches_chronological_oracle(detect):
    inst, sol, cfg = fixture(detect)
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    ctx = Replay(inst, sol, base, cfg)
    result = verify(inst, sol, fac, cfg)
    data = plan()
    assert data[0] == {x: (s, base.finish[x]) for x, s in base.start.items()}
    assert set(result.per_fault) == {f.label() for f in data[-1]}
    worst_wait = 0.
    for f, (lo, hi) in data[-1].items():
        peak = resume = 0.
        for tick in range(int(lo * 8), int(hi * 8) + 1):
            t = tick / 8
            for right in (False, True):
                if (t == lo and not right and f.kind != "node") or (t == hi and right):
                    continue
                frozen, lost, recovered, slots, expected = oracle(data, f, t, right, detect)
                trace = {}
                z = ctx.at(f, t, right, trace=trace)
                why = (f.label(), t, right, detect)
                assert trace["frozen"] == frozen and trace["lost"] == lost, why
                assert trace["recovered"] == recovered, why
                assert slots == {(i, k): (s, trace["finish"][i][k])
                                 for (i, k), s in trace["start"].items()}, why
                assert (z.end, z.resume, z.result_wait) == expected, why
                peak, resume = max(peak, expected[0]), max(resume, expected[1])
                worst_wait = max(worst_wait, expected[2])
        assert result.per_fault_cmax[f.label()] == peak
        assert result.per_fault[f.label()] == resume
    assert result.worst_result_wait == worst_wait
