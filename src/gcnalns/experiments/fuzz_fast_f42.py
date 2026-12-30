"""Opt-in differential check of F4.2 on reproducible tiny synthetic plans.

Run with --start 0 --count 3000 for the original seeds. Use --start 74
to inspect a single upload with zero detection and retransmission waits.
This checks code paths, never optimizes deployments or writes run records.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import random

from ..config import load_f42_config
from ..core.fault_set import build_fault_set
from ..core.model import Continuum, Instance, Node, Solution, Task, Workflow
from ..core.recovery_f4 import FastReplay, Replay
from ..core.schedule_eval import compute_schedule
from ..data.links import get_factory


def fixture(seed, template):
    """Keep the order of random draws stable so individual cases reproduce."""
    rng = random.Random(seed)
    pick = rng.choice
    cfg = deepcopy(template)
    cfg["recovery"].update(delta_detect=pick([0., 0., .25, .3, 1., 1., 1.7, 8.]),
                           delta_replan=pick([0., .5, .35]), delta_switch=pick([0., .5]),
                           delta_sync=pick([0., .5]), delta_link_rec=pick([0., .4, 2.]))
    cfg["f4"]["recovery_load_weight"] = pick([0., 1., 1., .1, 100.])
    cfg["f4"]["io"]["control_s"] = pick([0., .001, .1])
    cfg["links"]["local_latency"] = pick([0., .001, .1])
    if seed % 2 == 0:
        for store in cfg["f4"]["io"]["stores"].values():
            store.update(write_latency_s=0., read_latency_s=0., read_mb_s=8., write_mb_s=8.)
        for pair in cfg["links"]["table"].values():
            pair.update(lat=pick([0., .2]), bw=pick([4., 8., 1.]))

    n, m = rng.randrange(1, 11), rng.randrange(1, 6)
    ids = rng.sample(range(30), n)
    workers = rng.sample(range(12), m)
    tasks = {i: Task(i, pick([0., 0., .82, .1, .5, 2., rng.uniform(.1, 3.)]),
                     criticality=pick([0., .5, 1.]), ranku=10-j)
             for j, i in enumerate(ids)}
    data = {(i, j): pick([0., .2, .5, 1., 2.])
            for a, i in enumerate(ids) for j in ids[a+1:] if rng.random() < .36}
    wf = Workflow("fuzz", tasks, list(data), data)
    tiers = ["edge", "device", "device", "cloud"]
    nodes = {k: Node(k, pick([.75, 1., 1., 1.5, 2.]), 10., 100., 0., 0., 0.,
                     pick([.3, .5, 1.]), pick(tiers), str(k), cpu_util=0., mem_util=0.)
             for k in workers}
    outputs = {str(i): max([pick([0., 0., 2., .2])] + [v for (a, _), v in data.items() if i == a])
               for i in ids}
    external = {str(i): [{"layer": tier, "mb": pick([.2, 1., 3.])}
                         for tier in ("cloud", "edge", "device") if rng.random() < .13]
                for i in ids}
    fields = dict(revision="4.2", external=external, output_mb=outputs,
                  resident_mem={str(i): pick([0., .1, .5]) for i in ids})
    inst = Instance(str(seed), wf, Continuum(nodes, {}), 1e3, 1e3, {"f4": fields})
    placement = {i: rng.sample(workers, 1 + int(m > 1 and rng.random() < .42)) for i in ids}
    sol = Solution(placement, {i: len(v) > 1 for i, v in placement.items()})
    # Some workers can fit their nominal placements exactly but no more.
    for k in workers:
        if rng.random() < .25:
            nodes[k].mem_cap = 1. + sum(fields["resident_mem"][str(i)] for i in ids
                                       if k in placement[i])
    return inst, sol, cfg


def compare(seed, template, counts):
    inst, sol, cfg = fixture(seed, template)
    base = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    ref = Replay(inst, sol, base, cfg)
    fast = FastReplay(inst, sol, base, cfg)
    screen = FastReplay(inst, sol, base, cfg)
    for f in build_fault_set(inst, sol, base):
        cuts = list(ref.grid(f))
        times = sorted({t for t, _ in cuts})
        samples = [((a + b) / 2., False) for a, b in zip(times, times[1:])
                   if a < (a + b) / 2. < b]
        cmax = delay = 0.
        for j, (t, right) in enumerate(cuts + samples):
            expected = ref.at(f, t, right)
            actual = fast.at(f, t, right)
            counts[f.kind] += 1
            if expected != actual:
                raise AssertionError(f"seed={seed} {f.label()} t={t} right={right} "
                                     f"reference={expected} fast={actual}")
            if j < len(cuts):
                cmax = max(cmax, expected.end)
                delay = max(delay, expected.task_delay)

        # Fully exercise the reduced grid even if another fault would
        # have allowed the feasibility checker to stop the plan earlier.
        end = peak = 0.
        for t, right in screen.screen_grid(f):
            event = screen.at(f, t, right)
            end = max(end, event.end)
            peak = max(peak, event.task_delay)
            counts["screen"] += 1
        counts["objects"] += 1
        if (end, peak) != (cmax, delay):
            raise AssertionError(f"seed={seed} {f.label()} reference={(cmax, delay)} "
                                 f"screen={(end, peak)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0, help="first seed")
    parser.add_argument("--count", type=int, default=1, help="number of consecutive seeds")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    template = load_f42_config()
    counts = Counter()
    for seed in range(args.start, args.start + args.count):
        compare(seed, template, counts)
    objects = counts.pop("objects")
    screen = counts.pop("screen", 0)
    report = dict(start=args.start, plans=args.count, objects=objects, events=sum(counts.values()),
                  events_by_kind=dict(counts), screen_events=screen, exact_match=True)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
