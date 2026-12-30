"""Strict differential tests on tiny, fixed F4.2 deployments. No search."""
import json
import math
import random
import sys

import pytest

from gcnalns.config import load_f42_config
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import FastReplay, Replay, verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_to_dict
from gcnalns.data.links import get_factory
from gcnalns.experiments.check_fast_f42 import check_plan, main
from gcnalns.experiments.verify_f4 import example


def check_events(inst, sol, cfg):
    """Probe every limit, interval interiors, and a repeated out-of-order call."""
    base = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    slow = Replay(inst, sol, base, cfg)
    fast = FastReplay(inst, sol, base, cfg)
    screen = FastReplay(inst, sol, base, cfg)
    for f in build_fault_set(inst, sol, base):
        cuts = list(slow.grid(f))
        times = sorted({t for t, _ in cuts})
        samples = [((a + b) / 2., False) for a, b in zip(times, times[1:])
                   if a < (a + b) / 2. < b]
        full_end = full_delay = 0.
        for j, (t, right) in enumerate(cuts + samples + cuts[:1]):
            expected = slow.at(f, t, right)
            actual = fast.at(f, t, right)
            assert actual == expected, (inst.iid, f.label(), t, right, expected, actual)
            if j < len(cuts):
                full_end = max(full_end, expected.end)
                full_delay = max(full_delay, expected.task_delay)
        # Check every object's merged screen, even on plans for which
        # the normal early exit would skip most of the fault set.
        left_end = left_delay = 0.
        seen = set()
        for t, right in screen.screen_grid(f):
            assert not right and (t, right) in cuts
            seen.add(t)
            event = screen.at(f, t, right)
            left_end = max(left_end, event.end)
            left_delay = max(left_delay, event.task_delay)
        if f.kind == "node":
            assert 0. in seen
        assert (left_end, left_delay) == (full_end, full_delay), (inst.iid, f.label())


def fork_join(seed, copies, detect):
    """Nonconsecutive ids, fork/join, control edge, cache hits and mixed reads."""
    cfg = load_f42_config()
    cfg["recovery"]["delta_detect"] = detect
    rng = random.Random(seed)
    ids = [8, 0, 17, 6, 14, 23, 5, 2]
    tasks = {i: Task(i, rng.uniform(.1, 5.), criticality=rng.random(), ranku=10-j)
             for j, i in enumerate(ids)}
    data = {(8, 6): 2., (8, 17): 0., (0, 17): 3., (0, 14): .3, (6, 23): 1.,
            (14, 23): .25, (17, 5): .5, (23, 2): 2., (5, 2): 1.}
    wf = Workflow("fork", tasks, list(data), data)
    tiers = {3: "edge", 9: "device", 1: "cloud", 15: "edge", 4: "device"}
    nodes = {k: Node(k, rng.uniform(.5, 2.), 5., 12., 0., 0., .02, rng.uniform(.5, 2.),
                     layer, str(k), cpu_util=0., mem_util=0.) for k, layer in tiers.items()}
    external = {str(i): [] for i in ids}
    external["8"] = [{"layer": "device", "mb": 3.}, {"layer": "edge", "mb": .5}]
    external["14"] = [{"layer": "cloud", "mb": .2}]
    fields = dict(revision="4.2", external=external, output_mb={str(i): 3. for i in ids},
                  resident_mem={str(i): .5 for i in ids})
    inst = Instance(f"fork-{seed}", wf, Continuum(nodes, {}), 300., 100., {"f4": fields})
    placement = {}
    for j, (i, k) in enumerate(zip(ids, (9, 3, 3, 9, 15, 3, 4, 1))):
        placement[i] = [k]
        if copies == "full" or (copies == "partial" and j % 2):
            placement[i].append(rng.choice([n for n in nodes if n != k]))
    sol = Solution(placement, {i: len(v) == 2 for i, v in placement.items()})
    return inst, sol, cfg


@pytest.mark.parametrize("seed,copies,detect", [
    (0, "none", 0.), (1, "none", 1.), (2, "partial", .3), (3, "full", 1.),
    (4, "partial", 3.), (5, "full", 10.),
])
def test_fast_replay_matches_reference_on_every_limit(seed, copies, detect):
    inst, sol, cfg = fork_join(seed, copies, detect)
    check_events(inst, sol, cfg)
    report = check_plan(inst, sol, cfg, details=True)
    assert set(report["by_kind"]) == {"task", "node", "upload", "external", "link"}
    assert report["objects"] == len(report["per_fault"])
    assert report["feasible"] and report["screen_feasible"]


def test_unreachable_and_partially_recovered_queues():
    inst, _, cfg = example(f42=True)
    sol = Solution({i: [1] for i in range(3)}, dict.fromkeys(range(3), False))
    inst.workflow.tasks[1].resource = 2.
    for k in (0, 2, 3):
        inst.continuum.nodes[k].cpu_cap = 1.
    check_events(inst, sol, cfg)
    report = check_plan(inst, sol, cfg)
    assert not report["feasible"]
    assert report["screen_objects_checked"] == report["objects"] > 1
    assert math.isinf(report["worst_completion_s"]) and math.isinf(report["worst_task_delay_s"])


def test_zero_time_markers_and_repeated_retries_on_one_destination():
    inst, _, cfg = example(f42=True)
    cfg["recovery"].update(delta_detect=0., delta_replan=0.)
    cfg["f4"]["io"]["stores"]["edge"].update(write_latency_s=0.)
    cfg["f4"]["io"]["control_s"] = 0.
    cfg["f4"]["recovery_load_weight"] = 0.
    # All workers with a viable CPU quota share a tier. Losing one
    # queue moves four jobs to the same surviving worker in rank order.
    work = (0., 2., .7, 0., .4, .3)
    tasks = {i: Task(i, w, ranku=6-i) for i, w in enumerate(work)}
    data = {(0, 1): 0., (1, 3): 0., (2, 4): 0., (3, 5): 0.}
    inst.workflow = Workflow("markers", tasks, list(data), data)
    inst.meta["f4"].update(external={str(i): [] for i in tasks},
                           output_mb={str(i): 0. for i in tasks},
                           resident_mem={str(i): .1 for i in tasks})
    for k, node in inst.continuum.nodes.items():
        node.layer = "edge"
        if k >= 2:
            node.cpu_cap = .5
    sol = Solution({i: [k] for i, k in enumerate((0, 0, 1, 0, 1, 0))}, dict.fromkeys(tasks, False))
    check_events(inst, sol, cfg)
    assert check_plan(inst, sol, cfg)["feasible"]


def test_healthy_copy_commits_during_an_upload():
    inst, sol, cfg = example(f42=True)
    sol.placement[0].append(3)
    sol.mode[0] = True
    base = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    # Cloud commits at 2.016, inside the device upload from 2 to 3.04.
    first = base.eff_finish[0]
    assert 2. < first < 3.04
    upload = Fault("upload", i=0, k=0)
    fast = FastReplay(inst, sol, base, cfg)
    assert fast.at(upload, 2., True).result_wait == first - 2.
    assert fast.at(upload, first, True).delay_task is None
    check_events(inst, sol, cfg)
    check_plan(inst, sol, cfg)


def test_roundoff_on_shifted_cut_can_affect_an_independent_queue():
    # At t=(.82-.3)- the old dispatch is not frozen and t+.3 rounds up.
    # Ignoring this unaffected worker unconditionally would lose one ULP.
    inst, _, cfg = example(f42=True)
    cfg["recovery"]["delta_detect"] = .3
    cfg["f4"]["io"]["stores"]["edge"]["write_latency_s"] = 0.
    tasks = {i: Task(i, w, ranku=3-i) for i, w in enumerate((.6, .82, .1))}
    inst.workflow = Workflow("roundoff", tasks, [], {})
    inst.meta["f4"]["output_mb"] = dict.fromkeys(("0", "1", "2"), 0.)
    for node in inst.continuum.nodes.values():
        node.layer = "edge"
    sol = Solution({0: [1, 2], 1: [0], 2: [0]}, {0: True, 1: False, 2: False})
    base = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    t = .82 - .3
    fault = Fault("task", i=0, k=1)
    slow = Replay(inst, sol, base, cfg)
    assert (t, False) in set(slow.grid(fault))
    assert slow.at(fault, t).end > base.cmax == slow.at(fault, t, True).end
    check_events(inst, sol, cfg)
    check_plan(inst, sol, cfg)


def test_upload_start_roundoff_can_advance_the_end_by_one_ulp():
    inst, _, cfg = example(f42=True)
    cfg["recovery"].update(delta_detect=0., delta_link_rec=0.)
    cfg["links"]["table"]["device-edge"].update(lat=0., bw=2.)
    cfg["f4"]["io"]["stores"]["edge"].update(write_latency_s=0., write_mb_s=2.)
    inst.workflow = Workflow("roundoff", {i: Task(i, .1, ranku=2-i) for i in (0, 1)}, [], {})
    inst.meta["f4"]["output_mb"] = {"0": 0., "1": 1.}
    sol = Solution({0: [0], 1: [0]}, {0: False, 1: False})
    b = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    upload = Fault("upload", i=1, k=0)
    # The nominal commit is .1 + (.1 + 1.). Restart at the upload start
    # gives (.1 + .1) + 1. The two IEEE-754 results are adjacent.
    assert b.cmax == math.nextafter(1.2, math.inf)
    assert FastReplay(inst, sol, b, cfg).at(upload, .2, True).end == 1.2
    check_events(inst, sol, cfg)
    check_plan(inst, sol, cfg)


def test_fast_screen_matches_both_sides_at_d_and_w_limits():
    inst, sol, cfg = example(f42=True)
    fac = get_factory(inst, cfg)
    ref = verify_f4(inst, sol, fac, cfg, fast=False)
    for d, w, ok in [(ref.c_worst, ref.r_max, True),
                     (ref.c_worst - 2e-9, ref.r_max, False),
                     (ref.c_worst, ref.r_max - 2e-9, False),
                     (ref.c_base - 1., ref.r_max, False)]:
        inst.deadline, inst.recovery_window = d, w
        for fast in (False, True):
            result = verify_f4(inst, sol, fac, cfg, fast=fast, feasibility_only=True)
            assert result.feasible == ok
        assert check_plan(inst, sol, cfg)["feasible"] == ok


@pytest.mark.parametrize("plan,protected", [("full", 3), ("none", 0), ("partial", 2)])
def test_cli_checks_one_plan_without_writing_results(plan, protected, tmp_path, monkeypatch, capsys):
    inst, _, _ = example(f42=True)
    src = tmp_path / "input.json"
    original = json.dumps(instance_to_dict(inst))
    src.write_text(original, encoding="utf8")
    monkeypatch.setattr(sys, "argv", ["check_fast_f42", str(src), "--plan", plan, "--details"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["plan"] == plan and report["protected_tasks"] == protected
    assert report["objects"] == len(report["per_fault"]) > 0
    assert report["events"] > report["objects"]
    assert report["exact_match"] and report["feasible"] == report["screen_feasible"]
    assert src.read_text(encoding="utf8") == original
    assert list(tmp_path.iterdir()) == [src]
