"""Run with python -B -m pytest from the repository root. W inputs are dry only."""
from copy import deepcopy
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from gcnalns.algorithms.base import topo_node_order
from gcnalns.config import load_f43_config
from gcnalns.core.dag import schedule_order
from gcnalns.core.f4_io import write_io
from gcnalns.core.fault_set import Fault
from gcnalns.core.model import Solution
from gcnalns.core.recovery_f4 import Replay, verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_from_dict, load_instance
from gcnalns.data.links import get_factory
from results.f43_followup import replay as x


def toy():
    # The dictionary insertion order, integer ID order and priority order differ.
    # Task 20 has two replicas. The consumer on 1 can switch from a remote
    # read to a slower local producer when cloud-cloud bandwidth falls.
    cfg = load_f43_config()
    cfg["sla"]["mode"] = "explicit"
    doc = dict(
        iid="toy", workflow_name="synthetic",
        tasks={str(k): dict(workload=v) for k, v in [(20, 1.), (5, .2), (2, 1.01)]},
        edges=[(20, 5), (2, 5)], data={"20,5": 1., "2,5": 0.},
        nodes={str(k): dict(compute=speed, cpu_cap=16., mem_cap=16., cpu_util=0., mem_util=0.,
                            load=0., load_var=0., failure_rate=1e-6, cost_coef=1.,
                            layer=layer, fault_domain=str(k))
               for k, (speed, layer) in enumerate([(1., "cloud"), (1./1.02, "cloud"), (1., "device")])},
        deadline=8., recovery_window=4.,
        meta=dict(f4=dict(output_mb={"20": 1., "2": .05, "5": 0.},
                          external={"20": [], "5": [], "2": [
                              dict(layer="cloud", mb=.2, files_bytes=[120000, 80000])]})))
    inst = instance_from_dict(doc, cfg)
    sol = Solution(placement={20: [0, 1], 5: [1], 2: [2]}, mode={20: True, 5: False, 2: False})
    sol.order = topo_node_order(inst, sol, cfg)
    return inst, cfg, sol


def capture(monkeypatch):
    """Capture the actual inputs and complete report at the frozen verifier boundary."""
    seen = []

    def check(inst, sol, fac, cfg, *, fast, feasibility_only):
        assert not feasibility_only
        report = verify_f4(inst, sol, fac, cfg, fast=fast, feasibility_only=feasibility_only)
        assert report.events and not report.screened
        seen.append((inst, cfg, sol, report, fast))
        return report

    monkeypatch.setattr(x, "verify_f4", check)
    return seen


def test_draw_and_audit_sample_order():
    expected = ([(0, b, 0) for b in range(3)]
                + [(s, 0, d) for s in (1, 2, 3) for d in range(10)]
                + [(4, 0, 0), (4, 1, 0), (5, 0, 0)])
    assert x.draws() == expected and len(set(expected)) == 36
    for n in (0, 9, 500, 10017):
        indices = x.sample_indices(n)
        assert indices == np.random.default_rng(20270104).choice(
            n, size=min(500, n), replace=False).tolist()
        assert len(set(indices)) == min(n, 500)
        assert all(type(i) is int for i in indices)


def test_unit_reproduces_W_dry_archive():
    root = ROOT / "results/f43_formal/dry"
    lock = json.loads((root / "lock.json").read_bytes())
    audit = json.loads((root / "audit.json").read_bytes())
    assert lock["kind"] == audit["panel"] == "dry"
    case = lock["cases"][0]
    row, = (r for r in audit["rows"] if r["iid"] == case["iid"]
            and r["method"] == "V3.3" and r["seed"] == 1901)
    assert row["feasible"] and row["slow_feasible"]
    path = root / "instances" / (case["iid"] + ".json")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == case["sha"]
    job = f"{row['job']:04d}.json.gz"
    raw = (root / "raw" / job).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == audit["raw_sha256"][job]
    entry, = json.loads(gzip.decompress(raw))["rows"]
    assert all(entry[k] == row[k] for k in ("iid", "method", "seed", "layout"))
    cfg = load_f43_config()
    inst = load_instance(path, cfg)
    sol = Solution(**{field: {int(k): v for k, v in pairs.items()}
                      for field, pairs in entry["solution"].items()})
    original = deepcopy((inst, cfg.data, sol))
    result = x.unit(inst, cfg, sol)
    assert result == x.unit(inst, cfg, sol, slow=True)
    assert all(result[k] == row[k] for k in ("c_base", "c_worst", "r_max", "events", "faults"))
    assert result["normal"] and result["guaranteed"] and result["overrun"] == 0.
    assert (inst, cfg.data, sol) == original
    inst.deadline /= 1.2
    with pytest.raises(ValueError, match="original W"):
        x.unit(inst, cfg, sol)


def test_every_draw_freezes_order_and_matches_slow_full_peaks(monkeypatch):
    inst, cfg, sol = toy()
    original = deepcopy((inst, cfg.data, sol))
    seen = capture(monkeypatch)
    order = schedule_order(inst.workflow, cfg)
    for key in x.draws():
        result = x.replay(inst, cfg, sol, 7, *key)
        assert result == x.replay(inst, cfg, sol, 7, *key, slow=True)
        assert tuple(result[k] for k in ("s", "b", "d")) == key
        y, c, plan, fast, flag = seen[-2]
        assert flag and not seen[-1][-1]
        slow = seen[-1][3]
        assert fast.per_fault == slow.per_fault and fast.per_fault_cmax == slow.per_fault_cmax
        assert result["c_worst"] == max(slow.c_base, *slow.per_fault_cmax.values())
        assert result["r_max"] == max(slow.per_fault.values())
        assert plan == sol and list(plan.placement) == list(sol.placement)
        assert schedule_order(y.workflow, c) == order and topo_node_order(y, plan, c) == sol.order
        # Independently construct the only permitted changes to the original data.
        expected, settings = deepcopy((inst, cfg.data))
        s, b, d = key
        if s <= 3:
            rng = np.random.default_rng([20270102, 7, s, d])
            values = {0: lambda: [(1.05, 1.10, 1.20)[b]] * 3,
                      1: lambda: rng.uniform(.9, 1.1, 3),
                      2: lambda: rng.uniform(.8, 1.2, 3),
                      3: lambda: np.exp(.2 * rng.normal(size=3) - .02)}[s]()
            for task, factor in zip((2, 5, 20), values, strict=True):
                expected.workflow.tasks[task].workload *= float(factor)
        elif s == 4:
            for channel in settings["links"]["table"].values():
                channel["bw"] *= (.8, .5)[b]
        else:
            for field in ("delta_switch", "delta_sync", "delta_detect", "delta_link_rec", "delta_replan"):
                settings["recovery"][field] *= 2
        assert (y, c.data) == (expected, settings)
        assert (inst, cfg.data, sol) == original
        seen.clear()


def test_shared_draw_covers_different_plans_replicas_and_node_retry(monkeypatch):
    inst, cfg, sol = toy()
    other = sol.clone()
    other.placement[20].reverse()
    other.placement[5] = [0]
    other.order = topo_node_order(inst, other, cfg)
    seen = capture(monkeypatch)
    for plan in (sol, other):
        x.replay(inst, cfg, plan, 13, 2, 0, 8)
    y, c, plan = seen[0][:3]
    assert y.workflow.tasks == seen[1][0].workflow.tasks
    assert seen[0][2].placement != seen[1][2].placement
    base = compute_schedule(y, plan, get_factory(y, c), c)
    for k in plan.placement[20]:
        run = y.workflow.tasks[20].workload / y.continuum.nodes[k].compute
        assert base.finish[20, k] == base.start[20, k] + (run + write_io(y, 20, k, c).seconds)
    trace = {}
    Replay(y, plan, base, c).at(Fault("node", k=2), base.finish[2, 2], trace=trace)
    moved = trace["recovered"][2]
    assert moved != 2
    run = y.workflow.tasks[2].workload / y.continuum.nodes[moved].compute
    assert trace["finish"][2][moved] == trace["start"][2, moved] + (run + write_io(y, 2, moved, c).seconds)


def test_bandwidth_rebuilds_selected_source_and_fault_set(monkeypatch):
    inst, cfg, sol = toy()
    seen = capture(monkeypatch)
    original = x.unit(inst, cfg, sol)
    slower = x.replay(inst, cfg, sol, 7, 4, 1, 0)
    label = Fault("link", i=20, j=5, k=0, l=1).label()
    for (y, c, plan, report, _), source in zip(seen, (0, 1), strict=True):
        base = compute_schedule(y, plan, get_factory(y, c), c)
        assert base.input_sources[20, 5, 1] == source
        assert (label in report.per_fault) == (source == 0)
    assert slower["faults"] == original["faults"] - 1


def test_full_peaks_even_on_nominal_failure_and_infinite_delivery():
    inst, cfg, sol = toy()
    inst.deadline, inst.recovery_window = .1, .1
    result = x.replay(inst, cfg, sol, 7, 0, 2, 0)
    assert result == x.replay(inst, cfg, sol, 7, 0, 2, 0, slow=True)
    assert not result["normal"] and not result["guaranteed"]
    assert result["d_exceeded"] and result["w_exceeded"]
    assert result["overrun"] == result["c_worst"] / .1 - 1.
    inst.workflow.tasks[2].mem = 20.
    inst.continuum.nodes[2].mem_cap = 32.
    result = x.unit(inst, cfg, sol)
    assert result == x.unit(inst, cfg, sol, slow=True)
    assert result["overrun"] == result["c_worst"] == math.inf


def test_verdict_uses_epsilon_but_overrun_does_not():
    inst, cfg, sol = toy()
    reference = x.unit(inst, cfg, sol)
    for d_miss, w_miss in ((True, False), (False, True), (False, False)):
        inst.deadline = reference["c_worst"] - (2e-9 if d_miss else .5e-9)
        inst.recovery_window = reference["r_max"] - (2e-9 if w_miss else .5e-9)
        result = x.unit(inst, cfg, sol)
        assert result["d_exceeded"] == d_miss and result["w_exceeded"] == w_miss
        assert result["guaranteed"] == (not d_miss and not w_miss)
        assert result["overrun"] > 0.


def test_reject_queue_drift_and_unregistered_draw():
    inst, cfg, sol = toy()
    with pytest.raises(ValueError, match="draw"):
        x.replay(inst, cfg, sol, 7, 1, 1, 0)
    sol.order[1].reverse()
    with pytest.raises(ValueError, match="queue"):
        x.unit(inst, cfg, sol)
