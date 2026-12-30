"""F4.1 source identity, nominal timing and snapshot checks on a two-task chain."""
from copy import deepcopy
import json

import pytest

from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.heft import HEFT
from gcnalns.algorithms.placement import candidate_f4
from gcnalns.config import load_f4_config, load_f41_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Solution
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import instance_from_dict, instance_to_dict
from gcnalns.data.links import get_factory
from gcnalns.eval.metrics import evaluate, mean_queue_wait


def chain(cfg, *, layers=("cloud", "cloud"), speeds=(1., 1.), mb=10.):
    cfg["sla"]["mode"] = "explicit"
    cfg["f4"]["inputs"].update(demand_mode="provided", price_mode="provided")
    nodes = {str(k): dict(compute=speed, cpu_cap=2., mem_cap=10., load=0.,
                          cpu_util=0., mem_util=0., load_var=0., failure_rate=0.,
                          cost_coef=1., layer=layers[k], fault_domain=str(k))
             for k, speed in enumerate(speeds)}
    doc = dict(iid="chain", workflow_name="chain", deadline=100., recovery_window=20.,
               tasks={"0": {"workload": 1., "resource": 2.}, "1": {"workload": 1.}},
               edges=[[0, 1]], data={"0,1": mb}, nodes=nodes,
               meta={"f4": {"output_mb": {"0": mb, "1": 0.},
                            "external": {"0": [], "1": []}}})
    return instance_from_dict(doc, cfg)


def test_revision_explicit_upgrade_is_repeatable_and_does_not_overwrite_f4():
    old, new = load_f4_config(), load_f41_config()
    legacy = chain(old)
    snapshot = instance_to_dict(legacy)
    previous = deepcopy(snapshot)
    assert "revision" not in snapshot["meta"]["f4"]
    assert old["sla"]["scenarios"] == new["sla"]["scenarios"]
    new["sla"]["mode"] = "explicit"
    upgraded = instance_from_dict(snapshot, new)
    assert snapshot == previous
    assert upgraded.meta["f4"]["revision"] == "4.1"
    assert upgraded.recovery_window == legacy.recovery_window
    doc = json.loads(json.dumps(instance_to_dict(upgraded)))
    assert instance_to_dict(instance_from_dict(doc, new)) == doc
    with pytest.raises(ValueError, match="revision"):
        instance_from_dict(doc, old)
    for inst, cfg in ((legacy, new), (upgraded, old)):
        with pytest.raises(ValueError, match="revision"):
            compute_schedule(inst, Solution(), get_factory(inst, cfg), cfg)
        with pytest.raises(ValueError, match="revision"):
            candidate_f4(inst, cfg, 0, 0, {})
    doc["meta"]["f4"]["revision"] = "unsupported"
    with pytest.raises(ValueError, match="revision"):
        instance_from_dict(doc, new)


@pytest.mark.parametrize("dst,delay", [(0, .001), (1, .113)])
def test_same_tier_timing_queue_and_candidate_price(dst, delay):
    cfg = load_f41_config()
    inst = chain(cfg)
    sol = Solution({0: [0], 1: [dst]}, {0: False, 1: False})
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    assert base.start[1, dst] == pytest.approx(1.011 + delay)
    assert base.sched_slack[0] == pytest.approx(0.)
    assert mean_queue_wait(inst, sol, base, fac) == pytest.approx(0.)
    commits = {0: {0: base.finish[0, 0]}}
    consumer = candidate_f4(inst, cfg, 1, dst, commits)
    assert consumer.ready == pytest.approx(1.011 + delay)
    assert consumer.finish(0.) == pytest.approx(base.cmax)
    nominal = compute_cost(inst, sol, base, fac, cfg)
    assert nominal.total == pytest.approx(candidate_f4(inst, cfg, 0, 0, {}).price + consumer.price)
    assert nominal.comm == pytest.approx(0. if dst == 0 else .01)
    assert evaluate(inst, sol, cfg, "fixed")["model"] == "f4.1"


def test_first_commit_is_not_always_the_best_sender():
    cfg = load_f41_config()
    inst = chain(cfg, speeds=(1., .95))
    sol = Solution({0: [0, 1], 1: [1]}, {0: True, 1: False})
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    assert base.eff_node[0] == 0
    assert base.input_sources[0, 1, 1] == 1
    assert base.start[1, 1] == pytest.approx(base.finish[0, 1] + .001)
    assert compute_cost(inst, sol, base, fac, cfg).comm == 0.
    commits = {0: {q: base.finish[0, q] for q in (0, 1)}}
    assert candidate_f4(inst, cfg, 1, 1, commits).ready == base.start[1, 1]


def test_device_upload_and_edge_read_are_in_schedule_and_placement():
    cfg = load_f41_config()
    inst = chain(cfg, layers=("device", "edge"), mb=15.)
    sol = Solution({0: [0], 1: [1]}, {0: False, 1: False})
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    assert base.finish[0, 0] == pytest.approx(2.056)  # compute + upload + edge write
    assert base.start[1, 1] == pytest.approx(2.056 + .406)  # edge read + edge network
    assert mean_queue_wait(inst, sol, base, fac) == pytest.approx(0.)
    first = candidate_f4(inst, cfg, 0, 0, {})
    second = candidate_f4(inst, cfg, 1, 1, {0: {0: first.finish(0.)}})
    assert second.finish(0.) == pytest.approx(base.cmax)
    assert first.price == pytest.approx(1. + .015 + .075)
    assert second.price == pytest.approx(1. + .015 + .015)
    assert compute_cost(inst, sol, base, fac, cfg).total == pytest.approx(first.price + second.price)


def test_greedy_reference_and_primary_construction_use_same_tier_cost_in_time():
    # Node 1 is slightly faster, but cannot host the two-core producer.
    # Transferring 10 MB would erase its speed advantage on the child.
    cfg = load_f41_config()
    inst = chain(cfg, speeds=(1., 1.05))
    inst.continuum.nodes[1].cpu_cap = 1.
    for sol in (HEFT(cfg).schedule(inst), ba_heft(inst, cfg, backup=False)):
        assert sol.placement == {0: [0], 1: [0]}
