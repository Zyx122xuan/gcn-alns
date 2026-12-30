"""Nominal communication billing is independent of the fault set."""
from dataclasses import replace

import pytest

from gcnalns.config import Config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.schedule_eval import compute_schedule


class Links:
    def __init__(self, cross):
        self.cross = cross

    def comm_delay(self, sender, receiver, size):
        return 0. if sender == receiver else self.cross


def example(producers=(0, 1), consumers=(1, 2), cross=5., model="f3"):
    cfg = Config({"recovery": {"model": model},
                  "cost": {"comm_cost_coef": 0.5, "reserve_cost_coef": 0.25,
                           "recovery_cost_weight": 3., "communication_billing": "selected_source"}})
    wf = Workflow("tiny", {0: Task(0, 6.), 1: Task(1, 3., resource=2.)},
                  [(0, 1)], {(0, 1): 8.})
    nodes = {k: Node(k, speed, 100., 100., 0., 0., 0., 1., "cloud", str(k))
             for k, speed in enumerate([3., 2., 3., 3.])}
    inst = Instance("tiny", wf, Continuum(nodes, {}), 100., 100.)
    sol = Solution({0: list(producers), 1: list(consumers)},
                   {0: len(producers) > 1, 1: len(consumers) > 1})
    fac = Links(cross)
    return inst, sol, compute_schedule(inst, sol, fac, cfg), fac, cfg


@pytest.mark.parametrize("model", ["first_start", "f2", "f3"])
def test_source_is_chosen_per_consumer_including_the_later_copy(model):
    inst, sol, base, fac, cfg = example(model=model)
    # Producer 0 finishes first at node 0. Consumer 1's first copy reads
    # locally at node 1. Its later copy at node 2 pays for one remote input.
    assert base.eff_node == {0: 0, 1: 1}
    routes = None if model == "first_start" else {(0, 1, 1): 1, (0, 1, 2): 0}
    assert base.input_sources == routes
    assert compute_cost(inst, sol, base, fac, cfg).comm == 4.
    assert base.input_sources == routes


@pytest.mark.parametrize("producers,charge", [((0, 1), 4.), ((1, 0), 0.)])
def test_equal_arrivals_use_placement_order(producers, charge):
    inst, sol, base, fac, cfg = example(producers, (1,), cross=1.)
    assert base.input_sources[0, 1, 1] == producers[0]
    for sched in (base, replace(base, input_sources=None)):
        assert compute_cost(inst, sol, sched, fac, cfg).comm == charge


def test_historical_default_and_explicit_pair_billing():
    inst, sol, base, fac, cfg = example(consumers=(2, 3), model="f2")
    assert compute_cost(inst, sol, base, fac, cfg).comm == 8.
    cfg["cost"].pop("communication_billing")
    old = compute_cost(inst, sol, None, fac, cfg)
    assert old.comm == 16.
    cfg["cost"]["communication_billing"] = "all_pairs"
    assert compute_cost(inst, sol, base, fac, cfg) == old


def test_deployment_charges_and_penalty_have_distinct_units():
    inst, sol, base, fac, cfg = example(consumers=(2,))
    bd = compute_cost(inst, sol, base, fac, cfg, recovery_cost=2.)
    assert bd.deployment == 6. + 4. + .5
    assert bd.as_dict() == dict(compute=6., backup=5., comm=4., reserve=.5,
                                recovery=6., total=16.5)


def test_missing_data_and_unknown_billing_do_not_revert_to_pair_billing():
    inst, sol, base, fac, cfg = example()
    with pytest.raises(ValueError, match="nominal schedule"):
        compute_cost(inst, sol, None, fac, cfg)
    for routes in ({}, {(0, 1, 1): 3}):
        with pytest.raises(ValueError, match="input source"):
            compute_cost(inst, sol, replace(base, input_sources=routes), fac, cfg)
    with pytest.raises(ValueError, match="Incomplete route"):
        compute_cost(inst, sol, replace(base, input_sources=None, finish={}), fac, cfg)
    cfg["cost"]["communication_billing"] = "typo"
    with pytest.raises(ValueError, match="communication_billing"):
        compute_cost(inst, sol, base, fac, cfg)
