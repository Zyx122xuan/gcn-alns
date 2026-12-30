"""Static F4.2 layouts for directed predecessor/queue exchanges."""
from copy import deepcopy

import numpy as np

from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.v32_chain import chain_move
from gcnalns.algorithms.v32_profile import RecoveryProfile
from gcnalns.config import load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


def fixed(hosts, *, machines=((1., 1.), (2., 4.)), work=(5., 10.), edges=((0, 1),),
          mb=0., external=None, memory=64., window=100., domains=None):
    cfg = load_f42_config()
    nodes = {k: Node(k, speed, 64., memory, 0., 0., 0., price, "edge",
                     domains[k] if domains else str(k), cpu_util=0., mem_util=0.)
             for k, (speed, price) in enumerate(machines)}
    tasks = {i: Task(i, load) for i, load in enumerate(work)}
    wf = Workflow("tiny", tasks, list(edges), {e: mb for e in edges})
    fields = dict(revision="4.2", output_mb={str(i): 0. for i in tasks},
                  resident_mem={str(i): .1 for i in tasks}, external=external or {})
    inst = Instance("tiny", wf, Continuum(nodes, {}), 100., window, {"f4": fields})
    sol = Solution(dict(enumerate(hosts)), {i: len(ks) == 2 for i, ks in enumerate(hosts)})
    sol.order = topo_node_order(inst, sol, cfg)
    sol.meta["found_feasible"] = True
    sched = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    return RecoveryProfile(inst, cfg), sol, sched


def test_earlier_predecessor_pays_for_cheaper_successor():
    p, sol, sched = fixed([[0], [1]], machines=((1., 1.), (2., 4.), (2., 4.)))
    p.inst.deadline = 20.
    old = deepcopy(sol)
    trial = chain_move(p, sol, sched, np.random.default_rng(3), focus=1)
    assert trial.placement[0] in ([1], [2]) and trial.placement[1] == [0]
    assert p.price[0, trial.placement[0][0]] > p.price[0, 0] and p.price[1, 0] < p.price[1, 1]
    assert not trial.meta and trial.mode == old.mode and sol == old
    assert trial.order == topo_node_order(p.inst, trial, p.cfg)
    fac = get_factory(p.inst, p.cfg)
    assert verify_f4(p.inst, sol, fac, p.cfg, fast=False).feasible
    discounted = p.trial(sol, {1: [0]})
    assert verify_f4(p.inst, discounted, fac, p.cfg, fast=False).c_worst > p.inst.deadline
    assert verify_f4(p.inst, trial, fac, p.cfg, fast=False).feasible
    new_sched = compute_schedule(p.inst, trial, fac, p.cfg)
    assert compute_cost(p.inst, trial, new_sched, fac, p.cfg).total < compute_cost(
        p.inst, sol, sched, fac, p.cfg).total


def test_resource_check_is_atomic_even_when_each_single_move_would_overfill():
    p, sol, sched = fixed([[0], [1]], memory=1.1)
    assert p.trial(sol, {0: [1]}) is None
    assert p.trial(sol, {1: [0]}) is None
    assert chain_move(p, sol, sched, np.random.default_rng(4), focus=1).placement == {
        0: [1], 1: [0]}


def test_busy_queue_vs_idle_gap_before_an_external_input():
    p, sol, sched = fixed([[0], [0]], edges=(), work=(10., 5.))
    first, last = sol.order[0]
    trial = chain_move(p, sol, sched, np.random.default_rng(3), focus=last)
    assert trial.placement == {first: [1], last: [0]}
    p, sol, sched = fixed([[0], [0]], edges=(), work=(10., 5.),
                          external={str(last): [{"layer": "device", "mb": 10000.}]})
    assert sched.start[last, 0] > sched.finish[first, 0]
    assert chain_move(p, sol, sched, np.random.default_rng(3), focus=last) is None


def test_follows_selected_local_copy_and_keeps_mandatory_replica_in_other_domain():
    p, sol, sched = fixed([[0, 1], [0]], machines=((1., 1.), (2., 4.), (3., 9.), (4., 16.)),
                          work=(100., 1.), mb=1e6, window=3., domains=("a", "b", "c", "b"))
    assert sched.eff_node[0] == 1 and sched.input_sources[0, 1, 0] == 0
    assert p.mandatory == {0}
    trial = chain_move(p, sol, sched, np.random.default_rng(2), focus=1)
    assert trial.placement == {0: [2, 1], 1: [0]} and trial.mode[0]


def test_sole_recovery_host_cannot_become_the_only_original_copy():
    p, sol, sched = fixed([[0], [1]], work=(100., 1.), window=12.,
                          machines=((1., 1.), (10., 20.)))
    assert p.recovery[0] == (1,)
    assert chain_move(p, sol, sched, np.random.default_rng(4), focus=1) is None


def test_unfocused_chain_diversifies_and_is_seeded():
    p, sol, sched = fixed([[0], [1], [2]], work=(5., 10., 1.), edges=((0, 1), (1, 2)),
                          machines=((1., 1.), (2., 4.), (3., 9.), (4., 16.)))

    def draws():
        rng = np.random.default_rng(14)
        trials = [chain_move(p, sol, sched, rng) for _ in range(30)]
        return [t.placement for t in trials if t is not None]

    first = draws()
    assert first == draws()
    assert len({x[0][0] for x in first}) > 1
    assert any(x[0] == [0] and x[1] != [1] for x in first)
    assert all(1 <= sum(x[i] != sol.placement[i] for i in x) <= 2 for x in first)
