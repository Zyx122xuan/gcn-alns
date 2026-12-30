"""Fixed tiny F4.2 placements. No solver, clock or SLA calibration."""
from copy import deepcopy

import numpy as np

from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.v32_profile import RecoveryProfile
from gcnalns.algorithms.v32_scarcity import scarcity_move
from gcnalns.config import load_f42_config
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


def tiny(*, extra=False, domains=("a", "b", "b", "c")):
    cfg = load_f42_config()
    nodes = {k: Node(k, speed, 8., 8., 0., 0., 0., 1., "edge", domains[k],
                     cpu_util=0., mem_util=0.)
             for k, speed in enumerate((4., 2.5, 1.7, 1.6))}
    tasks = {0: Task(0, 20., ranku=20.), 1: Task(1, 8., ranku=8.)}
    if extra:
        tasks[2] = Task(2, .2, ranku=.2)
    f4 = dict(revision="4.2", external={str(i): [] for i in tasks},
              output_mb={str(i): 0. for i in tasks}, resident_mem={str(i): .1 for i in tasks})
    return Instance("tiny", Workflow("tiny", tasks, [], {}), Continuum(nodes, {}),
                    40., 3.8, {"f4": f4}), cfg


def placement(inst, cfg, hosts):
    sol = Solution(hosts, {i: len(ks) == 2 for i, ks in hosts.items()})
    sol.meta["found_feasible"] = True
    sol.order = topo_node_order(inst, sol, cfg)
    fac = get_factory(inst, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    return RecoveryProfile(inst, cfg), sol, base, fac


def test_scarcity_moves_both_hosts_of_a_protected_task_and_recovers_elsewhere():
    inst, cfg = tiny()
    profile, sol, base, fac = placement(inst, cfg, {0: [0, 1], 1: [2, 3]})
    original = deepcopy(sol)
    assert profile.recovery[1] == (0,) and profile.mandatory == {0}
    assert verify_f4(inst, sol, fac, cfg, fast=False).feasible
    # Keeping the original pair makes the static dispatch score of the
    # unique fast host too high for a single copy of the shorter task.
    for k in (2, 3):
        simple = profile.trial(sol, {1: [k]})
        assert verify_f4(inst, simple, fac, cfg, fast=False).r_max > inst.recovery_window
    trial = scarcity_move(profile, sol, base, np.random.default_rng(0))
    # Hosts 1 and 2 share a domain. Pair (1,3) has skew greater than W.
    assert set(trial.placement[0]) == {2, 3}
    assert len(trial.placement[1]) == 1 and not trial.order[0]
    assert trial.mode == {0: True, 1: False}
    assert not trial.meta and sol == original
    assert trial.order == topo_node_order(inst, trial, cfg)
    assert verify_f4(inst, trial, fac, cfg, fast=False).feasible
    assert scarcity_move(profile, sol, base, np.random.default_rng(0)) == trial


def test_moves_largest_occupant_but_leaves_smaller_one_and_preserves_isolation():
    inst, cfg = tiny(extra=True)
    profile, sol, base, _ = placement(inst, cfg, {2: [0], 0: [0, 1], 1: [2, 3]})
    for seed in range(8):
        trial = scarcity_move(profile, sol, base, np.random.default_rng(seed), focus=1)
        assert trial.order[0] == [2] and trial.mode == {2: False, 0: True, 1: False}
        assert len({inst.continuum.nodes[k].fault_domain for k in trial.placement[0]}) == 2


def test_focused_mandatory_task_and_no_alternate_domain_do_not_mutate_parent():
    inst, cfg = tiny(domains=("a", "b", "b", "b"))
    profile, sol, base, _ = placement(inst, cfg, {0: [0, 1], 1: [0, 2]})
    old = deepcopy(sol)
    for focus in (0, 1):
        assert scarcity_move(profile, sol, base, np.random.default_rng(1), focus=focus) is None
    assert sol == old


def test_no_room_for_the_retry_after_freeing_the_largest_slot():
    inst, cfg = tiny(extra=True)
    inst.continuum.nodes[0].mem_cap = 1.5
    inst.meta["f4"]["resident_mem"]["1"] = .5
    profile, sol, base, _ = placement(inst, cfg, {2: [0], 0: [0, 1], 1: [2, 3]})
    assert profile.recovery[1] == (0,)
    assert scarcity_move(profile, sol, base, np.random.default_rng(0), focus=1) is None


def test_idle_recovery_site_can_be_released_by_moving_the_target_alone():
    inst, cfg = tiny()
    profile, sol, base, _ = placement(inst, cfg, {0: [2, 3], 1: [0, 1]})
    trial = scarcity_move(profile, sol, base, np.random.default_rng(1), focus=1)
    assert trial.placement[0] == sol.placement[0]
    assert len(trial.placement[1]) == 1 and 0 not in trial.placement[1]


def test_remaining_static_load_can_favor_a_slower_retry_host():
    inst, cfg = tiny(extra=True)
    inst.recovery_window = 5.
    inst.workflow.tasks[2].workload = 8.
    profile, sol, base, _ = placement(inst, cfg, {0: [0, 1], 1: [2, 3], 2: [0]})
    assert profile.recovery[1] == (0, 1)
    # Even after moving task 0, worker 0 has two seconds of planned work.
    # Worker 1 would be empty and its extra 1.2 seconds cost less.
    trial = scarcity_move(profile, sol, base, np.random.default_rng(0), focus=1)
    assert trial.placement[2] == [0] and not trial.order[1]


def test_no_demotable_task_returns_none():
    inst, cfg = tiny()
    inst.recovery_window = 1.
    profile, sol, base, _ = placement(inst, cfg, {0: [0, 1], 1: [2, 3]})
    assert profile.mandatory == {0, 1}
    assert scarcity_move(profile, sol, base, np.random.default_rng(0)) is None
