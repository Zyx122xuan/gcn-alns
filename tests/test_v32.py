"""V3.2 contracts on tiny fixed inputs, bounded rounds and a virtual clock."""
from copy import deepcopy
from itertools import islice, product
import json
import time

import pytest

from gcnalns.algorithms import rc_alns_v22, rc_alns_v32
from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.rc_alns_v3 import RCALNSV3, V3Round
from gcnalns.algorithms.rc_alns_v31 import RCALNSV31
from gcnalns.algorithms.rc_alns_v32 import RCALNSV32, V32Options, V32Round
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.algorithms.v32_profile import RecoveryProfile
from gcnalns.config import load_f41_config, load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.f4_io import read_io, write_io
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.core.verify_v11 import indexed
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import Cutoff
from gcnalns.experiments.runner import DEFAULT_ALGORITHMS, STOCHASTIC, make_scheduler


class Clock:
    def __init__(self, n):
        self.limits = [.1*n, .5*n, 2.*n]
        self.t = 0.
        self.start = time.process_time()

    def read(self, *, stop=True):
        if stop and self.t >= self.limits[-1]:
            raise Cutoff
        return self.t, self.t

    def finish(self):
        return self.read(stop=False)


@pytest.fixture(autouse=True)
def virtual_clock(monkeypatch):
    monkeypatch.setattr(rc_alns_v22, "Clock", Clock)


def tiny(work=(4.,), *, window=100., edges=()):
    cfg = load_f42_config()
    cfg["alns"].update(max_iter=0, segment_length=3)
    nodes = {k: Node(k, speed, 16., 16., 0., 0., 0., price, "edge", str(k),
                     cpu_util=0., mem_util=0.)
             for k, (speed, price) in enumerate([(2., 5.), (1., 1.), (.5, .1)])}
    tasks = {i: Task(i, w, ranku=w) for i, w in enumerate(work)}
    wf = Workflow("tiny", tasks, list(edges), {e: 0. for e in edges})
    f4 = dict(revision="4.2", output_mb={str(i): 0. for i in tasks},
              resident_mem={str(i): .1 for i in tasks}, external={str(i): [] for i in tasks})
    return Instance("tiny", wf, Continuum(nodes, {}), 100., window, {"f4": f4}), cfg


def put(inst, cfg, *hosts):
    sol = Solution({i: list(ks) for i, ks in enumerate(hosts)},
                   {i: len(ks) == 2 for i, ks in enumerate(hosts)})
    sol.order = topo_node_order(inst, sol, cfg)
    return sol


class Probe(RCALNSV32):
    take = 4

    def _plan(self, inst):
        yield from islice(super()._plan(inst), self.take)


def audited(run, inst):
    result = run.schedule(inst)
    assert result.meta["found_feasible"] == run.feasible
    assert "v31" not in result.meta and "v31_source" not in result.meta
    json.dumps(result.meta, allow_nan=False)
    fac = get_factory(inst, run.cfg)
    costs = []
    for row in run.rounds:
        for cpu, _, price, sol, _ in row.events:
            assert cpu <= run.clock.limits[-1] and sol.meta["v32_source"]
            assert sol.order == topo_node_order(inst, sol, run.cfg)
            assert verify_f4(inst, sol, fac, run.cfg, fast=False).feasible
            base = compute_schedule(inst, sol, fac, run.cfg)
            assert compute_cost(inst, sol, base, fac, run.cfg).total == price
            costs.append(price)
    assert bool(costs) == run.feasible
    assert result.meta["v32"]["cost"] == min(costs, default=None)
    return result


def test_necessary_bound_includes_parallel_external_reads_and_device_commit():
    inst, cfg = tiny()
    inst.continuum.nodes[0].layer = "device"
    inputs = [{"layer": "cloud", "mb": 10.}, {"layer": "edge", "mb": 12.}]
    inst.meta["f4"]["external"]["0"] = inputs
    inst.meta["f4"]["output_mb"]["0"] = 5.
    read = max(read_io(inst, x["layer"], 0, x["mb"], cfg).seconds for x in inputs)
    bound = 1.5 + read + 2. + write_io(inst, 0, 0, cfg).seconds
    inst.recovery_window = bound
    prof = RecoveryProfile(inst, cfg)
    assert prof.lower[0, 0] == pytest.approx(bound) and 0 in prof.recovery[0]
    inst.recovery_window -= 1.e-6
    assert 0 not in RecoveryProfile(inst, cfg).recovery[0]


def test_sole_recovery_target_cannot_host_single_but_can_share_domain_with_retry():
    inst, cfg = tiny(window=3.501)
    inst.continuum.nodes[1].fault_domain = "0"
    p = RecoveryProfile(inst, cfg)
    assert p.recovery[0] == (0,) and not p.mandatory
    assert not p.allowed_single(0, 0) and p.allowed_single(0, 1)
    original = put(inst, cfg, [0])
    protect = p.protect(original)
    assert original.placement == {0: [0]} and protect.placement == {0: [0, 2]}
    assert not verify_f4(inst, original, get_factory(inst, cfg), cfg, fast=False).feasible
    assert verify_f4(inst, put(inst, cfg, [1]), get_factory(inst, cfg), cfg, fast=False).feasible
    inst.continuum.nodes[0].mem_cap = .01
    p = RecoveryProfile(inst, cfg)
    assert p.mandatory == {0} and 0 not in p.hosts[0]


def test_no_lower_bound_prunes_any_verified_tiny_deployment():
    inst, cfg = tiny((5., 2.), edges=[(0, 1)])
    fac = get_factory(inst, cfg)
    feasible = impossible_single = 0
    for W in (2.501, 4.001, 8.):
        inst.recovery_window = W
        p = RecoveryProfile(inst, cfg)
        for pair in product(((0,), (1,), (2,), (0, 1), (0, 2), (1, 2)), repeat=2):
            sol = put(inst, cfg, *pair)
            verified = verify_f4(inst, sol, fac, cfg, fast=False)
            forbidden = list(p.forbidden(sol))
            if forbidden:
                assert not verified.feasible
                impossible_single += 1
            feasible += verified.feasible
    assert feasible and impossible_single


def test_locked_control_path_certificate_is_one_sided_and_optional():
    inst, cfg = tiny((4., 3., 1.), edges=[(0, 1), (1, 2)])
    inst.meta["f4"]["external"]["0"] = [{"layer": "cloud", "mb": 1000.}]
    inst.deadline = 45.
    hit = RecoveryProfile(inst, cfg).deadline_witness()
    assert hit["path"] == [0, 1, 2] and hit["lower_s"] > inst.deadline
    fac = get_factory(inst, cfg)
    for pair in ([0], [0, 1], [2, 1]):
        sol = put(inst, cfg, pair, [1, 0], [0, 1])
        assert verify_f4(inst, sol, fac, cfg, fast=False).c_worst >= hit["lower_s"]
    inst.deadline = hit["lower_s"]
    assert RecoveryProfile(inst, cfg).deadline_witness() is None
    inst.deadline = 45.
    inst.workflow.data[1, 2] = 1.
    assert RecoveryProfile(inst, cfg).deadline_witness() is None


def test_file_witness_counts_one_batch_and_only_the_largest_retry_on_the_same_host():
    inst, cfg = tiny((4., 3., 1.), edges=[(0, 1), (1, 2)])
    inst.deadline = 1.
    sizes = [400_000_000, 600_000_000]
    inst.meta["f4"]["external"]["0"] = [dict(layer="cloud", mb=1000., files_bytes=sizes)]
    profile = RecoveryProfile(inst, cfg)
    old = profile.deadline_witness()
    cfg["f4"]["external_retry"] = "file"
    new = profile.deadline_witness()
    assert old["read_s"] == new["read_s"] == read_io(inst, "cloud", 0, 1000., cfg).seconds
    saved = new["read_s"] - read_io(inst, "cloud", 0, 600., cfg).seconds
    assert new["lower_s"] == pytest.approx(old["lower_s"] - saved)
    sizes.reverse()
    assert new == profile.deadline_witness()
    inst.deadline = new["lower_s"]
    assert profile.deadline_witness() is None
    cfg["f4"]["external_retry"] = "request"
    assert profile.deadline_witness() is not None


def test_registered_opt_in_only_and_guarded_options():
    _, cfg = tiny()
    for cls in (RCALNSV3, RCALNSV31, RCALNSV32):
        assert get_scheduler(cls.name) is cls
        assert cls.name in STOCHASTIC and cls.name not in DEFAULT_ALGORITHMS
        assert make_scheduler(cls.name, cfg, seed=32).seed == 32
    with pytest.raises(ValueError, match="F4.2"):
        RCALNSV32(load_f41_config())
    with pytest.raises(ValueError):
        V32Options(scarcity_probability=.8, chain_probability=.1)
    with pytest.raises(ValueError):
        V32Options(chain_probability=float("nan"))
    cfg["alns"]["m_max"] = 1
    with pytest.raises(ValueError):
        RCALNSV32(cfg)


def test_projections_and_r1_cannot_strip_mandatory_pair_or_leak_between_calls():
    inst, cfg = tiny(window=2.1)
    run = Probe(cfg)
    cfg0 = deepcopy(cfg.data)
    sol = audited(run, inst)
    data = sol.meta["v32"]
    assert data["mandatory_tasks"] == [0] and data["rounds"][0]["bound_rejections"] >= 2
    assert len(sol.placement[0]) == 2 and sol.meta["v32_source"] == "ba_heft"
    inst.recovery_window = 100.
    again = audited(run, inst)
    assert not again.meta["v32"]["mandatory_tasks"] and again.meta["v32"]["winning_round"] == 0
    assert again.meta["v32_source"] == "cheap_before_r1" and cfg0 == cfg.data


def test_group_skips_mandatory_and_swaps_away_from_sole_retry_location():
    inst, cfg = tiny((12., 4.), window=4.)
    inst.continuum.nodes[0].cost_coef = .1
    run = Probe(cfg)
    p = RecoveryProfile(inst, cfg)
    assert p.mandatory == {0} and p.recovery[1] == (0,)
    opts = V32Options(group_probability=1., scarcity_probability=0., chain_probability=0.)
    cur = V32Round(cfg, 31, profile=p, policy=opts, options=run.finder.options, v3=run.v3)
    cur.clock, cur.pending, cur.event_step, cur.iterations = Clock(2), False, 0, []
    parent = put(inst, cfg, [0, 1], [0, 1])
    for _ in range(10):
        trial, picks = cur._proposal(inst, None, parent, None, None, None)
        assert trial.placement == {0: [0, 1], 1: [1]} and not picks
        assert trial.order == topo_node_order(inst, trial, cfg)
    assert parent.placement[1] == [0, 1] and cur.info.group_moves == cur.event_step == 10


def test_independent_start_and_restart_restore_missing_protection(monkeypatch):
    inst, cfg = tiny(window=2.1)
    run = Probe(cfg)
    p = RecoveryProfile(inst, cfg)
    cur = V32Round(cfg, 3, profile=p, policy=run.policy, options=run.finder.options, v3=run.v3)
    lone = put(inst, cfg, [0])
    for method in ("_initial_solution", "_restart_solution"):
        monkeypatch.setattr(V3Round, method, lambda *_: lone)
        repaired = getattr(cur, method)(inst)
        assert repaired.placement == {0: [0, 1]} and not list(p.forbidden(repaired))
    assert cur.info.protected_repairs == 2 and lone.placement == {0: [0]}


def test_bounded_search_replays_journal_and_reports_each_guided_attempt_once():
    inst, cfg = tiny((6., 3., 1.), edges=[(0, 1), (1, 2)])
    cfg["alns"]["max_iter"] = 12
    opts = V32Options(group_probability=0., scarcity_probability=.5, chain_probability=.5)
    run = Probe(cfg, seed=7, options=opts)
    result = audited(run, inst)
    stats = result.meta["v32"]
    rows = stats["rounds"]
    assert [row["start"] for row in rows] == ["ba_heft", "warm", "independent", "warm"]
    assert stats["search_iterations"] == 36
    for row in rows[1:]:
        assert row["chain_attempts"] and row["scarcity_attempts"]
        assert row["chain_attempts"] + row["scarcity_attempts"] == row["iterations"]
    again = audited(run, inst)
    assert again.placement == result.placement and again.meta == result.meta


@pytest.mark.parametrize("late", [False, True])
def test_new_move_exactly_at_limit_is_eligible_but_late_move_is_not(monkeypatch, late):
    inst, cfg = tiny()
    cfg["alns"]["max_iter"] = 1
    run = Probe(cfg, options=V32Options(scarcity_probability=1., chain_probability=0., group_probability=0.))
    monkeypatch.setattr(rc_alns_v32, "scarcity_move", lambda *a, **kw: put(inst, cfg, [2]))
    original = ALNS._full_eval

    def delay(self, *args):
        out = original(self, *args)
        if self.stage == "scarcity":
            self.clock.t = 2. + (.01 if late else 0.)
        return out

    monkeypatch.setattr(ALNS, "_full_eval", delay)
    result = audited(run, inst)
    assert result.placement[0] == ([1] if late else [2])
    assert result.meta["v32_source"] == ("cheap_before_r1" if late else "scarcity")
    assert not result.meta["v32"]["rounds"][1]["completed"]


def test_profile_preparation_uses_existing_cpu_clock(monkeypatch):
    inst, cfg = tiny()
    run = Probe(cfg)
    original = rc_alns_v32.RecoveryProfile

    def delayed(*args):
        p = original(*args)
        run.clock.t = 2.01
        return p

    monkeypatch.setattr(rc_alns_v32, "RecoveryProfile", delayed)
    result = audited(run, inst)
    assert result.meta["v32"]["budget_cpu_s"] == 2. and not run.feasible
    assert len(run.rounds) == 1 and not run.rounds[0].events


def test_no_capacity_is_not_a_solution():
    inst, cfg = tiny()
    for node in inst.continuum.nodes.values():
        node.cpu_cap = .01
    run = Probe(cfg)
    result = audited(run, inst)
    assert not run.feasible and not result.placement and len(run.rounds) == 2
    assert all(x["construction_failed"] for x in result.meta["v32"]["rounds"])


def test_replay_hint_separates_static_load_delay_from_late_delivery():
    inst, cfg = tiny((12., 4.), window=4.)
    run = Probe(cfg)
    p = RecoveryProfile(inst, cfg)
    cur = V32Round(cfg, 3, profile=p, policy=run.policy, options=run.finder.options, v3=run.v3)
    cur.view = indexed(inst)
    # Task 0 occupies the sole W-capable node in the static load score.
    sol = put(inst, cfg, [0, 2], [2])
    sched = compute_schedule(inst, sol, get_factory(inst, cfg), cfg)
    key = ("task", 1, 0)
    assert cur._hint((sol, sched, key)) == (True, 1)
    assert cur._hint((sol, sched, ("node", 2))) == (True, 1)
    inst.recovery_window = 100.
    inst.deadline = sched.cmax + .1
    assert cur._hint((sol, sched, key)) == (False, 1)
    assert cur.info.delay_hints == 2 and cur.info.deadline_hints == 1


def test_normal_proposals_cannot_leave_a_mandatory_task_unprotected(monkeypatch):
    inst, cfg = tiny(window=2.1)
    opts = V32Options(group_probability=0., scarcity_probability=0., chain_probability=0.)
    run = Probe(cfg, options=opts)
    parent = put(inst, cfg, [0, 1])
    cur = V32Round(cfg, 3, profile=RecoveryProfile(inst, cfg), policy=opts,
                   options=run.finder.options, v3=run.v3)
    monkeypatch.setattr(V3Round, "_proposal",
                        lambda *_: (put(inst, cfg, [0]), ("few", "joint")))
    trial, picks = cur._proposal(inst, None, parent, None, None, None)
    assert trial.mode[0] and picks == ("few", "joint")
    assert cur.info.protected_repairs == 1
