"""F4.2 micro-tests for V3.3. No development data or wall-clock stopping."""
from dataclasses import replace
from itertools import islice
import json

import pytest

from gcnalns.algorithms import rc_alns_v22, rc_alns_v33
from gcnalns.algorithms.alns.solver import ALNS, deployment_key
from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.rc_alns_b_v12 import round_seed
from gcnalns.algorithms.rc_alns_v3 import V3Round
from gcnalns.algorithms.rc_alns_v32 import V32Round
from gcnalns.algorithms.rc_alns_v33 import RCALNSV33, V33Options
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.config import load_f41_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.recovery_f4 import verify_f4
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from gcnalns.experiments.runner import DEFAULT_ALGORITHMS, STOCHASTIC, make_scheduler
from test_v32 import Clock, Probe as Probe32, put, tiny


@pytest.fixture(autouse=True)
def virtual_clock(monkeypatch):
    monkeypatch.setattr(rc_alns_v22, "Clock", Clock)


class Probe(RCALNSV33):
    take = 4

    def _plan(self, inst):
        yield from islice(super()._plan(inst), self.take)


def audited(run, inst):
    sol = run.schedule(inst)
    assert sol.meta["found_feasible"] == run.feasible
    assert not {"v31", "v32", "v31_source", "v32_source"}.intersection(sol.meta)
    json.dumps(sol.meta, allow_nan=False)
    fac = get_factory(inst, run.cfg)
    prices = []
    for r in run.rounds:
        for cpu, _, price, snap, _ in r.events:
            assert cpu <= run.clock.limits[-1] and snap.meta["v33_source"]
            assert snap.order == topo_node_order(inst, snap, run.cfg)
            assert verify_f4(inst, snap, fac, run.cfg, fast=False).feasible
            base = compute_schedule(inst, snap, fac, run.cfg)
            assert compute_cost(inst, snap, base, fac, run.cfg).total == price
            prices.append(price)
    assert bool(prices) == run.feasible
    assert sol.meta["v33"]["cost"] == min(prices, default=None)
    return sol


def test_registered_opt_in_only_and_guarded_options():
    _, cfg = tiny()
    name = "RC-ALNS-v3.3"
    assert get_scheduler(name) is RCALNSV33
    assert name in STOCHASTIC and name not in DEFAULT_ALGORITHMS
    assert make_scheduler(name, cfg, seed=33).seed == 33
    with pytest.raises(ValueError, match="F4.2"):
        RCALNSV33(load_f41_config())
    assert not V33Options().refresh
    for kwargs in ({"reset_after": 0}, {"refresh_after": 0}, {"penalty_factor": .9},
                   {"refresh": True, "refresh_after": 50}, {"penalty_max": float("inf")},
                   {"penalty_max": float("nan")}, {"chain_probability": 1.}):
        with pytest.raises(ValueError):
            V33Options(**kwargs)


def test_disabled_matches_every_v32_proposal_and_verified_event(monkeypatch):
    inst, cfg = tiny((6., 3., 1.), edges=[(0, 1), (1, 2)])
    cfg["alns"]["max_iter"] = 12
    propose = V32Round._proposal
    steps = []

    def watch(self, inst, fac, cur, cur_e, names, weights):
        trial, picks = propose(self, inst, fac, cur, cur_e, names, weights)
        steps.append((self.seed, self.event_step, self.stage, deployment_key(cur),
                      deployment_key(trial) if trial is not None else None, tuple(picks)))
        return trial, picks

    monkeypatch.setattr(V32Round, "_proposal", watch)

    def trace(run, version):
        steps.clear()
        run.take = 7
        sol = run.schedule(inst)
        events = [(r.k, cpu, price, deployment_key(s), s.order, s.meta[version + "_source"], step)
                  for r in run.rounds for cpu, _, price, s, step in r.events]
        assert len(steps) == sol.meta[version]["search_iterations"] == 72
        return steps.copy(), events, deployment_key(sol), sol.order

    old = trace(Probe32(cfg, seed=7), "v32")
    for refresh in (False, True):
        opts = V33Options(enabled=False, refresh=refresh)
        assert old == trace(Probe(cfg, seed=7, options=opts), "v33")


def test_actual_moves_run_repeatedly_with_independent_replay():
    inst, cfg = tiny((6., 3., 1.), edges=[(0, 1), (1, 2)])
    cfg["alns"]["max_iter"] = 15
    run = Probe(cfg, seed=7)
    run.take = 8
    first = audited(run, inst)
    again = audited(run, inst)
    assert first.placement == again.placement and first.order == again.order
    assert first.meta["v33"]["search_iterations"] == 105
    assert first.meta["v33"]["cost"] == again.meta["v33"]["cost"]


def test_two_independent_failures_stop_probes_only_with_an_incumbent(monkeypatch):
    inst, cfg = tiny()
    inst.deadline = 7.9  # The seed is feasible. A lone copy on worker 2 is late.
    monkeypatch.setattr(V3Round, "_initial_solution", lambda *_: put(inst, cfg, [2]))
    run = Probe(cfg, seed=7)
    run.take = 9
    rows = audited(run, inst).meta["v33"]["rounds"]
    assert [r["start"] for r in rows[1:]] == ["warm", "independent"] * 2 + ["warm"] * 4
    assert [r["number"] for r in rows[1:] if r["regression"]] == [3, 6, 8]
    for j in (2, 4):
        assert rows[j]["completed"] and rows[j]["cost"] is None
        assert run.rounds[j].seed == round_seed(inst.iid, run.seed, j)
    inst.deadline = .01
    rows = audited(run, inst).meta["v33"]["rounds"]
    assert len(rows) == run.take and not run.feasible
    assert all(r["start"] == "independent" and not r["regression"] for r in rows[1:])


def test_feasible_tie_breaks_the_independent_failure_streak(monkeypatch):
    inst, cfg = tiny()
    inst.deadline = 7.9
    workers = iter([2, 1, 2, 2])
    monkeypatch.setattr(V3Round, "_initial_solution", lambda *_: put(inst, cfg, [next(workers)]))
    run = Probe(cfg)
    run.take = 11
    rows = audited(run, inst).meta["v33"]["rounds"]
    assert rows[4]["cost"] == rows[0]["cost"] and not rows[4]["improved"]
    assert [r["number"] for r in rows if r["start"] == "independent"] == [2, 4, 6, 8]


def test_regression_inherits_a_cheaper_independent_result(monkeypatch):
    inst, cfg = tiny()
    monkeypatch.setattr(V3Round, "_initial_solution", lambda *_: put(inst, cfg, [2]))
    run = Probe(cfg)
    sol = audited(run, inst)
    rows = sol.meta["v33"]["rounds"]
    assert rows[2]["improved"] and rows[3]["regression"] and rows[3]["warm_from"] == 2
    assert rows[3]["cost"] == rows[2]["cost"] and not rows[3]["improved"]
    assert sol.placement == {0: [2]} and sol.meta["v33"]["winning_round"] == 2


def one_regression_move(monkeypatch, inst, cfg, workers):
    """Keep the first two rounds at the seed price, then propose exactly one move."""
    seen = []

    def propose(self, inst, fac, cur, *args):
        self._begin_iteration()
        if getattr(self.info, "regression", False):
            seen.append(cur.placement[0][:])
            if self.event_step == 1:
                self.stage = "move"
                return put(inst, cfg, workers), ()
        return None, ()

    monkeypatch.setattr(V3Round, "_initial_solution", lambda *_: put(inst, cfg, [1]))
    monkeypatch.setattr(V32Round, "_proposal", propose)
    return seen


@pytest.mark.parametrize("refresh", [False, True])
def test_revert_to_verified_best_after_50_bad_steps_with_optional_refresh(monkeypatch, refresh):
    inst, cfg = tiny()
    # Worker 2 is cheaper and nominally timely. Its worst delivery is 11.502.
    inst.deadline = 11.501
    cfg["alns"]["max_iter"] = 51
    seen = one_regression_move(monkeypatch, inst, cfg, [2])
    run = Probe(cfg, options=V33Options(refresh=refresh))
    sol = audited(run, inst)
    row = sol.meta["v33"]["rounds"][3]
    assert seen == [[1]] + [[2]] * 49 + [[1]]
    # Residence is sampled at proposal entry. Step 1 enters feasible and
    # leaves infeasible. Step 50 resets before the next entry is counted.
    assert row["infeasible_steps"] == 49 and row["resets"] == 1
    assert row["max_multiplier"] == pytest.approx(1.05 ** 50)
    assert row["refresh_calls"] == row["refresh_completed"] == int(refresh)
    assert bool(row["refresh_events"]) == refresh
    assert sol.placement[0] == [1] and len(run.rounds[3].events) == 1


def test_refresh_cutoff_preserves_the_verified_incumbent(monkeypatch):
    inst, cfg = tiny()
    inst.deadline = 11.501
    cfg["alns"]["max_iter"] = 51
    one_regression_move(monkeypatch, inst, cfg, [2])
    original = rc_alns_v33.refresh_pool

    def expire(rnd, *args):
        assert rnd.event_step == 25
        rnd.clock.t = rnd.clock.limits[-1]
        return original(rnd, *args)

    monkeypatch.setattr(rc_alns_v33, "refresh_pool", expire)
    run = Probe(cfg, options=V33Options(refresh=True, penalty_max=2.))
    result = audited(run, inst)
    row = result.meta["v33"]["rounds"][3]
    assert row["refresh_calls"] == 1 and row["refresh_completed"] == 0
    assert row["max_multiplier"] == 2. and not row["completed"]
    assert not row["resets"] and result.placement[0] == [1]


@pytest.mark.parametrize("early,finish", [(False, None), (True, None), (True, 2.), (True, 2.01)])
def test_early_r1_and_search_share_the_same_clock_and_journal(monkeypatch, early, finish):
    inst, cfg = tiny()
    nodes = inst.continuum.nodes
    nodes[3] = replace(nodes[2], nid=3, fault_domain="3")
    cfg["alns"]["max_iter"] = 2
    one_regression_move(monkeypatch, inst, cfg, [2, 3])
    original = ALNS._full_eval

    def delay(self, inst, sol, fac):
        out = original(self, inst, sol, fac)
        if finish is not None and sol.placement[0] == [2]:
            self.clock.t = finish
        return out

    monkeypatch.setattr(ALNS, "_full_eval", delay)
    run = Probe(cfg, options=V33Options(early_r1=early))
    sol = audited(run, inst)
    row = sol.meta["v33"]["rounds"][3]
    assert row["early_r1_calls"] == int(early)
    assert row["completed"] == (finish is None)
    events = [(s.placement[0], step) for _, _, _, s, step in run.rounds[3].events]
    expected = [([1], 0), ([2, 3], 1)]
    if finish is None or finish <= 2.:
        expected.append(([2], 1 if early else 2))
    assert events == expected and sol.placement[0] == expected[-1][0]
