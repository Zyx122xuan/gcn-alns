"""Deterministic synthetic probes of T1's actual search branches, before T2.

Only warm starts, move choices and small iteration limits are controlled.
No workflow file, clock cutoff, fabricated score or feasibility result is used.
"""
from collections import Counter
from itertools import islice

import pytest

from gcnalns.algorithms import rc_alns_v3 as v3
from gcnalns.algorithms.alns import solver
from gcnalns.algorithms.base import topo_node_order
from gcnalns.core.model import Solution
from gcnalns.core.recovery import estimate_rmax
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from results.v3_dev.verify_f2 import verify_final
from test_v3_operators_f2 import configs, fixture


class Probe(v3.RCALNSV3):
    """Take at most two searches and retain the real round objects."""
    def _plan(self, instance):
        self.observed = []
        count = 2 + int(self.v3.seed and self.v3.m_max > 1)
        for mode, cur in islice(super()._plan(instance), count):
            self.observed.append(cur)
            yield mode, cur


def setup_run(*, r1=True, steps=20, stop=100, tree=True, window=1000., **opts):
    lite, cfg = configs()
    for c in (lite, cfg):
        c.data["alns"].update(max_iter=steps, no_improve_stop=stop, restarts=2, r1=r1)
    inst = fixture(cfg, n=4, tree=tree, window=window)
    return Probe(lite, cfg, 973, options=v3.V3Options(**opts)), inst, cfg


def assignment(inst, cfg, hosts):
    sol = Solution({i: list(hosts) for i in inst.workflow.tasks},
                   {i: len(hosts) > 1 for i in inst.workflow.tasks})
    sol.order = topo_node_order(inst, sol, cfg)
    return sol


@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("hosts,window", [([0, 2], 3.6), ([0], 5.)])
def test_estimate_can_veto_but_cannot_certify(monkeypatch, exact, hosts, window):
    s, inst, cfg = setup_run(exact=exact, r1=False, seed=False, restart=False,
                             steps=0, window=window)
    sol = assignment(inst, cfg, hosts)
    fac = get_factory(inst, cfg)
    sched = compute_schedule(inst, sol, fac, cfg)
    estimated_ok = estimate_rmax(inst, sol, sched, fac, cfg) <= window
    ref = verify_final(inst, sol, cfg, allow_infeasible=True)
    # Two real disagreements: the estimate overstates the delay on one
    # deployment and understates it on the other.
    assert bool(estimated_ok) != ref["feasible"]
    assert ref["feasible"] == (len(hosts) == 2)
    monkeypatch.setattr(v3.V3Round, "_initial_solution", lambda *_: sol.clone())
    s.schedule(inst)
    assert len(s.rounds) == 1
    assert bool(s.rounds[0].misses) == (exact or estimated_ok)
    assert s.feasible == (exact and ref["feasible"])
    if s.feasible:
        assert s.rounds[0].events[-1][2] == pytest.approx(ref["cost"])


@pytest.mark.parametrize("feedback", [True, False])
def test_feedback_changes_acceptance_while_both_reject_invalid_archive(monkeypatch, feedback):
    s, inst, cfg = setup_run(feedback=feedback, tree=False, r1=False, seed=False,
                             restart=False, steps=2, window=2.1)
    good, cheap = (assignment(inst, cfg, nodes) for nodes in ([0, 2], [0]))
    first = verify_final(inst, good, cfg)
    other = verify_final(inst, cheap, cfg, allow_infeasible=True)
    assert not other["feasible"] and other["cost"] < first["cost"]
    hints, parents = [], []

    def warm(self, *_):
        self.T0 = 1e-8
        return good.clone()

    def move(self, inst, cand, key):
        hints.append(key)
        parents.append(cand.placement[0][:])
        return list(inst.workflow.tasks)

    def cheap_repair(inst, cand, *_):
        trial = cheap.clone()
        cand.placement, cand.mode, cand.order = trial.placement, trial.mode, trial.order
        return cand

    monkeypatch.setattr(v3.V3Round, "_initial_solution", warm)
    monkeypatch.setattr(v3.V3Round, "_roulette",
                        lambda self, names, w: "violated" if "violated" in names else "insert")
    monkeypatch.setattr(v3, "violated_removal", move)
    monkeypatch.setitem(v3.REPAIR_OPS, "insert", cheap_repair)
    s.schedule(inst)
    assert s.observed[0].pool_simulations > 0
    assert parents[0] == [0, 2] and hints[0] is None
    # The invalid but cheaper proposal is accepted as a search state only
    # when the violation penalty is off. Its location can still guide removal.
    assert parents[1] == ([0, 2] if feedback else [0])
    assert (hints[1] is None) == feedback
    assert len(s.rounds[0].events) == 1
    assert s.rounds[0].events[0][3].placement == good.placement


@pytest.mark.parametrize("off", [None, "joint", "few", "guide"])
def test_only_requested_operators_disappear(monkeypatch, off):
    s, inst, _ = setup_run(seed=False, restart=False, steps=10,
                           **({off: False} if off else {}))
    choices, calls = [], Counter()
    optional = {"joint": "joint_repair", "few": "few_removal",
                "violated": "violated_removal", "promote": "promote_repair"}

    def cycle(self, names, weights):
        assert set(weights) == set(names)
        choices.append(tuple(names))
        return names[self.event_step % len(names)]

    monkeypatch.setattr(v3.V3Round, "_roulette", cycle)
    for label, fun in optional.items():
        def counted(*args, _label=label, _fn=getattr(v3, fun), **kwargs):
            calls[_label] += 1
            return _fn(*args, **kwargs)
        monkeypatch.setattr(v3, fun, counted)
    s.schedule(inst)
    excluded = {"guide": {"violated", "promote"}, None: set()}.get(off, {off})
    assert set(calls) == set(optional) - excluded
    assert len(choices) == 20
    for destroy, repair in zip(choices[::2], choices[1::2]):
        assert set(destroy) == {"random", "criticality", "congested", "few", "violated"} - excluded
        assert set(repair) == {"insert", "min_cost", "joint", "promote"} - excluded


@pytest.mark.parametrize("r1", [True, False])
def test_r1_switch_covers_ba_and_every_search(monkeypatch, r1):
    s, inst, cfg = setup_run(r1=r1, steps=0, tree=False)
    start = assignment(inst, cfg, [0, 2])
    monkeypatch.setattr(v3.V3Round, "_initial_solution", lambda *_: start.clone())
    original, calls = solver.prune_replicas, []

    def observe(cur, *args):
        calls.append(cur)
        return original(cur, *args)

    monkeypatch.setattr(solver, "prune_replicas", observe)
    s.schedule(inst)
    assert [r.mode for r in s.rounds] == ["ba_heft", "search", "search"]
    assert calls == (s.observed if r1 else [])
    for r in s.rounds:
        assert bool(r.r1_calls) == r1
        assert bool(r.r1_removed) == r1
        assert len(r.events) == 1 + r.r1_removed
        assert verify_final(inst, r.events[-1][3], cfg)["cost"] == pytest.approx(r.events[-1][2])


@pytest.mark.parametrize("restart", [True, False])
def test_restart_switch_changes_both_levels(monkeypatch, restart):
    s, inst, _ = setup_run(restart=restart, steps=16, stop=1, tree=False)
    original, calls = v3.V3Round._restart_solution, []

    def observe(cur, *args):
        calls.append(cur)
        return original(cur, *args)

    monkeypatch.setattr(v3.V3Round, "_restart_solution", observe)
    s.schedule(inst)
    searches = s.observed[1:]
    assert len(searches) == (2 if restart else 1)
    for cur in searches:
        assert calls.count(cur) == cur.inner_restarts == cur.restarts == (2 if restart else 0)


@pytest.mark.parametrize("seed,limit", [(True, 2), (False, 2), (True, 1)])
def test_passive_is_enforced_on_all_trials_not_just_winners(monkeypatch, seed, limit):
    s, inst, _ = setup_run(seed=seed, m_max=limit, window=.1, steps=40)
    widths = []
    original = v3.V3Round._quick_eval

    def observe(cur, inst, sol, fac):
        widths.extend(len(hosts) for hosts in sol.placement.values())
        assert all(sol.mode[i] == (len(h) > 1) for i, h in sol.placement.items())
        return original(cur, inst, sol, fac)

    monkeypatch.setattr(v3.V3Round, "_quick_eval", observe)
    s.schedule(inst)
    ba = ["ba_heft"] if seed and limit > 1 else []
    assert [r.mode for r in s.rounds] == ba + ["search", "search"]
    assert [r.seed for r in s.rounds if r.mode == "search"] == [
        v3.v12.round_seed(inst.iid, 973, j) for j in (1, 2)]
    assert min(widths) == 1 and max(widths) == limit
    assert all(cur.m_max == limit for cur in s.observed)
