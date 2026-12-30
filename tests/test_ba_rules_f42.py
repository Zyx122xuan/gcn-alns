"""Hand-built single-task F4.2 plans and a synthetic CPU clock."""
import pytest

from gcnalns.algorithms import ba_rules_f42 as rules
from gcnalns.config import load_f41_config, load_f42_config
from gcnalns.core.cost import compute_cost
from gcnalns.core.model import Continuum, Instance, Node, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


class Clock:
    def __init__(self, n):
        self.limits = [n * 2.]
        self.t = 0.

    def read(self, *, stop=True):
        if stop and self.t >= self.limits[-1]:
            raise rules.Cutoff
        return self.t, self.t

    def finish(self):
        return self.read(stop=False)


@pytest.fixture(autouse=True)
def simulated_cpu(monkeypatch):
    monkeypatch.setattr(rules, "Clock", Clock)


def charge_checks(monkeypatch, *times):
    times = iter(times)
    original = rules._Trials.check

    def charge(self, *args):
        result = original(self, *args)
        self.clock.t = next(times)
        return result

    monkeypatch.setattr(rules._Trials, "check", charge)


def tiny(w=50.):
    cfg = load_f42_config()
    nodes = {k: Node(k, speed, 8., 10., 0., 0., 0., price, "edge", str(k),
                     cpu_util=0., mem_util=0.)
             for k, (speed, price) in enumerate([(2., 5.), (1., 1.), (.2, .5)])}
    fields = dict(revision="4.2", output_mb={"0": 0.}, resident_mem={"0": .1},
                  external={"0": []})
    workflow = Workflow("one", {0: Task(0, 4., ranku=4.)}, [], {})
    inst = Instance("one", workflow, Continuum(nodes, {}), 100., w, {"f4": fields})
    return inst, cfg


def confirm(inst, cfg, sol):
    fac = get_factory(inst, cfg)
    result = verify(inst, sol, fac, cfg)
    assert result.feasible == sol.meta["found_feasible"]
    expected = (compute_cost(inst, sol, compute_schedule(inst, sol, fac, cfg), fac, cfg).total
                if result.feasible else None)
    assert sol.meta["ba_rules"]["cost"] == expected
    return expected


def test_direct_cheap_retains_second_copy_while_r1_keeps_first(monkeypatch):
    inst, cfg = tiny()
    r1 = rules.BAHeftR1(cfg).schedule(inst)
    cheap = rules.BAHeftCheap(cfg).schedule(inst)
    after = rules.BAHeftR1Cheap(cfg).schedule(inst)
    assert r1.placement == after.placement == {0: [0]}
    assert cheap.placement == {0: [1]}
    assert cheap.meta["ba_rules"]["checks"] == 1
    assert confirm(inst, cfg, cheap) < confirm(inst, cfg, r1) == confirm(inst, cfg, after)

    calls = []
    original = rules.ba_heft

    def counted(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(rules, "ba_heft", counted)
    best = rules.BAHeftBestOfThree(cfg, seed=17).schedule(inst)
    assert len(calls) == 1
    assert best.meta["ba_rules"]["winner"] == rules.CHEAP
    for sol in (r1, cheap, after):
        row = sol.meta["ba_rules"]
        assert best.meta["ba_rules"]["branches"][row["method"]] == row["branches"][row["method"]]

    inst.continuum.nodes[0].cost_coef = 1.
    assert rules.BAHeftBestOfThree(cfg).schedule(inst).meta["ba_rules"]["winner"] == rules.R1


def test_cheap_failure_never_uses_a_feasible_two_copy_fallback():
    inst, cfg = tiny(w=2.1)
    for rule in (rules.BAHeftCheap, rules.BAHeftR1Cheap):
        sol = rule(cfg).schedule(inst)
        assert confirm(inst, cfg, sol) is None
        assert sol.meta["ba_rules"]["status"] == "infeasible"
        assert sol.meta["ba_rules"]["winner"] is None and sol.mode == {0: False}

    best = rules.BAHeftBestOfThree(cfg).schedule(inst)
    assert confirm(inst, cfg, best) is not None
    assert best.meta["ba_rules"]["winner"] == rules.R1
    assert best.placement == {0: [0, 1]}


def test_infeasible_seed_skips_r1_but_still_tries_direct_cheap():
    inst, cfg = tiny(w=5.)
    # The two fast machines share a domain. The second active copy runs for
    # 20s, but a single-copy retry can use another fast worker.
    inst.continuum.nodes[1].fault_domain = "0"
    inst.continuum.nodes[1].compute = 2.
    sol = rules.BAHeftBestOfThree(cfg).schedule(inst)
    assert confirm(inst, cfg, sol) is not None
    row = sol.meta["ba_rules"]
    assert row["winner"] == rules.CHEAP and row["r1_attempts"] == 0
    assert row["branches"][rules.R1]["status"] == "infeasible"
    assert row["branches"][rules.AFTER]["status"] == "seed_infeasible"
    after = rules.BAHeftR1Cheap(cfg).schedule(inst)
    assert not after.meta["found_feasible"]
    assert after.meta["ba_rules"]["status"] == "seed_infeasible"


def test_budget_crossing_rejects_late_result_and_keeps_verified_r1(monkeypatch):
    inst, cfg = tiny()
    charge_checks(monkeypatch, .2, 2.1, .2, 2.1, .2, 2.1, 2.)
    best = rules.BAHeftBestOfThree(cfg).schedule(inst)
    assert confirm(inst, cfg, best) is not None
    row = best.meta["ba_rules"]
    assert row["winner"] == rules.R1 and row["status"] == "partial"
    assert best.placement == {0: [0, 1]}
    assert row["branches"][rules.CHEAP]["status"] == "timeout"
    assert row["branches"][rules.AFTER]["status"] == "timeout"
    r1 = rules.BAHeftR1(cfg).schedule(inst)
    assert r1.placement == best.placement
    assert r1.meta["ba_rules"]["status"] == "partial"
    after = rules.BAHeftR1Cheap(cfg).schedule(inst)
    assert not after.meta["found_feasible"] and not after.placement
    assert rules.BAHeftCheap(cfg).schedule(inst).meta["found_feasible"]


def test_partial_r1_returns_last_accepted_deletion(monkeypatch):
    inst, cfg = tiny()
    inst.workflow.tasks[1] = Task(1, 1., ranku=1.)
    fields = inst.meta["f4"]
    fields["external"]["1"] = []
    fields["output_mb"]["1"] = 0.
    fields["resident_mem"]["1"] = .1
    charge_checks(monkeypatch, .1, .2, 4.1)
    sol = rules.BAHeftR1(cfg).schedule(inst)
    assert confirm(inst, cfg, sol) is not None
    assert sum(sol.mode.values()) == 1
    assert sol.meta["ba_rules"]["r1_deleted"] == 1
    assert sol.meta["ba_rules"]["status"] == "partial"


def test_failure_rates_count_missing_placements_and_do_not_mix_runs(monkeypatch):
    inst, cfg = tiny()
    first = rules.BAHeftBestOfThree(cfg).schedule(inst)
    charge_checks(monkeypatch, 2.1)
    timeout = rules.BAHeftCheap(cfg).schedule(inst)
    for n in inst.continuum.nodes.values():
        n.cpu_cap = .1
    failed = rules.BAHeftBestOfThree(cfg).schedule(inst)
    assert not failed.meta["found_feasible"]
    assert all(row["status"] == "no_capacity" for row in failed.meta["ba_rules"]["branches"].values())
    stats = rules.summarize_ba_rules([first, failed, timeout])
    assert stats[rules.BEST]["overall"]["failure_rate"] == .5
    assert stats[rules.BEST][rules.CHEAP]["failures"] == 1
    assert stats[rules.CHEAP]["overall"]["runs"] == stats[rules.CHEAP]["overall"]["timeouts"] == 1
    assert stats[rules.CHEAP]["overall"]["failure_rate"] == 1.
    assert not rules.summarize_ba_rules([])


def test_matching_model_and_replica_count_required():
    inst, cfg = tiny()
    with pytest.raises(ValueError, match="F4.2"):
        rules.BAHeftCheap(load_f41_config()).schedule(inst)
    cfg["alns"]["m_max"] = 1
    with pytest.raises(ValueError, match="m_max"):
        rules.BAHeftR1(cfg).schedule(inst)
