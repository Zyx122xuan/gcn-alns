"""Exercise the full F3 profile on small deterministic cases only."""
from copy import deepcopy

import pytest

from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.rc_alns_v3 import RCALNSV3
from gcnalns.config import REPO_ROOT, load_config, load_f3_config
from gcnalns.core import recovery_ct as ct
from gcnalns.core.dag import compute_structural
from gcnalns.core.model import Continuum, Instance, Node, Task, Workflow
from gcnalns.core.schedule_eval import compute_schedule, check_resource_feasibility
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import Clock, Cutoff
from gcnalns.experiments.verify_f3 import audit_deployment, with_prices
from gcnalns.reproductions.ra_moma_f2 import RAMOMAF2


def fixture(cfg, mem=.1):
    tasks = {i: Task(i, 10.) for i in range(3)}
    edges = [(0, 1), (0, 2)]
    wf = Workflow("tiny", tasks, edges, {e: 5. for e in edges})
    nodes = {k: Node(k, 10.+k, 10., 10., mem/2, 0., 0., 1., "cloud", str(k),
                     cpu_util=0., mem_util=mem) for k in range(4)}
    inst = Instance("demo", wf, Continuum(nodes, {}), 90., 50.)
    compute_structural(wf, inst.continuum, cfg, get_factory(inst, cfg))
    return inst


def test_f3_profile_isolated_and_auditable():
    legacy = load_config(REPO_ROOT / "config/dev/rc_alns_v2.yaml")
    before = deepcopy(legacy.data)
    cfg = load_f3_config()
    assert cfg.get("recovery.model") == "f3"
    assert cfg.get("resources.utilization") == "separate"
    assert cfg.get("cost.communication_billing") == "selected_source"
    assert legacy.data == before
    inst = fixture(cfg)
    sol = ba_heft(inst, cfg)
    a = audit_deployment(inst, sol, cfg)
    assert a["feasible"] and a["events"] >= sum(a["objects"].values())
    assert a["margin_s"] == pytest.approx(min(a["deadline_slack_s"],
                                             inst.recovery_window-a["worst_delay_s"]))
    c = a["cost"]
    assert c["total"] == pytest.approx(c["deployment"] + c["delay_penalty"])
    assert a["copies_by_tier"] == {"cloud": 6}
    more = with_prices(inst, {"cloud": 2})
    assert audit_deployment(more, sol, cfg)["cost"]["compute"] == pytest.approx(2*c["compute"])
    assert inst.continuum.nodes[0].cost_coef == 1
    for bad in ({"edge": -1}, {"foo": 1}, {"cloud": float("nan")}):
        with pytest.raises(ValueError):
            with_prices(inst, bad)
    inst.deadline = .1
    bad = audit_deployment(inst, sol, cfg)
    assert not bad["feasible"] and bad["cost"] is None
    with pytest.raises(ValueError, match="complete"):
        audit_deployment(inst, sol, ct.with_f2(cfg))


@pytest.mark.parametrize("mem", [.9, .82])
def test_ba_reserves_discrete_primary_slots(mem):
    cfg = load_f3_config()
    inst = fixture(cfg, mem)
    sol = ba_heft(inst, cfg)
    assert check_resource_feasibility(inst, sol)
    assert sum(map(len, sol.placement.values())) == 4
    # Passive recomputation still needs capacity. A valid placement alone
    # is insufficient to certify the fault scenarios.
    assert not audit_deployment(inst, sol, cfg)["feasible"]
    assert audit_deployment(inst, ba_heft(inst, cfg, backup=False), cfg)["feasible"]


def test_verification_cache_rejects_reused_id_with_changed_capacity_and_model():
    cfg = load_f3_config()
    inst = fixture(cfg)
    sol = ba_heft(inst, cfg)
    cache = {}
    alg = ALNS(cfg)
    alg._verification_cache = cache
    alg._order_sensitive_resources = False

    def run(inst):
        fac = get_factory(inst, alg.cfg)
        return alg._verify_deployment(inst, sol, fac, compute_schedule(inst, sol, fac, alg.cfg))
    assert run(inst).feasible and run(inst).feasible and alg.verification_hits == 1
    assert run(with_prices(inst, {"cloud": 2})).feasible
    assert not run(fixture(cfg, .99)).feasible
    alg.cfg = ct.with_f2(cfg)
    assert run(inst).feasible
    assert alg.verification_hits == 1 and len(cache) == 4


@pytest.mark.parametrize("method", ["V3", "V2.2", "RA"])
def test_end_to_end_solver_event_matches_offline_f3(method, monkeypatch):
    cfg = load_f3_config()
    inst = fixture(cfg)
    if method == "RA":
        solver = RAMOMAF2(cfg, 12, pop_size=6, intensify_size=1)
        solver.generations = 1
    else:
        from gcnalns.algorithms.rc_alns_v22 import RCALNSV22
        solver = (RCALNSV3 if method == "V3" else RCALNSV22)(cfg, cfg, 12)
        # Cut off a tiny smoke run after initialization, not by elapsed time.
        read = Clock.read
        def limited(clock, *, stop=True):
            if stop and solver.rounds:
                raise Cutoff
            return read(clock, stop=stop)
        monkeypatch.setattr(Clock, "read", limited)
    sol = solver.schedule(inst)
    assert solver.feasible
    check = audit_deployment(inst, sol, cfg)
    assert check["feasible"]
    event = solver.events[-1] if method == "RA" else solver.rounds[0].events[-1]
    assert event[2] == pytest.approx(check["cost"]["total"])

