"""Pure-policy invariants across warm starts, every repair, restarts and gate."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.algorithms.alns.operators import REPAIR_OPS
from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.gcn_alns import GCNALNS
from gcnalns.config import Config, load_config
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.protection import check_protection_policy, forced_protection_mode
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import check_resource_feasibility
from gcnalns.data.links import get_factory


@pytest.fixture
def cfg():
    data = copy.deepcopy(load_config().data)
    data["alns"].update(max_iter=12, no_improve_stop=1, restarts=3)
    return Config(data)


@pytest.fixture
def instance():
    tasks = {i: Task(i, workload=10.0, criticality=1.0) for i in range(3)}
    nodes = {k: Node(k, compute=10.0, cpu_cap=100.0, mem_cap=100.0,
                     load=0.0, load_var=0.0, failure_rate=0.0,
                     cost_coef=1.0, layer="cloud", fault_domain=f"fd-{k}")
             for k in range(3)}
    return Instance("policy-test", Workflow("unit", tasks, [(0, 1), (1, 2)],
                                            {(0, 1): 1.0, (1, 2): 1.0}),
                    Continuum(nodes, {}), deadline=1000.0, recovery_window=100.0)


def ablation(mode):
    return {"hybrid": False, "hybrid_mode": mode}


def assert_policy(instance, sol, mode):
    # Intentionally inspect actual decisions, independently of solver metadata.
    for i in instance.workflow.tasks:
        assert sol.mode[i] is (mode == "all-active")
        assert len(sol.placement[i]) == (2 if mode == "all-active" else 1)
        assert len(set(sol.placement[i])) == len(sol.placement[i])
        if mode == "all-active":
            assert len({instance.continuum.nodes[k].fault_domain
                        for k in sol.placement[i]}) == 2


@pytest.mark.parametrize("mode", ["all-active", "all-passive"])
@pytest.mark.parametrize("repair_name", list(REPAIR_OPS))
def test_every_repair_enforces_kept_and_removed_tasks(instance, cfg, mode, repair_name):
    # Kept tasks deliberately violate the requested policy. The removed task
    # must also be repaired under it; low/high budget exercises post-repair
    # demotion/promotion that previously undid the mode choice.
    kept = [0] if mode == "all-active" else [0, 1]
    sol = Solution(placement={0: kept, 1: kept.copy()},
                   mode={0: mode != "all-active", 1: mode != "all-active"})
    r = Repairer(instance, get_factory(instance, cfg), cfg,
                 budget=1000.0 if mode == "all-active" else 0.0,
                 gcn_score=lambda i, k: k / 3,
                 gcn_mode=lambda i, k: float(mode == "all-passive"),
                 ablation=ablation(mode))
    REPAIR_OPS[repair_name](instance, sol, [2], r, 2)
    assert_policy(instance, sol, mode)
    assert check_resource_feasibility(instance, sol)


class GuidedTestSolver(GCNALNS):
    """Exercise GCN initialization and its adversarial mode hook without a model."""
    def _gcn_hook(self, instance, factory):
        return lambda i, k: (k + 1) / 3

    def _gcn_mode_hook(self, instance, factory):
        return lambda i, k: float(self.protection_mode == "all-passive")


@pytest.mark.parametrize("solver_type", [ALNS, GuidedTestSolver])
@pytest.mark.parametrize("mode", ["all-active", "all-passive"])
@pytest.mark.parametrize("iterations", [0, 12])
def test_warm_starts_search_restarts_and_final_output(instance, cfg, mode,
                                                     solver_type, iterations):
    cfg.data["alns"]["max_iter"] = iterations
    solver = solver_type(cfg, seed=7, ablation=ablation(mode))
    original = solver._quick_eval
    checked = []

    def traced(inst, sol, factory):
        assert_policy(inst, sol, mode)
        checked.append(sol.clone())
        return original(inst, sol, factory)

    solver._quick_eval = traced
    output = solver.schedule(instance)
    assert_policy(instance, output, mode)
    assert checked
    assert output.meta["protection_policy_satisfied"] is True
    factory = get_factory(instance, cfg)
    restarted = solver._restart_solution(instance, factory, output,
                                         solver._gcn_hook(instance, factory),
                                         solver._gcn_mode_hook(instance, factory))
    assert_policy(instance, restarted, mode)
    assert verify(instance, output, factory, cfg, ablation=ablation(mode)).feasible


def test_active_deadline_screen_never_downgrades_to_passive(instance, cfg):
    instance.deadline = 0.01  # Every primary and replica fails the cheap screen.
    output = ALNS(cfg, ablation=ablation("all-active")).schedule(instance)
    assert_policy(instance, output, "all-active")
    assert not output.meta["found_feasible"]
    assert not verify(instance, output, get_factory(instance, cfg), cfg,
                      ablation=ablation("all-active")).feasible


def test_capacity_failure_stays_active_but_is_not_counted_feasible(instance, cfg):
    for node in instance.continuum.nodes.values():
        node.cpu_cap = node.mem_cap = 0.5
    output = ALNS(cfg, ablation=ablation("all-active")).schedule(instance)
    assert_policy(instance, output, "all-active")
    assert not check_resource_feasibility(instance, output)
    assert not output.meta["found_feasible"]
    assert not verify(instance, output, get_factory(instance, cfg), cfg,
                      ablation=ablation("all-active")).feasible


def test_impossible_isolation_cannot_become_feasible_passive(instance, cfg):
    for node in instance.continuum.nodes.values():
        node.fault_domain = "only-domain"
    policy = ablation("all-active")
    solver = ALNS(cfg, ablation=policy)
    output = solver.schedule(instance)
    assert all(output.mode.values())
    assert output.meta["protection_policy_satisfied"] is False
    assert not output.meta["found_feasible"]
    assert not verify(instance, output, get_factory(instance, cfg), cfg,
                      ablation=policy).feasible


@pytest.mark.parametrize("mode", ["all-active", "all-passive"])
def test_final_gate_rejects_opposite_policy_even_when_sla_passes(instance, cfg, mode):
    other_active = mode == "all-passive"
    sol = Solution(placement={i: [0, 1] if other_active else [0]
                              for i in instance.workflow.tasks},
                   mode={i: other_active for i in instance.workflow.tasks})
    factory = get_factory(instance, cfg)
    assert verify(instance, sol, factory, cfg).feasible
    assert not verify(instance, sol, factory, cfg, ablation=ablation(mode)).feasible
    assert not check_protection_policy(instance, sol, ablation(mode), 2)


def test_invalid_forced_mode_is_rejected(cfg):
    with pytest.raises(ValueError, match="Unknown forced protection"):
        ALNS(cfg, ablation=ablation("typo"))
    cfg.data["alns"]["m_max"] = 1
    with pytest.raises(ValueError, match="m_max >= 2"):
        ALNS(cfg, ablation=ablation("all-active"))
    assert forced_protection_mode({"hybrid_mode": "typo"}) is None


def load_policy_reporter():
    path = Path(__file__).resolve().parents[1] / "tools/report_strict_policy_v2.py"
    spec = importlib.util.spec_from_file_location("strict_policy_report_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode", ["all-active", "all-passive"])
def test_saved_output_audit_uses_decisions_not_labels(instance, cfg, mode):
    reporter = load_policy_reporter()
    sol = ALNS(cfg, ablation=ablation(mode)).schedule(instance)
    saved = json.loads(json.dumps({"placement": sol.placement, "mode": sol.mode}))
    assert reporter.audit_policy_solution(instance, saved, mode, 2)["strict_policy_valid"]
    saved["mode"]["0"] = mode != "all-active"
    with pytest.raises(ValueError, match="Wrong actual protection mode"):
        reporter.audit_policy_solution(instance, saved, mode, 2)


@pytest.mark.parametrize("corruption", ["missing-task", "replica-count", "duplicate", "same-domain"])
def test_saved_active_output_audit_rejects_corrupted_deployment(instance, cfg, corruption):
    reporter = load_policy_reporter()
    sol = ALNS(cfg, ablation=ablation("all-active")).schedule(instance)
    saved = json.loads(json.dumps({"placement": sol.placement, "mode": sol.mode}))
    if corruption == "missing-task":
        del saved["placement"]["0"]
    elif corruption == "replica-count":
        saved["placement"]["0"] = saved["placement"]["0"][:1]
    elif corruption == "duplicate":
        saved["placement"]["0"] = [0, 0]
    else:
        for node in instance.continuum.nodes.values():
            node.fault_domain = "same"
    with pytest.raises(ValueError):
        reporter.audit_policy_solution(instance, saved, "all-active", 2)


def test_saved_output_audit_detects_capacity_violation(instance, cfg):
    reporter = load_policy_reporter()
    sol = ALNS(cfg, ablation=ablation("all-active")).schedule(instance)
    saved = json.loads(json.dumps({"placement": sol.placement, "mode": sol.mode}))
    for node in instance.continuum.nodes.values():
        node.mem_cap = 0.5
    audit = reporter.audit_policy_solution(instance, saved, "all-active", 2)
    assert audit["strict_policy_valid"]
    assert not audit["capacity_valid"]
