"""F2 micro-regressions, without a search, external data or the T0 overlay."""
from copy import deepcopy
import math

import pytest

from results.v3_dev import verify_f2 as audit
from gcnalns.algorithms.base import topo_node_order
from gcnalns.config import Config, load_config
from gcnalns.core import recovery_ct as ct
from gcnalns.core.dag import compute_structural
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory


def config(impl="v1.1"):
    cfg = ct.with_f2(load_config(audit.ROOT / "config/frozen/rc_alns_v12_r3.yaml"))
    cfg.data["verifier_impl"] = impl
    return cfg


def example(cfg, work, placement, speeds, data=None):
    tasks = {i: Task(i, w, ranku=len(work)-i) for i, w in enumerate(work)}
    wf = Workflow("tiny", tasks, list(data or {}), data or {})
    nodes = {k: Node(k, speed, 100., 100., 0., 0., 0., 1., "cloud", str(k))
             for k, speed in enumerate(speeds)}
    inst = Instance("tiny", wf, Continuum(nodes, {}), 1000., 1000.)
    sol = Solution(dict(enumerate(placement)), {i: len(hosts) == 2 for i, hosts in enumerate(placement)})
    sol.order = topo_node_order(inst, sol, cfg)
    return inst, sol, get_factory(inst, cfg)


def test_f2_near_ties_force_full_grid():
    cfg = config()
    inst, sol, fac = example(cfg, [10, 10+5e-9, 2, 2], [[0], [1], [0], [1]], [10, 10, 10])
    base = compute_schedule(inst, sol, fac, cfg)
    context = ct.Context(inst, sol, base, fac, cfg)
    fault = Fault("node", k=0)
    peak, more = ct._screen_node(context, fault)
    assert context.near_ties
    assert set(ct.times(context, fault)+more) == set(ct.grid(context, 0))
    assert ct._finish_node(context, 0, peak, more) == ct.simulate_all_times(context, 0, ct.replay)


@pytest.mark.parametrize("impl", ["v1", "v1.1"])
def test_f2_checks_before_other_nodes_start(impl):
    # The T0 counterexample. The machine left idle for recovery delays Y -> Z
    # only if Y has not started at failure time.
    cfg = config(impl)
    inst, sol, fac = example(cfg, [60, 100, 20, 45], [[1], [0], [1], [2]],
                             [10, 10, 2.25], {(0, 2): 0., (2, 3): 0.})
    inst.deadline, inst.recovery_window = 39., 11.
    nodes = inst.continuum.nodes
    nodes[0].cost_coef, nodes[1].queue_wait, nodes[2].cost_coef = 2., .5, 5.
    compute_structural(inst.workflow, inst.continuum, cfg, fac)
    sol.order = topo_node_order(inst, sol, cfg)
    base = compute_schedule(inst, sol, fac, cfg)
    c = ct.Context(inst, sol, base, fac, cfg)
    y = base.start[2, 1]
    assert c.order == [0, 1, 2, 3] and y == pytest.approx(6.001)
    suffix = 22. + fac.comm_delay(1, 2, 0.)
    for t in [0., 4., 5.75, 6., y-1e-6, y, y+1e-6, 10.]:
        expected = (max(6., t+1.5)+.5+10.+suffix if t <= y else base.cmax)
        assert ct.replay(c, t, node=0) == pytest.approx(expected, abs=1e-9)
        assert ct.replay_fast(c, t, node=0) == pytest.approx(expected, abs=1e-9)
    peak = y+1.5+.5+10.+suffix
    assert ct.simulate_all_times(c, 0) == pytest.approx(peak, abs=1e-9)
    result = verify(inst, sol, fac, cfg, base)
    assert result.n_faults == 8 and not result.feasible
    assert result.per_fault_cmax["node(n0)"] == pytest.approx(peak, abs=1e-9)
    assert result.c_worst == pytest.approx(peak, abs=1e-9)
    ref = audit.verify_final(inst, sol, cfg, allow_infeasible=True)
    assert not ref["feasible"] and ref["r_max"] == pytest.approx(peak-base.cmax, abs=1e-9)
    with pytest.raises(ValueError, match="F2 recovery"):
        audit.verify_final(inst, sol, cfg)


@pytest.mark.parametrize("impl", ["v1", "v1.1"])
@pytest.mark.parametrize("name,value", [("delta_detect", 5.), ("delta_link_rec", 40.)])
def test_f2_parameter_switch_in_both_directions(impl, name, value):
    cfg = config(impl)
    changed = Config(deepcopy(cfg.data))
    changed.data["recovery"][name] = value
    inst, sol, fac = example(cfg, [4., 1.], [[0], [1]], [1., 1.], {(0, 1): 6.})
    inst.deadline = 12.
    shared = compute_schedule(inst, sol, fac, cfg)
    for settings in (cfg, changed, cfg):
        reused = verify(inst, sol, fac, settings, shared)
        fresh = verify(inst, sol, fac, settings, compute_schedule(inst, sol, fac, settings))
        ref = audit.verify_final(inst, sol, settings, allow_infeasible=True)
        assert reused.per_fault_cmax == fresh.per_fault_cmax
        assert reused.feasible == fresh.feasible == ref["feasible"] == (settings is cfg)
        assert reused.r_max == pytest.approx(ref["r_max"], abs=1e-9)


class Delays:
    def __init__(self, delays):
        self.delays = delays

    def comm_delay(self, k, l, size):
        return 0. if k == l else float(self.delays[tuple(sorted((k, l)))])


@pytest.mark.parametrize("local", [False, True])
def test_f2_link_keys_are_real_deliveries(local):
    cfg = config()
    target = 1 if local else 2
    inst, sol, _ = example(cfg, [60., 5. if local else 6.], [[0, 1], [target]],
                           [6., 5., 6.], {(0, 1): 1.})
    fac = Delays({(0, 1): 8., (0, 2): 8., (1, 2): 1.})
    base = compute_schedule(inst, sol, fac, cfg)
    assert base.eff_node[0] == 0 and base.input_sources[0, 1, target] == 1
    links = [f for f in build_fault_set(inst, sol, base) if f.kind == "link"]
    assert links == ([] if local else [Fault("link", i=0, j=1, k=1, l=2)])
    if links:
        assert ct.simulate(ct.Context(inst, sol, base, fac, cfg), links[0]) == pytest.approx(17.)
    legacy = load_config(audit.ROOT / "config/frozen/rc_alns_v12_r3.yaml")
    old = compute_schedule(inst, sol, fac, legacy)
    assert [f.k for f in build_fault_set(inst, sol, old) if f.kind == "link"] == [0]


def test_f2_effective_consumer_only_and_stable_tie():
    cfg = config()
    inst, sol, _ = example(cfg, [10., 1.], [[1, 0], [2, 3]], [1.]*4, {(0, 1): 1.})
    fac = Delays({(0, 2): 1., (1, 2): 1., (0, 3): 2., (1, 3): 3.})
    b = compute_schedule(inst, sol, fac, cfg)
    assert b.input_sources == {(0, 1, 2): 1, (0, 1, 3): 0}
    assert [f for f in build_fault_set(inst, sol, b) if f.kind == "link"] == [
        Fault("link", i=0, j=1, k=1, l=2)]


def test_slow_audit_all_times_single_charge_per_object(monkeypatch):
    cfg = config()
    inst, sol, _ = example(cfg, [2., 2.], [[0], [0]], [1., 1.])
    seen, slow = [], ct.replay

    def record(c, t, **keys):
        seen.append((t, keys))
        return slow(c, t, **keys)

    def forbidden(*args, **kw):
        raise AssertionError("fast path in independent audit")

    monkeypatch.setattr(ct, "replay", record)
    for name in ("simulate", "replay_fast", "simulate_all_times"):
        monkeypatch.setattr(ct, name, forbidden)
    monkeypatch.setattr(audit, "verify", forbidden)
    data = audit.verify_final(inst, sol, cfg)
    assert [t for t, kw in seen if "node" in kw] == [0., 2., 4.]
    assert len(seen) == 5
    # Copy 0 fails at 2, is re-run on node 0, delaying copy 1. Copy 1 fails
    # at 4. Both and the worst of the three node times finish at 7.5.
    assert data["r_max"] == pytest.approx(3.5)
    assert data["cost"] == pytest.approx(4.+.2+3.5)


@pytest.mark.parametrize("field", ["placement", "mode", "bad_host", "duplicate", "fault_domain",
                                   "cpu_cap", "mem_cap", "order", "missing_order", "active", "model"])
def test_structure_cannot_be_bypassed(field):
    cfg = config()
    inst, sol, fac = example(cfg, [1.], [[0, 1]], [1., 1.])
    if field in {"placement", "mode"}:
        getattr(sol, field).clear()
    elif field in {"bad_host", "duplicate"}:
        sol.placement[0][1] = 9 if field == "bad_host" else 0
    elif field == "fault_domain":
        inst.continuum.nodes[0].fault_domain = inst.continuum.nodes[1].fault_domain
    elif field in {"cpu_cap", "mem_cap"}:
        setattr(inst.continuum.nodes[0], field, 0.)
    elif field == "order":
        sol.order[1].clear()
    elif field == "missing_order":
        sol.order = None
    elif field == "active":
        sol.mode[0] = False
    elif field == "model":
        cfg.data["recovery"]["model"] = "first_start"
    with pytest.raises(ValueError):
        audit.verify_final(inst, sol, cfg, allow_infeasible=True)
    if field not in {"missing_order", "model"}:
        assert not verify(inst, sol, fac, cfg).feasible
        assert not verify(inst, sol, fac, cfg, feasibility_only=True).feasible


def test_unrecoverable_capacity_is_infeasible():
    cfg = config()
    inst, sol, _ = example(cfg, [1.], [[0]], [1., 1.])
    inst.continuum.nodes[1].mem_cap = 0.
    info = audit.verify_final(inst, sol, cfg, allow_infeasible=True)
    assert info["r_max"] == math.inf and not info["feasible"]
    with pytest.raises(ValueError, match="F2 recovery"):
        audit.verify_final(inst, sol, cfg)
