"""Critical-time recovery model: hand-computed cases, and replay_fast against replay."""
import random
from copy import deepcopy
from dataclasses import fields, replace

import pytest

from gcnalns.algorithms import rc_alns_v22 as v22
from gcnalns.algorithms.ba_heft import ba_heft
from gcnalns.algorithms.rc_alns_v3 import RCALNSV3, V3Options
from gcnalns.config import Config, load_config
from gcnalns.core import recovery_ct as ct
from gcnalns.core.fault_set import Fault, build_fault_set
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import simulate_fault, verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import load_instance
from gcnalns.data.links import LinkFactory, get_factory

OLD = load_config("config/frozen/rc_alns_v12_r3.yaml")
NEW = ct.with_f2(OLD)
SMALL = ("results/v11_search_dev/panel.csv", "small")


def build(works, edges, placement, costs=(1.0, 1.0, 1.0), queue=0.0):
    """Nodes of speed 10 in separate domains. Transfers carry no data, so only latency remains."""
    tasks = {i: Task(tid=i, workload=10.0*w, resource=1.0, mem=1.0) for i, w in enumerate(works)}
    for i, t in tasks.items():
        t.ranku = float(len(works)-i)
    nodes = {k: Node(nid=k, compute=10.0, cpu_cap=100.0, mem_cap=100.0, load=0.0, load_var=0.0,
                     failure_rate=0.0, cost_coef=c, layer="cloud", fault_domain=f"d{k}")
             for k, c in enumerate(costs)}
    wf = Workflow(name="unit", tasks=tasks, edges=edges, data={e: 0.0 for e in edges})
    inst = Instance(iid="unit", workflow=wf, continuum=Continuum(nodes=nodes, links={}),
                    deadline=1000.0, recovery_window=1000.0)
    sol = Solution(placement=placement, mode={i: len(v) > 1 for i, v in placement.items()})
    fac = LinkFactory(nodes, NEW)
    return inst, sol, compute_schedule(inst, sol, fac, NEW), fac


def run(case, fault, cfg=NEW):
    inst, sol, base, fac = case
    return simulate_fault(inst, sol, base, fault, fac, cfg)


def test_passive_task_is_lost_just_before_it_finishes():
    case = build([10], [], {0: [0]})
    wait = case[0].continuum.nodes[1].queue_wait
    assert run(case, Fault("node", k=0)) == pytest.approx(10+1.5+wait+10)
    assert run(case, Fault("node", k=0), OLD) == pytest.approx(0+1.5+wait+10)


def test_finished_work_on_the_recovery_node_is_not_moved():
    # Node 1 is by far the cheapest and has finished task 1 at t = 1, long before the fault at 10.
    # The former simulator would queue it behind the recovered task 0.
    case = build([10, 1], [], {0: [0], 1: [1]}, costs=(50.0, 1.0, 50.0))
    inst, sol, base, fac = case
    c = ct.Context(inst, sol, base, fac, NEW)
    wait = inst.continuum.nodes[1].queue_wait
    assert ct.replay(c, 10.0, node=0) == pytest.approx(10+1.5+wait+10)
    assert run(case, Fault("node", k=0)) == pytest.approx(10+1.5+wait+10)


def test_each_hosted_copy_gives_a_time_and_the_worst_is_kept():
    case = build([2, 10], [], {0: [0], 1: [0]})
    inst, sol, base, fac = case
    c = ct.Context(inst, sol, base, fac, NEW)
    assert ct.times(c, Fault("node", k=0)) == [2.0, 12.0]
    each = [ct.replay(c, t, node=0) for t in (2.0, 12.0)]
    assert run(case, Fault("node", k=0)) == max(each) == each[1]


def test_switch_only_when_the_copy_in_use_is_lost():
    case = build([10], [], {0: [0, 1]})
    assert run(case, Fault("node", k=0)) == pytest.approx(10+2.0)
    case = build([1, 10], [], {0: [0], 1: [0, 1]})   # copy on node 0 ends at 11, on node 1 at 10
    assert run(case, Fault("task", i=1, k=0)) == pytest.approx(10.0)
    assert run(case, Fault("task", i=1, k=1)) == pytest.approx(12.0)


def test_link_waits_and_sends_again():
    case = build([1, 1], [(0, 1)], {0: [0], 1: [1]})
    delay = case[3].comm_delay(0, 1, 0.0)
    assert run(case, Fault("link", i=0, j=1, k=0, l=1)) == pytest.approx(1+delay+2+delay+1)


def test_unknown_model_is_rejected():
    data = deepcopy(OLD.data)
    data["recovery"]["model"] = "typo"
    with pytest.raises(ValueError):
        run(build([1], [], {0: [0]}), Fault("task", i=0, k=0), Config(data))


def test_fast_replay_and_early_exit_match_the_reference():
    from results.v2_dev.panel_run import read_panel
    rows = [r for r in read_panel() if r["group"] == SMALL[1]]
    rng, checked = random.Random(2026), 0
    for row in rows[::15]:
        inst = load_instance(row["path"], NEW)
        fac, nodes = get_factory(inst, NEW), inst.continuum.nodes
        sols = [ba_heft(inst, NEW), ba_heft(inst, NEW, backup=False)]
        few = rng.sample(sorted(nodes), 8)           # long queues
        placement = {}
        for i in inst.workflow.tasks:
            a = rng.choice(few)
            others = [k for k in few if nodes[k].fault_domain != nodes[a].fault_domain]
            placement[i] = [a]+([rng.choice(others)] if others and rng.random() < 0.5 else [])
        sols.append(Solution(placement=placement, mode={i: len(v) > 1 for i, v in placement.items()}))
        for sol in sols:
            base = compute_schedule(inst, sol, fac, NEW)
            c = ct.Context(inst, sol, base, fac, NEW)
            assert ct.replay(c, 1e18) == base.cmax            # no fault: the base schedule
            assert ct.replay(c, -1.0) == pytest.approx(base.cmax)
            for f in build_fault_set(inst, sol, base):
                assert ct.simulate(c, f, ct.replay) == ct.simulate(c, f)
                checked += 1
            plain = Config(dict(NEW.data, verifier_impl="v1", verifier_e1=False))
            a, b = (verify(inst, sol, fac, cfg) for cfg in (NEW, plain))
            assert a.per_fault == b.per_fault and a.feasible == b.feasible
            quick = verify(inst, sol, fac, NEW, feasibility_only=True)
            assert quick.feasible == a.feasible
    assert checked > 500


class _Short(RCALNSV3):
    """Two search rounds of 60 steps, on a clock that never ends."""

    def _plan(self, instance):
        for n, (mode, r) in enumerate(super()._plan(instance)):
            if n == 3:
                return
            r.max_iter = 60
            yield mode, r


@pytest.fixture
def long_clock(monkeypatch):
    clock = v22.Clock
    monkeypatch.setattr(v22, "Clock", lambda n: clock(1000*n))


def _solve(row, options=None):
    lite = ct.with_f2(load_config("config/dev/rc_alns_v2.yaml"))
    lite.data["v2"].update(pool=True, guide=True, lite=True, k=5, objective_feedback=True)
    inst = load_instance(row["path"], NEW)
    s = _Short(lite, NEW, 7, options=options)
    return inst, s, s.schedule(inst)


def _tight():
    from results.v2_dev.panel_run import read_panel
    return next(r for r in read_panel()
                if r["group"] == "small" and r["sla"] == "tight")


def test_v3_returns_a_verified_deployment_and_repeats(long_clock):
    inst, s, sol = _solve(_tight())
    assert [r.mode for r in s.rounds] == ["ba_heft", "search", "search"]
    plain = Config(dict(NEW.data, verifier_impl="v1", verifier_e1=False))
    assert s.feasible and verify(inst, sol, get_factory(inst, NEW), plain).feasible
    again = _solve(_tight())[2]
    assert (sol.placement, sol.mode, sol.order) == (again.placement, again.mode, again.order)


def test_every_switch_changes_the_search(long_clock):
    def trace(options):
        _, s, _ = _solve(_tight(), options)
        return [(r.mode, r.iterations, [e[2] for e in r.events]) for r in s.rounds]

    full = trace(None)
    for f in fields(V3Options):
        off = 1 if f.name == "m_max" else False
        out = trace(replace(V3Options(), **{f.name: off}))
        assert out != full, f.name
    _, s, _ = _solve(_tight(), V3Options(m_max=1))
    assert all(len(v) == 1 for r in s.rounds for e in r.events for v in e[3].placement.values())


def test_plan_hides_perturbed_times_from_the_choice_of_recovery_node():
    case = build([10], [], {0: [0]}, costs=(50.0, 1.0, 2.0))
    inst, sol, base, fac = case
    other = build([10], [], {0: [0]}, costs=(50.0, 9.0, 2.0))[0]
    other.continuum.nodes[2].queue_wait, inst.continuum.nodes[2].queue_wait = 0.0, 3.0
    own, planned = (ct.Context(inst, sol, base, fac, NEW, plan=p) for p in (None, (other, fac)))
    assert ct.replay(own, 10.0, node=0) == pytest.approx(21.5)          # node 1
    assert ct.replay(planned, 10.0, node=0) == pytest.approx(24.5)      # node 2, true wait 3
    assert ct.replay_fast(planned, 10.0, node=0) == ct.replay(planned, 10.0, node=0)
