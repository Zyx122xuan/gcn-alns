"""Task T preflight: deterministic operator and baseline probes on synthetic graphs.
Run at repo root with python -B results/v3_t0/operator_audit.py. No panel inputs.
No changes to the package or to the tracked solvers. Counts are tests, not benchmarks.
"""
import t0_env
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from itertools import islice
from unittest.mock import patch

import numpy as np

from gcnalns.algorithms import rc_alns_v3 as v3
from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.algorithms.alns.operators import _strip, repair_insert, repair_min_cost
from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.base import topo_node_order
from gcnalns.config import load_config
from gcnalns.core.dag import compute_structural
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.recovery_ct import with_critical_times
from gcnalns.core.schedule_eval import check_resource_feasibility, check_fault_domain
from gcnalns.data.links import get_factory
from gcnalns.experiments.budget_panel import Clock
from gcnalns.reproductions.ra_moma_faithful import RAMOMAFaithful, NONE
from results.v23_dev.verify_v23 import verify_final


CFG = with_critical_times(load_config("config/frozen/rc_alns_v12_r3.yaml"))


def small(n=4, count=4, capacity=20, graph=False, window=1000):
    # Two machines in domain 0, remaining machines in distinct domains.
    tasks = {i: Task(i, 10. * (1 + (i % 4 if graph else 0))) for i in range(n)}
    edges = [(i//2, i) for i in range(1, n)] if graph else []
    wf = Workflow("t0", tasks, edges, {e: 3.0 for e in edges})
    nodes = {k: Node(k, 10. + (k if graph else 0), capacity, capacity, 0., 0., 0.,
                     1. + k, "cloud", f"d{max(k, 1)}") for k in range(count)}
    inst = Instance("operator_t0", wf, Continuum(nodes=nodes, links={}),
                    deadline=1000., recovery_window=window)
    compute_structural(wf, inst.continuum, CFG, get_factory(inst, CFG))
    return inst


def ra_init(inst):
    """Same evaluator state as RAMOMAExact.schedule, without starting a timed search."""
    a = RAMOMAFaithful(CFG, 7, pop_size=50, intensify_size=5)
    a.clock, a.evaluations, a.events = Clock(10**6), 0, []
    a.verifier = ALNS(a.cfg)
    a.verifier._verification_cache = {}
    a.verifier._order_sensitive_resources = False  # integral synthetic demands
    a.instance, a.factory = inst, get_factory(inst, a.cfg)
    a.nodes, a.tasks = inst.continuum.nodes, list(inst.workflow.tasks)
    a.node_ids = list(a.nodes)
    a.node_index = {k: i for i, k in enumerate(a.node_ids)}
    a.cand = {i: list(range(len(a.node_ids))) for i in a.tasks}
    return a


def ra_capacity():
    # Four identical independent tasks. Move primaries between equal-speed nodes 0,1.
    # All backup hosts stay fixed. Cheaper node 0 has one unit of CPU or memory.
    out = {}
    for field in ("cpu_cap", "mem_cap"):
        inst = small()
        setattr(inst.continuum.nodes[0], field, 1)
        a = ra_init(inst)
        pop = [(np.array([0]*k+[1]*(4-k)), np.full(4, 2)) for k in (0, 2, 4)]
        ev = [a._eval(x) for x in pop]
        good, mild, severe = ev
        assert good[1] and not mild[1] and not severe[1]
        assert len(a.events) == 1 and a._rank_key(good) < a._rank_key(severe)
        # Fill the first front with duplicates to expose environmental selection.
        selected = {}
        for size in (50, 150):
            a.pop_size = size
            pool = pop[:1] + pop[1:]*size
            values = ev[:1] + ev[1:]*size
            _, survivors = a._environmental_select(pool, values)
            selected[str(size)] = sum(int(e[1]) for e in survivors)
        a.pop_size = 50
        best = a._pick_incumbent(pop, ev, 0)
        assert best[2] and np.array_equal(best[0][0], pop[0][0])
        # An event stores a decoded placement, not RAMOMA.schedule's returned solution.
        s = a.events[0][3]
        try:
            verify_final(inst, s, CFG)
            error = None
        except ValueError as e:
            error = str(e)
        canonical = s.clone()
        canonical.order = topo_node_order(inst, canonical, CFG)
        replay = verify_final(inst, canonical, CFG)
        assert abs(replay["cost"] - a.events[0][2]) <= 1e-9
        out[field] = dict(
            excess=[0, 1, 3], evaluations=ev, tournament_keys=[a._rank_key(e) for e in ev],
            severe_beats_mild_in_tournament=a._rank_key(severe) < a._rank_key(mild),
            severe_pareto_dominates_feasible=a._dominates(severe, good),
            feasible_survivors_from_one_good_plus_repeated_infeasible=selected,
            nondominated_indices=a._fast_nondominated_sort(ev)[0],
            stored_feasible_events=len(a.events), raw_order=s.order, raw_replay_error=error,
            derived_order_matches_event_cost=True)
    return out


def ra_operators(stress):
    # Repeat with default rates and with forced changes to expose gene boundaries.
    inst = small(6, 6, capacity=2)
    a = ra_init(inst)
    aa = (np.arange(6), np.full(6, NONE))
    bb = ((np.arange(6)+2) % 6, (np.arange(6)+4) % 6)
    assert all(check_resource_feasibility(inst, a._decode(*p)) for p in (aa, bb))
    if stress:
        a.cr, a.mr = .5, 1.
    counts = {}
    for name in ("crossover", "mutation", "cp_perturb", "cp_remove", "vm_release", "vm_backup"):
        tally = Counter(total=0, over_capacity=0, invalid_decoded_domain=0, dropped_genes=0,
                        new_none_genes=0)
        for _ in range(100):
            child = tuple(x.copy() for x in (aa if name == "vm_backup" else bb))
            if name == "crossover":
                children = a._crossover(aa, bb)
            else:
                getattr(a, "_mutate" if name == "mutation" else "_"+name)(child)
                children = [child]
            for child in children:
                sol = a._decode(*child)
                tally["total"] += 1
                tally["over_capacity"] += int(not check_resource_feasibility(inst, sol))
                tally["invalid_decoded_domain"] += int(not check_fault_domain(inst, sol))
                tally["dropped_genes"] += sum(int(b != NONE and len(sol.placement[i]) == 1)
                                               for i, b in enumerate(child[1]))
                if name == "mutation":
                    tally["new_none_genes"] += int(np.count_nonzero(child[1] == NONE))
        counts[name] = dict(tally)
    decode = a._decode(np.array([0]*6), np.array([0, 1, 2, NONE, 4, 5]))
    assert list(decode.placement.values())[:4] == [[0], [0], [0, 2], [0]]
    return dict(rates=dict(mutation=a.mr, crossover=a.cr), probes=counts,
                decoded_duplicate_same_domain_legal_none=list(decode.placement.values())[:4])


def joint():
    rng = np.random.default_rng(2026)
    result = {}
    for label, capacity, m_max in (("ordinary", 20, 2), ("no_spare", 1, 2),
                                   ("tight_passive", 1, 1)):
        inst = small(8, 8, capacity=capacity, graph=True)
        f = get_factory(inst, CFG)
        source = Solution(placement={i: [i] for i in range(8)}, mode=dict.fromkeys(range(8), False))
        assert check_resource_feasibility(inst, source)
        c = Counter(over_capacity=0, changed=0, accepted_over_capacity=0, invalid=0,
                    active_repairs=0, removed=0)
        seen = set()
        for _ in range(256):
            s = source.clone()
            removed = v3.few_removal(s, rng)
            assert 1 <= len(removed) == len(set(removed)) <= 3
            assert not (set(removed) & (s.placement.keys() | s.mode.keys()))
            c[f"removed_{len(removed)}"] += 1
            c["removed"] += len(removed)
            v3.joint_repair(inst, s, removed, Repairer(inst, f, CFG, 1000.), m_max, rng)
            intact = (s.placement.keys() == s.mode.keys() == source.placement.keys()
                      and s.order == topo_node_order(inst, s, CFG) and check_fault_domain(inst, s)
                      and all(1 <= len(v) <= m_max and s.mode[i] == (len(v) > 1)
                              and (i in removed or v == source.placement[i])
                              for i, v in s.placement.items()))
            c["invalid"] += int(not intact)
            c["active_repairs"] += sum(int(s.mode[i]) for i in removed)
            c["changed"] += int(s.placement != source.placement)
            seen.add(tuple(tuple(s.placement[i]) for i in range(8)))
            if not check_resource_feasibility(inst, s):
                c["over_capacity"] += 1
                c["accepted_over_capacity"] += int(verify(inst, s, f, CFG).feasible)
        result[label] = dict(trials=256, capacity=capacity, m_max=m_max,
                             distinct_deployments=len(seen), **dict(c))
    return result


def fixed_move():
    """Hold the partial placement fixed. Measure diversity only, not optimality."""
    inst = small(8, 8, graph=True)
    f = get_factory(inst, CFG)
    rng = np.random.default_rng(2026)
    source = Solution(placement={i: [i] for i in range(8)}, mode=dict.fromkeys(range(8), False))
    removed = [2, 5]
    _strip(source, removed)
    output = {}
    for label, op in (("joint", v3.joint_repair), ("insert", repair_insert),
                      ("min_cost", repair_min_cost)):
        seen = set()
        backups = Counter()
        for _ in range(64):
            s = source.clone()
            args = [inst, s, list(removed), Repairer(inst, f, CFG, 1000.), 2]
            if label == "joint":
                op(*args, rng)
            else:
                op(*args)
            assert check_fault_domain(inst, s) and check_resource_feasibility(inst, s)
            seen.add(tuple(tuple(s.placement[i]) for i in range(8)))
            backups[str(sum(s.mode[i] for i in removed))] += 1
        output[label] = dict(distinct=len(seen), backup_count_histogram=dict(backups))
    return output


def independent_checks():
    # Fault-domain constraints are currently checked by the external verifier.
    inst = small()
    a = ra_init(inst)
    s = a._decode(np.zeros(4, dtype=int), np.full(4, 2))
    s.placement[0] = [0, 1]  # deliberately corrupt one pair to share domain d1
    s.order = topo_node_order(inst, s, CFG)
    assert not check_fault_domain(inst, s)
    core_feasible = bool(verify(inst, s, a.factory, CFG).feasible)
    try:
        verify_final(inst, s, CFG)
        error = None
    except ValueError as e:
        error = str(e)
    assert error == "fault-domain collision"
    return dict(corrupted_active_backup=[[0, 1]], generic_mixed_feasible=core_feasible,
                verify_final_error=error, produced_by_operator=False)


def variants():
    opts = v3.V3Options()
    return {"Full": opts, **{"no_"+name: replace(opts, **{name: False}) for name in
            ("joint", "few", "feedback", "guide", "seed", "exact", "restart")},
            "no_r1": opts, "passive_only": replace(opts, m_max=1)}


def run_switch(label, opt, hard=False, defaults=False):
    """Observe two search rounds at most. Trigger the inner restart path on a short plateau."""
    from gcnalns.algorithms.alns import solver
    inst = small(8, 8, graph=True, window=.1 if hard else 1000.)
    cfg, lite = deepcopy(CFG), with_critical_times(load_config("config/dev/rc_alns_v2.yaml"))
    lite.data["v2"].update(pool=True, guide=True, lite=True, k=5, objective_feedback=True)
    if label == "no_r1":
        for c in (cfg, lite):
            c.data["alns"]["r1"] = False
    tally, picks, rounds = Counter(), Counter(), []
    base = v3.V3Round
    estimate = solver.estimate_rmax

    def estimate_hook(*args, **kw):
        tally["quick_estimates"] += 1
        return estimate(*args, **kw)

    class Observe(base):
        def _roulette(self, names, weights):
            chosen = super()._roulette(names, weights)
            picks[chosen] += 1
            return chosen

        def _quick_eval(self, instance, sol, factory):
            tally["evaluated"] += 1
            tally["with_backup"] += int(any(sol.mode.values()))
            return super()._quick_eval(instance, sol, factory)

        def _restart_solution(self, *args):
            tally["inner_restarts"] += 1
            return super()._restart_solution(*args)

        def pooled(self, *args):
            viol, key = super().pooled(*args)
            tally["pool_hits_positive"] += int(viol > 1e-9)
            return viol, key

        def _search_objective(self, obj, viol, cost, have_feasible):
            tally["positive_objective_violations"] += int(viol > 1e-9)
            return super()._search_objective(obj, viol, cost, have_feasible)

    class Short(v3.RCALNSV3):
        def _plan(self, instance):
            for mode, r in islice(super()._plan(instance), 2+int(opt.seed and opt.m_max > 1)):
                rounds.append(dict(mode=mode, r1=r.r1_enabled, m_max=r.m_max, inner_limit=r.restarts))
                if not defaults:
                    r.max_iter = 60
                if hard and not defaults:
                    r.no_improve_stop = 3
                yield mode, r

    s = Short(lite, cfg, 7, options=opt)
    with patch.object(v3, "V3Round", Observe), patch.object(solver, "estimate_rmax", estimate_hook):
        s.schedule(inst)
    assert len(rounds) == len(s.rounds) and all(r.final is not None for r in s.rounds)
    for r in s.rounds:
        for e in r.events:
            assert abs(verify_final(inst, e[3], cfg)["cost"] - e[2]) < 1e-9
    return dict(rounds=rounds, picks=dict(picks), steps=sum(r.iterations for r in s.rounds),
                logged_events=sum(len(r.events) for r in s.rounds),
                r1_trials=sum(r.r1_calls for r in s.rounds), counters=dict(tally))


def checks():
    configs = variants()
    traces = {k: run_switch(k, v) for k, v in configs.items()}
    full = traces["Full"]
    for op, off in (("joint", "joint"), ("few", "few"), ("violated", "guide"), ("promote", "guide")):
        assert full["picks"][op] > 0 and traces["no_"+off]["picks"].get(op, 0) == 0
    assert full["r1_trials"] and not traces["no_r1"]["r1_trials"]
    assert not full["counters"].get("quick_estimates", 0)
    assert traces["no_exact"]["counters"]["quick_estimates"] > 0
    assert traces["passive_only"]["counters"]["with_backup"] == 0
    assert all(r["mode"] == "search" for k in ("no_seed", "passive_only")
               for r in traces[k]["rounds"])
    assert len(traces["no_restart"]["rounds"]) == 2
    assert all(r["r1"] == (k != "no_r1") for k, v in traces.items() for r in v["rounds"])
    hard = {k: run_switch(k, configs[k], True) for k in ("Full", "no_feedback", "no_restart")}
    assert hard["no_restart"]["counters"]["inner_restarts"] > 0
    assert hard["no_feedback"]["counters"]["pool_hits_positive"] > 0
    assert not hard["no_feedback"]["counters"]["positive_objective_violations"]
    assert hard["Full"]["counters"]["positive_objective_violations"]
    default_restart = run_switch("no_restart", configs["no_restart"], True, defaults=True)
    return dict(ordinary=traces, short_stagnation=hard, no_restart_default_limits=default_restart)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled.")
    result = dict(package_sha256=t0_env.ZIP_SHA, fixture="synthetic only", seed_ra_and_switches=7,
                  seed_joint=2026, config_model=CFG.get("recovery.model"),
                  ra_capacity=ra_capacity(), ra_operators=ra_operators(False),
                  ra_operators_stress=ra_operators(True), joint=joint(),
                  identical_removals=fixed_move(), domain_probe=independent_checks(),
                  switches=checks())
    t0_env.save("operators.json", result)
    print("See operators.json for measured findings. Not a performance comparison.")
