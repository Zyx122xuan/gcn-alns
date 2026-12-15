from types import SimpleNamespace
import numpy as np
import pandas as pd

from scripts import v4_cost_summary as stats
from scripts.v4_cost_run import History, components, LONG_OFFSETS, configuration
from gcnalns.core.model import Solution


def test_mixed_budgets_are_isolated():
    long = configuration("long")
    for algo in ("ALNS","GCN-ALNS"):
        normal = configuration(algo)
        assert normal.get("alns.max_iter") == 1000 and normal.get("alns.restarts")==2
        assert normal["alns"] is not long["alns"]
    assert long.get("alns.max_iter")==10000 and long.get("alns.restarts")==33


def test_running_minimum_survives_overwrite():
    solver = SimpleNamespace(_destroy=lambda: None, _restart_solution=lambda: None,
                             _full_eval=lambda inst,sol,cost: (SimpleNamespace(feasible=True),cost))
    trace = History(solver)
    s = Solution(placement={0:[1]})
    solver._full_eval(None, s, 120)
    for _ in range(100):
        solver._destroy()
    solver._full_eval(None, s, 90)
    s.placement[0][0] = 5
    solver._destroy()
    solver._full_eval(None,s,98)
    assert trace.winner.placement == {0:[1]}
    assert trace.best(99) == 120 and trace.best(100) == trace.best(1000) == 90
    assert trace.last_cost == 98 and trace.improvements[0][0] == 0
    assert len(set(LONG_OFFSETS)-set(range(5))) == 5


def test_additive_costs():
    nodes = {k:SimpleNamespace(cost_coef=1,compute=k) for k in [1,2]}
    inst = SimpleNamespace(continuum=SimpleNamespace(nodes=nodes),
                           workflow=SimpleNamespace(tasks={0:SimpleNamespace(workload=10)}))
    sol = Solution(placement={0:[1,2]},mode={0:True})
    row = dict(cost_compute=15,cost_backup=15,cost_comm=2,cost_reserve=0,cost_recovery=1,cost_total=18)
    out = components(inst,sol,row)
    assert out["primary"]==10 and out["backup"]==5 and sum(out.values())==18


def test_known_best_no_leakage_and_negative_gap(monkeypatch):
    monkeypatch.setattr(stats, "export", lambda *args:None)
    rows=[]
    for iid in ("with_ref","no_ref"):
        for m,cost in zip(stats.METHODS,(90,105,100)):
            for r in range(5):
                ok = (iid=="with_ref" or m!=stats.LONG)
                rows.append(dict(iid=iid,method=m,workflow="a",load="low",sla="loose",
                                 rep=r,feasible=ok,cost=cost+r,best_cost=cost+r,
                                 seed_alns=r,t1000=cost+r if ok else None))
    gaps,pairs,best=stats.comparison(pd.DataFrame(rows),"small")
    assert best.iid.tolist()==["with_ref"] and best.best_cost.iloc[0]==100
    assert pairs[0]["with_ref"]==5 and pairs[0]["both"]==10
    assert np.isclose(pairs[0]["alns_gap"],-8)
    assert gaps[0]["below_ref"]==5 and gaps[0]["used_iid"]==1
    assert np.isclose(pairs[0]["gcn_gap"],7)
