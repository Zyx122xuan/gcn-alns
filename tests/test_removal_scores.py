"""Removal controls on toy deployments. No evaluation data."""
from copy import deepcopy
import numpy as np
import pytest
from gcnalns.core.cost import compute_cost
from gcnalns.data.links import get_factory
from test_v4_cache import fixture_data
from scripts import removal_run as rm


def example():
    cfg,inst,sol=fixture_data()
    inst.workflow.edges=[(0,1),(0,2),(1,2)]
    inst.workflow.data={(0,1):7.,(0,2):5.,(1,2):0.}
    return cfg,inst,sol


def test_comm_all_replica_pairs_and_both_endpoints():
    cfg,inst,sol=example()
    z=rm.comm_scores(inst,sol,cfg)
    coef=cfg["cost"]["comm_cost_coef"]
    assert z==pytest.approx({0:-19*coef,1:-14*coef,2:-5*coef})
    assert -sum(z.values())==pytest.approx(2*compute_cost(inst,sol,None,get_factory(inst,cfg),cfg).comm)


def test_stream_order_and_replay():
    _,_,sol=example()
    a=rm.stream("x",55)
    b=rm.stream("x",55)
    x=rm.random_scores(sol,a)
    sol.placement=dict(reversed(list(sol.placement.items())))
    assert rm.random_scores(sol,b)==x
    assert x!=rm.random_scores(sol,a)
    assert x!=rm.random_scores(sol,rm.stream("x",56))


@pytest.mark.parametrize("method",[rm.R,rm.C])
def test_swap_keeps_q_search_rng_and_hooks(method):
    _,inst,sol=example()
    seed=101
    s,cfg=rm.controls(method,"x")(rm.L,seed)
    s.phase_start=1
    ref=deepcopy(s.rng)
    q=rm.st.operators._q(inst,cfg,ref)
    assert q==1
    start=deepcopy(sol)
    values=rm.random_scores(sol,rm.stream("x",cfg.get("seeds.alns")+seed)) if method==rm.R else rm.comm_scores(inst,sol,cfg)
    def unexpected(*args):
        raise AssertionError("leaked score")
    selected=s._destroy("low_gcn",inst,sol,get_factory(inst,cfg),unexpected)
    assert selected==sorted(values,key=values.get)[:q]
    assert s.rng.bit_generator.state==ref.bit_generator.state
    assert s.phase_entry=="P2" and s.ablation["gcn_destroy"]
    assert set(start.placement)-set(sol.placement)==set(selected)


def test_ties_keep_original_order():
    cfg,inst,sol=example()
    inst.workflow.data=dict.fromkeys(inst.workflow.edges,0)
    sol.placement=dict(reversed(list(sol.placement.items())))
    z=rm.comm_scores(inst,sol,cfg)
    assert rm.st.operators.low_gcn_removal(inst,sol,cfg,np.random.default_rng(1),lambda i,k:z[i])==[2]


def test_quantile_boundaries_and_binary():
    from scripts.removal_features import summary
    x=summary(np.array([0.,1.,2.,3.,4.]),1,3)
    assert x["outside_pct"]==40 and x["below"]==x["above"]==1
    binary=summary(np.array([1.,0.,0.,0.]),0.,1.)
    assert binary["outside_pct"]==0 and binary["zero_pct"]==75


def test_paired_estimator_and_control_direction(monkeypatch):
    import pandas as pd
    from scripts import removal_report as rep
    rows=[]
    for m in rm.ARMS:
        for iid,r in (("a",0),("a",1),("b",0)):
            delta=10 if iid=="a" and m==rm.C else 0
            if m==rm.L:
                delta=-20
            rows.append(dict(iid=iid,rep=r,method=m,feasible=True,extra=0,seconds=1.,cost=100.+delta,
                primary=50.,backup=0.,comm=50.+delta,reserve=0.,recovery=0.,available=10,
                selected=2,final_weight=1.,best=0,better=1))
    monkeypatch.setattr(rep,"subsets",lambda df:[({},df)])
    p,o,_=rep.summarize(pd.DataFrame(rows))
    z=p[p.method==rm.C].set_index("base")
    assert z.loc[rm.BASE,"pct"]==5 and z.loc[rm.L,"pct"]==31.25
    assert z.loc[rm.L,"comm_pp"]==31.25
    assert o.select_pct.eq(20).all() and o.improvement_pct.eq(50).all()
