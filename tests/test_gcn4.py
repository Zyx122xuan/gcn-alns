from copy import deepcopy
from unittest.mock import Mock
import math

import numpy as np
import pytest
import torch

from gcnalns.data.links import get_factory
from gcnalns.gcn import features as ff
from scripts import gcn4_run as run, gcn4_model as model
from test_removal_scores import example


def test_worst_no_replacement(monkeypatch):
    cfg,inst,sol = example()
    monkeypatch.setattr(run.st.operators,"_q",lambda *args:3)
    extra = Mock()
    extra.random.side_effect = [.8,.85,0.]  # indices 1,1,0 of 3,2,1
    assert run.worst(inst,sol,cfg,None,extra)==[1,2,0]
    assert not sol.placement and not sol.mode


def test_lw_ties_and_stream():
    cfg,inst,sol = example()
    inst.workflow.data = dict.fromkeys(inst.workflow.edges,0.)
    sol.placement = dict(reversed(list(sol.placement.items())))
    extra = Mock()
    extra.random.return_value = .01
    assert run.worst(inst,sol,cfg,np.random.default_rng(1),extra)==[2]
    draws = run.stream("parent",2126).random(5)
    assert np.array_equal(draws,run.stream("parent",2126).random(5))
    assert not np.array_equal(draws,run.stream("parent",2127).random(5))
    assert not np.array_equal(draws,run.old.stream("parent",2126).random(5))


def test_worst_keeps_search_rng():
    _,inst,sol = example()
    s,cfg = run.scheduler(run.LW,"parent")(run.L,100)
    s.phase_start = 1
    ref = deepcopy(s.rng)
    assert run.st.operators._q(inst,cfg,ref)==1
    extra = run.stream("parent",cfg.get("seeds.alns")+100)
    expected = int(3*extra.random()**3)
    assert s._destroy("low_gcn",inst,sol,None,Mock(side_effect=AssertionError))==[expected]
    assert s.rng.bit_generator.state==ref.bit_generator.state
    assert s.phase_entry=="P2" and s.r1_enabled


def test_levels_and_standardization():
    cfg,inst,_ = example()
    inst.continuum.nodes[1].cost_coef = 2
    fac = get_factory(inst,cfg)
    f = ff.build_features(inst,cfg,fac)
    ratio,graph = model.levels(inst,cfg,f)
    assert graph==pytest.approx(math.log10(12/(223/6)/.021))
    assert ratio[0,1]==pytest.approx(math.log1p(12*cfg["cost"]["comm_cost_coef"]/.6))
    assert ratio[1,0]==pytest.approx(math.log1p(7*cfg["cost"]["comm_cost_coef"]/.7))
    params = model.statistics([(ratio,graph),(np.zeros((1,1)),graph+2)])
    assert params["log_ccr"]["n"]==2 and params["log_fee_ratio"]["n"]==10
    assert params["log_fee_ratio"]["mean"]==pytest.approx(ratio.sum()/10)
    old = f.inter.copy()
    model.extend(f,(ratio,graph),params)
    assert np.array_equal(old,f.inter[:,:,:-2])
    assert np.allclose(f.inter[:,:,-1],-1.)
    assert f.inter.dtype==np.float32


def test_runner_roundtrip(tmp_path):
    cfg,inst,_ = example()
    fac = get_factory(inst,cfg)
    f = ff.build_features(inst,cfg,fac)
    levels = model.levels(inst,cfg,f)
    stats = model.statistics([levels,(levels[0],levels[1]+1)])
    with torch.random.fork_rng(devices=[]):
        net = model.scorer(cfg,ff.num_domains(cfg))
        target = tmp_path/"model.pt"
        model.train.save_model(net,dict(num_domains=ff.num_domains(cfg),version=4,stats=stats),cfg,target)
        runner = model.load_runner(target,cfg)
        hook,mode = runner.make_hooks(inst,fac)
        assert mode is None
        table,ti,ki = runner.score_table(inst,fac)
        assert all(hook(i,k)==table[r,c] for i,r in ti.items() for k,c in ki.items())
        assert model.net.INTER_DIM==ff.INTER_DIM
        assert np.array_equal(runner.features(inst,cfg,fac).inter,model.extend(f,levels,stats).inter)


def test_parent_bootstrap_direction_and_missingness():
    import pandas as pd
    from scripts import gcn4_report as report
    rows = []
    for p,t,n,inc,ok in [("a","raw",3,-30,True),("a","c1",1,10,True),("b","raw",1,20,True),
                         ("b","c1",1,200,False),("c","raw",1,20,False)]:
        for m in report.ARMS:
            for r in range(n):
                d = inc if m==report.V4 else 0
                rows.append(dict(parent=p,iid=p+t,tag=t,group="medium60",method=m,rep=r,feasible=ok,
                                 primary=50,backup=0,comm=50+d,reserve=0,recovery=0,cost=100+d,extra=0))
    df = pd.DataFrame(rows)
    a,b = [df[df.method==m].set_index(report.KEY) for m in [report.V4,report.LW]]
    inst,s = report.effects(a,b)
    assert inst.loc["a","pct"]==-10 and inst.loc["b","pct"]==20 and np.isnan(inst.loc["c","pct"])
    assert inst.pct.mean()==5 and inst.comm_pp.mean()==5 and s.pct.count()==3
    out = report.bootstrap(inst,report.W(len(inst)))
    assert out["used"]==2 and out["pct"]==5 and out["pct_lo"]==-10 and out["pct_hi"]==20
