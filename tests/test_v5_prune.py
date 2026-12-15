import inspect
import re
from types import SimpleNamespace

import pytest

from scripts.v5_prune_core import (ALNS, ALNSR2, IncumbentPruning, PruneStats, REPAIR_OPS, prune)
from test_v4_cache import fixture_data, get_factory


def test_loop_only_three_updates():
    body=inspect.getsource(IncumbentPruning._search)
    assert body.count("# R2 BEGIN")==3
    original=re.sub(r"^ +# R2 BEGIN.*?# R2 END\n","",body,flags=re.M|re.S)
    assert original==inspect.getsource(ALNS._search)


def test_retry_expensive_delete_after_another_succeeds():
    cfg,inst,sol=fixture_data()
    sol.placement[1]=[2,1]
    sol.mode[1]=True
    s=ALNS(cfg)
    seen=[]
    def full(inst,x,f):
        s.verification_misses+=1
        state=tuple(i for i in x.placement if x.mode[i])
        seen.append(state)
        return SimpleNamespace(feasible=state!=(0,)),10.+len(state)
    s._full_eval=full
    stats=PruneStats()
    out,cost=prune(s,inst,None,sol,12.,stats)
    assert seen==[(0,),(1,),()]
    assert stats.scans==3 and stats.deleted==2 and stats.infeasible==1
    assert out.placement=={0:[1],1:[2],2:[0]} and not any(out.mode.values())
    assert cost==10. and sol.placement[1]==[2,1]


@pytest.mark.parametrize("ok,new",[(True,10.),(True,10.1),(False,9.)])
def test_reject(ok,new):
    cfg,inst,sol=fixture_data()
    s=ALNS(cfg)
    def full(*_):
        s.verification_misses+=1
        return SimpleNamespace(feasible=ok),new
    s._full_eval=full
    stats=PruneStats()
    out,cost=prune(s,inst,None,sol,10.,stats)
    assert out is sol and cost==10. and stats.attempts==1 and stats.deleted==0


def test_real_verifier_cache_multiple_replicas():
    cfg,inst,sol=fixture_data()
    sol.placement[0]=[1,0,2]
    cfg["alns"]["m_max"]=3
    factory=get_factory(inst,cfg)
    s=ALNS(cfg)
    s._verification_cache={}
    s._order_sensitive_resources=False
    res,base=s._full_eval(inst,sol,factory)
    assert res.feasible
    stats=PruneStats()
    out,cost=prune(s,inst,factory,sol,base,stats)
    assert out.placement[0]==[1] and not out.mode[0] and cost<base
    assert stats.deleted==2 and stats.full==2
    prune(s,inst,factory,sol,base,stats)
    assert stats.cache_hits==2 and stats.full==2


def test_r2_all_update_sites_and_current_state(monkeypatch):
    cfg,inst,sol=fixture_data()
    cfg["alns"].update(max_iter=2,no_improve_stop=1,restarts=1)
    s=ALNSR2(cfg)
    sol.meta["source"]="initial"
    monkeypatch.setattr(s,"_initial_solution",lambda *args:sol)
    monkeypatch.setattr(s,"_quick_eval",lambda *args:(1.,1.,SimpleNamespace(cmax=1.),0.,1.,True,0.))
    monkeypatch.setattr(s,"_roulette",lambda names,w:"insert" if "insert" in names else names[0])
    seen=[]
    def destroy(op,inst,cand,*args):
        assert cand.placement[0]==[1]
        seen.append(cand.meta["source"])
        return []
    monkeypatch.setattr(s,"_destroy",destroy)
    def repair(inst,cand,*args):
        cand.meta["source"]="candidate"
    monkeypatch.setitem(REPAIR_OPS,"insert",repair)
    def restart(inst,factory,base,*args):
        assert base.meta["source"]=="candidate"
        new=base.clone()
        new.meta["source"]="restart"
        return new
    monkeypatch.setattr(s,"_restart_solution",restart)
    def full(inst,x,f):
        s.verification_misses+=1
        return SimpleNamespace(feasible=True),dict(initial=20.,candidate=15.,restart=10.)[x.meta["source"]]+len(x.placement[0])
    monkeypatch.setattr(s,"_full_eval",full)
    out=s.schedule(inst)
    assert s.pruning.triggers==3 and s.pruning.deleted==1
    assert seen==["initial","restart"] and out.meta["source"]=="restart"
