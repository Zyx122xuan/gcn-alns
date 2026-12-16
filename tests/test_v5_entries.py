import pytest
from gcnalns.algorithms.alns import operators
from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.gcn_alns import GCNALNS
from gcnalns.config import load_config
from test_v4_cache import fixture_data,get_factory


@pytest.mark.parametrize("cls",[ALNS,GCNALNS])
@pytest.mark.parametrize("on",[True,False,None])
def test_default_and_legacy_r1(monkeypatch,cls,on):
    cfg,inst,sol=fixture_data()
    assert load_config().get("alns.r1") is True
    if on is None:
        cfg["alns"].pop("r1",None)
    else:
        cfg["alns"]["r1"]=on
    s=cls(cfg)
    sol.meta["found_feasible"]=True
    monkeypatch.setattr(s,"_search",lambda instance:sol)
    s.runtime=0.
    final=s.schedule(inst)
    assert len(sol.placement[0])==2 and sol.mode[0]
    assert s._verification_cache is None
    if on is False:
        assert final is sol and s.verification_misses==0
    else:
        assert final.placement[0]==[1] and not final.mode[0]
        assert s.r1_stats.attempts==s.r1_stats.deleted==1
        assert s.r1_stats.seconds>0


@pytest.mark.parametrize("mode",["P1","P2","P3"])
def test_enabled_entries(monkeypatch,mode):
    cfg,inst,sol=fixture_data()
    cfg["alns"].update(phase_gcn=True,phase_entry=mode)
    s=GCNALNS(cfg)
    factory=get_factory(inst,cfg)
    score=lambda i,k:float(k==2)
    modefn=lambda i,k:.9
    monkeypatch.setattr(s,"_gcn_hook",lambda *a:score)
    monkeypatch.setattr(s,"_gcn_mode_hook",lambda *a:modefn)
    sc,md=s._phase_hooks(inst,factory)
    assert sc is score and md is (modefn if mode=="P3" else None)
    assert s.ablation.get("gcn_destroy",True)==(mode=="P3")
    r=Repairer(inst,factory,cfg,0.,sc,ablation=s.ablation)
    free={k:0. for k in inst.continuum.nodes}
    hosts=operators._choose_active_replicas(r,sol,0,1,{}, {},free,free,free,2)
    assert hosts==[1,0 if mode=="P1" else 2]
    hooks=[]
    monkeypatch.setattr(operators,"repair_insert",lambda i,c,rm,eng,m:hooks.append((eng.gcn_score,eng.gcn_mode)))
    s._restart_solution(inst,factory,sol,sc,md)
    assert hooks==([(sc,md)] if mode=="P3" else [(None,None)])


def test_entry_validation():
    cfg,_,_=fixture_data()
    cfg["alns"].update(phase_gcn=True,phase_entry="unknown")
    with pytest.raises(ValueError):
        GCNALNS(cfg)
