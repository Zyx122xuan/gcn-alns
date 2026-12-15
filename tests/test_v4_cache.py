from copy import deepcopy

import pytest

from gcnalns.algorithms.alns import solver
from gcnalns.config import Config, load_config
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.data.links import get_factory
from gcnalns.eval import metrics


def fixture_data():
    cfg=Config(deepcopy(load_config().data))
    cfg["alns"]["verification_cache"]=True
    tasks={i:Task(tid=i,workload=v,resource=1.,mem=1.) for i,v in enumerate((3.,7.,11.))}
    nodes={i:Node(nid=i,compute=10.,cpu_cap=100.,mem_cap=100.,load=0.,load_var=0.,
                  failure_rate=0.,cost_coef=1.,layer="cloud",fault_domain=str(i)) for i in range(3)}
    wf=Workflow(name="cache",tasks=tasks,edges=[],data={})
    inst=Instance(iid="cache",workflow=wf,continuum=Continuum(nodes=nodes,links={}),
                  deadline=100.,recovery_window=20.)
    sol=Solution(placement={0:[1,0],1:[2],2:[0]},mode={0:True,1:False,2:False})
    return cfg,inst,sol


def test_deployment_key_is_immutable_and_replica_ordered():
    _,_,sol=fixture_data()
    before=solver.deployment_key(sol)
    sol.placement=dict(reversed(list(sol.placement.items())))
    assert before==solver.deployment_key(sol)
    sol.placement[0].reverse()
    assert before!=solver.deployment_key(sol)
    sol.placement[0].reverse()
    del sol.mode[1]
    assert before!=solver.deployment_key(sol)
    sol.mode[1]=True
    assert before!=solver.deployment_key(sol)


def test_exact_cache_scope_and_final(monkeypatch):
    cfg,inst,sol=fixture_data()
    factory=get_factory(inst,cfg)
    scheduler=solver.ALNS(cfg)
    original=solver.verify
    counts=[]
    def counted(*args,**kwargs):
        counts.append(scheduler._verification_cache is None)
        return original(*args,**kwargs)
    monkeypatch.setattr(solver,"verify",counted)
    monkeypatch.setattr(metrics,"verify",counted)
    def exercise(instance):
        first=scheduler._full_eval(instance,sol,factory)
        assert scheduler._full_eval(instance,sol.clone(),factory)==first
        other=sol.clone()
        other.placement=dict(reversed(list(other.placement.items())))
        res,cost=scheduler._full_eval(instance,other,factory)
        ref=solver.ALNS(cfg)._full_eval(instance,other,factory)
        assert (res.avg_recovery,res.r_max,res.feasible,cost)==(ref[0].avg_recovery,ref[0].r_max,ref[0].feasible,ref[1])
        assert (scheduler.verification_misses,scheduler.verification_hits)==(1,2)
        return sol
    monkeypatch.setattr(scheduler,"_search",exercise)
    for _ in range(2):
        out=scheduler.schedule(inst)
        assert scheduler._verification_cache is None
        metrics.evaluate(inst,out,cfg,"ALNS",factory,scheduler)
    assert counts==[False,False,True]*2


def test_clear_cache_on_failure(monkeypatch):
    cfg,inst,_=fixture_data()
    scheduler=solver.ALNS(cfg)
    def stop(instance):
        assert scheduler._verification_cache=={}
        raise ValueError("test")
    monkeypatch.setattr(scheduler,"_search",stop)
    with pytest.raises(ValueError):
        scheduler.schedule(inst)
    assert scheduler._verification_cache is None
