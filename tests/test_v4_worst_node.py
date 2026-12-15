from copy import deepcopy
import numpy as np
import pytest

from gcnalns.config import Config,load_config
from gcnalns.core.model import Solution,Task,Workflow,Node,Continuum,Instance
from gcnalns.data.links import get_factory
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.algorithms.alns.operators import congested_node_removal,worst_node_removal
from gcnalns.algorithms.alns.worst_node import worst_node,rank_candidates,NodeCandidate
from gcnalns.algorithms.alns.solver import ALNS


def setup_case():
    cfg=Config(deepcopy(load_config().data))
    tasks={i:Task(tid=i,workload=10.+i,resource=1.,mem=1.) for i in range(4)}
    edges=[(0,2),(1,2),(2,3)]
    wf=Workflow(name="case",tasks=tasks,edges=edges,data={e:1. for e in edges})
    nodes={i:Node(nid=i,compute=10.+i,cpu_cap=100.,mem_cap=100.,load=0.,load_var=0.,
                  failure_rate=0.,cost_coef=1.,layer="cloud",fault_domain=str(i)) for i in range(4)}
    inst=Instance(iid="x",workflow=wf,continuum=Continuum(nodes=nodes,links={}),
                  deadline=100.,recovery_window=0.)
    sol=Solution(placement={0:[0],1:[0,1],2:[2],3:[0]},mode={0:False,1:True,2:False,3:False})
    fac=get_factory(inst,cfg)
    base=compute_schedule(inst,sol,fac,cfg)
    result=verify(inst,sol,fac,cfg,base)
    return inst,cfg,sol,fac,base,result


def test_worst_node_removes_from_correct_host_and_matches_replay():
    inst,cfg,sol,fac,base,res=setup_case()
    node=worst_node(sol,res)
    assert node is not None
    assert res.per_fault[f"node(n{node})"]==max(res.by_kind["node"])
    for k in (0,1,2):
        ranking=rank_candidates(inst,sol,base,res,k,fac,cfg,{})
        assert {c.task for c in ranking}=={i for i,ks in sol.placement.items() if k in ks}
    ranked=rank_candidates(inst,sol,base,res,node,fac,cfg,{})
    assert any(c.downstream>=0 for c in ranked)
    pulled,chosen,n=worst_node_removal(inst,sol,cfg,np.random.default_rng(0),base,res,fac,{})
    assert chosen==node and n==len(ranked) and pulled==[ranked[0].task]
    assert all(i not in sol.placement and i not in sol.mode for i in pulled)


def test_fallback_reproduces_congested_and_rng():
    inst,cfg,sol,fac,base,res=setup_case()
    res.r_eff=res.r_max
    a,b=sol.clone(),sol.clone()
    r1,r2=np.random.default_rng(9),np.random.default_rng(9)
    assert worst_node_removal(inst,a,cfg,r1,base,res,fac,{})==(congested_node_removal(inst,b,cfg,r2),None,0)
    assert a==b and r1.random()==r2.random()


def test_ranking_tie_and_replay_guard():
    inst,cfg,sol,fac,base,res=setup_case()
    tasks=[NodeCandidate(0,0.,1.,3),NodeCandidate(1,0.,1.,5),NodeCandidate(2,1.,1.,2)]
    assert [c.task for c in sorted(tasks,key=NodeCandidate.rank)]==[2,1,0]
    for k in (0,1,2):
        res.per_fault[f"node(n{k})"]=3.
    assert worst_node(sol,res)==0
    res.per_fault_cmax["node(n0)"]+=1.
    with pytest.raises(ValueError,match="disagrees"):
        rank_candidates(inst,sol,base,res,0,fac,cfg,{})


def test_opt_in_roulette(monkeypatch):
    inst,cfg,_,_,_,_=setup_case()
    cfg["alns"].update(max_iter=1,verification_cache=True)
    for enabled in (False,True):
        cfg["alns"]["worst_node_removal"]=enabled
        scheduler=ALNS(cfg)
        seen=[]
        def choose(names,weights):
            seen.append(list(names))
            return "worst_node" if "worst_node" in names else names[0]
        monkeypatch.setattr(scheduler,"_roulette",choose)
        scheduler.schedule(inst)
        assert ("worst_node" in seen[0])==enabled
