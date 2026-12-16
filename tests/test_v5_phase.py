from types import SimpleNamespace
from copy import deepcopy

import pytest
import torch

from gcnalns.algorithms.alns import solver
from gcnalns.algorithms.gcn_alns import GCNALNS
from test_v4_cache import fixture_data


@pytest.mark.parametrize("first,activation",[(0,1),(1,2),(2,3),(3,None),(None,None)])
def test_phase_only_activates_next_round(monkeypatch,first,activation):
    cfg,inst,sol=fixture_data()
    # This simulated verifier is defined only for search rounds.
    cfg["alns"].update(phase_gcn=True,max_iter=3,no_improve_stop=100,r1=False)
    s=GCNALNS(cfg)
    used,offers,step,repairs=[],[],[],[]
    score=lambda *a:1.
    def hook(*args):
        used.append(len(step)+1)
        torch.rand(3)
        return score
    monkeypatch.setattr(s,"_gcn_hook",hook)
    monkeypatch.setattr(s,"_gcn_mode_hook",lambda *a:None)
    def plain_init(instance,fac,sc,mode):
        assert sc is mode is None and not used
        return sol
    monkeypatch.setattr(s,"_initial_solution",plain_init)
    monkeypatch.setattr(s,"_quick_eval",lambda *a:(1.,1.,SimpleNamespace(cmax=8.),0.,1.,True,0.))
    monkeypatch.setattr(s,"_full_eval",lambda *a:(SimpleNamespace(feasible=len(step)==first),10.))
    def roulette(names,weights):
        if "insert" in names:
            return "insert"
        offers.append("low_gcn" in names)
        if "low_gcn" in names:
            assert weights["low_gcn"]==1.
        return "random"
    monkeypatch.setattr(s,"_roulette",roulette)
    def destroy(op,instance,cand,fac,sc):
        step.append(sc is score)
        return []
    monkeypatch.setattr(s,"_destroy",destroy)
    monkeypatch.setitem(solver.REPAIR_OPS,"insert",lambda i,c,r,e,m:repairs.append(e.gcn_score is score))
    state=torch.random.get_rng_state()
    s.schedule(inst)
    assert torch.equal(torch.random.get_rng_state(),state)
    expected=[activation is not None and i>=activation for i in (1,2,3)]
    assert offers==repairs==step==expected
    assert s.guided_steps==sum(expected) and s.phase_start==activation
    assert used==([] if activation is None else [activation])


@pytest.mark.parametrize("found_at_restart",[False,True])
def test_first_step_restart_stays_plain(monkeypatch,found_at_restart):
    cfg,inst,sol=fixture_data()
    cfg["alns"].update(phase_gcn=True,max_iter=2,no_improve_stop=1,restarts=2,r1=False)
    s=GCNALNS(cfg)
    calls=[]
    score=lambda *a:0.
    monkeypatch.setattr(s,"_initial_solution",lambda *a:sol)
    monkeypatch.setattr(s,"_gcn_hook",lambda *a:score)
    monkeypatch.setattr(s,"_gcn_mode_hook",lambda *a:None)
    monkeypatch.setattr(s,"_quick_eval",lambda *a:(1.,1.,SimpleNamespace(cmax=1.),0.,1.,True,0.))
    flags=iter([False,not found_at_restart,found_at_restart,False,False])
    monkeypatch.setattr(s,"_full_eval",lambda *a:(SimpleNamespace(feasible=next(flags)),10.))
    def restart(inst,fac,base,hook,mode):
        calls.append(hook)
        return base.clone()
    monkeypatch.setattr(s,"_restart_solution",restart)
    s.schedule(inst)
    assert calls==[None,score] and s.phase_start==2


def test_no_feasible_never_loads_model():
    cfg,inst,_=fixture_data()
    inst.deadline=0.
    cfg["alns"].update(phase_gcn=True,max_iter=12)
    plain=solver.ALNS(deepcopy(cfg),4)
    phase=GCNALNS(cfg,4,model_path="missing-must-not-be-loaded.pt")
    assert phase.schedule(inst)==plain.schedule(inst)
    assert phase._runner is None and phase.phase_start is None
    assert phase.rng.bit_generator.state==plain.rng.bit_generator.state
