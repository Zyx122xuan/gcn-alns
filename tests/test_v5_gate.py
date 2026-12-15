from types import SimpleNamespace
import math

import pytest
from gcnalns.algorithms.alns import solver,operators
from gcnalns.algorithms.gcn_alns import GCNALNS
from gcnalns.data.links import get_factory
from test_v4_cache import fixture_data


def test_boundary_and_opt_in():
    cfg,inst,_=fixture_data()
    assert not GCNALNS(cfg)._suppress_gcn(inst,0.)
    cfg["alns"]["slack_gate"]=True
    s=GCNALNS(cfg)
    assert s._suppress_gcn(inst,math.nextafter(inst.recovery_window,0.))
    assert not s._suppress_gcn(inst,inst.recovery_window)
    assert not solver.ALNS(cfg)._suppress_gcn(inst,0.)


def test_greedy_not_built_when_reference_compressed(monkeypatch):
    cfg,inst,sol=fixture_data()
    cfg["alns"]["slack_gate"]=True
    inst.deadline=1.
    s=GCNALNS(cfg)
    def fail(*args):
        pytest.fail("GCN scoring invoked on compressed HEFT reference")
    assert s._gcn_greedy(inst,get_factory(inst,cfg),fail,fail) is None
    assert s.greedy_suppressed


def test_gate_closes_then_reopens_before_roulette(monkeypatch):
    cfg,inst,sol=fixture_data()
    cfg["alns"].update(slack_gate=True,max_iter=2)
    s=GCNALNS(cfg)
    score,mode=object(),object()
    monkeypatch.setattr(s,"_gcn_hook",lambda *a:score)
    monkeypatch.setattr(s,"_gcn_mode_hook",lambda *a:mode)
    monkeypatch.setattr(s,"_initial_solution",lambda *a:sol)
    steps=iter([(2.,99.),(1.,80.),(0.,80.)])
    def quick(*a):
        cost,cmax=next(steps)
        return cost,cost,SimpleNamespace(cmax=cmax),0.,1.,False,cost
    monkeypatch.setattr(s,"_quick_eval",quick)
    offers,repairs,destroy=[],[],[]
    def roulette(names,w):
        if "insert" in names:
            return "insert"
        offers.append("low_gcn" in names)
        return "random"
    monkeypatch.setattr(s,"_roulette",roulette)
    def remove(name,inst,sol,fac,hook):
        destroy.append(hook)
        return []
    monkeypatch.setattr(s,"_destroy",remove)
    def repair(inst,sol,removed,engine,m):
        repairs.append((engine.gcn_score,engine.gcn_mode))
    monkeypatch.setitem(solver.REPAIR_OPS,"insert",repair)
    s.schedule(inst)
    assert offers==[False,True] and destroy==[None,score]
    assert repairs==[(None,None),(score,mode)]
    assert s.gated_steps==s.compressed_steps==1


@pytest.mark.parametrize("compressed,withheld",[(True,False),(False,True),(False,False)])
def test_restart_cannot_reenable_hooks(monkeypatch,compressed,withheld):
    cfg,inst,sol=fixture_data()
    cfg["alns"]["slack_gate"]=True
    s=GCNALNS(cfg)
    s.gated_restarts=0
    if compressed:
        inst.deadline=1.
    hooks=[]
    def collect(inst,sol,removed,engine,m):
        hooks.append((engine.gcn_score,engine.gcn_mode))
    monkeypatch.setattr(operators,"repair_insert",collect)
    hook=None if withheld else object()
    s._restart_solution(inst,get_factory(inst,cfg),sol,hook,hook)
    assert hooks==([(None,None)] if compressed or withheld else [(hook,hook)])
    assert s.gated_restarts==int(compressed or withheld)
