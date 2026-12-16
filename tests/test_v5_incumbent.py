from types import SimpleNamespace
import pytest

from gcnalns.algorithms.alns import solver
from test_v4_cache import fixture_data


@pytest.mark.parametrize("prices,winner", [
    ((10.,12.,13.),"initial"),
    ((10.,9.,11.),"candidate"),
    ((10.,12.,8.),"restart"),
    ((10.,10.,10.),"initial"),
    ((10.,10.-1e-12,10.),"candidate"),
])
def test_exact_cost_drives_both_updates(monkeypatch,prices,winner):
    cfg,inst,sol = fixture_data()
    # The three mock prices cover only initial, candidate and restart.
    cfg["alns"].update(max_iter=1,no_improve_stop=1,restarts=1,r1=False)
    alg = solver.ALNS(cfg)
    sol.meta["from"]="initial"
    monkeypatch.setattr(alg,"_initial_solution",lambda *args: sol)
    # Every quick estimate clears the filter. Only the exact total includes recovery.
    monkeypatch.setattr(alg,"_quick_eval",lambda *args: (1.,1.,SimpleNamespace(cmax=1.),0.,1.,True,0.))
    def mark(inst,solution,*args):
        solution.meta["from"]="candidate"
    monkeypatch.setitem(solver.REPAIR_OPS,"insert",mark)
    monkeypatch.setattr(alg,"_roulette",lambda names,w: "insert" if "insert" in names else names[0])
    monkeypatch.setattr(alg,"_destroy",lambda *args: [])
    def restart(inst,factory,base,*args):
        new=base.clone()
        new.meta["from"]="restart"
        return new
    monkeypatch.setattr(alg,"_restart_solution",restart)
    seen=[]
    def full(inst,s,fac):
        seen.append(s.meta["from"])
        return SimpleNamespace(feasible=True),prices[len(seen)-1]
    monkeypatch.setattr(alg,"_full_eval",full)
    out=alg.schedule(inst)
    assert seen==["initial","candidate","restart"]
    assert out.meta["from"]==winner
