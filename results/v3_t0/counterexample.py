"""Four tasks. The proposed full verifier passes a deployment that misses a node fault."""
import t0_env as env
from t0_env import require, recovery_ct as ct
from gcnalns.algorithms.base import topo_node_order
from gcnalns.config import load_config
from gcnalns.core.dag import compute_structural
from gcnalns.core.model import Continuum, Instance, Node, Solution, Task, Workflow
from gcnalns.core.recovery import verify
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.links import get_factory
from results.v23_dev.verify_v23 import verify_final


def example():
    cfg = ct.with_critical_times(load_config("config/frozen/rc_alns_v12_r3.yaml"))
    # A, B, C. Compute speed, price coefficient, queue wait. No rank override.
    nodes = {i: Node(i, speed, 100, 100, 0, 0, 0, price, "cloud", str(i), queue)
             for i,(speed,price,queue) in enumerate([(10,2,0), (10,1,.5), (2.25,5,0)])}
    # P -> Y -> Z, X independent. Even zero-volume edges incur configured latency.
    tasks = {i:Task(i, work) for i,work in enumerate([60,100,20,45])}
    wf = Workflow("timing", tasks, [(0,2),(2,3)], {(0,2):0,(2,3):0})
    inst = Instance("t0_timing", wf, Continuum(nodes,{}), 39, 11)
    sol = Solution({0:[1],1:[0],2:[1],3:[2]}, dict.fromkeys(tasks,False))
    fac = get_factory(inst,cfg)
    compute_structural(wf, inst.continuum, cfg, fac)
    sol.order = topo_node_order(inst, sol, cfg)
    base = compute_schedule(inst,sol,fac,cfg)
    c = ct.Context(inst,sol,base,fac,cfg)
    require(c.order==[0,1,2,3], "rank order")
    checked = verify_final(inst,sol,cfg)
    standard = verify(inst,sol,fac,cfg,base)
    require(standard.feasible and len(standard.per_fault_cmax)==8, "expected F1 pass")
    ty = base.start[2,1]
    late = base.finish[1,0]
    early = 6.0  # strictly before Y starts at 6.001, not a boundary on A
    times = sorted({0.,4.,5.75,early,ty-1e-6,ty,ty+1e-6,late})
    ends = []
    for t in times:
        slow = ct.replay(c,t,node=0)
        fast = ct.replay_fast(c,t,node=0)
        # X has no input. B first frees at 6. B's queue and runtime are 0.5 and 10.
        # The untouched Y -> Z suffix takes 2 + lat_BC + 20.
        suffix = 22 + fac.comm_delay(1,2,0)
        if t<=ty:
            manual = max(6,t+1.5)+.5+10+suffix
        else:
            manual = max(base.cmax, max(base.finish[2,1],t+1.5)+.5+10)
        require(max(abs(fast-slow),abs(slow-manual))<1e-9, "manual time")
        ends.append(dict(t=t,slow=slow,fast=fast,manual=manual,miss=slow>inst.deadline))
    grid = {str(k):ct.simulate_all_times(c,k) for k in nodes}
    require(standard.c_worst<inst.deadline<ct.replay(c, early, node=0)
            and grid["0"]>inst.deadline, "counterexample")
    return dict(task_order=["P","X","Y","Z"], baseline=[
        dict(task="PXYZ"[i], node="ABC"[k], start=base.start[i,k], end=base.finish[i,k])
        for i,k in base.start], deadline=inst.deadline, recovery_window=inst.recovery_window,
        F1_pass=standard.feasible, F1_worst=standard.c_worst, F1_verification=checked,
        F1_scenarios=standard.per_fault_cmax, A_probes=ends, F2_node_worst=grid,
        F2_pass=max(grid.values())<=base.cmax+checked["r_eff"]+1e-9)


if __name__=="__main__":
    data = example()
    env.save("counterexample.json",data)
    print(data["F1_pass"], data["F1_worst"], data["F2_pass"], data["F2_node_worst"])
