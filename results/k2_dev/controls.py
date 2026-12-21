"""Independent checks of passive closure, R1 trial timing, and decision traces."""
from results.k2_dev.main import D,locked,f
from results.k2_dev.frozen import frozen
from results.k_dev.audit import instance,Solution,CFG,csv_out
from scripts import run_ablation as a
from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.algorithms import rc_alns_b as b
from contextlib import nullcontext
from unittest.mock import patch
import trajectory as tr

v = a.v11


def check_passive(inst,sol):
    assert sol.placement.keys()==inst.workflow.tasks.keys()
    assert all(len(sol.replicas(i))==1 and not sol.is_active(i) for i in inst.workflow.tasks)


def paths(case):
    inst = instance(case["path"],case["sha"])
    cfg,_ = v.check("A7")
    fac = f.get_factory(inst,cfg)
    base = v.Start(CFG,200)
    start = v.Start(cfg,200)
    original = base._candidate_inits(inst,fac,None,None)
    seeds = start._candidate_inits(inst,fac,None,None)
    assert len(seeds)==len(original)==2
    for old,new in zip(original,seeds):
        check_passive(inst,new)
        assert {i:v[:1] for i,v in old.placement.items()}==new.placement
    # Zero effective recovery budget exercises the requests for enhancement.
    for op in f.alns.REPAIR_OPS.values():
        trial = op(inst,Solution(),list(inst.workflow.tasks),Repairer(inst,fac,cfg,0.,None),start.m_max)
        check_passive(inst,trial)
    restart = start._restart_solution(inst,fac,seeds[0],None,None)
    check_passive(inst,restart)
    assert start._postprocess(inst,restart) is restart
    return sum(original[0].mode.values())


def boundary():
    # Exercise an accepted trial, a failed trial, and interruption before return.
    trace = f.R1Trace()
    span = dict(start=1.,end=5.,trials=[])
    trace.spans.append(span)
    stats = v.SimpleNamespace(deleted=0,attempts=0)
    def trial(e):
        if e is None:
            raise f.bp.Cutoff
        return e
    def prune(solver,inst,fac,sol,cost,stats):
        for e in (True,False,None):
            accepted = solver._full_eval(e)
            stats.attempts += 1
            stats.deleted += int(accepted)
    trace.prune = prune
    s = v.SimpleNamespace(clock=v.SimpleNamespace(start=10.),_full_eval=trial)
    with patch.object(f.time,"process_time",side_effect=[12.,13.]):
        try:
            trace.trials(s,None,None,None,None,stats)
        except f.bp.Cutoff:
            pass
    assert stats.attempts==2 and stats.deleted==1 and span["trials"]==[[2.,1],[3.,0]]
    for t,expected in [(0.5,(0,0,0.)),(2.,(1,1,1.)),(4.,(2,1,3.)),(6.,(2,1,4.))]:
        row = dict(budget=t)
        trace.attach(row)
        assert (row["r1_calls"],row["r1_removed"],row["r1_cpu"])==expected


def trace_case(job):
    case,name = job
    cfg = CFG if name==f.vc.RC else v.check(name)[0]
    t = tr.Trace((case["iid"],name))
    observer = f.R1Trace()
    def post(s,inst,out):
        return observer.observe(s,inst,out)
    for side in (0,1):
        f.pair_factors.cache_clear()
        t.idx,t.side = 0,side
        inst = f.instance_from_dict(f.json.loads(f.Path(case["path"]).read_bytes()))
        f.compute_structural(inst.workflow,inst.continuum,cfg,f.get_factory(inst,cfg))
        with (t.observe(),v.variant(cfg,f.vc) if name!=f.vc.RC else nullcontext(),
              patch.object(f.alns.ALNS,"_postprocess",post) if side else nullcontext(),
              patch.object(f.alns,"prune_replicas",observer.trials) if side else nullcontext()):
            s = b._Start(cfg,200)
            s.events,s.shared,s.clock = [],None,tr.Unlimited()
            out = s.schedule(inst)
            for _,_,price,sol,step in s.events:
                t.emit("improvement",price,sol,step)
            t.emit("state",s.rng.bit_generator.state,s.verification_hits,s.verification_misses,
                   len(s.iterations),s.r1_stats.attempts,s.r1_stats.deleted)
            t.final(name,inst,out,CFG)
            if name=="A7":
                check_passive(inst,out)
        assert t.idx==len(t.original)
    old,new = [h.hexdigest() for h in t.digests]
    assert old==new and t.counts["R1"]==sum(span["calls"] for span in observer.spans)
    return dict(iid=case["iid"],method=name,records=t.idx,steps=t.counts["step"],
                r1=t.counts["R1"],deleted=s.r1_stats.deleted,unobserved=old,observed=new)


def main():
    boundary()
    cases,_ = locked()
    main_cases = [case for case in cases if not case["group"].endswith("large")]
    active = sum(paths(c) for c in main_cases)
    assert len(main_cases)==15 and active>0
    jobs = [(c,m) for c in main_cases if c["group"]=="small" for m in (f.vc.RC,*v.CHANGES)]
    with f.mp.Pool(20) as pool:
        rows = pool.map(trace_case,jobs)
    csv_out(D/"fixed_observer.csv",rows)
    result = dict(passive_cases=len(main_cases),seed_tasks_converted=active,repairs=5*len(main_cases),
                  starts=len(rows),records=sum(r["records"] for r in rows),r1=sum(r["r1"] for r in rows),
                  deleted=sum(r["deleted"] for r in rows),boundary_cases=4)
    print(result)
    f.save(D/"controls.json",result)


if __name__=="__main__":
    main()
