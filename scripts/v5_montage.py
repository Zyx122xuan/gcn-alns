"""Read-only diagnostics for training-internal Montage tight. Replay must match step 1."""
from collections import Counter
from contextlib import ExitStack
from copy import copy
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
import sys
import time

from scripts.v5_run import ROOT,GCN,ALNS,METHODS,entries,execute,_worker_init,file_hash,load_json,write_manifest
from gcnalns.algorithms.alns import operators as ops
from gcnalns.algorithms.alns.insertion import Repairer
from gcnalns.core.model import Solution
from gcnalns.core.recovery import effective_budget

OUT=ROOT/"montage"
SOURCES=("initial","reinsertion","enhance","restart")


def active(sol):
    result={i for i,ns in sol.placement.items() if len(ns)>1}
    assert result=={i for i,v in sol.mode.items() if v} and all(len(ns)<=2 for ns in sol.placement.values())
    return result


class Trace:
    def __init__(self,m,stack):
        self.m=m
        self.stack=stack
        self.init={}
        self.origins={}
        self.events=Counter()
        self.timeline=[]
        self.records=[]
        self.best=None
        self.frame=None
        self.phase="initial"
        self.selected=None
        self.last_core={}
        self.risks={}

    def lineage(self,s):
        return self.origins[id(s)][1]

    def store(self,s,origins):
        # Keep objects alive for this one replay so Python cannot recycle their ids.
        self.origins[id(s)]=(s,origins)

    def snapshot(self,cur):
        n=self.audit.step
        assert n==len(self.timeline)
        alive=active(cur)
        assert alive==set(self.lineage(cur))
        self.timeline.append([n,len(alive),self.best,
                 sum(x[0]=="initial" for x in self.lineage(cur).values())])

    def attach(self,solver,audit,inst):
        self.audit=audit
        self.window=inst.recovery_window
        self.deadline=inst.deadline
        def hook(obj,key,fn):
            self.stack.enter_context(patch.object(obj,key,fn))

        original_clone=Solution.clone
        def cloned(s):
            out=original_clone(s)
            if id(s) in self.origins:
                self.store(out,self.lineage(s).copy())
            return out
        hook(Solution,"clone",cloned)

        original_inits=solver._candidate_inits
        def inits(*args):
            options=original_inits(*args)
            names=["hybrid","heft"]
            if self.m==GCN:
                names.insert(0,"greedy")
            assert len(options)==len(names)
            self.options={id(s):k for s,k in zip(options,names)}
            for s,k in zip(options,names):
                self.init[k]=dict(extra=len(active(s)))
                self.store(s,{i:("initial",0,None,None,None) for i in active(s)})
            if self.m==GCN:
                assert id(options[0])==self.greedy
            return options
        hook(solver,"_candidate_inits",inits)
        if self.m==GCN:
            greedy_orig=solver._gcn_greedy
            def greedy(*a):
                sol=greedy_orig(*a)
                self.greedy=id(sol)
                return sol
            hook(solver,"_gcn_greedy",greedy)

        initial_orig=solver._initial_solution
        def initial(*args):
            sol=initial_orig(*args)
            self.selected=self.options[id(sol)]
            self.phase="search"
            return sol
        hook(solver,"_initial_solution",initial)

        q_orig=solver._quick_eval
        def quick(instance,sol,fac):
            out=q_orig(instance,sol,fac)
            if self.phase=="initial":
                self.init[self.options[id(sol)]].update(score=out[0],cost=out[1],estimated=out[5],
                                  violation=out[6],cbase=out[2].cmax,budget=out[4])
            return out
        hook(solver,"_quick_eval",quick)

        d_orig=solver._destroy
        def destroy(name,instance,cand,fac,score):
            self.frame=sys._getframe(1)
            assert self.frame.f_code.co_name=="_search"
            self.snapshot(cand)
            self.destroy_name=name
            self.repair=self.frame.f_locals["r_name"]
            self.events["destroy_"+name]+=1
            return d_orig(name,instance,cand,fac,score)
        hook(solver,"_destroy",destroy)

        r_orig=solver._restart_solution
        def restart(*args):
            self.phase="restart"
            try:
                return r_orig(*args)
            finally:
                self.phase="search"
        hook(solver,"_restart_solution",restart)

        original_score=Repairer.insert_scores
        def scores(engine,i,cands,where,finish,free,used):
            ranked=original_score(engine,i,cands,where,finish,free,used)
            if self.phase=="search" and engine.gcn_score is not None:
                # Same task, same resources/candidates. Read the alternative score only.
                shadow=copy(engine)
                shadow.gcn_score=None
                other=original_score(shadow,i,cands,where,finish,free,used)
                a=min(cands,key=ranked.get)
                b=min(cands,key=other.get)
                def above(k):
                    return engine.rec_risk(i,k,engine._comm_in(i,k,where,finish)[1])>engine.budget
                self.events["scored"]+=1
                self.events["changed_host"]+=int(a!=b)
                self.events["up_cross"]+=int(above(a) and not above(b))
                self.events["down_cross"]+=int(not above(a) and above(b))
            return ranked
        hook(Repairer,"insert_scores",scores)

        chosen=ops._choose_active_replicas
        def choose(engine,sol,i,primary,where,finish,*args):
            risk=engine.rec_risk(i,primary,engine._comm_in(i,primary,where,finish)[1])
            assert engine.gcn_mode is None and risk>engine.budget
            self.risks[i]=risk
            return chosen(engine,sol,i,primary,where,finish,*args)
        hook(ops,"_choose_active_replicas",choose)

        core_orig=ops._repair_core
        def core(instance,sol,removed,engine,score_fn,m_max):
            assert engine.gcn_mode is None and m_max==2
            self.risks={}
            out=core_orig(instance,sol,removed,engine,score_fn,m_max)
            if self.phase=="initial":
                self.events["greedy_budget"]=engine.budget
                self.events["greedy_risk_requests"]=len(self.risks)
                return out
            source="restart" if self.phase=="restart" else "reinsertion"
            before=self.lineage(sol)
            after=active(out)
            additions=after-set(before)
            assert additions.issubset(self.risks)
            self.events[source+"_calls"]+=1
            self.events[source+"_new"]+=len(additions)
            self.events[source+"_removed"]+=len(set(before)-after)
            self.events[source+"_zero_budget"]+=int(engine.budget<=1e-9)
            self.events[source+"_limited"]+=int(engine.budget+1e-9<self.window)
            self.events[source+"_requests"]+=len(self.risks)
            self.events[source+"_considered"]+=len(removed)
            origins={i:before[i] for i in after if i in before}
            for i in additions:
                origins[i]=(source,audit.step,engine.budget,self.risks[i],
                            self.repair if source=="reinsertion" else "restart")
            self.store(out,origins)
            return out
        hook(ops,"_repair_core",core)

        enhance_orig=ops._enhance_active
        def enhance(instance,sol,engine,m_max):
            before=active(sol)
            enhance_orig(instance,sol,engine,m_max)
            new=active(sol)-before
            self.events["enhance_calls"]+=1
            self.events["enhance_new"]+=len(new)
            self.events["enhance_zero"]+=int(engine.budget<=1e-9)
            where={i:ns[0] for i,ns in sol.placement.items()}
            for i in new:
                risk=engine.rec_risk(i,where[i],engine._comm_in(i,where[i],where)[1])
                assert risk>engine.budget
                self.lineage(sol)[i]=("enhance",audit.step,engine.budget,risk,self.repair)
        hook(ops,"_enhance_active",enhance)

        down_orig=ops._downgrade_passive
        def downgrade(instance,sol,engine):
            before=active(sol)
            down_orig(instance,sol,engine)
            dropped=before-active(sol)
            for i in dropped:
                self.lineage(sol).pop(i)
            self.events["down_calls"]+=1
            self.events["down_removed"]+=len(dropped)
        hook(ops,"_downgrade_passive",downgrade)

        original_full=solver._full_eval
        def full(instance,sol,fac):
            res,cost=original_full(instance,sol,fac)
            if res.feasible and (not self.records or cost<self.records[-1]["cost"]):
                self.best=len(active(sol))
                origins=self.lineage(sol)
                assert set(origins)==active(sol)
                self.records.append(dict(step=audit.step,cost=cost,extra=self.best,
                         sources=origins.copy(),rmax=res.r_max,budget=res.r_eff,cbase=res.c_base))
            return res,cost
        hook(solver,"_full_eval",full)

    def finish(self,row):
        self.snapshot(self.frame.f_locals["cur"])
        sol=self.frame.f_locals["out"]
        assert row["extra"]==len(active(sol))
        assert self.best==row["extra"] if row["feasible"] else self.best is None
        assert len(self.records)==row["record_count"]
        out=dict(iid=row["iid"],rep=row["rep"],method=row["method"],extra=row["extra"],
                 cost=row["cost"],backup=row["backup"],feasible=row["feasible"],steps=row["steps"],
                 window=self.window,deadline=self.deadline,init=self.init,selected=self.selected,
                 events=dict(self.events),timeline=self.timeline,records=self.records,
                 out=self.lineage(sol),sha=row["solution"])
        self.origins.clear()
        self.frame=None
        return out


def replay(task):
    e,m,r,digest=task
    f=ROOT/"acceptance"/"runs"/f"{e['iid']}_{m}_{r}.json"
    assert file_hash(f)==digest
    ref=load_json(f)
    with ExitStack() as stack:
        trace=Trace(m,stack)
        row=execute(e,m,r,trace.attach)
        payload=trace.finish(row)
    assert all(row[k]==ref[k] for k in ("solution","feasible","cost","records","hits","misses","steps","extra"))
    p=OUT/"runs"/f.name
    write_manifest(payload,p)
    return p.name,file_hash(p)


def main():
    assert (ROOT/"medium60"/"summary.csv").exists()
    rows=[e for e in entries("acceptance") if e["group"]=="small" and e["workflow"]=="Montage" and e["sla"]=="tight"]
    assert len(rows)==9
    hashes=load_json(ROOT/"acceptance"/"complete.json")["files"]
    tasks=[(e,m,r,hashes[f"{e['iid']}_{m}_{r}.json"]) for e in rows for m in METHODS for r in range(5)]
    (OUT/"runs").mkdir(exist_ok=True,parents=True)
    (OUT/"runs"/".gitignore").write_text("*\n")
    start=time.perf_counter()
    files={}
    with ProcessPoolExecutor(24,initializer=_worker_init) as pool:
        fs=[pool.submit(replay,t) for t in tasks]
        for f in as_completed(fs):
            name,sha=f.result()
            files[name]=sha
            if len(files)%10==0:
                print(len(files),round(time.perf_counter()-start,1),flush=True)
    assert len(files)==90
    write_manifest(dict(files=dict(sorted(files.items())),script=file_hash(__file__),
                        wall_s=time.perf_counter()-start),OUT/"complete.json")


if __name__=="__main__":
    main()
