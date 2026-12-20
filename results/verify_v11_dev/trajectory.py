"""Fixed length side observers. One original execution and one E1 execution per job."""
from sample import *
from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.alns.pruning import prune_replicas
from gcnalns.algorithms.rc_alns_b import best_at, Round, _Start
from contextlib import ExitStack,contextmanager
from collections import Counter
import inspect,io,pickle


def binary(value):
    # Binary64 floats, order-sensitive dicts, full ndarray payloads, no object aliases.
    buf=io.BytesIO()
    encoder=pickle.Pickler(buf,protocol=5)
    encoder.fast=True
    encoder.dump(value)
    return buf.getvalue()


class Trace:
    def __init__(self,tag):
        self.tag=tag
        self.original=[]
        self.idx=0
        self.counts=Counter()
        self.digests=[sha256(),sha256()]

    def emit(self,kind,*data):
        record=binary((kind,data))
        self.digests[self.side].update(record)
        if self.side==0:
            self.original.append(record)
            self.counts[kind]+=1
        else:
            check(self.idx<len(self.original) and record==self.original[self.idx],
                  self.tag,self.idx,kind,"trace mismatch")
        self.idx+=1

    def final(self,label,inst,sol,conf):
        if sol is None:
            self.emit("final",label,None)
            return
        result,costs,flags,_=evaluate(inst,sol,conf)
        self.emit("final",label,sol,result,costs,flags)

    def generation(self,g,genes,best):
        v=sys._getframe(1).f_locals
        self.emit("generation",g,genes,best,v["pop"],v.get("fits",v.get("evals")),
                  v["best_feas"],v.get("best_obj",v.get("best_cost")))

    @contextmanager
    def observe(self):
        hooks={}
        def line(fn,fragment,action):
            src,start=inspect.getsourcelines(fn)
            pos,=[start+i for i,t in enumerate(src) if fragment in t]
            hooks[fn.__code__,pos]=action
        line(ALNS._search,"dscore[d_name] += outcome",lambda v:self.emit("step",
             *(v[k] for k in ("it","cand","accept","cur","best","best_feasible",
                               "best_feasible_cost","d_name","r_name","outcome","cand_val"))))
        line(prune_replicas,"stats.attempts += 1",lambda v:self.emit("R1",v["trial"],
             v["result"].feasible,v["price"] if v["result"].feasible else None,
             v["result"].feasible and v["price"]<v["cost"]))
        line(repair.ra_repair,"if result.r_max < res.r_max",lambda v:self.emit("RA",
             v["trial"],v["result"].r_max,v["price"],v["result"].feasible,
             v["result"].r_max<v["res"].r_max and v["sched"].cmax<=v["instance"].deadline))
        def capture(code,n):
            if (code,n) not in hooks:
                return sys.monitoring.DISABLE
            hooks[code,n](sys._getframe(1).f_locals)
        m=sys.monitoring
        with ExitStack() as stack:
            m.use_tool_id(4,"trajectory")
            stack.callback(m.free_tool_id,4)
            m.register_callback(4,m.events.LINE,capture)
            stack.callback(m.register_callback,4,m.events.LINE,None)
            for code,n in hooks:
                m.set_local_events(4,code,m.events.LINE)
                stack.callback(m.set_local_events,4,code,0)
            quick,full=ALNS._quick_eval,ALNS._full_eval
            def q(s,inst,sol,fac):
                x=quick(s,inst,sol,fac)
                self.emit("quick",sol,x[:2],x[3:])
                return x
            def f(s,inst,sol,fac):
                r,p=full(s,inst,sol,fac)
                self.emit("request",sol,r.feasible,p if r.feasible else None)
                return r,p
            stack.enter_context(patch.object(ALNS,"_quick_eval",q))
            stack.enter_context(patch.object(ALNS,"_full_eval",f))
            yield

    def rc(self,inst,conf):
        shared=None
        rounds=[]
        for k in (1,2):
            seed=round_seed(inst.iid,300,k)
            s=_Start(conf,seed)
            s.events,s.shared,s.clock=[],shared,Unlimited()
            sol=s.schedule(inst)
            shared=s.shared
            for _,_,cost,x,step in s.events:
                self.emit("improve",k,cost,x,step)
            self.emit("round",seed,s.rng.bit_generator.state,s.verification_hits,
                      s.verification_misses,len(s.iterations),s.convergence_iter,s.first_feasible_iter)
            rounds.append(Round(k,seed,0,0,s.verification_hits,s.verification_misses,
                                sol,s.events,len(s.iterations)))
            self.final("start"+str(k),inst,sol,conf)
        best,event=best_at(rounds,float("inf"))
        self.emit("best",best)
        self.final(RC,inst,event[3] if event else rounds[0].final,conf)

    def baseline(self,method,inst,conf):
        s=get_scheduler(method)(conf,seed=300)
        if method in (*repair.EVOLUTIONARY,EXACT):
            attr="_fitness" if method=="Standard-GA" else "_objectives"
            fn=getattr(s,attr)
            def score(*args):
                out=fn(*args)
                self.emit("individual",args[-1],out)
                return out
            with patch.object(s,attr,score):
                sol=s.schedule(inst,on_generation=self.generation)
            self.emit("rng",s.rng.bit_generator.state)
        else:
            sol=s.schedule(inst)
        self.final(method,inst,sol,conf)
        if method==EXACT:
            return
        post=repair.ra_repair(inst,sol,conf)
        self.emit("repair",post.accepted,post.changes,post.cost,post.reason,post.verify_calls)
        self.final(method+"+RA",inst,post.solution,conf)
        out,cost,stats=repair.after_r1(inst,post,conf)
        self.emit("pruned",cost,stats.deleted,stats.attempts)
        self.final(method+"+RA+R1",inst,out,conf)


def one(job):
    e,m=job
    t=Trace((e["iid"],m))
    for side in (0,1):
        t.idx,t.side=0,side
        inst=bp.fresh(e)
        conf=cfg(2*side)
        with t.observe():
            if m==RC:
                t.rc(inst,conf)
            else:
                t.baseline(m,inst,conf)
        check(t.idx==len(t.original),"trace length",t.tag)
    a,b=[h.hexdigest() for h in t.digests]
    check(a==b,t.tag)
    if m==RC:
        check(t.counts["step"]>0 and t.counts["round"]==2,"observer",t.tag)
    elif m in (*repair.EVOLUTIONARY,EXACT):
        check(t.counts["generation"]==61 and t.counts["individual"]>0,"observer",t.tag)
    row={k:t.counts[k] for k in "step quick request improve round individual generation RA R1 final".split()}
    return [dict(iid=e["iid"],group=e["group"],method=m,offset=300,records=t.idx,
                 **row,v1=a,v11=b,equal=True)]


def jobs():
    by=defaultdict(list)
    for e in cases().values():
        by[e["group"]].append(e)
    rng=random.Random(2026)
    picked=[e for name,k in (("real_medium",10),("medium60",5),("small",15))
            for e in rng.sample(sorted(by[name],key=lambda x:x["iid"]),k)]
    return [(e,m) for m in (EXACT,RC,*repair.EVOLUTIONARY,*repair.CONSTRUCTIVE) for e in picked]


if __name__=="__main__":
    run("trajectory",one,jobs(),360)
