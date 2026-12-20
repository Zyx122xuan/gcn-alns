"""Supplementary per-task decisions internal to the eight construction methods."""
from trajectory import Trace,jobs,inspect,sys,ExitStack,repair,bp,get_scheduler,cfg,check,run
from gcnalns.algorithms.heft import _greedy_eft_place
from gcnalns.algorithms.replicas import add_active_replicas


def one(job):
    e,m=job
    trace=Trace((e["iid"],m))
    lines={}
    for fn in (_greedy_eft_place,add_active_replicas,get_scheduler("RECR-D")._penalty_place):
        source,start=inspect.getsourcelines(fn)
        for k,text in enumerate(source):
            if "sol.mode[i] =" in text:
                lines[fn.__code__,start+k]="= True" in text
    def capture(code,n):
        if (code,n) not in lines:
            return sys.monitoring.DISABLE
        frame=sys._getframe(1).f_locals
        sol=frame["sol"]
        trace.emit("choice",code.co_name,frame["i"],sol.placement,sol.mode,lines[code,n])
    mon=sys.monitoring
    with ExitStack() as stack:
        mon.use_tool_id(4,"choices")
        stack.callback(mon.free_tool_id,4)
        mon.register_callback(4,mon.events.LINE,capture)
        stack.callback(mon.register_callback,4,mon.events.LINE,None)
        for code in {k[0] for k in lines}:
            mon.set_local_events(4,code,mon.events.LINE)
            stack.callback(mon.set_local_events,4,code,0)
        for side in (0,1):
            trace.side,trace.idx=side,0
            sol=get_scheduler(m)(cfg(side*2),seed=300).schedule(bp.fresh(e))
            trace.emit("out",sol)
            check(trace.idx==len(trace.original) and trace.counts["choice"]>=e["n"],trace.tag)
    a,b=[h.hexdigest() for h in trace.digests]
    check(a==b,trace.tag)
    return [dict(iid=e["iid"],method=m,offset=300,choices=trace.counts["choice"],v1=a,v11=b)]


if __name__=="__main__":
    run("construct",one,[x for x in jobs() if x[1] in repair.CONSTRUCTIVE],240)
