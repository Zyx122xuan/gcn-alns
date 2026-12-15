"""Offline diagnostic replay only. Reconstruct binding paths and check every traced finish."""
from collections import Counter
import math
from gcnalns.core.recovery import _fault_time,_choose_recovery_node
from gcnalns.core.fault_set import build_fault_set,Fault
from gcnalns.core.dag import schedule_order
from gcnalns.core.schedule_eval import exec_time
from gcnalns.core.recovery import simulate_fault

EPS=1e-9


def trace(inst,sol,base,fault,factory,cfg):
    """Track the longest binding fault-to-end path and union across ties."""
    wf=inst.workflow
    nodes=inst.continuum.nodes
    r=cfg["recovery"]
    t=_fault_time(fault,base,inst,factory)
    failed={fault.k} if fault.kind=="node" else set()
    usage=Counter()
    mem=Counter()
    for i,ks in sol.placement.items():
        for k in ks:
            usage[k]+=wf.tasks[i].resource
            mem[k]+=wf.tasks[i].mem
    free={k:(0.,0,0) for k in nodes}
    effective={}
    ft={}
    host={}
    def merge(options):
        mx=max(z[0] for z in options)
        depth=mask=0
        for value,length,bits in options:
            if value>=mx-EPS:
                depth=max(depth,length)
                mask|=bits
        return mx,depth,mask
    def arrival(i,k,link):
        bound=[free[k]]
        for p in wf.predecessors(i):
            d=wf.data.get((p,i),0.)
            delay=factory.comm_delay(host[p],k,d)
            z,l,m=effective[p]
            if link and p==fault.i:
                z=max(z,t)+r["delta_link_rec"]
            bound.append((z+delay,l,m))
        return bound
    def finish(i,z,l,m,hit):
        if hit or l:
            return z,l+1,m|(1<<int(i))
        return z,0,0
    for i in schedule_order(wf,cfg):
        repl=sol.replicas(i)
        active=sol.is_active(i)
        link=fault.kind=="link" and fault.j==i
        hit=link
        alive={}
        for k in repl:
            if fault.kind=="task" and fault.i==i and fault.k==k:
                hit=True
                continue
            start,depth,mask=merge(arrival(i,k,link))
            z=start+exec_time(inst,i,k)
            if k in failed and z>t+EPS:
                hit=True
                continue
            alive[k]=(z,depth,mask)
        if alive:
            for k,(z,l,m) in alive.items():
                if hit and active:
                    floor=t+r["delta_detect"]+r["delta_switch"]+r["delta_sync"]
                    if floor>z+EPS:
                        l=m=0
                    z=max(z,floor)
                alive[k]=free[k]=finish(i,z,l,m,hit)
            k=min(alive,key=lambda x:alive[x][0])
        else:
            barred={nodes[k].fault_domain for k in repl} if active else set()
            k=_choose_recovery_node(inst,sol,i,failed,barred,usage,mem,ft,host,factory,cfg)
            if k is None:
                return math.inf,0,0,0
            options=arrival(i,k,link)+[(t+r["delta_detect"]+r["delta_replan"],0,0)]
            start,l,m=merge(options)
            free[k]=finish(i,start+nodes[k].queue_wait+exec_time(inst,i,k),l,m,True)
            usage[k]+=wf.tasks[i].resource
            mem[k]+=wf.tasks[i].mem
        host[i]=k
        effective[i]=free[k]
        ft[i]=free[k][0]
    delayed=sum(ft[i]>base.eff_finish[i]+EPS for i in ft)
    return *merge(effective.values()),delayed


def label(inst,sol,base,res,factory,cfg):
    # If baseline misses D, no nonnegative recovery budget exists. Do not fabricate labels.
    late=base.cmax>inst.deadline+EPS
    counts=Counter()
    budget=Counter()
    worst=[]
    union=0
    missing=0
    err=0.
    attributable=0
    recoverable=0
    if not late and res.r_max>res.r_eff+EPS:
        neutral=simulate_fault(inst,sol,base,Fault("node",k=-1),factory,cfg)
        for fault in build_fault_set(inst,sol,base):
            name=fault.label()
            value=res.per_fault[name]
            if value<=res.r_eff+EPS:
                continue
            counts[fault.kind]+=1
            if value>inst.recovery_window+EPS:
                budget[fault.kind]+=1
            z,depth,mask,delayed=trace(inst,sol,base,fault,factory,cfg)
            ref=res.per_fault_cmax[name]
            if z!=ref and not abs(z-ref)<=EPS:
                raise ValueError((name,z,ref))
            if math.isfinite(z):
                err=max(err,abs(z-ref))
            # Use a no-hit control with the same recovery recurrence, as
            # fault-free compute_schedule can use a different input replica.
            causal=math.isfinite(z) and z>neutral+EPS
            if causal:
                attributable+=1
            if math.isfinite(z):
                recoverable+=1
            if not mask or not causal:
                missing+=1
            else:
                union|=mask
            if value==res.r_max or abs(value-res.r_max)<=EPS:
                worst.append(dict(name=name,kind=fault.kind,depth=depth,tasks=mask.bit_count(),delayed=delayed,
                                  mask=mask,attributed=bool(mask and causal)))
    return dict(bits=union,late=late,missing=missing,checked=sum(counts.values()),
                causal=attributable,finite=recoverable,err=err,counts=dict(counts),
                budget=dict(budget),worst=worst)
