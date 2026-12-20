"""Reject certificates, current solution at the cutoff, and immutable offline inputs."""
from full_profile import *
from sample import OLD,DEST,cases,bp
from diag import dep,rec,alns
from probe import write_json
from collections import Counter
from contextlib import ExitStack
import random,inspect,json,pickle,gzip

RAW=G/"rejections"


def selection_stuck():
    candidates=[]
    for panel,path in (("v2b",OLD/"combined.csv"),("v2c",DEST/"runs.csv")):
        groups=defaultdict(list)
        for r in read(path):
            if r["c"] in ("","2.0"):
                groups[r["iid"]].append(r)
        for i,rows in groups.items():
            rc=[r for r in rows if r["method"]=="RC-ALNS-B"]
            check(len(rc)==3,i)
            good=sorted({r["method"] for r in rows if r["feasible"]=="True"})
            if good and all(r["feasible"]=="False" for r in rc):
                candidates.append(dict(iid=i,panel=panel,feasible_methods="|".join(good)))
    candidates.sort(key=lambda x:x["iid"])
    chosen=candidates if len(candidates)<=30 else random.Random(2026).sample(candidates,30)
    inputs=cases()
    known={r["iid"] for r in read(F/"scale.csv") if r["feasible11"]=="False"}
    check(len(known)==6,"F stuck cases")
    cases_e={r["iid"]:r for r in read(D/"panel.csv")}
    tasks=[]
    for i in sorted(known|{x["iid"] for x in chosen}):
        r=cases_e[i] if i in known else inputs[i]
        tasks.append(dict(iid=i,path=Path(r["path"]).as_posix(),sha=r["sha"],
                          n=int(r["tasks"] if i in known else r["n"]),
                          group=r["scale"] if i in known else r["group"],
                          workflow=r["workflow"],sla=r["sla"],source="F" if i in known else "extra"))
    return candidates,sorted(tasks,key=lambda e:-e["n"])


def instance(e):
    return bp.fresh(dict(e,path=Path(e["path"])))


def encode(sol):
    return [list(sol.placement.items()),list(sol.mode.items()),list(sol.order.items()),sol.meta]


def decode(data):
    from gcnalns.core.model import Solution
    a,b,c,m=data
    return Solution(dict(a),dict(b),dict(c),meta=m)


def job(e):
    inst=instance(e)
    s=RCALNSBudget(load_config(CONF),400)
    limit=2*e["n"]
    snapshots={}
    rejected=[]
    hooks={}
    def watch(fn,fragment,name):
        src,start=inspect.getsourcelines(fn)
        n,=[start+j for j,t in enumerate(src) if fragment in t]
        hooks[fn.__code__,n]=name
    watch(rec._accelerated,"pool.move_to_end","early")
    watch(alns.ALNS._search,"obj, cost, sched, est_r, r_eff, est_feas, viol = self._quick_eval(","init")
    watch(alns.ALNS._search,"cur_pen, cur_cost, cur_viol, cur_cbase = cobj","accept")
    watch(alns.ALNS._search,"o, c, s, er, rf, ef, v = self._quick_eval(","restart")

    def observe(code,n):
        tag=hooks.get((code,n))
        if tag is None:
            return sys.monitoring.DISABLE
        elapsed=time.process_time()-s.clock.start
        v=sys._getframe(1).f_locals
        if tag=="early":
            rejected.append((elapsed,len(s.rounds)+1,v["key"],v["delay"],v["r_eff"],
                             v["fault"].label(),pickle.dumps(v["solution"],protocol=5)))
        elif elapsed<=limit:
            # Snapshot only the selected warm start and accepted current states.
            if tag=="init" and "initial" not in snapshots:
                snapshots["initial"]=(elapsed,v["cur"].clone())
            snapshots["current"]=(elapsed,v["cur"])

    mon=sys.monitoring
    with ExitStack() as stack:
        mon.use_tool_id(4,"reject")
        stack.callback(mon.free_tool_id,4)
        mon.register_callback(4,mon.events.LINE,observe)
        stack.callback(mon.register_callback,4,mon.events.LINE,None)
        for code in {x[0] for x in hooks}:
            mon.set_local_events(4,code,mon.events.LINE)
            stack.callback(mon.set_local_events,4,code,0)
        s.schedule(inst)
    check(len(snapshots)==2,e)
    path=RAW/(inst.iid+".jsonl.gz")
    with gzip.open(path,"xt",encoding="utf8",compresslevel=3) as f:
        for seq,(elapsed,k,key,delay,eff,label,blob) in enumerate(rejected):
            sol=pickle.loads(blob)
            row=dict(iid=inst.iid,seq=seq,cpu=elapsed,round=k,kind=key[0],
                     key=":".join(map(str,key)),label=label,delay=delay,r_eff=eff,
                     solution=dep(sol),deployment=encode(sol))
            f.write(json.dumps(row,separators=(",",":"))+"\n")
    write_json(RAW/(inst.iid+".json"),{k:dict(cpu=t,deployment=encode(sol),solution=dep(sol))
                                      for k,(t,sol) in snapshots.items()})
    best=min((ev[2] for r in s.rounds for ev in r.events),default=None)
    return dict(e,budget=limit,cpu=s.cpu,rounds=len(s.rounds),iterations=len(s.iterations),
                feasible=s.feasible,best=best,misses=s.verification_misses,hits=s.verification_hits,
                early=len(rejected),full=s.verification_misses-len(rejected))


def main():
    check((G/"regression.json").is_file(),"gate")
    candidates,tasks=selection_stuck()
    write_csv(G/"extra.csv",candidates)
    RAW.mkdir()
    out=[]
    with mp.Pool(26,maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(job,tasks):
            out.append(r)
            print(r["iid"],r["early"],r["full"],r["feasible"],flush=True)
    write_csv(G/"observations.csv",out)


if __name__=="__main__":
    main()
