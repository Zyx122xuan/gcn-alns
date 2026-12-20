"""Whole RC-ALNS-B trajectories before and after S4+. Run in fresh workers."""
from diag import D,load,read,check,mp,time,Path,RCALNSBudget,load_config,write_csv
from gcnalns.algorithms.alns.operators import REPAIR_OPS
from collections import defaultdict
import cProfile,pstats,sys
from bisect import bisect_right

G=Path("results/v11_search_dev")
F=Path("results/verify_v11_dev")
CONF=Path("config/rc_alns_v11_dev.yaml")
CATS=("quick","destroy","repair","schedule","verify","other")


def selection():
    pairs={("SIPHT","medium"),("LIGO","medium"),("Montage","tight")}
    es=[x for x in read(D/"panel.csv") if x["source"]=="synthetic" or
        (x["scale"]=="medium" and (x["workflow"],x["sla"]) in pairs)]
    check(len(es)==6,"selection")
    return es


def job(e):
    inst=load(e)
    s=RCALNSBudget(load_config(CONF),400)
    p=cProfile.Profile()
    p.runcall(s.schedule,inst)
    stats=pstats.Stats(p)
    times=defaultdict(float)
    records=[]
    names={x.__name__ for x in REPAIR_OPS.values()}
    for (path,no,fn),(prim,calls,own,cum,callers) in stats.stats.items():
        file=Path(path).name
        records.append(dict(iid=inst.iid,scale=e["scale"],file=file,line=no,function=fn,
                            calls=calls,self_s=own,cum_s=cum))
        if (file,fn)==("solver.py","_quick_eval"):
            times["quick"]+=cum
        if (file,fn)==("solver.py","_destroy"):
            times["destroy"]+=cum
        if file=="operators.py" and fn in names:
            times["repair"]+=cum
        if (file,fn)==("recovery.py","verify"):
            times["verify"]+=cum
        if (file,fn)==("schedule_eval.py","compute_schedule"):
            times["schedule"]+=cum
            for (caller,_,who),detail in callers.items():
                if who=="_quick_eval":
                    times["quick"]-=detail[3]
                if who=="verify":
                    times["verify"]-=detail[3]
                if who in names or who=="_destroy":
                    raise ValueError("unexpected nested schedule")
    times["other"]=stats.total_tt-sum(times.values())
    check(min(times.values())>=0,"overlap",times)
    cpu={key:s.cpu*times[key]/stats.total_tt for key in CATS}
    info=dict(iid=inst.iid,scale=e["scale"],tasks=e["tasks"],offset=400,c=2,
              cpu=s.cpu,profile_s=stats.total_tt,iterations=bisect_right(s.iterations,s.clock.limits[-1]),
              rounds=len(s.rounds),misses=s.verification_misses,**cpu)
    return info,records


def main(stage):
    check(stage in ("before","after"),stage)
    with mp.Pool(6,maxtasksperchild=1) as pool:
        pairs=[]
        for x in pool.imap_unordered(job,selection()):
            pairs.append(x)
            print(x[0],flush=True)
    write_csv(G/(stage+"_cpu.csv"),[a for a,b in pairs])
    write_csv(G/(stage+"_profile.csv"),[r for a,b in pairs for r in b])


if __name__=="__main__":
    main(sys.argv[1])
