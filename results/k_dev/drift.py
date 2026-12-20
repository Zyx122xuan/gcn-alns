"""Only retained dev outputs. Attribute endpoint shifts to generation, step or repair cutoffs."""
from results.k_dev.audit import D,OLD,f,lines,read_log,csv_out,locked,CFG,instance,Solution,patch
from results.k_dev.main import endpoint
from gcnalns.algorithms import ra_repair


def key(x):
    return (x["iid"],x["method"],x["offset"],x["c"])


def repair_prefix(case,old,new,raw):
    # Old attempts did not store trial states. Check BOTH endpoints against
    # one deterministic untimed chain from the identical returned raw deployment.
    inst = instance(case["path"],case["sha"])
    dep = read_log(OLD,old["index"])["deployments"][raw["solution"]]
    sol = Solution(**{k:{int(i):v for i,v in items.items()} for k,items in dep.items()})
    states = []
    original = ra_repair._evaluate
    class Enough(Exception):
        pass
    def inspect(inst,trial,*args,**kwargs):
        if len(states)>max(old["ra_accepted"],new["ra_accepted"]):
            raise Enough
        sched,res,cost = original(inst,trial,*args,**kwargs)
        if not states or (res.r_max<states[-1][1] and sched.cmax<=inst.deadline):
            states.append((f.content_hash({k:getattr(trial,k) for k in dep}),res.r_max,cost))
        return sched,res,cost
    with patch.object(ra_repair,"_evaluate",inspect):
        try:
            ra_repair.ra_repair(inst,sol,CFG)
        except Enough:
            pass
    for x in (old,new):
        assert f.encode(states[x["ra_accepted"]])==f.encode([x["solution"],x["r_max"],x["cost"]])
    assert (old["ra_accepted"]<new["ra_accepted"])==(old["ra_calls"]<new["ra_calls"])


def main():
    cases = {r["iid"]:r for r in locked()[0]}
    old,new = [{key(x):x for x in lines(directory/"rows.jsonl")} for directory in (OLD,D/"run")]
    rows = []
    for k,x in old.items():
        y = new[k]
        if f.encode(endpoint(x))==f.encode(endpoint(y)):
            continue
        iid,m,o,c = k
        assert o is not None
        if m==f.vc.RC:
            cause,metric = "search cutoff","iterations"
        elif x["generation"]!=y["generation"]:
            cause,metric = "generation cutoff","generation"
        else:
            cause,metric = "repair cutoff","ra_accepted"
            assert x["ra_reason"]==y["ra_reason"]=="budget" and x["r1_calls"] in (None,0)
            base = m.split("+")[0]
            raw = (iid,base,o,c)
            assert endpoint(old[raw])==endpoint(new[raw])
            if m.endswith("+RA"):
                repair_prefix(cases[iid],x,y,old[raw])
            else:
                for data,z in ((old,x),(new,y)):
                    assert endpoint(data[iid,base+"+RA",o,c])==endpoint(z)
        assert x[metric]!=y[metric]
        rows.append(dict(iid=iid,method=m,offset=o,c=c,cause=cause,metric=metric,old=x[metric],
                         new=y[metric],old_solution=x["solution"],new_solution=y["solution"]))
    csv_out(D/"drift.csv",rows)
    print(f.Counter(x["cause"] for x in rows))


if __name__=="__main__":
    main()
