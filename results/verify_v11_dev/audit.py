"""Independent coverage and accounting checks. Does not execute a scheduler."""
from tables import *
from gcnalns.utils.provenance import file_hash


def main():
    archive=read(OUT/"archive.csv")
    check(len({(x["iid"],x["seq"]) for x in archive})==len(archive)==3458,"E")
    samples=read(OUT/"sample.csv")
    check(len({x["method"] for x in samples})==32 and
          set(Counter(r["method"] for r in samples).values())=={200},"sample")
    check(all(x["equal"]=="True" for x in samples+archive),"equal")
    for s in ("1","2"):
        frozen=read(OUT/("frozen"+s+".csv"))
        check(len({(r["iid"],r["rep"]) for r in frozen})==len(frozen)==975 and
              sum(r["B"]=="True" for r in frozen)==195 and all(r["A"]=="True" and
              r["solution"]==r["v5_solution"] and (r["rep"]!="0" or
              r["solution"]==r["B_solution"]) for r in frozen),"frozen",s)
    for name,n in (("trajectory",360),("construct",240)):
        t=read(OUT/(name+".csv"))
        check(len({(x["iid"],x["method"]) for x in t})==len(t)==n
              and all(x["v1"]==x["v11"] for x in t)
              and set(Counter(x["method"] for x in t).values())=={30},name)
    rows=read(OUT/"runs.csv")
    check(len(rows)==len({(x["iid"],x["method"],x["c"]) for x in rows})==99,"tiers")
    for r in read(OUT/"large.csv"):
        if r["method"]==RA:
            for k in ("cost","feasible","solution","full_verifications","ra_accepted"):
                same(r[k+"1"],r[k+"11"],r["iid"],k)
    for j in map(json.loads,(OUT/"journal.jsonl").read_text().splitlines()):
        calls=j["calls"]
        for r in j["rows"]:
            check(r["misses"]==r["full_verifications"]+r["early"],"misses")
            if j["method"]==RC:
                done=[x for x in calls if x["cpu_end"]<=r["budget"]]
                check(len(done)==r["misses"] and sum(x["partial"] for x in done)==r["early"],j["iid"])
                best=min((x[3] for x in j["history"]["events"] if x[1]<=r["budget"]),default=None)
                same(best,r["cost"],"budget event",j["iid"])
            elif j["method"]==EXACT:
                done=[x for x in j["history"]["evaluations"] if x[0]<=r["budget"]]
                check(r["initial_evals"]==min(len(done),50) and
                      r["misses"]+r["cache_hits"]==len(done),j["iid"])
            else:
                check(len(calls)==r["misses"],"repair")
    check(file_hash("config/frozen/rc_alns_v1.yaml")==
          "334a74a6c31819d71f889eb124bb5ab4c7c60ff981532d69c70dd244e4ef9376","frozen config")
    print("PASS archive sample both-frozen trajectory construct tiers RA budget config")


if __name__=="__main__":
    main()
