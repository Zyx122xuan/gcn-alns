"""Audit the training-only v4 upper-bound runs and tabulate both gates."""
import math
import argparse
import pandas as pd

from scripts.v4_upper import (UP, METHODS, EPS, PILOT, DEV, winner, training, passes,
                              file_hash, load_json, write_manifest, content_hash, SOURCE)


def read(stage):
    folder = UP / stage
    info = load_json(folder / "complete.json")
    hours = PILOT if stage == "pilot" else DEV
    entries = [r for r in training() if r["hour"] == hours[r["load"]]]
    spec = info["spec"]
    assert spec["source"] == SOURCE and spec["inputs"] == content_hash(entries)
    assert spec["script"] == file_hash("scripts/v4_upper.py")
    assert spec["plan"] == file_hash(UP.parent / "PLAN_ZH.md")
    triples = []
    states = []
    for i, e in enumerate(entries):
        for rep in range(1 if stage == "pilot" else 5):
            p = folder / "runs" / f"{e['iid']}_{rep}.json"
            assert file_hash(p) == info["files"][p.name]
            obj = load_json(p)
            assert e == obj["entry"]
            pos = (i + rep) % 3
            expected = ["pilot"] if stage == "pilot" else list(METHODS[pos:] + METHODS[:pos])
            assert [r["method"] for r in obj["runs"]] == expected
            for seq, run in enumerate(obj["runs"]):
                assert run["rep"] == rep and run["iid"] == e["iid"]
                row = {k: v for k, v in run.items() if k not in ("counts", "deployment", "states")}
                row.update({k:e[k] for k in ("load", "hour", "sla", "dag")})
                counts = run["counts"]
                assert sum(counts.get(k, 0) for k in ("extra_hits", "extra_misses")) == counts.get("queries", 0)
                assert 0 <= run["extra_s"] <= run["seconds"]
                triples.append(dict(**row, seq=seq, solution=content_hash(run["deployment"]), **counts))
                if stage != "pilot":
                    assert not run["states"]
                    if run["method"] == "oracle":
                        assert counts["steps"] <= 1000
                        assert counts["worst"] == sum(counts.get(k, 0) for k in
                            ("fallback", "infinite", "late", "singleton", "fixed_set", "events"))
                    continue
                assert len(run["states"]) == min(8, counts.get("unique", 0))
                seen = set()
                for state in run["states"]:
                    key = content_hash([state["initial"]["key"], state["node"], state["repair"]])
                    assert key not in seen
                    seen.add(key)
                    b = state["branches"]
                    hosts = {i for i, nodes, _ in state["initial"]["key"] if state["node"] in nodes}
                    assert len(b) == min(6, len(hosts)) and all(x["task"] in hosts for x in b)
                    assert all(x["v"] == max(0., x["r"] - x["b"]) for x in [state["initial"]] + b)
                    values = [x["v"] if x["valid"] else math.inf for x in b]
                    assert 2 <= len(b) <= 6 and len({x["task"] for x in b}) == len(b)
                    j = winner(values)
                    assert j == state["winner"]
                    assert all(abs(x["gain"] - (state["initial"]["v"] - x["v"])) <= EPS
                               for x in b if x["valid"])
                    diff = values[0] - values[j] if math.isfinite(values[0]) else None
                    states.append(dict(iid=e["iid"], hour=e["hour"], load=e["load"], sla=e["sla"],
                        dag=e["dag"], step=state["step"], repair=state["repair"], q=state["q"], k=len(b),
                        node=state["node"], original=b[0]["task"], best=b[j]["task"], best_rank=j+1,
                        v_before=state["initial"]["v"], v_first=values[0], v_best=values[j], delta=diff,
                        different=max(values) > min(values)+EPS, better=j>0,
                        raw_different=max(values)>min(values), raw_better=min(values)<values[0],
                        raw_delta=values[0]-min(values) if math.isfinite(values[0]) else None,
                        gain=min(values)+EPS < state["initial"]["v"], first_ok=b[0]["feasible"],
                        best_ok=b[j]["feasible"], rescued=b[j]["feasible"] and not b[0]["feasible"],
                        actionable=state["q"]<len(b), changes_set=j>=state["q"],
                        unchanged=sum(not x["changed"] for x in b),
                        zero=sum(x["valid"] and abs(x["gain"]) <= EPS for x in b),
                        hit=sum(x["hit"] for x in b)))
    runs = pd.DataFrame(triples)
    # Baselines use the stock solver. Leave uninstrumented counts blank.
    observed = runs.method.isin(["pilot", "oracle"])
    count_names = runs.columns[runs.columns.get_loc("solution")+1:]
    runs.loc[observed, count_names] = runs.loc[observed, count_names].fillna(0)
    runs[count_names] = runs[count_names].astype("Int64")
    assert not runs.duplicated(["iid","rep","method"]).any()
    runs.to_csv(folder/"runs.csv", index=False)
    return runs, pd.DataFrame(states), info["seconds"]


def distribution(series):
    x = series.dropna()
    return dict(n=len(x), mean=float(x.mean()), **{str(i):float(x.quantile(i/100))
                for i in (0,25,50,75,90,95,99,100)})


def offline(s, runs):
    assert s.k.sum() == runs.queries.sum() and s.hit.sum() == runs.extra_hits.sum()
    s.to_csv(UP/"pilot"/"states.csv", index=False)
    groups = {"all":s, **dict(list(s.groupby("load"))), "q1":s[s.q==1],
              "multi":s[s.q>1], "actionable":s[s.actionable]}
    result = {}
    for name, group in groups.items():
        fields = ("k","different","better","raw_different","raw_better","rescued","gain","first_ok","best_ok","actionable",
                  "changes_set","unchanged","zero","hit")
        result[name] = dict(n=len(group), **{k:int(group[k].sum()) for k in fields},
                            delta=distribution(group.delta), positive=distribution(group.loc[group.better, "delta"]))
    result["instances"] = s.iid.nunique()
    result["full"] = int((s.groupby("iid").size()==8).sum())
    result["queries_at_cap"] = round(6480*s.k.mean())
    result["projected_process_hours"] = float(runs.seconds.mean()*810/3600)
    return result


def paired(runs):
    assert len(runs) == 3 * 675 and runs["feasible"].isin([True, False]).all()
    assert (runs.groupby(["hour","method"]).size() == 225).all()
    assert (runs.groupby(["method","seq"]).size() == 225).all()
    table = runs.pivot(index=["iid", "rep"], columns="method", values="feasible").astype(int)
    assert len(table) == 675 and not table.isna().any().any()
    totals = {m:int(table[m].sum()) for m in METHODS}
    pairs = {}
    for m in METHODS[:2]:
        a, b = table.oracle, table[m]
        pairs[m] = dict(wins=int((a>b).sum()), losses=int((a<b).sum()),
                        both=int((a*b).sum()), neither=int(((a+b)==0).sum()),
                        net=int((a-b).sum()), diff_pp=float((a-b).mean()*100))
    group = runs.groupby(["load","hour","method"]).feasible.sum().unstack()
    group.to_csv(UP/"online"/"by_hour.csv")
    oracle = runs[runs.method=="oracle"]
    assert (oracle.queries.between(2*oracle.events,6*oracle.events)).all()
    assert (oracle.single + oracle.multi == oracle.events).all()
    assert (oracle.changed_single + oracle.changed_multi == oracle.changed_set).all()
    fixed = oracle[oracle.changed_set == 0].set_index(["iid","rep"])
    enhanced = runs[runs.method=="enhanced"].set_index(["iid","rep"]).loc[fixed.index]
    for col in ("solution", "feasible", "cost", "rmax", "hits", "misses"):
        assert fixed[col].equals(enhanced[col])
    return dict(totals=totals, pairs=pairs, proceed=passes(**totals),
                unchanged_runs=len(fixed),
                hourly=group.reset_index().to_dict(orient="records"),
                order_counts=runs.groupby(["method","seq"]).size().unstack().values.tolist(),
                ordinary_s=float((oracle.seconds-oracle.extra_s).mean()))


def summarize(stage):
    runs, states, wall = read(stage)
    summary = offline(states, runs) if stage == "pilot" else paired(runs)
    summary["wall_s"] = wall
    summary["time"] = {m:dict(total=float(g.seconds.sum()), mean=float(g.seconds.mean()),
                             median=float(g.seconds.median()), branches=float(g.extra_s.sum()),
                             main_misses=int(g.misses.sum())) for m, g in runs.groupby("method")}
    summary["counts"] = {k:int(runs[k].sum()) if k in runs else 0 for k in
        ("steps","worst","events","unique","duplicate","late","infinite","fallback","singleton",
         "fixed_set","queries","extra_hits","extra_misses","invalid","changed_first","changed_set",
         "single","multi","changed_single","changed_multi")}
    write_manifest(summary, UP/stage/"summary.json")
    print({k:v for k,v in summary.items() if k not in ("low","medium","high","multi","q1","actionable")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "online"])
    summarize(parser.parse_args().stage)
