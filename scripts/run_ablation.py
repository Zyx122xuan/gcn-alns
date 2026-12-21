"""Run after the main panel. python -B scripts/run_ablation.py <registered lock.json>"""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_formal as f
from gcnalns.ablations import v11

DEV = Path("results/k2_dev")
RUNNER = "scripts/run_ablation.py"
SOURCE = "src/gcnalns/ablations/v11.py"


def identity():
    files = {}
    for path in [RUNNER,SOURCE,*(v11.path(k).as_posix() for k in v11.CHANGES)]:
        files[path] = f.sha(f.git("show","HEAD:"+path))
        f.require(f.sha(Path(path).read_bytes().replace(b"\r\n",b"\n"))==files[path],path)
    return dict(files=files,ablation_diffs={k:v11.check(k)[1] for k in v11.CHANGES})


def dispatch(cases):
    jobs = [dict(case=r,base=k,offset=o) for r in sorted(cases,key=lambda r:r["iid"])
            for k in v11.CHANGES if not r["group"].endswith("_large") or k in ("A1","A6")
            for o in f.OFFSETS]
    f.random.Random(2026).shuffle(jobs)
    return jobs


class Finals(f.Finals):
    def __call__(self,inst,sol,cfg):
        return super().__call__(inst,sol,f.load_config(f.CONF))


def trajectory(job):
    name = job["base"]
    rc = f.rc
    def observed(inst,main_cfg,offset,finals):
        cfg,_ = v11.check(name)
        with v11.variant(cfg,f.vc) as traces:
            rows,hist = rc(inst,cfg,offset,finals)
        hist["variant"] = name
        if name=="A1":
            hist["a1"] = traces
            f.require(len(traces)==len(hist["rounds"]),"A1 round coverage")
            for r,t in zip(hist["rounds"],traces):
                f.require(t["search_calls"]==0 and t["end_requests"]<=1
                          and t["end_calls"]+t["r1_calls"]==r["misses"]
                          and t["end_requests"]+t["r1_requests"]==r["misses"]+r["hits"]
                          and (not t["r1_requests"] or t["end_feasible"])
                          and (not r["completed"] or t["end_requests"]==int(t["estimate_updates"]>0)),
                          "A1 phases",t)
        # Include the same R1 trace and cutoff counters as the main runner.
        for row in rows:
            f.require(0<=row["r1_removed"]<=row["r1_calls"] and row["r1_cpu"]>=0,"R1 counters")
            if name=="A7" and row["solution"] is not None:
                f.require(row["active"]==row["extra"]==0 and row["replicas"]==job["case"]["n"],
                          "A7 non-passive deployment")
        if name=="A5":
            f.require(len(hist["rounds"])==1,"A5 rounds")
        return rows,hist
    with patch.object(f,"rc",observed),patch.object(f,"Finals",Finals):
        result = original_trajectory(dict(job,base=f.vc.RC))
    for r in result["rows"]:
        r["method"] = name
    return result


original_trajectory = f.trajectory
original_child = f.child


def child(job,attempt,path):
    with patch.object(f,"trajectory",trajectory):
        original_child(job,attempt,path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock",type=Path)
    path = parser.parse_args().lock
    dev = path==DEV/"lock.json"
    f.require(dev or path==f.FORMAL/"lock.json","lock path")
    if dev:
        from results.k2_dev.main import locked
        cases,registration = locked()
        manifest = DEV/"variants.json"
        f.require(manifest.read_bytes()==f.git("show","HEAD:"+manifest.as_posix()),"variant registration")
        expected = f.json.loads(manifest.read_bytes())
        out = DEV/"ablation"
    else:
        cases,registration = f.locked(path)
        expected = f.json.loads(path.read_bytes())["ablations"]
        out = Path("results/formal_ablation")
    f.require(expected==identity(),"ablation identity")
    registration["ablations"] = expected
    jobs = dispatch(cases)
    f.require(len(jobs)==(327 if dev else 5535),"job count")
    with patch.object(f,"child",child),patch.object(f,"labels",lambda j:[j["base"]]):
        f.execute(jobs,out,registration)


if __name__=="__main__":
    main()
