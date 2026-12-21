"""Run after the main panel. python -B scripts/run_ablation.py <registered lock.json>"""
import argparse
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_formal as f
from gcnalns.ablations import v12

DEV = Path("results/formal_dry_dev_r2")
RUNNER = "scripts/run_ablation.py"
SOURCE = "src/gcnalns/ablations/v12.py"


def identity():
    files = {}
    for path in [RUNNER,SOURCE,v12.MAIN.as_posix(),
                 *(v12.path(k).as_posix() for k in v12.CHANGES)]:
        files[path] = f.sha(f.git("show","HEAD:"+path))
        f.require(f.sha(Path(path).read_bytes().replace(b"\r\n",b"\n"))==files[path],path)
    return dict(files=files,ablation_diffs={k:v12.check(k)[1] for k in v12.CHANGES})


def dispatch(cases):
    jobs = [dict(case=r,base=k,offset=o) for r in sorted(cases,key=lambda r:r["iid"])
            for k in v12.CHANGES if not r["group"].endswith("_large") or k in ("A1","A6")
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
        cfg,_ = v12.check(name)
        with v12.variant(cfg,name):
            rows,hist = rc(inst,cfg,offset,finals)
        hist["variant"] = name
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


def child(job,attempt,path,run_provenance=None):
    with patch.object(f,"trajectory",trajectory):
        original_child(job,attempt,path,run_provenance)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock",type=Path)
    parser.add_argument("--output",type=Path,default=None)
    args = parser.parse_args()
    path = args.lock
    dev = path==DEV/"lock.json"
    f.require(dev or path==f.FORMAL/"lock.json","lock path")
    if dev:
        cases, registration = f.locked(path)
        expected = identity()
        out = args.output or DEV/"ablation"
    else:
        cases,registration = f.locked(path)
        expected = f.json.loads(path.read_bytes())["ablations"]
        out = args.output or Path("results/formal_ablation")
    f.require(expected==identity(),"ablation identity")
    f.require_provenance(formal=not dev)
    registration["provenance"] = f.provenance()
    registration["ablations"] = expected
    jobs = dispatch(cases)
    f.require(len(jobs)==(372 if dev else 5535),"job count")
    with patch.object(f,"child",child),patch.object(f,"labels",lambda j:[j["base"]]):
        f.execute(jobs,out,registration)


if __name__=="__main__":
    main()
