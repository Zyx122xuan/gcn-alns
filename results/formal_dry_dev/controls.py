"""Isolated control-flow checks. No solver execution or resource access."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

from scripts import run_formal as r


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("unexpected acceptance")


def main():
    lock=r.DEV/"lock.json"
    cases,_=r.locked(lock)
    rejects(r.locked,Path("arbitrary.json"))
    with patch.object(Path,"read_bytes",return_value=b"{}"):
        rejects(r.locked,lock)
    for key,value in [("path","unregistered.json"),("sha","0"*64),("iid","unregistered"),
                      ("offsets",[300,301,302]),("workflow","other")]:
        changed=deepcopy(cases)
        changed[0][key]=value
        rejects(r.validate_cases,changed,True)
    rejects(r.validate_cases,cases[:-1],True)
    # Synthetic worker messages exercise both parent branches. No worker,
    # failure injection or writes in the actual rehearsal directory.
    job=next(x for x in r.dispatch(cases) if x["base"]=="Standard-GA")
    for successful_retry in [False,True]:
        seen=[]
        class Process:
            pid=123
            sentinel=1
            exitcode=0
            def __init__(self,target,args):
                self.args=args
            def start(self):
                j,a,path=self.args
                seen.append((deepcopy(j),a))
                data=dict(job=j,attempt=a,ok=a==2 and successful_retry)
                if data["ok"]:
                    data["rows"]=[dict(mock=True)]
                else:
                    data["error"]="mock error"
                with r.gzip.open(path,"xb") as f:
                    f.write(r.encode(data))
            def join(self):
                pass
            def close(self):
                pass
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), \
             patch.object(r.mp,"get_context") as context,patch.object(r,"wait",side_effect=lambda x:x):
            context.return_value.Process=Process
            out=Path(folder)/"mock"
            r.execute([job],out,{})
            assert seen==[(job,1),(job,2)]
            assert len(list((out/"attempts").iterdir()))==2
            journal=[json.loads(x) for x in (out/"journal.jsonl").read_bytes().splitlines()]
            assert [x["ok"] for x in journal]==[False,successful_retry]
            rows=[json.loads(x) for x in (out/"rows.jsonl").read_bytes().splitlines()]
            if successful_retry:
                assert len(rows)==1 and rows[0]["attempt"]==2
            else:
                assert len(rows)==9 and all(not x["feasible"] and x["failed"] and
                       x["offset"]==job["offset"] and x["cost"] is None for x in rows)
    # No evaluated individuals: use the real cutoff formatter but no solver.
    def before_first(self,inst,*,on_generation):
        self.verifier=SimpleNamespace(_verification_cache=None)
        raise r.bp.Cutoff
    with patch.object(r.vc.CountedExact,"schedule",before_first):
        rows,_=r.exact_moma(SimpleNamespace(workflow=SimpleNamespace(num_tasks=100)),
                            r.load_config(r.CONF),200,r.Finals())
    assert len(rows)==3 and all(x["generation"]==-1 and x["initial_evals"]==0 and
            not x["feasible"] and x["solution"] is None and x["cost"] is None for x in rows)
    print("8 negative input checks, 2 mocked retry paths and 3 empty cutoffs passed")


if __name__=="__main__":
    main()
