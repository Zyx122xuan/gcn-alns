"""Fail-closed paired development runs for v5-phase. Run paired, then v3."""
import gzip
import hashlib
import json
import multiprocessing as mp
import random
import sys
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from gcnalns.utils.provenance import json_safe

from scripts.v5_gate import (FOLDER as GATE, ROOT, PRIOR, PROTOCOL3, MODEL3, CFG, ALNS, GCN,
    WORKERS, Audit, configuration, load_instance, make_scheduler, evaluate, components,
    deployment_key, _worker_init, load_json, write_manifest, file_hash, code_version, content_hash)

FOLDER = ROOT/"phase"
PHASE = "Phase"
SOURCE = "e238b29dbd8c2261db0399b169e18bfcdfa0f9f8a150b703a35a89c3d2bf86fd"
COLUMNS = ("cur","cand","best","best_feasible","rng","state")
STATE = """cur_pen cur_cost cur_viol cur_cbase best_pen best_cost best_viol best_feasible_cost
T no_improve restarts_left conv_iter first_feas_iter d_names r_names dw rw dscore rscore dcount
rcount total_eval total_prune""".split()
ACTION = "d_name r_name removed accept outcome budget cobj ccost cest_r creff cest_feas cviol cand_val".split()
stop = None


def inputs():
    assert __debug__ and code_version()["sha256"] == SOURCE
    entries = []
    for group,root,folder in [("small", PRIOR, PROTOCOL3.parent/"train"),
                               ("medium60", ROOT/"medium60", ROOT/"medium60"/"instances")]:
        data = load_json(root/"inputs.json")
        assert content_hash(data["entries"]) == data["inputs"]
        for e in data["entries"]:
            if e["group"] != group:
                continue
            path = Path(e["path"]).resolve()
            assert path.parent == folder.resolve() and file_hash(path) == e["sha"]
            assert load_json(path)["meta"]["role"] == "train"
            if group == "small":
                assert e["hour"] in (90,72,107) and e["iid"].startswith("train_")
            entries.append(e)
    prev = load_json(GATE/"complete.json")["spec"]
    assert prev["model"] == file_hash(MODEL3) and prev["config"] == file_hash(CFG)
    assert content_hash(entries) == prev["inputs"]
    assert len({e["iid"] for e in entries}) == 195
    assert Counter(e["group"] for e in entries) == {"small":135,"medium60":60}
    return entries


def digest(x):
    return hashlib.sha256(repr(x).encode("utf8")).hexdigest()


def dep(sol):
    return None if sol is None else digest((sol.placement, sol.mode, sol.order))


class Prefix:
    """Snapshot at loop entry before activation, plus terminal frame if still plain."""
    def __init__(self, s, audit, reference=None):
        self.s, self.audit, self.reference = s, audit, reference
        self.frame, self.done, self.seconds, self.rows = None, False, 0., []
        original = s._search_objective
        def observe(*args):
            if not self.done:
                frame = sys._getframe(1)
                if self.frame is None:
                    self.frame = frame
                    assert frame.f_code.co_name == "_search"
                # Candidate evaluation is mid-step (step counter already incremented).
                if len(self.rows) == audit.step and frame.f_locals["it"] == audit.step:
                    self.capture()
            return original(*args)
        s._search_objective = observe

    def capture(self):
        t0 = time.perf_counter()
        s, a, x = self.s, self.audit, self.frame.f_locals
        assert len(self.rows) == a.step and s.phase_start is None
        assert "low_gcn" not in x["d_names"] and getattr(s,"_runner",None) is None
        assert x["gcn_score"] is x["gcn_mode"] is None and not s.guided_steps
        if a.step:
            assert x["step_score"] is x["step_mode"] is None
        state = ([x[k] for k in STATE], [x[k] for k in ACTION] if a.step else [],
                 a.restarts, a.records, a.costs, s.verification_hits, s.verification_misses)
        row = [dep(x.get(k)) for k in COLUMNS[:4]] + [digest(s.rng.bit_generator.state), digest(state)]
        if self.reference is not None:
            assert a.step < len(self.reference), ("longer prefix",a.step)
            for field,actual,expected in zip(COLUMNS,row,self.reference[a.step]):
                assert actual == expected, (a.step,field,actual,expected)
        self.rows.append(row)
        self.done = bool(a.records)
        self.seconds += time.perf_counter()-t0

    def finish(self):
        if not self.done:
            self.capture()
        self.frame = None
        end = self.audit.records[0][0] if self.audit.records else self.audit.step
        assert len(self.rows) == end+1
        if self.reference is not None:
            assert len(self.rows) == len(self.reference)


def solve(e,m,r,reference=None):
    assert not stop.value
    seed = r + (100 if e["group"] == "medium60" else 0)
    cfg = configuration(m)
    cfg["alns"].update(slack_gate=False,phase_gcn=m==PHASE)
    assert cfg.get("alns.verification_cache") and not cfg.get("alns.worst_node_removal")
    assert file_hash(e["path"]) == e["sha"]
    inst = load_instance(e["path"],cfg)
    name = GCN if m == PHASE else m
    s = make_scheduler(name,cfg,seed=seed,model_path=str(MODEL3))
    assert (s.max_iter,s.restarts) == (1000,2) and inst.iid == e["iid"]
    a = Audit(s)
    prefix = None if m == GCN else Prefix(s,a,reference)
    if m == PHASE:
        def forbidden(*args,**kwargs):
            raise AssertionError("GCN greedy warm start")
        s._gcn_greedy = forbidden
    roulette,destroy = s._roulette,s._destroy
    def wheel(names,weights):
        if stop.value:
            raise InterruptedError()
        if "random" in names:
            assert ("low_gcn" in names) == (m == GCN or (m == PHASE and bool(a.records)))
        return roulette(names,weights)
    def check(op,instance,cand,fac,hook):
        assert (hook is not None) == (m == GCN or (m == PHASE and bool(a.records)))
        return destroy(op,instance,cand,fac,hook)
    s._roulette, s._destroy = wheel,check
    start = time.perf_counter()
    sol = s.schedule(inst)
    if prefix:
        prefix.finish()
    assert s._verification_cache is None
    result = evaluate(inst,sol,cfg,name,scheduler=s,rep=seed)
    elapsed = time.perf_counter()-start
    assert result["feasible"] == bool(a.costs) and 900 <= a.step <= 1000
    if a.costs:
        assert min(a.costs) == result["cost_total"] and a.key == deployment_key(sol)
    first = a.records[0][0] if a.records else None
    activation = first+1 if m==PHASE and first is not None and first<a.step else None
    assert s.phase_start == activation
    assert s.guided_steps == (a.step if m==GCN else a.step-first if activation else 0)
    if m == PHASE:
        assert (s._runner is not None) == bool(activation)
    solution = dict(placement=sol.placement,order=sol.order,mode=sol.mode,meta=sol.meta)
    row = dict(**e,method=m,rep=r,offset=seed,steps=a.step,seconds=elapsed,
        audit_s=prefix.seconds if prefix else 0.,first=first,guided=s.guided_steps,
        activation=activation,confirmed=len(a.costs),feasible=result["feasible"],
        cost=result["cost_total"],extra=sum(len(ns)-1 for ns in sol.placement.values()),
        rmax=result["r_max"],restarts=a.restarts,hits=s.verification_hits,misses=s.verification_misses,
        **components(inst,sol,result),solution=content_hash(solution),deployment=solution)
    if m != PHASE:
        path = GATE/"runs"/f"{e['iid']}_{m}_{r}.json"
        assert file_hash(path) == previous[path.name]
        old = load_json(path)
        for k in ("solution","feasible","cost","rmax","steps","hits","misses","extra"):
            assert old[k] == json_safe(row[k]), ("historical replay",m,k,old[k],row[k])
    return row,prefix.rows if prefix else []


def init(flag):
    global stop,previous
    stop = flag
    previous = load_json(GATE/"complete.json")["files"]
    _worker_init()


def worker(task):
    stage,e,r = task
    if stop.value:
        return None
    try:
        path = FOLDER/"runs"/f"{stage}_{e['iid']}_{r}.json.gz"
        if stage == "paired":
            base,btrace = solve(e,ALNS,r)
            phase,ptrace = solve(e,PHASE,r,btrace)
            assert (base["first"],base["feasible"]) == (phase["first"],phase["feasible"])
            if not phase["guided"]:
                assert base["solution"] == phase["solution"]
            assert btrace == ptrace
            rows,traces = [base,phase],[btrace,ptrace]
        else:
            rows,traces = [solve(e,GCN,r)[0]],[]
        data = dict(rows=json_safe(rows),traces=traces)
        with gzip.open(path,"wt",encoding="utf8",compresslevel=1) as output:
            json.dump(data,output,default=lambda x:x.item(),separators=(",",":"))
        return path.name,file_hash(path),len(traces[0]) if traces else 0
    except BaseException:
        if not stop.value:
            stop.value = 1
            write_manifest(dict(stage=stage,iid=e["iid"],rep=r,reason=traceback.format_exc()),FOLDER/"STOP.json")
        return None


def verify(stage,spec):
    complete = load_json(FOLDER/f"complete_{stage}.json")
    assert complete["spec"] == spec and len(complete["files"]) == 975
    for name,h in complete["files"].items():
        assert name.startswith(stage+"_") and file_hash(FOLDER/"runs"/name) == h
    return complete


def main(stage):
    assert stage in ("paired","v3") and not (FOLDER/"STOP.json").exists()
    entries = inputs()
    spec = dict(source=SOURCE,model=file_hash(MODEL3),config=file_hash(CFG),inputs=content_hash(entries),
        plan=file_hash(FOLDER/"PLAN_ZH.md"),script=file_hash(__file__),columns=list(COLUMNS),
        helpers=[file_hash("scripts/"+n+".py") for n in ("v5_gate","v5_run","v4_cost_run")],
        prior=file_hash(GATE/"complete.json"),cache=True,workers=WORKERS)
    dest = FOLDER/f"complete_{stage}.json"
    assert not dest.exists()
    if stage == "v3":
        verify("paired",spec)
    else:
        write_manifest(dict(spec=spec,commit=code_version()["git_commit"]),FOLDER/"manifest.json")
    (FOLDER/"runs").mkdir(exist_ok=True)
    (FOLDER/"runs"/".gitignore").write_text("*\n")
    todo = [(stage,e,r) for e in entries for r in range(5)]
    random.Random(50721).shuffle(todo)
    t = time.perf_counter()
    flag = mp.RawValue("i",0)
    files,checks = {},0
    with ProcessPoolExecutor(WORKERS,initializer=init,initargs=(flag,)) as pool:
        futures = [pool.submit(worker,task) for task in todo]
        for future in as_completed(futures):
            item = future.result()
            if item is None or flag.value:
                for f in futures:
                    f.cancel()
                raise RuntimeError("STOP, see STOP.json")
            key,digest_,count = item
            files[key] = digest_
            checks += count
            if len(files)==1 or len(files)%25==0:
                print(stage,len(files),"/",len(todo),"checks",checks,"seconds",round(time.perf_counter()-t,1),flush=True)
    assert len(files)==975 and not flag.value and code_version()["sha256"]==SOURCE
    write_manifest(dict(spec=spec,files=dict(sorted(files.items())),checks=checks,
                        wall_s=time.perf_counter()-t),dest)
    verify(stage,spec)
    print(stage,"verified",checks,flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
