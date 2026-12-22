"""Single panel runner. Only a registered, committed JSON lock is accepted.

From the repository root: python -B scripts/run_formal.py <path-to-lock.json>
One fresh process per trajectory, at most 26 in flight. No instance/seed options.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
for key in THREADS:
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), str(ROOT)]

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import random
import re
import socket
import subprocess
import time
import traceback
from collections import Counter, deque
from multiprocessing.connection import wait
from unittest.mock import patch

from gcnalns.algorithms import ra_repair
from gcnalns.algorithms.alns import solver as alns
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.algorithms.rc_alns_b_v12 import RCALNSBv12, best_at as best_at_v12
from gcnalns.config import load_config
from gcnalns.core.dag import compute_structural
from gcnalns.core.schedule_eval import exec_time
from gcnalns.data.instance_builder import instance_from_dict
from gcnalns.data.links import get_factory, pair_factors
from gcnalns.experiments import budget_panel as bp
from gcnalns.experiments import run_budget_v2 as v2, run_budget_v2b as vb, run_budget_v2c as vc
from gcnalns.utils.provenance import content_hash, file_hash, json_safe
from results.large_probe_dev import probe

CONF = Path("config/frozen/rc_alns_v12_r3.yaml")
CONFIG_SHA = "037e432050479472c1e057f73c2bc059584dc97cf88c7b94dda05db8e283a89a"
FINGERPRINT = "61f331ebb8f9b359818c0ec7dd944fb6087f928e6f7059f6fdd7426b078f6817"
RUNNER = "scripts/run_formal.py"
READER = "src/gcnalns/data/formal_pools.py"
DEV = Path("results/formal_dry_dev_r3")
REGRESSION = Path("results/formal_regression_v12_r3")
FORMAL = Path("results/formal_panel")
SEARCH = (vc.RC, vc.EXACT, *ra_repair.EVOLUTIONARY)
CONSTRUCT = (*ra_repair.CONSTRUCTIVE, "Full-Proactive")
OFFSETS = (200, 201, 202)
GROUPS = ("small", "real_medium", "medium60", "real_large", "synthetic_large")
FAMILIES = ("Montage", "CyberShake", "Epigenomics", "LIGO", "SIPHT")
RATES = bp.RATES
WORKERS = 26
REGRESSION_MODE = False
G_INDEX = Path("results/v11_search_dev/panel.csv")
L_INDEX = Path("results/large_probe_dev/panel.csv")
PARTS = ("primary", "backup", "comm", "reserve", "recovery")
COLUMNS = """method c budget iterations generation initial_evals initial_complete cpu wall
    full_verifications early_rejections cache_hits feasible cost solution c_base r_max extra
    primary backup comm reserve recovery final_cpu final_wall search_cpu search_wall
    search_overrun completed shared_from_c ra_limit ra_reason ra_calls ra_accepted ra_cpu
    ra_wall extra_granted extra_ra_cpu extra_ra_wall ra_overrun r1_cpu r1_wall r1_removed
    r1_calls best_round rounds best_generation
    deployment_id deadline r_eff margin worst_kind worst_key scenario_stats active passive replicas
    full_cpu full_scenarios early_cpu final_verify_cpu final_scenarios
    first_cpu first_confirmed_cpu improvements event_source method_version
    round_modes return_round return_mode over_backup_excluded""".split()


def require(ok, *why):
    if not ok:
        raise ValueError(*why)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def provenance():
    """Capture the exact source identity attached to every execution record."""
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT,
                                     text=True).splitlines()
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                   text=True).strip()
    identity = json.loads(Path("results/frozen_v12_r3/identity.json").read_bytes())
    sources = json.loads(Path("results/frozen_v12_r3/sources.json").read_bytes())
    files = {path: sha(git("cat-file", "blob", "HEAD:" + path))
             for path in sorted(sources)}
    return dict(head=head, clean=not status, status=status, files=files,
                total_fingerprint=identity["total_fingerprint"])


def require_provenance(*, formal):
    p = provenance()
    require(not formal or p["clean"], "formal execution requires clean workspace")
    identity = json.loads(Path("results/frozen_v12_r3/identity.json").read_bytes())
    for path, expected in identity["files"].items():
        require(p["files"].get(path) == expected, "runtime source fingerprint", path)
    require(p["total_fingerprint"] == FINGERPRINT, "runtime total fingerprint")
    return p


def encode(obj):
    return json.dumps(json_safe(obj), separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def save(path, obj):
    with path.open("xb") as stream:
        stream.write(encode(obj)+b"\n")


def code_id():
    result = {"config": CONFIG_SHA, "method": FINGERPRINT,
              "runtime_config": sha(encode(RCALNSBv12.validate_config(load_config(CONF))))}
    require(sha(git("cat-file", "blob", "HEAD:" + CONF.as_posix())) == CONFIG_SHA, "config")
    index = Path("results/frozen_v12_r3/sources.json")
    identity = json.loads(Path("results/frozen_v12_r3/identity.json").read_bytes())
    require(identity["total_fingerprint"] == FINGERPRINT, "fingerprint")
    sources = json.loads(index.read_bytes())
    for path in (RUNNER, READER):
        result[path] = sha(git("cat-file", "blob", "HEAD:" + path))
    for path, digest in sources.items():
        require(sha(git("cat-file", "blob", "HEAD:" + path)) == digest, "source", path)
    return result


def dev_index():
    rows = {}
    for p, digest in [(G_INDEX, "e2f6cdab57cbd545d687e938ab7faa33d7cb8e0ff00312a5371b450292ffbd19"),
                      (L_INDEX, "f8550ba40aa7fe84ed14a789fb556882a482e3a675384864774eba61c3467e65")]:
        require(file_hash(p) == digest, "development registry", p)
        with p.open(encoding="utf8") as f:
            for r in csv.DictReader(f):
                group = r["group"] if p == G_INDEX else r["source"]+"_large"
                rows[r["iid"]] = (r["path"], r["sha"], group)
    return rows


def file_info(path, group, raw):
    d = json.loads(raw)
    m = d["meta"]
    wf = dict(tasks=d["tasks"], edges=sorted(d["edges"]), data=d["data"])
    return dict(iid=d["iid"], group=group, path=path, sha=sha(raw), n=len(d["tasks"]),
                workflow=m["workflow_type"], sla=m["sla_scenario"], load=m["load"],
                window=m.get("window"), seed=m["seed"], dag_seed=m.get("dag_seed"),
                rep=m.get("rep"), role=m.get("role"), source_file=m.get("file"),
                source_hash=m.get("sha256"), workflow_sha256=content_hash(wf),
                resource_sha256=content_hash(d["nodes"]),
                content_sha256=content_hash(dict(workflow=wf, nodes=d["nodes"])),
                snapshot=content_hash([m.get("window"), m.get("machine_ids", d["nodes"])]),
                machine_set=content_hash([m.get("window"), sorted(m.get("machine_ids", d["nodes"]))]),
                offsets=list(OFFSETS))


def validate_cases(rows, dev, regression=False):
    registry = dev_index() if dev else {}
    quotas = (5,5,5,0,0) if regression else ((5,5,5,1,1) if dev else (135,60,60,15,15))
    expected_sizes = {g:q for g,q in zip(GROUPS,quotas) if q}
    require(Counter(r["group"] for r in rows)==expected_sizes, "panel sizes")
    for key in ("iid","path","sha"):
        require(len({r[key] for r in rows})==len(rows), "duplicate", key)
    if not dev:
        from gcnalns.data.formal_pools import REGISTERED
        allowed = {(t,h) for t,ws in REGISTERED for h in ws}
        strata = Counter((r["group"],r["workflow"],r["sla"]) for r in rows)
        require(strata == {(g,w,s):n//15 for g,n in zip(GROUPS,quotas)
                           for w in FAMILIES for s in vc.SLAS}, "formal strata")
    for r in rows:
        iid, group, path = r["iid"], r["group"], r["path"]
        require(re.fullmatch(r"[A-Za-z0-9_.-]+",iid) and Path(path).stem == iid, "identity", iid)
        if dev:
            require(registry.get(iid)==(path,r["sha"],group), "unregistered development input")
            require(r["role"]=="train" or group=="synthetic_large", "train inputs only")
        else:
            role = "formalv2large" if group.endswith("_large") else "formalv2"
            require(path==(FORMAL/"instances"/(iid+".json")).as_posix()
                    and iid.startswith(role+"_") and r["role"]==role
                    and (r["load"],r["window"]) in allowed, "formal input", iid)
        require(Path(path).resolve().relative_to(ROOT).as_posix()==path, "path alias")
        require(r==file_info(path,group,Path(path).read_bytes()), "instance metadata",iid)


def locked(path):
    require(Path.cwd()==ROOT and path in (DEV/"lock.json", REGRESSION/"lock.json", FORMAL/"lock.json"), "unknown lock")
    regression = path.parent == REGRESSION
    dev = path.parent in (DEV, REGRESSION)
    commit = git("log","-1","--format=%H","--",path.as_posix()).decode().strip()
    require(len(commit)==40, "lock must be committed")
    subject = git("log","-1","--format=%s",commit).decode()
    if path.parent == REGRESSION:
        require(subject.startswith("Formal regression v1.2: lock"), "wrong lock commit")
    elif dev:
        require(subject.startswith("Formal dry dev: lock"), "wrong lock commit")
    else:
        require(subject.startswith("Lock formal panel:"), "wrong lock commit")
    raw = path.read_bytes()
    require(raw.replace(b"\r\n",b"\n")==git("show",commit+":"+path.as_posix()).replace(b"\r\n",b"\n"),
            "lock bytes changed")
    obj = json.loads(raw)
    expected_kind = "regression" if path.parent == REGRESSION else ("development" if dev else "formal")
    require(obj["kind"]==expected_kind and obj["schema"]==1
            and obj["identity"]==code_id() and content_hash(obj["cases"])==obj["cases_sha256"],
            "unlocked inputs")
    cal = vc.CAL
    require(file_hash(cal)==vc.INPUTS[cal], "calibration hash")
    machine = json.loads(cal.read_bytes())
    require(machine["workers"]==WORKERS and machine["machine"]==
            content_hash([socket.gethostname(),vb.physical_cores()]), "uncalibrated host")
    validate_cases(obj["cases"],dev,regression)
    return obj["cases"], dict(lock=sha(raw),commit=commit,kind=obj["kind"],identity=obj["identity"])


def dispatch(cases):
    jobs = []
    for r in sorted(cases,key=lambda x:x["iid"]):
        for base in SEARCH+CONSTRUCT:
            if r["group"].endswith("_large") and base in ra_repair.EVOLUTIONARY:
                continue
            for offset in OFFSETS if base in SEARCH else (None,):
                jobs.append(dict(case=r,base=base,offset=offset))
    random.Random(2026).shuffle(jobs)
    return jobs


def labels(job):
    base=job["base"]
    if base in (vc.RC,vc.EXACT):
        return [base]
    if job["case"]["group"].endswith("_large"):
        return [base+"+RA"]
    return [base,base+"+RA",base+"+RA+R1"]

class Calls:
    """Observe only the verifier boundary. Preserve call order, including overruns."""
    def __init__(self):
        self.log = []

    def wrap(self, verify):
        def measured(*args, **kwargs):
            start = time.process_time()
            result = verify(*args, **kwargs)
            cpu = time.process_time() - start
            early = bool(getattr(result, "feasibility_only", False))
            self.log.append((cpu, early, None if early else result.n_faults))
            return result
        return measured

    def attach(self, row, start=0):
        n = row["full_verifications"] + row["early_rejections"]
        part = self.log[start:start+n]
        require(len(part)==n and sum(x[1] for x in part)==row["early_rejections"], "verify log")
        row.update(full_cpu=sum(t for t,e,_ in part if not e),
                   full_scenarios=sum(k for _,e,k in part if not e),
                   early_cpu=sum(t for t,e,_ in part if e))


def curve(rows, events, source):
    best = []
    for e in events:
        if e.get("feasible", True) and (not best or e["cost"] < best[-1]["cost"]):
            best.append(e)
    for row in rows:
        prefix = [e for e in best if e["cpu"] <= row["budget"]]
        row.update(improvements=prefix, event_source=source,
                   first_cpu=prefix[0]["cpu"] if prefix else None,
                   first_confirmed_cpu=prefix[0].get("confirmed_cpu", prefix[0]["cpu"])
                   if prefix else None)


class Finals:
    """Observe the existing cache-free exact assessment; never rescore a search state."""
    def __init__(self):
        self.deployments = {}
        self.parts = []
        self.calls = Calls()
        self.diagnostics = Calls()

    def __call__(self, inst, sol, cfg):
        original = bp.compute_cost
        seen = []
        def observe(*args, **kwargs):
            cost = original(*args, **kwargs)
            seen.append(cost)
            return cost
        verified = []
        timer = Calls()
        measured = timer.wrap(bp.verify)
        def capture(*args, **kwargs):
            result = measured(*args, **kwargs)
            verified.append(result)
            return result
        with patch.object(bp, "compute_cost", observe), patch.object(bp, "verify", capture):
            result = bp.exact(inst,sol,cfg)
        bd, = seen
        primary = backup = 0.
        for t, nodes in sol.placement.items():
            for pos, k in enumerate(nodes):
                value = inst.continuum.nodes[k].cost_coef * exec_time(inst,t,k)
                if pos:
                    backup += value
                else:
                    primary += value
        key = result["solution"]
        deployment = {k:getattr(sol,k) for k in ("placement","mode","order")}
        # Keep insertion order even if equal canonical hashes are returned twice.
        if key in self.deployments and encode(self.deployments[key]) != encode(deployment):
            key += "-" + sha(encode(deployment))
        self.deployments[key] = deployment
        v, = verified
        worst = min(v.per_fault, key=lambda label: (-v.per_fault[label], label))
        active = sum(sol.is_active(i) for i in inst.workflow.tasks)
        stats = {k:dict(count=len(values), maximum=max(values,default=None))
                 for k,values in v.by_kind.items()}
        details = dict(deployment_id=key, deadline=inst.deadline, r_eff=v.r_eff, margin=v.margin,
                       worst_key=worst, worst_kind=worst.split("(")[0], scenario_stats=stats,
                       active=active, passive=inst.workflow.num_tasks-active,
                       replicas=sum(map(len, sol.placement.values())),
                       final_verify_cpu=timer.log[0][0], final_scenarios=v.n_faults)
        # Same hash can have different dictionary iteration order. Attach
        # breakdowns by assessment sequence, not by the canonical hash.
        breakdown = dict(primary=primary,backup=backup,comm=bd.comm,
                         reserve=bd.reserve,recovery=bd.recovery, **details)
        self.parts.append((result, breakdown))
        return dict(result, **breakdown)

    def attach(self, batch):
        records = list(self.parts)
        self.parts.clear()
        for row in batch:
            if row["solution"] is not None:
                assessed, parts = records.pop(0)
                require(all(row[k]==v for k,v in assessed.items()), "independent assessment order")
                row.update(parts)
        require(not records,"missing assessment")


class R1Trace:
    """One process-local observer. Never invoke a clock checkpoint or a verifier."""
    def __init__(self):
        self.spans = []
        self.post = alns.ALNS._postprocess
        self.prune = alns.prune_replicas

    def observe(self, solver, inst, sol):
        start = solver.clock.start
        span = dict(seed=solver.seed, start=time.process_time()-start, trials=[])
        self.spans.append(span)
        try:
            return self.post(solver,inst,sol)
        finally:
            span["end"] = time.process_time()-start
            stats = solver.r1_stats
            span.update(calls=stats.attempts,removed=stats.deleted)
            require(len(span["trials"])==stats.attempts and
                    sum(t[1] for t in span["trials"])==stats.deleted,"R1 accounting")

    def trials(self, solver, inst, factory, sol, cost, stats):
        # Only calls inside prune_replicas are trial deletions. Its caller's
        # initial price lookup is part of R1 CPU but never a deletion attempt.
        evaluate = solver._full_eval
        events = self.spans[-1]["trials"]
        previous = 0
        def settle():
            nonlocal previous
            if events and len(events[-1])==1:
                # At the next call boundary the frozen code has committed its
                # decision. Attribute that delta to the previous return time.
                events[-1].append(stats.deleted-previous)
                previous = stats.deleted
        def observed(*args,**kwargs):
            settle()
            value = evaluate(*args,**kwargs)
            # A Cutoff exception returns no value to the pruning loop.
            events.append([time.process_time()-solver.clock.start])
            return value
        with patch.object(solver,"_full_eval",observed):
            try:
                return self.prune(solver,inst,factory,sol,cost,stats)
            finally:
                settle()

    def attach(self,row):
        limit = row["budget"]
        deleted = [d for s in self.spans for t,d in s["trials"] if t<=limit]
        cpu = sum(max(0.,min(limit,s["end"])-s["start"]) for s in self.spans)
        row.update(r1_calls=len(deleted),r1_removed=sum(deleted),r1_cpu=float(cpu))


def rc(inst, cfg, offset, finals):
    if cfg.get("v12") is not None:
        return rc_v12(inst, cfg, offset, finals)
    original = finals.calls.wrap(alns.verify)
    flags = []
    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        flags.append(bool(getattr(result, "feasibility_only", False)))
        return result
    trace = R1Trace()
    def observe_post(solver,inst,sol):
        return trace.observe(solver,inst,sol)
    with (patch.object(alns, "verify", observed), patch.object(vb, "exact", finals),
          patch.object(alns.ALNS,"_postprocess",observe_post),
          patch.object(alns,"prune_replicas",trace.trials)):
        rows, hist = vc.rc_rows(inst,cfg,offset)
    hist["r1_spans"] = trace.spans
    finals.attach(rows)
    require(len(flags)==sum(r["misses"] for r in hist["rounds"]), "RC misses")
    events = []
    for r in hist["rounds"]:
        for e in r["events"]:
            if not events or e["cost"] < events[-1]["cost"]:
                events.append(dict(e,round=r["k"]))
    # Lossless 0.1 s grid as changes of the index of the best event.
    grid, idx = [], -1
    for tick in range(1,20*inst.workflow.num_tasks+1):
        while idx+1 < len(events) and events[idx+1]["cpu"]<=tick/10:
            idx += 1
        if not grid or grid[-1][1]!=idx:
            grid.append([tick,idx])
    hist.update(ticks=20*inst.workflow.num_tasks,step=0.1,changes=grid,incumbents=events,
                all_full=len(flags)-sum(flags),all_early=sum(flags))
    for row in rows:
        misses = row["full_verifications"]
        early = sum(flags[:misses])
        best = next((e for e in reversed(events) if e["cpu"]<=row["budget"]),None)
        require((best["cost"] if best else None)==row["cost"], "RC incumbent")
        row.update(method=vc.RC,early_rejections=early,full_verifications=misses-early)
        finals.calls.attach(row)
        trace.attach(row)
    curve(rows,events,"verified_incumbent")
    return rows,hist


def rc_v12(inst, cfg, offset, finals):
    """Run the frozen v1.2 scheduler and expose the same panel row contract."""
    seed = 0 if offset is None else offset
    solver = RCALNSBv12(cfg, seed=seed, variant=cfg.get("v12.variant", "b"))
    regression_clock = None
    if REGRESSION_MODE:
        class RegressionClock:
            def __init__(self, n):
                self.limits = [1.0e30] * 3
                self.times = {}
                self.start = time.process_time()
                self.wall = time.perf_counter()

            def read(self, *, stop=True):
                return time.process_time() - self.start, time.perf_counter() - self.wall

            def finish(self):
                end = self.read(stop=False)
                for limit in self.limits:
                    self.times.setdefault(limit, end)
                return end
        regression_clock = RegressionClock
    t_cpu, t_wall = time.process_time(), time.perf_counter()
    if regression_clock is None:
        solver.schedule(inst)
    else:
        with patch.object(__import__("gcnalns.algorithms.rc_alns_b_v12", fromlist=["Clock"]),
                          "Clock", regression_clock):
            solver.schedule(inst, max_rounds=4)
    total_cpu, total_wall = time.process_time()-t_cpu, time.perf_counter()-t_wall
    rounds = [dict(k=r.k, seed=r.seed, mode=r.mode, start=r.start, end=r.end,
                   iterations=r.iterations, hits=r.hits, misses=r.misses,
                   completed=r.final is not None, feasible=bool(r.events),
                   best_verified_cost=r.best_verified_cost,
                   over_backup_excluded=r.over_backup_excluded,
                   r1_calls=r.r1_calls, r1_removed=r.r1_removed,
                   events=[dict(cpu=e[0], wall=e[1], cost=e[2], step=e[4],
                                solution=content_hash({k:getattr(e[3], k) for k in ("placement", "mode", "order")}))
                           for e in r.events]) for r in solver.rounds]
    rows = []
    for c, limit in zip(RATES, solver.clock.limits):
        k, event = best_at_v12(solver.rounds, limit)
        cpu, wall = solver.clock.times[limit]
        if event is None:
            result = vb.evaluate(inst, cfg, None)
        else:
            result = finals(inst, event[3], cfg)
        selected = next((r for r in solver.rounds if r.k == k), None)
        budget = round(inst.workflow.num_tasks*c, 9) if REGRESSION_MODE else limit
        row = dict(method=vc.RC, c=c, budget=budget, cpu=cpu, wall=wall, best_round=k,
                   rounds=sum(r.start < limit for r in solver.rounds),
                   iterations=sum(r.iterations for r in solver.rounds if r.start < limit),
                   cache_hits=sum(r.hits for r in solver.rounds if r.start < limit),
                   full_verifications=sum(r.misses for r in solver.rounds if r.start < limit),
                   early_rejections=0,
                   r1_calls=sum(r.r1_calls for r in solver.rounds if r.start < limit),
                   r1_removed=sum(r.r1_removed for r in solver.rounds if r.start < limit), r1_cpu=0.0,
                   method_version="v1.2", round_modes=[r.mode for r in solver.rounds
                                                        if r.start < limit],
                   return_round=k, return_mode=selected.mode if selected else None,
                   over_backup_excluded=sum(r.over_backup_excluded for r in solver.rounds
                                            if r.start < limit),
                   **result)
        rows.append(row)
    hist = dict(rounds=rounds, method_version="v1.2",
                round_modes=[r.mode for r in solver.rounds],
                return_round=solver.best_round,
                return_mode=(next((r.mode for r in solver.rounds if r.k == solver.best_round), None)),
                over_backup_excluded=sum(r.over_backup_excluded for r in solver.rounds),
                total_cpu=total_cpu, total_wall=total_wall)
    events = []
    for r in solver.rounds:
        for e in r.events:
            if not events or e[2] < events[-1]["cost"]:
                events.append(dict(cpu=e[0], wall=e[1], cost=e[2], step=e[4], round=r.k,
                                   solution=content_hash({k:getattr(e[3], k)
                                                          for k in ("placement", "mode", "order")})))
    curve(rows, events, "verified_incumbent")
    return rows, hist


def exact_moma(inst,cfg,offset,finals):
    picks, events = [], []
    # The selector uses cost without recovery. Observe the exact total separately,
    # including cache hits and evaluated individuals outside a completed generation.
    verify_deployment = alns.ALNS._verify_deployment
    last = []
    def capture(*args, **kwargs):
        result = verify_deployment(*args, **kwargs)
        last[:] = [result.recovery_cost]
        return result
    class Observed(vc.CountedExact):
        def _eval(self, ind):
            value = super()._eval(ind)
            if value[1]:
                total = value[3] + cfg["cost"]["recovery_cost_weight"] * last[0]
                if not events or total < events[-1]["cost"]:
                    events.append(dict(cpu=self.counts[-1][0],evaluation=len(self.counts),cost=total))
            return value

        def _pick_incumbent(self,*args,**kwargs):
            answer = super()._pick_incumbent(*args,**kwargs)
            picks.append((time.process_time()-self.clock.start, len(self.counts),
                          self.initializing,*answer[1:]))
            return answer
    with (patch.object(probe,"CountedExact",Observed), patch.object(probe,"exact",finals),
          patch.object(alns.ALNS,"_verify_deployment",capture),
          patch.object(alns,"verify",finals.calls.wrap(alns.verify))):
        rows,hist = probe.moma(inst,cfg,offset)
    finals.attach(rows)
    curve(rows,events,"verified_individual")
    hist["picks_cpu_eval_initial_objective_feasible_bestgen"] = picks
    for row in rows:
        row.update(method=vc.EXACT,early_rejections=0)
        finals.calls.attach(row)
        require(0<=row["initial_evals"]<=50 and row["initial_complete"]==(row["generation"]>=0),
                "population")
        if not row["initial_evals"]:
            require(row["solution"] is None and not row["feasible"], "empty prefix")
    return rows,hist


def baseline(job,inst,cfg,finals):
    base,offset = job["base"],job["offset"]
    curves,rows = [],[]
    if job["case"]["group"].endswith("_large"):
        label = base+"+RA"
        # Extend the factory allowlist only while constructing this wrapper.
        with patch.object(ra_repair,"CONSTRUCTIVE",CONSTRUCT):
            solver = get_scheduler(label)(cfg)
        t,w = time.process_time(),time.perf_counter()
        with patch.object(ra_repair,"verify",finals.calls.wrap(ra_repair.verify)):
            sol = solver.schedule(inst)
        cpu,wall = time.process_time()-t,time.perf_counter()-w
        repair = solver.repair
        post = finals(inst,sol,cfg)
        require((repair.feasible,repair.cost,repair.r_max,repair.c_base)==
                (post["feasible"],post["cost"],post["r_max"],post["c_base"]), "large repair")
        row = dict(method=label,iterations=0,budget=None,cpu=cpu,wall=wall,cache_hits=0,
                   ra_reason=repair.reason,ra_accepted=repair.accepted,ra_calls=repair.verify_calls,
                   ra_cpu=repair.cpu_seconds,ra_wall=repair.wall_seconds,completed=True,
                   full_verifications=repair.verify_calls,early_rejections=0,**post)
        finals.attach([row])
        finals.calls.attach(row)
        return [dict(row,c=c,shared_from_c=RATES[0] if c!=RATES[0] else None)
                for c in RATES], dict(repair=repair.changes)

    if offset is None:
        solver = get_scheduler(base)(cfg)
        t,w = time.process_time(),time.perf_counter()
        sol = solver.schedule(inst)
        pairs = [(sol,dict(c=RATES[0],budget=None,search_cpu=time.process_time()-t,
                           search_wall=time.perf_counter()-w,search_overrun=0.,completed=True))]
    else:
        solver = get_scheduler(base)(cfg,seed=offset)
        # v2.search already fully verifies changed generation winners after search.
        # Preserve both their discovery time and actual confirmation time.
        times = []
        def diagnostic(*args):
            with patch.object(bp,"verify",finals.diagnostics.wrap(bp.verify)):
                result = bp.exact(*args)
            times.append(time.process_time() - origin[0])
            return result
        origin = []
        def observe_clock(*args):
            clock = bp.Clock(*args)
            origin.append(clock.start)
            return clock
        def searched():
            with patch.object(v2,"Clock",observe_clock), patch.object(v2,"exact",diagnostic):
                yield from v2.search(inst,solver,curves)
        pairs = searched()

    finished = None
    for sol,timing in pairs:
        if finished is None:
            trials = []
            start = len(finals.calls.log)
            original = finals.calls.wrap(ra_repair.verify)
            def measured(*args,**kwargs):
                result = original(*args,**kwargs)
                trials.append(bool(getattr(result,"feasibility_only",False)))
                return result
            with patch.object(v2, "exact", finals), patch.object(ra_repair,"verify",measured):
                batch = v2.variants(inst,cfg,sol,base,timing,
                                    None if offset is None else offset-200,offset)
            finals.attach(batch)
            require(len(trials)==batch[1]["ra_calls"]+batch[2]["r1_calls"],"repair calls")
            for j,r in enumerate(batch):
                early = sum(trials) if j==2 else 0
                r.update(iterations=max(0,r.get("generation",0)),cache_hits=0,
                         full_verifications=r.get("ra_calls",0)+r.get("r1_calls",0)-early,
                         early_rejections=early)
                finals.calls.attach(r,start)
            if (timing["completed"] and not batch[1]["extra_granted"] and
                    batch[1]["ra_reason"]!="budget" and batch[1]["ra_overrun"]==0):
                finished = batch
        else:
            batch = [dict(row, **timing, shared_from_c=finished[0]["c"]) for row in finished]
            for r in batch[1:]:
                r["ra_limit"]=timing["budget"]-timing["search_cpu"]
        rows.extend(batch)
    if offset is None:
        rows = [dict(r,c=c,shared_from_c=RATES[0] if c!=RATES[0] else None) for c in RATES for r in rows]
    else:
        for event,t in zip(curves,times,strict=True):
            event["confirmed_cpu"] = t
        curve(rows,curves,"generation_winner_verified_after_search")
    return rows, dict(events=curves)


def decorate(job,rows,failed=False):
    case, offset = job["case"],job["offset"]
    expected = Counter((m,c) for m in labels(job) for c in RATES)
    require(Counter((x["method"],x["c"]) for x in rows)==expected,"method/cutoff coverage")
    out = []
    for x in rows:
        record = {k:x.get(k) for k in COLUMNS}
        record.update(iid=case["iid"],group=case["group"],n=case["n"],sha=case["sha"],
                      workflow=case["workflow"],sla=case["sla"],offset=offset,
                      rep=None if offset is None else offset-200,failed=failed,
                      paired_offsets=list(OFFSETS) if offset is None else [offset],
                      method_version=x.get("method_version", "v1.2" if x.get("method") == vc.RC else None),
                      round_modes=x.get("round_modes"), return_round=x.get("return_round"),
                      return_mode=x.get("return_mode"),
                      over_backup_excluded=x.get("over_backup_excluded", 0))
        if not failed:
            for key in ("feasible","cpu","wall","iterations","full_verifications",
                        "early_rejections","cache_hits","final_cpu","final_wall"):
                require(x.get(key) is not None,"missing field",key)
            if offset is not None:
                require(record["budget"]==round(case["n"]*record["c"],9),"deadline")
                if record["search_cpu"] is None:
                    record.update(search_cpu=x["cpu"],search_wall=x["wall"],
                                  search_overrun=max(0.,x["cpu"]-x["budget"]))
            if x["solution"] is None:
                require(not x["feasible"] and x["cost"] is None,"empty return")
            else:
                require(all(record[k] is not None for k in (*PARTS,"cost","r_max","c_base")),"final")
        out.append(record)
    return out


def failure_rows(job):
    return decorate(job,[dict(method=m,c=c,budget=round(c*job["case"]["n"],9)
                              if job["offset"] is not None else None,feasible=False)
                         for m in labels(job) for c in RATES], True)


def trajectory(job):
    pair_factors.cache_clear()
    case = job["case"]
    require(all(os.environ[x]=="1" for x in THREADS),"threads")
    require(sha(git("cat-file", "blob", "HEAD:" + CONF.as_posix()))==CONFIG_SHA,"configuration drift")
    cfg = load_config(CONF)
    raw = Path(case["path"]).read_bytes()
    require(sha(raw)==case["sha"],"input drift")
    inst = instance_from_dict(json.loads(raw))
    compute_structural(inst.workflow,inst.continuum,cfg,get_factory(inst,cfg))
    finals = Finals()
    start = time.process_time()
    if job["base"]==vc.RC:
        rows,hist = rc(inst,cfg,job["offset"],finals)
    elif job["base"]==vc.EXACT:
        rows,hist = exact_moma(inst,cfg,job["offset"],finals)
    else:
        rows,hist = baseline(job,inst,cfg,finals)
    hist.update(verify_cpu_early_scenarios=finals.calls.log,
                diagnostic_cpu_early_scenarios=finals.diagnostics.log)
    return dict(method_cpu=time.process_time()-start,rows=decorate(job,rows),history=hist,
                deployments=finals.deployments)

def child(job, attempt, path, run_provenance=None):
    global REGRESSION_MODE
    REGRESSION_MODE = bool(job.get("regression", False))
    start,wall = time.process_time(),time.perf_counter()
    try:
        obj = dict(ok=True,**trajectory(job))
    except Exception:
        obj = dict(ok=False,error=traceback.format_exc())
    forbidden = tuple(name for name in ("torch", "torch_geometric", "gcnalns.gcn")
                      if any(m == name or m.startswith(name + ".") for m in sys.modules))
    obj["torch_modules_absent"] = not forbidden
    obj["torch_modules_present"] = list(forbidden)
    obj["provenance"] = run_provenance or provenance()
    try:
        assert not forbidden, forbidden
    except AssertionError:
        obj["ok"] = False
        obj["error"] = "worker imported forbidden modules: " + repr(forbidden)
    obj.update(job=job,attempt=attempt,pid=os.getpid(),job_cpu=time.process_time()-start,
               job_wall=time.perf_counter()-wall,process_cpu=time.process_time())
    with gzip.open(path,"xb",compresslevel=3) as stream:
        stream.write(encode(obj))


def read_attempt(path,job,attempt,exitcode):
    try:
        with gzip.open(path,"rb") as stream:
            obj=json.load(stream)
        require(obj["job"]==job and obj["attempt"]==attempt and exitcode==0,"worker exit",exitcode)
        return obj
    except Exception:
        return dict(job=job,attempt=attempt,ok=False,error=traceback.format_exc())


def execute(jobs,out,identity):
    prov = require_provenance(formal=identity["kind"] in ("formal", "regression"))
    out.mkdir(parents=True, exist_ok=False)
    logs=out/"attempts"
    logs.mkdir()
    save(out/"dispatch.json",dict(provenance=prov,identity=identity,workers=WORKERS,seed=2026,
                                  threads=THREADS,python=sys.version,jobs=jobs))
    pending=deque((i,1) for i in range(len(jobs)))
    context=mp.get_context("spawn")
    start=time.perf_counter()
    active={}
    done,crashes,failed,count=0,0,0,0
    total=process_cpu=0.
    t=time.process_time()
    with (out/"journal.jsonl").open("xb") as log, (out/"rows.jsonl").open("xb") as table:
        while active or pending:
            while pending and len(active)<WORKERS:
                i,attempt=pending.popleft()
                path=logs/f"{i:05d}-{attempt}.json.gz"
                proc=context.Process(target=child,args=(jobs[i],attempt,path,prov))
                proc.start()
                active[proc.sentinel]=(proc,i,attempt,path)
            for key in wait(list(active)):
                proc,i,attempt,path=active.pop(key)
                proc.join()
                job=jobs[i]
                obj=read_attempt(path,job,attempt,proc.exitcode)
                log.write(encode(dict(provenance=prov,index=i,attempt=attempt,exitcode=proc.exitcode,
                                      sha=file_hash(path) if path.exists() else None,
                                      ok=obj["ok"],error=obj.get("error"),pid=proc.pid,
                                      job_cpu=obj.get("job_cpu"),job_wall=obj.get("job_wall")))+b"\n")
                log.flush()
                proc.close()
                total+=obj.get("job_cpu",0.)
                process_cpu+=obj.get("process_cpu",0.)
                if not obj["ok"]:
                    crashes+=1
                    print("crash",i,attempt,obj.get("error"),flush=True)
                    if attempt==1:
                        pending.appendleft((i,2))
                        continue
                    failed+=1
                    rows=failure_rows(job)
                else:
                    rows=obj["rows"]
                for row in rows:
                    table.write(encode(dict(provenance=prov,index=i,attempt=attempt,**row))+b"\n")
                table.flush()
                done+=1
                count+=len(rows)
                if done%25==0 or done==len(jobs):
                    print(done,len(jobs),count,crashes,round(time.perf_counter()-start),flush=True)
    summary=dict(jobs=done,crashes=crashes,failed=failed,rows=count,cpu=total,
                 process_cpu=process_cpu,parent_cpu=time.process_time()-t,
                 wall=time.perf_counter()-start,workers=WORKERS)
    save(out/"summary.json",summary)
    print(summary,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock",type=Path)
    parser.add_argument("--output",type=Path,default=None)
    args=parser.parse_args()
    cases,identity=locked(args.lock)
    require_provenance(formal=identity["kind"] in ("formal", "regression"))
    global REGRESSION_MODE
    REGRESSION_MODE = identity["kind"] == "regression"
    jobs = ([dict(case=r,base=vc.RC,offset=o,regression=True) for r in sorted(cases,key=lambda x:x["iid"])
             for o in OFFSETS] if REGRESSION_MODE else dispatch(cases))
    dev=identity["kind"]=="development"
    require(len(jobs)==(45 if REGRESSION_MODE else (345 if dev else 5805)),"trajectory count")
    out = args.output or (REGRESSION/"run" if REGRESSION_MODE
                          else (DEV/"run" if dev else Path("results/formal_execution")))
    execute(jobs,out,identity)


if __name__=="__main__":
    main()

