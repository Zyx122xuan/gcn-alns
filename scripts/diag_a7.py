"""K3. From repository root with Python 3.12 -B. No budgeted reruns."""
import csv
import gzip
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(Path("src").resolve()))
from gcnalns.ablations import v11
from gcnalns.algorithms.alns import solver
from gcnalns.algorithms.rc_alns_b import _Start
from gcnalns.core.dag import compute_structural
from gcnalns.data.instance_builder import instance_from_dict
from gcnalns.data.links import get_factory, pair_factors
from gcnalns.experiments.budget_panel import exact

K = Path("results/k2_dev")
OUT = Path("results/k3_a7_diag_dev")
MAIN = {"small": "data/protocols/real_v1_gcn3/train",
        "real_medium": "results/real_v1/v5/supplement/real_medium/instances",
        "medium60": "results/real_v1/v5/medium60/instances"}
RC = "RC-ALNS-B"
RATES = [.1, .5, 2.]
SHA = {p: h for h, p in (line.split("  ", 1) for line in (K/"SHA256SUMS").read_text().splitlines())}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(d):
    return json.dumps(d, separators=(",", ":"), allow_nan=False).encode()


def checked(p):
    raw = p.read_bytes()
    assert digest(raw if p.suffix == ".gz" else raw.replace(b"\r\n", b"\n")) == SHA[p.as_posix()], p
    return raw


def logs():
    assert __debug__
    for p in SHA:
        if p.startswith("src/gcnalns/") or p in (str(v11.MAIN.as_posix()), v11.path("A7").as_posix()):
            checked(Path(p))
    assert v11.check("A7")[1] == {"alns.m_max": [2, 1]}
    cases = {r["iid"]: r for r in json.loads(checked(K/"lock.json"))["cases"] if r["group"] in MAIN}
    with open("results/v11_search_dev/panel.csv", encoding="utf-8-sig") as f:
        panel = {r["iid"]: r for r in csv.DictReader(f) if r["iid"] in cases}
    assert len(cases) == len({p["cluster"] for p in panel.values()}) == 15
    pairs = {}
    jobs = []
    for folder, method in (("run", RC), ("ablation", "A7")):
        root = K/folder
        for i, j in enumerate(json.loads(checked(root/"dispatch.json"))["jobs"]):
            iid, off = j["case"]["iid"], j["offset"]
            if j["base"] != method or iid not in cases:
                continue
            case = cases[iid]
            assert case == j["case"] and off in (200, 201, 202) and case["sha"] == panel[iid]["sha"]
            d = json.loads(gzip.decompress(checked(root/f"attempts/{i:05}-1.json.gz")))
            assert d["ok"] and d["job"] == j and [r["c"] for r in d["rows"]] == RATES
            h = d["history"]
            first = h["rounds"][0]
            assert first["completed"] and first["seed"] == off
            span = next((x for x in h["r1_spans"] if x["seed"] == off), {})
            jobs.append(dict(case=case, method=method, off=off, ref=first,
                             r1=[span.get("calls", 0), span.get("removed", 0)],
                             checks=[bool(a[1]) for a in h["verify_cpu_early_scenarios"][:first["misses"]]]))
            for r in d["rows"]:
                assert (r["method"], r["iid"], r["offset"], r["sha"]) == (method, iid, off, case["sha"])
                events = r["improvements"]
                assert bool(events) == r["feasible"] and not r["failed"]
                if events:
                    assert events[-1]["cost"].hex() == r["cost"].hex()
                    assert events[0]["cpu"] == r["first_confirmed_cpu"]
                dep = d["deployments"].get(r["deployment_id"])
                if dep:
                    assert sum(dep["mode"].values()) == r["active"]
                    assert method != "A7" or r["active"] == 0
                r["dep"] = dep
                r["cluster"] = panel[iid]["cluster"]
                pairs.setdefault((iid, off, r["c"]), []).append(r)
    assert len(pairs) == 135 and len(jobs) == 90 and all(len(x) == 2 for x in pairs.values())
    for j in jobs:
        j["discord"] = j["method"] == "A7" and any(
            a["feasible"] != b["feasible"] for a, b in
            (pairs[j["case"]["iid"], j["off"], c] for c in RATES))
    return pairs, jobs


if __name__ == "__main__" and sys.argv[1] == "logs":
    pairs, jobs = logs()
    print("K2", len(pairs), sum(j["ref"]["end"] for j in jobs))
    for c in RATES:
        x = [(r, a) for r, a in pairs.values() if r["c"] == c]
        print(c, sum(r["feasible"] for r,a in x), sum(a["feasible"] for r,a in x),
              sum(r["feasible"] and a["feasible"] for r,a in x))


class Unlimited:
    start = 0.
    limits = [float("inf")]

    def read(self, **kw):
        return 0., 0.


def active(sol):
    return None if sol is None else int(sum(sol.mode.values()))


def deployment(sol):
    return {k: getattr(sol, k) for k in ("placement", "mode", "order")}


class Trace:
    """Read locals only at the decisions of interest. One process per concurrent observer."""
    def __init__(self, s, detail):
        self.s = s
        self.detail = detail
        self.steps, self.seeds, self.calls, self.rejected = [], [], [], []
        self.weights = {}
        self.hooks = {}
        for fn, anchors in [(solver.ALNS._initial_solution, ["key = (0 if est_feas", "return best_sol"]),
                            (solver.ALNS._search, ["have_feasible = best_feasible", "dscore[d_name] +=",
                                                   "base_kick =", "out = best_feasible if"])]:
            lines, start = inspect.getsourcelines(fn)
            for anchor in anchors:
                line, = [i for i, t in enumerate(lines, start) if t.strip().startswith(anchor)]
                self.hooks[line] = anchor
        self.original = solver.verify

    def verify(self, inst, sol, *args, **kw):
        res = self.original(inst, sol, *args, **kw)
        early = bool(getattr(res, "feasibility_only", False))
        self.calls.append(early)
        if early and self.detail:
            self.rejected.append((len(self.calls), next(iter(kw["pool"]))[0], sol.clone()))
        return res

    def observe(self, code, line):
        label = self.hooks.get(line)
        if label is None:
            return sys.monitoring.DISABLE
        f = sys._getframe(1).f_locals
        if label.startswith("key"):
            self.seeds.append((f["sol"], dict(source=("Hybrid", "HEFT")[len(self.seeds)],
                               active=active(f["sol"]), estimated=bool(f["est_feas"]),
                               quick_cost=float(f["cost"]), violation=float(f["viol"]))))
        elif label.startswith("return"):
            self.init, self.info = next(x for x in self.seeds if x[0] is f["best_sol"])
            self.init = self.init.clone()
        elif label.startswith("dscore"):
            self.steps.append(dict(step=f["it"]+1, destroy=f["d_name"], repair=f["r_name"],
                                   removed=len(f["removed"]), accept=bool(f["accept"]),
                                   objective=bool(f["cand_val"] < f["best_val"]-1e-9),
                                   exact=len(self.s.events) > self.n_events,
                                   first=self.n_events == 0 and bool(self.s.events),
                                   after_move=active(f["cur"]), best=active(f["best"]),
                                   after_exact=active(f["best_feasible"]), kick=False))
        elif label.startswith("base_kick"):
            self.steps[-1]["kick"] = True
        else:
            if self.steps:
                self.steps[-1].update(current=active(f["cur"]), incumbent=active(f["best_feasible"]))
            self.n_events = len(self.s.events)
            if len(self.steps) % self.s.seg == 0:
                self.weights[len(self.steps)] = {**f["dw"], **f["rw"]}

    @contextmanager
    def monitor(self):
        m = sys.monitoring
        m.use_tool_id(4, "K3")
        codes = [fn.__code__ for fn in (solver.ALNS._initial_solution, solver.ALNS._search)]
        try:
            m.register_callback(4, m.events.LINE, self.observe)
            for code in codes:
                m.set_local_events(4, code, m.events.LINE)
            with patch.object(solver, "verify", self.verify):
                yield
        finally:
            for code in codes:
                m.set_local_events(4, code, 0)
            m.register_callback(4, m.events.LINE, None)
            m.free_tool_id(4)


def fixed(j, on):
    start = time.process_time()
    case, off, method = j["case"], j["off"], j["method"]
    p = Path(case["path"])
    assert case["role"] == "train" and p.parent == Path(MAIN[case["group"]])
    assert p.name == case["iid"]+".json" and off in case["offsets"]
    raw = p.read_bytes()
    assert digest(raw) == case["sha"]
    pair_factors.cache_clear()
    inst = instance_from_dict(json.loads(raw))
    cfg = v11.load_config(v11.MAIN) if method == RC else v11.check("A7")[0]
    fac = get_factory(inst, cfg)
    compute_structural(inst.workflow, inst.continuum, cfg, fac)
    s = (_Start if method == RC else v11.Start)(cfg, off)
    s.clock, s.events, s.shared = Unlimited(), [], None
    if on:
        t = Trace(s, j["discord"])
    with t.monitor() if on else nullcontext():
        sol = s.schedule(inst)
    ref = j["ref"]
    seq = [(e[4], float(e[2]).hex()) for e in s.events]
    r1 = [s.r1_stats.attempts, s.r1_stats.deleted]
    assert seq == [(x["step"], x["cost"].hex()) for x in ref["events"]], (p, off, method, "events")
    assert r1 == j["r1"] and len(s.iterations) == ref["iterations"]
    assert (s.verification_hits, s.verification_misses) == (ref["hits"], ref["misses"])
    final = exact(inst, sol, cfg)
    signature = encode(dict(deployment=deployment(sol), price=float(final["cost"]).hex(),
                            feasible=final["feasible"], events=[(*q, deployment(e[3]))
                            for q, e in zip(seq, s.events)], r1=r1))
    out = dict(iid=case["iid"], method=method, offset=off, signature=digest(signature),
               cpu=time.process_time()-start)
    if not on:
        return signature, out
    assert t.calls == j["checks"] and len(t.steps) == len(s.iterations)
    assert all(x["step"] == i and "current" in x for i, x in enumerate(t.steps, 1))
    if method == "A7":
        assert not any(x["current"] or x["incumbent"] or x["after_move"] for x in t.steps)
    assess = exact(inst, t.init, cfg)
    t.info.update(feasible=assess["feasible"], cost=assess["cost"], solution=assess["solution"],
                  ordered=digest(encode(deployment(t.init))))
    events = [dict(step=e[4], cost=e[2], active=active(e[3]), r1=i >= t.n_events)
              for i, e in enumerate(s.events)]
    rejected = []
    for idx, kind, candidate in t.rejected:
        full = t.original(inst, candidate, fac, cfg)
        assert full.r_max > full.r_eff + 1e-9
        rejected.append([idx, kind, full.r_max-full.r_eff])
    out.update(init=t.info, candidates=[x[1] for x in t.seeds], events=events, steps=t.steps,
               weights=t.weights, r1=r1, rejected=rejected, active=active(sol),
               cost=final["cost"], feasible=final["feasible"], solution=final["solution"],
               checks=len(t.calls), early=sum(t.calls), total_cpu=time.process_time()-start)
    return signature, out


def run_one(j, control):
    if control:
        before, base = fixed(j, False)
    sig, out = fixed(j, True)
    if control:
        assert sig == before, ("observer mismatch", out["iid"], out["method"])
        out["control"] = base
    return out


def supplement():
    _, jobs = logs()
    folder = OUT/"fixed"
    folder.mkdir(parents=True, exist_ok=False)
    for control in [True, False]:
        subset = [j for j in jobs if (j["off"] == 200 and j["case"]["workflow"] == "Montage") == control]
        assert len(subset) == (6 if control else 84)
        with ProcessPoolExecutor(max_workers=min(15, len(subset))) as ex:
            pending = [ex.submit(run_one, j, control) for j in subset]
            try:
                for f in as_completed(pending):
                    out = f.result()
                    path = folder/"{iid}_{offset}_{method}.json.gz".format(**out)
                    with path.open("xb") as stream:
                        stream.write(gzip.compress(encode(out), mtime=0))
            except BaseException:
                for f in pending:
                    f.cancel()
                raise
        print("Control" if control else "Remaining", len(subset), "OK", flush=True)


if __name__ == "__main__" and sys.argv[1] == "supplement":
    supplement()
