"""Serial CPU-budget comparison on the fixed 195 development instances only.

Run with one BLAS thread: python -m gcnalns.experiments.run_budget_v2
The three cutoffs use prefixes of a single trajectory for each instance/seed.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from pathlib import Path

from ..algorithms.base import topo_node_order
from ..algorithms.ra_repair import CONSTRUCTIVE, EVOLUTIONARY, after_r1, ra_repair
from ..algorithms.registry import get_scheduler
from ..config import FROZEN_CONFIG_PATH, load_config
from ..reproductions.ra_moma_exact import RAMOMAExact
from ..utils.provenance import json_safe
from .budget_panel import Clock, Cutoff, OUT, RATES, check, exact, fresh, journal, panel
from .budget_rc import run_rc

EXTRA_RA_CPU = 1.0


class TimedExact(RAMOMAExact):
    """Observe the evaluated initialization prefix if a short budget cuts it off."""

    def _eval(self, ind):
        self.clock.read()
        ev = super()._eval(ind)
        cpu, _ = self.clock.read(stop=False)
        if self.initializing and cpu <= self.clock.limits[-1]:
            self.prefix = self._pick_incumbent([ind], [ev], 0, *self.prefix)
            if self.prefix[0] is not None:
                self.initial.append((cpu, -1, 0, self.prefix[0]))
        return ev


def search(inst, solver, event_log=None):
    """Observe only the original, fully selected generation incumbents."""
    events = []
    clock = Clock(inst.workflow.num_tasks)
    if isinstance(solver, TimedExact):
        solver.clock, solver.initializing = clock, True
        solver.initial, solver.prefix = [], (None, float("inf"), False, 0)

    def observe(gen, genes, best_gen):
        cpu, _ = clock.read(stop=False)
        if isinstance(solver, TimedExact):
            solver.initializing = False
        if cpu <= clock.limits[-1]:
            # Copy the original winning genes without scoring other individuals.
            if not events or events[-1][2] != best_gen:
                winner = tuple(x.copy() for x in genes)
            else:
                winner = events[-1][3]
            events.append((cpu, gen, best_gen, winner))
        if cpu >= clock.limits[-1]:
            raise Cutoff

    try:
        final = solver.schedule(inst, on_generation=observe)
    except Cutoff:
        final = None
    end, _ = clock.finish()
    if event_log is not None:
        # Reconstruct event costs outside the timed search. This never feeds
        # the exact gate back into the original estimated-fitness selectors.
        previous = None
        initial = solver.initial if isinstance(solver, TimedExact) else []
        for cpu, gen, best_gen, genes in initial + events:
            if genes is previous:
                continue
            previous = genes
            winner = (solver._decode(inst, *genes) if solver.name == "Standard-GA"
                      else solver._decode(*genes))
            winner.order = topo_node_order(inst, winner, solver.cfg)
            post = exact(inst, winner, solver.cfg)
            event_log.append(dict(cpu=cpu, generation=gen, best_generation=best_gen,
                                  cost=post["cost"], feasible=post["feasible"]))
    for c, limit in zip(RATES, clock.limits):
        cpu, wall = clock.times[limit]
        event = next((e for e in reversed(events) if e[0] <= limit), None)
        if event is None and isinstance(solver, TimedExact):
            # No partial offspring generation is ever used. For an unfinished
            # initial population, apply the unchanged selector to its verified
            # prefix for reporting only, without feeding it into the trajectory.
            event = next((e for e in reversed(solver.initial) if e[0] <= limit), None)
        check(event is not None, "initial population exceeds budget", solver.name, inst.iid, c)
        _, gen, best_gen, winner = event
        complete = final is not None and end <= limit
        if complete:
            sol = final
        else:
            sol = (solver._decode(inst, *winner) if solver.name == "Standard-GA"
                   else solver._decode(*winner))
            sol.order = topo_node_order(inst, sol, solver.cfg)
        yield sol, dict(c=c, budget=limit, search_cpu=cpu, search_wall=wall,
                        search_overrun=max(cpu-limit, 0.), completed=complete,
                        generation=gen, best_generation=best_gen)


def variants(inst, cfg, sol, method, timing, rep, offset):
    """Raw, RA and appendix R1 share exactly one baseline output."""
    cpu, wall = timing["search_cpu"], timing["search_wall"]
    limit = timing["budget"]
    extra = limit is not None and cpu >= limit
    allowance = None if limit is None else (EXTRA_RA_CPU if extra else limit-cpu)
    common = dict(timing, rep=rep, offset=offset)
    raw = exact(inst, sol, cfg)
    rows = [dict(common, method=method, cpu=cpu, wall=wall, **raw)]
    repair = ra_repair(inst, sol, cfg, allowance)
    post = exact(inst, repair.solution, cfg)
    check((repair.feasible, repair.cost, repair.r_max, repair.c_base) ==
          (post["feasible"], post["cost"], post["r_max"], post["c_base"]),
          "RA final", inst.iid, method, rep, limit)
    check(not raw["feasible"] or raw["solution"] == post["solution"], "changed feasible")
    check(all(after < before and span <= inst.deadline
              for _, before, after, span in repair.changes), "RA acceptance")
    cpu += repair.cpu_seconds
    wall += repair.wall_seconds
    common.update(ra_reason=repair.reason, ra_accepted=repair.accepted, ra_calls=repair.verify_calls,
                  ra_cpu=repair.cpu_seconds, ra_wall=repair.wall_seconds, ra_limit=allowance,
                  extra_ra_cpu=repair.cpu_seconds if extra else 0.,
                  extra_ra_wall=repair.wall_seconds if extra else 0., extra_granted=extra,
                  ra_overrun=max(0., repair.cpu_seconds-allowance) if allowance is not None else 0.)
    rows.append(dict(common, method=method+"+RA", cpu=cpu, wall=wall, **post))
    tc, tw = time.process_time(), time.perf_counter()
    pruned, cost, stats = after_r1(inst, repair, cfg)
    pc, pw = time.process_time()-tc, time.perf_counter()-tw
    appendix = exact(inst, pruned, cfg)
    check(appendix["cost"] == cost <= repair.cost and appendix["feasible"] == repair.feasible
          and post["extra"]-appendix["extra"] == stats.deleted, "R1 final", inst.iid, method, rep)
    rows.append(dict(common, method=method+"+RA+R1", cpu=cpu+pc, wall=wall+pw,
                     r1_cpu=pc, r1_wall=pw, r1_removed=stats.deleted, r1_calls=stats.attempts,
                     **appendix))
    return rows


def run_constructive(case, cfg):
    rows = []
    for method in CONSTRUCTIVE:
        inst = fresh(case)
        solver = get_scheduler(method)(cfg)
        start, wall = time.process_time(), time.perf_counter()
        sol = solver.schedule(inst)
        timing = dict(c=None, budget=None, search_cpu=time.process_time()-start,
                      search_wall=time.perf_counter()-wall, search_overrun=0., completed=True)
        rows.extend(variants(inst, cfg, sol, method, timing, None, None))
    return dict(rows=rows)


def run_search(case, cfg):
    rows, curves = [], []
    for method in EVOLUTIONARY:
        for rep, ref in sorted(case["reference"].items()):
            offset = int(ref["offset"])
            inst = fresh(case)
            solver = get_scheduler(method)(cfg, seed=offset)
            finished = None
            events = []
            curves.append(dict(method=method, rep=rep, events=events))
            for sol, timing in search(inst, solver, events):
                # If the original run AND the complete RA pass ended before the
                # smaller cutoff, later cutoffs have exactly the same endpoint.
                if finished is None:
                    batch = variants(inst, cfg, sol, method, timing, rep, offset)
                    if (timing["completed"] and not batch[1]["extra_granted"]
                            and batch[1]["ra_reason"] != "budget" and batch[1]["ra_overrun"] == 0):
                        finished = batch
                else:
                    batch = [dict(row, **timing, shared_from_c=finished[0]["c"]) for row in finished]
                    for row in batch[1:]:
                        row["ra_limit"] = timing["budget"] - timing["search_cpu"]
                rows.extend(batch)
    return dict(rows=rows, curves=curves)


def run_exact(case, cfg):
    rows, curves = [], []
    for rep, ref in sorted(case["reference"].items()):
        offset = int(ref["offset"])
        inst = fresh(case)
        solver = TimedExact(cfg, seed=offset)
        events = []
        curves.append(dict(method=solver.name, rep=rep, events=events))
        for sol, timing in search(inst, solver, events):
            post = exact(inst, sol, cfg)
            if timing["completed"]:
                check(post["feasible"] == sol.meta["found_feasible"], "exact incumbent", inst.iid)
            rows.append(dict(timing, rep=rep, offset=offset, method=solver.name,
                             cpu=timing["search_cpu"], wall=timing["search_wall"], **post))
        check(solver.verifier._verification_cache is None, "exact cache scope")
        rows[-1].update(cache_hits=solver.verifier.verification_hits,
                        cache_misses=solver.verifier.verification_misses)
    return dict(rows=rows, curves=curves)


def _exact_worker(case):
    # Each trajectory stays wholly within one worker, including its private
    # process CPU clock, random stream, verification cache and final check.
    data = {k: v for k, v in case.items() if k not in ("path", "reference")}
    data.update(run_exact(case, load_config(FROZEN_CONFIG_PATH)))
    return data


def finish_exact(out, workers):
    """Retain the closed serial prefix and append the remaining cases separately."""
    stop = out / "STOP.json"
    check(not stop.exists(), "stopped")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    cases = panel()
    prefix = out / "exact.jsonl"
    done = 0
    if prefix.exists():
        for i, line in enumerate(prefix.read_text(encoding="utf8").splitlines()):
            e = json.loads(line)
            check(e["iid"] == cases[i]["iid"] and e["sha"] == cases[i]["sha"]
                  and [(r["method"], r["rep"], r["c"]) for r in e["rows"]] ==
                  [("RA-MOMA-exact", rep, c) for rep in range(3) for c in RATES],
                  "incomplete serial prefix", i)
            done += 1
    todo = sorted(cases[done:], key=lambda e: -e["n"])
    check(todo and 1 < workers <= len(todo), "invalid batch size")
    start = time.perf_counter()
    print("serial", done, "remaining", len(todo), "workers", workers, flush=True)
    with (out/"exact_parallel.jsonl").open("x", encoding="utf8", newline="\n") as f:
        try:
            with mp.Pool(workers) as pool:
                for i, data in enumerate(pool.imap_unordered(_exact_worker, todo), done+1):
                    data["workers"] = workers
                    f.write(json.dumps(json_safe(data), allow_nan=False, separators=(",", ":"))+"\n")
                    f.flush()
                    print("exact", i, data["iid"], round(time.perf_counter()-start, 1), flush=True)
        except BaseException:
            with stop.open("x", encoding="utf8") as fh:
                json.dump(dict(stage="exact_parallel", error=traceback.format_exc()), fh)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = dict(rc=run_rc, constructive=run_constructive, search=run_search, exact=run_exact)
    parser.add_argument("--stage", choices=("all", *stages), default="all")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=1,
                        help="independent exact instances only, one process per trajectory")
    args = parser.parse_args()
    if args.workers != 1:
        if args.stage != "exact" or args.workers < 2:
            parser.error("multiple workers require --stage exact")
        args.out.mkdir(parents=True, exist_ok=True)
        finish_exact(args.out, args.workers)
        return
    for stage, fn in stages.items():
        if args.stage in ("all", stage):
            journal(stage, fn, args.out)


if __name__ == "__main__":
    main()
