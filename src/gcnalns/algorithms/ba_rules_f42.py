"""Fixed F4.2 BA-HEFT rules and their three-way portfolio, on one CPU clock."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from ..core.model import Instance, Solution
from ..data.links import get_factory
from ..experiments.budget_panel import Clock, Cutoff
from .alns.pruning import R1Stats, prune_replicas
from .ba_heft import ba_heft
from .base import Scheduler
from .longest_first import _Trials
from .replica_groups import reduce_group

R1 = "BA-HEFT+R1"
CHEAP = "BA-HEFT-Cheap"
AFTER = "BA-HEFT+R1-Cheap"
BEST = "BA-HEFT-Best-of-Three"


class _TimedTrials(_Trials):
    """Only BA and R1 call _full_eval. The other branches use check directly."""

    def __init__(self, cfg, clock):
        super().__init__(cfg)
        self.clock = clock
        self.r1_best = None

    def check(self, instance, sol, factory):
        self.clock.read()
        checked = super().check(instance, sol, factory)
        if self.clock.read(stop=False)[0] > self.clock.limits[-1]:
            raise Cutoff
        return checked

    def _full_eval(self, instance, sol, factory):
        result, price = super()._full_eval(instance, sol, factory)
        # Match prune_replicas' strict acceptance. It clones each trial, so
        # this remains the latest eligible incumbent even if a later check times out.
        if result.feasible and (self.r1_best is None or price < self.r1_best[0]):
            self.r1_best = price, sol
        return result, price


class _BARule(Scheduler):
    def schedule(self, instance: Instance) -> Solution:
        cfg = self.cfg
        if (cfg.get("recovery.model") != "f4" or cfg.get("f4.revision") != "4.2"
                or cfg.get("alns.m_max") != 2):
            raise ValueError("BA-HEFT rules require F4.2 with m_max=2")
        self.clock = Clock(instance.workflow.num_tasks)
        self.r1_stats = R1Stats()
        trials = _TimedTrials(cfg, self.clock)
        factory = get_factory(instance, cfg)
        labels = (R1, CHEAP, AFTER) if self.name == BEST else (self.name,)
        branches = {}
        eligible = {}
        failed = Solution()
        timed_out = False

        def record(label, status, sol=None, price=None):
            nonlocal failed
            branches[label] = dict(status=status, feasible=price is not None, cost=price)
            if price is not None:
                eligible[label] = sol
            elif sol is not None:
                failed = sol

        def cheap(label, source):
            self.clock.read()
            trial = reduce_group(instance, source, cfg)
            _, result, price = trials.check(instance, trial, factory)
            record(label, "ok" if result.feasible else "infeasible", trial, price)

        try:
            self.clock.read()
            try:
                full = ba_heft(instance, cfg)
            except RuntimeError as exc:
                if not str(exc).startswith("no capacity for task "):
                    raise
                self.clock.read()
                for label in labels:
                    record(label, "no_capacity")
            else:
                if R1 in labels or AFTER in labels:
                    seed, _ = trials._full_eval(instance, full, factory)
                    if not seed.feasible:
                        if R1 in labels:
                            record(R1, "infeasible", full)
                        if AFTER in labels:
                            record(AFTER, "seed_infeasible")
                if CHEAP in labels:
                    # This rule does not require full to satisfy either SLA.
                    cheap(CHEAP, full)
                if trials.r1_best is not None:
                    self.clock.read()
                    seed_price, _ = trials.r1_best
                    pruned, cost = prune_replicas(
                        trials, instance, factory, full, seed_price, self.r1_stats)
                    if R1 in labels:
                        record(R1, "ok", pruned, cost)
                    if AFTER in labels:
                        cheap(AFTER, pruned)
        except Cutoff:
            timed_out = True
            if R1 in labels and R1 not in branches and trials.r1_best is not None:
                cost, incumbent = trials.r1_best
                record(R1, "partial", incumbent, cost)
            for label in labels:
                if label not in branches:
                    record(label, "timeout")

        # Tie order is independent of the order in which the branches finished.
        winner = min((k for k in labels if k in eligible),
                     key=lambda k: branches[k]["cost"], default=None)
        self.feasible = winner is not None
        self.cpu, self.runtime = self.clock.finish()
        out = eligible[winner] if self.feasible else failed
        if self.name != BEST:
            status = branches[self.name]["status"]
        elif timed_out:
            status = "partial" if self.feasible else "timeout"
        else:
            status = "ok" if self.feasible else "failed"
        out.meta["found_feasible"] = self.feasible
        out.meta["ba_rules"] = dict(
            method=self.name, winner=winner, status=status, timed_out=timed_out,
            cost=branches[winner]["cost"] if self.feasible else None,
            branches=branches, checks=trials.verification_misses,
            r1_attempts=self.r1_stats.attempts, r1_deleted=self.r1_stats.deleted,
            budget_cpu_s=self.clock.limits[-1], cpu_s=self.cpu)
        return out


class BAHeftR1(_BARule):
    name = R1


class BAHeftCheap(_BARule):
    name = CHEAP


class BAHeftR1Cheap(_BARule):
    name = AFTER


class BAHeftBestOfThree(_BARule):
    name = BEST


def summarize_ba_rules(solutions: Iterable[Solution]) -> dict:
    """Count every requested run. Keep standalones and portfolio branches separate."""
    counts = defaultdict(lambda: defaultdict(list))
    for sol in solutions:
        row = sol.meta["ba_rules"]
        runs = counts[row["method"]]
        runs["overall"].append(row)
        if row["method"] == BEST:
            for label, branch in row["branches"].items():
                runs[label].append(branch)

    def summarize(rows):
        total = len(rows)
        failures = sum(r["cost"] is None for r in rows)
        return dict(runs=total, failures=failures, failure_rate=failures / total,
                    timeouts=sum(r["status"] == "timeout" for r in rows),
                    partial=sum(r["status"] == "partial" for r in rows))

    return {method: {k: summarize(rows) for k, rows in runs.items()}
            for method, runs in counts.items()}
