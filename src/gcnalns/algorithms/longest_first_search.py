"""F4.2 primary-only search with a fixed longest-first protection policy."""
from __future__ import annotations

from itertools import count

import numpy as np

from ..core.model import Instance, Solution
from ..data.links import get_factory
from ..experiments.budget_panel import Clock, Cutoff
from .alns.insertion import Repairer
from .alns.operators import random_removal
from .alns.pruning import R1Stats
from .ba_heft import ba_heft
from .base import Scheduler
from .longest_first import _Trials, _protect
from .rc_alns_v3 import joint_repair


class _TimedTrials(_Trials):
    """Journal verified prefixes and R1 improvements before the next cutoff."""

    def __init__(self, run, primary):
        super().__init__(run.cfg)
        self.run = run
        self.primary = primary
        self.pruning = False

    def check(self, instance, sol, factory):
        run = self.run
        run.clock.read()
        sched, result, cost = super().check(instance, sol, factory)
        cpu, wall = run.clock.read(stop=False)
        limit = run.clock.limits[-1]
        if cpu <= limit:
            run.checks += 1
            if self.pruning:
                run.r1_checks += 1
            if result.feasible:
                if not self.pruning:
                    run.feasible_layouts += 1
                if not run.events or cost < run.events[-1][2]:
                    verified = sol.clone()
                    verified.meta["found_feasible"] = True
                    run.events.append((cpu, wall, cost, verified, run.layouts))
                    run.best_primary = self.primary
                    run.best_stage = ("r1" if self.pruning else
                                      "primary" if not any(sol.mode.values()) else "protected")
                # After the first feasible prefix the only checks are R1 trials.
                self.pruning = True
            elif not run.events:
                run.last_failure = sol
        if cpu >= limit:
            raise Cutoff
        return sched, result, cost


class LongestFirstSearch(Scheduler):
    """Search primary assignments. Never optimize which tasks get promoted."""

    name = "Longest-First-Search+R1"

    def _layouts(self, instance, factory):
        rng = np.random.default_rng(self.seed)
        current = None
        for cheap in (False, True):
            self.clock.read()
            try:
                current = ba_heft(instance, self.cfg, backup=False, cheap=cheap)
            except RuntimeError as error:
                if not str(error).startswith("no capacity for task "):
                    raise
                self.clock.read()
                continue
            yield current
        if current is None:
            return

        # The primary-only repair reserves the previous layout's capacity.
        # Every fourth proposal rebuilds all primary locations. No replica
        # from an earlier protection pass is carried over.
        repairer = Repairer(instance, factory, self.cfg, instance.recovery_window)
        for j in count(1):
            self.clock.read()
            parent = self.best_primary or current
            if j % 4 == 0:
                sol = Solution()
                removed = list(parent.placement)
            else:
                sol = parent.clone()
                removed = random_removal(instance, sol, self.cfg, rng)
            trial = joint_repair(instance, sol, removed, repairer, 1, rng, parent=parent)
            if trial is not None:
                current = trial
                yield current

    def schedule(self, instance: Instance) -> Solution:
        if (self.cfg.get("f4.revision") != "4.2" or self.cfg.get("alns.m_max") != 2
                or instance.meta.get("f4", {}).get("revision") != "4.2"):
            raise ValueError("Longest-First-Search+R1 requires F4.2 with m_max=2")
        self.clock = Clock(instance.workflow.num_tasks)
        self.events = []
        self.best_primary = self.best_stage = self.last_failure = None
        self.layouts = self.feasible_layouts = self.checks = self.r1_checks = 0
        seen = set()
        tasks = sorted(instance.workflow.tasks)
        upper_bound = instance.continuum.num_nodes ** len(tasks)
        factory = get_factory(instance, self.cfg)
        stop = "construction_failed"
        try:
            for primary in self._layouts(instance, factory):
                self.clock.read()
                key = tuple(primary.placement[i][0] for i in tasks)
                if key in seen:
                    continue
                seen.add(key)
                self.layouts += 1
                trials = _TimedTrials(self, primary)
                _protect(instance, self.cfg, primary.clone(), factory, trials, R1Stats(),
                         checkpoint=self.clock.read)
                if len(seen) == upper_bound:
                    stop = "all_layouts"
                    break
        except Cutoff:
            stop = "budget"
        self.cpu, self.runtime = self.clock.finish()
        self.feasible = bool(self.events)
        best = self.events[-1] if self.feasible else None
        out = (best[3] if best else self.last_failure or Solution()).clone()
        out.meta.pop("longest_first", None)  # per-layout data can be incomplete at cutoff
        out.meta["found_feasible"] = self.feasible
        out.meta["longest_first_search"] = dict(
            stop=stop, budget_cpu_s=self.clock.limits[-1], cpu_s=self.cpu, wall_s=self.runtime,
            layouts=self.layouts, feasible_layouts=self.feasible_layouts, checks=self.checks,
            r1_checks=self.r1_checks, best_stage=self.best_stage, best_updates=len(self.events),
            best_layout=best[4] if best else None, cost=best[2] if best else None,
        )
        return out
