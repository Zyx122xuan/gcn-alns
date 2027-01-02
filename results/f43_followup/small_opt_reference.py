"""Small F4.3 instances and a bounded exhaustive solver for Task X.

Use the repository's src directory on sys.path. small_triplet constructs all
three SLA variants together. solve uses the frozen schedule order and cost
arithmetic. It enumerates *ordered* replicas. Only an actual verified leaf
can update the incumbent, and the supplied upper bound is never a solution.
"""
from __future__ import annotations

from collections import OrderedDict
import itertools
import json
import math
import random
import time

from gcnalns.algorithms.base import topo_node_order
from gcnalns.algorithms.v32_profile import RecoveryProfile
from gcnalns.core.cost import compute_cost
from gcnalns.core.dag import schedule_order
from gcnalns.core.f4_io import read_io, write_io
from gcnalns.core.model import Solution
from gcnalns.core.recovery_f4 import EPS, verify_f4
from gcnalns.core.resources_f4 import fits_f4
from gcnalns.core.schedule_eval import compute_schedule, exec_time
from gcnalns.data.instance_builder import instance_from_dict
from gcnalns.data.links import get_factory
from copy import deepcopy
import hashlib
from pathlib import Path
import re

from gcnalns.config import REPO_ROOT


_SMALL_RAW = REPO_ROOT / "data/wfinstances"
_SMALL_SLAS = ("tight", "medium", "loose")


class SmallDrawError(ValueError):
    """Only a failed draw or a specific HEFT capacity failure can be retried."""

    def __init__(self, message, attempts=()):
        super().__init__(message)
        self.attempts = list(attempts)


def _cloud_files(sizes):
    if not sizes:
        return []
    row = {"layer": "cloud", "mb": sum(sizes) / 1e6}
    if len(sizes) > 1:
        row["files_bytes"] = sizes
    return [row]


def _small_source(path):
    """Bind W's integer task IDs and per-edge byte totals to the original file table."""
    blob = Path(path).read_bytes()
    x = json.loads(blob)
    m = x["meta"]
    name = m["file"]
    if not name or Path(name).name != name or not name.endswith(".json"):
        raise ValueError("Expected a WfInstances source filename")
    raw = (_SMALL_RAW / name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != m["sha256"]:
        raise ValueError("WfInstances source SHA-256 mismatch")
    spec = json.loads(raw)["workflow"]["specification"]
    tasks = spec["tasks"]
    task_ids = [t["id"] for t in tasks]
    ids = {name: i for i, name in enumerate(task_ids)}
    if len(ids) != len(tasks) or set(x["tasks"]) != set(map(str, range(len(tasks)))):
        raise ValueError("Task IDs differ from WfInstances")
    sizes = {f["id"]: f["sizeInBytes"] for f in spec["files"]}
    if len(sizes) != len(spec["files"]) or any(type(b) is not int or b < 0 for b in sizes.values()):
        raise ValueError("Duplicate file ID or invalid file size")
    outputs = [set(t.get("outputFiles") or ()) for t in tasks]
    written = set().union(*outputs)
    f4 = m["f4"]
    reads, data = [], {}
    for i, task in enumerate(tasks):
        if sum(sizes[f] for f in outputs[i]) / 1e6 != f4["output_mb"][str(i)]:
            raise ValueError(f"Output size mismatch at task {i}")
        parents = list(dict.fromkeys(ids[p] for p in (task.get("parents") or ())))
        totals = dict.fromkeys(parents, 0)
        items, seen = [], set()
        for f in task.get("inputFiles") or ():
            b = sizes[f]
            if not b:
                continue
            if f not in written:
                # Task W retains declarations for native external files.
                items.append((None, f, b))
            elif f not in seen:
                # W intersects sets once per parent edge. Distinct writers of
                # the same ID are distinct deliveries, in declared parent order.
                seen.add(f)
                writers = [p for p in parents if f in outputs[p]]
                if not writers and f not in outputs[i]:
                    raise ValueError(f"Non-parent input at task {i}")
                for p in writers:
                    totals[p] += b
                    items.append((p, f, b))
        reads.append(items)
        data.update({f"{p},{i}": b / 1e6 for p, b in totals.items()})
        native = [b for p, _, b in items if p is None]
        if _cloud_files(native) != f4["external"][str(i)]:
            raise ValueError(f"External inputs differ from W at task {i}")
    if (data != x["data"] or len(x["edges"]) != len(data)
            or {f"{a},{b}" for a, b in x["edges"]} != data.keys()):
        raise ValueError("WfInstances edges or aggregate edge bytes differ from W")
    if (set(x["nodes"]) != set(map(str, range(len(m["machine_ids"]))))
            or len(set(m["machine_ids"])) != len(x["nodes"])):
        raise ValueError("Missing or repeated W machine ID")
    return x, hashlib.sha256(blob).hexdigest(), task_ids, reads


def _small_draw(source, n, per_layer, seed, first_seed, r):
    x, source_sha, task_ids, reads = source
    if type(n) is not int or not 1 <= n <= len(task_ids) or type(per_layer) is not int or per_layer < 1:
        raise ValueError("Invalid task or machine count")
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid sample seed")
    rng = random.Random(seed)
    near = {i: set() for i in range(len(task_ids))}
    for a, b in x["edges"]:
        near[a].add(b)
        near[b].add(a)
    for _ in range(1000):
        part = {rng.choice(sorted(near))}
        while len(part) < n:
            border = sorted(set().union(*(near[i] for i in part)) - part)
            if not border:
                break
            part.add(rng.choice(border))
        if len(part) == n:
            break
    else:
        raise SmallDrawError("no connected part of this size")

    node_ix = []
    for layer in ("cloud", "edge", "device"):
        pool = [k for k, v in x["nodes"].items() if v["layer"] == layer]
        rng.shuffle(pool)
        domains = set()
        for k in pool:
            domain = x["nodes"][k]["fault_domain"]
            if domain not in domains:
                domains.add(domain)
                node_ix.append(int(k))
            if len(domains) == per_layer:
                break
        if len(domains) != per_layer:
            # Shuffling the entire layer again cannot repair a missing domain.
            raise ValueError(f"Insufficient distinct fault domains in {layer}")

    m, original = x["meta"], x["meta"]["f4"]
    selected = sorted(part)
    ids = {i: j for j, i in enumerate(selected)}
    inner = [(a, b) for a, b in x["edges"] if a in part and b in part]
    external, origins = {}, {}
    for i in selected:
        # Preserve the source inputFiles order, including interleaved native
        # external files and inputs from parents outside the selected graph.
        cut = [(p, f, b) for p, f, b in reads[i] if p not in part]
        external[str(ids[i])] = _cloud_files([b for _, _, b in cut])
        origins[str(ids[i])] = [dict(parent=p, file=f, bytes=b) for p, f, b in cut]

    f4 = dict(external=external)
    for field in ("output_mb", "resident_mem"):
        f4[field] = {str(ids[i]): original[field][str(i)] for i in selected}
    # These are already priced, sized W tasks and hosts. Preserve the schema
    # and avoid recomputing the unit proxy or repricing after subsampling.
    for field in ("schema", "revision", "provenance"):
        f4[field] = deepcopy(original[field])
    f4["provenance"]["proxy_tasks"] = [ids[i] for i in original["provenance"]["proxy_tasks"]
                                       if i in part]
    machines = [m["machine_ids"][k] for k in node_ix]
    sample = dict(source_iid=x["iid"], source_sha256=source_sha, graph_sha256=m["sha256"],
                  first_seed=first_seed, seed=seed, r=r, per_layer=per_layer,
                  task_indices=selected, task_ids=[task_ids[i] for i in selected],
                  node_indices=node_ix, machine_ids=machines, external_sources=origins)
    meta = {key: m[key] for key in ("family", "graph", "file", "sha256", "w", "g", "load", "window")}
    meta.update(sample=sample, machine_ids=machines, f4=f4, seed=seed, external_retry="file")
    return dict(workflow_name=x["workflow_name"], meta=meta,
                tasks={str(ids[i]): x["tasks"][str(i)] for i in selected},
                edges=[[ids[a], ids[b]] for a, b in inner],
                data={f"{ids[a]},{ids[b]}": x["data"][f"{a},{b}"] for a, b in inner},
                nodes={str(k): x["nodes"][str(i)] for k, i in enumerate(node_ix)},
                deadline=0., recovery_window=0.)


def _small_load(doc, sla, cfg):
    if (sla not in _SMALL_SLAS or cfg.get("recovery.model") != "f4"
            or cfg.get("f4.revision") != "4.2" or cfg.get("f4.external_retry") != "file"
            or cfg.get("sla.mode") != "reference"):
        raise ValueError("Small instances require F4.3 reference SLA settings")
    m, s = doc["meta"], doc["meta"]["sample"]
    iid = (f"small_w{m['w']:02d}g{m['g']}_{s['source_sha256'][:16]}_n{len(doc['tasks'])}"
           f"_p{s['per_layer']}_r{s['r']}_{s['first_seed']}_{s['seed']}_{sla}")
    try:
        inst = instance_from_dict(dict(doc, iid=iid, meta=dict(m, sla_scenario=sla)), cfg)
    except (RuntimeError, ValueError) as exc:
        if (re.fullmatch(r"no capacity for F4 HEFT task [0-9]+", str(exc))
                or str(exc) == "F4 reference HEFT could not construct a capacity-feasible placement"):
            raise SmallDrawError(str(exc)) from exc
        raise
    # A fresh graph has no older SLA. Record its actual reference limits,
    # never the placeholders accepted by instance_from_dict.
    inst.meta["f4"]["original_sla"] = dict(
        t_ref=inst.meta["t_ref"], alpha=inst.meta["alpha"], beta=inst.meta["beta"],
        deadline=inst.deadline, recovery_window=inst.recovery_window)
    return inst


def small_instance(path, n, per_layer, sla, seed, cfg):
    """One weakly connected draw, with no seed substitutions."""
    doc = _small_draw(_small_source(path), n, per_layer, seed, seed, None)
    inst = _small_load(doc, sla, cfg)
    inst.meta["sample"]["attempts"] = [dict(seed=seed, error=None)]
    return inst


def small_triplet(path, n, r, cfg, *, first_seed=None, per_layer=2):
    """Build tight/medium/loose together. first_seed overrides the start for dry runs."""
    source = _small_source(path)
    m = source[0]["meta"]
    if type(r) is not int or r not in (0, 1):
        raise ValueError("Expected draw index 0 or 1")
    if m.get("role") == "f43formal" and (
            m["g"] != 0 or m["load"] != "medium" or m["sla_scenario"] != "tight"
            or n not in (6, 8) or per_layer != 2 or first_seed is not None):
        raise ValueError("Expected registered g=0 medium tight input and standard sampling rules")
    if first_seed is None:
        first_seed = 130000000 + 100 * m["w"] + 10 * n + r
    attempts = []
    for retry in range(21):
        seed = first_seed + retry * 1000
        try:
            doc = _small_draw(source, n, per_layer, seed, first_seed, r)
            triplet = {sla: _small_load(doc, sla, cfg) for sla in _SMALL_SLAS}
        except SmallDrawError as exc:
            attempts.append(dict(seed=seed, error=str(exc)))
            continue
        attempts.append(dict(seed=seed, error=None))
        for inst in triplet.values():
            inst.meta["sample"]["attempts"] = deepcopy(attempts)
        return triplet
    raise SmallDrawError("Small instance failed after the initial draw and 20 retries", attempts)

class _ProofLimit(Exception):
    """Only the process CPU meter can interrupt the search with this exception."""


def solve(inst, cfg, ub=math.inf, cpu_limit=3600., strong=True):
    """Return (cost, solution, done, stats) for the strict cutoff cost < ub.

    The no-witness pair is always (+inf, None). With done=True it proves
    infeasibility only for ub=+inf. A finite ub with no witness only rules
    out strictly cheaper plans. With done=False no optimality is claimed.
    Timing includes preparation, verification and pricing. The last indivisible
    call may return late; such an overrun cannot produce a proof.
    """
    start = time.process_time()
    ub, cpu_limit = float(ub), float(cpu_limit)
    if math.isnan(ub) or ub < 0. or math.isnan(cpu_limit) or cpu_limit < 0.:
        raise ValueError("Expected a nonnegative bound and CPU limit")
    if (cfg.get("recovery.model") != "f4" or cfg.get("f4.revision") != "4.2"
            or cfg.get("f4.external_retry") != "file" or cfg.get("alns.m_max", 2) != 2
            or cfg.get("cost.communication_billing") != "durable"):
        raise ValueError("Expected F4.3, durable billing and at most two replicas")
    if (not math.isfinite(inst.deadline) or inst.deadline <= 0
            or not math.isfinite(inst.recovery_window) or inst.recovery_window < 0):
        raise ValueError("Expected D > 0 and W >= 0 with finite service limits")
    stats = dict(nodes=0, leaves=0, strong=bool(strong))
    best_cost, best_solution = ub, None

    def clock():
        if time.process_time() - start >= cpu_limit:
            raise _ProofLimit

    def improve(price, sol):
        nonlocal best_cost, best_solution
        clock()
        if price < best_cost:
            best_cost, best_solution = price, sol

    try:
        clock()
        _search(inst, cfg, strong, stats, clock, lambda: best_cost, improve)
        done = True
    except _ProofLimit:
        done = False
    elapsed = time.process_time() - start
    done = done and elapsed < cpu_limit
    stats["cpu_s"] = elapsed
    stats["status"] = ("timeout" if not done else "optimal" if best_solution is not None
                       else "infeasible" if math.isinf(ub) else "no_improvement")
    return (best_cost if best_solution is not None else math.inf), best_solution, done, stats


def _search(inst, cfg, strong, stats, clock, cutoff, improve):
    """Fixed-prefix branch and bound. No globally shared search state."""
    fac = get_factory(inst, cfg)
    profile = RecoveryProfile(inst, cfg)
    clock()
    wf, nodes, f4 = inst.workflow, inst.continuum.nodes, inst.meta["f4"]
    order = schedule_order(wf, cfg)
    if not order or not nodes:
        raise ValueError("Expected a nonempty workflow and machine set")
    hosts, duration = profile.hosts, profile.duration
    edges = list(wf.edges)
    pred = {i: [] for i in order}
    for index, (p, i) in enumerate(edges):
        pred[i].append((index, p, wf.data.get((p, i), 0.)))
    rc = cfg["recovery"]
    link_wait = rc["delta_detect"] + rc["delta_link_rec"]
    late, window = inst.deadline + EPS, inst.recovery_window + EPS
    if not all(math.isfinite(v) and v >= 0 for v in (late, window, link_wait)):
        raise ValueError("Invalid deadline, window or recovery settings")

    # Fit tests are necessary by monotonicity of max working demand and
    # resident memory. Each mode applies the basic single-copy W bound at
    # the actual commit time, not by subtracting an estimated duration.
    fixed, outside, external_fault, inner, minimum = {}, {}, {}, {}, {}
    for i in order:
        clock()
        if not hosts[i]:
            return
        for k in hosts[i]:
            write = write_io(inst, i, k, cfg)
            charges = [(write.storage, write.network)]
            wait = interrupted = 0.
            for e in f4["external"][str(i)]:
                layer, mb = e["layer"], e["mb"]
                read = read_io(inst, layer, k, mb, cfg)
                charges.append((read.storage, read.network))
                wait = max(wait, read.seconds)
                if not strong or mb <= 0:
                    continue
                # Use a real left-limit event as in Replay._FileBatch. If a
                # boundary collapses in floating point, omit this bound.
                files = e.get("files_bytes")
                if files:
                    largest = max(files)
                    before = sum(files[:files.index(largest)])
                    end = read_io(inst, layer, k, (before + largest) / 1e6, cfg).seconds
                    prev = read_io(inst, layer, k, before / 1e6, cfg).seconds if before else 0.
                    if not prev < end <= read.seconds:
                        continue
                    transfer = read_io(inst, layer, k, largest / 1e6, cfg).seconds
                else:
                    transfer = read.seconds
                interrupted = max(interrupted, read.seconds + (link_wait + transfer))
            cpu_price = nodes[k].cost_coef * exec_time(inst, i, k)
            if not math.isfinite(cpu_price) or cpu_price < 0:
                raise ValueError("Invalid compute charge")
            fixed[i, k] = cpu_price, tuple(charges)
            outside[i, k], external_fault[i, k] = wait, interrupted
            for idx, p, mb in pred[i]:
                for q in hosts[p]:
                    inner[idx, q, k] = read_io(inst, nodes[q].layer, k, mb, cfg, source_node=q)

        # Every remaining task must have a first replica. Lower its charges
        # component by component, independently, skipping any second replica.
        choices = [fixed[i, k] for k in hosts[i]]
        minimum[i] = (min(c for c, _ in choices),
                      tuple((min(x for x, _ in terms), min(y for _, y in terms))
                            for terms in zip(*(rows for _, rows in choices))))

    # One concrete successor path suffices. Add minimum durations forward
    # along it, rather than comparing a reassociated sum against a fixed epsilon.
    paths = {}
    for i in reversed(order):
        paths[i] = max(((min(duration[j, k] for k in hosts[j]),) + paths[j]
                        for j in wf.successors(i)), key=math.fsum, default=())

    def misses(i, finish_time):
        for d in paths[i]:
            finish_time += d
        return finish_time > late

    place, finish = {}, {}
    free = dict.fromkeys(nodes, 0.)
    used = {k: [] for k in nodes}
    committed_reads = [()] * len(edges)
    pool = OrderedDict()

    def single_possible(i, k, begin, end, inputs):
        # Fail node k at the left limit of the task's commit. Earlier
        # allocations there have committed. No other node is lost. Ignore
        # recovery queues, and permit the most favourable host and sources.
        if begin < end:
            gate = (end + rc["delta_detect"]) + rc["delta_replan"]
            earliest = math.inf
            for h in hosts[i]:
                if h == k:
                    continue
                ready = gate + outside[i, h]
                if strong:
                    for idx, p, _ in pred[i]:
                        ready = max(ready, gate + min(inner[idx, q, h].seconds for q in place[p]))
                earliest = min(earliest, ready + duration[i, h])
            if earliest - end > window or (strong and misses(i, earliest)):
                return False
        if not strong:
            return True
        if external_fault[i, k] and misses(i, external_fault[i, k] + duration[i, k]):
            return False
        for (_, p, mb), (q, arrival, _) in zip(pred[i], inputs):
            # Match build_fault_set exactly. A control edge or same-host
            # cache hit has no link fault. Match Replay's z-a arithmetic.
            if mb <= 0 or q == k:
                continue
            sent = finish[p, q]
            if sent < arrival:
                retry = arrival + (link_wait + (arrival - sent))
                if misses(i, retry + duration[i, k]):
                    return False
        return True

    def add_fixed(amounts, entry):
        comp, storage, comm = amounts
        price, charges = entry
        comp += price
        for store, net in charges:
            storage += store
            comm += net
        return comp, storage, comm

    def lower_bound(a, prefix):
        # Follow compute_cost's actual binary64 operation order. All terms
        # are nonnegative, so omitting future reads and lowering future
        # fixed terms is conservative even at equal or adjacent float costs.
        for future in order[a+1:]:
            prefix = add_fixed(prefix, minimum[future])
        comp, storage, comm = prefix
        for recipients in committed_reads:
            for read in recipients:
                storage += read.storage
                comm += read.network
        return (comp + comm) + storage

    def set_reads(i, option, arrivals):
        for pos, (idx, _, _) in enumerate(pred[i]):
            committed_reads[idx] = tuple(arrivals[k][pos][2] for k in option)

    def visit(a, prefix):
        clock()
        if a == len(order):
            stats["leaves"] += 1
            sol = Solution(placement={t: list(place[t]) for t in order},
                           mode={t: len(place[t]) == 2 for t in order})
            sol.order = topo_node_order(inst, sol, cfg)
            # Full-grid early rejection, independent of the proof bounds.
            result = verify_f4(inst, sol, fac, cfg, fast=False, feasibility_only=True, pool=pool)
            clock()
            if result.feasible:
                base = compute_schedule(inst, sol, fac, cfg)
                bill = compute_cost(inst, sol, base, fac, cfg).total
                if bill != lower_bound(a-1, prefix):
                    raise ArithmeticError("Leaf charges differ from the frozen evaluator")
                improve(bill, sol)
            return

        i = order[a]
        starts, ends, arrivals = {}, {}, {}
        for k in hosts[i]:
            if not fits_f4(inst, k, [*used[k], i]):
                continue
            ready, reads = max(free[k], outside[i, k]), []
            for idx, p, _ in pred[i]:
                # min keeps the first producer on ties, including the
                # original order of a pair, exactly as compute_schedule.
                q = min(place[p], key=lambda h: finish[p, h] + inner[idx, h, k].seconds)
                read = inner[idx, q, k]
                arrival = finish[p, q] + read.seconds
                reads.append((q, arrival, read))
                ready = max(ready, arrival)
            starts[k], ends[k], arrivals[k] = ready, ready + duration[i, k], reads

        moves = []
        singles = ((k,) for k in ends)
        pairs = ((k, h) for k, h in itertools.permutations(ends, 2)
                 if nodes[k].fault_domain != nodes[h].fault_domain)
        for option in itertools.chain(singles, pairs):
            clock()
            first = min(option, key=ends.get)
            if misses(i, ends[first]):
                continue
            if len(option) == 1:
                if not single_possible(i, first, starts[first], ends[first], arrivals[first]):
                    continue
            elif strong and starts[first] < ends[first]:
                # Only the earliest replica process fails just before its
                # commit. Its surviving twin cannot finish earlier than
                # in the nominal schedule for this process fault.
                later = max(ends[k] for k in option)
                if later - ends[first] > window or misses(i, later):
                    continue
            extended = prefix
            for k in option:
                extended = add_fixed(extended, fixed[i, k])
            set_reads(i, option, arrivals)
            bound = lower_bound(a, extended)
            if bound < cutoff():
                moves.append((bound, option, extended))

        for bound, option, extended in sorted(moves):
            clock()
            if bound >= cutoff():
                break
            stats["nodes"] += 1
            set_reads(i, option, arrivals)
            old = [free[k] for k in option]
            place[i] = option
            for k in option:
                free[k] = finish[i, k] = ends[k]
                used[k].append(i)
            visit(a+1, extended)
            for k, value in zip(option, old):
                free[k] = value
                used[k].pop()
                del finish[i, k]
            del place[i]
        # Invariant: no edge of a future task remains in a sibling's bound.
        for idx, _, _ in pred[i]:
            committed_reads[idx] = ()

    visit(0, (0., 0., 0.))

def witness_cost(inst, cfg, sol):
    """Full slow feasibility and the exact canonical price for an existing plan."""
    fac = get_factory(inst, cfg)
    report = verify_f4(inst, sol, fac, cfg, fast=False, feasibility_only=False)
    if not report.feasible:
        raise ValueError("The supplied witness is not feasible")
    # Fix the order of the dictionary for float summation only. Preserve
    # all replica lists, including the producer that wins a tied arrival.
    canonical = sol.clone()
    canonical.placement = {i: list(sol.placement[i]) for i in schedule_order(inst.workflow, cfg)}
    base = compute_schedule(inst, canonical, fac, cfg)
    value = compute_cost(inst, canonical, base, fac, cfg).total
    if not math.isfinite(value) or value < 0:
        raise ArithmeticError("Invalid witness price")
    return value


def prove(inst, cfg, incumbent=None, cpu_limit=3600., strong=True):
    """Task X proof wrapper. Pass a feasible deployment, never an unchecked number.

    If there is no known witness, search without a cutoff. An exhausted
    finite search must rediscover a plan at least as cheap as the witness.
    A returned solver solution always receives a separate slow verification.
    """
    start = time.process_time()
    limit = float(cpu_limit)
    if math.isnan(limit) or limit < 0.:
        raise ValueError("Invalid proof time limit")
    if limit == 0.:
        return solve(inst, cfg, cpu_limit=0., strong=strong)
    price = witness_cost(inst, cfg, incumbent) if incumbent is not None else math.inf
    upper = max(price * (1 + 1e-6), math.nextafter(price, math.inf))
    available = max(0., limit - (time.process_time() - start))
    cost, sol, done, stats = solve(inst, cfg, ub=upper, cpu_limit=available, strong=strong)
    if sol is not None and witness_cost(inst, cfg, sol) != cost:
        raise ArithmeticError("Independent slow replay disagrees with the proof bill")
    if done and incumbent is not None and (sol is None or cost > price):
        raise ArithmeticError("Proof contradicted a known feasible witness")
    stats["search_cpu_s"] = stats["cpu_s"]
    stats["cpu_s"] = time.process_time() - start
    stats["incumbent_cost"] = price if incumbent is not None else None
    if stats["cpu_s"] >= limit:
        done = False
        stats["status"] = "timeout"
    return cost, sol, done, stats
