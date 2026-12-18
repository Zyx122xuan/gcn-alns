"""RC-ALNS invariants on tiny, local scheduling problems."""
import os
import subprocess
import sys
from copy import deepcopy

import pytest

from gcnalns.algorithms.alns.solver import ALNS
from gcnalns.algorithms.registry import get_scheduler
from gcnalns.config import FROZEN_CONFIG_PATH, REPO_ROOT, load_config
from gcnalns.data.instance_builder import build_instance, instance_to_dict
from gcnalns.data.synthetic import generate_raw_machines, generate_raw_workflow
from gcnalns.eval.metrics import evaluate
from gcnalns.utils.io import save_json
from gcnalns.utils.provenance import content_hash


def frozen(suffix=""):
    return load_config(FROZEN_CONFIG_PATH.with_name(f"rc_alns_v1{suffix}.yaml"))


def test_explicit_config_and_registry():
    cfg = frozen()
    expected = deepcopy(load_config()["alns"])
    expected.update(verification_cache=True, worst_node_removal=False, r1=True,
                    slack_gate=False, phase_gcn=False, phase_entry=None)
    assert cfg["alns"] == expected
    assert set(cfg["alns"]["scores"]) == {"best", "better", "accepted"}
    assert cfg.get("insert_cost.w6") == 0
    assert cfg.get("schedule.order") == "ranku"
    cls = get_scheduler("RC-ALNS")
    s = cls(load_config())
    assert isinstance(s, ALNS) and s.cfg.data == cfg.data
    assert (s.max_iter, s.no_improve_stop, s.restarts) == (1000, 300, 2)
    assert not (s.use_gcn or s.phase_gcn or s.slack_gate)
    with pytest.raises(ValueError, match="frozen"):
        cls(frozen("_no_r1"))


@pytest.mark.parametrize("suffix,key,value", [
    ("_no_r1", "r1", False),
    ("_no_cache", "verification_cache", False),
    ("_no_recpen", "recovery_penalty_weight", 0),
])
def test_single_change(suffix, key, value):
    expected = deepcopy(frozen().data)
    assert expected["alns"][key] != value
    expected["alns"][key] = value
    assert content_hash(expected) == content_hash(frozen(suffix).data)


def tiny(seed):
    cfg = frozen()
    workflow = generate_raw_workflow("Montage", 5 + seed, seed)
    machines = generate_raw_machines(6, cfg.get("scales.load_levels.low"), 100 + seed)
    return build_instance(workflow, machines, cfg, f"tiny_{seed}", "loose",
                          node_options={"capacity_mode": "synthetic", "fd_source": "hash"})


def test_runner_without_learning_imports(tmp_path):
    path = tmp_path / "tiny.json"
    save_json(instance_to_dict(tiny(0)), path)
    # Other tests import torch at collection time. Exercise the worker in a new interpreter.
    program = """
import sys
from gcnalns.config import load_config, FROZEN_CONFIG_PATH
from gcnalns.experiments.runner import DEFAULT_ALGORITHMS, STOCHASTIC, run_experiment
from gcnalns.experiments.run_budget import BUDGET_ALGORITHMS
from gcnalns.experiments.run_scalability import SCALABILITY_ALGORITHMS
from gcnalns.utils.provenance import content_hash
assert 'GCN-ALNS' not in DEFAULT_ALGORITHMS + BUDGET_ALGORITHMS + SCALABILITY_ALGORITHMS
assert 'RC-ALNS' in DEFAULT_ALGORITHMS and 'RC-ALNS' in STOCHASTIC
record, = run_experiment([sys.argv[1]], sys.argv[2], load_config(), algorithms=['RC-ALNS'],
                         workers=1, repeats=1, verbose=False)
assert record['config_sha256'] == content_hash(load_config(FROZEN_CONFIG_PATH).data)
for root in ('torch', 'torch_geometric', 'gcnalns.gcn'):
    assert not any(m == root or m.startswith(root + '.') for m in sys.modules), root
"""
    env = dict(os.environ, PYTHONPATH=str(REPO_ROOT / "src"))
    subprocess.run([sys.executable, "-c", program, str(path), str(tmp_path / "out")],
                   check=True, cwd=REPO_ROOT, env=env)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_exact_cache_and_r1(seed):
    def run(suffix):
        cfg = frozen(suffix)
        s = ALNS(cfg, seed=seed)
        inst = tiny(seed)
        sol = s.schedule(inst)
        assert s._verification_cache is None
        result = evaluate(inst, sol, cfg, "ALNS", scheduler=s, rep=seed)
        for field in ("runtime", "verify_time", "gcn_infer_time"):
            result.pop(field)
        return sol, result

    cached, metrics = run("")
    uncached, other = run("_no_cache")
    assert cached == uncached
    # JSON hashes preserve binary64 round trips, including the sign of zero.
    assert content_hash(metrics) == content_hash(other)
    _, before = run("_no_r1")
    assert metrics["feasible"] == before["feasible"]
    assert metrics["cost_total"] <= before["cost_total"]
