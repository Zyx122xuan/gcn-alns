"""Shared utilities for the F4.3 development checks."""
import json
import os
from pathlib import Path
import sys

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gcnalns.config import load_f42_config, load_f43_config
from gcnalns.data.capacity import DEV_TRACE
from gcnalns.experiments.budget_panel import panel
from gcnalns.utils.provenance import json_safe


def config(policy="file"):
    assert policy in ("file", "request")
    cfg = load_f43_config() if policy == "file" else load_f42_config()
    cfg["resources"]["trace_path"] = DEV_TRACE
    assert cfg.get("f4.external_retry") == policy
    return cfg


def cases():
    return {r["iid"]: r for r in panel()}


def save(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(json_safe(value), indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists():
        assert json.loads(path.read_bytes()) == json.loads(payload), path
    else:
        path.write_text(payload, encoding="utf8", newline="\n")
