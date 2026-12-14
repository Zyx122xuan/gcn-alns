"""The report A hybrid uses the same tiers as absolute headroom, with one global reference."""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from gcnalns.config import load_config


def test_hybrid_reference_and_layer_identity(tmp_path):
    path = Path(__file__).resolve().parents[1] / "tools/preview_real_capacity.py"
    spec = importlib.util.spec_from_file_location("preview_real_capacity", path)
    preview = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preview)
    cfg = load_config()
    # The median over eligible rows is .5. Including rejected rows or using
    # just the preview sample would produce a different median.
    table = pd.DataFrame(dict(reason=["eligible"] * 5 + ["few_samples"] * 2,
                              role=["preview"] * 3 + ["selected", "unused"] * 2,
                              cpu_util=[0, .7, .95, .3, .5, 1, 1]))
    table["mem_util"] = table.cpu_util
    cache = tmp_path / "example.parquet"
    table.to_parquet(cache)
    ref, n = preview.global_reference(cache, cfg)
    assert n == 5 and ref == .5
    sample = table.iloc[:3].assign(cpu_cap=96, mem_cap=100, machine_id=["a", "b", "c"],
                                   cpu_var=0., mem_var=[.01, .02, .03])
    original = preview.preview_nodes(sample, cfg, "absolute")
    with pytest.raises(ValueError, match="cap_ref"):
        preview.preview_nodes(sample, cfg, "hybrid")
    hybrid = preview.preview_nodes(sample, cfg, "hybrid", ref)
    for i, node in hybrid.items():
        assert node.layer == original[i].layer
        base = {"cloud": 3000, "edge": 1750, "device": 500}[node.layer]
        assert node.compute == pytest.approx(base * [1.3, .7, .7][i])
