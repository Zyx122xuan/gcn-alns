"""Checks for the prespecified aggregation, using invented costs only."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

spec = spec_from_file_location("pilot_analysis", Path(__file__).with_name("analyze.py"))
analysis = module_from_spec(spec)
spec.loader.exec_module(analysis)
F50, F150 = analysis.ARMS


def record(method, iid, seed, cost):
    return dict(method=method, iid=iid, seed=seed, feasible=cost is not None, cost=cost,
                cpu_s=1., iterations=1, timed_out=False)


def test_success_count_precedes_price_and_never_uses_raw_arms():
    rows = [record(F50, "a", 1201, 100), record(F150, "a", 1201, None),
            record(analysis.RA[1], "a", 1201, 1)]
    answer = analysis.select(rows)
    assert answer["selected"] == F50 and answer["criterion"] == "feasible_runs"


def test_tie_break_pairs_seeds_before_equal_instance_weighting():
    rows = []
    # The second instance has only one common seed. Its weight remains 1/2.
    for method, costs in [(F50, [11, 11, 25, None, 999]), (F150, [10, 10, 28, 1, None])]:
        rows += [record(method, iid, seed, cost) for (iid, seed), cost in zip(
            [("a", 1201), ("a", 1202), ("b", 1201), ("b", 1202), ("c", 1201)], costs)]
    rows += [record(analysis.BEST, "a", None, 10), record(analysis.BEST, "b", None, 20)]
    answer = analysis.select(rows)
    assert answer["common_runs"] == 3 and answer["instances"] == 2
    assert answer["equal_weight_ratio"] == pytest.approx({F50: 1.175, F150: 1.2})
    assert answer["selected"] == F50
    with pytest.raises(AssertionError, match="denominator"):
        analysis.select(rows[:-1])


def test_one_instance_with_two_successes_has_the_same_weight_as_one_with_one():
    rows = [record(F50, "a", 1201, 2), record(F50, "a", 1202, 4),
            record(F50, "b", 1201, 9), record(F50, "b", 1202, None)]
    summary = analysis.summarize(rows)
    assert summary["runs"] == 4 and summary["feasible"] == 3
    assert summary["cost"] == 6 and summary["priced_instances"] == 2
    assert analysis.summarize(rows[-1:])["cost"] is None
