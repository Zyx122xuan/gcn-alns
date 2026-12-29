"""No model override. Exercise both paths on the first twenty archived V2.2 winners."""
import gzip
import json

from results.v3_dev.run_t1 import ROOT, configs, load_instance, pr
from results.v3_dev.verify_f2 import ARCHIVE, SOURCE_SHA, file_hash
from results.v23_dev.verify_v23 import restore, unique_object, verify_final


def test_legacy_20():
    panel = {j["iid"]: j for j in pr.read_panel()}
    assert file_hash(ARCHIVE) == SOURCE_SHA
    _, cfg = configs("cross")
    count = 0
    with gzip.open(ARCHIVE, "rt", encoding="utf8") as stream:
        for line in stream:
            run = json.loads(line, object_pairs_hook=unique_object)
            job = run["job"]
            if job["method"] != "V2.2-floor":
                continue
            row = run["rows"][-1]
            sol = restore(run["deployments"][row["solution"]])
            assert pr.deployment(sol) == row["solution"] and row["feasible"]
            inst = load_instance(ROOT / panel[job["iid"]]["path"], cfg)
            actual = pr.independent_exact(inst, sol, cfg)
            assert actual["feasible"]
            for k, value in verify_final(inst, sol, cfg).items():
                assert abs(row[k]-value) <= 1e-9 and abs(actual[k]-value) <= 1e-9
            count += 1
            if count == 20:
                break
    assert count == 20
