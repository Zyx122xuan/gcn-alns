"""Repeat H under the pinned config into a fresh K directory."""
from scripts import run_formal as f
from pathlib import Path
import sys
import csv

sys.path[:0] = [str(Path("results")/d) for d in
                ("frozen_v11","v11_search_dev","verify_v11_dev","scale_diag_dev")]
from results.frozen_v11 import replay
from results.frozen_v11.check import table

OUT = Path("results/k_dev/replay")


def verify():
    identity = f.code_id()
    sources = f.json.loads(Path("results/frozen_v11/sources.json").read_bytes())
    assert len(sources)==53
    assert all(f.sha(f.git("show","HEAD:"+p))==v for p,v in sources.items())
    assert f.content_hash(sources)==identity["method"]
    for filename,keys,n in [("frozen2.csv",("iid","rep"),975),
                            ("trajectory.csv",("iid","method"),360)]:
        actual = table(OUT/filename,keys)
        assert len(actual)==n
        for d in ("frozen_v11","verify_v11_dev","v11_search_dev"):
            assert actual==table(Path("results")/d/filename,keys)
    assert all(r["v1"]==r["v11"] and r["equal"]=="True" for r in actual.values())
    assert sum(int(r["records"]) for r in actual.values())==493984
    print("PASS",identity)


if __name__=="__main__":
    OUT.mkdir(exist_ok=False)
    replay.OUT = OUT
    replay.main()
    verify()
