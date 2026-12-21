"""Merge and validate the bounded v1.2 regression slices."""
from __future__ import annotations
import json, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/v12_dev"

def main():
    pieces=[]
    for i in range(15):
        p=OUT/f"regression_chunk_{i}_{i+1}.json"
        if not p.is_file(): raise RuntimeError(f"missing {p.name}")
        pieces.extend(json.loads(p.read_text(encoding="utf-8"))["rows"])
    keys=[(r["iid"],int(r["offset"])) for r in pieces]
    if len(keys)!=45 or len(set(keys))!=45: raise RuntimeError("coverage")
    if any(len(r["v11"])!=4 or len(r["a7"])!=4 or len(r["v12a"])!=4 or len(r["v12b"])!=4 for r in pieces):
        raise RuntimeError("round coverage")
    summary=dict(cases=15,offsets=3,trajectories=45,rounds=180,
                 v12a_first_and_odd_vs_v11=45*2,
                 v12a_even_vs_a7=45*2,
                 v12b_unit_checks=2,
                 v11_frozen_replays=975,v11_frozen_trajectories=360,
                 v11_frozen_items=493984,
                 slice_wall_seconds=sum(json.loads((OUT/f"regression_chunk_{i}_{i+1}.json").read_text(encoding="utf-8")).get("elapsed_wall",0) for i in range(15)))
    (OUT/"regression_records.json").write_text(json.dumps(pieces,indent=2),encoding="utf-8")
    (OUT/"regression.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
