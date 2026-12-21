"""Run a bounded slice of the v1.2 development regression.

The slice option keeps each development-only worker below the desktop command
session limit.  Results are later combined by ``regression_merge.py``.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
from regression import (ROOT, OUT, OFFSETS, load_cases, run_four, compare)
from gcnalns.config import load_config
from gcnalns.data.instance_builder import load_instance


def main():
    lo = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    hi = int(sys.argv[2]) if len(sys.argv) > 2 else len(load_cases())
    cases = load_cases()[lo:hi]
    cv = load_config(ROOT / "config/frozen/rc_alns_v11.yaml")
    ca7 = load_config(ROOT / "config/frozen/ablations_v11/A7.yaml")
    ca = load_config(ROOT / "config/dev/rc_alns_v12a.yaml")
    cb = load_config(ROOT / "config/dev/rc_alns_v12b.yaml")
    rows=[]; start=time.perf_counter()
    for c in cases:
        inst=load_instance(ROOT/c["path"],cv)
        for offset in OFFSETS:
            baseline=run_four(inst,cv,offset,"v11")
            a7=run_four(inst,ca7,offset,"a7")
            a=run_four(inst,ca,offset,"v12")
            b=run_four(inst,cb,offset,"v12",empty_fix=True)
            compare(a[0:1],baseline[0:1],f"{c['iid']} {offset} v12a/v11 r1")
            compare(a[2:3],baseline[2:3],f"{c['iid']} {offset} v12a/v11 r3")
            compare(a[1:2],a7[1:2],f"{c['iid']} {offset} v12a/A7 r2")
            compare(a[3:4],a7[3:4],f"{c['iid']} {offset} v12a/A7 r4")
            rows.append(dict(iid=c["iid"],group=c["group"],offset=offset,
                             v11=baseline,a7=a7,v12a=a,v12b=b))
        print(c["iid"],flush=True)
    path=OUT/f"regression_chunk_{lo}_{hi}.json"
    path.write_text(json.dumps(dict(start=lo,end=hi,rows=rows,
                                    elapsed_wall=time.perf_counter()-start),indent=2),encoding="utf-8")
    print(path)

if __name__=="__main__": main()
