"""Only the G and large_probe development registries are eligible."""
import random
from pathlib import Path
from scripts import run_formal as r


def choose():
    by = {}
    for iid,(path,digest,group) in r.dev_index().items():
        raw = Path(path).read_bytes()
        r.require(r.sha(raw)==digest, "development identity", iid)
        entry = r.file_info(path,group,raw)
        by.setdefault((group,entry["workflow"],entry["sla"]),[]).append(entry)
    rng=random.Random(2026)
    cases=[]
    for j,g in enumerate(r.GROUPS[:3]):
        for i,w in enumerate(r.FAMILIES):
            s = r.vc.SLAS[(i+j)%3]
            cases.append(rng.choice(sorted(by[g,w,s],key=lambda x:x["iid"])))
    # Two different families/SLA among the original three probes.
    families=random.Random(2026).sample(["CyberShake","LIGO","Montage"],2)
    for group,w in zip(r.GROUPS[3:],families):
        entry,=[v[0] for (g,f,_),v in by.items() if (g,f)==(group,w)]
        cases.append(entry)
    r.validate_cases(cases,True)
    return cases


if __name__=="__main__":
    entries=choose()
    r.save(r.DEV/"lock.json",dict(schema=1,kind="development",identity=r.code_id(),
                                  cases_sha256=r.content_hash(entries),cases=entries))
