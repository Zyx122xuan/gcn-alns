"""Read-only checks against the K and K2 Git blobs. Execute from repository root."""
from unittest.mock import patch
import csv
import json
from results.k2_dev.main import D,K,f,locked
from results.k2_dev import frozen,draft
from results.k_dev import verify as k_checks
from scripts import run_ablation as a


def manifest():
    # The K manifest generator reads the paths from the supplied registry.
    with (patch.object(k_checks,"D",D),patch.object(k_checks,"OLD",draft.OLD),
          patch.object(k_checks,"DRAFT",draft.NEW)):
        return k_checks.manifest()


def check():
    frozen.check()
    cases,reg = locked()
    assert len(cases)==17 and reg["identity"]==f.code_id()
    variants = a.identity()
    assert variants==json.loads((D/"variants.json").read_bytes())
    assert variants["ablation_diffs"]["A7"]=={"alns.m_max":[2,1]}
    assert a.v11.path("A7").read_bytes()==f.CONF.read_bytes().replace(b"m_max: 2",b"m_max: 1")
    assert draft.NEW.read_bytes()==draft.build()
    assert draft.OLD.read_bytes()==f.git("show","ecb3b312:"+draft.OLD.as_posix())
    assert not f.git("diff","--name-only","ecb3b312","HEAD","--",K.as_posix(),f.READER,
                     *[a.v11.path("A"+str(i)).as_posix() for i in range(1,7)])
    text = draft.NEW.read_text(encoding="utf8")
    assert all(v in text for v in (*variants["files"].values(),*reg["identity"].values()))
    assert all(x in text for x in ("5,535","16,605","11,340","56,970","r1_calls","r1_removed","r1_cpu"))
    for name,n in (("run",51),("ablation",327)):
        obj = json.loads((D/name/"summary.json").read_bytes())
        assert obj["jobs"]==n and obj["rows"]==3*n and obj["crashes"]==obj["failed"]==0
        stats = json.loads((D/(name+"_audit.json")).read_bytes())
        assert stats["rows"]==obj["rows"] and stats["compared"]==n-(45 if name=="ablation" else 0)
        assert stats["same"]+stats["shift"]==3*stats["compared"]
    with (D/"fixed_observer.csv").open(encoding="utf8") as stream:
        records = list(csv.DictReader(stream))
    assert len(records)==40 and all(x["observed"]==x["unobserved"] for x in records)
    assert sum(int(x["records"]) for x in records)==105036
    expected = manifest()
    entry = D/"SHA256SUMS"
    assert entry.read_bytes()==expected==f.git("show","HEAD:"+entry.as_posix())
    print(len(expected.splitlines()),"Git SHA-256 checks passed",f.sha(expected))
    print("v3.3",f.file_hash(draft.NEW))


if __name__=="__main__":
    check()
