"""Run at repository root. Hash result bytes and Git-normalized program sources separately."""
import hashlib,subprocess,sys
from pathlib import Path

OUT=Path("results/verify_v11_dev")
SOURCES="""config/rc_alns_v11_dev.yaml src/gcnalns/core/recovery.py
src/gcnalns/core/verify_v11.py src/gcnalns/algorithms/rc_alns.py
src/gcnalns/algorithms/alns/solver.py src/gcnalns/algorithms/ra_repair.py
scripts/verify_frozen.py src/gcnalns/algorithms/rc_alns_b.py
src/gcnalns/core/cost.py src/gcnalns/core/schedule_eval.py src/gcnalns/core/fault_set.py
src/gcnalns/reproductions/ra_moma_exact.py""".split()
E=Path("results/scale_diag_dev")
INPUTS=[Path(x) for x in """config/frozen/rc_alns_v1.yaml
results/budget_v2b_dev/combined.csv results/budget_v2c_real_medium_dev/runs.csv
results/budget_v2c_real_medium_dev/panel.csv results/large_probe_dev/runs.csv
results/large_probe_dev/panel.csv results/large_probe_dev/probe.py
results/scale_diag_dev/diag.py results/scale_diag_dev/extra.py
results/scale_diag_dev/panel.csv results/scale_diag_dev/by_case.csv
results/frozen_v1/runs.csv""".split()]+list((E/"raw").glob("*.json.gz"))+list((E/"measured").glob("*.json"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(name,files,source=False):
    p=OUT/name
    def row(path):
        data=path.read_bytes()
        if source:
            data=data.replace(b"\r\n",b"\n")
            blob=subprocess.check_output(["git","show","e6cf5648:"+path.as_posix()])
            if data!=blob:
                raise ValueError(path)
        return f"{digest(data)}  {path.as_posix()}\n"
    content="".join(row(x) for x in sorted(files)).encode()
    if sys.argv[1:]==["--write"]:
        with p.open("xb") as f:
            f.write(content)
    if p.read_bytes()!=content:
        raise ValueError(p)
    print(name,len(files),"PASS",digest(content))


if __name__=="__main__":
    manifest("SOURCE_SHA256SUMS",list(map(Path,SOURCES)),True)
    manifest("SHA256SUMS",INPUTS+[p for p in OUT.iterdir() if p.is_file() and p.name!="SHA256SUMS"])
