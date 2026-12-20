"""Check the complete result tree, reference inputs and normalized source SHA-256."""
from pathlib import Path
from hashlib import sha256
import subprocess,sys

G=Path("results/v11_search_dev")
sources="""src/gcnalns/core/model.py src/gcnalns/core/dag.py src/gcnalns/data/links.py
src/gcnalns/algorithms/alns/insertion.py src/gcnalns/algorithms/alns/operators.py
src/gcnalns/algorithms/alns/solver.py src/gcnalns/core/recovery.py
src/gcnalns/core/verify_v11.py src/gcnalns/algorithms/rc_alns_b.py
src/gcnalns/algorithms/ra_repair.py src/gcnalns/reproductions/ra_moma_exact.py
src/gcnalns/experiments/run_budget_v2c.py src/gcnalns/experiments/budget_panel.py
scripts/verify_frozen.py""".split()
inputs="""config/frozen/rc_alns_v1.yaml config/rc_alns_v11_dev.yaml
results/budget_v2b_dev/combined.csv results/budget_v2c_real_medium_dev/runs.csv
results/budget_v2c_real_medium_dev/panel.csv results/large_probe_dev/probe.py
results/scale_diag_dev/panel.csv results/scale_diag_dev/diag.py results/scale_diag_dev/extra.py
results/verify_v11_dev/regress.py results/verify_v11_dev/sample.py
results/verify_v11_dev/construct.py results/verify_v11_dev/trajectory.py
results/verify_v11_dev/archive.csv results/verify_v11_dev/sample.csv
results/verify_v11_dev/scale.csv results/verify_v11_dev/frozen2.csv
results/verify_v11_dev/trajectory.csv results/verify_v11_dev/construct.csv""".split()


def verify(name,paths,normalize=False):
    lines=[]
    for p in sorted(paths):
        content=p.read_bytes()
        if normalize:
            content=content.replace(b"\r\n",b"\n")
            if content!=subprocess.check_output(["git","show","2013ef15:"+p.as_posix()]):
                raise ValueError(p)
        lines.append(f"{sha256(content).hexdigest()}  {p.as_posix()}\n")
    data="".join(lines).encode()
    path=G/name
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(data)
    if path.read_bytes()!=data:
        raise ValueError(name)
    print(name,len(lines),"PASS",sha256(data).hexdigest())


if __name__=="__main__":
    verify("SOURCE_SHA256SUMS",list(map(Path,sources)),True)
    files=[p for p in G.rglob("*") if p.is_file() and p.name!="SHA256SUMS" and "__pycache__" not in p.parts]
    verify("SHA256SUMS",files+list(map(Path,inputs)))
