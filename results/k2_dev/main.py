"""K2 dev only. Filter the existing shuffled panel to RC, preserving all seeds."""
from pathlib import Path
from unittest.mock import patch
from scripts import run_formal as f

D = Path("results/k2_dev")
K = Path("results/k_dev")


def development_copy():
    source = f.DEV/"lock.json"
    f.require(f.file_hash(source)=="a475491fec02e3838aeee1c340f215c22e28a9f7afc3ce804c7065e307b2c1de",
              "original dev lock")
    obj = f.json.loads(source.read_bytes())
    f.require(obj["kind"]=="development" and obj["cases"]==f.json.loads((K/"lock.json").read_bytes())["cases"],
              "K reference cases")
    obj["identity"] = f.code_id()
    return obj


def locked():
    f.require(development_copy()==f.json.loads((D/"lock.json").read_bytes()),"K2 lock")
    with patch.object(f,"DEV",D):
        return f.locked(D/"lock.json")


def main():
    cases,registration = locked()
    jobs = [j for j in f.dispatch(cases) if j["base"]==f.vc.RC]
    f.require(len(jobs)==51,"RC coverage")
    f.execute(jobs,D/"run",registration)


if __name__=="__main__":
    main()
