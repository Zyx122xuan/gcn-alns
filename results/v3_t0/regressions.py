"""Run the attachment and selected synthetic unit tests without installing the attachment."""
from pathlib import Path
import os
import sys
import json
import subprocess
import platform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"


def run(kind):
    import pytest
    sys.path.insert(0, str(ROOT / "src"))
    suites = ["tests/test_recovery_verifier.py","tests/test_ra_repair.py","tests/test_rc_alns_b.py",
              "tests/test_rc_alns_b_v12.py::test_v12_round_modes_and_metadata"]
    if kind == "overlay":
        import t0_env as env
        from results.v2_dev.panel_run import read_panel
        assert len(read_panel())==240
        suites += [str(env.OVERLAY/"tests/test_recovery_ct.py")]

    class Results:
        def __init__(self):
            self.items = {}
        def pytest_runtest_logreport(self,report):
            if report.when=="call" or report.outcome!="passed":
                node=report.nodeid.split("/")[-1]
                self.items[node]=report.outcome
        def pytest_collectreport(self, report):
            if report.failed:
                self.items[report.nodeid]="failed"

    r = Results()
    status = pytest.main(["-q","-p","no:cacheprovider","--tb=short",*suites],plugins=[r])
    print("RESULTS",json.dumps(dict(exit=int(status),cases=r.items), sort_keys=True))


def main():
    output={"python": platform.python_version()}
    for kind in ("old","overlay"):
        p = subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),kind], cwd=ROOT,
                           text=True,encoding="utf-8",capture_output=True)
        print(p.stdout, p.stderr)
        p.check_returncode()
        output[kind]=json.loads(p.stdout.split("RESULTS ")[-1].splitlines()[0])
    before,after=(output[k]["cases"] for k in ("old","overlay"))
    output["changed_existing"] = [k for k in before if before[k]!=after.get(k)]
    output["added"] = {k:v for k,v in after.items() if k not in before}
    (HERE/"regressions.json").write_text(json.dumps(output,indent=2,sort_keys=True)+"\n",
                                        encoding="utf-8",newline="\n")
    known = "test_rc_alns_b_v12.py::test_v12_round_modes_and_metadata"
    if (output["changed_existing"] or not output["added"] or
        any(v!="passed" and k!=known for k,v in after.items())):
        raise SystemExit("Regression or missing tests. Inspect regressions.json.")


if __name__=="__main__":
    if len(sys.argv)>1:
        run(sys.argv[1])
    else:
        main()
