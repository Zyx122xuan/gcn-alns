"""Resume by receipts. One GPU fit alongside CPU-only Lw, then two v4 arms."""
import subprocess
import sys
import time

from scripts.gcn4_teacher import ROOT, TMP, plan_hash


def run(module,*args):
    return subprocess.Popen([sys.executable,"-u","-m","scripts.gcn4_"+module,*args])


def main():
    assert plan_hash() and __debug__
    if sys.argv[1:]==["await-teacher"]:
        while not (ROOT/"teacher.json").is_file():
            time.sleep(15)
    elif not (ROOT/"teacher.json").exists():
        assert run("teacher").wait()==0
    assert not (ROOT/"STOP.json").exists()
    processes = []
    if not (ROOT/"fit.json").exists():
        assert not (TMP/"fit.started").exists()
        processes.append(run("model"))
    if not (ROOT/"worst.json").exists():
        processes.append(run("run","worst"))
    codes = [p.wait() for p in processes]
    assert not any(codes),codes
    assert run("run","model").wait()==0
    assert run("report").wait()==0


if __name__=="__main__":
    main()
