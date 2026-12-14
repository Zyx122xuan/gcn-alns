"""Run the approved real_v1 stages in order. No code path here runs past the three probes."""
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import write_manifest,code_version,file_hash
from scripts.real_teacher import ROOT,WORKERS
from scripts.expand_real_teacher import V2,MODEL,PROTOCOL2
from scripts.real_studies import STAGES,BRIEFS,run_stage


def commit(phase,stage,files):
    # Never include the index or files outside the current phase's reports.
    paths=[p.as_posix() for p in files]
    subprocess.run(["git","add","--",*paths],check=True)
    changed=subprocess.run(["git","diff","--cached","--quiet","--",*paths]).returncode
    if changed==1:
        subprocess.run(["git","commit","-m",phase+": Record "+stage+" results and remaining time","--",*paths],
                       check=True)
    elif changed:
        raise RuntimeError("Git status failed")


def wait_for_selection():
    import psutil
    from scripts.select_real_v2 import choose,VAL
    from gcnalns.data.protocol import load_protocol
    from gcnalns.experiments.runner import _check_test_model
    state=dict(stage="P6-v2",workers=WORKERS,pid=os.getpid(),started=time.time())
    status=ROOT/"logs/status2.json"
    write_manifest(dict(**state,status="teacher"),status)
    if not (V2/"teacher.json").exists():
        for proc in psutil.process_iter(["name"]):
            if proc.info["name"]!="python.exe":
                continue
            try:
                if ("scripts.expand_real_teacher" in proc.cmdline() and
                        Path(proc.cwd()).resolve()==Path.cwd().resolve()):
                    while proc.is_running() and not (V2/"teacher.json").exists():
                        time.sleep(10)
                    break
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                continue
    if not (V2/"teacher.json").exists():
        subprocess.run([sys.executable,"-u","-m","scripts.expand_real_teacher"],check=True)
    write_manifest(dict(**state,status="training_and_validation"),status)
    subprocess.run([sys.executable,"-u","-m","scripts.select_real_v2"],check=True)
    selection=load_json(V2/"selection.json")
    best=choose(selection["results"])
    if (best["mode"]!=selection["selected"] or best["w6"]!=selection["w6"]
            or best["passed"]!=selection["passed"] or selection["n"]!=270
            or file_hash(MODEL)!=selection["model_sha256"]
            or file_hash(V2/"selected.yaml")!=selection["selected_config_sha256"]):
        raise RuntimeError("Incomplete or inconsistent freeze")
    for r in selection["results"]:
        if file_hash(VAL/"raw_json"/(r["tag"]+".json"))!=r["raw_sha256"]:
            raise RuntimeError("Validation artifact changed")
    # Test instances are first opened here, after the single validation selection.
    protocol=load_protocol(PROTOCOL2)
    if protocol["sha256"]!=selection["protocol_sha256"]:
        raise ValueError("Changed protocol")
    _check_test_model(MODEL,protocol)
    files=[V2/x for x in ("teacher.json","a2_on_training.json","a2_off_training.json",
                           "a2_on.pt.provenance.json","a2_off.pt.provenance.json",
                           "gcn_model.pt.provenance.json","selected.yaml","selection.json","REPORT_ZH.md")]
    files.extend(V2/(r["tag"]+".json") for r in selection["results"])
    commit("P6-v2","one-round validation selection",files)


def run():
    expected=load_json(V2/"selection.json")["code_sha256"]
    status=ROOT/"logs"/"status2.json"
    for stage in STAGES:
        if code_version()["sha256"]!=expected:
            raise ValueError("Source changed during experiment")
        state=dict(stage=stage,started=time.time(),pid=os.getpid(),workers=WORKERS)
        write_manifest(dict(**state,status="running"),status)
        try:
            run_stage(stage)
            commit("P7",stage,[BRIEFS/(stage+ext) for ext in (".json",".md",".csv")])
        except Exception:
            write_manifest(dict(**state,status="failed",error=traceback.format_exc()),status)
            raise
    write_manifest(dict(**state,status="paused_after_three_probes",
                        report=str(BRIEFS/"probe.md"),finished=time.time()),status)
    print("PAUSED after three probes. Confirmation required.",flush=True)


if __name__=="__main__":
    import msvcrt
    (ROOT/"logs").mkdir(parents=True,exist_ok=True)
    with (ROOT/"sequence.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        print("Sequence started",os.getpid(),flush=True)
        try:
            wait_for_selection()
        except Exception:
            write_manifest(dict(stage="P6-v2",pid=os.getpid(),status="failed",
                                error=traceback.format_exc()),ROOT/"logs/status2.json")
            raise
        run()
