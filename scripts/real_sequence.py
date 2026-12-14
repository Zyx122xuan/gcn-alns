"""Run the approved real_v1 stages in order. No code path here runs past the three probes."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

from gcnalns.utils.io import load_json
from gcnalns.utils.provenance import write_manifest,code_version,file_hash
from scripts.real_teacher import ROOT,P6,WORKERS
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


def wait_for_selection(pid):
    import psutil
    prepared=[Path(s) for s in (
        ".gitignore","src/gcnalns/eval/metrics.py","src/gcnalns/experiments/runner.py",
        "tools/diagnose_real_sla.py","tests/test_real_pipeline.py","scripts/real_teacher.py",
        "scripts/real_learn.py","scripts/real_sequence.py","scripts/real_studies.py",
        "scripts/real_recovery.py","results/real_v1/PROGRESS_ZH.md",
        "results/real_v1/models/a2_off.pt.provenance.json","results/real_v1/models/a2_on.pt.provenance.json")]
    prepared.extend(P6/s for s in ("a2_on.yaml","a2_off.yaml","a2_off_training.json","a2_on_training.json",
                     "teacher.json","PLAN_ZH.md","LIMITATIONS_ZH.md","DIAGNOSIS_ZH.md",
                     "diagnosis/decision.json","diagnosis/reasons.csv","diagnosis/validation.csv"))
    initial={p:file_hash(p) for p in prepared}
    status=ROOT/"logs"/"status.json"
    write_manifest(dict(stage="P6",status="waiting_for_selection",workers=WORKERS,
                        pid=os.getpid(),learning_process=pid),status)
    if pid and psutil.pid_exists(pid):
        current=psutil.Process(pid)
        if "scripts.real_learn" not in current.cmdline():
            raise RuntimeError("Unexpected learning process")
        while current.is_running() and not (P6/"selection.json").exists():
            time.sleep(15)
    if not (P6/"selection.json").exists():
        # A single restart after a session disconnect can reuse the per-run journal.
        subprocess.run([sys.executable,"-u","-m","scripts.real_learn"],check=True)
    selection=load_json(P6/"selection.json")
    if selection["n"]!=270:
        raise ValueError("Incomplete validation")
    if any(file_hash(p)!=digest for p,digest in initial.items()):
        raise ValueError("Prepared files changed during validation")
    if not (BRIEFS/"main.json").exists():
        commit("P6","validation selection",prepared+[P6/"selection.json",P6/"REPORT_ZH.md",
                                                     ROOT/"gcn_model.pt.provenance.json"])


def run():
    expected=load_json(P6/"selection.json")["code_sha256"]
    status=ROOT/"logs"/"status.json"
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
    parser=argparse.ArgumentParser()
    parser.add_argument("--learning-pid",type=int)
    args=parser.parse_args()
    (ROOT/"logs").mkdir(parents=True,exist_ok=True)
    with (ROOT/"sequence.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        print("Sequence started",os.getpid(),flush=True)
        wait_for_selection(args.learning_pid)
        run()
