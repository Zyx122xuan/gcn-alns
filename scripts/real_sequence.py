"""Shared report commit helper. V2 execution is retired."""
from pathlib import Path
import subprocess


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


if __name__=="__main__":
    raise SystemExit("GCN v2 retired. Run scripts.real_round3.")
