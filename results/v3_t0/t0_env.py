"""Process-local overlay for auditing the Task T zip against 3058896a.
Import before gcnalns. Only audited, named members are extracted to a temp dir.
No source, installed package or Git state is modified.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from hashlib import sha256
import json
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ZIP = Path(os.environ.get("T0_ZIP", "D:/zyx/temp/v3/任务T代码包.zip"))
for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"


def require(test, message):
    if not test:
        raise RuntimeError(message)


def digest(data):
    return sha256(data).hexdigest()


def save(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                             encoding="utf-8", newline="\n")


ZIP_SHA = digest(ZIP.read_bytes())
require(ZIP_SHA == "27453753e2355552aa3ccfafb6423209ac00e541217ab43a8e4b6d20ff4352b7", "zip hash")
require(not any(x in sys.modules for x in ("gcnalns.core.recovery", "gcnalns.algorithms.rc_alns_v3")),
        "load t0_env first")
_tmp = TemporaryDirectory(prefix="t0_review_")
OVERLAY = Path(_tmp.name)
member_names = {"recovery_opt_in.patch", "src/gcnalns/core/recovery_ct.py",
                "src/gcnalns/algorithms/rc_alns_v3.py", "results/v3_dev/seen.json",
                "tests/test_recovery_ct.py"}
with ZipFile(ZIP) as z:
    manifest = {p.removeprefix("./"):h for h,p in
                (line.split() for line in z.read("SHA256SUMS").decode().splitlines())}
    require(set(manifest) == member_names, "unexpected manifest")
    for name in sorted(member_names):
        raw = z.read(name)
        require(digest(raw)==manifest[name], name)
        loc = OVERLAY / name
        loc.parent.mkdir(exist_ok=True, parents=True)
        loc.write_bytes(raw)

SEEN = json.loads((OVERLAY / "results/v3_dev/seen.json").read_bytes())
REC = "src/gcnalns/core/recovery.py"
original = (ROOT / REC).read_bytes().replace(b"\r\n", b"\n")
(OVERLAY / REC).write_bytes(original)
subprocess.run(["git", "apply", "--whitespace=nowarn", "recovery_opt_in.patch"],
               cwd=OVERLAY, check=True)
require((OVERLAY / REC).read_bytes()!=original, "patch not applied")
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import gcnalns.core
import gcnalns.algorithms
for pkg in (gcnalns.core, gcnalns.algorithms):
    pkg.__path__.insert(0, str(OVERLAY / "src" / pkg.__name__.replace(".", "/")))
from gcnalns.core import recovery, recovery_ct
from gcnalns.algorithms import rc_alns_v3
for mod in (recovery, recovery_ct, rc_alns_v3):
    require(Path(mod.__file__).is_relative_to(OVERLAY), mod.__name__)
if __name__ == "__main__":
    print("T0 overlay verified", ZIP_SHA, len(SEEN), digest((OVERLAY / REC).read_bytes()))
