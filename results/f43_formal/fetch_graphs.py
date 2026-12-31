"""Fetch only the 22 preregistered WfInstances objects, verifying bytes before saving."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import time
from urllib.parse import quote
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data/wfinstances"
COMMIT = "9a553f86520289f865b9d35fc64d497a414524c6"
PREREG = "234d74015232ca5e454204002222ea4e18538d5ef9ea6f93c31afb826e4492e7"


def registered():
    text = (HERE / "PREREG_ZH.md").read_bytes()
    assert hashlib.sha256(text).hexdigest() == PREREG and COMMIT.encode() in text
    groups, rows = Counter(), []
    for line in text.decode().splitlines():
        match = re.fullmatch(r"\|(\d+)\|([^|]+)\|(\d+), (\d+)\|([^|]+\.json)\|([a-f0-9]{64})\|", line)
        if match:
            index, name, size, edges, path, digest = match.groups()
            w = int(index)
            rows.append(dict(w=w, g=groups[w], family=name, n=int(size), edges=int(edges),
                             path=path, file=PurePosixPath(path).name, sha256=digest))
            groups[w] += 1
    assert len(rows) == len({r["file"].lower() for r in rows}) == 22
    assert set(groups) == set(range(13)) and sum(r["n"] for r in rows) * 9 == 25596
    return rows


def fetch(row):
    target = RAW / row["file"]
    if not target.exists():
        url = f"https://raw.githubusercontent.com/wfcommons/WfInstances/{COMMIT}/{quote(row['path'])}"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=60) as response:
                    payload = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected source bytes for {row['path']}")
        with target.open("xb") as stream:
            stream.write(payload)
    assert hashlib.sha256(target.read_bytes()).hexdigest() == row["sha256"], target
    return target.name


def main():
    assert __debug__
    rows = registered()
    with ThreadPoolExecutor(max_workers=5) as pool:
        for name in pool.map(fetch, rows):
            print("Verified", name, flush=True)
    path = HERE / "graphs.json"
    if path.exists():
        assert json.loads(path.read_bytes()) == rows
    else:
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
