"""Hash source blobs at the merged revision. Run at the repository root."""
import hashlib
import json
import subprocess
from pathlib import Path

REV = '24f8f90b26bde2a3bbac327ad6e8d2312a86e23b'
OUT = Path('results/frozen_v11')


def git(*args):
    return subprocess.check_output(['git', *args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compact(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()


def sources():
    root = 'src/gcnalns/'
    names = git('ls-tree', '-r', '--name-only', REV, *(root+d for d in
                ('algorithms', 'core', 'reproductions'))).decode().splitlines()
    names = [n for n in names if n.endswith('.py') and not n.endswith('/gcn_alns.py')]
    names.extend(root+f+'.py' for f in """
      __init__ config data/__init__ data/links data/instance_builder data/layering data/sla
      data/synthetic utils/__init__ utils/io utils/provenance utils/seeding eval/__init__
      eval/metrics experiments/__init__ experiments/budget_panel experiments/budget_rc
      experiments/run_budget_v2 experiments/run_budget_v2b experiments/run_budget_v2c
    """.split())
    names.extend(['results/large_probe_dev/probe.py', 'results/v11_search_dev/panel_run.py'])
    assert len(names)==len(set(names))
    return {name: sha(git('show', REV+':'+name)) for name in sorted(names)}


if __name__ == '__main__':
    files = sources()
    raw = compact(files)
    path = OUT / 'sources.json'
    if path.exists():
        assert raw == path.read_bytes()
    else:
        path.write_bytes(raw)
    print(len(files), sha(raw))
