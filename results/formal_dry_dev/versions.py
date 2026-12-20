"""Rebuild the v3.1 source manifest from Git objects, independent of checkout EOL."""
import hashlib
import json
import subprocess
from pathlib import Path

D = Path('results/prereg_draft_v3')
NEW = 'd12e858547496bad596377854e0b582b04e471ff'
READER = 'src/gcnalns/data/formal_pools.py'
RUNNER = 'scripts/run_formal.py'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def source(rev, path):
    return digest(subprocess.check_output(['git','show',rev+':'+path]))


def main():
    meta=json.loads((D/'metadata.json').read_bytes())
    old=meta['builder']
    files={p:source(old['revision'],p) for p in old['files']}
    assert files==old['files'] and len(files)==16
    files[READER]=source(NEW,READER)
    fp=digest(json.dumps(files,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
    lock=json.loads(Path('results/formal_dry_dev/lock.json').read_bytes())
    assert lock['identity'][READER]==files[READER]
    assert lock['identity'][RUNNER]==source(NEW,RUNNER)
    obj=dict(builder=dict(original_revision=old['revision'],reader_revision=NEW,files=files,
                          fingerprint=fp), runner=dict(revision=NEW,path=RUNNER,sha256=source(NEW,RUNNER)),
             windows=json.loads(Path('results/formal_dry_dev/windows.json').read_bytes()))
    print(fp)
    (D/'metadata_v3_1.json').write_bytes((json.dumps(obj,indent=2)+'\n').encode())


if __name__=='__main__':
    main()
