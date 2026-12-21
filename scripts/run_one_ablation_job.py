from pathlib import Path
import json,gzip,sys,time,os,traceback
from scripts import run_ablation
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/formal_dry_dev_r2/ablation/retry_jobs'; OUT.mkdir(parents=True,exist_ok=True)
idx=int(sys.argv[1]); jobs=json.loads((ROOT/'results/formal_dry_dev_r2/ablation/dispatch.json').read_text())['jobs']; job=jobs[idx]
base=OUT/f'{idx:05d}'
def mark(name,**extra):
    (base.with_suffix('.'+name)).write_text(json.dumps(dict(index=idx,method=job['base'],iid=job['case']['iid'],offset=job['offset'],pid=os.getpid(),**extra),ensure_ascii=False)+'\n',encoding='utf8')
mark('started',time=time.time())
t=time.perf_counter()
try:
    obj=dict(ok=True,**run_ablation.trajectory(job)); obj.update(index=idx,attempt=2,pid=os.getpid(),job_wall=time.perf_counter()-t)
    with gzip.open(base.with_suffix('.json.gz'),'wt',encoding='utf8') as f: json.dump(obj,f,ensure_ascii=False)
    mark('done',wall=obj['job_wall'],rows=len(obj.get('rows',[])))
except BaseException as e:
    mark('failed',wall=time.perf_counter()-t,error=repr(e),trace=traceback.format_exc())
    raise
