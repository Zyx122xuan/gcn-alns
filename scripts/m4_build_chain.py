import json, hashlib, subprocess, sys, tempfile, shutil, os
from pathlib import Path
import pandas as pd
from gcnalns.config import load_config
from gcnalns.data import synthetic
from gcnalns.data.real_inputs import sample_pool, workflow
from gcnalns.data.instance_builder import build_instance, instance_to_dict
from gcnalns.data.formal_pools import _read
from gcnalns.utils.io import save_json

ROOT=Path.cwd(); OUT=ROOT/'results/m4_tests/build_chain'; OUT.mkdir(parents=True,exist_ok=True)
CFG_PATH='config/frozen/rc_alns_v11.yaml'; cfg=load_config(CFG_PATH)
# formal_pools developer-only read path. The three requested training hours are selected P3 rows.
allowed={('low',0),('high',6),('medium',7)}
pools,manifest=_read(cfg, {'low':[0],'high':[6],'medium':[7]}, 'selected', allowed, Path('data/real/alibaba_v2018_machine_windows.parquet'))
lock=json.load(open('results/real_v1/p5/frozen.json',encoding='utf8'))
refs=lock['references']; bounds=lock['bounds']
req=[]
files=['CyberShake_50.xml','Epigenomics_46.xml','Inspiral_50.xml','Montage_50.xml','Sipht_60.xml']
for i,file in enumerate(files):
    tier,h=('low',0) if i<2 else (('high',6) if i<4 else ('medium',7))
    raw,_=workflow(Path('data/raw/pegasus_dax')/file)
    machines=sample_pool(pools[h],50 if i<5 else 50,410000+i,'cluster',5)
    req.append(dict(kind='real_small',name=f'chain_real_small_{i}',raw=raw,machines=machines,scenario='medium',node_options=dict(fd_source='trace1',capacity_mode='hybrid',cap_ref=refs,bounds=bounds)))
filesm=['CyberShake_100.xml','Epigenomics_100.xml','Inspiral_100.xml','Montage_100.xml','Sipht_100.xml']
for i,file in enumerate(filesm):
    tier,h=('low',0) if i<2 else (('high',6) if i<4 else ('medium',7))
    raw,_=workflow(Path('data/raw/pegasus_dax')/file)
    machines=sample_pool(pools[h],150,420000+i,'cluster',5)
    req.append(dict(kind='real_medium',name=f'chain_real_medium_{i}',raw=raw,machines=machines,scenario='medium',node_options=dict(fd_source='trace1',capacity_mode='hybrid',cap_ref=refs,bounds=bounds)))
for i in range(5):
    seed=430000+i
    raw=synthetic.generate_raw_workflow(['Montage','CyberShake','Epigenomics','Inspiral','Sipht'][i],100,seed)
    machines=synthetic.generate_raw_machines(150, cfg['scales']['load_levels']['medium'],seed+10000)
    req.append(dict(kind='synthetic_medium',name=f'chain_synth_medium_{i}',raw=raw,machines=machines,scenario='medium',node_options={}))
json.dump(req,open(OUT/'requests.json','w',encoding='utf8'),ensure_ascii=False,indent=2)

def build(root, outdir):
    env=os.environ.copy(); env['PYTHONPATH']=str(Path(root)/'src')+os.pathsep+str(ROOT/'src')
    code=r'''
import json,sys
from pathlib import Path
from gcnalns.config import load_config
from gcnalns.data.instance_builder import build_instance,instance_to_dict
req=json.load(open(sys.argv[1],encoding='utf8')); out=Path(sys.argv[2]); cfg=load_config(sys.argv[3])
for x in req:
    inst=build_instance(x['raw'],x['machines'],cfg,x['name'],x['scenario'],meta={'kind':x['kind']},node_options=x['node_options'])
    d=instance_to_dict(inst,materialize_links=(x['kind']=='synthetic_medium'),cfg=cfg)
    p=out/(x['name']+'.json'); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
'''
    subprocess.run([sys.executable,'-c',code,str(OUT/'requests.json'),str(outdir),str(ROOT/CFG_PATH)],env=env,cwd=root,check=True)

old=Path(tempfile.mkdtemp(prefix='gcn_m4_old_')); subprocess.run(['git','archive','5ca0755d'],stdout=subprocess.PIPE,check=True)
proc=subprocess.Popen(['git','archive','5ca0755d'],stdout=subprocess.PIPE,cwd=ROOT); subprocess.run(['tar','-xf','-'],stdin=proc.stdout,cwd=old,check=True); proc.wait()
newdir=OUT/'head'; olddir=OUT/'old'; shutil.rmtree(newdir,ignore_errors=True); shutil.rmtree(olddir,ignore_errors=True)
build(ROOT,newdir); build(old,olddir)
rows=[]
for x in req:
    a=(newdir/(x['name']+'.json')).read_bytes(); b=(olddir/(x['name']+'.json')).read_bytes()
    rows.append(dict(name=x['name'],kind=x['kind'],head_sha256=hashlib.sha256(a).hexdigest(),old_sha256=hashlib.sha256(b).hexdigest(),bytes_equal=a==b,head_bytes=len(a),old_bytes=len(b)))
result={'old_commit':'5ca0755d','head_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'hours':[0,6,7],'instances':rows,'all_equal':all(x['bytes_equal'] for x in rows),'old_tree':str(old)}
(OUT/'compare.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'all_equal':result['all_equal'],'counts':{k:sum(x['kind']==k for x in rows) for k in sorted(set(x['kind'] for x in rows))}},ensure_ascii=False))
if not result['all_equal']: raise SystemExit(3)
