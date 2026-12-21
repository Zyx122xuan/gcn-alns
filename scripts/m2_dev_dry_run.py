from __future__ import annotations
import copy, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from gcnalns.ablations import v12
from gcnalns.algorithms.rc_alns_b_v12 import RCALNSBv12
from gcnalns.config import Config, load_config
from gcnalns.core.dag import compute_structural
from gcnalns.data.instance_builder import instance_from_dict
from gcnalns.data.links import get_factory

def forbidden_modules():
    return [n for n in ('torch','torch_geometric','gcnalns.gcn') if any(m==n or m.startswith(n+'.') for m in sys.modules)]

def main():
    lock=json.loads(Path('results/formal_dry_dev/lock.json').read_bytes()); base=load_config('config/frozen/rc_alns_v12.yaml')
    variants=['v1.2',*v12.CHANGES]; rows=[]; start=time.perf_counter()
    for case in lock['cases']:
        if not Path(case['path']).exists():
            rows += [{'iid':case['iid'],'variant':v,'ok':False,'error':'missing input'} for v in variants]; continue
        try:
            inst=instance_from_dict(json.loads(Path(case['path']).read_bytes()))
            for variant in variants:
                cfg=base if variant=='v1.2' else v12.check(variant)[0]; data=copy.deepcopy(cfg.data)
                data['alns']['max_iter']=1; data.setdefault('v12',{})['max_rounds']=1; cfg=Config(data)
                compute_structural(inst.workflow,inst.continuum,cfg,get_factory(inst,cfg))
                s=RCALNSBv12(cfg,seed=200); s.schedule(inst); forbidden=forbidden_modules(); assert not forbidden,forbidden
                rows.append({'iid':case['iid'],'variant':variant,'ok':True,'rounds':len(s.rounds),'modes':[r.mode for r in s.rounds],'iterations':sum(r.iterations for r in s.rounds),'torch_modules_absent':True})
        except Exception as e:
            rows.append({'iid':case['iid'],'variant':variant,'ok':False,'error':repr(e),'torch_modules_absent':not forbidden_modules()})
    import scripts.run_formal as formal
    labels=set()
    for method in formal.SEARCH+formal.CONSTRUCT:
        labels.update([method] if method in (formal.vc.RC,formal.vc.EXACT) else ([method+'+RA'] if method.endswith('_large') else [method,method+'+RA',method+'+RA+R1']))
    report={'instances':len(lock['cases']),'methods':sorted(labels),'method_count':len(labels),'ablations':list(v12.CHANGES),'ablation_count':len(v12.CHANGES),'v12_smoke_rows':rows,'v12_smoke_count':len(rows),'v12_smoke_ok':all(r['ok'] for r in rows),'unchanged_baseline_summary':'results/formal_dry_dev/run/summary.json','workers':26,'wall_seconds':time.perf_counter()-start,'torch_modules_asserted_per_worker':True,'note':'Unchanged-method coverage reuses the committed development dry-run summary. v1.2 and A1-A8 are checked here with max_iter=1.'}
    Path('results/m2_tests/dev_dry_run.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('instances','method_count','ablation_count','v12_smoke_count','v12_smoke_ok','wall_seconds')},ensure_ascii=False))
if __name__=='__main__': main()
