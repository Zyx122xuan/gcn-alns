"""Planning arithmetic only. No method execution or formal instance materialization."""
import csv
import json
from collections import defaultdict
from statistics import mean, median
from pathlib import Path
import yaml

OUT = Path("results/prereg_draft_v3")
G = Path("results/v11_search_dev")
F = Path("results/verify_v11_dev")
C = Path("results/large_probe_dev")
RC, EX, RA = 'RC-ALNS-B','RA-MOMA-exact','Reactive-Only+RA'
EV = ['Standard-GA','RA-MOMA']
CO = ['HEFT','PEFT','Reactive-Only','Critical-Path Backup','Criticality-Based Hybrid',
      'Reliability-Aware','RECR-D','HFWPF']
N = dict(small=135,real_medium=60,medium60=60)


def read(path):
    with open(path,encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save(name,rows):
    with (OUT/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def jobs(path):
    with path.open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def graph_sizes():
    files=yaml.safe_load(Path('config/frozen/rc_alns_v11.yaml').read_bytes())['real_v1']['protocol']['files']
    tasks={r['file']:int(r['tasks']) for r in read('results/real_v1/dax_summary.csv')
           if r['data_source']=='pegasus_dax'}
    return {g:mean(tasks[f] for f in files[g]) for g in ('small','medium','large')}


def entry(panel,source,method,basis,copies,each,mult=1.,repair=0.):
    h=each*mult*copies/3600
    return dict(panel=panel,source=source,method=method,basis=basis,copies=copies,
                dev_seconds=each,ratio=mult,seconds=each*mult,repair_proxy=repair,
                cpu_h=h,ideal_h=h/26,wall80_h=h/20.8)


def main_rows():
    data=defaultdict(list)
    for job in jobs(G/'panel.jsonl'):
        data[job['group'],job['method']].append((job['job_cpu'],job['n'],job['rows'][-1]['final_cpu']))
    old=defaultdict(list)
    for r in read('results/budget_v2b_dev/combined.csv'):
        old[r['group'],r['method']].append(r)
    sizes=graph_sizes()
    for group,n in N.items():
        dev={'small':135,'real_medium':45,'medium60':60}[group]
        assert all(len(data[group,m])==dev*3 for m in (RC,EX,RA))
        target=dict(small=sizes['small'],real_medium=sizes['medium'],medium60=100)[group]
        adj=target/mean(x[1] for x in data[group,RC])
        def time(m):
            return mean(x[0] for x in data[group,m])
        for m in (RC,EX):
            yield entry('main',group,m,'G',3*n,time(m),adj)
        baseline=group if group!='real_medium' else 'medium60'
        verify=mean(x[2] for x in data[group,RA])
        for m in CO+EV:
            reps=3 if m in EV else 1
            count=(135 if baseline=='small' else 60)*reps
            front=old[baseline,m]
            # Each run pays search once and one final per distinct (not shared) cutoff.
            search=sum(float(x['search_cpu']) for x in front if x['c'] in ('','2.0'))/count
            finals=sum(not x['shared_from_c'] for x in front)/count
            assert sum(x['c'] in ('','2.0') for x in front)==count
            yield entry('main',group,m,'v2b_search_and_G_final',n*reps,search+finals*verify,adj)
            for tail,k in [('+RA','ra_calls'),('+RA+R1','r1_calls')]:
                rows=[x for x in old[baseline,m+tail] if not x['shared_from_c']]
                calls=sum(int(x[k] or 0) for x in rows)/count
                sec=(calls+len(rows)/count)*verify
                basis='v2b_calls_and_G_final'
                if m+tail==RA:
                    # Original construction already charged. Combine both rows to
                    # get exactly G job time plus one raw original final.
                    sec=time(RA)-search
                    assert sec>=0
                    basis='G_less_construction'
                yield entry('main',group,m+tail,basis,n*reps,sec,adj)


def large_rows():
    data=[x for x in jobs(F/'journal.jsonl') if x['scale']=='large']
    assert len(data)==18
    prior=read(C/'estimate_methods.csv')
    for g in ['real','synthetic']:
        for m in (RC,EX,RA):
            group=[x for x in data if x['source']==g and x['method']==m]
            assert len(group)==3
            cpu=mean(x['rows'][-1]['cpu'] for x in group)
            final=mean(sum(t['final_cpu'] for t in (x['rows'][:1] if m==RA else x['rows'])) for x in group)
            yield entry('large',g,m,'F',45,cpu+final)
        calls=[y for x in group for y in x['calls']]
        assert all(not r['partial'] for r in calls)
        v=mean(r['ns'] for r in calls)/1e9
        other=cpu-v*len(calls)/3
        assert other>=0
        for p in prior:
            if p['source']==g and p['mean_calls']:
                repair=v*float(p['mean_calls'])
                sec=other+float(p['oct_proxy'])+repair+final
                yield entry('large',g,p['method'],'C_calls_and_F_verify',45,sec,repair=repair)


def evidence():
    records=read(G/'runs.csv')
    idx={(r['iid'],r['rep'],r['method'],r['c']):r for r in records}
    assert len(idx)==len(records)==6480
    for c in ['0.5','2.0']:
        for g in list(N)+['all']:
            by=defaultdict(list)
            for (i,rep,m,rate),a in idx.items():
                if m!=RC or c!=rate or g not in ('all',a['group']):
                    continue
                b=idx[i,rep,EX,c]
                if a['feasible']==b['feasible']=='True':
                    by[i].append(100*(float(a['cost'])-float(b['cost']))/float(b['cost']))
            yield dict(c=c,source=g,instances=len(by),runs=sum(map(len,by.values())),
                       delta_pct=mean(mean(x) for x in by.values()))


def totals(main,large):
    def total(name,h):
        return dict(case=name,cpu_h=h,ideal_h=h/26,wall80_h=h/20.8)
    yield total('main',sum(r['cpu_h'] for r in main))
    yield total('main_unscaled',sum(r['dev_seconds']*r['copies']/3600 for r in main))
    for n in [3,1]:
        for factor in [1.,0.5,2.]:
            h=sum((r['seconds']+(factor-1)*r['repair_proxy'])*15*
                  (3 if r['method'] in (RC,EX) else n)/3600 for r in large)
            yield total(f'large_{n}_{factor}',h)


def large_info():
    data=[x for x in jobs(F/'journal.jsonl') if x['scale']=='large']
    for g in ['real','synthetic']:
        subset=[x for x in data if x['source']==g]
        full=[t['ns']/1e9 for x in subset for t in x['calls'] if not t['partial']]
        trials=[t['ns']/1e9 for x in subset if x['method']==RA for t in x['calls']]
        base=dict(source=g,full=len(full),median=median(full),ra_calls=len(trials),ra_mean=mean(trials))
        for j,c in enumerate([.1,.5,2.]):
            feasible={m:sum(x['rows'][j]['feasible'] for x in subset if x['method']==m)
                      for m in (RC,EX,RA)}
            gen=[x['rows'][j]['generation'] for x in subset if x['method']==EX]
            yield dict(base,c=c,**feasible,init=sum(k>=0 for k in gen),gens=sorted(gen))


if __name__=='__main__':
    main,large=list(main_rows()),list(large_rows())
    assert len(main)==96 and len(large)==20
    once=[entry('large',x['source'],x['method'],x['basis'],
                45 if x['method'] in (RC,EX) else 15,
                x['dev_seconds'],repair=x['repair_proxy']) for x in large]
    assert sum(x['copies'] for x in once)==420
    save('methods.csv',main+once+[dict(x,panel='large_repeat3') for x in large])
    save('hours.csv',list(totals(main,large)))
    save('exact_cost.csv',list(evidence()))
    save('large_dev.csv',list(large_info()))
    print(graph_sizes())
