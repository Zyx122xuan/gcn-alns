"""Read public hour metadata, P4 development diagnostics and seed declarations only.
No panel enumeration, sampling, solver imports or resource pool access.
"""
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import yaml

OUT = Path('results/prereg_draft_v3')
REV = '24f8f90b26bde2a3bbac327ad6e8d2312a86e23b'
BUILD = '5ca0755d0af939d2d323ab09bdec8d072246367e'


def rows(name):
    with open(name, encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def blob(*args):
    return subprocess.check_output(['git', *args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def windows():
    data = rows('data/real/alibaba_windows.csv')
    assert len(data)==len({r['window'] for r in data})==192
    cfg = yaml.safe_load(Path('config/default.yaml').read_bytes())['real_v1']
    assert cfg['protocol']['windows']==dict(train=6,val=3,test=3)
    assert cfg['domain_audit']['seed']==42026
    old = [141,164,170,147,171,184,175,186,191]
    second = [140,163,168,145,169,183,174,185,190]  # supplied exclusion metadata
    preview = sorted(int(x['window']) for x in data if x['role']=='preview')
    assert preview==[5,57,74]
    tiers = ['low','medium','high']
    selected = {t:sorted(int(x['window']) for x in data if x['role']=='selected'
                         and x['tier']==t) for t in tiers}
    assert all(len(a)==12 for a in selected.values())
    assert sum([a[9:] for a in selected.values()],[])==old
    assert [a[8] for a in selected.values()]==[136,131,156]
    dev = sum([a[:9] for a in selected.values()],[])
    excluded = dict(train_val=dev, preview=preview, original=old, test2=second)
    blocked = set(sum(excluded.values(),[]))
    assert len(blocked)==48
    audit, chosen = {}, set()
    for t in tiers:
        after = selected[t][8]
        cand = sorted(int(r['window']) for r in data if r['tier']==t and
                      r['role']=='unused' and int(r['eligible'])>=500 and
                      int(r['window'])>after and int(r['window']) not in blocked)
        m = len(cand)
        if m<3:
            raise ValueError((t,cand))
        take = [cand[round(k*(m-1)/2)] for k in range(3)]
        audit[t] = dict(last_val=after, candidates=cand, chosen=take)
        chosen.update(take)
    assert len(chosen)==9 and not chosen&blocked
    p4 = rows('results/real_v1/p4/domains.csv')
    samples = set()
    for row in p4:
        h = int(row['window'])
        assert int(row['seed'])==42026+h and len(row['sample_sha256'])==64
        samples.add((h,int(row['nodes']),row['sample_sha256']))
    assert len(samples)==108 and len(p4)==216
    assert {(h,n) for h,n,_ in samples}=={(h,n) for h in dev+old for n in (50,150,500)}
    assert not chosen & {h for h,n,s in samples}
    return dict(tiers=audit, exclusions=excluded,
                intersection={k:sorted(chosen&set(v)) for k,v in excluded.items()},
                p4_rows=len(p4),p4_samples=len(samples),p4_overlaps=0)


def seeds():
    # Reserve complete intervals, including gaps between the earlier fixed bases.
    ranges = [[101000000,101000064],[102000000,102000059],[103000000,103000059],
              [104000000,104000014],[105000000,105000014],[106000000,106000014]]
    assert all(a<=b<c for (a,b),(c,d) in zip(ranges,ranges[1:]))
    assert 6000000 < ranges[0][0] and ranges[-1][1]<2**31
    # Fixed construction constants in documented source, including underscore spellings.
    dirs = ['config','src/gcnalns/data','scripts','tools','results/prereg_draft_v2',
            'results/large_probe_dev','results/scale_diag_dev','results/verify_v11_dev',
            'results/v11_search_dev','results/budget_v2_dev','results/budget_v2b_dev',
            'results/budget_v2c_real_medium_dev']
    paths = blob('ls-tree','-r','--name-only',REV,*dirs).decode().splitlines()
    paths = [p for p in paths if (p.endswith(('.yaml','.yml','.py')) or p.endswith('/BRIEF_ZH.md'))
             and not re.search('gcn|teacher|learn|round3|independent|training|model|removal|runner3|sequence',
                               p.replace('src/gcnalns/','').lower())]
    paths += ['results/large_probe_dev/panel.csv','results/v11_search_dev/panel.csv',
              'results/budget_v2c_real_medium_dev/exclude_real_medium.csv']
    paths.extend(json.loads(Path('results/frozen_v11/sources.json').read_bytes()))
    assert not any('sealed' in p or '/test' in p for p in paths)
    known = [2026,12026,32026,42026,52026,850000,2100000,2200000,3100000,
             4000000,4100000,5100000,5200000,5300000,5400000,5500000,5600000]
    seen = set()
    files = {}
    for p in sorted(set(paths)):
        raw = blob('show',REV+':'+p)
        files[p]=sha(raw)
        values = {int(i.replace('_','')) for i in re.findall(
            r'(?<![a-zA-Z0-9_])\d(?:_?\d){3,10}(?![a-zA-Z0-9_])',raw.decode('utf8'))}
        seen.update(values)
        for a,b in ranges:
            assert not any(a<=i<=b for i in values),p
    assert not set(known)-seen, set(known)-seen
    return dict(ranges=ranges,existing_bases_or_offsets=known,source=REV,
                direct_hits=0,files=files)


def build_hashes():
    paths = ['tools/prepare_real.py','scripts/v5_real_medium.py','scripts/v5_medium.py']
    paths.extend('src/gcnalns/'+s+'.py' for s in
        'data/real_inputs data/instance_builder data/synthetic config data/dax_parser data/layering data/links data/sla utils/provenance core/dag core/model core/schedule_eval algorithms/heft'.split())
    files = {p:sha(blob('show',BUILD+':'+p)) for p in sorted(paths)}
    assert len(files)==16
    return dict(revision=BUILD,files=files,
                fingerprint=sha(json.dumps(files,sort_keys=True,separators=(',',':')).encode()))


if __name__=='__main__':
    obj = dict(windows=windows(), seeds=seeds(), builder=build_hashes())
    print(obj['windows']['tiers'],len(obj['seeds']['files']),obj['builder']['fingerprint'])
    (OUT/'metadata.json').write_bytes((json.dumps(obj,indent=2)+'\n').encode())
