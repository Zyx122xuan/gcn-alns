"""No formal pool reads. Compare in-memory train outputs including column order."""
import csv
import hashlib
import json
from pathlib import Path

import pyarrow as pa
from gcnalns.config import load_config
from gcnalns.data.real_inputs import partition, read_pools, CACHE
from gcnalns.data.formal_pools import REGISTERED, _read, read_formal_pools

OUT = Path(__file__).parent
CFG = load_config('config/frozen/rc_alns_v11.yaml')


def audit():
    rows = list(csv.DictReader(open('data/real/alibaba_windows.csv', encoding='utf8')))
    split = partition(CFG)
    def hours(role):
        return set(sum(split[role].values(), []))
    sets = dict(train_val=hours('train') | hours('val'),
                preview={int(r['window']) for r in rows if r['role']=='preview'},
                original=hours('test'), second={140,163,168,145,169,183,174,185,190})
    assert [len(x) for x in sets.values()] == [27,3,9,9]
    assert sets['preview']=={5,57,74} and sets['original']=={141,164,170,147,171,184,175,186,191}
    banned = set.union(*sets.values())
    results, picks = {}, set()
    for tier, val in split['val'].items():
        candidates = sorted(int(r['window']) for r in rows if r['role']=='unused'
            and r['tier']==tier and int(r['window'])>max(val) and int(r['eligible'])>=500
            and min(abs(int(r['window'])-v) for v in banned)>=2)
        if len(candidates)<3:
            raise ValueError((tier,candidates))
        chosen = [candidates[round(k*(len(candidates)-1)/2)] for k in range(3)]
        results[tier] = dict(candidates=candidates,selected=chosen)
        picks.update(chosen)
    assert [results[t]['candidates'] for t in ('low','medium','high')]==[
        [138,143,166],[133,158,159,160,161,180],[177,178,179,181,188]]
    assert all(results[t]['selected']==list(h) for t,h in REGISTERED)
    distances = {k:min(abs(x-y) for x in picks for y in v) for k,v in sets.items()}
    assert len(picks)==9 and not picks & banned and min(distances.values())>=2
    p4=list(csv.DictReader(open('results/real_v1/p4/domains.csv',encoding='utf8')))
    samples={(int(x['window']),int(x['nodes']),x['sample_sha256']) for x in p4}
    assert len(p4)==216 and len(samples)==108
    assert all(int(x['seed'])==42026+int(x['window']) for x in p4)
    assert {(h,n) for h,n,_ in samples}=={(h,n) for h in sets['train_val']|sets['original']
                                          for n in (50,150,500)}
    assert not picks & {h for h,_,_ in samples}
    return dict(tiers=results,distances=distances,intersections={k:sorted(v&picks) for k,v in sets.items()},
                p4_samples=len(samples),p4_overlap=0,adjacent=[[h,h+1] for h in sorted(picks) if h+1 in picks])


def training_variant(windows, role):
    # Only this test adapter maps logical train to P3's physical selected.
    train=partition(CFG)['train']
    allowed={(t,h) for t in train for h in train[t][:1]}
    if role!='train' or any((t,h) not in allowed for t,ws in windows.items() for h in ws):
        raise ValueError('not train')
    pools, manifest = _read(CFG, windows, 'selected', allowed, CACHE)
    for tier,ws in windows.items():
        for h in ws:
            assert h in train[tier] and pools[h].role.eq('selected').all()
    return pools,manifest


def ipc(frame):
    table=pa.Table.from_pandas(frame,preserve_index=True)
    sink=pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as stream:
        stream.write_table(table)
    return sink.getvalue().to_pybytes()


def main():
    result=audit()
    train={t:[v[0]] for t,v in partition(CFG)['train'].items()}
    # Invalid requests fail before cache access. Never submit a formal hour.
    for req,role in [(train,'unused'),(train,'train'),({},'unused'),({'low':[]},'unused')]:
        try:
            read_formal_pools(CFG,req,role=role)
        except ValueError:
            continue
        raise AssertionError('unexpected acceptance')
    a,m=read_pools(CFG,train)
    b,n=training_variant(train,'train')
    assert m==n and list(a)==list(b)
    result['train']={}
    for h in a:
        x,y=ipc(a[h]),ipc(b[h])
        assert x==y and a[h].equals(b[h]) and a[h].machine_id.is_monotonic_increasing
        result['train'][h]=dict(rows=len(a[h]),columns=len(a[h].columns),bytes=len(x),
                                sha256=hashlib.sha256(x).hexdigest())
    print(result)
    (OUT/'windows.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())


if __name__=='__main__':
    main()
