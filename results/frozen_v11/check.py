"""Check H against G and F, ignoring only timing and completion order."""
import csv
import json
from identity import OUT, Path, sha, compact, sources


def table(path, keys):
    with path.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    result = {tuple(r[k] for k in keys):
              {k:v for k,v in r.items() if k not in ('A_seconds','B_seconds','speedup')}
              for r in rows}
    assert len(rows)==len(result)
    return result


if __name__ == '__main__':
    for name, keys, n in [('frozen2.csv', ('iid','rep'), 975),
                          ('trajectory.csv', ('iid','method'), 360)]:
        actual = table(OUT/name, keys)
        assert len(actual)==n
        for stage in ('verify_v11_dev','v11_search_dev'):
            expect = table(OUT.parent/stage/name, keys)
            assert actual.keys()==expect.keys()
            for k, row in actual.items():
                assert row==expect[k], (stage, name, k)
            print(name, stage, n)
    assert all(r['v1']==r['v11'] and r['equal']=='True' for r in actual.values())
    assert sum(int(r['records']) for r in actual.values())==493984
    assert json.loads((OUT/'summary.json').read_bytes())['paired']==195
    data = compact(sources())
    assert data==(OUT/'sources.json').read_bytes()
    print('sources',sha(data))
