"""Read-only K checks. Run with python -B -m results.k_dev.verify after committing evidence."""
from results.k_dev.audit import D,f,a,locked
from results.k_dev.frozen import verify
from pathlib import Path
import json
import subprocess

P = Path("results/prereg_draft_v3")
DRAFT = P/"BRIEF_ZH_v3_2.md"
OLD = P/"BRIEF_ZH_v3_1.md"


def manifest():
    files = set(f.git("ls-tree","-r","--name-only","HEAD","--",D.as_posix()).decode().splitlines())
    files.discard((D/"SHA256SUMS").as_posix())
    files.update([f.RUNNER,f.READER,f.CONF.as_posix(),OLD.as_posix(),DRAFT.as_posix(),
                  "results/formal_dry_dev/lock.json","results/frozen_v11/sources.json"])
    files.update(json.loads((D/"variants.json").read_bytes())["files"])
    files.update(json.loads(Path("results/frozen_v11/sources.json").read_bytes()))
    names = sorted(files)
    data = subprocess.check_output(["git","cat-file","--batch"],input="".join(
        "HEAD:"+name+"\n" for name in names).encode())
    pos = 0
    entries = []
    for name in names:
        i = data.index(b"\n",pos)
        _,kind,size = data[pos:i].split()
        assert kind==b"blob"
        pos = i+1+int(size)
        blob = data[i+1:pos]
        assert data[pos]==10
        pos += 1
        raw = Path(name).read_bytes()
        assert raw==blob or (name.endswith((".py",".md")) and raw.replace(b"\r\n",b"\n")==blob),name
        entries.append(f.sha(blob)+"  "+name+"\n")
    assert pos==len(data)
    return "".join(entries).encode()


def main():
    verify()
    locked()
    obj = a.identity()
    assert obj==json.loads((D/"variants.json").read_bytes())
    assert f.git("show","32202437:"+OLD.as_posix())==OLD.read_bytes()
    def block(path):
        text = path.read_text(encoding="utf8")
        return text[text.index("## 4　"):text.index("## 7　")]
    assert block(DRAFT).replace("HFWPF、Full-Proactive、Standard-GA","HFWPF、Standard-GA").replace(
        "附表列十一种","附表列十种")==block(OLD)
    draft = DRAFT.read_text(encoding="utf8")
    assert all(k in draft and v in draft for k,v in obj["files"].items())
    assert all(v in draft for v in f.code_id().values())
    assert f.git("show","d12e8585:"+f.READER)==f.git("show","HEAD:"+f.READER)
    expected = manifest()
    sums = D/"SHA256SUMS"
    assert sums.read_bytes()==expected==f.git("show","HEAD:"+sums.as_posix())
    print(len(expected.splitlines()),"Git SHA-256 checks passed",f.sha(expected))
    print("v3.2",f.file_hash(DRAFT))


if __name__=="__main__":
    main()
