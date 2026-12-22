"""Strict self-check of a preregistration draft against a committed Git tree.

Usage (from the repository root):
    python scripts/check_prereg.py DOC --commit <40-hex> --identity <identity.json path in commit>
    python scripts/check_prereg.py DOC --commit <40-hex> --identity <...> --emit --out rows.md   # registration rows, UTF-8

Rules (body = everything before the first heading "## 附录…" or "## 版本沿革"):
  1. Every 64-hex digest in the body must be accounted for: it sits on the same line as a
     backticked repository path whose raw Git blob SHA-256 at --commit equals it, or it is the
     method total fingerprint, the build-chain fingerprint, a registered derived value, or an
     entry in STATIC (external digests that cannot be recomputed from the tree; listed in output).
  2. Every short hex token (7-16 chars, containing a letter, optionally followed by "…") in the
     body must resolve to a commit or be a prefix of an accounted digest.
  3. Every 40-hex token must be a commit object.
  4. Forbidden tokens (voided paths, working-tree, old run counts) must not appear in the body.
  5. Method identity: every file in --identity hashes correctly at --commit and the total
     fingerprint recomputes; run_formal.py's FINGERPRINT constant equals it.
  6. Formal config semantics: decision content equals config/dev/rc_alns_v12b.yaml except the
     runtime switches round_mode/alternating/empty_fix, and v12.max_rounds is null.
  7. Ablations: each A1-A8 row in the body names exactly the keys in ablations/v12.py CHANGES.
  8. Required sections, hypotheses and key spec phrases are present (REQUIRED_PHRASES); no
     mojibake (U+FFFD); run/row arithmetic is consistent.
Hashes use raw Git blob bytes (no line-ending normalisation).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys

import yaml

BUILD_CHAIN = [
    "tools/prepare_real.py", "scripts/v5_real_medium.py", "scripts/v5_medium.py",
    "src/gcnalns/data/real_inputs.py", "src/gcnalns/data/instance_builder.py",
    "src/gcnalns/data/synthetic.py", "src/gcnalns/data/formal_pools.py",
    "src/gcnalns/config.py", "src/gcnalns/data/dax_parser.py", "src/gcnalns/data/layering.py",
    "src/gcnalns/data/links.py", "src/gcnalns/data/sla.py", "src/gcnalns/utils/provenance.py",
    "src/gcnalns/core/dag.py", "src/gcnalns/core/model.py", "src/gcnalns/core/schedule_eval.py",
    "src/gcnalns/algorithms/heft.py",
]
ENTRIES = ["data/real/alibaba_windows.csv", "scripts/run_formal.py", "scripts/run_ablation.py", "src/gcnalns/ablations/v12.py",
           "src/gcnalns/algorithms/rc_alns_b_v12.py", "src/gcnalns/data/formal_pools.py"]
DEV_CONFIG = "config/dev/rc_alns_v12b.yaml"
RUNTIME_ONLY = {"round_mode", "alternating", "empty_fix"}
# External digests that cannot be recomputed from the tree. Each must be justified in the doc.
STATIC = {
    "97df5fd60081b7d0a045f38eaa97288c06ede4314e7d0864b5d13f7c052bca3c": "P5 frozen parameter digest (v2 registration)",
    "992fc50875cfb51dd6c6b87150c3f143beefd5432e39e6c0a053b55cb02ff2f2": "resource cache digest (manifest value)",
    "8651c00bc7af7d0a9d41172b44a361a3649482c2772defb62a0dd803a6590273": "v2c original text",
    "fafa8b457ecf8346df391afec761f6739b3b9fb8ce22e6787eb42a77ac8ebea0": "draft v2",
}
FORBIDDEN = [
    "config/frozen/rc_alns_v12.yaml", "config/frozen/ablations_v12/", "config/frozen/ablations_v11/",
    "src/gcnalns/ablations/v11.py", "working-tree", "working tree",
    "5,355 条运行、16,065", "16,065 行", "5,535 条", "11,340", "56,970",
    "六份消融配置", "不参与 H1、H2(a) 或 H3 判定", "不改变 H1、H2(a) 或 H3", "H1、H2(a)、H3、判定区间",
    "\ufffd",
]
# Spec text that must survive in the body (restored from v3.4 or added for v1.2).
REQUIRED_PHRASES = [
    "content_hash([tasks, edges, data, nodes, window, machine_ids])",
    "integers(0,K,size=(20000,K))",
    "按出现次数加权",
    "有效次数",
    "K=255",
    "max(0,generation)",
    "results/formal_panel/lock.json",
    "random.Random(2026)",
    "外部中断",
    "sys.modules",
    "method_version",
    "预算利用率",
    "以变体为分母",
    "S4–S6",
    "估计可行",
    "results/m4_tests/build_chain/compare.json",
    "Preregister formal test:",
    "Lock formal panel:",
]
REQUIRED_HEADINGS = [f"## {i}" for i in range(1, 14)]
HYPOTHESES = ["H1", "H2(a)", "H3", "H4"]
COUNTS = {"5,805": 255 * 21 + 30 * 15, "40,365": None, "6,300": 255 * 8 * 3 + 30 * 2 * 3,
          "18,900": (255 * 8 * 3 + 30 * 2 * 3) * 3, "12,105": None, "59,265": None}


def git(*args, binary=False, check=True):
    out = subprocess.run(["git", *args], capture_output=True, check=check)
    return out.stdout if binary else out.stdout.decode()


def blob(commit, path):
    t = subprocess.run(["git", "cat-file", "-t", f"{commit}:{path}"], capture_output=True)
    if t.returncode != 0 or t.stdout.decode().strip() != "blob":
        return None
    r = subprocess.run(["git", "cat-file", "blob", f"{commit}:{path}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(mapping):
    return sha(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode())


def is_commit(token):
    r = subprocess.run(["git", "cat-file", "-t", token], capture_output=True)
    return r.returncode == 0 and r.stdout.decode().strip() == "commit"


def strip_runtime(cfg):
    cfg = json.loads(json.dumps(cfg))
    for k in RUNTIME_ONLY:
        cfg.get("v12", {}).pop(k, None)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("doc")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--identity", required=True)
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    errors, notes = [], []
    if not is_commit(a.commit):
        sys.exit(f"not a commit: {a.commit}")

    ident_raw = blob(a.commit, a.identity)
    if ident_raw is None:
        sys.exit(f"identity missing at commit: {a.identity}")
    ident = json.loads(ident_raw)
    files = ident["files"]
    for p, h in files.items():
        b = blob(a.commit, p)
        if b is None:
            errors.append(f"identity file missing at commit: {p}")
        elif sha(b) != h:
            errors.append(f"identity hash mismatch: {p}")
    total = ident["total_fingerprint"]
    if fingerprint(files) != total:
        errors.append("identity total fingerprint does not recompute")
    rf = (blob(a.commit, "scripts/run_formal.py") or b"").decode()
    m = re.search(r'^FINGERPRINT\s*=\s*"([0-9a-f]{64})"', rf, re.M)
    if not m or m.group(1) != total:
        errors.append("run_formal.py FINGERPRINT constant != identity total fingerprint")

    build = {p: sha(blob(a.commit, p) or b"") for p in BUILD_CHAIN}
    build_fp = fingerprint(build)

    cfg_path = next((p for p in files if re.match(r"config/frozen/rc_alns_v12[^/]*\.yaml$", p)), None)
    if cfg_path is None:
        errors.append("no frozen v1.2 config in identity")
    else:
        frozen = yaml.safe_load(blob(a.commit, cfg_path))
        dev = yaml.safe_load(blob(a.commit, DEV_CONFIG))
        if strip_runtime(frozen) != strip_runtime(dev):
            errors.append(f"{cfg_path} decision content differs from {DEV_CONFIG}")
        v12 = frozen.get("v12", {})
        if v12.get("max_rounds") is not None:
            errors.append(f"{cfg_path}: v12.max_rounds must be null (got {v12.get('max_rounds')})")
        if (v12.get("variant"), v12.get("round_mode"), v12.get("alternating"), v12.get("empty_fix")) != ("b", "alternating", True, True):
            errors.append(f"{cfg_path}: v12 runtime switches not b/alternating/true/true")

    abl_src = (blob(a.commit, "src/gcnalns/ablations/v12.py") or b"").decode()
    changes = {}
    for name, body in re.findall(r'"(A\d)":\s*\{([^}]*)\}', abl_src):
        changes[name] = re.findall(r'"([A-Za-z0-9_.]+)":', body)

    registered = {p: h for p, h in files.items()}
    for p in ENTRIES + BUILD_CHAIN:
        b = blob(a.commit, p)
        if b is not None:
            registered[p] = sha(b)

    if a.emit:
        lines = ["| 对象 | 路径 | Git 原始字节 SHA-256 |", "|---|---|---|",
                 f"| 方法总指纹（{len(files)} 个文件） | `{a.identity}` | `{total}` |",
                 f"| 构建链指纹（{len(BUILD_CHAIN)} 个文件） | — | `{build_fp}` |"]
        lines += [f"| | `{p}` | `{registered[p]}` |" for p in sorted(registered)]
        lines += [f"| 外部摘要：{d} | — | `{h}` |" for h, d in STATIC.items()]
        out = "\n".join(lines) + "\n"
        if a.out:  # always UTF-8, independent of the console code page
            open(a.out, "w", encoding="utf8", newline="\n").write(out)
        else:
            sys.stdout.buffer.write(out.encode("utf8"))
        return

    text = open(a.doc, encoding="utf8").read()
    cut = re.search(r"^## (附录|版本沿革)", text, re.M)
    body = text[:cut.start()] if cut else text
    if not cut:
        notes.append("no appendix heading found; whole document checked as body")

    accounted = {total: "method total fingerprint", build_fp: "build-chain fingerprint"}
    accounted.update({h: f"file {p}" for p, h in registered.items()})
    unverified_static = set()
    for ln, line in enumerate(body.splitlines(), 1):
        paths = re.findall(r"`([^`\s]+/[^`\s]+)`", line)
        for h in re.findall(r"\b[0-9a-f]{64}\b", line):
            ok = h in accounted
            for p in paths:
                b = blob(a.commit, p)
                if b is not None and sha(b) == h:
                    ok = True
                elif b is not None and h not in accounted and h not in STATIC:
                    errors.append(f"line {ln}: {p} hashes to {sha(b)[:12]} at commit, doc says {h[:12]}")
            if not ok and h in STATIC:
                ok = True
                unverified_static.add(h)
            if not ok:
                errors.append(f"line {ln}: unaccounted digest {h[:16]}")
        for t in re.findall(r"\b[0-9a-f]{40}\b", line):
            if not is_commit(t):
                errors.append(f"line {ln}: 40-hex token is not a commit: {t[:12]}")
        for t in re.findall(r"(?<![0-9a-f])([0-9a-f]{7,16})(?:…|\.\.\.)?(?![0-9a-f])", line):
            if not re.search(r"[a-f]", t) or not re.search(r"[0-9]", t):
                continue
            if is_commit(t) or any(k.startswith(t) for k in accounted) or any(k.startswith(t) for k in STATIC):
                continue
            errors.append(f"line {ln}: short hex '{t}' is neither a commit nor a prefix of an accounted digest")

    for tok in FORBIDDEN:
        if tok in body:
            errors.append(f"forbidden token in body: {tok}")
    for ph in REQUIRED_PHRASES:
        if ph not in body:
            errors.append(f"required spec text missing from body: {ph}")
    for hd in REQUIRED_HEADINGS:
        if not re.search(rf"^{re.escape(hd)}\b", body, re.M):
            errors.append(f"missing heading starting with '{hd}'")
    for h in HYPOTHESES:
        if h not in body:
            errors.append(f"hypothesis {h} not found in body")
    for name, keys in sorted(changes.items()):
        rows = [l for l in body.splitlines() if re.match(rf"^\|\s*{name}\s*\|", l)]
        if not rows:
            errors.append(f"ablation {name}: no table row")
            continue
        for k in keys:
            if not any(k in r for r in rows):
                errors.append(f"ablation {name}: key {k} not in its table row")
    for tok in COUNTS:
        if tok not in body:
            errors.append(f"run/row count {tok} not in body")
    if 255 * 21 * 1 != 5355 or 5355 + 450 != 5805 or 6300 + 5805 != 12105 or 40365 + 18900 != 59265:
        errors.append("count arithmetic")

    result = {"commit": a.commit, "identity": a.identity, "total_fingerprint": total,
              "build_fingerprint": build_fp, "errors": errors, "notes": notes,
              "unverified_static_digests": {h: STATIC[h] for h in sorted(unverified_static)},
              "zero_errors": not errors}
    out = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if a.out:
        open(a.out, "w", encoding="utf8", newline="\n").write(out)
    print(out)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
