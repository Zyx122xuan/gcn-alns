"""Audit all six arms before any outcome analysis. Bootstrap whole parent instances."""
from itertools import product
import numpy as np
import pandas as pd

from scripts.gcn4_run import (ROOT, STAGES, old, BASE, C, L, V4, INSERT, LW, manifest, dest,
                              check, file_hash, content_hash, load_json, write_manifest)
from scripts.ccr_stats import PARTS, W, KEY, LABEL, NAMES
from scripts.v5_prune_report import bootstrap
from scripts.v5_prune_tables import ci, fmt, table
from scripts.v5_supplement_report import operator

V3 = "P2+L(v3)"
ARMS = [BASE,V3,C,LW,INSERT,V4]
CONTRASTS = [(V4,LW),(INSERT,BASE),(V4,BASE),(V3,BASE),(C,BASE),(LW,BASE),(V4,V3),(V4,C),(LW,C)]
GROUPS = list(product(old.GROUPS,old.TAGS))


def verify():
    assert __debug__ and not (ROOT/"STOP.json").exists()
    es = old.inputs()
    hist = pd.read_csv(old.ROOT/"runs.csv",float_precision="round_trip")
    hist = hist[hist.method.isin([BASE,L,C])].copy()
    hist["method"] = hist.method.replace({L:V3})
    assert len(hist)==8775
    refs = load_json(old.ROOT/"reuse.json")["files"]
    fresh = []
    elapsed = {}
    for stage,methods in STAGES.items():
        done = load_json(ROOT/(stage+".json"))
        assert done["meta"]==manifest(stage,es)
        digest = content_hash(done["meta"])
        elapsed[stage] = done["seconds"]
        n = 0
        assert len(done["files"])==2925*len(methods)
        for e in es:
            for r in range(5):
                prev = old.get_pack(old.trace_file(e,r),refs)
                for m in methods:
                    pack = old.get_pack(dest(e,r,m),done["files"])
                    assert pack["stamp"]==digest
                    x = pack["row"]
                    check(x,e,r,m,prev["a"],prev["trace"])
                    n += x["checks"]
                    fresh.append(old.strip(x,e))
        assert done["checks"]==n
    d = pd.concat([hist,pd.DataFrame(fresh)],ignore_index=True).sort_values(KEY+["method"])
    assert set(d.method)==set(ARMS) and len(d)==17550 and not d.duplicated(KEY+["method"]).any()
    paired = d.groupby(KEY)
    assert len(paired)==2925 and paired.size().eq(6).all()
    assert paired[["parent","group","tag","sha","first","offset","prefix","checks","feasible"]].nunique(dropna=False).eq(1).all().all()
    assert d[d["first"].isna()].groupby(KEY).solution.nunique().eq(1).all()
    assert d[d.guided==0].groupby(KEY).solution.nunique().le(2).all()
    assert np.allclose(d[PARTS].sum(axis=1),d.cost,rtol=1e-10)
    assert d.loc[d.feasible,"cost"].gt(0).all()
    active = d[d.method.isin([V4,V3,C,LW])]
    assert active.available.eq(active.guided).all() and active.guided_restarts.eq(0).all()
    assert (active.best+active.better<=active.selected).all() and (active.selected<=active.available).all()
    assert (active.final_weight.notna()==(active.available>0)).all()
    d["terminal_only"] = d.feasible & d["first"].isna()
    ref = d[d.method==BASE]
    assert ref.parent.nunique()==195 and ref.groupby("parent").tag.nunique().eq(3).all()
    ref.groupby(["group","tag"]).agg(pairs=("rep","size"),feasible=("feasible","sum"),
        checks=("checks","sum"),terminal_only=("terminal_only","sum")).to_csv(ROOT/"verified.csv")
    d.to_csv(ROOT/"runs.csv",index=False)
    audit = dict(pairs=len(paired),records=len(d),reused=len(hist),new=len(fresh),feasible=int(ref.feasible.sum()),
                 terminal_only=int(ref.terminal_only.sum()),new_checks=sum(x["checks"] for x in fresh),
                 mismatches=0,seconds=elapsed,runs=file_hash(ROOT/"runs.csv"),report=file_hash(__file__))
    write_manifest(audit,ROOT/"audit.json")
    print(audit,flush=True)
    return d,audit


def effects(target,base):
    assert target.index.equals(base.index) and target.feasible.equals(base.feasible)
    assert target.parent.equals(base.parent) and target.tag.equals(base.tag)
    diff = (target[["cost","extra",*PARTS]]-base[["cost","extra",*PARTS]]).where(base.feasible,axis=0)
    out = dict(pct=100*diff.cost/base.cost,diff=diff.cost,extra_diff=diff.extra)
    for k in PARTS:
        out[k+"_diff"] = diff[k]
        out[k+"_pp"] = 100*diff[k]/base.cost
    delta = pd.DataFrame(out).assign(parent=base.parent,tag=base.tag)
    # Retain missing clusters in the sampling frame, matching the previous audit.
    by_tag = delta.groupby(["parent","tag"]).mean()
    inst = by_tag.groupby(level="parent").mean().rename_axis("iid")
    return inst,by_tag


def summarize(df):
    pairs,ops,methods = [],[],[]
    for g,t in [("all","all"),*GROUPS]:
        part = df if g=="all" else df[(df.group==g)&(df.tag==t)]
        arms = {m:part[part.method==m].set_index(KEY).sort_index() for m in ARMS}
        ids = dict(group=g,tag=t)
        for m,x in arms.items():
            if m in (V3,V4,LW,C):
                ops.append(dict(**ids,method=m,**operator(x)))
            valid = x.loc[x.feasible].groupby(["parent","tag"])[["cost","extra",*PARTS]].mean().groupby(level=0).mean()
            methods.append(dict(**ids,method=m,runs=len(x),ok=int(x.feasible.sum()),used=len(valid),
                                rate=100*x.feasible.mean(),mean_s=x.seconds.mean(),**valid.mean().to_dict()))
        for m,b in CONTRASTS:
            inst,by_tag = effects(arms[m],arms[b])
            result = bootstrap(inst,W(len(inst)))
            assert np.isclose(sum(result[k+"_pp"] for k in PARTS),result["pct"],atol=1e-9)
            pairs.append(dict(**ids,method=m,base=b,both=int(arms[m].feasible.sum()),conditions=by_tag.pct.count(),
                              eligible=len(inst),**result))
            if g=="all" and (m,b)==(V4,LW):
                inst.join(by_tag.pct.unstack().add_prefix("pct_")).to_csv(ROOT/"primary_by_instance.csv")
    return pd.DataFrame(pairs),pd.DataFrame(ops),pd.DataFrame(methods)


def label(g,t):
    return "合并" if g=="all" else LABEL[g]+" · "+NAMES[t]


def render(pairs,ops,methods,features,audit):
    fit,teacher = [load_json(ROOT/(s+".json")) for s in ("fit","teacher")]
    def contrast(m,b):
        return pairs[(pairs.method==m)&(pairs.base==b)]
    main = contrast(V4,LW)
    p = main[main.group=="all"].iloc[0]
    assert np.isfinite(p.pct_hi)
    decision = "GCN 有独立贡献" if p.pct_hi<0 else "GCN 没有超过启发式"
    write_manifest(dict(method=V4,base=LW,estimate=p.pct,low=p.pct_lo,high=p.pct_hi,decision=decision,
                        instances=int(p.used),bootstrap=20000,seed=2026),ROOT/"primary.json")
    lines = ["# 模型 v4 与随机化最差通信移除",f"**按预注册判定，{decision}。** P2+L(v4) 相对 P2+Lw 的合并成本差为 {ci(p,3)}%，"
        f"覆盖 {p.used}/195 个原实例、{p.conditions}/585 个条件和 {p.both}/2,925 个共同可行配对。"
        "判据为未舍入的 95% 区间上界严格小于 0。Lw 的插入和副本放置沿用 v3，主比较包含这些入口的模型变化，不能单独归因于移除。",
        "预注册提交 e8c6121d。以对照总成本为分母，负数表示节省。共同可行重复先在实例档内平均，再在原实例的可估档间平均，最后原实例等权。"
        "以原实例整组重采样 20,000 次，种子 2026。无有效档的实例不进入均值。六组区间仅作描述，部分实例共享图、小时或快照。",
        "## 配对结果",
        table("面板|可行配对|有效实例|L(v4) 对 Lw，% [95% CI]|P2(v4) 对 ALNS+R1，% [95% CI]|L(v4) 对 L(v3)，% [95% CI]",
              [(label(a.group,a.tag),a.both,f"{a.used}/{a.eligible}",ci(a,3),ci(b,3),ci(c,3))
               for a,b,c in zip(main.itertuples(),contrast(INSERT,BASE).itertuples(),contrast(V4,V3).itertuples())]),
        "L(v4)、L(v3) 均指 P2+L。各方法均含 R1。下表单位为相对同一对照总成本的百分点，副本数差单位为个。",
        table("面板|方法|对照|成本差 % [95% CI]|首副本|额外副本|通信|预留|恢复|额外副本数差",
              [(label(x.group,x.tag),x.method,x.base,ci(x,3),*[fmt(getattr(x,k+"_pp")) for k in PARTS],fmt(x.extra_diff))
               for x in pairs.itertuples()]),
        "## 移除算子",
        "分母为轮盘可选步。best 和 better 是互斥的快速目标奖励。ALNS+R1、P2(v4) 未启用该算子。",
        table("面板|方法|抽中 / 可选|选择率|best|better|改进次数|改进率",
              [(label(x.group,x.tag),x.method,f"{x.selected}/{x.available}",f"{x.select_pct:.2f}%",x.best,x.better,
                x.improvements,f"{x.improvement_pct:.2f}%") for x in ops.itertuples()]),
        "## CCR 10 输入",
        "按各自优化示范的 P1–P99 严格越界率统计。每实例一次，交互取全网格，图级每例一个值。comm_raw 是原始代理量，"
        "deadline_fit 另列零值率。训练参照变动也会影响越界率。v3 不含新增两列。",
        ]
    values = []
    for name in ["comm_raw","comm","log_fee_ratio","log_ccr","criticality","deadline_fit","deadline_fit=0"]:
        rows = features[features.feature==name.split("=")[0]]
        vals = []
        for group,version in product(old.GROUPS,["v3","v4"]):
            col = "zero_pct" if "=" in name else "outside_pct"
            s = rows.loc[(rows.version==version)&(rows.group==group),col]
            vals.append("—" if s.empty else f"{s.item():.2f}%")
        values.append((name,*vals))
    lines += [table("特征|合成 v3|合成 v4|真实 v3|真实 v4",values),
        "## 教师与一次训练",
        "原 train 810 例排除开发 small 135 例，剩余 540 例拟合、135 例内部验证，均有四档。教师使用 v3 原源码、四个基线及 1,000 步上限 ALNS。无可行示范则缺失，不替补。",
        table("划分|CCR|输入|示范|缺失|正标签",[(x["role"],NAMES[x["tag"]],x["inputs"],x["valid"],x["inputs"]-x["valid"],x["positives"]) for x in teacher["counts"]]),
        f"教师生成共 {teacher['seconds']:.1f} 秒，含输入构造与核验。有效训练 {fit['train']}，内部验证 {fit['validation']}。"
        f"固定 100 轮，更新 {fit['updates']} 次，耗时 {fit['seconds']:.1f} 秒。末轮保存后才验证，Top-1 命中率 {fit['heldout']['top1_hit_rate']:.2%}，"
        f"配对 AUC {fit['heldout']['pairwise_auc']:.4f}。未早停或按验证结果选模。",
        f"- 输入清单内容 SHA-256 `{teacher['inputs']}`\n- 教师数据 SHA-256 `{teacher['sha256']}`\n- v4 模型 SHA-256 `{fit['model']}`",
        "## 核验",
        f"共 {audit['records']:,} 条，复用 {audit['reused']:,} 条。新增核对 {audit['new_checks']:,} 个切换前状态，"
        f"2,925 组六方法的轨迹、首个可行步与末验可行性均相符。仅末验可行 {audit['terminal_only']} 组，同部署保留。"
        "未访问 test2 或原测试求解结果。P3+R1 基线不变。",
        "[预注册](PLAN_ZH.md) · [逐次记录](runs.csv) · [成本差与分项区间](pairs.csv) · [原实例差值](primary_by_instance.csv) · "
        "[各臂成本](methods.csv) · [算子](operators.csv) · [特征](features.csv) · [故障域](domains.csv) · [分组核验](verified.csv)"]
    (ROOT/"BRIEF_ZH.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


def main():
    d,audit = verify()
    from scripts.gcn4_features import audit as feature_audit
    features = feature_audit()
    p,o,m = summarize(d)
    for name,df in [("pairs",p),("operators",o),("methods",m)]:
        df.to_csv(ROOT/(name+".csv"),index=False)
    render(p,o,m,features,audit)
    print(load_json(ROOT/"primary.json"),flush=True)


if __name__=="__main__":
    main()
