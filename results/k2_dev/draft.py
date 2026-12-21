"""Reproduce only the specified v3.3 edits from the immutable v3.2 draft."""
from results.k2_dev.main import D,K,f
from pathlib import Path
import csv
import json

OLD = Path("results/prereg_draft_v3/BRIEF_ZH_v3_2.md")
NEW = OLD.with_name("BRIEF_ZH_v3_3.md")
V32 = "d56e7abe36fdb0226f5b27df3d7e98b0eca857293f76916c99c762c41680e189"


def build():
    assert f.file_hash(OLD)==V32
    original = s = OLD.read_text(encoding="utf8")
    def edit(old,new,count=1):
        nonlocal s
        assert s.count(old)==count,old
        s = s.replace(old,new)
    def identity(path):
        obj = json.loads((path/"variants.json").read_bytes())["files"]
        obj[f.RUNNER] = json.loads((path/"lock.json").read_bytes())["identity"][f.RUNNER]
        return obj
    before,after = identity(K),identity(D)
    edit("预注册草案 v3.2 ·","预注册草案 v3.3 ·")
    edit("## 修订摘要\n","## 修订摘要\n\n**v3.3 相对 [v3.2](BRIEF_ZH_v3_2.md)** 新增只允许被动容错的 A7、RC 系列逐档 R1 活动和按 SLA 的主动任务数分布，同步更新登记与开销。见 [K2 开发核验](../k2_dev/BRIEF_ZH.md)。\n")
    edit("六份配置摘要见第 12 节，同属本清单。","第 7 节第 2 步所列六份原有消融配置与新增 A7 须在同一次锁表提交中一并固定。七份配置摘要见第 12 节，同属本清单。")
    for path in (f.RUNNER,"scripts/run_ablation.py","src/gcnalns/ablations/v11.py"):
        edit(before[path],after[path],2 if path=="scripts/run_ablation.py" else 1)
    edit("|`9891bed9`|","|`73a10dab`|")
    edit("|`8ade4605`|","|`73a10dab`|",2)
    edit("../k_dev/lock.json","../k2_dev/lock.json")
    edit("../k_dev/variants.json","../k2_dev/variants.json")
    edit("含入口、实现和六份配置","含入口、实现和七份配置")
    edit("另有消融 4,770 条、14,310 行。总计 10,575 条、54,675 行。",
         "另有消融 5,535 条、16,605 行。总计 11,340 条、56,970 行。")
    edit("[v3.2 校验](../k_dev/SHA256SUMS) 登记本次改动。","[v3.3 校验](../k2_dev/SHA256SUMS) 登记本次改动。")
    edit("以[开发实测](../k_dev/methods.csv) 的每条 job_cpu 为基础",
         "保留 [K 既有方法实测](../k_dev/methods.csv) 的估算，仅增加 [K2 的 A7 实测](../k2_dev/a7_hours.csv)。以每条 job_cpu 为基础")
    edit("../k_dev/hours.csv","../k2_dev/hours.csv")
    with (D/"hours.csv").open(encoding="utf8") as source:
        table = list(csv.DictReader(source))
    delta = table[2]["hours"]
    with (K/"hours.csv").open(encoding="utf8") as source:
        more = float(delta)-float(list(csv.DictReader(source))[2]["hours"])
    edit("两批顺序执行，合计用未舍入值计算，不据此调整预算。",
         f"两批顺序执行，合计用未舍入值计算，不据此调整预算。A7 增加 765 条正式运行，约 {more:.2f} CPU 小时、{more/20.8:.2f} 墙钟小时。下表开发列合并 K 与新增 A7，不重复计入 K2 的回归运行。")
    for label,r in zip(["主测试主面板","主测试 large","消融主面板","消融 large","总计"],table,strict=True):
        old, = [l for l in s.splitlines() if l.startswith("|"+label+"|") and l.count("|")==7]
        edit(old,f'|{label}|{r["jobs"]}|{float(r["cpu"]):,.2f}|{r["projected_jobs"]}|{float(r["hours"]):.2f}|{float(r["wall80"]):.2f}|')
    path = "config/frozen/ablations_v11/A7.yaml"
    a6, = [l for l in s.splitlines() if l.startswith("|A6|")]
    edit(a6,a6+f"\n|A7|`{path}`|`{after[path]}`|")
    edit("### 12.2　范围与检验","""- **A7 只允许被动容错**，仅将 `alns.m_max` 从 2 改为 1。该上限包含主节点。初始解候选保留原主节点放置，Hybrid 不能追加副本，HEFT 本身为单副本。五种修复及轮内扰动使用同一上限，主动增强也无法追加副本，所有任务只能被动重算。R1 仍启用，单副本无可删项。其余规则不变。设立本项用于检验主动/被动混合决策相对纯被动容错的价值。

### 12.2　范围与检验""")
    edit("历史运行环境。\n\n- **A7","历史运行环境。\n- **A7")
    edit("主面板 255 例运行 A1–A6","主面板 255 例运行 A1–A7")
    edit("共 4,590 条运行、13,770 行。","共 5,355 条运行、16,065 行。")
    edit("每项与主测试留存的 RC-ALNS-B 按同实例同偏移配对，",
         "A7 仅运行主面板 255 例 × 3 次，偏移 200–202，三档共用轨迹。与 A1–A6 采用相同的配对和区间口径，只作描述，不设假设。每项与主测试留存的 RC-ALNS-B 按同实例同偏移配对，")
    edit("CPU 量化为零仍保留。","""CPU 量化为零仍保留。
5. RC-ALNS-B 与 A1–A7 每档跨轮累计 R1 已完成试删次数 `r1_calls`、实际删除的副本数 `r1_removed` 及进程 CPU 秒 `r1_cpu`。每次试删按评估正常返回时刻归档，以冻结 R1 计数器的实际删除增量归属该次试删。命中缓存仍计试删，入口复核不计试删，截断异常中断的试删不计完成。CPU 取各次 R1 后处理区间与预算前缀的交集长度之和，含入口检查、复核和跨界前的已耗时间，属于原预算 CPU，不重复相加。无活动记零。""")
    edit("恢复余量、主动占比、总及额外副本数","恢复余量、主动任务数（按 SLA 分列分布）、主动占比、总及额外副本数")
    for start,end in [("## 1　","## 8　"),("## 9　","## 11　"),("**H3 固定对照","## 13　")]:
        assert original[original.index(start):original.index(end)]==s[s.index(start):s.index(end)]
    return s.encode()


if __name__=="__main__":
    with NEW.open("xb") as file:
        file.write(build())
    print(f.file_hash(NEW))
