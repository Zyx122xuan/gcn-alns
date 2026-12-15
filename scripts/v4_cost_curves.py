"""Self-contained cost curve comparison. No external assets or requests."""
import math
from scripts.v4_cost_summary import TABLES, ROOT, pd


def draw(d):
    lo = math.floor(min(d.alns.min(),d.gcn.min())/10)*10 - 5
    hi = math.ceil(max(d.alns.max(),d.gcn.max())/10)*10 + 5
    x = lambda n: 80 + (n-100)/900*655
    y = lambda n: 270 - (n-lo)/(hi-lo)*235
    svg=['<svg viewBox="0 0 800 327" role="img" aria-label="共同可行配对的历史最低成本均值随搜索步数变化">']
    for v in range(math.ceil(lo/10)*10,math.floor(hi/10)*10+1,10 if hi-lo<70 else 30):
        svg.append(f'<path d="M75 {y(v)}H755" stroke="#dce3ec"/><text x="62" y="{y(v)+5}" text-anchor="end">{v:,}</text>')
    for n in d.t:
        svg.append(f'<text x="{x(n)}" y="293" text-anchor="middle">{n:,}</text>')
    for key,label,color,dy in [("alns","ALNS","#096896",-13),("gcn","GCN-ALNS","#c65322",25)]:
        points=' '.join(f'{x(n)},{y(v)}' for n,v in zip(d.t,d[key]))
        svg.append(f'<polyline points="{points}" stroke="{color}" stroke-width="3" fill="none"/>')
        for n,v in zip(d.t,d[key]):
            svg.append(f'<circle cx="{x(n)}" cy="{y(v)}" r="5" fill="{color}"><title>{label} · 第 {n} 步 · {v:,.3f}</title></circle>')
    svg.append('<text x="415" y="320" text-anchor="middle">已执行步数</text></svg>')
    rows = ''.join(f'<tr><td>{r.t:,}</td><td>{r.pairs}</td><td>{r.alns:,.2f}</td><td>{r.gcn:,.2f}</td><td>{r.diff:+.2f}</td><td>{r.pct:+.3f}%</td></tr>' for r in d.itertuples())
    return ''.join(svg)+"""<div class="scroll"><table><tr><th>步数</th><th>共同可行</th><th>ALNS</th>
    <th>GCN-ALNS</th><th>平均成本差</th><th>逐对相对差均值</th></tr>"""+rows+"</table></div>"


def build():
    d=pd.read_csv(TABLES/"checkpoints.csv")
    html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>验证集成本曲线</title>
<style>
body{margin:0;background:#f0f4f8;color:#142c44;font:16px/1.55 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:880px;margin:30px auto;background:#fff;border:1px solid #dde5ee;padding:clamp(14px,4vw,36px);border-radius:16px}
p{color:#435970}h1{margin:.1em 0;font-size:1.65em}
input{position:absolute;opacity:0}label{cursor:pointer;display:inline-block;padding:8px 14px;background:#eff3f8;margin:3px;border-radius:6px}
input:checked+label{background:#183856;color:white}input:focus-visible+label{outline:3px solid #359bd7}
section{display:none}#fixed:checked~.fixed,#rolling:checked~.rolling{display:block}
svg{width:100%;font-size:15px;fill:#516478}b{margin-right:22px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:.93rem}
td,th{text-align:right;padding:.58rem;border-bottom:1px solid #e5eaf1}th{background:#f3f6fa}.scroll{overflow:auto}aside{margin-top:20px;color:#435970;font-size:.91rem}
</style><main><h1>从第 100 步到第 1,000 步</h1>
<p>原验证集 · 135 个实例 × 5 次 · v4 精确缓存 · v3 冻结权重</p>
<input type="radio" name="cohort" id="fixed" checked><label for="fixed">固定第 100 步的 388 对</label>
<input type="radio" name="cohort" id="rolling"><label for="rolling">每步重新配对</label>
<p><b style="color:#096896">● ALNS</b><b style="color:#c65322">● GCN-ALNS</b>历史最低可行成本均值</p>
<section class="fixed">"""+draw(d[d.cohort=="both_at_100"])+"""
<p>同一批配对内，两种方法的平均成本均随搜索降低。GCN 在第 100 步的微弱优势没有保持到第 1,000 步。</p></section>
<section class="rolling">"""+draw(d[d.cohort=="both_at_t"])+"""
<p>共同可行配对从 388 增至 460。新纳入的实例成本尺度不同，整组均值可以上升，单次运行的历史最低成本不会上升。</p></section>
<aside>差值均取 GCN-ALNS 减 ALNS，负值表示 GCN 成本较低。最后一列逐对除以 ALNS 后平均，和绝对差的平均值可能异号。两种视图使用各自的纵轴范围。未找到可行解的运行不计入该时点的成本。</aside></main></html>"""
    (ROOT/"CURVES_ZH.html").write_text(html,encoding="utf-8")


if __name__=="__main__":
    build()
