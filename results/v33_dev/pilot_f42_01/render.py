"""Render the offline V3.3 comparison from manifest.json and the archived jobs."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
METHODS = ("v32", "v33", "v33_refresh")


def trajectory(row):
    """Keep strict global improvements only. A warm start can repeat an older record."""
    version = "v32" if row["method"] == "v32" else "v33"
    rounds = row["meta"][version]["rounds"]
    history = []
    previous = 0.
    for event in row["log"]:
        t, cost = event["cpu"], event["cost"]
        assert previous <= t <= row["limit"]
        previous = t
        if history and cost >= history[-1]["cost"]:
            continue
        info = rounds[event["round"]]
        kind = "regression" if info.get("regression") else info["start"]
        history.append(dict(t=t, cost=cost, backups=event["backups"], source=event["source"],
                            round=event["round"], kind=kind, step=event["step"]))
    final = row["final"]
    assert bool(history) == final["feasible"]
    assert (history[-1]["cost"] if history else None) == final["cost"]
    if history:
        assert history[-1]["backups"] == final["backups"]
    return history


def collect():
    plan = json.loads((HERE / "manifest.json").read_bytes())
    cases = {}
    for j, job in enumerate(plan["jobs"]):
        row, = json.loads((HERE / "raw" / f"{j:03d}.json").read_bytes())
        assert all(row[k] == v for k, v in job.items())
        iid, seed, method = row["iid"], row["seed"], row["method"]
        desc = plan["inputs"][iid]
        assert row["n"] == desc["n"] and row["limit"] == 2. * desc["n"]
        case = cases.setdefault((iid, seed), dict(
            family=desc["family"], n=desc["n"], load=desc["load"], seed=seed,
            limit=row["limit"], start=0., runs={}))
        assert method not in case["runs"]
        case["start"] = max(case["start"], row["rounds"][0]["end"])
        case["runs"][method] = trajectory(row)
    assert cases and all(set(c["runs"]) == set(METHODS) for c in cases.values())
    return sorted(cases.values(), key=lambda c: (
        c["n"] != 100, c["family"], ("low", "medium", "high").index(c["load"]), c["seed"]))


PAGE = r'''<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V3.3 开发集小试 · 预算内费用对照</title>
<style>
*{box-sizing:border-box}
body{max-width:1160px;margin:auto;padding:28px 3vw 44px;background:#f5f6f5;color:#112e3d;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{color:#087968;font-weight:700;letter-spacing:.08em;font-size:13px}
h1{font-size:clamp(24px,3vw,34px);margin:4px 0}h2{font-size:20px;margin:0}p{margin:5px 0 12px}
section{background:white;border:1px solid #dae2e4;border-radius:12px;margin-top:16px;padding:18px 22px}
.row{display:flex;align-items:center;gap:12px;justify-content:space-between;flex-wrap:wrap}
select,button{font:inherit;border:1px solid #adc1c3;border-radius:6px;background:white;padding:6px 10px;color:#164254;cursor:pointer;max-width:100%}
button:hover,button[aria-pressed=true]{background:#e6f4f0;border-color:#0b826e;color:#036b5d}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #077564;outline-offset:2px}
.note{color:#516871;font-size:13px}.scroll{overflow:auto}
svg{width:100%;display:block;min-width:560px;cursor:crosshair}
input{display:block;width:100%;margin:11px 0 16px;accent-color:#007763}
output{font-weight:650}.controls{display:flex;gap:6px;flex-wrap:wrap;font-size:13px}
table{border-collapse:collapse;text-align:right;width:100%;white-space:nowrap;font-size:14px}
th,td{border-bottom:1px solid #e5ebec;padding:8px 9px}
th{background:#f5f7f7;color:#415663;font-size:13px}
td:first-child,th:first-child{text-align:left}
td strong{font-size:16px}.legend{font-weight:700}.line{display:inline-block;width:20px;vertical-align:middle;margin-right:8px;border-top:3px solid}
#cases tr{cursor:pointer}#cases tr:hover{background:#f5f9f8}
#cases button{border:0;background:transparent;color:#006d62;padding:2px;text-decoration:underline;text-underline-offset:3px}
#cases tr.active{background:#e7f4f0;box-shadow:inset 3px 0 #087968}
.up{color:#087564}.down{color:#b23a20}
@media(max-width:720px){body{padding:16px 10px}section{padding:12px}select{width:100%;font-size:14px}}
</style>
<header>F4.2　/　开发集小试　/　TIGHT</header>
<h1>V3.3 搜索过程与最终费用</h1>
<p>每个任务有 2 个进程 CPU 秒。三个方法在相同输入和种子下独立运行，费用越低越好。</p>
<section id="detail">
<div class="row"><h2>预算内最低达标费用</h2><select id="pick" aria-label="工作流、负载和种子"></select></div>
<p class="note">曲线只在找到更便宜的达标方案时下降。首次达标前留空，费用相同时曲线重叠。点击图中时点或拖动滑块查看记录。</p>
<div id="plot" class="scroll"></div>
<div class="row">
<label for="time">查看时点　<output id="now"></output></label>
<div class="controls"><button id="zoom" aria-pressed="false">放大第 0 轮之后的区间</button>
<button id="quarter">1/4 预算</button><button id="end">全部预算</button></div>
</div>
<input id="time" type="range" step="any" min="0" max="200" value="200">
<div class="scroll"><table>
<thead><tr><th>方法</th><th>时点最低费用</th><th>备份任务数</th><th>取得时刻（秒）</th><th>轮次</th><th>来源</th><th>最终费用</th></tr></thead>
<tbody id="snapshot" aria-live="polite"></tbody></table></div>
<p class="note">轮次和来源指首次取得当前最低费用的操作。第 0 轮包含初始部署和裁剪。放大时从三个方法均结束第 0 轮的时刻开始。</p>
</section>
<section>
<div class="row"><h2>逐例最终费用</h2><span id="count" class="note"></span></div>
<p class="note">点击任一行切换上方曲线。<b class="up">正值表示省费</b>，<b class="down">负值表示变贵</b>。最后一列单独比较开启和关闭故障池刷新。降幅使用未舍入的费用计算。</p>
<div class="scroll"><table>
<thead><tr><th>工作流 · 任务数 · 负载</th><th>种子</th><th>V3.2</th><th>V3.3</th><th>比 V3.2 省</th><th>V3.3 开启刷新</th><th>比 V3.2 省</th><th>比关闭刷新省</th></tr></thead>
<tbody id="cases"></tbody></table></div>
</section>
<script>
const cases=__CASES__;
const methods=[
  {key:"v32",name:"V3.2",color:"#466b9a",dash:"",line:"solid"},
  {key:"v33",name:"V3.3",color:"#007763",dash:"10 4",line:"dashed"},
  {key:"v33_refresh",name:"V3.3 开启刷新",color:"#ae5317",dash:"2 5",line:"dotted"}
];
const kind={ba_heft:"初始",warm:"继承",independent:"独立",regression:"回归"};
const source={ba_heft:"BA-HEFT",r1:"R1 裁剪",early_r1:"提前 R1",cheap_before_r1:"直接保留低价副本",
  cheap_after_r1:"裁剪后保留低价副本",warm:"继承",independent:"独立构造",restart:"重启",move:"常规移动",
  chain:"关键链调整",scarcity:"恢复节点联合调整",group_fast:"成组保留快速副本",
  group_cheap:"成组保留低价副本",group_random:"成组随机保留副本",joint:"联合移动",wide_joint:"扩大联合移动"};
const $=id=>document.getElementById(id);
const esc=v=>String(v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const title=c=>c.family+" · "+c.n+" · "+({low:"低",medium:"中",high:"高"})[c.load]+"负载";
const price=v=>v==null?"未达标":v.toFixed(2);
const last=run=>run.at(-1)?.cost;
function change(base,value){
  if(!base||value==null)return "<td>—</td>";
  const p=Math.abs(base-value)<=1e-8?0:100*(1-value/base);
  const text=(p>0?"+":"")+p.toFixed(p!==0&&Math.abs(p)<.01?4:2)+"%";
  return '<td class="'+(p>0?"up":p<0?"down":"")+'">'+text+'</td>';
}
let active,selected,zoom=false,from,X,Y;
const slider=$("time"), pick=$("pick");
function draw(){
  const {limit,start,runs}=active;
  $("zoom").disabled=start<=0||start>=limit;
  if($("zoom").disabled)zoom=false;
  $("zoom").setAttribute("aria-pressed",String(zoom));
  $("zoom").textContent=zoom?"还原完整区间":"放大第 0 轮之后的区间";
  from=zoom?start:0;
  slider.min=from;
  slider.max=limit;
  $("quarter").disabled=from>limit/4;
  const paths=methods.map(m=>{
    const run=runs[m.key], prev=run.filter(e=>e.t<=from).at(-1);
    const visible=run.filter(e=>e.t>from);
    if(prev)visible.unshift({...prev,t:from});
    return visible;
  });
  const values=paths.flat().map(e=>e.cost);
  const low=values.length?Math.min(...values):0, high=values.length?Math.max(...values):1;
  const pad=Math.max((high-low)*.06,.05), span=high-low+2*pad;
  X=t=>84+(t-from)*800/(limit-from);
  Y=v=>18+226*(high+pad-v)/span;
  let svg='<svg viewBox="0 0 920 302" role="img" aria-label="三种方法的最低达标费用随进程 CPU 用时变化"><g fill="#48606c" font-size="13">';
  for(let i=0;i<=4;i++){
    const v=low-pad+i*span/4,y=Y(v);
    svg+='<path stroke="#d8e1e4" d="M84 '+y+'H884"/><text x="75" y="'+(y+4)+'" text-anchor="end">'+v.toFixed(span<5?2:span<50?1:0)+'</text>';
  }
  for(let i=0;i<=8;i++){
    const t=from+(limit-from)*i/8;
    svg+='<text x="'+X(t)+'" y="265" text-anchor="middle">'+Number(t.toFixed(2))+'</text>';
  }
  svg+='<text x="484" y="292" text-anchor="middle">进程 CPU 时间（秒）</text></g>';
  methods.forEach((m,i)=>{
    const path=paths[i];
    if(!path.length)return;
    const d="M"+X(path[0].t)+" "+Y(path[0].cost)+path.slice(1).map(e=>"H"+X(e.t)+"V"+Y(e.cost)).join("")+"H884";
    svg+='<path fill="none" stroke="'+m.color+'" stroke-width="2.6" stroke-dasharray="'+(m.dash||"none")+'" d="'+d+'"/>';
  });
  $("plot").innerHTML=svg+'<g id="cursor"></g></svg>';
}
function inspect(t){
  t=Math.min(active.limit,Math.max(from,t));
  slider.value=t;
  $("now").textContent=t.toFixed(2)+" / "+active.limit+" CPU 秒";
  let marker='<path stroke="#294857" stroke-dasharray="4 3" d="M'+X(t)+' 14V249"/>';
  $("snapshot").innerHTML=methods.map((m,i)=>{
    const run=active.runs[m.key], e=run.filter(r=>r.t<=t).at(-1);
    if(e)marker+='<circle stroke="white" stroke-width="1" fill="'+m.color+'" cx="'+X(t)+'" cy="'+Y(e.cost)+'" r="'+(6-i*1.6)+'"/>';
    const cells=e?'<td>'+e.backups+'</td><td>'+e.t.toFixed(2)+'</td><td>'+e.round+' · '+kind[e.kind]+'</td><td>'+esc(source[e.source]??e.source??"—")+'</td>':'<td colspan="4">—</td>';
    return '<tr><td class="legend" style="color:'+m.color+'"><span class="line" style="border-top-style:'+m.line+'"></span>'+m.name+'</td><td><strong>'+(e?price(e.cost):"尚未达标")+'</strong></td>'+cells+'<td>'+price(last(run))+'</td></tr>';
  }).join("");
  $("cursor").innerHTML=marker;
}
function choose(index){
  active=cases[index];
  pick.value=index;
  if(selected)selected.classList.remove("active");
  selected=$("cases").rows[index];
  selected.classList.add("active");
  draw();
  inspect(active.limit);
}
$("count").textContent=cases.length+" 组实例与种子";
cases.forEach((c,i)=>pick.add(new Option(title(c)+" · 种子 "+c.seed,i)));
$("cases").innerHTML=cases.map(c=>{
  const [a,b,d]=methods.map(m=>last(c.runs[m.key]));
  return '<tr><td><button>'+esc(title(c))+'</button></td><td>'+c.seed+'</td><td>'+price(a)+'</td><td>'+price(b)+'</td>'+change(a,b)+'<td>'+price(d)+'</td>'+change(a,d)+change(b,d)+'</tr>';
}).join("");
$("cases").onclick=e=>{
  const tr=e.target.closest("tr");
  if(!tr)return;
  choose(tr.sectionRowIndex);
  $("detail").scrollIntoView();
};
$("plot").onclick=e=>{
  const box=$("plot").querySelector("svg").getBoundingClientRect();
  inspect(from+((e.clientX-box.left)*920/box.width-84)*(active.limit-from)/800);
};
pick.onchange=()=>choose(+pick.value);
slider.oninput=()=>inspect(+slider.value);
$("end").onclick=()=>inspect(active.limit);
$("quarter").onclick=()=>inspect(active.limit/4);
$("zoom").onclick=()=>{zoom=!zoom;draw();inspect(+slider.value)};
choose(Math.max(0,cases.findIndex(c=>c.family==="LIGO"&&c.n===100&&c.seed===970)));
</script>
</html>'''


def render(cases):
    data = json.dumps(cases, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__CASES__", data.replace("<", "\\u003c"))


if __name__ == "__main__":
    rows = collect()
    out = HERE / "comparison.html"
    out.write_text(render(rows), encoding="utf-8")
    print(f"{len(rows)} matched cases written to {out}")
