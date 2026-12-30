"""Offline interactive report built solely from the archived trajectories."""
from analyze import M, read, HERE
import csv
import json

template=r'''<!doctype html>
<html lang="zh-CN"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V3.2 开发集小试 · tight 档费用对照</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1140px;padding:30px 3vw 40px;background:#f5f6f5;color:#112e3d;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
h1{margin:6px 0 10px;font-size:clamp(24px,3vw,34px);line-height:1.3;letter-spacing:-.02em}
header{font-weight:700;letter-spacing:.09em;font-size:13px;color:#087968}p{margin:6px 0 12px}section{background:white;border:1px solid #dae2e4;border-radius:12px;padding:18px 22px;margin:16px 0}
label{display:block;color:#48606c;font-size:14px}form{display:flex;gap:16px;flex-wrap:wrap}select{display:block;min-width:220px;max-width:100%;border:1px solid #adc1c3;border-radius:6px;margin-top:6px;background:#fff;color:#183947;font:inherit;font-size:15px;padding:9px}
.grid{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:18px 0 10px;color:#4e626b;font-size:13px}.grid b{display:block;color:#15394c;font-size:23px}.up{color:#087564}.down{color:#b23a20}.faint{color:#657984}.note{font-size:13px;color:#516871}
table{border-collapse:collapse;width:100%;min-width:740px;white-space:nowrap}th,td{font-size:14px;padding:8px 6px;text-align:right;border-bottom:1px solid #e5ebec}th{color:#415663;font-size:13px;background:#f5f7f7}
th:first-child,td:first-child{text-align:left}tr:hover{background:#f1f7f6}.track{height:10px;background:#f0f3f3;position:relative;border-radius:3px}.track:before{content:"";position:absolute;left:28%;width:1px;background:#85989f;top:-2px;bottom:-2px}.bar{position:absolute;display:block;height:100%;border-radius:2px;background:#068473}.neg{background:#cd5739}
a{color:#00695e}article{border-left:4px solid #087968;background:#eaf2f1;padding:10px 14px;margin-top:16px} .scroll{overflow:auto}
@media(max-width:735px){.grid{grid-template-columns:repeat(2,1fr)}.grid b{font-size:20px}section{padding:12px}select,label{width:100%}}
.tags{display:flex;gap:15px;flex-wrap:wrap;margin:8px 0}.tag{font-weight:bold;color:var(--ink)}
input{accent-color:#007763;width:100%;margin:0}svg{display:block;width:100%;min-width:590px}h2{margin:0;font-size:20px}
select{min-width:175px} .load{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
legend{font-weight:bold} @media(max-width:735px){.load select{width:auto}}
</style>
<header>F4.2　/　开发集小试　/　TIGHT　/　种子 970</header>
<h1>V3.2 的搜索省了多少？</h1>
<p>先看 SIPHT 的费用随搜索时间如何变化。下方可以切换样本和对照方法，查看每个实例的最终降幅。</p>
<section>
<div class="load"><h2>小规模 SIPHT · 29 个任务</h2>
<select id="load" aria-label="负载"><option value="medium">中负载</option><option value="high">高负载</option><option value="low">低负载</option></select></div>
<p class="note">曲线表示当时已核验达标的最低费用，越低越好。空白时段还没有达标方案。拖动滑块查看各方法进展。</p>
<div class="scroll" id="plot"></div>
<label>预算内时点　<b id="now"></b><input id="time" type="range" min="0" max="58" step="0.01" value="58" /></label>
<div class="tags" id="legend" aria-live="polite"></div>
<p id="story" class="note"></p>
</section>
<section>
<div class="load"><h2>逐例比较 · 费用降幅</h2><label>对照方法
<select id="base">
<option value="v31">V3.1 最终结果</option><option value="v32_start">V3.2 起点 · BA-HEFT 三选一</option><option value="v3">原 V3 最终结果</option><option value="lfsearch">加强版最长优先</option><option value="lf">固定主机最长优先</option><option value="r1">BA-HEFT + R1</option>
<option value="cheap">直接保留低价副本</option><option value="after">裁剪后留低价副本</option>
<option value="best_baseline_cost">逐例取六条基线最低可行价</option><option value="v32_short">V3.2 用完 1/4 预算时</option></select></label>
<label>范围
<select id="group"><option value="all">全部 tight</option><option value="small">小规模原始 DAX</option><option value="large">100 任务合成 DAG</option><option value="sipht">小规模 SIPHT</option><option value="other">排除小规模 SIPHT</option><option value="without">排除整个 SIPHT 家族</option><option value="nom">排除整个 Montage 家族</option></select></label></div>
<div class="grid" id="kpi" aria-live="polite"></div>
<p class="note">只在双方达标的实例上按例等权计算。<b class="up">正数表示 V3.2 更便宜</b>，<b class="down">负数表示更贵</b>。备份列始终比较 V3.2 自身起点与终点。</p>
<div class="scroll"><table><thead><tr><th>工作流 · 任务数 · 负载</th><th>对照费用</th><th>V3.2 费用</th><th>省费比例</th><th style="width:25%">← 更贵　│　更便宜 →</th><th>备份任务数</th></tr></thead><tbody id="table"></tbody></table></div>
<p id="foot" class="note"></p></section>
<p class="note">20 个 tight 实例包括 15 个小规模原始 DAX 和 5 个 100 任务合成 DAG。搜索预算为每任务 2 CPU 秒。图中只取主种子 970，其他档位和额外种子见逐例表。本轮未调整 SLA。</p>
<a href="REPORT_ZH.md">查看完整分析</a>　<a href="paired.csv" download>下载逐例对照表</a>
<script>
const data=PAIRED_DATA, traces=HISTORY_DATA;
const el=id=>document.getElementById(id);
const methods={v3:['V3','#6d6caf'],v31:['V3.1','#466c9b'],lfsearch:['加强版最长优先','#b15c12'],v32:['V3.2','#007763']};
function trajectory(){
 const load=el('load').value,t=+el('time').value, runs=traces[load], vals=Object.values(runs).flat().map(e=>e[1]);
 const min=Math.floor(Math.min(...vals)/100)*100-30, max=Math.ceil(Math.max(...vals)/100)*100+30;
 const X=s=>62+s*807/58,Y=v=>18+235*(max-v)/(max-min);
 let canvas='<svg viewBox="0 0 894 303" role="img" aria-label="四种方法的预算内最低达标费用随 CPU 秒数变化"><g fill="#48606c" font-size="13">';
 for(let i=0;i<=4;i++){let y=Y(min+i*(max-min)/4);
  canvas+='<path stroke="#d8e1e4" d="M62 '+y+'H869"/><text x="53" y="'+(y+4)+'" text-anchor="end">'+Math.round(min+i*(max-min)/4)+'</text>'}
 for(const tick of [0,5,10,15,20,25,30,35,40,45,50,55,58])canvas+='<text x="'+X(tick)+'" y="273" text-anchor="middle">'+tick+'</text>';
 canvas+='<text x="470" y="298" text-anchor="middle">进程 CPU 时间（秒）</text></g>';
 let tags='';
 for(const [k,[name,color]] of Object.entries(methods)){
  const path=runs[k], curr=path.filter(e=>e[0]<=t).at(-1);
  canvas+='<path d="M'+X(path[0][0])+' '+Y(path[0][1])+path.slice(1).map(e=>'H'+X(e[0])+'V'+Y(e[1])).join('')+'H869" fill="none" stroke="'+color+'" stroke-width="'+(k==='v32'?3:2.2)+'" '+(k==='lfsearch'?'stroke-dasharray="7 3"':'')+'/>';
  if(curr)canvas+='<circle fill="'+color+'" cx="'+X(t)+'" cy="'+Y(curr[1])+'" r="4"/>';
  tags+='<span class="tag" style="--ink:'+color+'">'+name+'　'+(curr?curr[1].toFixed(3):'尚未达标')+'</span>'
 }
 canvas+='<path d="M'+X(t)+' 12V254" stroke="#294857" stroke-dasharray="4 3"/></svg>';
 el('now').textContent=t.toFixed(2)+' / 58 CPU 秒';el('plot').innerHTML=canvas;el('legend').innerHTML=tags;
 el('story').textContent=({medium:'中负载下，V3.2 在 0.75 秒已有仅备份任务 21 的方案，14.5 秒时费用为 3442.95。加强版最长优先在 15.83 秒首次达标，最终低 0.33。',high:'高负载下，V3.2 在 0.48 秒进入只备份任务 21 的方案。最终比加强版最长优先贵 0.14，最坏交付距截止期只有 0.51 秒。',low:'低负载下，V3.2 在 0.50 秒已有只备份任务 21 的方案。最终比加强版最长优先省 3.91%。'})[load];
}
el('time').oninput=el('load').onchange=trajectory;
trajectory();
const filters={all:x=>true,small:x=>x.n<100,large:x=>x.n==100,sipht:x=>x.n<100&&x.family==='SIPHT',other:x=>x.n==100||x.family!=='SIPHT',without:x=>x.family!=='SIPHT',nom:x=>x.family!=='Montage'};
const price=v=>v?Number(v).toFixed(2):'<span class="faint">未达标</span>';
const pct=v=>(v>0?'+':'')+v.toFixed(Math.abs(v)<.01&&v!==0?4:2)+'%';
function render(){
 const b=el('base').value,items=data.filter(filters[el('group').value]).map(x=>({...x,g:x.v32&&x[b]?(Math.abs(x.v32-x[b])<=1e-8?0:100*(1-x.v32/x[b])):null})).sort((x,y)=>(y.g??-999)-(x.g??-999));
 const vals=items.filter(x=>x.g!==null).map(x=>x.g),n=vals.length;
 const med=n?(vals[Math.floor(n/2)]+vals[Math.floor((n-1)/2)])/2:0;
 const stats=[['V3.2 达标',items.filter(x=>x.v32).length+'/'+items.length],['对照达标',items.filter(x=>x[b]).length+'/'+items.length],['共同达标中胜出',n?vals.filter(v=>v>0).length+'/'+n:'—'],['平均省费',n?pct(vals.reduce((a,z)=>a+z,0)/n):'—'],['省费中位数',n?pct(med):'—']];
 el('kpi').innerHTML=stats.map(([label,v])=>'<div>'+label+'<b>'+v+'</b></div>').join('');
 const scale=Math.max(1,...vals.map(v=>v>0?v/71:-v/27))
 el('table').innerHTML=items.map(x=>{
  const g=x.g, name=x.family+' · '+x.n+' · '+({high:'高',medium:'中',low:'低'})[x.load];
  const width=Math.abs(g)/scale;
  const bar=g===null?'':('<div class="track"><i class="bar '+(g<0?'neg':'')+'" style="width:'+width+'%;left:'+(g<0?28-width:28)+'%"></i></div>');
  return '<tr><td title="'+x.iid+'">'+name+'</td><td>'+price(x[b])+'</td><td>'+price(x.v32)+'</td><td class="'+(g===null?'faint':g>=0?'up':'down')+'"><b>'+(g===null?'—':pct(g))+'</b></td><td>'+bar+'</td><td>'+(x.v32?x.v32_start_backups+' → '+x.v32_backups:'—')+'</td></tr>'
 }).join('');
 el('foot').textContent='按省费比例从高到低排列。竖线为 0%。'+(({best_baseline_cost:'这项对照需要事后汇总多个方法，不能视作单一同预算算法。',v32_short:'采用同一条搜索轨迹每任务 0.5 CPU 秒时的最佳达标结果。',v32_start:'起点费用已和三选一逐例核对，降幅包含后续各轮的裁剪。',lfsearch:'加强版先搜索主机位置，每组布局仍按最长任务优先添加备份。'})[b]??'');
}
el('base').onchange=el('group').onchange=render;
render();
</script></html>'''
rows=[x for x in csv.DictReader((HERE/"paired.csv").open(encoding="utf-8-sig"))
      if x["sla"]=="tight" and x["seed"]=="970"]
rec=read(HERE,M)
traces={}
for x in rows:
    if x["family"]!="SIPHT" or x["scale"]!="small":
        continue
    runs=traces[x["load"]]={}
    for k in ("v3","v31","v32","lfsearch"):
        d=rec[x["iid"],k,970]
        best=float("inf")
        events=runs[k]=[]
        for e in d["log"]:
            if e["cost"]<best:
                best=e["cost"]
                events.append([e["cpu"],best])
        assert best==d["final"]["cost"] and d["limit"]==58
assert len(rows)==20 and len(traces)==3
data=lambda x:json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
html=template.replace("PAIRED_DATA",data(rows)).replace("HISTORY_DATA",data(traces))
(HERE/"comparison.html").write_text(html,encoding="utf8")
