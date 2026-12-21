"""Self-check preregistration draft against a committed Git tree."""
import hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT/'results/prereg_draft_v3/BRIEF_ZH_v3_5.md'
OUT=ROOT/'results/prereg_draft_v3/check_v3_5.json'
FILES=['config/frozen/rc_alns_v12_r2.yaml','src/gcnalns/algorithms/rc_alns_b_v12.py','scripts/run_formal.py','scripts/run_ablation.py','src/gcnalns/ablations/v12.py',*[f'config/frozen/ablations_v12_r2/A{i}.yaml' for i in range(1,9)],'src/gcnalns/data/formal_pools.py']
def git(*args): return subprocess.check_output(['git',*args],cwd=ROOT).decode()
def sha(data): return hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()
text=DOC.read_text(encoding='utf8'); errors=[]
m=re.search(r'冻结提交为 ([0-9a-f]{40})',text)
commit=m.group(1) if m else ''
if not commit: errors.append('missing freeze commit')
reg={}
for p in FILES:
 try:
  data=subprocess.check_output(['git','show',f'{commit}:{p}'],cwd=ROOT)
  reg[p]=sha(data)
 except Exception as e: errors.append(f'missing committed file {p}')
if 'working-tree' in text.lower(): errors.append('working-tree token is forbidden')
if 'config/frozen/rc_alns_v12.yaml' in text and '版本沿革' not in text[text.find('config/frozen/rc_alns_v12.yaml'):]: errors.append('obsolete config outside appendix')
checks={'main_runs':5805,'main_rows':40365,'ablation_runs':6300,'ablation_rows':18900,'total_runs':12105,'total_rows':59265}
if checks['main_runs'] != 255*21+30*15: errors.append('main arithmetic')
if checks['ablation_runs'] != 255*8*3+30*2*3: errors.append('ablation arithmetic')
if checks['total_runs'] != checks['main_runs']+checks['ablation_runs']: errors.append('total run arithmetic')
if checks['total_rows'] != checks['main_rows']+checks['ablation_rows']: errors.append('total row arithmetic')
result={'commit':commit,'errors':errors,'registration':reg,'counts':checks,'zero_errors':not errors}
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if errors: raise SystemExit('\n'.join(errors))
print(json.dumps(result,ensure_ascii=False))
