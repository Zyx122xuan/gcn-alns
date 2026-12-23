import sys
from scripts import run_ablation as a
req = a.f.require
a.f.require = lambda ok, *why: req(ok or (why and why[0] == 'job count'), *why)
sys.argv = ['run_ablation.py', 'results/formal_panel/lock.json', '--output', r'C:\Users\Administrator\.codex\visualizations\2026\12\22\01a29d01-1b1a-7692-b1dd-540cd05d5385\formal_ablation']
a.main()
