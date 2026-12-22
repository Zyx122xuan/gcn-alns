@echo off
cd /d D:\zyx\gcn-alns
set PYTHONPATH=.;src
python -u scripts/run_formal.py results/formal_dry_dev_r3/lock.json --output results/m4_tests/dev_r3_final > results/m4_tests/dev_r3_final/progress.log 2> results/m4_tests/dev_r3_final/error.log
