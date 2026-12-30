# GCN-ALNS: Recovery-Latency-Constrained Hybrid Fault-Tolerant Scheduling

Reference implementation of **Recovery-Latency-Constrained Hybrid Fault-Tolerant
Scheduling for DAG Workflows in the Computing Continuum (RLC-HFTSP)** and the
**GCN-ALNS** solver, together with the full experimental pipeline (baselines,
ablations, sensitivity and scalability studies).

The search chooses execution nodes and active replication or passive
recomputation for each task. A fixed priority rule and recovery policy
determine the schedule. Historical profiles constrain additional workflow
duration and charge a delay penalty. F4 profiles have a separate recovery promise.

## F4.2 development model

[F4.2 恢复延期与核验](docs/MODEL_F42_ZH.md) · [部署、资源与恢复选点](docs/MODEL_F41_ZH.md) · [数据路径与计费](docs/F41_IO_ZH.md)

[快速验证与单例计时](docs/FAST_F42_ZH.md) · [按任务时长加备份的基线](docs/LONGEST_FIRST_F42_ZH.md)

[V3.1 搜索与原 V3](docs/V31_F42_ZH.md) · [BA-HEFT 低价及组合基线](docs/BA_RULES_F42_ZH.md) · [搜索主机的最长优先基线](docs/LONGEST_FIRST_SEARCH_F42_ZH.md)

[V3.2 必要备份判定、恢复节点和关键依赖链](docs/V32_F42_ZH.md) · 显式选择 `RC-ALNS-v3.2`，保留 V3、V3.1 及原默认算法列表。

[V3.3 交替继承、提前裁剪与可选故障池刷新](docs/V33_F42_ZH.md) · [同预算开发小试](results/v33_dev/pilot_f42_01/REPORT_ZH.md) · 显式选择 `RC-ALNS-v3.3`，默认关闭刷新。

The [195 development inputs](docs/F4_INPUTS_ZH.md#dev195) can be loaded from
a clean checkout. The repository includes the [CPU and memory measurements](data/real/dev195_utilization.csv.gz)
for the exact machine/window pairs used by this panel and [derived file volumes](data/real/dev195_inputs.json)
for its five Pegasus workflows. No full Alibaba table or DAX download is needed.
Verify the inputs from the repository root without running a search:

```shell
python -B tools/dev195_inputs.py
```

Use `load_f42_config()` for both loading and evaluation. W bounds the extra
time until an interrupted task's first committed result relative to its
normal first commit. A device upload can interrupt that task. Input read
failures affect the deadline only. Time to resume and time to the first
result are diagnostics. The provisional tight, medium and loose W limits
are 0.35, 0.60 and 1.50 times the same single-copy HEFT reference used for D.

The following command audits one fixed chain. It meets the 12.070 s
delivery deadline and fails W because 4.040 s exceeds 3.621 s.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m gcnalns.experiments.verify_f4 --f42 --check-grid
```

## F4.1 profile

[F4.1 问题建模与核验](docs/MODEL_F41_ZH.md) · [数据路径与计费](docs/F41_IO_ZH.md) · [输入与定价](docs/F4_INPUTS_ZH.md)

Use `load_f41_config()` for loading and evaluation. Recovery placement
accounts for assigned work. Remote reads include same-tier transfers.
Devices upload outputs to edge storage and wait for confirmation. Each node
has one serial slot. The F4 resumption definition and W values are unchanged.
The new prices and load weight are provisional. The command below audits
one fixed deployment without running a search or a batch.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m gcnalns.experiments.verify_f4 --f41 --check-grid
```

## F4 development model

[F4 问题建模与核验](docs/MODEL_F4_ZH.md) · [输入与定价](docs/F4_INPUTS_ZH.md) · [存储与账单](docs/F4_IO_ZH.md)

Use `load_f4_config()` for both loading and evaluation. F4 bounds final
delivery and actual resumption independently. Healthy queues continue
during detection when their inputs are available. Confirmed outputs
survive on independent tier stores. The objective includes nominal
compute, storage and cross-tier transfer charges. Service tiers, demand
proxies and prices are provisional. No formal F4 results are claimed.

To audit the built-in fixed two-task example without search or a batch run:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m gcnalns.experiments.verify_f4 --check-grid
```

## F3 development model

See [F3 建模与验证说明](docs/MODEL_F3_ZH.md) for the equations, assumptions,
event coverage and verification examples. Use `load_f3_config()` for both
loading and scheduling. This opts into separate CPU and memory utilization,
a dispatch pause during detection, on-demand recovery transfers and
per-receiver source billing. Historical F2 configurations remain available.
To check a single deployment without running a search, from the repo root:

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
python -B -m gcnalns.experiments.verify_f3 results/real_v1/v5/supplement/real_medium/instances/dev100_CyberShake_high_h6_loose_real.json
```

The command uses a single BA-HEFT placement unless given a JSON deployment
via `--deployment`. Snapshots requesting machine/window pairs outside the
195-instance panel still require the local Alibaba window table.

## Budget v2 development panel

The frozen main method is **RC-ALNS**. **Standard-GA** is the standard genetic
algorithm baseline configured by `reproductions.standard_ga`. The frozen v1
YAML retains its original key for checksum compatibility. **RA-MOMA-exact**
uses the shared verifier for recovery risk and feasibility. The main table
reports the raw and `+RA` baselines. The appendix adds `+RA+R1`.

Run the serial development panel from the repository root with `src` on
`PYTHONPATH` and one BLAS thread. Use an empty output directory for a new run.

```powershell
python -m gcnalns.experiments.run_budget_v2 --out results/budget_v2_repeat
python -m gcnalns.experiments.budget_report --out results/budget_v2_repeat
```

For the development pilot only, the `exact` stage also supports independent
workers. Run `--stage rc`, `--stage constructive` and `--stage search` serially,
then `--stage exact --workers 24` with the same output directory before reporting.
A closed serial prefix of complete instances in `exact.jsonl` is retained.
Workers write through the parent to `exact_parallel.jsonl`. Each trajectory
uses one process CPU clock. The report separates batches by worker count.

## Layout

```
config/default.yaml          all parameters & seeds (single source of truth)
src/gcnalns/
  config.py                  config loader
  core/                      data model, DAG analysis, schedule eval, fault set, recovery verifier, cost
  data/                      synthetic generators, Pegasus/Alibaba parsers, layering, links, SLA, instance builder
  algorithms/                HEFT/PEFT + baselines + ALNS + GCN-ALNS (all share one recovery verifier)
  gcn/                       feature extraction, dataset, GCN model, training, inference
  eval/                      metrics + CSV aggregation
  experiments/              orchestration (main / ablation / sensitivity / scalability)
  viz/                       plotting (reads CSV only)
tests/                       recovery-verifier golden-case tests
tools/                       offline analysis, report, and debug scripts
scripts/                     cost-fix rerun drivers (run from anywhere; they cd to repo root)
docs/                        progress notes and handoff writeups
data/{raw,instances}         raw datasets & generated instance JSON
results/{raw_json,csv,figures,logs}
```

## Install

```bash
python -m venv .venv && . .venv/Scripts/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
# torch / torch-geometric: install the build matching your platform first, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install torch-geometric
pip install -e .
```

> The scheduling pipeline (data, baselines, recovery verifier, ALNS, metrics,
> plots) runs **without** torch. Only GCN training / GCN-ALNS require
> torch + torch-geometric.

## Datasets

- **Workflows (DAG input):** Pegasus scientific workflows
  (Montage, CyberShake, Epigenomics, LIGO, SIPHT) via
  [WfCommons / WorkflowHub](https://wfcommons.org). Place JSON under `data/raw/workflows/`.
- **Resources:** [Alibaba cluster-trace-v2018](https://github.com/alibaba/clusterdata)
  `machine_meta` / `machine_usage`. Place under `data/raw/alibaba/`.

Until real data is present, synthetic generators (`gcnalns.data.synthetic`)
produce inputs with the same schema, so the entire pipeline is runnable
end-to-end immediately.

## Quick start

```bash
# 1. generate experiment instances (synthetic by default)
python -m gcnalns.data.instance_builder --out data/instances --n 20

# 2. run baselines + ALNS on the instances, write raw JSON + CSV
python -m gcnalns.experiments.run_main --instances data/instances --out results

# 3. (optional) build GCN training data, train, run GCN-ALNS
python -m gcnalns.gcn.dataset --instances data/instances --out data/gcn
python -m gcnalns.gcn.train --data data/gcn --out results/gcn_model.pt

# 4. plots
python -m gcnalns.viz.plots --csv results/csv --out results/figures

# 5. interactive dashboard (filters the runs in results/csv/runs.csv)
streamlit run src/gcnalns/viz/dashboard.py
```

## Correctness gate

Per the experiment spec, the **recovery verifier** is implemented and unit
tested first; every algorithm calls the *same* verifier so SLA feasibility is
judged identically across methods. See `tests/test_recovery_verifier.py`.

## Independent evaluation

The frozen protocol in `data/protocols/independent_v1/protocol.json` separates
60 learning inputs, 15 validation inputs and 90 newly generated solver-test
instances. The GCN teacher sees only train/val; infeasible solver-test instances
are retained. Train a new model with auditable provenance before using `test`:

```powershell
$env:PYTHONPATH="src"
python -m gcnalns.gcn.dataset --protocol data/protocols/independent_v1/protocol.json --out data/gcn_independent_v1 --workers 8
python -m gcnalns.gcn.train --data data/gcn_independent_v1 --out results/independent_v1/gcn_model.pt --device cuda:0
python -m gcnalns.experiments.run_main --protocol data/protocols/independent_v1/protocol.json --split val --out results/independent_v1/validation --model-path results/independent_v1/gcn_model.pt --algorithms ALNS GCN-ALNS --workers 8
# After fixing the model and parameters:
python -m gcnalns.experiments.run_main --protocol data/protocols/independent_v1/protocol.json --split test --out results/independent_v1/test --model-path results/independent_v1/gcn_model.pt --workers 8
```

Each new experiment stores a version manifest and deployment snapshots. Resuming
requires the same inputs, configuration, model, code and study parameters.
Historical `results/raw_json` records lack those manifests; use a fresh output
directory for new runs. The earlier quick-start commands describe development
runs, not held-out evaluation. Full details: [evaluation handoff](docs/INDEPENDENT_EVALUATION_HANDOFF.md).
