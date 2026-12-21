# v1.1 回放依赖核查

在 54d3041a 的干净检出和主工作区中，results/frozen_v11/regression.py 均不存在。git ls-files、全历史文件名扫描、results/frozen_v11/SHA256SUMS 和 results/frozen_v11/sources.json 均没有该文件的登记。

results/frozen_v11/replay.py 的首行导入为 from regression import f, tr, worker, key, write_json, check。直接执行回放得到 ModuleNotFoundError: No module named regression。

同目录的 v11_search_dev harness 也有缺失的同目录模块，包括 sample.py、probe.py、regress.py、trajectory.py 和 construct.py。这些文件没有凭记忆重写，也没有作为新的回放依赖提交。历史摘要中的 975、360、493984 仍保留为历史登记值，不能视为本轮实际重跑结果。
