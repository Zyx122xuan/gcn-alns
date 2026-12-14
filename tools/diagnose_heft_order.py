"""Read-only HEFT placement and longest-path audit for the report A previews."""
from collections import defaultdict
from math import isclose
from pathlib import Path
import xml.etree.ElementTree as ET

import networkx as nx
import pandas as pd

from gcnalns.algorithms.heft import HEFT
from gcnalns.core.model import Instance
from gcnalns.core.schedule_eval import compute_schedule
from gcnalns.data.instance_builder import build_workflow
from gcnalns.data.links import build_continuum
from preview_real_capacity import preview_cases


def check_eft(wf, nodes, placements, links):
    """Independently check all eligible nodes, using the ranks assigned by HEFT."""
    graph = nx.DiGraph()
    graph.add_nodes_from(wf.tasks)
    graph.add_edges_from(wf.edges)
    priority = list(nx.lexicographical_topological_sort(
        graph, key=lambda t: (-wf.tasks[t].ranku, t)))
    queues, finish = defaultdict(list), {}
    for t in priority:
        task = wf.tasks[t]
        options = []
        for k, node in nodes.items():
            assigned = queues[k]
            if (task.resource + sum(wf.tasks[j].resource for j in assigned) > node.res_cpu + 1e-9
                    or task.mem + sum(wf.tasks[j].mem for j in assigned) > node.res_mem + 1e-9):
                continue
            arrivals = [finish[p] + links.comm_delay(placements[p], k, wf.data[p, t])
                        for p in graph.predecessors(t)]
            start = max([finish[assigned[-1]] if assigned else 0.] + arrivals)
            options.append((start + task.workload / node.compute, k))
        finish[t], chosen = min(options)
        if chosen != placements[t]:
            raise ValueError(f"Placement mismatch on task {t}")
        queues[chosen].append(t)
    return queues, finish


def replay(wf, nodes, placements, queues, links):
    """Longest path in the workflow augmented with node serialization arcs."""
    graph = nx.DiGraph()
    graph.add_nodes_from(wf.tasks)
    for a, b in wf.edges:
        delay = links.comm_delay(placements[a], placements[b], wf.data[a, b])
        graph.add_edge(a, b, delay=delay, kind="DAG")
    for queue in queues.values():
        for a, b in zip(queue, queue[1:]):
            if not graph.has_edge(a, b):
                graph.add_edge(a, b, delay=0., kind="queue")
    timeline = {}
    for t in nx.topological_sort(graph):
        start, prev = max(((timeline[p]["finish_s"] + graph[p][t]["delay"], p)
                           for p in graph.predecessors(t)), default=(0., None))
        duration = wf.tasks[t].workload / nodes[placements[t]].compute
        edge = graph[prev][t] if prev is not None else {"kind": "root", "delay": 0.}
        timeline[t] = dict(start_s=start, finish_s=start+duration, exec_s=duration,
                           blocker=prev, arc=edge["kind"], delay_s=edge["delay"])
    critical = []
    task = max(timeline, key=lambda t: timeline[t]["finish_s"])
    while task is not None:
        critical.append(task)
        task = timeline[task]["blocker"]
    return timeline, critical[::-1]


def plot_timeline(out):
    """Plot only selected tasks, using the same scale and fixed placements per mapping."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trace = pd.read_csv(out / "epigenomics_trace.csv")
    ids = [39, 37, 36, 33, 46]
    colors = ["#236899", "#107a76", "#835197", "#b6562a", "#425368"]
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False}):
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(12, 6.3))
        fig.subplots_adjust(left=.095, bottom=.115, top=.79, right=.979, hspace=.40, wspace=.21)
        fig.text(.027, .925, "Epigenomics · 节点队列顺序如何改变并行度", fontsize=18, weight="bold", color="#15334c")
        fig.text(.028, .86, "中负载窗口 5    /    每种方案固定任务部署    /    展示四个 map 任务与末任务 46，短任务省略",
                 fontsize=11, color="#465c70")
        for r, (method, title) in enumerate([("relative", "方案 1"), ("absolute", "方案 3")]):
            for col, (mode, label) in enumerate([("evaluated", "项目评估"), ("priority", "选点顺序回放")]):
                ax = axes[r, col]
                rows = trace[(trace.method == method) & (trace["mode"] == mode)].set_index("task").loc[ids]
                ax.barh(range(len(ids)), rows.exec_s, left=rows.start_s, color=colors, height=.67)
                ax.set_yticks(range(len(ids)), [f"{t} · N{k}" for t, k in zip(ids, rows.node)], fontsize=9)
                ax.invert_yaxis()
                ax.set_xlim(0, 10000)
                ax.set_title(f"{title}    {label}    {rows.finish_s.max():,.2f} 秒", loc="left",
                             color="#15334c", fontsize=11, pad=8)
                ax.tick_params(length=0, colors="#465c70")
                ax.set_axisbelow(True)
                ax.grid(axis="x", color="#d9e2e7", linewidth=.75)
                ax.spines[:].set_visible(False)
                if r:
                    ax.set_xlabel("时间（秒）", fontsize=10)
        fig.savefig(out / "epigenomics_timeline.png", dpi=300)
        fig.savefig(out / "epigenomics_timeline.svg")
        plt.close(fig)


def main():
    out = Path("results/real_v1/preview_v2")
    reference = pd.read_csv(out / "heft.csv").set_index("iid")
    summaries, details = [], []
    for cfg, key, sample, nodes, workflows, *_ in preview_cases():
        continuum, links = build_continuum(nodes, cfg, materialize=True)
        for raw, meta in workflows:
            iid = f"preview_{raw['name']}_{key['tier']}_{key['method']}_real"
            wf = build_workflow(raw, cfg)
            instance = Instance(iid, wf, continuum, 0, 0, meta)
            solution = HEFT(cfg).schedule(instance)
            actual = compute_schedule(instance, solution, links, cfg)
            place = {t: solution.placement[t][0] for t in wf.tasks}
            queues, eft = check_eft(wf, nodes, place, links)
            if not isclose(reference.loc[iid, "makespan_s"], actual.cmax, rel_tol=1e-12):
                raise ValueError(f"Cannot reproduce {iid}")
            changed = [k for k in nodes if queues[k] != solution.order[k]]
            summaries.append(dict(iid=iid, workflow=wf.name, **key, tasks=len(place),
                                  changed_queues=len(changed), evaluated_s=actual.cmax,
                                  priority_s=max(eft.values()), difference_s=actual.cmax-max(eft.values())))
            for mode, seq, expected in (("evaluated", solution.order, actual.eff_finish),
                                        ("priority", queues, eft)):
                timeline, path = replay(wf, nodes, place, seq, links)
                for t, row in timeline.items():
                    if not isclose(row["finish_s"], expected[t], rel_tol=1e-12):
                        raise ValueError(f"Task replay mismatch: {iid} {mode} {t}")
                if wf.name != "Epigenomics" or key["tier"] != "medium":
                    continue
                jobs = ET.parse(Path("data/raw/pegasus_dax") / meta["file"]).getroot().findall("{*}job")
                for t, row in timeline.items():
                    k = place[t]
                    details.append(dict(**key, mode=mode, task=t, dax_id=jobs[t].get("id"),
                                        name=jobs[t].get("name"), node=k, machine_id=sample.iloc[k].machine_id,
                                        layer=nodes[k].layer, compute=nodes[k].compute,
                                        queue_position=seq[k].index(t)+1,
                                        critical_step=path.index(t)+1 if t in path else 0, **row))
    pd.DataFrame(summaries).to_csv(out / "order_audit.csv", index=False)
    pd.DataFrame(details).to_csv(out / "epigenomics_trace.csv", index=False)
    plot_timeline(out)


if __name__ == "__main__":
    main()
