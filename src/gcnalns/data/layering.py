"""Map raw machines to computing-continuum Nodes (Spec sec.3, sec.4, sec.5).

Implements:
* normalized capacity score cap_k
* node quality score q_k and cloud/edge/device split (top20/mid50/bottom30),
  with the volatility / capacity correction rules
* linear compute, or real_v1 hybrid compute using a fixed reference
* layer cost coefficient and base failure rate, with load/var adjusted
  lambda_k = lambda_layer * (1 + g1*load + g2*var)
* trace domains across layers with a layer-specific hash fallback
"""
from __future__ import annotations

import hashlib

import numpy as np

from ..config import Config
from ..core.model import Node
from .capacity import separate_utilization


def _hash_mod(s: str, m: int) -> int:
    h = int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)
    return h % max(1, m)


def _minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = float(values.min()), float(values.max())
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def _domain(machine, layer, groups, source):
    if source != "hash":
        level = source[-1]
        value = machine.get(f"failure_domain_{level}")
        if value is not None and str(value).strip().lower() not in ("", "nan", "<na>"):
            return f"fd{level}-{value}"
    return f"{layer}-{_hash_mod(machine['machine_id'], groups[layer])}"


def build_nodes(machines: list[dict], cfg: Config, *, capacity_mode: str | None = None,
                fd_source: str | None = None, cap_ref: float | dict | None = None,
                bounds=None) -> dict[int, Node]:
    """Map a snapshot. Hybrid's reference is supplied externally, never fit on the sample."""
    lay = cfg["layering"]
    separate = separate_utilization(cfg)
    mode = lay.get("capacity_mode", "synthetic") if capacity_mode is None else capacity_mode
    source = lay.get("fd_source", "hash") if fd_source is None else fd_source
    if source not in ("hash", "trace1", "trace2"):
        raise ValueError(f"Unknown fault domain source: {source}")
    if mode not in ("synthetic", "absolute", "hybrid"):
        raise ValueError(f"Unknown capacity mode: {mode}")
    cap_w = lay["cap_weights"]
    q_w = lay["q_weights"]
    f_std = float(cfg["f_std"])

    cpu_cap = np.array([m["cpu_cap"] for m in machines], dtype=float)
    mem_cap = np.array([m["mem_cap"] for m in machines], dtype=float)
    cpu_util = np.array([m["cpu_util"] for m in machines], dtype=float)
    mem_util = np.array([m["mem_util"] for m in machines], dtype=float)
    cpu_var = np.array([m["cpu_var"] for m in machines], dtype=float)
    mem_var = np.array([m["mem_var"] for m in machines], dtype=float)

    if mode == "synthetic":
        cap_k = cap_w["cpu"] * _minmax(cpu_cap) + cap_w["mem"] * _minmax(mem_cap)
    else:
        cap_k = cap_w["cpu"] * (1 - cpu_util) + cap_w["mem"] * (1 - mem_util)
    if mode == "hybrid":
        refs = cap_ref if isinstance(cap_ref, dict) else dict.fromkeys(lay["layers"], cap_ref)
        if any(refs.get(k) is None or not np.isfinite(refs[k]) or refs[k] <= 0 for k in lay["layers"]):
            raise ValueError("Hybrid mapping requires a fixed positive cap_ref")
        mapping = cfg["real_v1"]["mapping"]
        if bounds is None:
            bounds = (cfg.get("real_v1.protocol.bounds")[0] if isinstance(cap_ref, dict)
                      else mapping["hybrid_multiplier_bounds"])
        if not 0 < bounds[0] < bounds[1]:
            raise ValueError("Invalid multiplier bounds")
    load_k = 0.5 * cpu_util + 0.5 * mem_util
    var_k = 0.5 * cpu_var + 0.5 * mem_var
    var_norm = _minmax(var_k)

    q_k = q_w["cap"] * cap_k + q_w["load"] * (1.0 - load_k) + q_w["var"] * (1.0 - var_norm)

    n = len(machines)
    order = np.argsort(-q_k)  # descending quality
    cloud_n = int(round(lay["split"]["cloud"] * n))
    edge_n = int(round(lay["split"]["edge"] * n))
    layer_of = {}
    for rank, idx in enumerate(order):
        if rank < cloud_n:
            layer_of[idx] = "cloud"
        elif rank < cloud_n + edge_n:
            layer_of[idx] = "edge"
        else:
            layer_of[idx] = "device"

    # Correction rules: very volatile high-cap nodes capped at edge;
    # bottom-20% capacity forced to device.
    var_top20 = np.quantile(var_norm, 0.80)
    cap_bottom20 = np.quantile(cap_k, 0.20)
    for idx in range(n):
        if layer_of[idx] == "cloud" and var_norm[idx] >= var_top20:
            layer_of[idx] = "edge"
        if cap_k[idx] <= cap_bottom20:
            layer_of[idx] = "device"

    layers_cfg = lay["layers"]
    g1 = lay["failure_load_gamma1"]
    g2 = lay["failure_var_gamma2"]
    groups = cfg["fault_domain"]["groups"]

    nodes: dict[int, Node] = {}
    if mode == "hybrid":
        multiplier = np.clip(cap_k / [refs[layer_of[i]] for i in range(n)], *bounds)
    for idx, m in enumerate(machines):
        layer = layer_of[idx]
        if mode == "hybrid":
            f_k = f_std * (mapping["tier_factors"][layer] * multiplier[idx])
        else:
            f_k = f_std * (lay["fk_base"] + lay["fk_scale"] * float(cap_k[idx]))
        base_lambda = layers_cfg[layer]["base_failure_rate"]
        # Use trace-derived failure rate if provided, else layer default.
        if m.get("failure_rate") is not None:
            lam = float(m["failure_rate"])
        else:
            lam = base_lambda * (1.0 + g1 * float(load_k[idx]) + g2 * float(var_norm[idx]))
        fd = _domain(m, layer, groups, source)
        nodes[idx] = Node(
            nid=idx,
            compute=float(f_k),
            cpu_cap=float(m["cpu_cap"]),
            mem_cap=float(m["mem_cap"]),
            load=float(load_k[idx]),
            load_var=float(var_norm[idx]),
            failure_rate=lam,
            cost_coef=float(layers_cfg[layer]["cost_coef"]),
            layer=layer,
            fault_domain=fd,
            queue_wait=float(m.get("queue_wait", 0.0)),
            cpu_util=float(cpu_util[idx]) if separate else None,
            mem_util=float(mem_util[idx]) if separate else None,
        )
    return nodes
