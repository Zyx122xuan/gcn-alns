"""F4 family I/O for scheduling, recovery and nominal cost accounting.

F4.1 and F4.2 commit device output at the edge and charge for every remote read,
including same-tier transfers. F4 retains its original per-tier stores.
All times are seconds and all volumes are decimal MB.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ..config import Config, F4_HOST_REVISIONS
from .model import Instance


@dataclass(frozen=True, slots=True)
class IO:
    seconds: float
    storage: float
    network: float


def io_defaults() -> dict:
    """Independent development parameters, not measurements or cloud tariffs."""
    return {
        "control_s": 0.001,
        "stores": {
            layer: {
                "write_latency_s": 0.001, "write_mb_s": 1000., "write_per_mb": 0.001,
                "read_latency_s": 0.001, "read_mb_s": 1000., "read_per_mb": 0.001,
            }
            for layer in ("cloud", "edge", "device")
        },
        "network_per_mb": {"cloud-device": 0.02, "cloud-edge": 0.01, "device-edge": 0.005},
    }


def io41_defaults() -> dict:
    """Independent development tariffs and two persistent storage tiers."""
    io = io_defaults()
    del io["stores"]["device"]
    io["network_per_mb"].update({
        "cloud-cloud": .001, "edge-edge": .001, "device-device": .001,
    })
    return io


def _amount(value: float, name: str, *, positive: bool = False) -> float:
    if not isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid F4 {name}: {value!r}")
    return value


def _store_io(store: dict, operation: str, mb: float) -> IO:
    latency = _amount(store[f"{operation}_latency_s"], "storage latency")
    speed = _amount(store[f"{operation}_mb_s"], "storage rate", positive=True)
    price = _amount(store[f"{operation}_per_mb"], "storage price")
    return IO(latency + mb / speed, mb * price, 0.)


def _network_io(src: str, dst: str, mb: float, cfg: Config) -> IO:
    """One positive-size remote transfer, using the unperturbed tier pair."""
    pair = "-".join(sorted((src, dst)))
    link = cfg["links"]["table"][pair]
    latency = _amount(link["lat"], "link latency")
    bandwidth = _amount(link["bw"], "bandwidth", positive=True)
    price = _amount(cfg["f4"]["io"]["network_per_mb"][pair], "network price")
    return IO(latency + mb / bandwidth, 0., mb * price)


def upload_seconds(inst: Instance, i: int, k: int, cfg: Config) -> float:
    """Length of the interruptible upload, excluding the storage commit."""
    if cfg.get("f4.revision") not in F4_HOST_REVISIONS or inst.continuum.nodes[k].layer != "device":
        return 0.
    mb = _amount(inst.meta["f4"]["output_mb"].get(str(i), 0.), "output volume")
    return _network_io("device", "edge", mb, cfg).seconds if mb else 0.


def write_io(inst: Instance, i: int, k: int, cfg: Config) -> IO:
    """One synchronous commit per replica, including a marker for empty output."""
    layer = inst.continuum.nodes[k].layer
    mb = _amount(inst.meta["f4"]["output_mb"].get(str(i), 0.), "output volume")
    upload = cfg.get("f4.revision") in F4_HOST_REVISIONS and layer == "device"
    store = cfg["f4"]["io"]["stores"]["edge" if upload else layer]
    write = _store_io(store, "write", mb)
    if upload and mb:
        transfer = _network_io("device", "edge", mb, cfg)
        return IO(transfer.seconds + write.seconds, write.storage, transfer.network)
    return write


def read_io(inst: Instance, source_layer: str, k: int, mb: float, cfg: Config, *,
            source_node: int | None = None) -> IO:
    """Read an external input (source_node=None) or a committed task output.

    For a task, source_layer is the original compute tier, even if its
    durable output now resides at a different tier.
    """
    io = cfg["f4"]["io"]
    destination = inst.continuum.nodes[k].layer
    revised = cfg.get("f4.revision") in F4_HOST_REVISIONS
    tiers = ("cloud", "edge", "device") if revised else io["stores"]
    if source_layer not in tiers or destination not in tiers:
        raise ValueError(f"Unknown F4 I/O tier: {source_layer} -> {destination}")
    if revised and source_node is not None:
        node = inst.continuum.nodes.get(source_node)
        if node is None or node.layer != source_layer:
            raise ValueError("F4 input source node and tier must match")
    if _amount(mb, "input volume") == 0:
        return IO(_amount(io["control_s"], "control delay"), 0., 0.)
    if revised:
        if source_node == k:
            return IO(_amount(cfg["links"]["local_latency"], "local latency"), 0., 0.)
        if source_layer == "device":
            if source_node is None:
                # A sensor is an external source, not a persistent store.
                return _network_io("device", destination, mb, cfg)
            source_layer = "edge"
        read = _store_io(io["stores"][source_layer], "read", mb)
        transfer = _network_io(source_layer, destination, mb, cfg)
        return IO(read.seconds + transfer.seconds, read.storage, transfer.network)

    # Preserve F4's arithmetic order, even at the last floating-point bit.
    read = _store_io(io["stores"][source_layer], "read", mb)
    if source_layer == destination:
        return read
    pair = "-".join(sorted((source_layer, destination)))
    link = cfg["links"]["table"][pair]
    latency = _amount(link["lat"], "link latency")
    bandwidth = _amount(link["bw"], "bandwidth", positive=True)
    price = _amount(io["network_per_mb"][pair], "network price")
    return IO(read.seconds + latency + mb / bandwidth, read.storage, mb * price)


def recovery_charges(inst: Instance, trace: dict, cfg: Config) -> dict[str, float]:
    """Gross recovery operations in one replay, outside the nominal objective.

    Rerouted reads may replace planned reads. Nothing here is a net invoice
    adjustment, and no charge is assigned to a mere switchover signal.
    In F4.3 an interrupted external request records only the retried file
    in recovery_reads. A restarted task still records its complete inputs.
    """
    from .schedule_eval import exec_time, require_f4_revision

    require_f4_revision(inst, cfg)
    compute = storage = network = 0.
    for i, k in trace["recovered"].items():
        compute += inst.continuum.nodes[k].cost_coef * exec_time(inst, i, k)
    for i, k in (*trace["recovered"].items(), *trace.get("retry_uploads", ())):
        write = write_io(inst, i, k, cfg)
        storage += write.storage
        network += write.network
    for entry in trace["recovery_reads"]:
        if cfg.get("f4.revision") in F4_HOST_REVISIONS:
            layer, k, mb, q = entry
        else:
            layer, k, mb = entry
            q = None
        read = read_io(inst, layer, k, mb, cfg, source_node=q)
        storage += read.storage
        network += read.network
    return {"compute": compute, "storage": storage, "network": network,
            "total": compute + storage + network}
