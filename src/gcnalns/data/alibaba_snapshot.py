"""Stream Alibaba v2018 to machine-by-hour moments, then join events as of window start."""
import argparse
import json
import tarfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config
from ..utils.provenance import file_hash, write_manifest
from .alibaba_parser import META_COLS, USAGE_COLS


@contextmanager
def csv_stream(path):
    path = Path(path)
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            member = archive.next()
            if not member or not member.isfile() or Path(member.name).name != path.name[:-7] + ".csv":
                raise ValueError(f"Expected single CSV matching {path.name}")
            with archive.extractfile(member) as stream:
                yield stream
    else:
        with path.open("rb") as stream:
            yield stream


def read_events(path):
    with csv_stream(path) as stream:
        meta = pd.read_csv(stream, names=META_COLS, header=None, dtype={
            "machine_id": str, "failure_domain_1": "string", "failure_domain_2": "string"})
    if meta[["machine_id", "time_stamp", "status"]].isna().any().any():
        raise ValueError("Incomplete machine event")
    if meta.duplicated(["machine_id", "time_stamp"]).any():
        raise ValueError("Ambiguous machine event at same timestamp")
    return meta.sort_values("time_stamp", kind="stable").reset_index(drop=True)


def scan_usage(path, ids, cfg):
    """Accumulate counts, sums and squared sums in percent units over unsorted chunks."""
    duration, width = cfg["duration_s"], cfg["window_s"]
    if width <= 0 or duration <= 0 or duration % width or cfg["min_samples"] <= 0:
        raise ValueError("Expected positive samples and whole windows")
    n = len(ids) * (duration // width)
    moments = np.zeros((5, n), dtype=np.float64)
    counts = Counter()
    with csv_stream(path) as stream, pd.read_csv(
            stream, header=None, names=USAGE_COLS, usecols=[0, 1, 2, 3],
            chunksize=cfg["chunk_rows"], dtype={"machine_id": str}) as chunks:
        for index, chunk in enumerate(chunks):
            mid = ids.get_indexer(chunk.machine_id)
            ts = chunk.time_stamp.to_numpy()
            cpu = chunk.cpu_util_percent.to_numpy(dtype=float)
            mem = chunk.mem_util_percent.to_numpy(dtype=float)
            in_time = (ts >= 0) & (ts < duration)
            good = (cpu >= 0) & (cpu <= 100) & (mem >= 0) & (mem <= 100)
            counts["rows"] += len(ts)
            counts["outside_time"] += int((~in_time).sum())
            counts["unknown_machine"] += int((in_time & (mid < 0)).sum())
            counts["invalid_util"] += int((in_time & (mid >= 0) & ~good).sum())
            valid = in_time & (mid >= 0) & good
            if not valid.all():
                ts, mid, cpu, mem = ts[valid], mid[valid], cpu[valid], mem[valid]
            bucket = (ts.astype(np.int64) // width) * len(ids) + mid
            for acc, weights in zip(moments, (None, cpu, mem, cpu*cpu, mem*mem)):
                acc += np.bincount(bucket, weights=weights, minlength=n)
            if index % 25 == 0:
                print(f"Scanned {counts['rows']:,} rows", flush=True)
    counts["valid"] = int(moments[0].sum())
    return moments, dict(counts)


def scan_cached(meta, usage, cfg, cache):
    """Reuse only matching input bytes, machine order and time grid."""
    events = read_events(meta)
    ids = pd.Index(sorted(events.machine_id.unique()), name="machine_id")
    print("Event status:", events.status.value_counts().to_dict(), flush=True)
    signature = dict(meta=meta.name, meta_sha256=file_hash(meta), usage=usage.name,
                     usage_sha256=file_hash(usage), duration_s=cfg["duration_s"],
                     window_s=cfg["window_s"], scan_version=1)
    if cache.exists():
        with np.load(cache) as z:
            if json.loads(str(z["signature"])) == signature:
                return events, ids, z["moments"], json.loads(str(z["counts"])), signature
    moments, counts = scan_usage(usage, ids, cfg)
    temp = cache.with_suffix(".tmp.npz")
    np.savez(temp, signature=json.dumps(signature), counts=json.dumps(counts), moments=moments)
    temp.replace(cache)
    return events, ids, moments, counts, signature


def make_windows(events, ids, moments, cfg):
    starts = np.arange(0, cfg["duration_s"], cfg["window_s"], dtype=events.time_stamp.dtype)
    grid = pd.MultiIndex.from_product([starts, ids], names=["start_s", "machine_id"])
    table = pd.merge_asof(grid.to_frame(index=False), events, by="machine_id",
                          left_on="start_s", right_on="time_stamp", direction="backward")
    table["window"] = table.start_s // cfg["window_s"]
    table["end_s"] = table.start_s + cfg["window_s"]
    table["samples"] = moments[0].astype(int)
    denom = np.where(moments[0] > 0, moments[0], np.nan)
    for i, key in enumerate(("cpu", "mem"), 1):
        mean = moments[i] / denom
        table[key + "_util"] = mean / 100
        table[key + "_var"] = np.maximum(0, moments[i+2] / denom - mean**2) / 10000
    table["reason"] = np.select(
        [table.time_stamp.isna(), ~table.status.isin(cfg["available_status"]),
         ~(table.cpu_num.gt(0) & table.mem_size.between(0, 100, inclusive="right")),
         table.samples.lt(cfg["min_samples"])],
        ["no_meta", "unavailable", "bad_capacity", "few_samples"], default="eligible")
    return table.rename(columns={"cpu_num": "cpu_cap", "mem_size": "mem_cap",
                                "time_stamp": "event_s"})


def select_windows(table, cfg):
    if (cfg["selection"], cfg["preview"]) != ("evenly_spaced_by_time", "nearest_tier_median"):
        raise ValueError("Unknown window selection rule")
    kept = table[table.reason == "eligible"]
    if kept.empty:
        raise ValueError("No eligible machine windows")
    windows = table.groupby("window")[["start_s", "end_s"]].first()
    windows = windows.join(pd.crosstab(table.window, table.reason))
    windows = windows.join(kept.groupby("window")[["cpu_util", "mem_util"]].mean())
    windows["load"] = (windows.cpu_util + windows.mem_util) / 2
    windows["tier"] = "excluded"
    windows["role"] = "unused"
    pool = windows[windows.eligible >= cfg["min_machines"]].load
    lo, hi = pool.quantile(cfg["quantiles"])
    if not lo < hi:
        raise ValueError("Insufficient distinct cluster loads")
    windows.loc[pool.index, "tier"] = np.select([pool <= lo, pool >= hi],
                                                ["low", "high"], default="medium")
    count = cfg["windows_per_tier"]
    for level in ("low", "medium", "high"):
        series = windows.loc[windows.tier == level, "load"]
        if count < 1 or len(series) < count + 1:
            raise ValueError(f"Not enough {level} windows for selection plus preview")
        example = (series - series.median()).abs().idxmin()
        windows.loc[example, "role"] = "preview"
        remaining = series.drop(example).index
        pos = np.rint(np.linspace(0, len(remaining)-1, count)).astype(int)
        windows.loc[remaining[pos], "role"] = "selected"
    return windows, [float(lo), float(hi)]


def export_windows(events, ids, moments, counts, signature, cfg, out):
    table = make_windows(events, ids, moments, cfg)
    windows, thresholds = select_windows(table, cfg)
    table = table.join(windows[["tier", "role"]], on="window")
    path = out / "alibaba_v2018_machine_windows.parquet"
    table.to_parquet(path, engine="pyarrow", index=False, compression="zstd")
    windows.to_csv(out / "alibaba_windows.csv")
    # Inventory only. No future inventory values are joined into individual snapshots.
    last = events[events.time_stamp < cfg["duration_s"]].drop_duplicates("machine_id", keep="last")
    domains = []
    for key in ["failure_domain_1", "failure_domain_2"]:
        for domain, n in last[key].value_counts().items():
            domains.append(dict(field=key, domain=domain, machines=n))
    pd.DataFrame(domains).to_csv(out / "alibaba_domains.csv", index=False)
    summary = dict(raw=signature, config=cfg, cache=path.name, cache_sha256=file_hash(path),
                   usage=counts, machines=len(ids), events=len(events), thresholds=thresholds,
                   status=events.status.value_counts().to_dict(),
                   events_outside_duration=int((events.time_stamp >= cfg["duration_s"]).sum()),
                   inventory_machines=len(last),
                   inventory={k: last[k].value_counts().to_dict() for k in ["cpu_num", "mem_size"]},
                   missing_fd2_events=int(events.failure_domain_2.isna().sum()),
                   missing_fd2_machines=int(events.loc[events.failure_domain_2.isna(), "machine_id"].nunique()),
                   missing_fd2_eligible=int(((table.reason == "eligible") & table.failure_domain_2.isna()).sum()),
                   machine_windows=len(table), reasons=table.reason.value_counts().to_dict(),
                   selected_reasons=table.loc[table.role == "selected", "reason"].value_counts().to_dict(),
                   machines_by_reason=table.groupby("reason").machine_id.nunique().to_dict())
    write_manifest(summary, out / "alibaba_manifest.json")
    print(json.dumps(summary, indent=2))
    print(windows.groupby(["tier", "role"]).agg({"load": ["mean", "count"], "eligible": ["min", "max"]}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, default=Path("data/raw/alibaba_v2018"))
    cli.add_argument("--out", type=Path, default=Path("data/real"))
    cli.add_argument("--config")
    cli.add_argument("--scan-only", action="store_true")
    args = cli.parse_args()
    cfg = load_config(args.config)["real_v1"]["trace"]
    args.out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in ("machine_meta", "machine_usage"):
        archive, plain = args.raw / f"{name}.tar.gz", args.raw / f"{name}.csv"
        if not archive.is_file() and not plain.is_file():
            raise FileNotFoundError(f"Expected {archive} or {plain}")
        paths.append(archive if archive.is_file() else plain)
    data = scan_cached(*paths, cfg, args.out / "alibaba_v2018_usage_moments.npz")
    print(data[3], flush=True)
    if not args.scan_only:
        export_windows(*data, cfg, args.out)


if __name__ == "__main__":
    main()
