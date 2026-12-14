import io
import tarfile

import numpy as np
import pandas as pd
import pytest

from gcnalns.data.alibaba_snapshot import make_windows, read_events, scan_usage, select_windows


@pytest.mark.parametrize("chunk_rows", [1, 3, 50])
def test_unsorted_chunk_moments_event_boundaries_and_filtering(tmp_path, chunk_rows):
    meta = tmp_path / "machine_meta.csv"
    meta.write_text("m1,10,2,4,96,100,DOWN\nm2,5,1,,96,100,USING\n"
                    "m1,0,1,3,96,100,USING\nm1,19,2,5,96,100,USING\n")
    rows = [("m1", 10, 60, 30), ("m1", 0, 20, 40), ("m1", 9, 40, 60),
            ("m1", 6, 10, 101), ("m1", 8, -1, 30), ("m1", 18, 50, 80),
            ("m2", 11, 10, 12), ("m2", 20, 45, 50), ("other", 4, 2, 1),
            ("m1", 21, 0, 100), ("m1", 29, 100, 0)]
    data = "".join(f"{mid},{ts},{c},{m},,,,,\n" for mid, ts, c, m in rows).encode()
    path = tmp_path / "machine_usage.tar.gz"
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo("machine_usage.csv")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    cfg = dict(duration_s=30, window_s=10, min_samples=2, chunk_rows=chunk_rows,
               available_status=["USING"])
    events = read_events(meta)
    ids = pd.Index(["m1", "m2"], name="machine_id")
    moments, counts = scan_usage(path, ids, cfg)
    assert counts["unknown_machine"] == 1 and counts["invalid_util"] == 2
    frame = make_windows(events, ids, moments, cfg)
    assert frame.reason.tolist() == ["eligible", "no_meta", "unavailable", "few_samples",
                                     "eligible", "few_samples"]
    assert frame.samples.tolist() == [2, 0, 2, 1, 2, 1]
    assert frame.cpu_util.iloc[0] == pytest.approx(.3)
    assert frame.mem_util.iloc[0] == pytest.approx(.5)
    assert frame.cpu_var.iloc[0] == pytest.approx(.01)
    assert frame.mem_var.iloc[4] == pytest.approx(.25)
    assert frame.failure_domain_2.iloc[2] == "4"
    assert pd.isna(frame.failure_domain_2.iloc[3])
    assert np.isnan(frame.cpu_util.iloc[1])


def test_selection_is_reproducible_nonoverlapping_and_holds_out_preview():
    n = 18
    table = pd.DataFrame(dict(window=range(n), start_s=np.arange(n)*10, end_s=np.arange(1,n+1)*10,
                              cpu_util=np.arange(n)/n, mem_util=0.5, reason="eligible"))
    cfg = dict(quantiles=[.33, .67], min_machines=1, selection="evenly_spaced_by_time",
               windows_per_tier=3, preview="nearest_tier_median")
    windows, thresholds = select_windows(table, cfg)
    assert windows.equals(select_windows(table.iloc[::-1], cfg)[0])
    assert windows[windows.role == "selected"].tier.value_counts().to_dict() == dict(low=3, medium=3, high=3)
    assert (windows.role == "preview").sum() == 3
    assert windows[windows.tier == "low"].load.max() <= thresholds[0]
    assert windows[windows.tier == "high"].load.min() >= thresholds[1]
