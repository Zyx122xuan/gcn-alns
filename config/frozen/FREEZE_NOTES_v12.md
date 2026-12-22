# RC-ALNS v1.2 freeze note

`config/frozen/rc_alns_v12.yaml` and `config/frozen/ablations_v12/` remain preserved as historical artifacts from the first freeze. They are superseded for new runs because the first diagnostic runner passed `empty_fix=False` directly to the scheduler and therefore did not exercise the `variant: b` behavior represented by the registered baseline.

The r2 freeze uses `config/frozen/rc_alns_v12_r2.yaml` and `config/frozen/ablations_v12_r2/`. It makes `alternating: true` and `empty_fix: true` explicit. The scheduler rejects missing or unknown `v12` keys and rejects either switch when false. The formal CLI records a runtime configuration digest and the r2 regression lock uses the formal entry with a deterministic fixed-iteration clock for the 45-trajectory behavior check.

No historical result or first-freeze file is deleted or modified.


The r2 freeze is voided because `v12.max_rounds` was mistakenly written as 4. The r3 freeze sets it to null and applies the four-round cap only through the regression entry point.
