"""Frozen entry point sharing the entire ALNS implementation."""
from copy import deepcopy

from ..config import FROZEN_CONFIG_PATH, load_config
from .alns.solver import ALNS


class RCALNS(ALNS):
    name = "RC-ALNS"

    def __init__(self, cfg=None, seed=0, ablation=None):
        frozen = load_config(FROZEN_CONFIG_PATH)
        selected = deepcopy(frozen)
        if cfg is not None:
            data = dict(cfg.data)
            impl = data.pop("verifier_impl", "v1")
            early = data.pop("verifier_e1", False)
            if impl not in ("v1", "v1.1") or type(early) is not bool or (early and impl == "v1"):
                raise ValueError("Invalid verifier configuration")
            if impl == "v1.1":
                selected.data.update(verifier_impl=impl, verifier_e1=early)
        if ablation or (cfg is not None and data not in (load_config().data, frozen.data)):
            raise ValueError("RC-ALNS is frozen. Use ALNS with a frozen variant for ablations.")
        super().__init__(selected, seed=seed)
