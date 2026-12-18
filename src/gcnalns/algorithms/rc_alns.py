"""Frozen entry point sharing the entire ALNS implementation."""
from copy import deepcopy

from ..config import FROZEN_CONFIG_PATH, load_config
from .alns.solver import ALNS


class RCALNS(ALNS):
    name = "RC-ALNS"

    def __init__(self, cfg=None, seed=0, ablation=None):
        frozen = load_config(FROZEN_CONFIG_PATH)
        if ablation or (cfg is not None and cfg.data not in (load_config().data, frozen.data)):
            raise ValueError("RC-ALNS is frozen. Use ALNS with a frozen variant for ablations.")
        super().__init__(deepcopy(frozen), seed=seed)
