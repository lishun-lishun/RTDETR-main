"""Partial-channel fusion at the final P3 stage."""

import torch

from rtdetr_neck_v5.neck_st import PackedSplitStage


class P3PackedSplit(PackedSplitStage):
    """Keep the subsequent native PAN and decoder on their paired initialization."""

    def __init__(self, c1, c2, n=3, e=0.5):
        from ultralytics.nn.modules.block import RepC3

        # The YAML model builder initializes modules on CPU. Leave its RNG in
        # exactly the state produced by the RepC3 this block replaces.
        with torch.random.fork_rng(devices=[]):
            super().__init__(c1, c2, n)
        RepC3(c1, c2, n, e)
