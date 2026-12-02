"""Single-edge Neck variants with input transforms folded into the RepC3 projections."""

import torch
from torch import nn


class _FoldableInputRepC3(nn.Module):
    """Native RepC3 with an input transform shared by its two pointwise projections."""

    def __init__(self, c1, c2, n=1, e=1.0):
        super().__init__()
        from ultralytics.nn.modules.block import RepC3

        if c1 % 2:
            raise ValueError("Expected a concatenation of two equal-width Neck features")
        native = RepC3(c1, c2, n=n, e=e)
        self.cv1, self.cv2, self.m, self.cv3 = native.cv1, native.cv2, native.m, native.cv3
        self.branch_channels = c1 // 2
        # Cache the checkpoint flag in Python to avoid a CUDA scalar read during inference.
        self.register_buffer("_folded", torch.tensor(False))
        self.deployed = False

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.deployed = bool(self._folded.item())

    def forward(self, x):
        if not self.deployed:
            x = self.transform_input(x)
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))

    @torch.no_grad()
    def switch_to_deploy(self):
        """Fold the input transform once. Model.fuse() subsequently handles native Conv/BN layers."""
        if not self.deployed:
            for projection in (self.cv1, self.cv2):
                self.fold_weight(projection.conv.weight)
            self._folded.fill_(True)
            self.deployed = True
        return self


class CoarseScaleRepC3(_FoldableInputRepC3):
    """Attenuate the 2x-upsampled P4 input before merging it with P3."""

    scale = 0.25

    def transform_input(self, x):
        coarse, lateral = x.chunk(2, dim=1)
        return torch.cat((coarse * self.scale, lateral), dim=1)

    def fold_weight(self, weight):
        weight[:, :self.branch_channels].mul_(self.scale)


class GSDown(nn.Module):
    """GSConvE downsampling that leaves the two channel groups in native order."""

    def __init__(self, c1, c2, k=3, s=2):
        super().__init__()
        from ultralytics.nn.extra_modules.block import GSConvE
        from ultralytics.nn.modules.conv import Conv

        if c2 % 2:
            raise ValueError("GSDown requires an even output width")
        # Model construction happens on CPU. Preserve native initialization for all following layers.
        with torch.random.fork_rng(devices=[]):
            native = GSConvE(c1, c2, k=k, s=s)
        Conv(c1, c2, k=k, s=s)
        self.cv1, self.cv2 = native.cv1, native.cv2

    def forward(self, x):
        retained = self.cv1(x)
        return torch.cat((retained, self.cv2(retained)), dim=1)


class ShuffleFoldRepC3(_FoldableInputRepC3):
    """Consume [GSDown output, lateral P4]. Only the GSDown channels are interleaved."""

    def __init__(self, c1, c2, n=1, e=1.0):
        super().__init__(c1, c2, n=n, e=e)
        if self.branch_channels % 2:
            raise ValueError("The GSDown stream needs two equally sized channel groups")
        shuffle = torch.arange(self.branch_channels).reshape(2, -1).T.reshape(-1)
        order = torch.cat((shuffle, torch.arange(self.branch_channels, c1)))
        self.register_buffer("_order", order, persistent=False)

    def transform_input(self, x):
        return x.index_select(1, self._order)

    def fold_weight(self, weight):
        # W @ x[order] == W[:, inverse_order] @ x.
        weight.copy_(weight.index_select(1, self._order.argsort()))
