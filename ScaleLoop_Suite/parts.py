"""Parts on top of the full model without encoder layer (FNQ). Each changes the network itself and is the same in training and at inference;
native loss, no input besides the image.

fine    "twice"   the stride-4 stage runs its second block twice with the same kernels (own BatchNorms). Depth is added where a target of a few
                  pixels still covers more than one cell; it costs no convolution weights.
scene   "answer"  the answer knows the scene, the features do not. Mean and spread of every channel of S2 - S5 over the image give two vectors per
                  image. One is added to the state of a query where its box is computed, the other where its score is computed (one number per image
                  there, because the score layer is linear), and nowhere else: neither the pyramid nor the state of a query changes. Both start at zero.
steps   "shared"  the three decoder steps are ONE layer applied three times, with one box head and one score head; every step keeps its LayerNorms.
stem    "onoff"   the second and the third convolution hand on both signs of every response z: max(z, 0) and max(b - z, 0), b learned per filter. A target
                  is dark against the sky and bright against the ground; ReLU keeps one sign, so a shape needs two filters, and more than half of the
                  response energy on small targets is thrown away in these two layers. 32 filters give 64 channels, 48 give 96. The concatenation of
                  both signs is known as CReLU (Shang et al., 2016); here it sits in the narrowest place of the network only, with a threshold of its own
                  for the second sign.
start   "loop"    the recurrent stage begins at stride 4: S2 is 128 channels wide and is one block, a stride-2 entry that reads the stem at stride 2 and the
                  first shared kernel of S3 - S5; the max-pool stays on the shortcut.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from BalanceConv_Suite.core import balance_, fan_in
from SizeWise_Suite.core import S2, S3_LATERAL, DetailLateral, SizeWiseDecoder, SizeWiseHead, _replace
from ultralytics.nn.modules.block import BasicBlock, Blocks, ConvNormLayer

CHOICES = dict(fine=(None, "twice"), scene=(None, "answer"), steps=(None, "shared"), stem=(None, "onoff"), start=(None, "loop"))
SOURCES = (S2, 5, 6, 7)  # S2, S3, S4, S5
PYRAMID = 3  # inputs of the native head
SECOND, THIRD, POOL = 1, 2, 3  # layers of the stem in front of S2
ONOFF = (32, 48)  # filters of the second and the third convolution; each gives twice as many channels


def _balance(module, reference):
    """The rule of the backbone for new convolutions; `reference` None = plain ones."""
    for m in list(module.modules()):
        if reference and type(m) is nn.Conv2d:
            balance_(m, max(1.0, math.sqrt(reference / fan_in(m))))


class OnOff(nn.Module):
    """Convolution + BatchNorm that hands on both signs of its response, the second one with its own threshold (starts at 0)."""

    def __init__(self, layer, filters):
        super().__init__()
        layer.act = nn.Identity()
        self.conv, self.bias = layer, nn.Parameter(torch.zeros(filters, 1, 1))

    def forward(self, x):
        z = self.conv(x)
        return F.relu(torch.cat([z, self.bias - z], 1), inplace=True)


def attach_start(model, seed, reference, inputs):
    """After the recurrent tail. `inputs`: channels of the stem."""
    layers = model.model
    first = layers[S2 + 1].blocks[0]
    c = first.branch2b.conv.out_channels
    if type(layers[POOL]) is not nn.MaxPool2d or first.branch2a.conv.in_channels == c:
        raise TypeError("Expected the native max-pool and S2 of R18")
    torch.manual_seed(180_000 + int(seed))
    stage, entry = Blocks(inputs, c, BasicBlock, 1, 3, "relu"), BasicBlock(c, c, 2, False)
    stage.blocks[0].short.pool = nn.MaxPool2d(3, 2, 1)
    first.branch2a, first.short = entry.branch2a, entry.short
    for m in (stage, first.branch2a, first.short):
        _balance(m, reference)
    old, new = first.branch2b.conv, stage.blocks[0].branch2b.conv
    if type(old) is not type(new) or getattr(old, "scale", 1.0) != getattr(new, "scale", 1.0):
        raise TypeError("Convolutions to share differ")
    name = "latent" if hasattr(old, "latent") else "weight"
    setattr(new, name, getattr(old, name))
    lateral = layers[S3_LATERAL]
    if type(lateral) is DetailLateral:
        lateral.detail.conv = nn.Conv2d(4 * c, lateral.detail.conv.out_channels, 1, bias=False)
    _replace(model, POOL, nn.Identity(), -1)
    _replace(model, S2, stage, -1)


def attach_stem(model, seed, reference):
    """After attach_start; the native S2 gets an entry for the wider stem."""
    layers, c = model.model, 2 * ONOFF[1]
    if [type(layers[i]) for i in (SECOND, THIRD)] != [ConvNormLayer] * 2 or layers[SECOND].conv.out_channels != ONOFF[0]:
        raise TypeError("Expected the native stem of R18")
    torch.manual_seed(190_000 + int(seed))
    third = ConvNormLayer(2 * ONOFF[0], ONOFF[1], 3, 1)
    _balance(third, reference)
    _replace(model, SECOND, OnOff(layers[SECOND], ONOFF[0]), -1)
    _replace(model, THIRD, OnOff(third, ONOFF[1]), -1)
    first = layers[S2].blocks[0]
    if first.branch2a.conv.in_channels != c:
        entry = BasicBlock(c, first.branch2a.conv.out_channels, 1, False)
        first.branch2a, first.short = entry.branch2a, entry.short
        for m in (first.branch2a, first.short):
            _balance(m, reference)


def attach_fine(model):
    blocks = model.model[S2].blocks
    if len(blocks) != 2:
        raise TypeError("Expected the two blocks of R18 at stride 4")
    block = copy.deepcopy(blocks[1])  # its own BatchNorms, still at their start
    for part in ("branch2a", "branch2b"):
        new, old = block.get_submodule(part).conv, blocks[1].get_submodule(part).conv
        name = "latent" if hasattr(old, "latent") else "weight"
        setattr(new, name, getattr(old, name))
    blocks.append(block)


def attach_steps(model):
    """After the size-wise decoder: its attention is the one that is shared."""
    head = model.model[-1]
    first, *others = head.decoder.layers
    if type(head.decoder) is not SizeWiseDecoder:
        raise TypeError("Expected the size-wise decoder")
    for layer in others:
        layer.self_attn, layer.cross_attn, layer.linear1, layer.linear2 = first.self_attn, first.cross_attn, first.linear1, first.linear2
    for heads in (head.dec_bbox_head, head.dec_score_head):
        for i in range(1, len(heads)):
            heads[i] = heads[0]


class SceneVector(nn.Module):
    """Mean and spread of every channel over the image -> two vectors per image (box, score)."""

    def __init__(self, channels, d):
        super().__init__()
        n = 2 * sum(channels)
        self.norm, self.linear1, self.linear2 = nn.LayerNorm(n), nn.Linear(n, d), nn.Linear(d, 2 * d)
        nn.init.zeros_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, maps):
        with torch.autocast(maps[0].device.type, enabled=False):  # squares of large values do not fit into half precision
            stats = [torch.var_mean(m.float(), (2, 3), unbiased=False) for m in maps]
            z = torch.cat([y for var, mean in stats for y in (mean, (var + 1e-5).sqrt())], 1).to(self.linear1.weight.dtype)
        return self.linear2(F.relu(self.linear1(self.norm(z))))[:, None].chunk(2, -1)


class SceneDecoder(SizeWiseDecoder):
    """SizeWiseDecoder without any change; its box and score layers read state + vector."""

    scene = None

    def forward(self, embed, refer_bbox, feats, shapes, bbox_head, score_head, *rest, **kw):
        box, score = self.scene
        return super().forward(embed, refer_bbox, feats, shapes, [lambda x, h=h: h(x + box) for h in bbox_head], [lambda x, h=h: h(x + score) for h in score_head], *rest, **kw)


class SceneHead(SizeWiseHead):
    """Reads the pyramid and, behind it, the four backbone stages."""

    def forward(self, x, batch=None):
        self.decoder.scene = self.scene(x[PYRAMID:])
        try:
            return super().forward(x[:PYRAMID], batch)
        finally:
            self.decoder.scene = None


def attach_scene(model, seed):
    head = model.model[-1]
    if type(head) is not SizeWiseHead or type(head.decoder) is not SizeWiseDecoder:
        raise TypeError("Expected the size-wise decoder")
    torch.manual_seed(170_000 + int(seed))
    head.scene = SceneVector([model.model[i].blocks[-1].branch2b.conv.out_channels for i in SOURCES], head.hidden_dim)
    head.f = [*head.f, *SOURCES]
    model.save = sorted(set(model.save) | set(SOURCES))
    head.__class__, head.decoder.__class__ = SceneHead, SceneDecoder
