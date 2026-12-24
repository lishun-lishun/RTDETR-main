"""SizeWise: three changes of RT-DETR-R18 for small targets when the detector is trained from scratch. One forward path, native loss.

backbone  Balanced convolutions with a training-only detail gain (BalanceConv_Suite). Merged into plain R18 for inference.
neck      parts, joined with "+":
          "topdown"  the bottom-up path (layers 20-25) is removed. The decoder reads X3, Y4 and Y5. With the size prior of the
                     decoder every query reads the level that fits its size, so the detail of X3 need not be carried to P4 and P5.
          "detail"   S2, rearranged to stride 8 (space to depth, no sample is lost), joins the lateral of S3.
          "shared"   one set of kernels for all pyramid levels, every level keeps its own BatchNorm.
decoder   "sizewise"  every quantity is measured in box sides. In native RT-DETR the size of a target hardly reaches the decoder:
                      the position MLP reads sides that differ by 0.01 between an 8 px and a 16 px target, the level weights do
                      not depend on the box, and one unit of the centre output is a step of 160 px in the middle of the image.
              position  computed from the centre and log2(side / 8 px)
              sampling  the level weights start from the level whose cells fit the reference box
              steps     the centre moves by box sides, in the encoder head and in every decoder layer

`attach` changes a native model in place. Native parameters that remain keep their names and initial values, new ones come from
isolated generators, and the default random stream is not advanced.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from BalanceConv_Suite import core as balance
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.transformer import DeformableTransformerDecoder, DeformableTransformerDecoderLayer, MSDeformAttn
from ultralytics.nn.modules.utils import multi_scale_deformable_attn_pytorch
from ultralytics.nn.tasks import RTDETRDetectionModel

NECK_PARTS = ("topdown", "detail", "shared")
DECODERS = (None, "sizewise")
DEFAULTS = dict(balance=None, gain=None, neck=None, decoder=None)
S2, S3_LATERAL, Y4, Y5, PAN = 4, 17, 15, 10, range(20, 26)
IMGSZ = 640
BASE_SIDE = 8 / IMGSZ  # log_size is 0 at 8 px and 1 at 128 px
FIT_CELLS = 4.0  # a box that spans this many cells of a level belongs to it
EDGE = 1e-4


def settings(cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    if set(cfg) != set(DEFAULTS):
        raise ValueError(f"Unknown keys {sorted(set(cfg) - set(DEFAULTS))}")
    parts = [] if cfg["neck"] is None else cfg["neck"].split("+")
    if parts != [p for p in NECK_PARTS if p in parts] or cfg["decoder"] not in DECODERS:
        raise ValueError(f"neck: parts of {NECK_PARTS} in this order, joined with '+'; decoder: one of {DECODERS}")
    if cfg["balance"] or cfg["gain"]:
        part = balance.settings(dict(balance=cfg["balance"], gain=cfg["gain"]))
        cfg.update(balance=part["balance"], gain=part["gain"])
    if cfg == DEFAULTS:
        raise ValueError("Enable at least one part; use the native model otherwise")
    return cfg


# ---------------------------------------------------------------- neck


class DetailLateral(nn.Module):
    """Lateral of S3 plus S2 at stride 8. Both are normalised before the sum."""

    def __init__(self, lateral, c2):
        super().__init__()
        self.lateral = lateral
        self.detail = Conv(4 * c2, lateral.conv.out_channels, 1, act=False)
        self.detail.bn.eps, self.detail.bn.momentum = lateral.bn.eps, lateral.bn.momentum

    def forward(self, x):
        s3, s2 = x
        return self.lateral(s3) + self.detail(F.pixel_unshuffle(s2, 2))


def _replace(model, i, module, source):
    """Put `module` at layer i; it reads the layers `source`."""
    module.i, module.f, module.type, module.np = i, source, type(module).__name__, sum(p.numel() for p in module.parameters())
    model.model[i] = module
    model.save = sorted(set(model.save) | {j for j in (source if isinstance(source, list) else [source]) if j != -1})


def _attach_topdown(model):
    """Layers 20-25 become identities; 22 hands Y4 and 25 hands Y5 to the decoder, whose input projections stay native."""
    layers = model.model
    if [type(layers[i]).__name__ for i in PAN] != ["Conv", "Concat", "RepC3"] * 2 or [layers[21].f, layers[24].f] != [[-1, Y4], [-1, Y5]]:
        raise TypeError("Expected the native bottom-up path at layers 20-25")
    for i in PAN:
        _replace(model, i, nn.Identity(), {PAN[2]: Y4, PAN[5]: Y5}.get(i, -1))


def _attach_detail(model, seed):
    lateral = model.model[S3_LATERAL]
    if type(lateral) is not Conv or lateral.f != 5:
        raise TypeError("Expected the native lateral of S3 at layer 17")
    torch.manual_seed(130_000 + int(seed))
    c2 = model.model[S2].blocks[-1].branch2b.conv.out_channels
    _replace(model, S3_LATERAL, DetailLateral(lateral, c2), [5, S2])


def _attach_shared(model):
    """The PAN concatenations are reordered to (semantic, detail) like the top-down ones, so a shared kernel sees the same role in
    the same channels. Shared: the fusion blocks, the two laterals, the two stride-2 convolutions, the decoder projections."""
    layers = model.model
    pan = type(layers[PAN[0]]) is not nn.Identity
    if pan:
        layers[21].f, layers[24].f = [Y4, -1], [Y5, -1]
    proj = layers[-1].input_proj
    groups = [(layers[19], [layers[14], layers[22], layers[25]] if pan else [layers[14]]), (layers[Y4], [layers[Y5]]), (proj[0], list(proj[1:]))]
    for ref, others in groups + ([(layers[20], [layers[23]])] if pan else []):
        for m in others:
            for (a, x), (b, y) in zip(m.named_modules(), ref.named_modules(), strict=True):
                if a != b or type(x) is not type(y):
                    raise TypeError("Blocks to share differ")
                if isinstance(x, nn.Conv2d):
                    x.weight = y.weight


# ---------------------------------------------------------------- decoder


def log_size(b):
    """(cx, cy, w, h) normalised -> the centre and log2(side / 8 px) / 4."""
    return torch.cat([b[..., :2], torch.log2(b[..., 2:].clamp_min(1e-3)) / 4 - math.log2(BASE_SIDE) / 4], -1)


def fitting_level(size, shapes):
    """(bs, n): log2 of the side (geometric mean of w and h) in cells of the finest level over FIT_CELLS, clipped to the pyramid."""
    cells = math.log2(BASE_SIDE * math.sqrt(shapes[0][0] * shapes[0][1]) / FIT_CELLS)
    return (2 * size[..., 2:].sum(-1) + cells).clamp(0, len(shapes) - 1)


def step(ref, d):
    """The centre moves by d box sides; the size gets the native update, which is a step of log size for small boxes."""
    centre = torch.addcmul(ref[..., :2], d[..., :2], ref[..., 2:].detach()).clamp(EDGE, 1 - EDGE)
    return torch.cat([centre, torch.sigmoid(d[..., 2:] + torch.logit(ref[..., 2:], eps=1e-5))], -1)


class SizeWiseHead(RTDETRDecoder):
    """Native head; only the centre of the encoder proposals moves by sides of the anchor instead of by logits. The decoder receives
    boxes, not logits."""

    def _get_decoder_input(self, feats, shapes, dn_embed=None, dn_bbox=None):
        bs, n = len(feats), self.num_queries
        anchors, valid = self._generate_anchors(shapes, dtype=torch.float32, device=feats.device)
        features = self.enc_output(valid * feats)
        scores = self.enc_score_head(features)
        top = torch.topk(scores.max(-1).values, n, dim=1).indices.view(-1)
        b = torch.arange(bs, dtype=top.dtype).unsqueeze(-1).repeat(1, n).view(-1)
        embed, anchor = features[b, top].view(bs, n, -1), anchors[:, top].view(bs, n, -1)
        d = self.enc_bbox_head(embed).float()
        with torch.autocast(feats.device.type, enabled=False):
            box = anchor.sigmoid()
            centre = torch.addcmul(box[..., :2], d[..., :2], box[..., 2:]).clamp(EDGE, 1 - EDGE)
            boxes = torch.cat([centre, (d[..., 2:] + anchor[..., 2:]).sigmoid()], -1)
        refer = boxes.detach() if self.training else boxes
        if self.training:
            embed = embed.detach()
        if dn_bbox is not None:
            refer, embed = torch.cat([dn_bbox.float().sigmoid(), refer], 1), torch.cat([dn_embed, embed], 1)
        return embed, refer, boxes, scores[b, top].view(bs, n, -1)


class SizeWiseAttention(MSDeformAttn):
    """Deformable cross-attention with a size prior on the level weights: level l starts with the logit -gamma (l - level)^2, where
    `level` is the level that fits the box; one gamma per head. Up to a constant this is slope * level - shift, so `merge` puts the
    shift into the bias of `attention_weights`."""

    def prior(self):
        l = torch.arange(self.n_levels, device=self.gamma.device, dtype=self.gamma.dtype)
        linear = (self.gamma[:, None] * l)[..., None].expand(-1, -1, self.n_points).flatten()
        return 2 * linear, linear * l[None, :, None].expand(self.n_heads, -1, self.n_points).flatten()

    def forward(self, query, refer, level, value, shapes):
        bs, n = query.shape[:2]
        h, levels, points = self.n_heads, self.n_levels, self.n_points
        v = self.value_proj(value).view(bs, -1, h, self.d_model // h)
        offset = self.sampling_offsets(query).view(bs, n, h, levels, points, 2)
        weight = self.attention_weights(query)
        slope, shift = (self.slope, None) if self.merged else self.prior()
        if shift is not None:
            weight = weight - shift.to(weight.dtype)
        weight = torch.addcmul(weight, level[..., None].to(weight.dtype), slope.to(weight.dtype))
        weight = weight.view(bs, n, h, levels * points).softmax(-1).view(bs, n, h, levels, points)
        where = refer[:, :, None, None, None, :2] + offset / points * refer[:, :, None, None, None, 2:] * 0.5
        return self.output_proj(multi_scale_deformable_attn_pytorch(v, shapes, where, weight))

    def merge(self):
        if not self.merged:
            with torch.no_grad():
                slope, shift = self.prior()
                self.attention_weights.bias -= shift
            del self.gamma
            self.register_buffer("slope", slope.detach().clone())
            self.merged = True


class SizeWiseLayer(DeformableTransformerDecoderLayer):
    """Native layer (its dropout is 0) that hands the fitting level to the cross-attention."""

    def forward(self, embed, refer, level, feats, shapes, attn_mask, query_pos):
        q = (embed + query_pos).transpose(0, 1)
        embed = self.norm1(embed + self.self_attn(q, q, embed.transpose(0, 1), attn_mask=attn_mask)[0].transpose(0, 1))
        embed = self.norm2(embed + self.cross_attn(embed + query_pos, refer, level, feats, shapes))
        return self.forward_ffn(embed)


class SizeWiseDecoder(DeformableTransformerDecoder):
    """Native refinement scheme. Coordinates stay in single precision under autocast; a model in half precision samples in half."""

    def forward(self, embed, refer_bbox, feats, shapes, bbox_head, score_head, pos_mlp, attn_mask=None, padding_mask=None):
        out, ref, last, boxes, scores = embed, refer_bbox.float(), None, [], []
        dtype = ref.dtype if torch.is_autocast_enabled() else feats.dtype
        for i, layer in enumerate(self.layers):
            with torch.autocast(feats.device.type, enabled=False):
                size = log_size(ref)
                level = fitting_level(size, shapes)
            out = layer(out, ref.to(dtype), level, feats, shapes, attn_mask, pos_mlp(size.to(dtype)))
            d = bbox_head[i](out).float()
            with torch.autocast(feats.device.type, enabled=False):
                box = step(ref, d)
                if self.training:  # every layer is supervised, and its box also trains the layer before it
                    boxes.append(box if last is None else step(last, d))
            if self.training:
                scores.append(score_head[i](out))
            elif i == self.eval_idx:
                boxes, scores = [box], [score_head[i](out)]
                break
            last, ref = box, box.detach() if self.training else box
        return torch.stack(boxes), torch.stack(scores)


def _attach_sizewise(model):
    head = model.model[-1]
    dec = head.decoder
    if type(dec) is not DeformableTransformerDecoder or head.learnt_init_query:
        raise TypeError("Expected the native decoder")
    head.__class__, dec.__class__ = SizeWiseHead, SizeWiseDecoder
    for layer in dec.layers:
        layer.__class__, layer.cross_attn.__class__ = SizeWiseLayer, SizeWiseAttention
        layer.cross_attn.gamma = nn.Parameter(torch.ones(layer.cross_attn.n_heads))
        layer.cross_attn.merged = False


# ---------------------------------------------------------------- model


class SizeWiseModel(RTDETRDetectionModel):
    """Native loss and prediction. `size_cfg` records the structure."""

    def fuse(self, verbose=True):
        balance.merge(self)
        for m in self.modules():
            if isinstance(m, SizeWiseAttention):
                m.merge()
        return super().fuse(verbose)


def attach(model, cfg, seed=0):
    cfg = settings(cfg)
    head = model.model[-1]
    if type(model) is not RTDETRDetectionModel or type(head) is not RTDETRDecoder or list(head.f) != [19, 22, 25]:
        raise TypeError("Expected the native RT-DETR-R18")
    parts = (cfg["neck"] or "").split("+")
    with torch.random.fork_rng(devices=[]):
        if cfg["balance"] or cfg["gain"]:
            balance.attach(model, dict(balance=cfg["balance"], gain=cfg["gain"]), seed)
        if "topdown" in parts:
            _attach_topdown(model)
        if "detail" in parts:
            _attach_detail(model, seed)
        if "shared" in parts:
            _attach_shared(model)
        if cfg["decoder"]:
            _attach_sizewise(model)
    model.__class__ = SizeWiseModel
    model.size_cfg = cfg
    model.yaml["size_wise"] = dict(cfg)  # recorded in every checkpoint
    return cfg
