"""Attach M2 (STC, neck) and / or M3 (PAR, decoder) to a native RT-DETR-R18 of this repository, in place.

    attach(model, dict(m2=True, m3=True))

Native parameters keep their names and values (checked), new modules are drawn from a private CPU stream so every global
random generator is left exactly as found, and both modules start as the identity (zero-initialised output layers), so the
initial eval outputs equal native R18 bit for bit. Works on top of PhaseStem_Suite.pcd (PCD) and with either augmentation
(native / OneWarp): neither touches the layers changed here.
"""
from contextlib import contextmanager

import torch
import torch.nn as nn

from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.modules.transformer import DeformableTransformerDecoder
from ultralytics.nn.modules.utils import inverse_sigmoid
from ultralytics.nn.tasks import RTDETRDetectionModel

from ContextRefine_Suite.modules import PixelAnchoredRefine, SceneContext

DEFAULTS = dict(m2=False, m3=False, tokens=16, sites=(14, 19), grid=16, floor_px=16.0, cap_px=128.0, knee_px=48.0, topk=100,
                steps=1, floor2_px=8.0, cap2_px=64.0,  # steps=2: a second PAR stage on the first stage's boxes, finer window
                pcd=None,  # pcd='peak': PhaseStem_Suite PCD in peak mode at the first convolution (arm X), no new parameters
                detach_query=False)  # True: PAR reads the decoder embeddings but sends no gradient back into the decoder
AIFI_LAYER, HEAD_FROM = 9, [19, 22, 25]


def settings(cfg):
    cfg = {**DEFAULTS, **(cfg or {})}
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown settings {sorted(unknown)}")
    if cfg["steps"] not in (1, 2) or (cfg["steps"] == 2 and not cfg["m3"]):
        raise ValueError("steps: 1 | 2, and steps=2 needs m3")
    if cfg["pcd"] not in (None, "peak"):
        raise ValueError("pcd: None | 'peak'")
    return cfg


@contextmanager
def isolated_rng(seed):
    """Private CPU stream for new modules; all global generators (CPU and, if initialised, CUDA) are restored afterwards."""
    cuda = torch.cuda.is_available() and torch.cuda.is_initialized()
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if cuda else []):
        torch.random.default_generator.manual_seed(int(seed))
        yield


class RefineTransformerDecoder(DeformableTransformerDecoder):
    """Native decoder loop that also keeps the output embeddings of the last layer it ran (`last`, read once by PAR)."""

    def forward(self, embed, refer_bbox, feats, shapes, bbox_head, score_head, pos_mlp, attn_mask=None, padding_mask=None):
        output, dec_bboxes, dec_cls, last_refined_bbox = embed, [], [], None
        refer_bbox = refer_bbox.sigmoid()
        for i, layer in enumerate(self.layers):
            output = layer(output, refer_bbox, feats, shapes, padding_mask, attn_mask, pos_mlp(refer_bbox))
            bbox = bbox_head[i](output)
            refined_bbox = torch.sigmoid(bbox + inverse_sigmoid(refer_bbox))
            if self.training:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox if i == 0 else torch.sigmoid(bbox + inverse_sigmoid(last_refined_bbox)))
            elif i == self.eval_idx:
                dec_cls.append(score_head[i](output))
                dec_bboxes.append(refined_bbox)
                break
            last_refined_bbox = refined_bbox
            refer_bbox = refined_bbox.detach() if self.training else refined_bbox
        self.last = output
        return torch.stack(dec_bboxes), torch.stack(dec_cls)


class RefineDecoder(RTDETRDecoder):
    """RTDETRDecoder + PAR on the final output. `image` is set by CRModel.predict for one forward pass."""

    def forward(self, x, batch=None):
        from ultralytics.models.utils.ops import get_cdn_group
        feats, shapes = self._get_encoder_input(x)
        dn_embed, dn_bbox, attn_mask, dn_meta = get_cdn_group(batch, self.nc, self.num_queries, self.denoising_class_embed.weight,
                                                              self.num_denoising, self.label_noise_ratio, self.box_noise_scale,
                                                              self.training)
        embed, refer_bbox, enc_bboxes, enc_scores = self._get_decoder_input(feats, shapes, dn_embed, dn_bbox)
        dec_bboxes, dec_scores = self.decoder(embed, refer_bbox, feats, shapes, self.dec_bbox_head, self.dec_score_head,
                                              self.query_pos_head, attn_mask=attn_mask)
        query, self.decoder.last = self.decoder.last, None
        if getattr(self, "par_detach", False):
            query = query.detach()
        if getattr(self, "image", None) is None:
            raise RuntimeError("RefineDecoder needs the input image; call the model through CRModel")
        box, logit = self.refine(dec_bboxes[-1].detach(), query, dec_scores[-1])
        boxes, logits = [box], [logit]
        if getattr(self, "par2", None) is not None:  # second stage: re-read the pixels around the first stage's (detached) boxes
            box, logit = self.refine(box.detach(), query, logit, self.par2)
            boxes.append(box)
            logits.append(logit)
        dec_bboxes = torch.cat([dec_bboxes, torch.stack(boxes)])  # the refined outputs are the new final layers
        dec_scores = torch.cat([dec_scores, torch.stack(logits)])
        x = dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta
        if self.training:
            return x
        y = torch.cat((dec_bboxes[-1], dec_scores[-1].sigmoid()), -1)
        return y if self.export else (y, x)


    def refine(self, box, query, logit, par=None):
        """PAR on the `par_topk` most confident queries (and on every denoising query in training); the rest are copied."""
        par = self.par if par is None else par
        k, n_dn = self.par_topk, box.shape[1] - self.num_queries
        if not k or k >= self.num_queries:
            return par(self.image, box, query, logit)
        idx = logit[:, n_dn:].detach().max(-1).values.topk(k, dim=1).indices + n_dn  # (B, k)
        if n_dn:
            idx = torch.cat([torch.arange(n_dn, device=idx.device).expand(len(idx), -1), idx], 1)
        take = lambda t: t.gather(1, idx[..., None].expand(-1, -1, t.shape[-1]))
        rb, rl = par(self.image, take(box), take(query), take(logit))
        put = lambda t, v: torch.scatter(t, 1, idx[..., None].expand(-1, -1, t.shape[-1]), v)
        return put(box, rb), put(logit, rl)


class CRModel(RTDETRDetectionModel):
    """RTDETRDetectionModel whose forward also runs STC (if attached) and hands the input image to RefineDecoder."""

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False):
        if profile or visualize or augment:
            raise NotImplementedError("profile / visualize / augment are not supported by CRModel")
        stc = getattr(self, "cr_stc", None)
        image, y, scene = x, [], None
        for m in self.model[:-1]:
            if hasattr(m, "backbone"):
                raise NotImplementedError("multi-output backbones are not supported by CRModel")
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            if stc is not None:
                if m.i == AIFI_LAYER:
                    scene = stc.tokens(x)
                elif m.i in stc.sites:
                    x = stc.inject[str(m.i)](x, scene)
            y.append(x if m.i in self.save else None)
        head = self.model[-1]
        if isinstance(head, RefineDecoder):
            head.image = image
        try:
            return head([y[j] for j in head.f], batch)
        finally:
            if isinstance(head, RefineDecoder):
                head.image = None


def attach(model, cfg, seed=0):
    """Change a native R18 (optionally with PCD already attached) in place. Returns the settings used."""
    cfg = settings(cfg)
    head = model.model[-1]
    if not isinstance(model, RTDETRDetectionModel) or type(head) is not RTDETRDecoder or list(head.f) != HEAD_FROM:
        raise TypeError("expected a native RT-DETR-R18 (RTDETRDecoder fed by layers 19, 22, 25)")
    if type(model.model[AIFI_LAYER]).__name__ != "AIFI" or any(type(model.model[i]).__name__ != "RepC3" for i in cfg["sites"]):
        raise TypeError("expected AIFI at layer 9 and RepC3 at the injection sites")
    if cfg["pcd"]:
        from ultralytics.nn.modules.block import ConvNormLayer

        from PhaseStem_Suite import pcd
        if type(model.model[0]) is not ConvNormLayer:
            raise TypeError("pcd needs the native first convolution")
        pcd.convert(model.model[0], cfg["pcd"])  # same parameters and values, stride moved after the dense response
    native = {k: v.clone() for k, v in model.state_dict().items()}
    dev = next(model.parameters()).device
    with isolated_rng(30_000 + int(seed)):
        if cfg["m2"]:
            model.cr_stc = SceneContext(head.hidden_dim, cfg["tokens"], sites=cfg["sites"]).to(dev)
        if cfg["m3"]:
            head.par = PixelAnchoredRefine(head.hidden_dim, head.nc, cfg["grid"], floor_px=cfg["floor_px"], cap_px=cfg["cap_px"],
                                           knee_px=cfg["knee_px"]).to(dev)
            head.__class__ = RefineDecoder
            head.decoder.__class__ = RefineTransformerDecoder
            head.image = None
            head.decoder.last = None
            head.par_topk = int(cfg["topk"])
            head.par_detach = bool(cfg["detach_query"])
            if cfg["steps"] == 2:  # built after `par`, so the first stage starts exactly as with steps=1
                head.par2 = PixelAnchoredRefine(head.hidden_dim, head.nc, cfg["grid"], floor_px=cfg["floor2_px"],
                                                cap_px=cfg["cap2_px"], knee_px=cfg["knee_px"]).to(dev)
    if type(model) is RTDETRDetectionModel:
        model.__class__ = CRModel
    elif not isinstance(model, CRModel):
        raise TypeError(f"cannot combine with {type(model).__name__}; build the model as RTDETRDetectionModel")
    state = model.state_dict()
    if any(not torch.equal(state[k], v) for k, v in native.items()) or any(
            not k.startswith(("cr_stc.", "model.26.par.", "model.26.par2.")) for k in set(state) - set(native)):
        raise RuntimeError("attach() changed a native parameter or added one outside STC / PAR")
    model.cr_cfg = cfg
    model.yaml["context_refine"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    return cfg
