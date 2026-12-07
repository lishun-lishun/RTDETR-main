# -*- coding: utf-8 -*-
"""
`DRCQRDetectionModel` & `DRCQRTrainer`:
  - Preserves 100% of `RTDETR_Neck_Rebuild` paired initialization (`nr_pair`), `N53` auxiliary
    supervision, and `N52` conflict diagnostics.
  - Injects `DRCQRCriterion` (`M1 + M2 + M3`) during training with zero persistent hooks.
  - Strips `CQRAuxRoute` completely on `model.fuse()` (`0` extra deploy params, `0` extra GFLOPs, `0.00 ms`).
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from RTDETR_Neck_Rebuild.generate_configs import PARENTS
from RTDETR_Neck_Rebuild.modules import ConflictAwarePAN, PredictiveResidualFusion
from RTDETR_Neck_Rebuild.trainer import RebuildDetectionModel, RebuildTrainer
from ultralytics.nn.modules.head import RTDETRDecoder
from ultralytics.nn.tasks import RTDETRDetectionModel, yaml_model_load
from ultralytics.utils import LOGGER, RANK

from .drcqr_core import CQRAuxRoute, DRCQRConfig, DRCQRCriterion

REPO_ROOT = Path(__file__).resolve().parents[1]
ABLATION_CFG_DIR = REPO_ROOT / "RTDETR_Exp31_32_Ablation" / "configs"


@contextmanager
def _temporary_cqr_decoder_capture(decoder: RTDETRDecoder, enable_rescue: bool):
    """
    Temporarily wraps `decoder._get_decoder_input` inside `try ... finally` during a single
    training forward pass so zero closures or autograd tensors ever persist on `decoder`
    (guaranteeing 100% `ModelEMA` `deepcopy` and `torch.save` safety).
    """
    cache: Dict[str, Any] = {}
    if not enable_rescue or not isinstance(decoder, RTDETRDecoder):
        yield cache
        return

    had_custom = "_get_decoder_input" in decoder.__dict__
    prev_custom = decoder.__dict__.get("_get_decoder_input", None)

    def _wrapped_get_decoder_input(feats, shapes, dn_embed=None, dn_bbox=None):
        bs = len(feats)
        anchors, valid_mask = decoder._generate_anchors(shapes, dtype=feats.dtype, device=feats.device)
        features = decoder.enc_output(valid_mask * feats)
        enc_outputs_scores = decoder.enc_score_head(features)

        topk_ind_2d = torch.topk(enc_outputs_scores.max(-1).values, decoder.num_queries, dim=1).indices
        topk_ind = topk_ind_2d.view(-1)
        batch_ind = (
            torch.arange(end=bs, dtype=topk_ind.dtype, device=feats.device)
            .unsqueeze(-1)
            .repeat(1, decoder.num_queries)
            .view(-1)
        )

        top_k_features = features[batch_ind, topk_ind].view(bs, decoder.num_queries, -1)
        top_k_anchors = anchors[:, topk_ind].view(bs, decoder.num_queries, -1)

        refer_bbox = decoder.enc_bbox_head(top_k_features) + top_k_anchors
        enc_bboxes = refer_bbox.sigmoid()
        if dn_bbox is not None:
            refer_bbox = torch.cat([dn_bbox, refer_bbox], 1)
        enc_scores = enc_outputs_scores[batch_ind, topk_ind].view(bs, decoder.num_queries, -1)

        cache["features"] = features
        cache["anchors"] = anchors
        cache["valid_mask"] = valid_mask
        cache["shapes"] = shapes
        cache["enc_all_scores"] = enc_outputs_scores
        cache["topk_ind"] = topk_ind_2d.detach()
        cache["enc_bbox_head"] = decoder.enc_bbox_head

        cqr_aux = getattr(decoder, "_cqr_aux", None)
        if cqr_aux is not None and not getattr(cqr_aux, "_deployed", False):
            o2m_b, o2m_s = cqr_aux.forward_cross_only(decoder, feats, shapes, top_k_features, enc_bboxes)
            cache["o2m_bboxes"] = o2m_b
            cache["o2m_scores"] = o2m_s

        embeddings = (
            decoder.tgt_embed.weight.unsqueeze(0).repeat(bs, 1, 1) if decoder.learnt_init_query else top_k_features
        )
        if decoder.training:
            refer_bbox = refer_bbox.detach()
            if not decoder.learnt_init_query:
                embeddings = embeddings.detach()
        if dn_embed is not None:
            embeddings = torch.cat([dn_embed, embeddings], 1)

        return embeddings, refer_bbox, enc_bboxes, enc_scores

    decoder.__dict__["_get_decoder_input"] = _wrapped_get_decoder_input
    try:
        yield cache
    finally:
        if had_custom:
            decoder.__dict__["_get_decoder_input"] = prev_custom
        else:
            decoder.__dict__.pop("_get_decoder_input", None)
        cache.clear()


class DRCQRDetectionModel(RebuildDetectionModel):
    """
    RT-DETR DetectionModel integrating `DR-CQR` (`M1 + M2 + M3`) while remaining 100% compatible
    with both plain YAML configs (`R18`, `HRNet`, `Exp31`, `Exp32`) and `RTDETR_Neck_Rebuild` (`N51-N57`).
    """

    def __init__(self, cfg="rtdetr-l.yaml", ch=3, nc=None, verbose=True, drcqr_cfg: Optional[Dict[str, Any]] = None):
        cfg_dict = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
        if drcqr_cfg is not None:
            cfg_dict["drcqr_cfg"] = DRCQRConfig.from_dict(drcqr_cfg).to_dict()
        elif "drcqr_cfg" not in cfg_dict:
            cfg_dict["drcqr_cfg"] = DRCQRConfig().to_dict()
        super().__init__(cfg=cfg_dict, ch=ch, nc=nc, verbose=verbose)
        self._drcqr_last_diag: Optional[Dict[str, float]] = None

    def get_drcqr_config(self) -> DRCQRConfig:
        raw = self.yaml.get("drcqr_cfg") if isinstance(getattr(self, "yaml", None), dict) else None
        return DRCQRConfig.from_dict(raw)

    def attach_cqr_aux(self) -> None:
        """Attach training-only `CQRAuxRoute` onto `RTDETRDecoder` after paired weight initialization."""
        dcfg = self.get_drcqr_config()
        if not dcfg.m3_rescue:
            return
        dec = self.model[-1]
        if not isinstance(dec, RTDETRDecoder):
            return
        if hasattr(dec, "_cqr_aux"):
            return
        ndl = len(dec.decoder.layers)
        hd = int(dec.hidden_dim)
        aux = CQRAuxRoute(hd=hd, nc=int(self.nc), ndl=ndl, grad_bridge=float(dcfg.o2m_grad_bridge))
        p_ref = next(dec.parameters(), None)
        if p_ref is not None:
            aux = aux.to(device=p_ref.device, dtype=p_ref.dtype)
        dec._cqr_aux = aux

    def init_criterion(self):
        return DRCQRCriterion(nc=self.nc, drcqr_cfg=self.get_drcqr_config())

    def fuse(self, verbose=True):
        """Strip all training-only `_cqr_aux` weights before fusing Conv+BN for exact 0-overhead deployment."""
        if hasattr(self, "model") and len(self.model) > 0:
            dec = self.model[-1]
            if hasattr(dec, "_cqr_aux"):
                dec._cqr_aux.switch_to_deploy()
                delattr(dec, "_cqr_aux")
        return super().fuse(verbose=verbose)

    def loss(self, batch, preds=None):
        if not hasattr(self, "criterion") or not isinstance(self.criterion, DRCQRCriterion):
            self.criterion = self.init_criterion()

        dcfg = self.get_drcqr_config()
        is_active_train = bool(self.training and preds is None)

        prcf_mods: List[PredictiveResidualFusion] = [
            m for m in self.modules() if isinstance(m, PredictiveResidualFusion)
        ]
        for m in prcf_mods:
            m.pred_aux = None
            m.last_stats = None
            m.capture_aux = is_active_train

        img = batch["img"]
        bs = len(img)
        batch_idx = batch["batch_idx"]
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            "cls": batch["cls"].to(img.device, dtype=torch.long).view(-1),
            "bboxes": batch["bboxes"].to(device=img.device),
            "batch_idx": batch_idx.to(img.device, dtype=torch.long).view(-1),
            "gt_groups": gt_groups,
        }

        try:
            with _temporary_cqr_decoder_capture(self.model[-1], enable_rescue=(is_active_train and dcfg.m3_rescue)) as cqr_cache:
                raw_preds = self.predict(img, batch=targets) if preds is None else preds
                dec_bboxes, dec_scores, enc_bboxes, enc_scores, dn_meta = (
                    raw_preds if self.training else raw_preds[1]
                )
                if dn_meta is None:
                    dn_bboxes, dn_scores = None, None
                else:
                    dn_bboxes, dec_bboxes = torch.split(dec_bboxes, dn_meta["dn_num_split"], dim=2)
                    dn_scores, dec_scores = torch.split(dec_scores, dn_meta["dn_num_split"], dim=2)

                dec_bboxes = torch.cat([enc_bboxes.unsqueeze(0), dec_bboxes])
                dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores])

                loss_dict = self.criterion(
                    (dec_bboxes, dec_scores),
                    targets,
                    dn_bboxes=dn_bboxes,
                    dn_scores=dn_scores,
                    dn_meta=dn_meta,
                    train_cache=cqr_cache if (is_active_train and dcfg.m3_rescue) else None,
                )

            total_loss = sum(loss_dict.values())
            items = torch.as_tensor(
                [loss_dict[k].detach() for k in ("loss_giou", "loss_class", "loss_bbox")],
                device=img.device,
            )

            # Preserve N53 (`PredictiveResidualFusion`) auxiliary loss if present
            aux_stats: Dict[str, float] = {}
            for idx, m in enumerate(prcf_mods):
                if m.pred_aux is not None:
                    total_loss = total_loss + m.pred_aux
                if m.last_stats is not None:
                    aux_stats.update({f"n53_{idx}_{k}": v for k, v in m.last_stats.items()})
            self._n53_last_stats = aux_stats or None
            if is_active_train and getattr(self.criterion, "last_diag", None):
                self._drcqr_last_diag = dict(self.criterion.last_diag)
            return total_loss, items
        finally:
            for m in prcf_mods:
                m.capture_aux = False
                m.pred_aux = None


def build_drcqr_model(
    cfg,
    nc: int,
    verbose: bool = False,
    drcqr_cfg: Optional[Dict[str, Any]] = None,
    aux_weight: Optional[float] = None,
    diag_n52: bool = False,
) -> DRCQRDetectionModel:
    """
    Build `DRCQRDetectionModel` for any backbone/neck YAML:
      - If `nr_pair` is present (`exp31_n51..n57` or `exp32_n51..n57`), performs strict `nr_pair`
        weight pairing from parent `03`/`04` BEFORE attaching `_cqr_aux`.
      - Attaches `_cqr_aux` when `m3_rescue=True`.
    """
    cfg_dict = deepcopy(cfg) if isinstance(cfg, dict) else yaml_model_load(cfg)
    has_nr_pair = "nr_pair" in cfg_dict and "nr_parent" in cfg_dict

    if has_nr_pair:
        rel_p = Path(PARENTS[cfg_dict["nr_parent"]])
        parent_yaml = (REPO_ROOT / rel_p) if (REPO_ROOT / rel_p).is_file() else (ABLATION_CFG_DIR / rel_p.name)
        with torch.random.fork_rng(devices=[]):
            model = DRCQRDetectionModel(deepcopy(cfg_dict), nc=nc, verbose=verbose, drcqr_cfg=drcqr_cfg)
        ref = RTDETRDetectionModel(str(parent_yaml), nc=nc, verbose=False)
        for dest, src in cfg_dict["nr_pair"].items():
            a = model.model[int(dest)]
            b = ref.model[int(src)]
            if type(a) is not type(b):
                raise RuntimeError(f"Pair type mismatch {dest}->{src}: {type(a)} vs {type(b)}")
            a.load_state_dict(b.state_dict(), strict=True)
    else:
        model = DRCQRDetectionModel(deepcopy(cfg_dict), nc=nc, verbose=verbose, drcqr_cfg=drcqr_cfg)

    for m in model.modules():
        if isinstance(m, PredictiveResidualFusion) and aux_weight is not None:
            m.aux_weight = float(aux_weight)
        if isinstance(m, ConflictAwarePAN) and diag_n52:
            m.set_diag(True)

    model.attach_cqr_aux()
    return model


def _log_drcqr_diagnostics(trainer: Any) -> None:
    if RANK not in (-1, 0):
        return
    model = trainer.model.module if hasattr(trainer.model, "module") else trainer.model
    diag = getattr(model, "_drcqr_last_diag", None)
    if diag:
        parts = [f"{k}={v:.4f}" for k, v in diag.items()]
        LOGGER.info(f"[DR-CQR Diag epoch {trainer.epoch + 1}] " + " ".join(parts))


class DRCQRTrainer(RebuildTrainer):
    """Unified Ultralytics Trainer for `DR-CQR` across R18, HRNet, Exp31/32, and N51-N57."""

    _drcqr_cfg: Optional[Dict[str, Any]] = None

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        if weights is not None:
            model = DRCQRDetectionModel(
                cfg,
                nc=self.data["nc"],
                verbose=verbose and RANK == -1,
                drcqr_cfg=self._drcqr_cfg,
            )
            model.attach_cqr_aux()
            model.load(weights)
            for m in model.modules():
                if isinstance(m, PredictiveResidualFusion) and self._nr_aux_weight is not None:
                    m.aux_weight = float(self._nr_aux_weight)
                if isinstance(m, ConflictAwarePAN) and self._nr_diag_n52:
                    m.set_diag(True)
            return model

        return build_drcqr_model(
            cfg,
            nc=self.data["nc"],
            verbose=verbose and RANK == -1,
            drcqr_cfg=self._drcqr_cfg,
            aux_weight=self._nr_aux_weight,
            diag_n52=self._nr_diag_n52,
        )

    def _do_train(self, world_size: int = 1):
        self.add_callback("on_train_epoch_end", _log_drcqr_diagnostics)
        super()._do_train(world_size)
