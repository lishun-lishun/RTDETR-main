"""Verified ImageNet-1K resnet18d homomorphic backbone weight loader for SGP_DETR_Suite."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from .backbone import HRPCBackbone
from .specs import ROOT_DIR

RESNET18D_URL = "https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/resnet18d_ra2-48a79e06.pth"


def verify_pretrained_stats(sd: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """Ensure BN running statistics are genuinely pretrained (not all 0/1 uninitialized)."""
    means = [v for k, v in sd.items() if k.endswith("running_mean") and torch.is_tensor(v)]
    vars_ = [v for k, v in sd.items() if k.endswith("running_var") and torch.is_tensor(v)]
    mean_nonzero = sum(bool(v.count_nonzero().item()) for v in means)
    var_changed = sum(bool((v != 1.0).any().item()) for v in vars_)
    if means and mean_nonzero == 0 and var_changed == 0:
        raise ValueError(
            "Pretrained checkpoint appears uninitialized/corrupted: all BN running_mean==0 and running_var==1."
        )
    return {
        "bn_mean_tensors": len(means),
        "bn_mean_nonzero": mean_nonzero,
        "bn_var_tensors": len(vars_),
        "bn_var_changed": var_changed,
    }


def load_resnet18d_state_dict(weights_path: Optional[str] = None) -> Tuple[Dict[str, torch.Tensor], str, str]:
    """Load verified resnet18d state_dict from local path, timm, or cache, returning (sd, label, sha256)."""
    candidates = []
    if weights_path:
        candidates.append(Path(weights_path))
    env_p = os.environ.get("RESNET18D_PRETRAINED", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    for d in (
        ROOT_DIR / "weights",
        ROOT_DIR / "pretrained",
        Path.home() / ".cache" / "torch" / "hub" / "checkpoints",
    ):
        for name in ("resnet18d_ra2-48a79e06.pth", "resnet18d.pth"):
            candidates.append(d / name)

    for p in candidates:
        if p.is_file():
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
            raw = torch.load(str(p), map_location="cpu", weights_only=True)
            if isinstance(raw, dict):
                for key in ("state_dict", "model", "ema"):
                    if key in raw and isinstance(raw[key], dict):
                        raw = raw[key]
                        break
            sd = {k.replace("module.", ""): v for k, v in raw.items() if torch.is_tensor(v)}
            verify_pretrained_stats(sd)
            return sd, str(p), sha

    try:
        import timm

        m = timm.create_model("resnet18d", pretrained=True)
        sd = {k: v.detach().cpu() for k, v in m.state_dict().items()}
        verify_pretrained_stats(sd)
        return sd, "timm:resnet18d(ImageNet-1K)", "timm-cache"
    except Exception as timm_err:
        cache_dir = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = cache_dir / "resnet18d_ra2-48a79e06.pth"
        try:
            torch.hub.download_url_to_file(RESNET18D_URL, str(target), progress=True)
            sha = hashlib.sha256(target.read_bytes()).hexdigest()
            raw = torch.load(str(target), map_location="cpu", weights_only=True)
            if isinstance(raw, dict) and "state_dict" in raw:
                raw = raw["state_dict"]
            sd = {k.replace("module.", ""): v for k, v in raw.items() if torch.is_tensor(v)}
            verify_pretrained_stats(sd)
            return sd, str(target), sha
        except Exception as dl_err:
            raise FileNotFoundError(
                f"Could not obtain verified resnet18d ImageNet-1K weights (timm={timm_err}; url={dl_err}). "
                "Place resnet18d_ra2-48a79e06.pth in weights/ or pass --backbone-weights."
            ) from dl_err


def _copy_bn_and_conv(blk, pref: str, copy_fn) -> None:
    bn_keys = ("weight", "bias", "running_mean", "running_var")
    copy_fn(blk.branch2a.conv.weight, f"{pref}.conv1.weight")
    for bk in bn_keys:
        copy_fn(getattr(blk.branch2a.norm, bk), f"{pref}.bn1.{bk}")
    copy_fn(blk.branch2b.conv.weight, f"{pref}.conv2.weight")
    for bk in bn_keys:
        copy_fn(getattr(blk.branch2b.norm, bk), f"{pref}.bn2.{bk}")


def _set_identity_short(short_mod) -> None:
    w = short_mod.conv.weight
    w.zero_()
    idx = torch.arange(w.shape[0], device=w.device)
    w[idx, idx, 0, 0] = 1.0
    short_mod.norm.weight.fill_(1.0)
    short_mod.norm.bias.zero_()
    short_mod.norm.running_mean.zero_()
    short_mod.norm.running_var.fill_(1.0)


def load_resnet18d_into_sgp_detector(
    detector: torch.nn.Module,
    src_sd: Dict[str, torch.Tensor],
    src_label: str = "resnet18d",
    sha256: str = "",
) -> Dict[str, object]:
    """Homomorphically map ImageNet-1K resnet18d weights into either native R18 or HRPCBackbone.

    - Stem + Stage 2..4: exact 85/85 tensor mapping in both architectures.
    - Stage 5 (25 tensors): exact 25/25 copy when p5_channels==512, or deterministic
      top-256 L2-energy filter slice when p5_channels==256.
    """
    verify_pretrained_stats(src_sd)
    bn_keys = ("weight", "bias", "running_mean", "running_var")
    copied = 0

    def _copy(dst: torch.Tensor, key: str, src_tensor: Optional[torch.Tensor] = None) -> None:
        nonlocal copied
        if src_tensor is None:
            if key not in src_sd:
                raise KeyError(f"Missing expected resnet18d key: {key}")
            src = src_sd[key]
        else:
            src = src_tensor
        if dst.shape != src.shape:
            raise ValueError(f"Shape mismatch for {key}: dst={tuple(dst.shape)} vs src={tuple(src.shape)}")
        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        copied += 1

    first_mod = detector.model[0]
    with torch.no_grad():
        if isinstance(first_mod, HRPCBackbone):
            # 1. Stem (15 tensors)
            for idx, conv_k, bn_pref in (
                (0, "conv1.0.weight", "conv1.1"),
                (1, "conv1.3.weight", "conv1.4"),
                (2, "conv1.6.weight", "bn1"),
            ):
                m = first_mod.stem[idx]
                _copy(m.conv.weight, conv_k)
                for bk in bn_keys:
                    _copy(getattr(m.norm, bk), f"{bn_pref}.{bk}")

            # 2. Stage 2..4 (70 tensors exact + identity p2_b0.short)
            _copy_bn_and_conv(first_mod.p2_b0, "layer1.0", _copy)
            _set_identity_short(first_mod.p2_b0.short)
            _copy_bn_and_conv(first_mod.p2_b1, "layer1.1", _copy)

            for stage_idx, b0, b1 in (
                (2, first_mod.p3_b0, first_mod.p3_b1),
                (3, first_mod.p4_b0, first_mod.p4_b1),
            ):
                _copy_bn_and_conv(b0, f"layer{stage_idx}.0", _copy)
                _copy(b0.short.conv.conv.weight, f"layer{stage_idx}.0.downsample.1.weight")
                for bk in bn_keys:
                    _copy(getattr(b0.short.conv.norm, bk), f"layer{stage_idx}.0.downsample.2.{bk}")
                _copy_bn_and_conv(b1, f"layer{stage_idx}.1", _copy)

            # 3. Stage 5 (25 tensors: exact 512 or deterministic top-k L2 energy slice)
            p5_ch = first_mod.p5_channels
            if p5_ch == 512:
                _copy_bn_and_conv(first_mod.p5_b0, "layer4.0", _copy)
                _copy(first_mod.p5_b0.short.conv.conv.weight, "layer4.0.downsample.1.weight")
                for bk in bn_keys:
                    _copy(getattr(first_mod.p5_b0.short.conv.norm, bk), f"layer4.0.downsample.2.{bk}")
                _copy_bn_and_conv(first_mod.p5_b1, "layer4.1", _copy)
                p5_mode = "exact_512"
            else:
                w40_1 = src_sd["layer4.0.conv1.weight"]
                norms = w40_1.float().pow(2).sum(dim=(1, 2, 3)).sqrt()
                idx_out = torch.topk(norms, p5_ch, largest=True, sorted=False).indices.sort().values

                _copy(first_mod.p5_b0.branch2a.conv.weight, "layer4.0.conv1.weight", w40_1[idx_out])
                for bk in bn_keys:
                    _copy(getattr(first_mod.p5_b0.branch2a.norm, bk), f"layer4.0.bn1.{bk}", src_sd[f"layer4.0.bn1.{bk}"][idx_out])
                _copy(
                    first_mod.p5_b0.branch2b.conv.weight,
                    "layer4.0.conv2.weight",
                    src_sd["layer4.0.conv2.weight"][idx_out][:, idx_out],
                )
                for bk in bn_keys:
                    _copy(getattr(first_mod.p5_b0.branch2b.norm, bk), f"layer4.0.bn2.{bk}", src_sd[f"layer4.0.bn2.{bk}"][idx_out])

                _copy(
                    first_mod.p5_b0.short.conv.conv.weight,
                    "layer4.0.downsample.1.weight",
                    src_sd["layer4.0.downsample.1.weight"][idx_out],
                )
                for bk in bn_keys:
                    _copy(
                        getattr(first_mod.p5_b0.short.conv.norm, bk),
                        f"layer4.0.downsample.2.{bk}",
                        src_sd[f"layer4.0.downsample.2.{bk}"][idx_out],
                    )

                _copy(
                    first_mod.p5_b1.branch2a.conv.weight,
                    "layer4.1.conv1.weight",
                    src_sd["layer4.1.conv1.weight"][idx_out][:, idx_out],
                )
                for bk in bn_keys:
                    _copy(getattr(first_mod.p5_b1.branch2a.norm, bk), f"layer4.1.bn1.{bk}", src_sd[f"layer4.1.bn1.{bk}"][idx_out])
                _copy(
                    first_mod.p5_b1.branch2b.conv.weight,
                    "layer4.1.conv2.weight",
                    src_sd["layer4.1.conv2.weight"][idx_out][:, idx_out],
                )
                for bk in bn_keys:
                    _copy(getattr(first_mod.p5_b1.branch2b.norm, bk), f"layer4.1.bn2.{bk}", src_sd[f"layer4.1.bn2.{bk}"][idx_out])
                p5_mode = f"top{p5_ch}_l2"

            for mod in first_mod.modules():
                if isinstance(mod, torch.nn.BatchNorm2d):
                    mod.eps = 1e-5
        else:
            # Native R18 detector.model[0..7]
            for idx, conv_k, bn_pref in (
                (0, "conv1.0.weight", "conv1.1"),
                (1, "conv1.3.weight", "conv1.4"),
                (2, "conv1.6.weight", "bn1"),
            ):
                m = detector.model[idx]
                _copy(m.conv.weight, conv_k)
                for bk in bn_keys:
                    _copy(getattr(m.norm, bk), f"{bn_pref}.{bk}")

            for stage_num, model_idx in ((1, 4), (2, 5), (3, 6), (4, 7)):
                stage = detector.model[model_idx]
                for b_idx, blk in enumerate(stage.blocks):
                    pref = f"layer{stage_num}.{b_idx}"
                    _copy_bn_and_conv(blk, pref, _copy)
                    if b_idx == 0 and stage_num == 1:
                        _set_identity_short(blk.short)
                    elif b_idx == 0 and stage_num > 1:
                        _copy(blk.short.conv.conv.weight, f"{pref}.downsample.1.weight")
                        for bk in bn_keys:
                            _copy(getattr(blk.short.conv.norm, bk), f"{pref}.downsample.2.{bk}")

            for i in range(8):
                for mod in detector.model[i].modules():
                    if isinstance(mod, torch.nn.BatchNorm2d):
                        mod.eps = 1e-5
            p5_ch = 512
            p5_mode = "exact_512"

    return {
        "source": src_label,
        "sha256": sha256,
        "mapped_tensors": copied,
        "stem_p4_exact": 85,
        "p5_mode": p5_mode,
        "p5_channels": int(p5_ch),
    }
