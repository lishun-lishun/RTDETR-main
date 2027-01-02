"""Registered experiments of ScaleLoop_Suite. Every run: native R18 recipe from scratch, native augmentation, 200 epochs."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml"
EPOCHS = 200
SNAPSHOT = 150
BACKBONE = dict(balance="backbone", gain=(0.0, 1.0))  # QG of BalanceConv_Suite
DECODER = dict(decoder="sizewise")
LOOP = dict(tail="recurrent")
NECK = dict(neck="detail+shared")

# The three parts: 1 = backbone (QG and the recurrent tail), 2 = neck, 3 = decoder. A<parts> puts them on the native R18, FS has all three.
ARMS = {
    "B_Baseline": None,  # native R18; runs of BalanceConv_Suite with the same seed are the same experiment
    "QG_Backbone": dict(**BACKBONE),  # likewise
    "A1_Backbone": dict(**BACKBONE, **LOOP),
    "A2_Neck": dict(**NECK),
    "A3_Decoder": dict(**DECODER),
    "A12_BackboneNeck": dict(**BACKBONE, **LOOP, **NECK),
    "A13_BackboneDecoder": dict(**BACKBONE, **LOOP, **DECODER),
    "A23_NeckDecoder": dict(**NECK, **DECODER),
    "FS_FullSharedNeck": dict(**BACKBONE, **LOOP, **DECODER, **NECK),
    "F_Full": dict(**BACKBONE, **LOOP, **DECODER, neck="detail"),  # FS whose pyramid levels keep their own kernels
    "D_Decoder": dict(**BACKBONE, **DECODER),  # from here on QG with its native widths
    "N_DetailNeck": dict(**BACKBONE, **DECODER, neck="detail"),
    "NS_SharedNeck": dict(**BACKBONE, **DECODER, **NECK),
    "FSW_NarrowTail": dict(**BACKBONE, tail="narrow", **DECODER, **NECK),  # control of FS: the same widths, nothing shared in the tail
    "FNG_FullNoGain": dict(balance="backbone", gain=None, **LOOP, **DECODER, **NECK),  # FS without the detail gain; its partner is G of BalanceConv_Suite
    "A1NG_BackboneNoGain": dict(balance="backbone", gain=None, **LOOP),  # A1 without the detail gain: innovation 1 alone when FNG is the full model
    "A12NG_BackboneNeckNoGain": dict(balance="backbone", gain=None, **LOOP, **NECK),  # FNG with the native decoder: FNG - A12NG is what innovation 3 adds to the full model
    "FDN_FullDetailNorm": dict(balance="backbone", gain=None, octave=(-0.2, -0.2), **LOOP, **DECODER, **NECK),  # FNG with the detail normalisation in its first layer; control FNG
    # FNG whose filters learn the sizes of their spatial patterns. The sharpness is kept in check by the detail normalisation of the image (N, one target for all
    # datasets) or by locking it in every filter (L), in those of stride 2 and 4 only (Q). Control FNG
    "FSN_ShapesDetailNorm": dict(balance="backbone", gain=None, octave=(0.024, 0.024, 1.5), sizes="learned", **LOOP, **DECODER, **NECK),
    # The final form of FSN: the same network, the first convolution does the normalisation itself with one 5x5 kernel per image, in training and at inference
    # (detail_norm.py, NormConvLayer). A1C is its innovation 1 alone: the same convolutions and the recurrent backbone; neck and decoder are those of R18.
    # FSNC = innovation 1 (A1C) + 2 (A2) + 3 (A3). Control B
    "FSNC_ShapesNormConv": dict(balance="backbone", gain=None, octave=(0.024, 0.024, 1.5), inside=True, sizes="learned", **LOOP, **DECODER, **NECK),
    "A1C_BackboneShapesNormConv": dict(balance="backbone", gain=None, octave=(0.024, 0.024, 1.5), inside=True, sizes="learned", **LOOP),
    # An approximation of FSN with the normalisation inside the first convolution: the image stays as it is, every image scales the patterns of the kernels (adaptive.py). Control FSN
    "FSA_ShapesAdaptive": dict(balance="backbone", gain=None, sizes="learned", adapt="first", **LOOP, **DECODER, **NECK),
    # Ablation of FSN without the learned sizes: its normalisation (same target and limits) on FNG, and on innovation 1 alone. FSN - FNN is what the sizes add,
    # FNN - FNG and A1N - A1NG what the normalisation adds
    "FNN_FullNormOnly": dict(balance="backbone", gain=None, octave=(0.024, 0.024, 1.5), **LOOP, **DECODER, **NECK),
    "A1N_BackboneNormOnly": dict(balance="backbone", gain=None, octave=(0.024, 0.024, 1.5), **LOOP),
    "FSL_ShapesLocked": dict(balance="backbone", gain=None, sizes="locked", **LOOP, **DECODER, **NECK),
    "FSQ_ShapesLockedEarly": dict(balance="backbone", gain=None, sizes="locked-early", **LOOP, **DECODER, **NECK),
    "FNQ_FullNoEncoder": dict(balance="backbone", gain=None, context="queries", **LOOP, **DECODER, **NECK),  # FNG without the encoder layer; control FNG
    # FNQ with two of the three parts of parts.py, then with all of them; control FNG
    "FNQFS_FineScene": dict(balance="backbone", gain=None, context="queries", fine="twice", scene="answer", **LOOP, **DECODER, **NECK),
    "FNQSL_SceneOneLayer": dict(balance="backbone", gain=None, context="queries", scene="answer", steps="shared", **LOOP, **DECODER, **NECK),
    "FNQFL_FineOneLayer": dict(balance="backbone", gain=None, context="queries", fine="twice", steps="shared", **LOOP, **DECODER, **NECK),
    "FNQA_FineSceneOneLayer": dict(balance="backbone", gain=None, context="queries", fine="twice", scene="answer", steps="shared", **LOOP, **DECODER, **NECK),
    # FL: FNG without the encoder layer and with one shared decoder layer; then with the ON/OFF stem (D), with the loop from stride 4 on (W), with both. Control FNG
    "FL_Lite": dict(balance="backbone", gain=None, context="queries", steps="shared", **LOOP, **DECODER, **NECK),
    "FLD_LiteOnOff": dict(balance="backbone", gain=None, context="queries", steps="shared", stem="onoff", **LOOP, **DECODER, **NECK),
    "FLW_LiteWide": dict(balance="backbone", gain=None, context="queries", steps="shared", start="loop", **LOOP, **DECODER, **NECK),
    "FLWD_LiteWideOnOff": dict(balance="backbone", gain=None, context="queries", steps="shared", stem="onoff", start="loop", **LOOP, **DECODER, **NECK),
    # FL in whitened coordinates: the kernels of the backbone (C), those of the pyramid and the linear layers of the decoder as well (CN). Control FL
    "FLC_LiteWhite": dict(balance="backbone", gain=None, context="queries", steps="shared", coordinates="backbone", **LOOP, **DECODER, **NECK),
    "FLCN_LiteWhiteAll": dict(balance="backbone", gain=None, context="queries", steps="shared", coordinates="network", **LOOP, **DECODER, **NECK),
    "FNGD_FullDeeper": dict(balance="backbone", gain=None, depth=(3, 3, 3), **LOOP, **DECODER, **NECK),  # FNG with one more pass per stage through the same kernels; control FNG
    "A1NGD_BackboneDeeper": dict(balance="backbone", gain=None, depth=(3, 3, 3), **LOOP),  # the backbone of FNGD alone: innovation 1 when FNGD is the full model
}
SEEDS = (6, 7, 8, 9, 10, 11, 12, 13)
EXPERIMENTS = {f"{a}_s{s}": dict(arm=a, cfg=c, seed=s) for a, c in ARMS.items() for s in SEEDS}


def resolve(token):
    token = token.strip()
    for name in EXPERIMENTS:
        arm, seed = name.rsplit("_s", 1)
        if token in (name, f"{arm.split('_', 1)[0]}_s{seed}"):
            return name
    raise KeyError(f"Unknown experiment {token}; choose from {list(EXPERIMENTS)}")


def run_name(name, smoke=False):
    return f"{name}_native_e{2 if smoke else EPOCHS}"
