"""Experiment IDs, model templates and paths. No torch import in the queue process."""
from pathlib import Path

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
DEFAULT_PROJECT = ROOT / "runs" / "geometry_8backbones"
CLASSES = (
    "K01_LatePyramidNet", "K02_MeanConsistentNet", "K03_BipolarNet",
    "K04_RevStageNet", "K05_CovarianceNet", "K06_ScaleCommutatorNet",
    "K07_MomentAlignedNet", "K08_TransportNet",
)
R18, HRNET = "00_Baseline_R18", "00_Baseline_HRNet"
EXPERIMENTS = (R18, HRNET, *CLASSES)
ALIASES = {"r18": R18, "hrnet": HRNET, **{s[:3].lower(): s for s in CLASSES}}


def canonical(value):
    name = ALIASES.get(value.strip().lower(), value.strip())
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {value!r}. Choose from {EXPERIMENTS}")
    return name


def select(value):
    names = EXPERIMENTS if value.lower() == "all" else tuple(canonical(s) for s in value.split(","))
    if len(set(names)) != len(names):
        raise ValueError("Duplicate experiment")
    return names


def model_file(name):
    return SUITE / "configs" / (canonical(name) + ".yaml")


def model_yaml(name):
    """One native R18 head, adjusting only graph indices for multi-output backbones."""
    name = canonical(name)
    if name == R18:
        backbone = """  - [-1, 1, ConvNormLayer, [32, 3, 2, None, False, 'relu']]
  - [-1, 1, ConvNormLayer, [32, 3, 1, None, False, 'relu']]
  - [-1, 1, ConvNormLayer, [64, 3, 1, None, False, 'relu']]
  - [-1, 1, nn.MaxPool2d, [3, 2, 1]]
  - [-1, 1, Blocks, [64, BasicBlock, 2, 2, 'relu']]
  - [-1, 1, Blocks, [128, BasicBlock, 2, 3, 'relu']]
  - [-1, 1, Blocks, [256, BasicBlock, 2, 4, 'relu']]
  - [-1, 1, Blocks, [512, BasicBlock, 2, 5, 'relu']]"""
        n = 8
    else:
        module = "BaseHRNetV2W18" if name == HRNET else name
        args = "[false]" if name == HRNET else "[]"
        backbone = f"""  - [-1, 1, {module}, {args}]
  - [0, 1, HRNetFeature, [0]]
  - [0, 1, HRNetFeature, [1]]
  - [0, 1, HRNetFeature, [2]]"""
        n = 4
    return f"""# {name} | shared native RT-DETR CCFM and decoder
nc: 1
scales:
  l: [1.0, 1.0, 1024]
backbone:
{backbone}
head:
  - [-1, 1, Conv, [256, 1, 1, None, 1, 1, False]]
  - [-1, 1, AIFI, [1024, 8]]
  - [-1, 1, Conv, [256, 1, 1]]
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [{n-2}, 1, Conv, [256, 1, 1, None, 1, 1, False]]
  - [[-2, -1], 1, Concat, [1]]
  - [-1, 3, RepC3, [256, 0.5]]
  - [-1, 1, Conv, [256, 1, 1]]
  - [-1, 1, nn.Upsample, [None, 2, 'nearest']]
  - [{n-3}, 1, Conv, [256, 1, 1, None, 1, 1, False]]
  - [[-2, -1], 1, Concat, [1]]
  - [-1, 3, RepC3, [256, 0.5]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, {n+7}], 1, Concat, [1]]
  - [-1, 3, RepC3, [256, 0.5]]
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, {n+2}], 1, Concat, [1]]
  - [-1, 3, RepC3, [256, 0.5]]
  - [[{n+11}, {n+14}, {n+17}], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]]
"""


if __name__ == "__main__":
    for exp in EXPERIMENTS:
        path = model_file(exp)
        path.parent.mkdir(exist_ok=True)
        path.write_text(model_yaml(exp), encoding="utf-8")
