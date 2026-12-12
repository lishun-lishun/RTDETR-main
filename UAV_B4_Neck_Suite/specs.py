"""Experiment identities and the single source of truth for the B4 model graph."""
from pathlib import Path

import yaml

SUITE = Path(__file__).resolve().parent
ROOT = SUITE.parent
DEFAULT_PROJECT = ROOT / "Final_UAV_B4_Necks"
B4_YAML = ROOT / "UAV_10Backbones_Suite/configs/04_B4_FullStage1_S3.yaml"
REFERENCE = "00_B4_Original"
NAMES = {
    "N00": REFERENCE,
    "N01": "01_B4_P3Residual",
    "N02": "02_B4_CellResidual",
    "N03": "03_B4_PeakContrast",
    "N04": "04_B4_BoundedGain",
    "N05": "05_B4_SplitRefine",
    "N06": "06_B4_DualScale",
    "N07": "07_B4_NativePAN",
    "N08": "08_B4_DetailPAN",
}
CANDIDATES = tuple(NAMES)[1:]


def key(token):
    token = token.strip()
    if token.upper() in NAMES:
        return token.upper()
    for k, name in NAMES.items():
        if token == name:
            return k
    raise ValueError(f"Unknown experiment {token!r}. Use N00 or N01..N08.")


def select(raw):
    if raw == "all":
        return CANDIDATES
    if raw == "with_base":
        return tuple(NAMES)
    result = tuple(key(x) for x in raw.split(","))
    if len(set(result)) != len(result):
        raise ValueError("Duplicate experiments")
    return result


def config(code):
    if code == "N00":
        return B4_YAML
    path = SUITE / "configs" / (NAMES[code] + ".yaml")
    original = yaml.safe_load(B4_YAML.read_text(encoding="utf-8"))
    if yaml.safe_load(path.read_text(encoding="utf-8")) != dict(original, b4_neck=code):
        raise ValueError(f"{path} differs from B4 beyond the neck choice")
    return path


def output(project, dataset, smoke):
    root = Path(project).resolve()
    folder = (root if not smoke else root / "_smoke") / dataset
    if folder.resolve() != folder or folder.parent.name == "Final_UAV_10Backbones":
        raise ValueError(f"Unsafe or reserved output {folder}")
    return folder


def generate():
    folder = SUITE / "configs"
    folder.mkdir(exist_ok=True)
    # The source header describes the unmodified neck. Keep only the common graph template.
    text = B4_YAML.read_text(encoding="utf-8")
    text = text[text.index("nc: "):]
    for code in CANDIDATES:
        path = folder / (NAMES[code] + ".yaml")
        path.write_text(f"# {NAMES[code]} | transform the native graph after parsing.\nb4_neck: {code}\n" + text,
                        encoding="utf-8")


if __name__ == "__main__":
    generate()
