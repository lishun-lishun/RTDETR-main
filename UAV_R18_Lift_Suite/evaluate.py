"""evaluate with the R18 lift registry and shared scratch protocol."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_R18_Lift_Suite import specs
from UAV_Scratch_8_Suite.evaluate import main


def validation_with_sizes(**kwargs):
    # Keep all torch imports after the common evaluator has bound its GPU.
    from UAV_R18_T_Suite.size_recall import SizeValidator
    return SizeValidator(**kwargs)


if __name__ == "__main__":
    main(specs, val_validator=validation_with_sizes)
