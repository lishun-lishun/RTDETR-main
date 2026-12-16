"""Run the common scratch evaluate protocol with the C-series registry."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_R18_C_Suite import specs
from UAV_Scratch_8_Suite.evaluate import main


def validation_with_sizes(**kwargs):
    from UAV_R18_T_Suite.size_recall import SizeValidator
    return SizeValidator(**kwargs)


if __name__ == "__main__":
    main(specs, val_validator=validation_with_sizes)
