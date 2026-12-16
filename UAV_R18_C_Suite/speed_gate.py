"""Run the common scratch speed_gate protocol with the C-series registry."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_R18_C_Suite import specs
from UAV_Scratch_8_Suite.speed_gate import main


if __name__ == "__main__":
    main(specs, max_ratio=specs.MAX_RATIO)
