"""speed_gate with the R18 lift registry and shared scratch protocol."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_R18_Lift_Suite import specs
from UAV_Scratch_8_Suite.speed_gate import main


if __name__ == "__main__":
    main(specs, max_ratio=1.05)
