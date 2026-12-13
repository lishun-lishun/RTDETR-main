"""Run train_single_exp with the R18 A1-A8 registry and the shared FP32 scratch protocol."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_R18_A_Suite import specs
from UAV_Scratch_8_Suite.train_single_exp import main


if __name__ == "__main__":
    main(specs)
