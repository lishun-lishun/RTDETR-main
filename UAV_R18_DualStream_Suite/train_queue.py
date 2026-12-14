"""One process per physical GPU, non-DDP. 8 factorial cells start on 8 GPUs; R18 reference queues next."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from UAV_R18_DualStream_Suite import specs
from UAV_Scratch_8_Suite.train_queue import main

if __name__ == "__main__":
    main(specs)
