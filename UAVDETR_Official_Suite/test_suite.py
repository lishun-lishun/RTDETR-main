"""Offline tests for the process boundary, launcher and upstream model contract."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from . import train_uavdetr as launcher
from .official import MODEL


class LaunchTests(unittest.TestCase):
    def test_pairs(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"):
            self.assertEqual(list(launcher.pairs(launcher.DATASETS, "0,1,2,3,4,5,6,7").values()),
                             ["0,1", "2,3", "4,5", "6,7"])
            for value in ("0", "1,1", "01,1", "0,8", "0,1,2"):
                with self.assertRaises(ValueError):
                    launcher.pairs(["DUT-Anti-UAV"], value)

    def test_independent_rendezvous_and_masks(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(launcher.subprocess, "Popen") as create:
            launcher.launch(Path(tmp), "4,6", False)
            cmd = create.call_args.args[0]
            self.assertIn("--standalone", cmd)
            self.assertIn("--nproc_per_node=2", cmd)
            self.assertNotIn("--smoke", cmd)
            self.assertEqual(create.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "4,6")

    def test_custom_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("train", "valid"):
                (root/name).mkdir()
            file = root/"data.yaml"
            file.write_text("path: .\ntrain: train\nval: valid\n")
            self.assertEqual(launcher.resolve_data("DUT-Anti-UAV", file)["val"], (root/"valid").resolve().as_posix())
            file.write_text("path: .\ntrain: train\nval: valid\ntest: valid\n")
            with self.assertRaises(ValueError):
                launcher.resolve_data("DUT-Anti-UAV", file)

    def test_model(self):
        cfg = yaml.safe_load(MODEL.read_bytes())
        self.assertEqual(cfg["head"][-1], [[16, 18, 20, 22], 1, "RTDETRDecoder", ["nc", 128, 300, 4, 8, 3]])


if __name__ == "__main__":
    unittest.main()
