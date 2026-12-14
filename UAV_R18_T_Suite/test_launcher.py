"""CPU-only checks for the T-series launch plan. No GPU workers are created."""
import argparse
import os
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import Mock, patch

from UAV_Scratch_8_Suite import train_queue as queue
from . import specs


class LaunchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.args = argparse.Namespace(project=Path(tmp.name).resolve(), dataset="DUT-Anti-UAV", data=None,
                                       smoke=False, force_restart=False, execute=True, only="all",
                                       gpus="0,1,2,3,4,5,6,7")
        self.parent = self.args.project / self.args.dataset

    def test_eight_slots_then_r18_on_first_free_gpu(self):
        names = specs.select("all")
        self.assertEqual(names, [specs.canonical(f"T{i}") for i in range(1, 9)] + [specs.canonical("R18")])
        workers = [Mock(pid=i + 1) for i in range(9)]
        for i, child in enumerate(workers):
            # Only GPU 5 finishes on the first poll. The ninth job must wait for that slot.
            child.poll.side_effect = [0] if i in (5, 8) else [None, 0]
        batches = []
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=self.args.gpus), \
                patch.object(queue.subprocess, "Popen", side_effect=workers) as spawn, \
                patch.object(queue.time, "sleep", side_effect=lambda _: batches.append(spawn.call_count)), \
                patch("builtins.print"):
            rc = queue.dispatch(self.args, self.parent, deque(names), queue.gpu_list(self.args.gpus), specs)
        self.assertEqual(rc, 0)
        self.assertEqual(batches, [8, 9])
        self.assertEqual(spawn.call_count, 9)
        for i, call in enumerate(spawn.call_args_list):
            cmd = call.args[0]
            self.assertEqual(Path(cmd[2]), specs.SUITE / "train_single_exp.py")
            self.assertEqual(cmd[cmd.index("--exp") + 1], names[i])
            self.assertEqual(cmd[cmd.index("--device") + 1], "0")
            self.assertEqual(call.kwargs["env"]["CUDA_VISIBLE_DEVICES"], str(i if i < 8 else 5))
            self.assertIn("--execute", cmd)
            self.assertNotIn("--force-restart", cmd)
            self.assertNotIn("--smoke", cmd)
        self.assertEqual({p.stem for p in (self.parent / "_logs").glob("*/*.log")}, set(names))

    def test_custom_selection_and_physical_gpu_mask(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="2,5,7"):
            self.assertEqual(queue.gpu_list("7, 2"), ["7", "2"])
            for bad in ("7,7", "0,2", "", "2,"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    queue.gpu_list(bad)
        self.assertEqual(specs.select("T4,T1"), [specs.canonical("T4"), specs.canonical("T1")])
        with self.assertRaises(ValueError):
            specs.select("T4,T4")

    def test_full_plan_adds_only_the_three_new_controls(self):
        controls = [specs.canonical(f"T4_{key}") for key in ("none", "up", "down")]
        self.assertEqual(specs.select("controls"), controls)
        full = specs.select("full")
        self.assertEqual(full, specs.select("all") + controls)
        self.assertEqual(len(set(full)), 12)

    def test_existing_last_job_blocks_entire_queue(self):
        existing = self.parent / specs.canonical("R18") / "results.csv"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"previous run")
        data = dict(names=["uav"], path=str(self.args.project))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=self.args.gpus), \
                patch.object(queue, "dataset_config", return_value=data), \
                patch.object(queue, "dispatch") as dispatch, patch("builtins.print"):
            with self.assertRaises(FileExistsError):
                queue.run(self.args, specs)
            self.assertEqual(existing.read_bytes(), b"previous run")
            self.args.only = "T4,T1"
            self.args.execute = False
            self.assertEqual(queue.run(self.args, specs), 0)
            dispatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
