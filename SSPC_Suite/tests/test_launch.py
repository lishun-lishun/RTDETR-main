"""Exercise the two Linux launch plans with fake GPU enumeration and short-lived workers."""

import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

BASH = os.environ.get("SSPC_BASH") or shutil.which("bash")
SUITE = Path(__file__).resolve().parents[1]
PLANS = {"4090": {"A2": "3", "A4": "4", "A5": "5"}, "A30": {"A8": "0", "A9": "1", "A10": "2"}}


@unittest.skipUnless(BASH, "Bash is required for launcher tests")
class Launch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        suite = self.root / "SSPC_Suite"
        tools = suite / "tools"
        tools.mkdir(parents=True)
        for name in ("launch.sh", "launch_8.sh"):
            shutil.copyfile(SUITE / name, suite / name)
        (tools / "generate.py").write_text("", encoding="utf-8")
        (self.root / "torch.py").write_text(
            "import os\nclass cuda:\n"
            "    def device_count(): return len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))\n"
            "    def get_device_name(i): return 'stub'\n", encoding="utf-8")
        (tools / "train_one.py").write_text(
            "import json, os, sys\n"
            "if '--execute' in sys.argv:\n"
            "    print(json.dumps([os.environ['CUDA_VISIBLE_DEVICES'], sys.argv[1:]]))\n", encoding="utf-8")

    def launch(self, *args, ok=True):
        env = dict(os.environ, GPUS="7", ONLY="A0", APPROVE_RUN="1", SMOKE="1", SEED="1", BATCH="16")
        for key in ("SSPC_ROOT", "SSPC_DATA", "PYTHONPATH", "PYTHONSAFEPATH"):
            env.pop(key, None)
        r = subprocess.run([BASH, "SSPC_Suite/launch.sh", *args], env=env, cwd=self.root,
                           text=True, capture_output=True, timeout=30)
        self.assertEqual(r.returncode, 0 if ok else 2, r.stdout + r.stderr)
        return [line for line in r.stdout.splitlines() if line.startswith("[PLAN]")]

    def test_single_selection_and_invalid_host_pairs(self):
        for host, plan in PLANS.items():
            for key, device in plan.items():
                self.assertEqual(self.launch(host, key), [f"[PLAN] {key} GPU={device}"])
        for host, key in (("4090", "A8"), ("A30", "A5"), ("A30", "A1"), ("A30", "A11")):
            self.launch(host, key, "--execute", ok=False)
        self.assertFalse((self.root / "runs").exists())

    def test_host_groups_use_one_visible_gpu_per_worker(self):
        for host, plan in PLANS.items():
            self.assertEqual(self.launch(host, "all", "--execute"),
                             [f"[PLAN] {k} GPU={v}" for k, v in plan.items()])
            logs, = (self.root / "runs" / "SSPC" / host / "_logs").iterdir()
            self.assertEqual({p.stem for p in logs.glob("*.pid")}, set(plan))
            for key, gpu in plan.items():
                path = logs / f"{key}.log"
                deadline = time.monotonic() + 10
                while (not path.exists() or not path.stat().st_size) and time.monotonic() < deadline:
                    time.sleep(0.05)
                visible, args = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(visible, gpu)
                for arg, value in (("--exp", key), ("--device", gpu), ("--batch", "8"), ("--seed", "0")):
                    self.assertEqual(args[args.index(arg) + 1], value)
                self.assertNotIn("--smoke", args)
