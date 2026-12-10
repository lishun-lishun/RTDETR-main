"""Exercise the server's direct script invocation with a competing package on sys.path."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestScriptImports(unittest.TestCase):
    def test_verify_prefers_checkout_even_if_already_on_pythonpath(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as directory:
            shadow = Path(directory) / "ultralytics"
            shadow.mkdir()
            (shadow / "__init__.py").write_text(
                'raise RuntimeError("imported shadow Ultralytics")\n', encoding="utf-8"
            )
            paths = [directory, str(repo)]
            if os.environ.get("PYTHONPATH"):
                paths.append(os.environ["PYTHONPATH"])
            result = subprocess.run(
                [sys.executable, str(repo / "Exp32_OnDemand_Backbone" / "verify.py"), "--help"],
                cwd=directory,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(paths)},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("--backward", result.stdout)
