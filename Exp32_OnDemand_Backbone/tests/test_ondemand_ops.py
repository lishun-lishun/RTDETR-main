#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FP64 algebraic fusion, physical zero-edge pruning, & gradient flow unit tests for `Exp32_OnDemand_Backbone`."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
# Direct script launches must resolve this checkout before any installed Ultralytics.
sys.path[:0] = [str(HERE), str(REPO_ROOT)]
for _fb in (
    str(REPO_ROOT / ".pypkg"),
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
):
    if os.path.isdir(_fb) and _fb not in sys.path:
        sys.path.append(_fb)

import torch
from ultralytics.nn.modules.hrnet_lite_suite import _HighResolutionModule
from Exp32_OnDemand_Backbone.ondemand_ops import (
    OnDemandDualFetcher,
    OnDemandLatentBus,
    SparseGateHRModule,
    SubBranchHRModule,
)


class TestOnDemandOps(unittest.TestCase):
    def test_ondemand_latent_bus_zero_init_and_fp64_fusion(self):
        bus = OnDemandLatentBus([18, 36, 72], bus_dim=48, anchor_idx=1).double()
        feats = [
            torch.randn(2, 18, 32, 32, dtype=torch.float64),
            torch.randn(2, 36, 16, 16, dtype=torch.float64),
            torch.randn(2, 72, 8, 8, dtype=torch.float64),
        ]
        bus.eval()
        with torch.no_grad():
            init_out = bus(feats)
            for a, b in zip(init_out, feats):
                torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)

        # Wake zero-init read BNs with non-zero weights and verify FP64 deploy fusion exactness
        bus.train()
        with torch.no_grad():
            for rp in bus.read_projs.values():
                rp[1].weight.uniform_(-0.5, 0.5)
                rp[1].bias.uniform_(-0.2, 0.2)
        for _ in range(2):
            sum(t.mean() for t in bus(feats)).backward()
        bus.eval()
        with torch.no_grad():
            y_ref = bus(feats)
            bus.train()
            bus.switch_to_deploy()
            bus.switch_to_deploy()
            bus.eval()
            y_dep = bus(feats)
            for a, b in zip(y_ref, y_dep):
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)

    def test_ondemand_dual_fetcher_zero_init_and_fp64_fusion(self):
        df = OnDemandDualFetcher(18, 36, 72).double()
        p2 = torch.randn(2, 18, 32, 32, dtype=torch.float64)
        p3 = torch.randn(2, 36, 16, 16, dtype=torch.float64)
        p4 = torch.randn(2, 72, 8, 8, dtype=torch.float64)
        df.eval()
        with torch.no_grad():
            torch.testing.assert_close(df(p2, p3, p4), p3, atol=0.0, rtol=0.0)

        df.train()
        with torch.no_grad():
            for mod in (df.detail_low, df.detail_high, df.sem_proj):
                mod[1].weight.uniform_(-0.5, 0.5)
                mod[1].bias.uniform_(-0.2, 0.2)
        df(p2, p3, p4).mean().backward()
        df.eval()
        with torch.no_grad():
            y_ref = df(p2, p3, p4)
            df.train()
            df.switch_to_deploy()
            df.switch_to_deploy()
            df.eval()
            torch.testing.assert_close(df(p2, p3, p4), y_ref, atol=1e-12, rtol=1e-12)

    def test_sparse_gate_hr_module_physical_pruning_fp64(self):
        hr = _HighResolutionModule(3, (2, 2, 2), (18, 36, 72), sparse_fuse=True).double()
        sg = SparseGateHRModule(hr, "s3_m0", sparsity_lambda=0.01).double()
        feats = [
            torch.randn(2, 18, 32, 32, dtype=torch.float64),
            torch.randn(2, 36, 16, 16, dtype=torch.float64),
            torch.randn(2, 72, 8, 8, dtype=torch.float64),
        ]
        sg.train()
        self.assertGreater(sg.aux_loss.item(), 0.0)
        # Force 2 edges to exact zero (`u <= -2.4`) and 2 edges to intermediate values
        keys = list(sg.edge_logits.keys())
        with torch.no_grad():
            sg.edge_logits[keys[0]].fill_(-3.5)
            sg.edge_logits[keys[1]].fill_(-4.0)
            sg.edge_logits[keys[2]].fill_(0.3)
            sg.edge_logits[keys[3]].fill_(-0.4)
        (sum(t.mean() for t in sg(feats)) + sg.aux_loss).backward()
        sg.eval()
        with torch.no_grad():
            y_ref = sg(feats)
            sg.switch_to_deploy()
            sg.switch_to_deploy()
            y_dep = sg(feats)
            for a, b in zip(y_ref, y_dep):
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
            # Confirm the 2 zeroed edges were physically deleted (`None`) from fuse_layers!
            non_null_edges = sum(
                1
                for i in range(3)
                for j in range(3)
                if i != j and sg.hr_mod.fuse_layers[i][j] is not None
            )
            self.assertEqual(non_null_edges, 2)

    def test_sub_branch_hr_module_fp64(self):
        hr = _HighResolutionModule(3, (2, 2, 2), (18, 36, 72), sparse_fuse=True).double()
        sub = SubBranchHRModule(hr, keep_fusion=True).double()
        feats = [
            torch.randn(2, 36, 16, 16, dtype=torch.float64),
            torch.randn(2, 72, 8, 8, dtype=torch.float64),
        ]
        sub.train()
        sum(t.mean() for t in sub(feats)).backward()
        sub.eval()
        with torch.no_grad():
            y_ref = sub(feats)
            sub.switch_to_deploy()
            y_dep = sub(feats)
            for a, b in zip(y_ref, y_dep):
                torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
