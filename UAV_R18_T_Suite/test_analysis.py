"""Synthetic validation records exercise the ranking without training or GPU access."""
import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from . import analyze_val, specs


def record(variant, score, ratios=(1.0, 1.0)):
    row = dict(name=specs.canonical(variant), epochs=150, mAP50=0.93, mAP75=score + 0.1,
               mAP50_95=score, val_best_mAP50_95=0.88 - score)
    for mode, ratio in zip(analyze_val.MODES, ratios):
        # The paired reference time differs from the standalone R18 value.
        ms = 1.0 if variant == "R18" else 2.0
        row[mode + "_ms"] = ratio * ms
        row[mode + "_r18_ms"] = ms
        row[mode + "_ratio"] = ratio
    return row


def example(*candidates):
    return dict(dataset="DUT-Anti-UAV", split="val", smoke=False, gpu="synthetic",
                results=[*candidates, record("R18", 0.65)])


class AnalysisTests(unittest.TestCase):
    def test_speed_threshold_uses_paired_times_and_both_modes(self):
        rows, report = analyze_val.summarize(example(
            record("T1", .68, (1.05, 1.05)), record("T2", .69, (1.050001, .94)),
            record("T3", .70, (.92, 1.06)), record("T4", .67)))
        self.assertEqual([r["speed"] for r in rows], ["fail", "fail", "pass", "pass", "ref"])
        self.assertAlmostEqual(rows[2]["delta_mAP50_95_pp"], 3)
        self.assertIn(f"{specs.canonical('T1')} 的验证集", report)
        self.assertIn("暂不计算交互量", report)

    def test_no_passing_or_no_improving_model(self):
        _, report = analyze_val.summarize(example(record("T1", .67, (1.1, 1.0))))
        self.assertIn("没有候选同时满足", report)
        _, report = analyze_val.summarize(example(record("T1", .65)))
        self.assertIn("没有符合延迟要求", report)

    def test_interaction_in_percentage_points(self):
        data = example(record("T4", .67), record("T4_up", .66),
                       record("T4_down", .68), record("T4_none", .65))
        _, report = analyze_val.summarize(data)
        self.assertIn("| AP50:95 | +1.000 | +3.000 | +2.000 | -2.000 |", report)

    def test_reject_incomplete_or_unpaired_records(self):
        for patch in ({"split": "test"}, {"smoke": True}, {"smoke": None},
                      {"results": [record("T1", .67)]}, {"results": [record("R18", .65)]}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                analyze_val.summarize({**example(record("T1", .67)), **patch})
        for patch in ({"epochs": 2}, {"fp16_b16_ratio": None}, {"fp32_b1_ratio": 0.99},
                      {"mAP50_95": float("nan")}, {"mAP75": 1.1}, {"fp32_b1_ms": -1.0}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                analyze_val.summarize(example({**record("T1", .67), **patch}))
        with self.assertRaises(ValueError):
            analyze_val.summarize(example(record("T1", .67), record("T1", .67)))
        with self.assertRaises(ValueError):
            analyze_val.summarize(example(record("T1", .67)), "Det-Fly")

    def test_cli_writes_next_to_summary(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            out = Path(root) / "DUT-Anti-UAV/_eval_summary/val"
            out.mkdir(parents=True)
            raw = json.dumps(example(record("T3", .67)))
            source = out / "summary.json"
            source.write_text(raw, encoding="utf-8")
            analyze_val.main(["--project", root])
            self.assertIn("AP50:95", (out / "selection.md").read_text(encoding="utf-8"))
            with (out / "selection.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["name"] for r in rows], specs.select("T3,R18"))
            self.assertEqual(source.read_text(encoding="utf-8"), raw)


if __name__ == "__main__":
    unittest.main()
