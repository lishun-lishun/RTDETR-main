"""Validation analysis is complete before test. Test results are displayed in fixed order."""
from __future__ import annotations

import argparse
import statistics as stats
from pathlib import Path

from .protocol import NAMES, WEIGHTS, best, selected, table, validated_runs

METRICS = ("Precision", "Recall", "AP50", "AP75", "AP50_95", "fitness")


def values(row):
    return {k: row[k] for k in ("epoch", *METRICS)}


def mean_ap(rows):
    return stats.mean(x["AP50_95"] for x in rows)


def describe(rows):
    result = {}
    for k in METRICS:
        data = [r[k] for r in rows]
        result[k + "_mean"] = stats.mean(data)
        result[k + "_std"] = stats.pstdev(data)
    return result


def stages(curves):
    milestones, peaks, windows = [], [], []
    for key, rows in curves.items():
        for stop in (50, 100, 150, 200):
            milestones.append(dict(model=key, **values(rows[stop - 1])))
            for scope, start in (("stage", stop - 49), ("cumulative", 1)):
                piece = rows[start - 1:stop]
                for metric in METRICS:
                    peaks.append(dict(model=key, scope=scope, first=start, last=stop, maximized=metric,
                                      **values(best(piece, metric))))
        for stop in (150, 200):
            windows.append(dict(model=key, first=stop - 19, last=stop, **describe(rows[stop - 20:stop])))
    return milestones, peaks, windows


def convergence(curves):
    """Use a common validation target. Do not measure each model against its own final score."""
    ref = curves["R18"]
    target = mean_ap(ref[130:150])
    rows = []
    for key, series in curves.items():
        first = next((i for i in range(5, 201) if mean_ap(series[i - 5:i]) >= target), None)
        row = dict(model=key, common_target=target, first_5epoch_mean_at_target=first,
                   mean_AP_first50=mean_ap(series[:50]), mean_AP_first150=mean_ap(series[:150]),
                   train_val_hours=sum(r["seconds"] for r in series) / 3600)
        for stop in (150, 200):
            end = series[stop - 1]["AP50_95"]
            peak = best(series[:stop], "AP50_95")
            row.update({f"epoch{stop}": end, f"best_AP_by{stop}": peak["AP50_95"],
                        f"peak_epoch_by{stop}": peak["epoch"],
                        f"endpoint_delta{stop}_pp": 100 * (end - ref[stop - 1]["AP50_95"]),
                        f"best_delta{stop}_pp": 100 * (peak["AP50_95"] - best(ref[:stop], "AP50_95")["AP50_95"]),
                        f"mean20_delta{stop}_pp": 100 * (mean_ap(series[stop - 20:stop])
                                                       - mean_ap(ref[stop - 20:stop]))})
        row["change_in_mean20_gap_pp"] = row["mean20_delta200_pp"] - row["mean20_delta150_pp"]
        rows.append(row)
    return rows


def retention(before, after):
    if before > 0:
        if after <= 0:
            return "前期领先未保持"
        return "保持领先，差距缩小" if after < before else "保持领先，差距持平或扩大"
    return "后期转为领先" if after > 0 else "两个阶段均未领先"


def fmt(value):
    if value is None:
        return "—"
    return f"{value:.5f}" if isinstance(value, float) else str(value)


def markdown(headers, records):
    return ["| " + " | ".join(map(fmt, line)) + " |"
            for line in [headers, ["---"] * len(headers), *records]] + [""]


def validation_report(out, curves, smoke=False):
    from .figures.gen_fig_training import plot_curves
    out.mkdir(parents=True, exist_ok=True)
    table(out / "curves.csv", [dict(model=k, **r) for k, rows in curves.items() for r in rows])
    chosen = [dict(model=k, checkpoint=f, **values(rows[e - 1]))
              for k, rows in curves.items() for f, e in selected(rows, smoke).items()]
    table(out / "selected_by_val.csv", chosen)
    plot_curves(out, curves)
    if smoke:
        (out / "validation.md").write_text("# 两轮冒烟检查\n\n第 1 轮模拟 150 轮边界，第 2 轮模拟 200 轮。仅用于检查流程。\n",
                                           encoding="utf-8")
        return
    points, peaks, windows = stages(curves)
    compare = convergence(curves)
    for file, rows in (("milestones", points), ("stage_bests", peaks), ("window_stats", windows),
                       ("convergence", compare)):
        table(out / (file + ".csv"), rows)

    lines = ["# DUT-Anti-UAV · 200 轮验证集对照", "",
             "三组使用同一随机种子。以下差值均为相对同期 R18 的 AP50:95 百分点变化。"
             "单次训练的逐轮波动不能代替多随机种子的不确定性。", "",
             "## 150 轮的优势到 200 轮是否仍在", "",
             "主比较使用第 131–150 轮与第 181–200 轮的平均值，同时列出单轮及累计峰值，避免把偶然单轮波动当作趋势。", ""]
    lines += markdown(["模型", "第 150 轮 Δ", "第 200 轮 Δ", "前 150 轮峰值 Δ", "前 200 轮峰值 Δ",
                       "131–150 均值 Δ", "181–200 均值 Δ", "领先幅度变化"],
                      [[r["model"], *[f"{r[k]:+.3f}" for k in ("endpoint_delta150_pp", "endpoint_delta200_pp",
                        "best_delta150_pp", "best_delta200_pp", "mean20_delta150_pp",
                        "mean20_delta200_pp", "change_in_mean20_gap_pp")]] for r in compare[1:]])
    for r in compare[1:]:
        lines += [f"- **{r['model']}** 的 20 轮均值{retention(r['mean20_delta150_pp'], r['mean20_delta200_pp'])}。"
                  f"按单轮比较，{retention(r['endpoint_delta150_pp'], r['endpoint_delta200_pp'])}。"]
    lines += ["", "## 收敛速度与最终精度", "",
              f"共同目标为 R18 第 131–150 轮 AP50:95 均值 {compare[0]['common_target']:.5f}。"
              "首次达标轮指连续 5 轮的移动均值第一次达到该值的窗口末轮。空值表示 200 轮内未达到。"
              "时长含验证及保存，受 GPU 负载影响。", ""]
    lines += markdown(["模型", "前 50 轮均值", "前 150 轮均值", "首次达标轮", "累计峰值轮", "训练时长 (h)"],
                      [[r[k] for k in ("model", "mean_AP_first50", "mean_AP_first150", "first_5epoch_mean_at_target",
                                        "peak_epoch_by200", "train_val_hours")] for r in compare])
    for r in compare[1:]:
        a, b = r["first_5epoch_mean_at_target"], compare[0]["first_5epoch_mean_at_target"]
        if a is None or b is None:
            verdict = "至少一组未达共同目标，无法比较达标时间"
        else:
            verdict = "同时达标" if a == b else f"比 R18 {'早' if a < b else '晚'} {abs(a-b)} 轮达标"
        lines.append(f"- **{r['model']}** {verdict}，最后 20 轮均值相差 {r['mean20_delta200_pp']:+.3f} 个百分点。")
    lines += ["", "## 关键轮次", ""]
    lines += markdown(["模型", "轮次", *METRICS], [[r["model"], *values(r).values()] for r in points])
    lines += ["## 每 50 轮阶段最佳", "", "下表按各段 AP50:95 最大值取同一轮的全部指标。"
              "stage_bests.csv 还列出各阶段与累计区间对每个指标单独取最大值的结果。", ""]
    lines += markdown(["模型", "阶段", "轮次", *METRICS],
                      [[r["model"], f"{r['first']}–{r['last']}", *values(r).values()]
                       for r in peaks if r["scope"] == "stage" and r["maximized"] == "AP50_95"])
    lines += ["## 20 轮均值 ± 总体标准差", ""]
    lines += markdown(["模型", "区间", *METRICS[:-1]],
                      [[r["model"], f"{r['first']}–{r['last']}",
                        *[f"{r[k+'_mean']:.5f} ± {r[k+'_std']:.5f}" for k in METRICS[:-1]]] for r in windows])
    lines += ["## 评测前确定的权重", "", "沿用原生验证集 fitness = 0.1 × AP50 + 0.9 × AP50:95，"
              "使用训练器实际记录的分数，同分取后一次。last.pt 固定为第 200 轮。", ""]
    lines += markdown(["模型", "权重", "轮次", *METRICS],
                      [[r["model"], r["checkpoint"], *values(r).values()] for r in chosen])
    lines += ["![训练曲线](training_curves.png)", "", "![收敛与差值](convergence.png)"]
    (out / "validation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def comparison_report(out, rows, smoke):
    if [(r["model"], r["checkpoint"]) for r in rows] != [(k, f) for f in WEIGHTS for k in NAMES]:
        raise ValueError("Expected the full fixed nine-checkpoint comparison")
    title = "冒烟验证 · 仅验证集" if smoke else "DUT-Anti-UAV · 固定权重测试集结果"
    lines = [f"# {title}", "", "[训练与验证集分析](validation.md)", "",
             "表格按预先指定的权重和模型顺序列出。Precision、Recall 和总体 AP 沿用仓库原生指标。"
             "尺寸指标使用原图像素面积、COCOeval bbox、maxDets=100，空档标为 —。"
             "CSV 另列同一 COCO 口径的全部总体 AP。", ""]
    cols = ("model", "checkpoint", "epoch", "Precision", "Recall", "AP50", "AP75", "AP50_95",
            "AP_small", "AP_medium", "AP_large")
    lines += markdown(cols, [[r[c] for c in cols] for r in rows])
    if not smoke:
        lines += ["## 相对同一权重类型 R18 的差值", "", "单位为百分点。以下对比仅作描述，不参与选择。", ""]
        gaps = []
        for f in WEIGHTS:
            ref = next(r for r in rows if r["model"] == "R18" and r["checkpoint"] == f)
            for row in rows:
                if row["checkpoint"] == f and row["model"] != "R18":
                    gaps.append([row["model"], f, *[None if row[k] is None or ref[k] is None
                                                   else 100 * (row[k] - ref[k]) for k in cols[3:]]])
        lines += markdown(["模型", "权重", *cols[3:]], gaps)
        lines += ["150 轮与 200 轮的验证集最优权重可能相同，也可能来自不同轮次。"
                  "是否保持领先的主分析见验证集报告。", ""]
    modes = ("fp32_b1", "fp32_b16", "fp16_b1", "fp16_b16")
    lines += ["## 融合整机推理", "", "各列为中位数毫秒/图与 FPS。计时只包括 GPU 前向。"
              "完整批延迟、P95、计数器及精确参数量见 CSV。", ""]
    lines += markdown(["模型", "权重", "参数 (M)", "GFLOPs", *modes],
                      [[r["model"], r["checkpoint"], r["params_M"], r["GFLOPs"],
                        *[f"{r[m+'_ms_image']:.3f} / {r[m+'_fps']:.1f}" for m in modes]] for r in rows])
    (out / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regenerate validation tables and curves only")
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    _, series = validated_runs(args.run)
    validation_report(args.run / "_report", series)
