#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
8-GPU Subprocess-Isolated Master Evaluator for `final_model/<Dataset>/<Model>/weights/best.pt`.
Evaluates checkpoints on a selected split (test by default), saves CSV and prints
per-dataset and macro-average tables. Use val while selecting Neck candidates.
"""

import sys
if sys.version_info < (3, 8):
    sys.exit(
        f"[ERROR] eval_final_suite_8gpu.py requires Python 3.8+ (detected: {sys.version}).\n"
        f"Please activate your Conda environment first:\n"
        f"    conda activate ultralytics_rtdetr\n"
    )

import argparse
import copy
import csv
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(REPO_ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(REPO_ROOT / ".yolo"))
if (REPO_ROOT / "ultralytics").is_dir():
    sys.path.insert(0, str(REPO_ROOT))
if (REPO_ROOT / ".pypkg").is_dir():
    sys.path.insert(0, str(REPO_ROOT / ".pypkg"))
for fallback_env in [
    r"E:\envs\my_env\Lib\site-packages",
    r"E:\envs\isaaclab\Lib\site-packages",
    r"E:\envs\RareCLIP\Lib\site-packages",
]:
    if os.path.isdir(fallback_env):
        sys.path.append(fallback_env)


def bench(model, device, batch: int, half: bool, imgsz: int = 640, warmup: int = 15, iters: int = 40):
    import torch
    m = copy.deepcopy(model).eval().to(device)
    if half and device.type == "cuda":
        m = m.half()
    dtype = torch.float16 if (half and device.type == "cuda") else torch.float32
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=dtype)
    with torch.no_grad():
        for _ in range(warmup):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / (iters * batch) * 1000.0
    return ms, 1000.0 / ms


def eval_single(dataset: str, model_name: str, ckpt: str, data_yaml: str, out_jsonl: str, split: str = "test", imgsz: int = 640):
    import torch
    from ultralytics import RTDETR
    from ultralytics.utils.torch_utils import get_flops

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if has_cuda else "cpu")
    val_device = "0" if has_cuda else "cpu"
    det = RTDETR(ckpt)
    res = det.val(data=data_yaml, split=split, imgsz=imgsz, batch=16, device=val_device, verbose=False)
    P, R = float(res.box.mp), float(res.box.mr)
    F1 = (2 * P * R / (P + R)) if (P + R) > 0 else 0.0

    net = RTDETR(ckpt).model
    net.fuse()
    params_m = sum(p.numel() for p in net.parameters()) / 1e6
    grads = sum(p.numel() for p in net.parameters() if p.requires_grad)
    try:
        gflops = float(get_flops(copy.deepcopy(net), imgsz=imgsz))
    except Exception:
        gflops = -1.0

    fp16_b16_ms, fp16_b16_fps = bench(net, device, 16, True, imgsz)
    fp32_b1_ms, fp32_b1_fps = bench(net, device, 1, False, imgsz)

    row = {
        "Dataset": dataset,
        "Split": split,
        "Model": model_name,
        "Params_M": round(params_m, 2),
        "Grads": int(grads),
        "GFLOPs": round(gflops, 1),
        "P": round(P, 4),
        "R": round(R, 4),
        "F1": round(F1, 4),
        "mAP50": round(float(res.box.map50), 4),
        "mAP75": round(float(res.box.map75), 4),
        "mAP50_95": round(float(res.box.map), 4),
        "FP16_b16_ms": round(fp16_b16_ms, 2),
        "FP16_b16_FPS": round(fp16_b16_fps, 1),
        "FP32_b1_ms": round(fp32_b1_ms, 2),
        "FP32_b1_FPS": round(fp32_b1_fps, 1),
    }
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[DONE] [{dataset}] {model_name} | mAP50={row['mAP50']} | mAP75={row['mAP75']} | mAP50:95={row['mAP50_95']} | FP16={row['FP16_b16_ms']}ms | FP32={row['FP32_b1_ms']}ms", flush=True)


def main():
    parser = argparse.ArgumentParser(description="8-GPU Parallel Evaluator for final_model/")
    parser.add_argument("--single", action="store_true", help="Internal flag for single-checkpoint subprocess")
    parser.add_argument("--dataset", type=str, default="")
    parser.add_argument("--model-name", type=str, default="")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--data-yaml", type=str, default="")
    parser.add_argument("--out-jsonl", type=str, default="")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--datasets", type=str, default="", help="Optional comma-separated dataset names")
    parser.add_argument("--models", type=str, default="", help="Optional comma-separated model keys")
    parser.add_argument("--save-root", type=str, default="final_model", help="Top-level model directory (e.g. Final_zuhe_data)")
    args = parser.parse_args()

    if args.single:
        eval_single(args.dataset, args.model_name, args.ckpt, args.data_yaml, args.out_jsonl, split=args.split)
        return

    from RTDETR_Final_Paper_Suite.train_final_suite import resolve_dataset_yaml

    save_root = Path(args.save_root)
    final_root = save_root if save_root.is_absolute() else (REPO_ROOT / save_root)
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        parser.error("--gpus must list at least one GPU")
    all_datasets = ["DUT-Anti-UAV", "Det-Fly", "TIB-Net", "NPS-Drones"]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else all_datasets
    unknown = set(datasets) - set(all_datasets)
    if unknown:
        parser.error(f"Unknown datasets: {sorted(unknown)}")
    selected_models = {m.strip() for m in args.models.split(",") if m.strip()} if args.models else None

    tasks = []
    for ds in datasets:
        ds_dir = final_root / ds
        if not ds_dir.is_dir():
            continue
        data_yaml = str(resolve_dataset_yaml(ds, save_root=str(save_root)))
        for ckpt in sorted(ds_dir.glob("*/weights/best.pt")):
            model_name = ckpt.parents[1].name
            if selected_models is None or model_name in selected_models:
                tasks.append((ds, model_name, str(ckpt), data_yaml))

    if not tasks:
        print(f"[INFO] No checkpoints found under {final_root}/<Dataset>/*/weights/best.pt")
        return

    print(f">>> Evaluating {len(tasks)} models across GPUs {gpus} (split={args.split})...", flush=True)
    for g in gpus:
        p = final_root / f"_eval_{args.split}_gpu{g}.jsonl"
        if p.exists():
            p.unlink()

    def run_gpu_queue(gpu_idx: int, gpu_id: str):
        out_jsonl = str(final_root / f"_eval_{args.split}_gpu{gpu_id}.jsonl")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        for i in range(gpu_idx, len(tasks), len(gpus)):
            ds, mname, ckpt, dyaml = tasks[i]
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--single", "--dataset", ds, "--model-name", mname,
                "--ckpt", ckpt, "--data-yaml", dyaml, "--out-jsonl", out_jsonl, "--split", args.split,
            ]
            subprocess.run(cmd, env=env, check=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(run_gpu_queue, idx, g) for idx, g in enumerate(gpus)]
        for f in futs:
            f.result()

    rows = []
    for g in gpus:
        p = final_root / f"_eval_{args.split}_gpu{g}.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))

    ds_order = {d: i for i, d in enumerate(datasets)}
    m_order = {
        "Baseline_R18": 0, "Baseline_HRNet": 1,
        "Imp1_Backbone_HRNetStarFast": 2,
        "Imp2_Neck_P3DecoupledCDC": 3, "Imp3_MatcherLoss_CoupledO2M": 4, "Final_Ours_Full_V2": 5,
        "Imp2_Neck_HiLoHaar": 6, "Imp3_Loss_InnerNWD": 7, "Imp12_Backbone_Neck": 8, "Final_Ours_Full": 9,
        "R18_NeckA_LCDRepPConv": 10, "R18_NeckB_StarRepCCFM": 11,
        "R18_NeckC_SubPixelDyGate": 12, "R18_NeckD_DyTStripAIFI": 13,
        "R18_NeckE_MaxConvDownRep": 14,
        "Imp1_NeckA_LCDRepPConv": 20, "Imp1_NeckB_StarRepCCFM": 21,
        "Imp1_NeckC_SubPixelDyGate": 22, "Imp1_NeckD_DyTStripAIFI": 23,
        "Imp1_NeckE_MaxConvDownRep": 24,
        "Imp3A_ScaleAdaptiveCDN": 30, "Imp3B_SaliencyQuerySel": 31,
        "Imp3C_ScaleMatcherO2M": 32, "Imp3D_ScaleMPDIoU": 33,
        "Imp1_Imp3A_ScaleAdaptiveCDN": 40, "Imp1_Imp3B_SaliencyQuerySel": 41,
        "Imp1_Imp3C_ScaleMatcherO2M": 42, "Imp1_Imp3D_ScaleMPDIoU": 43,
        "R18_SlimNative": 50, "R18_NeckF_SPCDAG": 51, "R18_NeckG_COSIPyramid": 52,
        "R18_NeckH_PALPPyramid": 53, "R18_NeckI_StarMatchedSNR": 54, "R18_NeckJ_HFRepNeck": 55,
        "Imp1_SlimNative": 60, "Imp1_NeckF_SPCDAG": 61, "Imp1_NeckG_COSIPyramid": 62,
        "Imp1_NeckH_PALPPyramid": 63, "Imp1_NeckI_StarMatchedSNR": 64, "Imp1_NeckJ_HFRepNeck": 65,
        "R18_Head1_SubPixelFDR": 70, "R18_Head2_MRFDeform": 71, "R18_Head3_CAHMAL": 72,
        "R18_Head4_IMRDenseSup": 73, "R18_Head5_LDCQuerySel": 74,
        "Imp1_Head1_SubPixelFDR": 80, "Imp1_Head2_MRFDeform": 81, "Imp1_Head3_CAHMAL": 82,
        "Imp1_Head4_IMRDenseSup": 83, "Imp1_Head5_LDCQuerySel": 84,
        "R18_NeckK_FreqAlignCCFM": 90, "R18_NeckL_SPDPeakPAN": 91,
        "R18_NeckM_GlobalGDCCFM": 92, "R18_NeckN_SNRCalibCCFM": 93,
        "Imp1_NeckK_FreqAlignCCFM": 100, "Imp1_NeckL_SPDPeakPAN": 101,
        "Imp1_NeckM_GlobalGDCCFM": 102, "Imp1_NeckN_SNRCalibCCFM": 103,
        "R18_Neck_RepEdgePAN": 110, "Imp1_Neck_RepEdgePAN": 111,
        "R18_Neck_EdgePriorCCFM": 112, "Imp1_Neck_EdgePriorCCFM": 113,
        "R18_Neck_EdgePriorCCFM96": 114, "Imp1_Neck_EdgePriorCCFM96": 115,
        "R18_NeckO_HiResPeakAIFI": 116, "R18_NeckP_DoGStarCCFM": 117,
        "R18_NeckQ_SubPixelBiAlign": 118, "R18_NeckR_CoordAxialGD": 119,
        "Imp1_NeckO_HiResPeakAIFI": 120, "Imp1_NeckP_DoGStarCCFM": 121,
        "Imp1_NeckQ_SubPixelBiAlign": 122, "Imp1_NeckR_CoordAxialGD": 123,
        "R18_NeckS_ScaleBudget": 124, "Imp1_NeckS_ScaleBudget": 125,
        "R18_NeckT_PackedSplit": 126, "Imp1_NeckT_PackedSplit": 127,
        "R18_NeckU_SumDiff": 128, "Imp1_NeckU_SumDiff": 129,
        "R18_NeckV_PhaseDown": 130, "Imp1_NeckV_PhaseDown": 131,
        "R18_NeckW_PANGradient": 132, "Imp1_NeckW_PANGradient": 133,
        "R18_NeckX_CentroidShift": 134, "Imp1_NeckX_CentroidShift": 135,
        "R18_NeckY_CoarsePathDrop": 136, "Imp1_NeckY_CoarsePathDrop": 137,
        "R18_NeckZ_DirectP5": 138, "Imp1_NeckZ_DirectP5": 139,
        "R18_NeckN1_HaarFoldPAN": 140, "Imp1_NeckN1_HaarFoldPAN": 141,
        "R18_NeckN2_CDCRepCCFM": 142, "Imp1_NeckN2_CDCRepCCFM": 143,
        "R18_NeckN3_QualityAuxCCFM": 144, "Imp1_NeckN3_QualityAuxCCFM": 145,
        "R18_NeckN4_SlimP5SubPixelP3": 146, "Imp1_NeckN4_SlimP5SubPixelP3": 147,
        "R18_NeckN5_P3PackedSplit": 148, "Imp1_NeckN5_P3PackedSplit": 149,
        "R18_NeckN6_CoarseScale": 150, "Imp1_NeckN6_CoarseScale": 151,
        "R18_NeckN7_ShuffleDown": 152, "Imp1_NeckN7_ShuffleDown": 153,
        "R18_NeckN8_LocalAIFI": 154, "Imp1_NeckN8_LocalAIFI": 155,
        "R18_NeckN9_P3DualCDC": 156, "Imp1_NeckN9_P3DualCDC": 157,
        "R18_NeckN10_DecoupledP3": 158, "Imp1_NeckN10_DecoupledP3": 159,
        "R18_NeckN11_DecoupledCentroid": 160, "Imp1_NeckN11_DecoupledCentroid": 161,
        "R18_NeckN12_DecoupledDualCDC": 162, "Imp1_NeckN12_DecoupledDualCDC": 163,
        "R18_NeckN13_TopDownCDCPathDrop": 164, "Imp1_NeckN13_TopDownCDCPathDrop": 165,
        "R18_NeckN14_GroupCoarseDrop": 166, "Imp1_NeckN14_GroupCoarseDrop": 167,
        "R18_NeckN15_ConditionalPANGradient": 168, "Imp1_NeckN15_ConditionalPANGradient": 169,
        "R18_NeckN16_LowPassCoarseDrop": 170, "Imp1_NeckN16_LowPassCoarseDrop": 171,
        "R18_NeckN13_TopDownCDCOnly": 172, "Imp1_NeckN13_TopDownCDCOnly": 173,
        "R18_NeckN15_FixedPANGradient": 174, "Imp1_NeckN15_FixedPANGradient": 175,
        "R18_NeckN17_CSCR": 176, "Imp1_NeckN17_CSCR": 177,
        "R18_NeckN17_SymmetricTie": 178, "Imp1_NeckN17_SymmetricTie": 179,
        "R18_NeckN18_TriHub": 180, "Imp1_NeckN18_TriHub": 181,
        "R18_NeckN19_ParallelPyramid": 182, "Imp1_NeckN19_ParallelPyramid": 183,
        "R18_NeckN20_FineFirst": 184, "Imp1_NeckN20_FineFirst": 185,
        "R18_NeckN21_BoundedFusion": 186, "Imp1_NeckN21_BoundedFusion": 187,
        "R18_NeckN22_NullSpaceDown": 188, "Imp1_NeckN22_NullSpaceDown": 189,
        "R18_NeckN23_MomentUpsample": 190, "Imp1_NeckN23_MomentUpsample": 191,
        "R18_NeckN25_PartialSpatial": 192, "R18_NeckN26_LatentPAN": 193,
        "R18_NeckN27_AxialMoment": 194, "R18_NeckN28_LateralBypass": 195,
        "R18_NeckN29_AllScaleCDCPathDrop": 196, "R18_NeckN30_MexicanHatRepCCFM": 197,
        "R18_NeckN31_PreUpScaleNormCCFM": 198, "R18_NeckN32_LocalContrastRepCCFM": 199,
        "R18_NeckN33_AnisoBoxClampCCFM": 200, "R18_NeckN34_LatentCDCBypassPAN": 201,
        "R18_NeckN35_ConditionalCDC_PAN": 202, "R18_NeckN36_ScaleTempRepCCFM": 203,
        "R18_NeckN37_BypassDrop": 204, "R18_NeckN38_TileDrop": 205,
        "R18_NeckN39_SplitNorm": 206, "R18_NeckN40_DCTransfer": 207,
        "R18_NeckN41_LateralPAN": 208, "R18_NeckN42_EarlyP4": 209,
        "R18_NeckN43_SwishBetaTopDownCDC": 210, "R18_NeckN44_CondPAN_SwishBetaCDC": 211,
        "R18_NeckN45_CleanLatentCDCBypass": 212, "R18_NeckN46_PreUpCDCBypass": 213,
        "R18_NeckN47_ZeroIdCDCRepCCFM": 214, "R18_NeckN48_PeakEnergyRepPAN": 215,
        "R18_NeckN49_ActAlignedTopDownCDC": 216, "R18_NeckN50_DualScaleDropCDC": 217,
        "R18_NeckN51_NativePreserving": 218, "R18_NeckN51_EqualParams": 219,
        "R18_NeckN55_LatentContext": 220, "HRNet_NeckN51_NativePreserving": 221,
        "HRNet_NeckN55_LatentContext": 222, "Exp31_NeckN51": 223, "Exp32_NeckN51": 224,
        "R18_Imp3V3_AxisOverlap": 225, "R18_Imp3V3_EdgeTolerance": 226, "R18_Imp3V3_AreaAspect": 227,
        "R18_Imp3V3_AmbiguityCost": 228, "R18_Imp3V3_LayerConsensus": 229, "R18_Imp3V3_LocalQueryRank": 230,
        "R18_Imp3V3_TightQuality": 231, "R18_Imp3V3_DNPairMargin": 232,
    }
    rows.sort(key=lambda r: (ds_order.get(r["Dataset"], 99), m_order.get(r["Model"], 99), r["Model"]))

    csv_path = final_root / ("final_4dataset_summary.csv" if args.split == "test" else "final_4dataset_val_summary.csv")
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

        print(f"\n================ final_model 四数据集完整评测总表 ({len(rows)} records, split={args.split}) ================\n")
        print("| Dataset | Model | Params(M) | GFLOPs | P | R | F1 | mAP50 | mAP75 | mAP50:95 | FP16_b16(ms/FPS) | FP32_b1(ms/FPS) |")
        print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in rows:
            print(f"| {r['Dataset']} | {r['Model']} | {r['Params_M']} | {r['GFLOPs']} | {r['P']} | {r['R']} | {r['F1']} | {r['mAP50']} | {r['mAP75']} | {r['mAP50_95']} | {r['FP16_b16_ms']} / {r['FP16_b16_FPS']} | {r['FP32_b1_ms']} / {r['FP32_b1_FPS']} |")

        # 4-Dataset Macro Average
        by_model = {}
        for r in rows:
            by_model.setdefault(r["Model"], []).append(r)
        print("\n================ 四数据集宏平均榜单 (Macro Average) ================\n")
        print("| Model | Datasets | Params(M) | GFLOPs | Avg F1 | Avg mAP50 | Avg mAP75 | Avg mAP50:95 |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m, mrows in sorted(by_model.items(), key=lambda kv: m_order.get(kv[0], 99)):
            n = len(mrows)
            print(
                f"| {m} | {n} | {mrows[0]['Params_M']} | {mrows[0]['GFLOPs']} "
                f"| {sum(x['F1'] for x in mrows)/n:.4f} | {sum(x['mAP50'] for x in mrows)/n:.4f} "
                f"| {sum(x['mAP75'] for x in mrows)/n:.4f} | {sum(x['mAP50_95'] for x in mrows)/n:.4f} |"
            )
        print(f"\n[SAVED] {csv_path}")


if __name__ == "__main__":
    main()
