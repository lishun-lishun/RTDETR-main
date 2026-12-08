#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Final Paper Suite Trainer (`final_model/<Dataset>/<Model>/`):
  - 4 Datasets: DUT-Anti-UAV, Det-Fly, TIB-Net, NPS-Drones (auto-uses `/dev/shm/NPS-Drones-720P` if mounted!)
  - 4 Core Ablation Models:
      1. `Imp1_Backbone_HRNetStarFast` : Improvement 1 Only (HRNetStarFast + Native Neck + GIoU)
      2. `Imp2_Neck_HiLoHaar`          : Improvement 2 Only (R18 Backbone + HiLoLinearAIFI/HaarPAN + GIoU)
      3. `Imp3_Loss_InnerNWD`          : Improvement 3 Only (R18 Backbone/Neck + Scale-Aware Inner-GIoU+NWD)
      4. `Final_Ours_Full`             : Imp1 + Imp2 + Imp3 Full Proposed Model (= Exp31_Exp28_InnerNWD)
  - Optional Extra Keys: `Baseline_R18`, `Baseline_HRNet`, `Imp12_Backbone_Neck`
  - Built-in speed & reliability fixes:
      * REPO_ROOT-anchored `final_model/<Dataset>/<Model>` absolute output path
      * `--resume` automatic checkpoint resume from `weights/last.pt`
      * Strictly aligned by default with `E0_seed0` (`mosaic=1.0, close_mosaic=15, warmup_epochs=3.0, workers=8, deterministic=True, plots=True`)
"""

import sys
if sys.version_info < (3, 8):
    sys.exit(
        f"[ERROR] train_final_suite.py requires Python 3.8+ (detected: {sys.version}).\n"
        f"Please activate your Conda environment first:\n"
        f"    conda activate ultralytics_rtdetr\n"
    )

import argparse
import json
import os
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


def resolve_dataset_yaml(dataset: str, save_root: str = "final_model") -> Path:
    """Auto-generates/returns a clean YAML under `<save_root>/_yamls/` for each dataset."""
    root_path = Path(save_root)
    base_dir = root_path if root_path.is_absolute() else (REPO_ROOT / root_path)
    yaml_dir = base_dir / "_yamls"
    yaml_dir.mkdir(parents=True, exist_ok=True)
    out_yaml = yaml_dir / f"{dataset}.yaml"

    # Candidate dataset root directories (prioritizing RAM disk / 1080P accelerated copies)
    candidates = {
        "DUT-Anti-UAV": [
            Path("/home/aigc/disk1/LiShun/muchuan/DUT-Anti-UAV"),
            Path("/home/aigc/disk1/LiShun/muchuan/DUT-Anti-UAV/DUT-Anti-UAV"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/DUT-Anti-UAV"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/DUT-Anti-UAV/DUT-Anti-UAV"),
        ],
        "Det-Fly": [
            Path("/home/aigc/disk1/LiShun/muchuan/Det-Fly/Det-Fly-1080P"),
            Path("/home/aigc/disk1/LiShun/muchuan/Det-Fly/Det-Fly_yolo_std"),
            Path("/home/aigc/disk1/LiShun/muchuan/Det-Fly/Det-Fly"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/Det-Fly/Det-Fly-1080P"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/Det-Fly/Det-Fly_yolo_std"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/Det-Fly/Det-Fly"),
        ],
        "TIB-Net": [
            Path("/home/aigc/disk1/LiShun/muchuan/TIB-Net"),
            Path("/home/aigc/disk1/LiShun/muchuan/TIB-Net_yolo_std"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/TIB-Net"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/TIB-Net_yolo_std"),
        ],
        "NPS-Drones": [
            Path("/dev/shm/NPS-Drones-720P"),
            Path("/home/aigc/disk1/LiShun/muchuan/NPS-Drones/NPS-Drones-1080P"),
            Path("/home/aigc/disk1/LiShun/muchuan/NPS-Drones/NPS-Drones_yolo_std"),
            Path("/home/aigc/disk1/LiShun/muchuan/NPS-Drones/NPS-Drones"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/NPS-Drones/NPS-Drones-1080P"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/NPS-Drones/NPS-Drones_yolo_std"),
            Path("/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/NPS-Drones/NPS-Drones"),
        ],
    }

    root = next((p for p in candidates[dataset] if (p / "images" / "train").is_dir()), None)
    if root is None:
        fallback_yaml = REPO_ROOT / "dataset" / f"{dataset}.yaml"
        if fallback_yaml.is_file():
            return fallback_yaml
        raise FileNotFoundError(
            f"Could not locate dataset '{dataset}'. Checked: {[str(p) for p in candidates[dataset]]} "
            f"and `{fallback_yaml}`. Pass `--data <path/to/dataset.yaml>` if stored elsewhere."
        )

    val_rel = (
        "images/val"
        if (root / "images" / "val").is_dir()
        else ("images/valid" if (root / "images" / "valid").is_dir() else "images/test")
    )
    test_rel = "images/test" if (root / "images" / "test").is_dir() else val_rel
    cls_name = "drone" if dataset == "DUT-Anti-UAV" else "UAV"
    out_yaml.write_text(
        f"path: {root}\n"
        f"train: images/train\n"
        f"val: {val_rel}\n"
        f"test: {test_rel}\n"
        f"names:\n"
        f"  0: {cls_name}\n",
        encoding="utf-8",
    )
    return out_yaml


# model_name -> (yaml_path, use_inner_nwd_loss)
NECK_CFG_DIR = REPO_ROOT / "rtdetr_neck_innovations" / "configs"
NECK_V2_CFG_DIR = REPO_ROOT / "rtdetr_neck_v2" / "configs"
NECK_V3_CFG_DIR = REPO_ROOT / "rtdetr_neck_v3" / "configs"
NECK_V4_CFG_DIR = REPO_ROOT / "rtdetr_neck_v4" / "configs"
NECK_V5_CFG_DIR = REPO_ROOT / "rtdetr_neck_v5" / "configs"
NECK_V6_CFG_DIR = REPO_ROOT / "rtdetr_neck_v6" / "configs"
NECK_V7_CFG_DIR = REPO_ROOT / "rtdetr_neck_v7" / "configs"
NECK_V8_CFG_DIR = REPO_ROOT / "rtdetr_neck_v8" / "configs"
NECK_V9_CFG_DIR = REPO_ROOT / "rtdetr_neck_v9" / "configs"
NECK_V10_CFG_DIR = REPO_ROOT / "rtdetr_neck_v10" / "configs"
NECK_V11_CFG_DIR = REPO_ROOT / "rtdetr_neck_v11" / "configs"
NECK_V12_CFG_DIR = REPO_ROOT / "rtdetr_neck_v12" / "configs"
NECK_V13_CFG_DIR = REPO_ROOT / "rtdetr_neck_v13" / "configs"
NECK_V14_CFG_DIR = REPO_ROOT / "rtdetr_neck_v14" / "configs"
NECK_V15_CFG_DIR = REPO_ROOT / "rtdetr_neck_v15" / "configs"
NECK_V16_CFG_DIR = REPO_ROOT / "rtdetr_neck_v16" / "configs"
NECK_V17_CFG_DIR = REPO_ROOT / "rtdetr_neck_v17" / "configs"
NECK_REBUILD_CFG_DIR = REPO_ROOT / "RTDETR_Neck_Rebuild" / "configs"
IMP3_CFG_DIR = REPO_ROOT / "rtdetr_imp3_innovations" / "configs"
IMP3_V2_CFG_DIR = REPO_ROOT / "rtdetr_imp3_v2" / "configs"
IMP3_V3_CFG_DIR = REPO_ROOT / "rtdetr_imp3_v3" / "configs"
MODEL_SPECS = {
    "Imp1_Backbone_HRNetStarFast": (SUITE_DIR / "configs" / "final_imp1_backbone_hrnetstarfast.yaml", False),
    "Imp2_Neck_HiLoHaar": (SUITE_DIR / "configs" / "final_imp2_neck_hilohaar.yaml", False),
    "Imp3_Loss_InnerNWD": (REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", True),
    "Final_Ours_Full": (SUITE_DIR / "configs" / "final_ours_full.yaml", True),
    # Optional baselines / progressive ablation
    "Baseline_R18": (REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", False),
    "Baseline_HRNet": (REPO_ROOT / "ultralytics/cfg/models/rt-detr/exp1_base_hrnet_w18.yaml", False),
    "Imp12_Backbone_Neck": (SUITE_DIR / "configs" / "final_ours_full.yaml", False),
    # Upgraded V2 Core Ablation Models (P3 Bi-Directional Decoupled Dual-Band CDC Neck + Coupled InnerGIoU-NWD O2M)
    "Imp2_Neck_P3DecoupledCDC": (SUITE_DIR / "configs" / "final_v2_imp2_neck_r18.yaml", False),
    "Imp3_MatcherLoss_CoupledO2M": (REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", False),
    "Final_Ours_Full_V2": (SUITE_DIR / "configs" / "final_v2_ours_full.yaml", False),
    # 5 New Candidate Necks on RT-DETR-R18 (Stage 1 Screening)
    "R18_NeckA_LCDRepPConv": (NECK_CFG_DIR / "r18_neck_a_lcd_reppconv.yaml", False),
    "R18_NeckB_StarRepCCFM": (NECK_CFG_DIR / "r18_neck_b_star_rep.yaml", False),
    "R18_NeckC_SubPixelDyGate": (NECK_CFG_DIR / "r18_neck_c_dysample_gate.yaml", False),
    "R18_NeckD_DyTStripAIFI": (NECK_CFG_DIR / "r18_neck_d_dyt_strip_aifi.yaml", False),
    "R18_NeckE_MaxConvDownRep": (NECK_CFG_DIR / "r18_neck_e_maxconv_down_rep.yaml", False),
    # 5 New Candidate Necks on Imp1_Backbone_HRNetStarFast (Stage 2 Synergy)
    "Imp1_NeckA_LCDRepPConv": (NECK_CFG_DIR / "imp1_neck_a_lcd_reppconv.yaml", False),
    "Imp1_NeckB_StarRepCCFM": (NECK_CFG_DIR / "imp1_neck_b_star_rep.yaml", False),
    "Imp1_NeckC_SubPixelDyGate": (NECK_CFG_DIR / "imp1_neck_c_dysample_gate.yaml", False),
    "Imp1_NeckD_DyTStripAIFI": (NECK_CFG_DIR / "imp1_neck_d_dyt_strip_aifi.yaml", False),
    "Imp1_NeckE_MaxConvDownRep": (NECK_CFG_DIR / "imp1_neck_e_maxconv_down_rep.yaml", False),
    # Neck v2: SlimNative Control + NeckF-NeckJ on RT-DETR-R18
    "R18_SlimNative": (NECK_V2_CFG_DIR / "r18_slim_native.yaml", False),
    "R18_NeckF_SPCDAG": (NECK_V2_CFG_DIR / "r18_neck_f_spc.yaml", False),
    "R18_NeckG_COSIPyramid": (NECK_V2_CFG_DIR / "r18_neck_g_cosi.yaml", False),
    "R18_NeckH_PALPPyramid": (NECK_V2_CFG_DIR / "r18_neck_h_palp.yaml", False),
    "R18_NeckI_StarMatchedSNR": (NECK_V2_CFG_DIR / "r18_neck_i_smec.yaml", False),
    "R18_NeckJ_HFRepNeck": (NECK_V2_CFG_DIR / "r18_neck_j_hfrep.yaml", False),
    # Neck v2: SlimNative Control + NeckF-NeckJ on Imp1_Backbone_HRNetStarFast
    "Imp1_SlimNative": (NECK_V2_CFG_DIR / "imp1_slim_native.yaml", False),
    "Imp1_NeckF_SPCDAG": (NECK_V2_CFG_DIR / "imp1_neck_f_spc.yaml", False),
    "Imp1_NeckG_COSIPyramid": (NECK_V2_CFG_DIR / "imp1_neck_g_cosi.yaml", False),
    "Imp1_NeckH_PALPPyramid": (NECK_V2_CFG_DIR / "imp1_neck_h_palp.yaml", False),
    "Imp1_NeckI_StarMatchedSNR": (NECK_V2_CFG_DIR / "imp1_neck_i_smec.yaml", False),
    "Imp1_NeckJ_HFRepNeck": (NECK_V2_CFG_DIR / "imp1_neck_j_hfrep.yaml", False),
    # 4 Innovation 3 Candidates on RT-DETR-R18 (Zero / Near-Zero Deploy Overhead)
    "Imp3A_ScaleAdaptiveCDN": (REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", False),
    "Imp3B_SaliencyQuerySel": (IMP3_CFG_DIR / "r18_imp3b_saliency_querysel.yaml", False),
    "Imp3C_ScaleMatcherO2M": (REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", False),
    "Imp3D_ScaleMPDIoU": (REPO_ROOT / "ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml", False),
    # 4 Innovation 3 Candidates Combined with Imp1_Backbone_HRNetStarFast
    "Imp1_Imp3A_ScaleAdaptiveCDN": (SUITE_DIR / "configs" / "final_imp1_backbone_hrnetstarfast.yaml", False),
    "Imp1_Imp3B_SaliencyQuerySel": (IMP3_CFG_DIR / "imp1_imp3b_saliency_querysel.yaml", False),
    "Imp1_Imp3C_ScaleMatcherO2M": (SUITE_DIR / "configs" / "final_imp1_backbone_hrnetstarfast.yaml", False),
    "Imp1_Imp3D_ScaleMPDIoU": (SUITE_DIR / "configs" / "final_imp1_backbone_hrnetstarfast.yaml", False),
    # 5 Post-Encoder Backend Innovations (Imp3 v2) on Original RT-DETR-R18
    "R18_Head1_SubPixelFDR": (IMP3_V2_CFG_DIR / "r18_head1_subpixel_fdr.yaml", False),
    "R18_Head2_MRFDeform": (IMP3_V2_CFG_DIR / "r18_head2_mrf_deform.yaml", False),
    "R18_Head3_CAHMAL": (IMP3_V2_CFG_DIR / "r18_head3_ca_hmal.yaml", False),
    "R18_Head4_IMRDenseSup": (IMP3_V2_CFG_DIR / "r18_head4_imr_densesup.yaml", False),
    "R18_Head5_LDCQuerySel": (IMP3_V2_CFG_DIR / "r18_head5_ldc_querysel.yaml", False),
    # 5 Post-Encoder Backend Innovations (Imp3 v2) on Improved HRNetStarFast (Imp1)
    "Imp1_Head1_SubPixelFDR": (IMP3_V2_CFG_DIR / "imp1_head1_subpixel_fdr.yaml", False),
    "Imp1_Head2_MRFDeform": (IMP3_V2_CFG_DIR / "imp1_head2_mrf_deform.yaml", False),
    "Imp1_Head3_CAHMAL": (IMP3_V2_CFG_DIR / "imp1_head3_ca_hmal.yaml", False),
    "Imp1_Head4_IMRDenseSup": (IMP3_V2_CFG_DIR / "imp1_head4_imr_densesup.yaml", False),
    "Imp1_Head5_LDCQuerySel": (IMP3_V2_CFG_DIR / "imp1_head5_ldc_querysel.yaml", False),
    # Neck v3: Capacity-Preserving Baseline-Superset Necks (NeckK-NeckN) on R18 & Imp1
    "R18_NeckK_FreqAlignCCFM": (NECK_V3_CFG_DIR / "r18_neck_k_freqalign.yaml", False),
    "R18_NeckL_SPDPeakPAN": (NECK_V3_CFG_DIR / "r18_neck_l_spdpeak.yaml", False),
    "R18_NeckM_GlobalGDCCFM": (NECK_V3_CFG_DIR / "r18_neck_m_globalgd.yaml", False),
    "R18_NeckN_SNRCalibCCFM": (NECK_V3_CFG_DIR / "r18_neck_n_snrcalib.yaml", False),
    "Imp1_NeckK_FreqAlignCCFM": (NECK_V3_CFG_DIR / "imp1_neck_k_freqalign.yaml", False),
    "Imp1_NeckL_SPDPeakPAN": (NECK_V3_CFG_DIR / "imp1_neck_l_spdpeak.yaml", False),
    "Imp1_NeckM_GlobalGDCCFM": (NECK_V3_CFG_DIR / "imp1_neck_m_globalgd.yaml", False),
    "Imp1_NeckN_SNRCalibCCFM": (NECK_V3_CFG_DIR / "imp1_neck_n_snrcalib.yaml", False),
    # RepEdgePAN Neck on R18 & Imp1 (Hardware-Friendly 5-Branch Edge RepC3 + Anti-Alias Down + SemGateFuse)
    "R18_Neck_RepEdgePAN": (SUITE_DIR / "configs" / "r18_neck_repedge_pan.yaml", False),
    "Imp1_Neck_RepEdgePAN": (SUITE_DIR / "configs" / "imp1_neck_repedge_pan.yaml", False),
    # Same edge/anti-alias training prior, with no dynamic gate at inference.
    "R18_Neck_EdgePriorCCFM": (SUITE_DIR / "configs" / "r18_neck_edgeprior_ccfm.yaml", False),
    "Imp1_Neck_EdgePriorCCFM": (SUITE_DIR / "configs" / "imp1_neck_edgeprior_ccfm.yaml", False),
    "R18_Neck_EdgePriorCCFM96": (SUITE_DIR / "configs" / "r18_neck_edgeprior_ccfm96.yaml", False),
    "Imp1_Neck_EdgePriorCCFM96": (SUITE_DIR / "configs" / "imp1_neck_edgeprior_ccfm96.yaml", False),
    # Neck v4: Zero-Trunk-Intrusion, Single-Branch Deploy-Fusible Necks (NeckO-NeckR) on R18 & Imp1
    "R18_NeckO_HiResPeakAIFI": (NECK_V4_CFG_DIR / "r18_neck_o_hires_aifi.yaml", False),
    "R18_NeckP_DoGStarCCFM": (NECK_V4_CFG_DIR / "r18_neck_p_dog_star.yaml", False),
    "R18_NeckQ_SubPixelBiAlign": (NECK_V4_CFG_DIR / "r18_neck_q_subpixel_bialign.yaml", False),
    "R18_NeckR_CoordAxialGD": (NECK_V4_CFG_DIR / "r18_neck_r_coord_gd.yaml", False),
    "Imp1_NeckO_HiResPeakAIFI": (NECK_V4_CFG_DIR / "imp1_neck_o_hires_aifi.yaml", False),
    "Imp1_NeckP_DoGStarCCFM": (NECK_V4_CFG_DIR / "imp1_neck_p_dog_star.yaml", False),
    "Imp1_NeckQ_SubPixelBiAlign": (NECK_V4_CFG_DIR / "imp1_neck_q_subpixel_bialign.yaml", False),
    "Imp1_NeckR_CoordAxialGD": (NECK_V4_CFG_DIR / "imp1_neck_r_coord_gd.yaml", False),
    "R18_NeckS_ScaleBudget": (NECK_V5_CFG_DIR / "r18_neck_s_scale_budget.yaml", False),
    "Imp1_NeckS_ScaleBudget": (NECK_V5_CFG_DIR / "imp1_neck_s_scale_budget.yaml", False),
    "R18_NeckT_PackedSplit": (NECK_V5_CFG_DIR / "r18_neck_t_packed_split.yaml", False),
    "Imp1_NeckT_PackedSplit": (NECK_V5_CFG_DIR / "imp1_neck_t_packed_split.yaml", False),
    "R18_NeckU_SumDiff": (NECK_V5_CFG_DIR / "r18_neck_u_sum_diff.yaml", False),
    "Imp1_NeckU_SumDiff": (NECK_V5_CFG_DIR / "imp1_neck_u_sum_diff.yaml", False),
    "R18_NeckV_PhaseDown": (NECK_V5_CFG_DIR / "r18_neck_v_phase_down.yaml", False),
    "Imp1_NeckV_PhaseDown": (NECK_V5_CFG_DIR / "imp1_neck_v_phase_down.yaml", False),
    "R18_NeckW_PANGradient": (NECK_V6_CFG_DIR / "r18_neck_w_pan_gradient.yaml", False),
    "Imp1_NeckW_PANGradient": (NECK_V6_CFG_DIR / "imp1_neck_w_pan_gradient.yaml", False),
    "R18_NeckX_CentroidShift": (NECK_V6_CFG_DIR / "r18_neck_x_centroid_shift.yaml", False),
    "Imp1_NeckX_CentroidShift": (NECK_V6_CFG_DIR / "imp1_neck_x_centroid_shift.yaml", False),
    "R18_NeckY_CoarsePathDrop": (NECK_V6_CFG_DIR / "r18_neck_y_coarse_path_drop.yaml", False),
    "Imp1_NeckY_CoarsePathDrop": (NECK_V6_CFG_DIR / "imp1_neck_y_coarse_path_drop.yaml", False),
    "R18_NeckZ_DirectP5": (NECK_V6_CFG_DIR / "r18_neck_z_direct_p5.yaml", False),
    "Imp1_NeckZ_DirectP5": (NECK_V6_CFG_DIR / "imp1_neck_z_direct_p5.yaml", False),
    # Neck v7: Parameter-Neutral & Speed-Neutral Paired-Init Necks (NeckN1-NeckN4) on R18 & Imp1
    "R18_NeckN1_HaarFoldPAN": (NECK_V7_CFG_DIR / "r18_neck_n1_haar_fold.yaml", False),
    "R18_NeckN2_CDCRepCCFM": (NECK_V7_CFG_DIR / "r18_neck_n2_cdc_rep.yaml", False),
    "R18_NeckN3_QualityAuxCCFM": (NECK_V7_CFG_DIR / "r18_neck_n3_quality_aux.yaml", False),
    "R18_NeckN4_SlimP5SubPixelP3": (NECK_V7_CFG_DIR / "r18_neck_n4_slimp5_subpixel.yaml", False),
    "Imp1_NeckN1_HaarFoldPAN": (NECK_V7_CFG_DIR / "imp1_neck_n1_haar_fold.yaml", False),
    "Imp1_NeckN2_CDCRepCCFM": (NECK_V7_CFG_DIR / "imp1_neck_n2_cdc_rep.yaml", False),
    "Imp1_NeckN3_QualityAuxCCFM": (NECK_V7_CFG_DIR / "imp1_neck_n3_quality_aux.yaml", False),
    "Imp1_NeckN4_SlimP5SubPixelP3": (NECK_V7_CFG_DIR / "imp1_neck_n4_slimp5_subpixel.yaml", False),
    "R18_NeckN5_P3PackedSplit": (NECK_V8_CFG_DIR / "r18_neck_n5_p3_packed_split.yaml", False),
    "R18_NeckN6_CoarseScale": (NECK_V8_CFG_DIR / "r18_neck_n6_coarse_scale.yaml", False),
    "R18_NeckN7_ShuffleDown": (NECK_V8_CFG_DIR / "r18_neck_n7_shuffle_down.yaml", False),
    "R18_NeckN8_LocalAIFI": (NECK_V8_CFG_DIR / "r18_neck_n8_local_aifi.yaml", False),
    "Imp1_NeckN5_P3PackedSplit": (NECK_V8_CFG_DIR / "imp1_neck_n5_p3_packed_split.yaml", False),
    "Imp1_NeckN6_CoarseScale": (NECK_V8_CFG_DIR / "imp1_neck_n6_coarse_scale.yaml", False),
    "Imp1_NeckN7_ShuffleDown": (NECK_V8_CFG_DIR / "imp1_neck_n7_shuffle_down.yaml", False),
    "Imp1_NeckN8_LocalAIFI": (NECK_V8_CFG_DIR / "imp1_neck_n8_local_aifi.yaml", False),
    # Neck v9: Proven-Winner Synergies (Bi-directional P3 Decoupling + Dual-Band CDC / CentroidShift)
    "R18_NeckN9_P3DualCDC": (NECK_V9_CFG_DIR / "r18_neck_n9_p3_dual_cdc.yaml", False),
    "R18_NeckN10_DecoupledP3": (NECK_V9_CFG_DIR / "r18_neck_n10_decoupled_p3.yaml", False),
    "R18_NeckN11_DecoupledCentroid": (NECK_V9_CFG_DIR / "r18_neck_n11_decoupled_centroid.yaml", False),
    "R18_NeckN12_DecoupledDualCDC": (NECK_V9_CFG_DIR / "r18_neck_n12_decoupled_dual_cdc.yaml", False),
    "Imp1_NeckN9_P3DualCDC": (NECK_V9_CFG_DIR / "imp1_neck_n9_p3_dual_cdc.yaml", False),
    "Imp1_NeckN10_DecoupledP3": (NECK_V9_CFG_DIR / "imp1_neck_n10_decoupled_p3.yaml", False),
    "Imp1_NeckN11_DecoupledCentroid": (NECK_V9_CFG_DIR / "imp1_neck_n11_decoupled_centroid.yaml", False),
    "Imp1_NeckN12_DecoupledDualCDC": (NECK_V9_CFG_DIR / "imp1_neck_n12_decoupled_dual_cdc.yaml", False),
    # Native AIFI on both parents. The CDC-only and fixed-gradient variants are paired controls.
    "R18_NeckN13_TopDownCDCPathDrop": (NECK_V10_CFG_DIR / "r18_neck_n13_top_down_cdc_path_drop.yaml", False),
    "Imp1_NeckN13_TopDownCDCPathDrop": (NECK_V10_CFG_DIR / "imp1_neck_n13_top_down_cdc_path_drop.yaml", False),
    "R18_NeckN14_GroupCoarseDrop": (NECK_V10_CFG_DIR / "r18_neck_n14_group_coarse_drop.yaml", False),
    "Imp1_NeckN14_GroupCoarseDrop": (NECK_V10_CFG_DIR / "imp1_neck_n14_group_coarse_drop.yaml", False),
    "R18_NeckN15_ConditionalPANGradient": (NECK_V10_CFG_DIR / "r18_neck_n15_conditional_pan_gradient.yaml", False),
    "Imp1_NeckN15_ConditionalPANGradient": (NECK_V10_CFG_DIR / "imp1_neck_n15_conditional_pan_gradient.yaml", False),
    "R18_NeckN16_LowPassCoarseDrop": (NECK_V10_CFG_DIR / "r18_neck_n16_low_pass_coarse_drop.yaml", False),
    "Imp1_NeckN16_LowPassCoarseDrop": (NECK_V10_CFG_DIR / "imp1_neck_n16_low_pass_coarse_drop.yaml", False),
    "R18_NeckN13_TopDownCDCOnly": (NECK_V10_CFG_DIR / "r18_neck_n13_top_down_cdc_only.yaml", False),
    "Imp1_NeckN13_TopDownCDCOnly": (NECK_V10_CFG_DIR / "imp1_neck_n13_top_down_cdc_only.yaml", False),
    "R18_NeckN15_FixedPANGradient": (NECK_V10_CFG_DIR / "r18_neck_n15_fixed_pan_gradient.yaml", False),
    "Imp1_NeckN15_FixedPANGradient": (NECK_V10_CFG_DIR / "imp1_neck_n15_fixed_pan_gradient.yaml", False),
    "R18_NeckN17_CSCR": (NECK_V11_CFG_DIR / "r18_neck_n17_cscr.yaml", False),
    "Imp1_NeckN17_CSCR": (NECK_V11_CFG_DIR / "imp1_neck_n17_cscr.yaml", False),
    "R18_NeckN17_SymmetricTie": (NECK_V11_CFG_DIR / "r18_neck_n17_symmetric_tie.yaml", False),
    "Imp1_NeckN17_SymmetricTie": (NECK_V11_CFG_DIR / "imp1_neck_n17_symmetric_tie.yaml", False),
    "R18_NeckN18_TriHub": (NECK_V11_CFG_DIR / "r18_neck_n18_tri_hub.yaml", False),
    "Imp1_NeckN18_TriHub": (NECK_V11_CFG_DIR / "imp1_neck_n18_tri_hub.yaml", False),
    "R18_NeckN19_ParallelPyramid": (NECK_V11_CFG_DIR / "r18_neck_n19_parallel_pyramid.yaml", False),
    "Imp1_NeckN19_ParallelPyramid": (NECK_V11_CFG_DIR / "imp1_neck_n19_parallel_pyramid.yaml", False),
    "R18_NeckN20_FineFirst": (NECK_V11_CFG_DIR / "r18_neck_n20_fine_first.yaml", False),
    "Imp1_NeckN20_FineFirst": (NECK_V11_CFG_DIR / "imp1_neck_n20_fine_first.yaml", False),
    "R18_NeckN21_BoundedFusion": (NECK_V12_CFG_DIR / "r18_neck_n21_bounded_fusion.yaml", False),
    "Imp1_NeckN21_BoundedFusion": (NECK_V12_CFG_DIR / "imp1_neck_n21_bounded_fusion.yaml", False),
    "R18_NeckN22_NullSpaceDown": (NECK_V12_CFG_DIR / "r18_neck_n22_null_space_down.yaml", False),
    "Imp1_NeckN22_NullSpaceDown": (NECK_V12_CFG_DIR / "imp1_neck_n22_null_space_down.yaml", False),
    "R18_NeckN23_MomentUpsample": (NECK_V12_CFG_DIR / "r18_neck_n23_moment_upsample.yaml", False),
    "Imp1_NeckN23_MomentUpsample": (NECK_V12_CFG_DIR / "imp1_neck_n23_moment_upsample.yaml", False),
    "R18_NeckN25_PartialSpatial": (NECK_V13_CFG_DIR / "r18_neck_n25_partial_spatial.yaml", False),
    "R18_NeckN26_LatentPAN": (NECK_V13_CFG_DIR / "r18_neck_n26_latent_pan.yaml", False),
    "R18_NeckN27_AxialMoment": (NECK_V13_CFG_DIR / "r18_neck_n27_axial_moment.yaml", False),
    "R18_NeckN28_LateralBypass": (NECK_V13_CFG_DIR / "r18_neck_n28_lateral_bypass.yaml", False),
    "R18_NeckN29_AllScaleCDCPathDrop": (NECK_V14_CFG_DIR / "r18_neck_n29_all_scale_cdc_drop.yaml", False),
    "R18_NeckN30_MexicanHatRepCCFM": (NECK_V14_CFG_DIR / "r18_neck_n30_mexican_hat_rep.yaml", False),
    "R18_NeckN31_PreUpScaleNormCCFM": (NECK_V14_CFG_DIR / "r18_neck_n31_preup_scalenorm.yaml", False),
    "R18_NeckN32_LocalContrastRepCCFM": (NECK_V14_CFG_DIR / "r18_neck_n32_local_contrast_rep.yaml", False),
    "R18_NeckN33_AnisoBoxClampCCFM": (NECK_V14_CFG_DIR / "r18_neck_n33_aniso_box_clamp.yaml", False),
    "R18_NeckN34_LatentCDCBypassPAN": (NECK_V14_CFG_DIR / "r18_neck_n34_latent_cdc_bypass.yaml", False),
    "R18_NeckN35_ConditionalCDC_PAN": (NECK_V14_CFG_DIR / "r18_neck_n35_conditional_cdc_pan.yaml", False),
    "R18_NeckN36_ScaleTempRepCCFM": (NECK_V14_CFG_DIR / "r18_neck_n36_scale_temp_rep.yaml", False),
    "R18_NeckN37_BypassDrop": (NECK_V15_CFG_DIR / "r18_neck_n37_bypass_drop.yaml", False),
    "R18_NeckN38_TileDrop": (NECK_V15_CFG_DIR / "r18_neck_n38_tile_drop.yaml", False),
    "R18_NeckN39_SplitNorm": (NECK_V15_CFG_DIR / "r18_neck_n39_split_norm.yaml", False),
    "R18_NeckN40_DCTransfer": (NECK_V15_CFG_DIR / "r18_neck_n40_dc_transfer.yaml", False),
    "R18_NeckN41_LateralPAN": (NECK_V15_CFG_DIR / "r18_neck_n41_lateral_pan.yaml", False),
    "R18_NeckN42_EarlyP4": (NECK_V15_CFG_DIR / "r18_neck_n42_early_p4.yaml", False),
    "R18_NeckN43_SwishBetaTopDownCDC": (NECK_V16_CFG_DIR / "r18_neck_n43_swish_beta_topdown_cdc.yaml", False),
    "R18_NeckN44_CondPAN_SwishBetaCDC": (NECK_V16_CFG_DIR / "r18_neck_n44_cond_pan_swish_beta_cdc.yaml", False),
    "R18_NeckN45_CleanLatentCDCBypass": (NECK_V16_CFG_DIR / "r18_neck_n45_clean_latent_cdc_bypass.yaml", False),
    "R18_NeckN46_PreUpCDCBypass": (NECK_V16_CFG_DIR / "r18_neck_n46_preup_cdc_bypass.yaml", False),
    "R18_NeckN47_ZeroIdCDCRepCCFM": (NECK_V16_CFG_DIR / "r18_neck_n47_zeroid_cdc_rep.yaml", False),
    "R18_NeckN48_PeakEnergyRepPAN": (NECK_V16_CFG_DIR / "r18_neck_n48_peak_energy_rep_pan.yaml", False),
    "R18_NeckN49_ActAlignedTopDownCDC": (NECK_V16_CFG_DIR / "r18_neck_n49_act_aligned_topdown_cdc.yaml", False),
    "R18_NeckN50_DualScaleDropCDC": (NECK_V16_CFG_DIR / "r18_neck_n50_dual_scale_drop_cdc.yaml", False),
    "R18_NeckN51_NativePreserving": (NECK_V17_CFG_DIR / "r18_neck_n51_native_preserving.yaml", False),
    "R18_NeckN51_EqualParams": (NECK_V17_CFG_DIR / "r18_neck_n51_equal_params.yaml", False),
    "R18_NeckN55_LatentContext": (NECK_V17_CFG_DIR / "r18_neck_n55_latent_context.yaml", False),
    "HRNet_NeckN51_NativePreserving": (NECK_V17_CFG_DIR / "hrnet_neck_n51_native_preserving.yaml", False),
    "HRNet_NeckN55_LatentContext": (NECK_V17_CFG_DIR / "hrnet_neck_n55_latent_context.yaml", False),
    "Exp31_NeckN51": (NECK_REBUILD_CFG_DIR / "exp31_n51.yaml", False),
    "Exp32_NeckN51": (NECK_REBUILD_CFG_DIR / "exp32_n51.yaml", False),
    "Exp32_Band_N51": (NECK_REBUILD_CFG_DIR / "exp32_band_n51.yaml", False),
    "Exp32_NativeResidual": (NECK_REBUILD_CFG_DIR / "exp32_native_residual.yaml", False),
    "Exp32_Band_NativeResidual": (NECK_REBUILD_CFG_DIR / "exp32_band_native_residual.yaml", False),
    "Exp32_CCFM": (REPO_ROOT / "RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml", False),
    "Exp32_N55": (NECK_REBUILD_CFG_DIR / "exp32_n55.yaml", False),
    "Exp32_N58_Control": (NECK_REBUILD_CFG_DIR / "exp32_n58_control.yaml", False),
    "Exp32_N58": (NECK_REBUILD_CFG_DIR / "exp32_n58.yaml", False),
    "Exp32_Band_CCFM": (NECK_REBUILD_CFG_DIR / "exp32_band_ccfm.yaml", False),
    "Exp32_Band_N55": (NECK_REBUILD_CFG_DIR / "exp32_band_n55.yaml", False),
    "Exp32_Band_N58_Control": (NECK_REBUILD_CFG_DIR / "exp32_band_n58_control.yaml", False),
    "Exp32_Band_N58": (NECK_REBUILD_CFG_DIR / "exp32_band_n58.yaml", False),
    "R18_Imp3V3_AxisOverlap": (IMP3_V3_CFG_DIR / "r18_axis_overlap.yaml", False),
    "R18_Imp3V3_EdgeTolerance": (IMP3_V3_CFG_DIR / "r18_edge_tolerance.yaml", False),
    "R18_Imp3V3_AreaAspect": (IMP3_V3_CFG_DIR / "r18_area_aspect.yaml", False),
    "R18_Imp3V3_AmbiguityCost": (IMP3_V3_CFG_DIR / "r18_ambiguity_cost.yaml", False),
    "R18_Imp3V3_LayerConsensus": (IMP3_V3_CFG_DIR / "r18_layer_consensus.yaml", False),
    "R18_Imp3V3_LocalQueryRank": (IMP3_V3_CFG_DIR / "r18_local_query_rank.yaml", False),
    "R18_Imp3V3_TightQuality": (IMP3_V3_CFG_DIR / "r18_tight_quality.yaml", False),
    "R18_Imp3V3_DNPairMargin": (IMP3_V3_CFG_DIR / "r18_dn_pair_margin.yaml", False),
}

IMP3_PATCH_MODES = {
    "Imp3A_ScaleAdaptiveCDN": "imp3a_cdn",
    "Imp3C_ScaleMatcherO2M": "imp3c_matcher_o2m",
    "Imp3D_ScaleMPDIoU": "imp3d_mpdiou_vfl",
    "Imp1_Imp3A_ScaleAdaptiveCDN": "imp3a_cdn",
    "Imp1_Imp3C_ScaleMatcherO2M": "imp3c_matcher_o2m",
    "Imp1_Imp3D_ScaleMPDIoU": "imp3d_mpdiou_vfl",
    "Imp3_MatcherLoss_CoupledO2M": "coupled_imp3",
    "Final_Ours_Full_V2": "coupled_imp3",
}

LEGACY_HRNET_MODELS = {
    "Baseline_HRNet", "Exp31_NeckN51", "Exp32_NeckN51",
    "Exp32_Band_N51", "Exp32_NativeResidual", "Exp32_Band_NativeResidual",
    "Exp32_CCFM", "Exp32_N55", "Exp32_N58_Control", "Exp32_N58",
    "Exp32_Band_CCFM", "Exp32_Band_N55", "Exp32_Band_N58_Control", "Exp32_Band_N58",
    "HRNet_NeckN51_NativePreserving", "HRNet_NeckN55_LatentContext",
}


def main():
    parser = argparse.ArgumentParser(description="Final Paper Suite Trainer -> final_model/<Dataset>/<Model>")
    parser.add_argument("--dataset", type=str, required=True, choices=["DUT-Anti-UAV", "Det-Fly", "TIB-Net", "NPS-Drones"])
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--data", type=str, default="", help="Optional custom data YAML override")
    parser.add_argument("--save-root", type=str, default="final_model", help="Output root directory (e.g. Final_zuhe_data)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--micro-batch", type=int, default=None, help="Compatibility parameter for batch size")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--lr0", type=float, default=1e-4)
    parser.add_argument("--lrf", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--recipe", choices=("base_r18", "exp31_legacy"),
                        help="Defaults to exp31_legacy for the HRNet reruns and base_r18 otherwise")
    parser.add_argument("--warmup-epochs", type=float)
    parser.add_argument("--mosaic", type=float)
    parser.add_argument("--close-mosaic", type=int)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--deterministic", dest="deterministic", action="store_true", default=None)
    parser.add_argument("--no-deterministic", dest="deterministic", action="store_false")
    parser.add_argument("--resume", action="store_true", help="Resume from weights/last.pt if present")
    parser.add_argument("--execute", action="store_true", help="Launch actual training (otherwise dry-run)")
    args = parser.parse_args()

    actual_batch = int(args.micro_batch) if args.micro_batch is not None else int(args.batch)
    recipe = args.recipe or ("exp31_legacy" if args.model in LEGACY_HRNET_MODELS else "base_r18")
    legacy = recipe == "exp31_legacy"
    deterministic = args.deterministic if args.deterministic is not None else not legacy

    model_yaml, use_inner_nwd = MODEL_SPECS[args.model]
    if not model_yaml.is_file():
        raise FileNotFoundError(f"Missing model YAML: {model_yaml}")

    save_root = Path(args.save_root)
    root_dir = save_root if save_root.is_absolute() else (REPO_ROOT / save_root)
    data_yaml = Path(args.data) if args.data else resolve_dataset_yaml(args.dataset, save_root=str(save_root))
    project_dir = root_dir / args.dataset
    run_name = args.model
    if args.seed != 0 and (
        model_yaml.parent in (NECK_V6_CFG_DIR, NECK_V8_CFG_DIR, NECK_V9_CFG_DIR, NECK_V10_CFG_DIR,
                              NECK_V11_CFG_DIR, NECK_V12_CFG_DIR, NECK_V13_CFG_DIR, NECK_V14_CFG_DIR,
                              NECK_V15_CFG_DIR, NECK_V16_CFG_DIR, NECK_V17_CFG_DIR, NECK_REBUILD_CFG_DIR, IMP3_V3_CFG_DIR)
        or args.save_root != "final_model"
    ):
        run_name = f"{args.model}_seed{args.seed}"
    out_dir = project_dir / run_name
    last_pt = out_dir / "weights" / "last.pt"

    # Preserve the R18 and historical Exp31/32 training recipes.
    train_kwargs = {
        "model": str(model_yaml),
        "data": str(data_yaml),
        "epochs": int(args.epochs),
        "patience": 0,
        "batch": int(actual_batch),
        "imgsz": int(args.imgsz),
        "device": str(args.device),
        "workers": int(args.workers),
        "optimizer": "AdamW",
        "lr0": float(args.lr0),
        "lrf": float(args.lrf),
        "momentum": 0.9,
        "weight_decay": float(args.weight_decay),
        "warmup_epochs": args.warmup_epochs if args.warmup_epochs is not None else (5.0 if legacy else 3.0),
        "cos_lr": True,
        "amp": True,
        "mosaic": args.mosaic if args.mosaic is not None else (0.0 if legacy else 1.0),
        "close_mosaic": args.close_mosaic if args.close_mosaic is not None else (0 if legacy else 15),
        "mixup": 0.0,
        "copy_paste": 0.0,
        "seed": int(args.seed),
        "deterministic": deterministic,
        "plots": True,
        "project": str(project_dir),
        "name": run_name,
        "exist_ok": True,
        "pretrained": False,
    }

    imp3_mode = IMP3_PATCH_MODES.get(args.model, "")
    print("=" * 88, flush=True)
    print(f"[Final Paper Suite] Dataset={args.dataset} | Model={args.model} | InnerNWD={use_inner_nwd} | Imp3Mode={imp3_mode or 'none'}", flush=True)
    print(f"[Output Dir]        {out_dir}", flush=True)
    print(f"[Data YAML]         {data_yaml}", flush=True)
    print(f"[Recipe]            {recipe}", flush=True)
    print(json.dumps(train_kwargs, indent=2, ensure_ascii=False), flush=True)
    print("=" * 88, flush=True)

    if not args.execute:
        print("[DRY-RUN] Add `--execute` to start training.", flush=True)
        return

    os.environ["PYTHONHASHSEED"] = str(args.seed)
    dev_str = str(args.device).strip().lower()
    if dev_str and dev_str not in ("cpu", "mps", "mps:0") and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device).strip()
    import torch
    if not legacy and not deterministic:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if use_inner_nwd:
        from ultralytics.nn.modules.exp28_plus import patch_rtdetr_inner_nwd_loss
        patch_rtdetr_inner_nwd_loss(ratio=1.25, nwd_c=0.05, nwd_max_weight=0.25)

    if imp3_mode == "imp3a_cdn":
        from rtdetr_imp3_innovations.rtdetr_imp3_patches import patch_rtdetr_imp3a_scale_adaptive_cdn
        patch_rtdetr_imp3a_scale_adaptive_cdn(ref_area=0.01, min_factor=0.25, max_factor=1.0, gamma=0.25)
    elif imp3_mode == "imp3c_matcher_o2m":
        from rtdetr_imp3_innovations.rtdetr_imp3_patches import patch_rtdetr_imp3c_scale_matcher_o2m
        patch_rtdetr_imp3c_scale_matcher_o2m(small_area_thresh=0.01, center_cost_weight=1.0, top_k=2, loss_weight=0.25)
    elif imp3_mode == "imp3d_mpdiou_vfl":
        from rtdetr_imp3_innovations.rtdetr_imp3_patches import patch_rtdetr_imp3d_scale_mpdiou
        patch_rtdetr_imp3d_scale_mpdiou(boost_alpha=0.5, ref_area=0.01)
    elif imp3_mode == "coupled_imp3":
        from RTDETR_Final_Paper_Suite.coupled_imp3 import patch_rtdetr_coupled_imp3
        patch_rtdetr_coupled_imp3()

    from ultralytics import RTDETR

    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(train_kwargs, dataset=args.dataset, model_key=args.model, use_inner_nwd=use_inner_nwd,
                imp3_mode=imp3_mode, recipe=recipe)
    (out_dir / "training_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.resume and last_pt.is_file():
        print(f"[RESUME] Resuming training from {last_pt}", flush=True)
        model = RTDETR(str(last_pt))
        model.train(resume=str(last_pt))
    else:
        model = RTDETR(str(model_yaml))
        if args.model in ("R18_NeckZ_DirectP5", "Imp1_NeckZ_DirectP5"):
            from rtdetr_neck_v6.paired_init import DirectP5Trainer
            model.train(trainer=DirectP5Trainer, **train_kwargs)
        elif model_yaml.parent == NECK_REBUILD_CFG_DIR:
            from RTDETR_Neck_Rebuild.trainer import RebuildTrainer
            model.train(trainer=RebuildTrainer, **train_kwargs)
        elif model_yaml.parent in (NECK_V11_CFG_DIR, NECK_V13_CFG_DIR, NECK_V14_CFG_DIR, NECK_V16_CFG_DIR,
                                  NECK_V17_CFG_DIR) and "paired_head" in model.model.yaml:
            from rtdetr_neck_v11.paired_init import PyramidTrainer
            model.train(trainer=PyramidTrainer, **train_kwargs)
        else:
            model.train(**train_kwargs)


if __name__ == "__main__":
    main()
