# 工程实现、仓库集成与单卡训练落地指南（IMPLEMENTATION_PLAN）

> **当前状态**：已完成 `rtdetr_neck_v2/` 独立模块包、12 份双主干 YAML 配置、[neck_v2.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/neck_v2.py) 桥接、[tasks.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/tasks.py) 注册、以及 [train_final_suite.py](file:///E:/code/RT-DETR/RTDETR-main/RTDETR_Final_Paper_Suite/train_final_suite.py) / [eval_final_suite_8gpu.py](file:///E:/code/RT-DETR/RTDETR-main/RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py) 模型接入，且不修改原有 [block.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/block.py)、[neck_arena.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/neck_arena.py) 与 [rtdetr_neck_innovations/](file:///E:/code/RT-DETR/RTDETR-main/rtdetr_neck_innovations/)。

---

## 一、已集成文件结构清单（对齐 `rtdetr_neck_innovations` 规范）

```text
E:\code\RT-DETR\RTDETR-main\
├── rtdetr_neck_v2\                          # [已创建] 核心算子库与12份配置（完全独立）
│   ├── __init__.py                          # 导出全部 18 个算子与辅助符号
│   ├── common.py                            # _fuse_conv_bn_*, ConvBNAct, CachedFlashAIFI(_pos_buf), RepAntiAliasDown, RepIdentityBlock/Stage
│   ├── neck_f_spc.py                        # SPCFuseP3, SPCFuseP4, SPCFuseP5
│   ├── neck_g_cosi.py                       # OrthogonalSubspaceFusion
│   ├── neck_h_palp.py                       # PolyphaseTransposeUpsample, LaplacianDetailPreservingP3, CoarseBandFuse
│   ├── neck_i_smec.py                       # HermiteStarCrossFusion, RationalL2Downsample, SoftSNREnergyCalibrator
│   ├── neck_j_hfrep.py                      # PartialSingleHeadAIFI(_pos_buf), AbsorbedScaleAdd, RepAsymPlainStage
│   ├── smoke_test_v2.py                     # 12 模型端到端校验（Shape/DeepCopy/Pickle/Backward/FP64 Deploy/Idempotency）
│   └── configs\                             # 12 份完整 YAML 配置
│       ├── r18_slim_native.yaml
│       ├── r18_neck_f_spc.yaml ... r18_neck_j_hfrep.yaml
│       ├── imp1_slim_native.yaml
│       └── imp1_neck_f_spc.yaml ... imp1_neck_j_hfrep.yaml
├── ultralytics\nn\modules\neck_v2.py        # [已创建] 桥接导出至 ultralytics.nn.modules
├── ultralytics\nn\modules\__init__.py       # [已追加] NECK_V2 导出段
├── ultralytics\nn\tasks.py                  # [已追加] parse_model 3 组 elif 派发分支
├── RTDETR_Final_Paper_Suite\train_final_suite.py     # [已追加] 注册 12 个 MODEL_SPECS Key
└── RTDETR_Final_Paper_Suite\eval_final_suite_8gpu.py # [已追加] 排序列表 m_order 接入
```

---

## 二、`tasks.py` 与 `train_final_suite.py` 已接入代码对照

### 2.1 [tasks.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/tasks.py) 注册接口

在顶部导入自定义模块后，于 `parse_model` 中 `# <<< [NECK_INNOVATIONS_END] <<<` 之后追加三类通道契约分支：

```python
from ultralytics.nn.modules.neck_v2 import (
    AbsorbedScaleAdd,
    CachedFlashAIFI,
    CoarseBandFuse,
    ConvBNAct,
    HermiteStarCrossFusion,
    LaplacianDetailPreservingP3,
    OrthogonalSubspaceFusion,
    PartialSingleHeadAIFI,
    PolyphaseTransposeUpsample,
    RationalL2Downsample,
    RepAntiAliasDown,
    RepAsymPlainStage,
    RepIdentityStage,
    SoftSNREnergyCalibrator,
    SPCFuseP3,
    SPCFuseP4,
    SPCFuseP5,
)

# Inside parse_model(...):
elif m in (
    ConvBNAct,
    RepAntiAliasDown,
    RepIdentityStage,
    RationalL2Downsample,
    SoftSNREnergyCalibrator,
    RepAsymPlainStage,
):
    c1 = ch[f]
    c2 = make_divisible(min(args[0], max_channels) * width, 8)
    args = [c1, c2, *args[1:]]
elif m in (CachedFlashAIFI, PartialSingleHeadAIFI, PolyphaseTransposeUpsample):
    c1 = ch[f]
    c2 = c1
    args = [c1, *args]
elif m in (
    SPCFuseP3,
    SPCFuseP4,
    SPCFuseP5,
    OrthogonalSubspaceFusion,
    LaplacianDetailPreservingP3,
    CoarseBandFuse,
    HermiteStarCrossFusion,
    AbsorbedScaleAdd,
):
    c1_list = [ch[x] for x in f]
    c2 = make_divisible(min(args[0], max_channels) * width, 8)
    args = [c1_list, c2, *args[1:]]
```

> **关于 `ModelEMA deepcopy`、`std_pickle` 与 `BaseModel.fuse()`**：`CachedFlashAIFI` 与 `PartialSingleHeadAIFI` 均改用 `register_buffer("_pos_buf", ..., persistent=False)` 替代普通字典缓存，从而无缝兼容 `ModelEMA` 深拷贝、设备切换与 `torch_save`；所有自定义层均实现幂等 `.switch_to_deploy()` 并在内部删除 `BatchNorm2d` 属性，调用 `model.fuse()` 后 Backbone 与 Neck 均实现 `0` 残留 `BatchNorm2d` 与 `Grads == 0`。

### 2.2 [train_final_suite.py](file:///E:/code/RT-DETR/RTDETR-main/RTDETR_Final_Paper_Suite/train_final_suite.py) 模型字典扩展

在 `MODEL_SPECS`（第 `119–150` 行）中追加（消融 Neck 阶段保持 `use_inner_nwd = False` 以保证损失函数严格一致；待选出主 Neck 后可再增设 `(..., True)` 组合键）：

```python
NECK_V2_CFG_DIR = REPO_ROOT / "rtdetr_neck_v2" / "configs"
MODEL_SPECS.update({
    # RT-DETR-R18 + Neck v2
    "R18_SlimNative": (NECK_V2_CFG_DIR / "r18_slim_native.yaml", False),
    "R18_NeckF_SPCDAG": (NECK_V2_CFG_DIR / "r18_neck_f_spc.yaml", False),
    "R18_NeckG_COSIPyramid": (NECK_V2_CFG_DIR / "r18_neck_g_cosi.yaml", False),
    "R18_NeckH_PALPPyramid": (NECK_V2_CFG_DIR / "r18_neck_h_palp.yaml", False),
    "R18_NeckI_StarMatchedSNR": (NECK_V2_CFG_DIR / "r18_neck_i_smec.yaml", False),
    "R18_NeckJ_HFRepNeck": (NECK_V2_CFG_DIR / "r18_neck_j_hfrep.yaml", False),
    # HRNetStarFast + Neck v2
    "Imp1_SlimNative": (NECK_V2_CFG_DIR / "imp1_slim_native.yaml", False),
    "Imp1_NeckF_SPCDAG": (NECK_V2_CFG_DIR / "imp1_neck_f_spc.yaml", False),
    "Imp1_NeckG_COSIPyramid": (NECK_V2_CFG_DIR / "imp1_neck_g_cosi.yaml", False),
    "Imp1_NeckH_PALPPyramid": (NECK_V2_CFG_DIR / "imp1_neck_h_palp.yaml", False),
    "Imp1_NeckI_StarMatchedSNR": (NECK_V2_CFG_DIR / "imp1_neck_i_smec.yaml", False),
    "Imp1_NeckJ_HFRepNeck": (NECK_V2_CFG_DIR / "imp1_neck_j_hfrep.yaml", False),
})
```

> **主干预训练权重提醒**：对于 `imp1_*` 系列配置，若需与 `Exp27` 对齐加载 `HRNetStarFast` 预训练权重，YAML 中 `HRNetStarFast` 应保持 `[True]`（与 [exp27_starfast_nativerepc3.yaml](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/cfg/models/rt-detr/exp27_starfast_nativerepc3.yaml) 一致）；若在无网络或无本地权重路径环境下做纯结构单测，请临时设为 `[False]`。

---

## 三、训前三关强制核验（Three-Gate Sanity Check）

在正式启动任何 150-epoch GPU 训练前，必须逐一通过以下三关脚本测试（避免训练数小时后才暴露形状或重参数 Bug）：

1. **Gate 1（CPU 构建、形状与复杂度回归）**：
   - 使用所有 12 份 YAML 分别以 `nc=1` 和 `nc=80` 构造 `RTDETRDetectionModel`，输入 `[1, 3, 640, 640]`；
   - 核验输出特征 `(1, 300, 4+nc)`、部署参数量与 GFLOPs 必须与 [08_complexity_analysis.md](file:///E:/code/RT-DETR/RTDETR-main/research/neck_redesign_v2/08_complexity_analysis.md) 表格一致（`HR` 下为 `7.30M—7.86M` / `43.87—46.12 GFLOPs`）。
2. **Gate 2（严苛 FP64 部署折叠等价性与幂等性校验）**：
   - 随机初始化 Neck 内部全部 BN 的 `weight/bias/running_mean/running_var`，检验：
     - Neck 送入 Decoder 前 `[F3, F4, F5]` 在 `FP64` 下折叠前后最大相对误差 `Rel64 < 1e-12`，`FP32` 下 `Rel32 < 1e-5`；
     - 端到端完整模型排序后 `Decoder` 得分差 `< 1e-4`（规避随机未训练特征下 `topk(300)` 微小舍入跳索引影响）；
     - 所有自定义 Neck 模块多次调用 `.switch_to_deploy()` 严格幂等，`requires_grad` 参数总数等于 `0`，Backbone+Neck 残留 `BatchNorm2d` 数量等于 `0`。
3. **Gate 3（单 Batch GPU `AMP FP16` 反向传播与梯度数值健康度检测）**：
   - 在真实 GPU 上执行 `2` 次 `torch.amp.autocast('cuda', enabled=True)` 前后向传播（`batch=8`）；
   - 核验总 Loss 为有限值（非 `NaN/Inf`）、所有可训练参数均顺利回传有效非零梯度（重点检查 `NeckG` 投影系数 `alpha`、以及 `NeckI` 能量参数 `theta`、`tau` 与各零初始化旁路权重梯度是否正常流动）。

---

## 四、对齐 `Baseline_R18` 与 `R18_NeckB_StarRepCCFM` 的标准单卡训练 CLI（`DUT-Anti-UAV`）

[train_final_suite.py](file:///E:/code/RT-DETR/RTDETR-main/RTDETR_Final_Paper_Suite/train_final_suite.py) 与全套 `run_gpu*.sh` 严格共用同一套基准超参：`epochs=150, patience=0, imgsz=640, optimizer="AdamW", lr0=1e-4, lrf=0.1, momentum=0.9, weight_decay=1e-4, warmup_epochs=5.0, cos_lr=True, amp=True, mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0, seed=0, deterministic=False, plots=False, pretrained=False`。所有新 Neck 变体的 `use_inner_nwd` 与 `imp3_mode` 均为关闭状态，与 `R18_NeckB_StarRepCCFM` 保持 100% 单变量对照。

### 4.1 第 1 步：创建日志目录并执行 Dry-Run 配置检验（省略 `--execute`）
```bash
mkdir -p final_model/_logs
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 \
  python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
  --dataset DUT-Anti-UAV \
  --model R18_NeckH_PALPPyramid \
  --epochs 150 --batch 8 --micro-batch 8 --workers 4 --seed 0 --device 0
```

### 4.2 第 2 步：Stage 1 — 基于 `R18` 主干的单改 Neck 公平对照（完全对齐 `R18_NeckB_StarRepCCFM`）
```bash
# 首选 #1：R18 + NeckH (PALP-Neck)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 \
  python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
  --dataset DUT-Anti-UAV --model R18_NeckH_PALPPyramid \
  --epochs 150 --batch 8 --micro-batch 8 --workers 4 --seed 0 --device 0 --execute \
  2>&1 | tee final_model/_logs/DUT-Anti-UAV_R18_NeckH_PALPPyramid.log

# 第二 #2：R18 + NeckG (COSI-Neck)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 \
  python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
  --dataset DUT-Anti-UAV --model R18_NeckG_COSIPyramid \
  --epochs 150 --batch 8 --micro-batch 8 --workers 4 --seed 0 --device 0 --execute \
  2>&1 | tee final_model/_logs/DUT-Anti-UAV_R18_NeckG_COSIPyramid.log

# 第三 #3：R18 + NeckJ (HF-RepNeck)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 \
  python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
  --dataset DUT-Anti-UAV --model R18_NeckJ_HFRepNeck \
  --epochs 150 --batch 8 --micro-batch 8 --workers 4 --seed 0 --device 0 --execute \
  2>&1 | tee final_model/_logs/DUT-Anti-UAV_R18_NeckJ_HFRepNeck.log

# 容量对照基准（R18 + SlimNative 128ch）
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 \
  python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
  --dataset DUT-Anti-UAV --model R18_SlimNative \
  --epochs 150 --batch 8 --micro-batch 8 --workers 4 --seed 0 --device 0 --execute \
  2>&1 | tee final_model/_logs/DUT-Anti-UAV_R18_SlimNative.log
```
> 同理可将 `--model` 与日志名替换为 `R18_NeckF_SPCDAG`、`R18_NeckI_StarMatchedSNR` 与 `Baseline_R18`，或 Stage 2 协同系列 `Imp1_SlimNative`、`Imp1_NeckF_SPCDAG`、`Imp1_NeckG_COSIPyramid`、`Imp1_NeckH_PALPPyramid`、`Imp1_NeckI_StarMatchedSNR`、`Imp1_NeckJ_HFRepNeck`。

### 4.3 断点续训与单卡评测（自动读取 `weights/last.pt`）
```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 \
  python -u RTDETR_Final_Paper_Suite/train_final_suite.py \
  --dataset DUT-Anti-UAV --model R18_NeckH_PALPPyramid \
  --epochs 150 --batch 8 --micro-batch 8 --workers 4 --seed 0 --device 0 --resume --execute \
  2>&1 | tee -a final_model/_logs/DUT-Anti-UAV_R18_NeckH_PALPPyramid.log
```
