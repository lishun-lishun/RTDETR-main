# RTDETR_Neck_Rebuild (N51-N57) 工程审查、源码集成与验收报告

## 1. 仓库审查与父基线对齐结论

- **代码基准**：仓库 `E:\code\RT-DETR\RTDETR-main`，基础 commit `11cb988`。
- **源码改动最小化验证**：
  - 全部新增实现隔离在 `RTDETR_Neck_Rebuild/` 目录内，未修改、未覆盖、未删除任何原有 `RTDETR_Exp31_32_Ablation/`、`RTDETR_Final_Paper_Suite/`、`runs/` 或权重记录。
  - `ultralytics/nn/tasks.py` 仅通过 `install.py --apply` 注入两处带可逆哨兵注释（`# >>> NECK_REBUILD_BEGIN >>>` / `# <<< NECK_REBUILD_END <<<`）的导入与 `parse_model` 分支，随时可用 `python RTDETR_Neck_Rebuild/install.py --uninstall --apply` 完整卸载，原有模型解析路径零变化。
- **父实验与局部存档的关键差异（务必避免错误对比）**：
  - 本地 `runs/hrnet_lite_suite/E0_seed0/args.yaml` 采用 `base_r18` 训练配方（`epochs=150, batch=8, imgsz=640, optimizer=AdamW, lr0=0.0001, lrf=0.1, weight_decay=0.0001, warmup_epochs=3.0, cos_lr=True, amp=True, mosaic=1.0, close_mosaic=15, mixup=0.0, copy_paste=0.0, seed=0, deterministic=True, pretrained=False`）。
  - 本地仅存的 `Exp31_Exp28_InnerNWD_seed0` 与 `Exp32_Exp28Plus_Full_seed0` 使用了 legacy 配方（`mosaic=0.0, close_mosaic=0, warmup_epochs=5.0, deterministic=False`，且分别停止在 148/145 轮），并包含 `HiLoHaar + InnerNWD`（即历史 `07/08 Full` 模型，而非纯 Neck 父模型 `03_imp1_exp31_hrnetstarfast.yaml` / `04_imp1_exp32_hrnetrepstarfast.yaml`）。
  - 本机当前不存在已训练好的纯 `03` / `04` 权重（`final_model/DUT-Anti-UAV/Imp1_Backbone_HRNetStarFast/weights/best.pt` 缺失）及完整的 DUT-Anti-UAV 真实训练数据集；因此当前所有端到端训练均为小样本冒烟与逻辑验收，尚未获得 150 轮实训 mAP 指标。
- **训练超参锁定**：`RTDETR_Neck_Rebuild/train.py` 已强制对齐 `R18_base`（`E0_seed0`）全部超参数与精度增强设置（`mosaic=1.0, close_mosaic=15, warmup_epochs=3.0, deterministic=True`），默认安全 dry-run，必须显式追加 `--execute` 才启动训练；同时已补全且实测通过 `RebuildTrainer.check_resume()` 原地断点续训（修复了 Ultralytics 8.0.201 在 `exist_ok=False` 下的递增路径覆盖问题）及 `resume=str(last_pt)` 精确路径恢复。

---

## 2. 七项 Neck 创新与 22 份配置参数/算力/精度实测总表

> 测试环境：Windows + `E:\envs\my_env\python.exe`，`torch 2.7.0+cu128`（CUDA 12.8），本地 GPU 为 `NVIDIA GeForce RTX 5060 Ti`（8151 MiB）；输入尺寸 `640x640`（`nc=1` 验收导出，`evaluate/benchmark` 与 `train` 默认按 YAML/数据自适应 `nc`）。  
> **FLOPs 统计口径说明**：本环境未安装 `thop`（`thop_gflops=0.0`），全表采用 PyTorch 原生 `FlopCounterMode`（`torch_gflops`）精确统计，涵盖卷积、线性层与 `N55` 的注意力矩阵乘加；注意 `thop` 在多头注意力等算子上亦存在漏计风险。

| 模型配置 | Neck 结构定位 | Train Params | Deploy Params (Fused) | Paired Layers | Torch GFLOPs | FP32 Sorted Pred Diff (No-TF32) | FP64 Unsorted Pred Diff | ONNX 导出 (Opset/Torch) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `exp31_n51` | 局部修复: NFPCF (64+192, c=64) | 10,418,285 | 10,279,709 | 19 | 51.67 | 2.4e-07 | 7.99e-15 | `pass (31903KB)` |
| `exp31_n51_96` | 局部修复: NFPCF 通道对照 (96+160) | 10,353,197 | 10,220,381 | 19 | 50.91 | 2.7e-07 | 9.55e-15 | `pass (31672KB)` |
| `exp31_n51_control` | 机制对照: 全上下文投影相加 | 10,419,653 | 10,281,041 | 19 | 51.69 | 3.3e-07 | 7.66e-15 | `pass (31909KB)` |
| `exp31_n52` | 局部修复: CBGF 梯度投影 (lambda=1) | 10,672,709 | 10,519,377 | 23 | 54.89 | 4.2e-07 | 3.01e-14 | `pass (32835KB)` |
| `exp31_n52_control` | 同图对照: lambda=0 | 10,672,709 | 10,519,377 | 23 | 54.89 | 4.2e-07 | 3.01e-14 | `pass (32835KB)` |
| `exp31_n53` | 局部修复: PRCF 残差融合 (aux=0.05) | 10,585,989 | 10,432,785 | 19 | 53.60 | 3.0e-07 | 7.11e-15 | `pass (32500KB)` |
| `exp31_n53_control` | 机制对照: 保留预测器但融合原特征 | 10,585,989 | 10,432,785 | 19 | 53.60 | 3.0e-07 | 7.13e-15 | `pass (32490KB)` |
| `exp31_n54` | 全重构: NMP 原生宽相邻消息传递 | 7,083,101 | 7,066,157 | 5 | 42.83 | 5.7e-07 | 1.33e-14 | `pass (19357KB)` |
| `exp31_n55` | 全重构: LCP 32 全局潜在 Token | 7,057,508 | 7,040,696 | 5 | 43.06 | 3.0e-07 | 1.62e-14 | `fail (adaptive_avg_pool2d)` |
| `exp31_n56` | 全重构: DSEP 细节/语义双流分离 | 6,972,297 | 6,954,901 | 5 | 42.97 | 3.9e-07 | 7.11e-15 | `pass (18934KB)` |
| `exp31_n57` | 全重构: LIP 潜空间两级提升分解 | 7,064,713 | 7,048,149 | 5 | 43.12 | 3.6e-07 | 1.24e-14 | `pass (19291KB)` |
| `exp32_n51` | `exp32` + NFPCF (c=64) | 10,481,357 | 10,279,709 | 19 | 51.67 | 3.6e-07 | 6.66e-16 | `pass (31903KB)` |
| `exp32_n51_96` | `exp32` + NFPCF (96+160) | 10,416,269 | 10,220,381 | 19 | 50.91 | 3.6e-07 | 5.55e-16 | `pass (31672KB)` |
| `exp32_n51_control` | `exp32` + NFPCF 对照 | 10,482,725 | 10,281,041 | 19 | 51.69 | 3.0e-07 | 5.55e-16 | `pass (31909KB)` |
| `exp32_n52` | `exp32` + CBGF (lambda=1) | 10,735,781 | 10,519,377 | 23 | 54.89 | 3.0e-07 | 6.66e-16 | `pass (32835KB)` |
| `exp32_n52_control` | `exp32` + CBGF 对照 (lambda=0) | 10,735,781 | 10,519,377 | 23 | 54.89 | 3.0e-07 | 6.66e-16 | `pass (32835KB)` |
| `exp32_n53` | `exp32` + PRCF (aux=0.05) | 10,649,061 | 10,432,785 | 19 | 53.60 | 4.2e-07 | 6.66e-16 | `pass (32500KB)` |
| `exp32_n53_control` | `exp32` + PRCF 机制对照 | 10,649,061 | 10,432,785 | 19 | 53.60 | 4.8e-07 | 6.66e-16 | `pass (32490KB)` |
| `exp32_n54` | `exp32` + NMP 全重构 | 7,146,173 | 7,066,157 | 5 | 42.83 | 3.6e-07 | 6.66e-16 | `pass (19357KB)` |
| `exp32_n55` | `exp32` + LCP 全重构 | 7,120,580 | 7,040,696 | 5 | 43.06 | 4.2e-07 | 5.55e-16 | `fail (adaptive_avg_pool2d)` |
| `exp32_n56` | `exp32` + DSEP 全重构 | 7,035,369 | 6,954,901 | 5 | 42.97 | 4.2e-07 | 8.88e-16 | `pass (18934KB)` |
| `exp32_n57` | `exp32` + LIP 全重构 | 7,127,785 | 7,048,149 | 5 | 43.12 | 4.2e-07 | 8.88e-16 | `pass (19291KB)` |

- **可逆性与结构数值核查**：
  - `exp31_n57` 与 `exp32_n57` 内部 `LiftingPyramid` 潜空间两级预测-更新提升对在 `eval` 下实测逆变换重构误差均值为 `2.22e-16`（双精度机器精度级别）；注意如 `README.md` 与 `modules.py` 所述，可逆性严格成立于提升核心对内部，前后投影、AIFI 及完整 Neck 仍是有损检测压缩流程。
  - RTX 5060 Ti 上 `exp31` 父模型 vs `exp31_n51` 的 `benchmark.py`（`nc=80` 随机权重融合对比、`FP16 batch=16`、`640x640`）实测：父模型 `8.07 ms/img`（`123.87 FPS`，部署参数 `10,620,813`）对比 `exp31_n51` `7.80 ms/img`（`128.13 FPS`，部署参数 `10,381,145`，时延 `-3.40%`）。目标部署平台 RTX 4090 的实际 FPS 仍需在训练机上实测。

---

## 3. 核心机理对比与 2025-2026 文献查新去重定位

- **与仓库内 `N1-N50` 及历史套件的区别**：
  - `N51` 保留原生 P3 36 通道直通（默认 `64+192`，对照 `96+160` 及全上下文投影对照），而非简单残差相加或降维分支。
  - `N52` 对 PAN 路径下采样与上下文回流在样本维度按梯度冲突投影（非静态标量缩放），不引入推理额外参数。
  - `N53` 在 FPN 上采样的语义分支前加入带显式监督的粗特征预测器，仅融合去除可预测成分后的高频残差；与仅做特征差或隐式正交化的历史模块不同，并提供 `n53_control` 与 `--aux-weight 0.0` 双重控制实验以剥离辅助损失自身的正则效应。
  - `N54-N57` 是四个彼此互斥、输出 `[256, 256, 256]` 供原生 `RTDETRDecoder` 消费的全重构 Neck 方案，全面裁剪冗余重参数化堆叠（参数由 `~10.4M` 降至 `~7.0M`，FLOPs 由 `~51-55G` 降至 `~42.8-43.1G`）。
- **与近期（2025-2026）RT-DETR UAV 小目标工作查新**：
  - 公开工作如 **UDRT-DETR**（Super Token Attention STA-IFI + slim-neck-ASF）、**UAV-DETR (2025/2026)**（SWSA-IFI + ECFRFN 跨尺度重校准 / 频域下采样）、**STRUAV-DETR (IEEE IoT J. 2026)**（空频双域跨尺度融合）、**CME-DETR (2026)**（上下文调制多尺度金字塔）和 **RT-DETR++**（通道门控升降采样 AU/AD + CSP-PAC）多围绕注意力令牌压缩、P2 浅层接入或频域小波/FFT 增强展开。
  - 由此在投稿定位上：
    - **可重点主张的差异化方向**：`N54/N55/N56/N57` 的极简全重构轻量化谱系（尤其 `N56` 的全程双流细节/语义分离与末端通道拼接，`N57` 基于提升格式显式正交约束的双向交互，以及 `N53` 的显式回归残差监督）在机制上与频域重校准（ECFRFN/WTConv）或固定空间 Hub 有明确区分。
    - **需谨慎降级避免撞车/审稿质疑的点**：`N54` 与 HRNet 原生多尺度交互单元亲缘较近，必须通过与 HRNet 标准融合、`N54-N57` 横向消融证明增益并非单纯减参正则带来；`N55` 与 Perceiver / STA-IFI 同属全局少量 Token 瓶颈注意力谱系，必须通过小目标召回对比（尤其是微弱背景反光目标与 `AP_small`）证明 32 潜在 Token 是否丢失极端微小目标。

---

## 4. 已通过项、受限项与未验证项清单

- **已通过（全部在最后一次代码改动后复验通过）**：
  1. `test_core.py`（真实 Ultralytics 仓库集成模式 + `--standalone` 隔离桩模式）：全部通过（`N51` 切片与梯度隔离、`N52` 逐样本梯度投影及 AMP/梯度累积/零冲突边界、`N53` 分离预测器梯度、`N54-N57` 形变前反向与 `N57` 逆变换）。
  2. `verify.py --backbone all --variant all --device cuda:0 --check-onnx --smoke-e2e`：22/22 配置全部 `status=pass`，涵盖 `640x640` 与 `192x256` 多尺度前向、空标签/单目标/多目标混合 FP32+AMP 反向、配对权重映射迁移、无 TF32 FP32 与扰动 BN FP64 融合一致性、N52 eval 一致性、`N57` 提升对数值逆精度，以及 `exp31_n53` / `exp31_n57` 的 `R18_base` 超参对齐、EMA、保存后 `evaluate.py` 评估和 `--resume` 第 2 轮原地断点续训验收。
  3. 20/22 份配置的 ONNX 导出通过（`18.9 MB ~ 32.8 MB`）。
- **已知导出受限项（仅影响工程部署导出，不影响 PyTorch 训练验证）**：
  - `exp31_n55` 与 `exp32_n55` 在静态 ONNX 导出时抛出 `SymbolicValueError: Unsupported: ONNX export of operator adaptive_avg_pool2d, input size not accessible`（源于 `LatentContextPyramid` 内多尺度槽池化使用非静态整除尺寸，若后续确定主推 `N55` 做 TensorRT/ONNX 部署，只需将空间自适应池化改为定步长下采样或导出阶段按固定 `640x640` `AvgPool2d` 即可）。
- **尚未验证项（禁止推断结论）**：
  - 真实训练数据集（DUT-Anti-UAV / Det-Fly / TIB-Net / NPS-Drones）150 轮完整收敛精度（`mAP50`, `mAP75`, `mAP50:95`, `AP_small`, 短边分桶召回）。
  - 真实训练服务器（如 RTX 4090）上的实际训练吞吐、显存占用与 TensorRT / FP16/FP32 实测 FPS。

---

## 5. 下一步优先实验队列与单卡 Linux 训练指令

### 5.1 建议优先级与公平对照策略
1. **公平父基线**。请按 `exp31_legacy` 配方补齐 `03_imp1_exp31_hrnetstarfast.yaml`（优先）与 `04_imp1_exp32_hrnetrepstarfast.yaml`。
2. **第一梯队重点验证（先跑 `exp31` 骨干下的核心创新与轻量全重构）**：`exp31_n51` -> `exp31_n53` -> `exp31_n56` -> `exp31_n57` -> `exp31_n54` -> `exp31_n52` -> `exp31_n55`。
3. **机制消融确认阶段**：若 `n51`/`n52`/`n53` 在验证集出现正增益，再补跑对应对照组 `n51_control` / `n51_96` / `n52_control` / `n53_control` / `--aux-weight 0.0` 与 `exp32_*` 组，确认收益来自结构机制而非辅助正则。

### 5.2 单卡 Linux 训练指令（Exp31 / Exp32 原版配方）

> 说明：`RTDETR_Neck_Rebuild/train.py` 默认即为 `epochs=150, batch=8, imgsz=640, lr0=0.0001, lrf=0.1, weight_decay=0.0001, warmup_epochs=5.0, mosaic=0.0, close_mosaic=0, deterministic=False, seed=0`。新实验默认保存在 `runs/neck_rebuild_exp31_legacy/`。如果不加 `--data`，脚本会自动调用 `resolve_dataset_yaml` 定位对应数据集；若数据路径不在默认检索位，请补充 `--data /path/to/DUT-Anti-UAV.yaml`。  
> 如需先做只打印参数不训练的预检，去掉命令末尾的 `--execute` 即可；如需从 `weights/last.pt` 断点续训，追加 `--resume`。

#### A. 7 项创新主实验（`exp31` 骨干，单卡标准命令）
```bash
# N51: NativePreservingFusion (NFPCF 64+192)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n51 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute

# N52: ConflictAwarePAN (CBGF, lambda=1; 建议附带 --diag-n52 记录无梯度的余弦冲突统计)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n52 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --diag-n52 --execute

# N53: PredictiveResidualFusion (PRCF, aux_weight=0.05)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n53 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute

# N54: NativeMessagePyramid (NMP 全重构)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n54 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute

# N55: LatentContextPyramid (LCP 全重构, 32 latent tokens)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n55 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute

# N56: DetailSemanticPyramid (DSEP 全重构, 96 detail + 160 semantic)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n56 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute

# N57: LiftingPyramid (LIP 全重构, 两级提升分解)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n57 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
```

#### B. 第二骨干（`exp32`）主实验命令（只需将 `--backbone exp31` 替换为 `--backbone exp32`）
```bash
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp32 --variant n51 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp32 --variant n52 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --diag-n52 --execute
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp32 --variant n53 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp32 --variant n54 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp32 --variant n55 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp32 --variant n56 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp32 --variant n57 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
```

#### C. 关键对照与消融实验命令（以 `exp31` 为例，同理可替换 `--backbone exp32`）
```bash
# N51 通道比例对照 (96+160) 与 全上下文投影对照
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n51_96 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n51_control --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute

# N52 无投影同图对照 (lambda=0)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n52_control --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --diag-n52 --execute

# N53 机制对照 (保留预测器监督但融合原粗特征) 与 零辅助损失权重对照 (aux=0.0)
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n53_control --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n53 --dataset DUT-Anti-UAV --device 0 --epochs 150 --batch 8 --imgsz 640 --lr0 0.0001 --lrf 0.1 --weight-decay 0.0001 --warmup-epochs 5.0 --mosaic 0.0 --close-mosaic 0 --workers 8 --seed 0 --aux-weight 0.0 --execute
```
