# 给 Code Agent 的执行提示词（RT-DETR 新 Neck 改进与三数据集消融）

你现在需要基于仓库 `RTDETR-main` 的 `codex/uav-research-integration` 分支，为 RT-DETR 设计并验证新的轻量高效 Neck 改进方案（替代此前效果不佳的 `Imp2_Neck_HiLoHaar`）。我已提供参考模块代码包 `rtdetr_neck_innovations/`。

### 一、背景与硬性目标
此前三数据集（Det-Fly / NPS-Drones / TIB-Net）消融结果表明：
- `Imp1_Backbone_HRNetStarFast` 非常有效（Params 19.87M→10.52M，三数据集宏平均 mAP50 +3.84%、mAP50:95 +3.14%），但推理速度偏慢（FP16_b16 约 4.2~5.9ms）。
- `Imp2_Neck_HiLoHaar` 不仅单独加在 R18 上掉点，与 Imp1 结合后也拖累了精度。

新 Neck 的硬性目标：
1. **减参提速**：减少 Params 和 GFLOPs，并切实提升 RTX 4090 上 FP16_b16 与 FP32_b1 的推理速度（严禁使用碎片化多分支或频域小波拆分）。
2. **双赢提精**：单独加在 `RT-DETR-R18` 上能稳定涨点，且与 `Imp1_Backbone_HRNetStarFast` 结合后实现 1+1>2（三数据集宏平均超过 `Imp1` 单体，且不拉垮 Det-Fly）。

### 二、首要检查步骤（写代码前必须执行）
1. 先完整阅读当前仓库结构，定位：
   - Baseline `RT-DETR-R18_seed0` 的完整配置文件与训练启动脚本；
   - `Imp1_Backbone_HRNetStarFast` 与 `Imp2_Neck_HiLoHaar` 的代码注册位置、配置文件及推理 benchmark 脚本。
2. 确认原始 Base 的所有训练超参数（epochs、lr、optimizer、weight_decay、warmup、imgsz、seed=0、数据增强、评估方式等）。
3. **严格对齐原则**：所有新实验的训练超参数必须与 `RT-DETR-R18_seed0` 100% 保持一致，并且训练命令必须显式设置：
   `--batch 8 --micro-batch 8`

### 三、需要实现的 5 个候选 Neck 方案（模块化注册，互不干扰）
请参考 `rtdetr_neck_innovations/` 中的实现，在现有 HybridEncoder / Neck 代码体系中规范注册以下 5 个独立可切换的 Neck 变体（确保支持 `convert_to_deploy()` / `deploy()` 推理重参数化融合与 FP16 推理）：

1. **`NeckA_LCDRepPConv`**（首推）：
   - 在 CCFM 融合前引入零参数局部背景差分增强 `LocalContrastEnhance`；
   - 用 `LCDRepPConvC3`（50% 通道做可重参数化 3x3+1x1，50% 通道恒等直通 + 1x1 混合，`num_blocks=2, expansion=0.5`）替换原 `RepC3`。
2. **`NeckB_StarRepCCFM`**：
   - 与 `HRNetStarFast` 风格统一：用 `AsymRepConv`（训练时 `3x3 + 1x3 + 3x1 + 1x1`，推理融合为单个 `3x3`）+ 星型门控 `StarRepC3`（`num_blocks=2, expansion=0.5`）替换原 `RepC3`。
3. **`NeckC_SubPixelDyGate`**：
   - 用极轻量亚像素动态上采样 `DySampleLite` 替换 CCFM 中的 `Nearest` 上采样，搭配 `SemanticGate` 抑制低层背景噪声；
   - 将 `RepC3` 精简为 `num_blocks=2, expansion=0.5`。
4. **`NeckD_DyTStripAIFI`**：
   - 用 `DynamicTanh` + 轴向条带全局上下文 `DyTStripAIFI`（`expand=2` 的 DW-FFN）替换 S5 上笨重的标准 `AIFI`；
   - 配合精简 `RepC3`（`num_blocks=2, expansion=0.5`）。
5. **`NeckE_MaxConvDownRep`**：
   - 用 `MaxConvDown` 替换 PAN 阶段的 `3x3 stride=2` 下采样，保留极小目标响应；
   - 配合 `LCDRepPConvC3`（`num_blocks=2, expansion=0.5`）。

### 四、验证与实验执行流程
1. **静态与速度冒烟测试（训练前必做）**：
   - 对 5 个候选方案分别在 **Base (R18 + NeckX)** 和 **Combo (Imp1_HRNetStarFast + NeckX)** 两种组合下跑一遍 dummy forward、参数量（Params）、计算量（GFLOPs）、以及 deploy 后的 FP16_b16 / FP32_b1 推理测速，打印对比表。
   - 确认每个方案的 Params 与延迟均优于对应基线，且 `deploy()` 前后输出最大误差 `< 1e-4`。
2. **第一阶段：快速筛选（优先在 NPS-Drones 上验证）**：
   - 先运行 `R18 + NeckA` ~ `NeckE`（严格使用 `--batch 8 --micro-batch 8` 和 Base 同款超参），筛选出单加涨点最稳、速度最快的 Top-2 方案。
3. **第二阶段：双赢验证与三数据集全量消融**：
   - 将 Top-2 方案分别与 `Imp1_Backbone_HRNetStarFast` 组合，在 Det-Fly、NPS-Drones、TIB-Net 三个数据集的 `test` split 上跑完整评测，输出与我现有格式完全一致的**三数据集消融表 + 宏平均总榜**。

请先完成【二、首要检查步骤】并向我汇报你看到的仓库代码结构和 Base 训练命令，确认无误后再开始写代码和跑冒烟测试。
