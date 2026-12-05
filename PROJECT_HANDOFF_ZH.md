# RT-DETR 无人机小目标检测项目交接

**2026-12-05 · HRNet 训练配方。** 后续 HRNet、Exp31、Exp32 实验默认使用 `exp31_legacy`，即 150 轮、640 输入、单卡 batch 8、AdamW、AMP、warmup 5.0、mosaic 0.0、close_mosaic 0、seed 0 和 `deterministic=False`。Exp31、Exp32 的 N51–N57 新权重写在 `runs/neck_rebuild_exp31_legacy/`。配对精度以同数据划分、同配方的父模型为基线。 [N51–N57 启动指令](RTDETR_Neck_Rebuild/README.md)

**本地论文库。** Windows 路径为 `E:\data\second_paper\data_paper`，2026-12-03 核对时有 17 篇 PDF。评估 N18 的创新性时，优先对照 DFFormer 图 3（两次在中尺度汇聚并向两端分发）和 AutoUAVFormer 图 3、表 4（以 P4 为中心的多核融合，以及 DUT Anti-UAV 上 P3/P4/P5 汇聚位置的对照）。N18 的具体区别是一次汇聚、常规 RepC3 和三尺度输出路径；DFFormer 的编码前浅层融合与双向传播也与 N19、N20 相关。[DFFormer](https://doi.org/10.1109/TGRS.2026.3658082) · [AutoUAVFormer](https://www.mdpi.com/2072-4292/18/9/1268)

对照 N17 可读 STRUAV-DETR 图 5 的浅层空间–频域增强，并结合表 IV 同时核对 DUT 上的三项 AP 和 FPS。表 IV 的 UAV-DETR 引自参考文献 [25]（arXiv 2501.01855）；库内文件 `2603.22841v1.pdf` 是另一篇同简称论文。FUR-DETR 表 5 提供 Det-Fly 上固定 RT-DETR、替换 Neck 的对照。[STRUAV-DETR](https://doi.org/10.1109/JIOT.2026.3732420) · [FUR-DETR](https://doi.org/10.3390/drones9050365)

**2026-12-03 · Neck v11。** R18 与纯 Imp1 各接入四种主方案和一个等参数对照。N17 在 P4→P3 融合中约束两路投影并支持原生 RT-DETR 部署。N18 改为 P4 三尺度汇聚分发，N19 在 P4 合并独立的上下行路径，N20 先从 P3 向上汇聚再经 P5 全局注意力回传。研究符号约束时配对比较 N17、`N17_SymmetricTie` 和同骨干基线。部署参数与 GFLOPs 在 N18 上下降。本轮完成工程验证和小样本训练，DUT 的正式三项 AP 待测。[v11 实现、验证结果与 10 条单卡指令](rtdetr_neck_v11/README.md)

**2026-12-03 追加。** R18 的 W–Z 回传结果来自 A30，其他回传方案使用 RTX 4090。Y 在本批 DUT Test 上的 ΔAP50、ΔAP75、ΔAP50:95 为 +0.10、+0.66、+0.22 个百分点。根据这些结果以及完整 Val 上的 N2 分支对照，已为 R18 和纯 Imp1 接入 N13–N16。首轮优先比较 `N13_TopDownCDCOnly` 和 `N13_TopDownCDCPathDrop`。12 份配置已通过工程验证，正式精度待测。下文保留此前的盘点记录。[v10 结构、验收结果与单卡指令](rtdetr_neck_v10/README.md)

**更新于 2026-12-02。** 工作分支为 `codex/uav-research-integration`，本文核对的代码提交为 `c71b7fd`。主工程是经过大量修改的 Ultralytics 8.0.201 分支。[仓库与核对版本](https://github.com/lishun-lishun/RTDETR-main/tree/c71b7fdd6934f161babecc132d845a8bff652ffa)

## 1. 新对话先看这四条

1. **当前最值得保留的论文结果是骨干 HRNetStarFast（Imp1）。** 用户提供的三数据集 Test 宏平均显示，Imp1 同时提高了 AP50、AP75、AP50:95，并将参数量从 19.87M 降到 10.52M。它在 4090 上仍明显慢于 R18。论文可以主张参数效率与精度提升，速度需单独报告。
2. **第二项 Neck 贡献尚未确定。** 已有明确反例：HiLoHaar 与 Imp1 叠加后出现负协同；A–E 在 R18 上的 AP75 全部下降；O–R 全部增加了实测耗时。Q 有局部的高 IoU 收益，能作为研究线索。S–V、W–Z 的工程测试已经做过，正式精度尚待服务器结果。
3. **眼下最有价值的动作是收回现有实验结果。** 先盘点服务器 `final_model/<数据集>/<模型>/` 中哪些目录有完整 150 轮日志及 `best.pt`，尤其是 S–Z、N1–N4 和另一骨干的 O–R。先在 Val 上比较，再决定是否追加种子。用户不希望自动启动完整训练，也不需要为了凑表再单独训练两个基线。
4. **本地检出与 GitHub 内容有区别。** 本次查看时，本地未跟踪的 `final_model/DUT-Anti-UAV/` 有 R18 的 P、Q、R 三组训练目录和权重。O 与用户最新 Test 表的确切 Baseline_R18 权重在该目录缺失。从 GitHub 新克隆不能据此假定已经拿到这些权重。历史要求是只分享训练结果与代码，保留模型权重在本地或服务器。

## 2. 把工程、模型和数据集对上

| 要找的内容 | 入口 | 使用时要分清的地方 |
|---|---|---|
| 原生 R18 | [R18 YAML](ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml) | R18 backbone → P5 AIFI → 自顶向下融合与自底向上 PAN → 三尺度 Decoder。640 输入对应 80×80、40×40、20×20，共 8,400 个空间位置；正常 Query 300 个。DUT 单类别推理输出为 `[B,300,5]`。 |
| 纯 Imp1 | [纯骨干配置](RTDETR_Final_Paper_Suite/configs/final_imp1_backbone_hrnetstarfast.yaml) · [HRNetStarFast 实现](ultralytics/nn/modules/exp6_speed.py) · [HRNet 组件](ultralytics/nn/modules/hrnet_lite_suite.py) | P2 的 Haar 折叠、Stage 4 的 P2 剪枝、稀疏融合与 StarFastBlock 属于骨干。对外经 HRNetFeature 提供 P3/P4/P5。其原生 Neck 的 AIFI 宽度和 RepC3 重复数与 R18 不完全相同，新 Neck 必须各比各的父模型。 |
| 历史组合模型 | [旧完整组合](RTDETR_Final_Paper_Suite/configs/final_ours_full.yaml) · [模型注册表](RTDETR_Final_Paper_Suite/train_final_suite.py) | `Imp1_Backbone_HRNetStarFast` 是纯 Imp1。`Imp2_Neck_HiLoHaar` 是旧 Neck 单因素。`Imp12_Backbone_Neck` 与 `Final_Ours_Full` 共用模型 YAML，后者额外挂载损失；目录名里的 “Final” 只表示当时的设计。 |
| 接入与训练 | [模型解析](ultralytics/nn/tasks.py) · [模块导出](ultralytics/nn/modules/__init__.py) · [统一训练](RTDETR_Final_Paper_Suite/train_final_suite.py) | 统一入口的 `MODEL_SPECS` 将 CLI 模型名映射到真实 YAML 和损失开关。调试还要看训练期使用的 Trainer，有些行为只靠 YAML 无法复现。 |
| 评测与诊断 | [统一评测](RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py) · [候选框覆盖诊断](rtdetr_neck_v6/eval_localization.py) · [DUT 数据 YAML](dataset/DUT-Anti-UAV.yaml) | 主数据集 DUT-Anti-UAV；外部泛化用 Det-Fly、NPS-Drones、TIB-Net。后两者极小目标的高 IoU 定位是难点。Val 做选择，Test 留给冻结后的统一评测。 |

Windows 工程根目录为 `E:\code\RT-DETR\RTDETR-main`。已用过的 Linux 根目录为 `/home/sict/Documents/AILAB/Dataset/lishun/rtdetr_uav/RTDETR-main`。服务器训练环境曾出现 Python 3.10 + PyTorch 2.0.1/cu118 和 2.3.1/cu121 两种记录；目标设备曾为 A30 24 GB，最终速度验收使用 RTX 4090。本地结构测试及近期配对测速使用 RTX 5060 Ti、PyTorch 2.7.0+cu128。数字随设备、精度、batch 和软件栈记录。

## 3. 已尝试的 Neck 路线

下表以真实注册名或历史配置名标识机制。同系列前缀 `R18_` 和 `Imp1_` 各指一套 YAML。“已接入”表示能找到实现或配置；“工程通过”需附测试记录；“有精度证据”需能指明数据划分、对照和轮数。服务器上可能还有尚未同步的实验。

### 3.1 字母编号之前

| 路线 | 已有工作 | 对新实验的意义 |
|---|---|---|
| 早期 Paper Innovations | WCASFP 与浅层椭圆辅助监督、FAGAFusion、DMBA、DySample2x + HWDDownsample、SMAIFI 等；另有 WCASFPv2、DMBASC 等候选。E3/E4、E11–E13 等还涉及 Decoder、匹配或损失。 | 查重时覆盖浅层注入、频域/小波、动态采样和 AIFI 改动。E 编号须带套件名。[历史配置](RTDETR_UAV_Paper_Innovations/experiments/ablation_configs/) |
| HRNet Lite、FastRep、Exp6 Speed | SlimNeck、192 通道、RepGhost/Haar、原生 RepC3、HiLo/Haar、ZeroConcat 等；部分同时更换骨干或 Decoder。 | 分开归因于骨干、宽度、Decoder 和 Neck。Imp1 骨干里的 Haar 折叠与 Neck 里的 Haar 下采样是两个实验。[Lite 配置](RTDETR_HRNet_Lite_Suite/configs/) · [Exp26–29](RTDETR_Exp6_Speed/configs/) |
| SFGD，Exp15–19 | 频带桥接、ZeroConcat、完整组合、Turbo192、R18 独立对照。在本地历史 CSV 中，Exp15–19 的 `seed02` 目录都出现了第 150 轮，末轮 Val AP50:95 顺次为 0.67054、0.67242、0.66891、0.66065、0.64203。 | 骨干与容量不同，勿把五个数当成同一基线上的收益；`seed02` 是目录后缀，要读 `args.yaml` 才能确定种子。[SFGD 配置](RTDETR_SFGD_Neck/configs/) |
| Neck Arena，Exp20–25 | GatherDist、OrthFreq、HiLoAIFI、StarCCFF、LocalContrast、UltimateCombo。 | 后续的聚合分发、正交频带、局部对比和乘法交互都已有先例。[Arena 配置](RTDETR_Neck_Arena/configs/) |
| 旧 Imp2、Exp28 Plus、AntiCollapse | 原 Imp2 将 HiLoLinearAIFI 与两处 Haar PAN 下采样组合；随后又试了 RepStarFast、InnerNWD、FCG-Haar 等组合。 | 用户的跨数据集消融反馈：旧 Imp2 单独表现不足，叠加 Imp1 又拉低精度并拖慢推理。更换损失的运行不能作为纯 Neck 证据。[Imp2](RTDETR_Final_Paper_Suite/configs/final_imp2_neck_hilohaar.yaml) · [Exp28 Plus](RTDETR_Exp28_Plus/) · [AntiCollapse](RTDETR_Exp33_AntiCollapse/) |
| RepEdgePAN、EdgePriorCCFM、EdgePriorCCFM96 | 四处 RepC3 的多分支边缘重参数化、两处抗混叠下采样；比较保留/去掉动态语义门，另用隐藏宽度 96 对照原来的 128。 | RepEdgePAN 的动态门在融合后仍有代价。96 版在 5060 Ti 配对测得 FP16 耗时比 0.959 / 0.988（R18 / Imp1），FP32 波动大；4090 验收与 AP 仍需单独证据。[专项报告](reports/edgeprior_ccfm_integration.md) |

### 3.2 统一套件的 A–Z 和 N1–N4

| 批次 | 已接入的 Neck；每个条目改变了什么 | 已掌握的证据 |
|---|---|---|
| [A–E](rtdetr_neck_innovations/configs/) | **A LCDRepPConv** 局部对比与部分卷积；**B StarRepCCFM** 乘法交互与重参数化；**C SubPixelDyGate** 动态上采样与语义门控；**D DyTStripAIFI** AIFI 与条形上下文；**E MaxConvDownRep** 池化/卷积下采样及重参数化。 | 用户有 R18 五组 DUT Test 表，详见第 4 节。两种骨干均有配置。 |
| [F–J，v2](rtdetr_neck_v2/configs/) | **F SPCDAG** 单次跨尺度融合图；**G COSIPyramid** 跨尺度正交子空间；**H PALPPyramid** 多相上采样与 Laplacian 细节；**I StarMatchedSNR** 二阶对比与信噪校准；**J HFRepNeck** 尺度权重吸收、减少拼接和可折叠卷积。另设 **SlimNative** 宽度对照。 | 需对照 SlimNative，从轻量化导致的容量变化中分离机制收益；设计稿内的预期不作为测量值。[设计审计](research/neck_redesign_v2/) |
| [K–N，v3](rtdetr_neck_v3/configs/) | **K FreqAlignCCFM** 亚像素低通上采样/高频保护；**L SPDPeakPAN** 空间到通道下采样与峰值保护；**M GlobalGDCCFM** 全局汇聚分发；**N SNRCalibCCFM** 差分乘法门和 Decoder 前信噪校准。 | 这些配置各自可能改变多处。项目中尚缺本交接可引用的同协议完整对比表。注意此处 v3 与训练监督包 ResearchV3 不同。 |
| [O–R，v4](rtdetr_neck_v4/configs/) | **O HiResPeakAIFI** 将 P3/P4 峰值对比压入 P5，再向最终 F3 加边缘残差；**P DoGStarCCFM** 各尺度用两次均值池化得高频残差再乘语义投影；**Q SubPixelBiAlign** 两处亚像素上采样及三条后置跨尺度回路；**R CoordAxialGD** 汇聚到 P4，以行、列响应生成门控后回注三层。 | 有用户 Test 表及本地 P/Q/R 整个 Val 的同权重开关实验。Q 保留作机制对照；现有 O/P/R 不满足精度与速度合取的验收标准。[诊断](reports/neck_v4_dut_diagnosis.md) |
| [S–V，v5](rtdetr_neck_v5/README.md) | **S ScaleBudget** 给 P3 保留容量，收缩 P4/P5；**T PackedSplit** 256 个通道中 96 个做空间卷积、160 个旁路；**U SumDiff** 在顶向下融合的投影核中学习两路特征的和、差，部署折叠；**V PhaseDown** 在两处 PAN 下采样的 2×2 区域重新分配四相系数并保持系数和。 | 八组有本地工程验证与短测速。S/T 减少参数，U/V 的部署参数及 FLOPs 与各自基线相同。正式 AP 本地未见。[测速](reports/neck_v5_bench_local.log) · [Checkpoint](reports/neck_v5_checkpoints_local.log) |
| [W–Z，v6](rtdetr_neck_v6/README.md) | **W PANGradient** 仅将第一处 PAN 下采样回到 F3 的输入梯度乘 0.5；**X CentroidShift** 在 P3 的一个 3×3 卷积上学习横纵反对称修正，保留核系数和，部署时折叠；**Y CoarsePathDrop** 训练时按图以 0.15 概率屏蔽 P4→P3 的粗尺度输入，保留本地支路；**Z DirectP5** 删除最后一次 PAN 融合，让 AIFI 后横向 P5 直接进入 Decoder。 | 八组通过 640 前向、192 空/多 GT 的 FP32/AMP 反传、FP64 融合和 EMA Checkpoint；Decoder 初始权重逐项对齐。正式 AP 与 4090 验收待回收。[原始日志](reports/neck_v6_local.log) |
| [N1–N4，v7](rtdetr_neck_v7/configs/) | **N1 HaarFoldPAN** 两处 PAN 下采样的 Haar 参数化；**N2 CDCRepCCFM** 可折叠中心差分卷积；**N3 QualityAuxCCFM** 三尺度 Neck 特征的训练期质量/框辅助监督，涉及 criterion；**N4 SlimP5SubPixelP3** 削减 P5 预算、加入 F3/F4 亚像素回路。 | 提交 `746b010`，时间早于 W–Z 的 `c71b7fd`。已有 [smoke 脚本](rtdetr_neck_v7/smoke_test_neck_v7.py)，本次未看到对应的正式 AP/4090 验收表。N2 与 X、N4 与 Q/Z 分别需要对照。若要宣称“只动 Neck 且不改损失”，N3 应单列训练监督因素。 |

旁支也值得在提出新机制前排重。早期 E0–E8 包含 P2/P3 局部采样、框细化、重排和尺度损失；TinyV2 包含 LPQ、PDN、TCM、SNWD；DUT ResearchV3 是 GAP、HNR、PLM、BQR；另有 BAPS、RDCF、CSP、LDW、R01–R16 等骨干/混合探索及 Imp3、Head1–Head5 的匹配、去噪和 Decoder 尝试。它们改变的因子与当前纯 Neck 不同。旧 [V3 审计](reports/v3_prior_runs_audit.md) 写作时尚无四组 V3 结果，当前 `runs/dut_sparse_v3/<实验>/seed0/results.csv` 已各有 150 轮，末轮 Val AP50:95 分别为 GAP 0.65988、HNR 0.65627、PLM 0.65752、BQR 0.65596。需用该套件同协议 E0 解释差值。

## 4. 哪些数字可用于哪个判断

### 骨干与不同 Test 批次

- 用户给出的 4090、640、Test 三数据集宏平均（Det-Fly、NPS-Drones、TIB-Net）：R18 → 纯 Imp1 的 AP50 为 0.9083 → 0.9467，AP75 为 0.4537 → 0.5058，AP50:95 为 0.4923 → 0.5237；分别增加 **3.84、5.21、3.14 个百分点**。DUT 同批给出的 R18 / Imp1 三项为 0.9604 / 0.7960 / 0.7018 与 0.9729 / 0.8265 / 0.7248。以上来自用户汇总，本次没有重新评测三套外部数据。
- 同期 Imp1 的 FP16 b16 约 5.77–5.96 ms/图，R18 为 2.54–2.79；Imp1 的 FP32 b1 约 29.5–30.0 ms，R18 为 19.75–27.04。高分辨率多分支的访存和调度是合理解释，精确瓶颈要用 profiler 证明。
- 早期还有历史 Test 0.966 / 0.816 / 0.707。下方 O–R 的新表基线又变为 **0.9640 / 0.7928 / 0.7025**。现有存档 E0 与这份基线没有建立权重哈希对应。论文不得跨表借用“最佳基线”或拼出增益。

### 两轮 R18 Test 比较

均来自用户各批 Test 表。AP 列给相对同一批基线的差，单位为百分点；耗时列是候选的 ms/图。两批原始基线的 AP75 分别为 0.7961、0.7928，FP16 b16 / FP32 b1 耗时分别为 2.54 / 27.04、1.95 / 23.64。

| 批次 | Neck | ΔAP50 | ΔAP75 | ΔAP50:95 | FP16 b16 / FP32 b1 |
|---|---|---:|---:|---:|---:|
| 第一批 | A | +0.35 | −1.68 | −0.50 | 2.80 / 31.09 |
| 第一批 | B | −0.21 | −2.17 | −1.38 | 2.61 / 27.59 |
| 第一批 | C | +0.27 | −0.72 | −0.57 | 2.22 / 31.83 |
| 第一批 | D | −0.14 | −1.51 | −0.86 | 2.42 / 20.24 |
| 第一批 | E | −0.05 | −1.87 | −0.71 | 2.72 / 28.15 |
| 第二批 | O | −0.29 | −0.56 | −0.26 | 2.04 / 24.31 |
| 第二批 | P | 0.00 | −0.29 | −0.22 | 2.13 / 25.50 |
| 第二批 | Q | +0.10 | +0.49 | −0.03 | 2.07 / 25.29 |
| 第二批 | R | −0.06 | −0.63 | −0.44 | 2.05 / 25.58 |

### 对 Q、R 的实证诊断

完整 Val 为 2,600 张、2,620 个目标。P、Q、R 的 150 轮训练配置已核对。以各自同一份训练好的权重，在推理时旁路新增路径，得到下表；首行用存档 E0。**旁路测的是模型对该路径的依赖，独立机制的训练收益需要从头消融验证。**

| Val 模型 | 完整 AP75 | 完整 AP50:95 | 同一权重旁路新增路径后的 AP50:95 |
|---|---:|---:|---:|
| 存档 E0 | 0.74690 | 0.65712 | — |
| P | 0.74598 | 0.65374 | 0.64185 |
| Q | 0.75239 | 0.65762 | 0.65698 |
| R | 0.74716 | 0.65577 | 0.53236 |

进一步取目标短边 <16 px 的 **1,712 张单目标 Val 图**。按“最终 300 个框中有任意一个 IoU≥0.75 / 最高置信度框 IoU≥0.75”计数，E0 为 **1243 / 1215**，P 为 **1238 / 1202**，Q 为 **1266 / 1232**，R 为 **1268 / 1214**。R 多生成 25 张合格框，最高分命中却少 1 张；Q 多生成 23 张，最高分命中多 17 张。对 Q 仅保留后三条回路、恢复普通上采样，Val AP50:95 为 0.65786，与全开接近。仍不能认定 Q 的 Test AP75 增益来自某一条回路。诊断对象是 **Decoder 最终框**；要研究 Encoder Top300 初始覆盖，必须另取编码器输出。[按尺度诊断、权重哈希与评估口径](reports/neck_v4_dut_diagnosis.md)

O 将一个 P3 4×4 窗口中的响应压成极值减均值，统计量能反映对比度，但无法恢复峰值在窗内的位置；其 P3 边缘支路又在 F4/F5 生成后才注入。P 的固定高频滤波也会响应背景边缘。R 的行列门控和粗网格汇聚可能影响二维细节。以上是由代码得到的**机制假设**；没有固定阈值的逐图误检分类，不能把掉点归咎于某种具体背景。

## 5. 已经踩过的坑，以及以后怎样识别

| 现象 | 本项目中的原因与处理 |
|---|---|
| 同叫 E0，基线数字却不同 | 区分套件、权重路径和划分。早期 `runs/uav_ablation/e0_baseline/seed0` 只有 124 轮；本地 `runs/hrnet_lite_suite/E0_seed0` 是另一份 150 轮存档。用模型名、配置、epoch、seed、权重哈希和 split 共同标识。 |
| 未完成的最好轮次看似优于完整基线 | 早期 TinyV2 四组为 123/120/70/68 轮，还有 Exp31/32 的本地日志为 148/145 轮。先比较同 epoch，再看同一种选权规则。默认 best fitness 综合 AP50 与 AP50:95；最高 AP75 轮未必是 best.pt。 |
| Val 与 Test 混用 | 套件的自动数据解析找不到 Val 时可能回退到 `images/test`；主评测默认 split=test。训练前核对解析出的实际目录，筛选明确传 `--split val`。训练的 `--data` 与统一评测器自行解析的数据根目录也要对齐。 |
| 多设同一个 seed，Decoder 起点仍不同 | O–R 在构建新增层时消耗了不同数量的随机数。分支零初始化只保证该分支初始修正为零。W/X/Y 核对了初始输出和共享 Decoder 权重；Z 删层后通过套件的 DirectP5Trainer 复制配对初始化的 Decoder。绕过训练入口直接跑 Z YAML 会跳过这一对齐。[初始化代码](rtdetr_neck_v6/paired_init.py) |
| “原始学习率”相同，结果仍不可比 | 旧研究包出现过 AMP=false、lrf=1、mosaic=0、warmup=2000；旧 v4 说明也曾列出 warmup=5、mosaic=0。实际 P/Q/R 与当前套件用 warmup=3、mosaic=1。以实际 args.yaml 为准。本 fork 的 trainer 直接把 warmup_epochs 与 batch 索引比较，3.0 对应索引 0–3。 |
| 参数、GFLOPs 减少，FPS 却下降 | A/E 与 Imp1 都提供了反例。动态门控、拼接、重排、池化和高分辨率访存会在融合后继续执行。`model.fuse()` 能折叠 Conv-BN，不能消掉所有算子。4090 上同卡、同软件、同尺寸、独占、交替对照，并同时报告 FP16 b16 与 FP32 b1。b16 的 ms 是每图摊销。 |
| AP50、Recall 或 F1 上升被写成精定位提升 | A/C 提供反例；Q 的 AP75 上升也没有带来 AP50:95 正增益。每个模型的 P/R 取各自平滑 F1 最优阈值。检查 AP75、AP50:95、分尺度覆盖与最高分框；同阈值误检、尺寸误差和中心误差需另算。 |
| 把“去掉会崩”当作创新有效 | R 旁路明显掉点，完整 R 仍落后于存档 E0 的综合 AP。主路和支路可能已经共同适应。原生、完整、同权重关闭、从头训练的单因素方案要明确区分。 |
| 实验结果被覆盖或重复目录被当成不同种子 | 当前套件 `exist_ok=True`。W–Z 的非零种子会追加 `_seedN`；其他套件/系列逐项确认命名。检查已有输出和训练配置后再启动。恢复中断需确认对应 `last.pt`；正式评测通常取 `best.pt`。 |
| 找不到训练脚本或报 `KeyError: ConvNormLayer` | 曾在 Linux 只 fetch 到远端新分支却未切换；也曾从 site-packages 导入官方 Ultralytics。先看 Git HEAD，再打印 `ultralytics.__file__`。从仓库根目录运行，诊断时可临时指定 PYTHONPATH。 |
| 服务器一项一项缺包，误改了本地环境 | 历史出现 cv2、efficientnet_pytorch、pytorch_wavelets、pywt（包名 PyWavelets）、dill、thop。Windows 的默认 Python 一度连 torch 都没有，不能据此判断服务器环境。先确认 `which python`、torch/CUDA 版本和 pip 清单；使用目标 conda 环境和 `python -m pip`。历史 NumPy/OpenCV 降级是一次环境处置，不应照抄到可用环境。 |
| 写了显卡编号却跑错卡 | 正确变量为 `CUDA_VISIBLE_DEVICES`。这个 fork 的 `select_device()` 会根据 `--device` 改写可见卡，照搬其他框架的“外部 N、内部 0”曾引发歧义。统一套件已有配对示例，按同机物理编号设置两处，启动时核对实际 GPU。 |
| 缺初始化权重，或以为全部实验都从零开始 | 某些旧 launcher 默认要求 `weights/rtdetr-r18.pt`，另一些实际记录为 `pretrained=False`。此外 Imp1 YAML 内部的 HRNetStarFast 可独立加载 HRNet 预训练。核查启动日志的加载张量数、来源和路径；在同一骨干内部配对。 |
| 空 GT、多 GT、DN 时出现 GPU/CPU 索引错误 | E11 的 Copy-Paste、O2M 的索引都踩过 CPU 标签与 CUDA 索引混用。逐图覆盖空/非空混合 batch，核对索引 dtype、设备和 DN 正负分组。P2 稀疏采样候选中只让浅层信息进采样支路，保持正常 Decoder 的三尺度和 300 Query。 |
| FP32 前向能跑，AMP 反传却非有限 | 曾见 WCASFP 有限 loss 配非有限梯度、RationalL2Downsample 的 FP16 三次幂溢出、CPU Half 的 grid_sample 问题，以及拆分张量的原地 ReLU6 导致反传失败。检查 unscale 后的梯度、危险算子的 dtype 与运行设备，覆盖真实 loss/backward。 |
| loss 数量级异常、模糊报错掩盖原因 | E4 分类损失曾缺乘 nq，300 Query 时产生约 300 倍尺度偏差；直接构建模型时也出现过缺 `self.nc`。GAP 的验证路径与训练路径不同。Trainer 的通用中文异常可能只是二次包装，先读第一段 traceback、逐损失项和实际调用路径。 |
| 训练能启动，EMA 或保存却失败 | 非叶 Tensor 缓存在模块上会阻断 deepcopy；局部闭包或 RLock 也曾导致 dill 保存失败。临时 hook 用完移除，图缓存及时清理，验证真实 ModelEMA、完整模型保存重载和重载前后输出。TensorBoard tracing / graph 警告与实际训练失败要分别判断；AMP 自检也曾因缺 bus.jpg 报错。 |
| 重参数化验证错、补丁重复注册 | 曾发生不同代 `RepAntiAliasDown` 名称冲突。自定义层须同时检查导出、parse_model、输入通道/层索引、旧 checkpoint 类路径。安装器先读该版 --help 和 dry-run 约定，再看差异；新 YAML 独立命名。部署比较在 eval、FP64、非零可学习分支参数下做，目标 max_diff <1e-4，并测正常 fuse 入口。 |
| Windows/服务器 Git 工作流混淆 | CMD 无法直接执行 PowerShell 的 Get-ChildItem、New-Item。第一次 push 可能需要设置 upstream；提交需配置 Git 身份，可只设本仓库。fetch 成功、随后 pull 遇 TLS 错误时，可 fast-forward 到已获取的远端引用。runs 和权重常被忽略；上传结果时显式选 CSV/YAML/报告，提交前看暂存列表，勿对整个权重目录强制添加。 |

## 6. 给下一位接手者的执行顺序

**先找证据。** 在实际服务器或工作区记录 `git rev-parse HEAD`、工作树状态、数据 YAML 与真实 split、模型名、配置、种子、epoch、best.pt 哈希、环境和设备。分清表中的“已接入、工程通过、已完成一轮训练、三种子验证、目标硬件验收”。查不到服务器结果时标为“本地未见”，不要写成失败或零分。

**再做公平对照。** 优先使用对应骨干已经存在、同协议的基线。在 DUT Val 上对同 epoch 和同选权规则分别比较 AP50、AP75、AP50:95、Small/Medium/Large AP、短边 <16 px 的覆盖与最高分命中。自定义短边分组与 COCO 面积分组分别报告。优先检查 X 的高 IoU 定位和 Z 简化后的精度/延迟交换，再分析 W/Y 的训练期作用。Z 的参数由 R18 19.87M → 18.68M、Imp1 10.52M → 9.47M；本地 Imp1 的 FP32 b1 延迟比为 1.004，速度结论仍待 4090。保留有证据的方案做三个配对种子，再在三个外部数据集检查泛化。论文可先围绕“高分辨率骨干提高微小目标覆盖；Neck 能否将优质候选转化为可靠的高分定位”组织证据。

**最后再启动需要的命令。** 以下在 Linux 仓库根目录运行。训练用同一数据 YAML、640、150 轮、单卡 batch 8 / micro-batch 8、AdamW、lr0=1e-4、lrf=0.1、weight_decay=1e-4、余弦调度、AMP、mosaic=1、close_mosaic=15、seed 0。该入口实际 batch 优先取传入的 micro-batch。第一条训练命令默认只打印参数；用户决定正式运行时才追加 `--execute`。[八条独立单卡命令与多种子输出规则](rtdetr_neck_v6/README.md)

```bash
git status -sb
git log -1 --oneline
PYTHONPATH="$PWD" python -c "import sys, torch, ultralytics; print(sys.executable, torch.__version__, torch.version.cuda, ultralytics.__file__)"
CUDA_VISIBLE_DEVICES=2 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckX_CentroidShift --device 2 --epochs 150 --batch 8 --micro-batch 8 --seed 0
```

有对应权重后再执行 Val 与诊断。统一评测器扫描 `final_model/<Dataset>/<模型>/weights/best.pt`；在多模型筛选时传入逗号分隔的真实目录名。最后一条是配对测速，适合放在空闲的目标 4090 上。

```bash
python RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py --gpus 0 --datasets DUT-Anti-UAV --split val --models R18_NeckX_CentroidShift,Imp1_NeckX_CentroidShift
python rtdetr_neck_v6/eval_localization.py --data dataset/DUT-Anti-UAV.yaml --device 0 --batch 8 --weights final_model/DUT-Anti-UAV/R18_NeckX_CentroidShift/weights/best.pt
CUDA_VISIBLE_DEVICES=0 python rtdetr_neck_v6/verify.py --bench
```

### 可直接复制到新对话

> 请先阅读仓库根目录的 `PROJECT_HANDOFF_ZH.md`，再读 `reports/neck_v4_dut_diagnosis.md` 和 `rtdetr_neck_v6/README.md`。以当前 Git HEAD 和实际训练记录更新状态。我的第一项成果是 HRNetStarFast；现在要筛选在 R18 和纯 Imp1 上都能改善高 IoU 定位、并通过 4090 速度验收的 Neck。先核对已有实验和单卡结果，告诉我哪些机制有证据、哪些应淘汰、哪项最值得补测。保留原始模型、权重和历史结果，不自动启动完整训练，不把 Test 当作调参集。需要我运行实验时，给我每个实验一条可选物理卡号的 Linux 单行命令。

