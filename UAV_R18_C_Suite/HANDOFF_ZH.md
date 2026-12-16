# 给下一位骨干设计 Agent 的交接说明

2026-12-14 · [项目分支](https://github.com/lishun-lishun/RTDETR-main/tree/codex/uav-research-integration) · 本地核对的基准提交 `9f436a0`。C 系列为本地新增。先读本文件、[逐项 Val 台账](HISTORY_ZH.md) 与 [65 份训练记录索引](history.csv)。仓库根目录的早期交接文档还在讨论预训练 HRNet 和旧 AMP 配方，不能沿用到这一轮。

## 任务

请面向 DUT-Anti-UAV 设计和实现几套独立的 RT-DETR 骨干。研究问题是没有外部初始化时，如何在 R18 的计算预算内提高微小目标定位精度。先读已有实现，逐个写出与最接近旧方案的区别、可证伪假设和对照。优先做能区分失败原因的实验。不要把不同机制一次叠加，也不要把已有算法重新命名后宣称原创。

### 为何改方向

以下结果来自项目负责人提供的同轮 150 epoch DUT test 对照，数值保留原表精度。

| 模型 | 初始化 | AP50 | AP75 | AP50:95 | val 推理 ms |
|---|---|---:|---:|---:|---:|
| RT-DETR-R18 | 随机 | 0.968 | 0.789 | 0.705 | 3.8 |
| HRNet-W18 | IN1k | 0.976 | 0.854 | 0.741 | 6.3 |
| HRNet-W18 | 随机 | 0.954 | 0.756 | 0.672 | 6.2 |
| B4 FullStage1 S3 | Stage 1 预训练 | 0.972 | 0.823 | 0.726 | 4.4 |
| B4 FullStage1 S3 | 随机 | 0.965 | 0.782 | 0.699 | 4.4 |

去掉初始化后，HRNet、B4 分别下降 6.9、2.7 个百分点，低于随机 R18 3.3、0.6 个百分点。该对照支持“这两款结构在当前配方下对初始化敏感”。不能由此判定所有多分支网络都不适合小数据，也不能把精度下降单独归因于某个瓶颈块。HRNet 和 B4 的 300 轮训练没有提供可核验的最终结果。若研究延长训练的影响，还需 300 轮同配方 R18。

0.741 是预训练挑战参照。每轮的主要比较对象为同批、同设备、相同训练预算的随机 R18。先验证能否稳定超过它。不同批次的 AP 和吞吐不能混算成一组消融。Val 推理耗时与合成输入纯 forward 耗时分别报告。

## 已试过的方案

下列 test 数值来自项目负责人回传。Val 来自本地 CSV。未收齐结果的方案单列。除非注明，精度指 mAP50:95。

### 一、HRNet 路线有收益，也有混杂因素

- 旧组 Baseline_R18 0.7023、Baseline_HRNet 0.7381、Imp1 HRNetStarFast 0.7265。Imp1 仅 10.52 M，但同组 FP16 b16 为 5.90 ms，比 R18 的 2.85 ms 慢。三项组合 Full V2 降到 0.7210。不能把旧组与后来的纯 FP32 同表归因。
- 原始 Exp31 使用 StarFast、HiLoHaar 与 Inner-GIoU/NWD。Exp32 另有 RepStarFast。见 [原有训练入口](../RTDETR_Exp28_Plus/train_exp28_plus.py)。后续同名骨干可能搭配原生 Neck，需逐个核实模型 YAML 和 loss 注入。Exp32_N55 0.7170、Exp32_Band_N55 0.7241、Band_N58_Control 0.7151（81 轮），这些是多因素组合。
- AutoPath L2 的 Exp32 / HRNet 为 0.7245 / 0.7284，V2 为 0.7228 / 0.7330，V3 为 0.7307 / 0.7292。V3 Exp32 仍保留 63/63 节点和 25/26 条路径，不能据此声称大幅剪枝。旧 HRNet Lite、PruneS4、PConvRep、FastHR、StarHR、RepGhost、UltraLite、SFGD 及 Exp30–32 的 Val 明细见台账。
- 同组 S1 DenseBase 0.706，S2 DirectP2Fold 0.712，S3 SemGateP2Fold 0.712。S3 的 AP75 从 S2 的 0.805 提到 0.815，总 AP 持平。B5 Stage2BiFold 0.715，B6 FoveaFold 0.718，B7 PolyPhaseRep 0.708，B8 ISTARPCA 0.713，B9 UAVHGNetv2 0.711，B10 RepFreqStar 0.714。除明确标注的 Scratch 对照外，以上 S/B 组都用了部分预训练，P2 回注的收益需要重新验证。
- Q1 SHF 0.7139，Q3 IsoDoG 0.7147，Q4 RepHMSK 0.7146，Q5 AsymTDG 0.7134，Q6 DualMacroMicro 0.7076，Q7 SubGridCoord 0.7141，Q8 AeroApex 0.7126。Q2 SPDWave 缺回传。Q3 日志 279 轮，与 150 轮的其余组不可直接排名。Q4 的 AP75 为 0.8175，有保留价值。Q 系列 YAML 存在预训练开关，不能把它们全标成随机初始化。

### 二、随机初始化下的完整结果

| 实验 | 已试机制 | Test AP75 | Test AP50:95 | 建议 |
|---|---|---:|---:|---|
| A1 EarlyBranch | 提前分出 P4 | 0.7966 | 0.7062 | 留作 A2–4 内部对照 |
| A2 DetailRelay | 从 P2 重排细节 | 0.7933 | 0.7061 | Val 峰值最高，测试接近 A1 |
| A3 SemanticRelay | P4 语义回送 P3 | 0.8115 | 0.7090 | 保留定位线索 |
| A4 BidirectionalExchange | 同时回送两路 | 0.7984 | 0.7043 | 召回较好，未保住 A3 的 AP75 |
| A5 PhaseSelective | P3 捷径分组采样 | 0.7910 | 0.6997 | 暂停照搬 |
| A6 CenterAligned | 修改捷径池化窗口 | 0.8015 | 0.7067 | 增益有限 |
| A7 PolarityPreserving | Stem 正负配对 | 0.7893 | 0.7021 | 暂停照搬 |
| A8 DirectionalRep | 下采样方向重参数化 | 0.7943 | 0.7085 | 保留作低开销对照 |

A3 比 A1 高 0.28 个百分点，A4 比 A3 低 0.47 个百分点。该组没有配对 R18，不能把与历史 0.705 的差值当作同批净收益。A1–A8 的最优 Val 均出现在 149 或 150 轮，建议复核训练时长，但不要悄悄延长新模型的训练。

R18Budget8 的 RootResD、HRDoG、PinwheelPSF、WTConv、PKI、OverLoCK、HRBridge、SubPixelCentroid 已各跑完 150 轮。Val 峰值为 0.64548–0.65151，低于另批 A 系列的 0.65451–0.66087。缺配对 R18 和正式 test，暂不复刻这些改动。见 [八组逐项数值](HISTORY_ZH.md#final_uav_r18budget8)。

### 三、未完成或缺少结果

- `Final_UAV_Scratch_8` 的 CompactResNet、Z1 DetailBridge、Z2 IsoFold、Z3 NullSpace、Z4 ScaleShare、Z5 DualDepth、无约束 Bridge 在第 89–98 轮均值落后同批 R18 2.61–4.14 个百分点。优先避免大幅减容和直接叠加折叠模块。
- `Final_UAV_Scratch8` 是另一套实验。第 63–72 轮均值相对同批 R18 的差值依次为 SRD −1.70、DoGCSC −0.04、DenseAgg −2.47、WPD −3.18、AsymCoupled −1.90、OrthoStar −2.13、CFARContext −1.91 个百分点。DoGCSC 几乎持平。这批本地 R18 记录到第 94 轮，服务器后续进度未知。
- Geometry 的 K01 LatePyramid、K02 MeanConsistent、K03 Bipolar、K04 RevStage、K05 Covariance 第 58–67 轮均值落后同批 R18 0.18–0.68 个百分点。K06 ScaleCommutator、K07 MomentAligned、K08 Transport 缺完整数据。另批 WaveHRRep、LiteHRDual、LCHP 仅 25–27 轮，不能判定最终表现。
- T1 上下文回流、T2 深层优先、T3 子像素读出、T4 同步交换及三组方向消融、T5 深度树、T6 池化前旁路、T7 独立尺度、T8 均值与细节分流均已有实现。尚无本轮完整成绩。另有本地 DualStream 的相位、双流和辅助分支组合，以及 OnDemand、Demand Fusion、Spatial Backbone 和 R18 IDRealloc 代码。实现存在不等于验证过失败，排重前先看源码。

## 新设计的约束和验收

1. 从零训练，禁止 checkpoint、HRNet Stem、预训练教师或蒸馏。模型构造器和 YAML 都检查，单独设置训练器 pretrained=False 不足以排除骨干内部加载。
2. 严格保持原生 Neck、Decoder、匹配器和损失。640 输入只输出 P3/P4/P5，分辨率 80/40/20，通道 128/256/512。AIFI 1024，四个 RepC3 各 3 块，300 queries。共用未训练的随机后端初值并核对哈希。
3. 复用 [统一训练器](../UAV_Scratch_8_Suite/train_single_exp.py)，150 轮、真实 batch 8、640、AdamW、lr0=1e-4、lrf=1、β₁=0.9、warmup 2000 次迭代、seed=0。AMP、TF32、cos_lr、mosaic、mixup 均关闭。原始配方见 [YAML](../ultralytics/cfg/anti_detr_default.yaml)。
4. 本轮先跑 R18 与 C1–C3，详见 [实现和命令](README.md)。C1 研究各级残差累加后能否保留负值，区别于 A7 的 Stem 通道配对。C2 把主路降采样延后一层，区别于 A5/A6 的捷径改动。C3 用局部与空洞卷积交替扩大上下文，保留串行主路。三者均为待检验假设，不能声称已证明创新性。
5. 在同一张空闲 4090 上复核融合后 FP16 b16 和 FP32 b1。优先测试两项延迟都不超过配对 R18 的 1.05 倍者。先比较 Val AP50:95、AP75 和按目标短边分组的召回，冻结候选后再测 test。筛选后对候选与 R18 补做相同随机种子组，记录均值和波动。若差异小于波动，保留阴性结论。当前仅有单种子历史数据。
