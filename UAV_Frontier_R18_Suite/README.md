# UAV_Frontier_R18_Suite: 前沿小目标论文融合改进的纯从零 RT-DETR-R18 骨干套件

本套件面向 `DUT-Anti-UAV`（可扩展至 `Det-Fly`、`NPS-Drones`、`TIB-Net`）上的 **100% 纯从零训练（`pretrained=False`，无任何预训练权重、外部教师或额外辅助损失）** 场景，在不改动原生 RT-DETR Neck（`AIFI 1024 + 4x RepC3(n=3)`）与原生三尺度 `RTDETRDecoder`（`[P3/8: 128, P4/16: 256, P5/32: 512]`，`3` 层、`300` 查询）的前提下，统一锁定 `ultralytics/cfg/anti_detr_default.yaml` 纯 FP32 配方并默认跑满 **200 Epochs（`patience=0`）**。

---

## 一、设计动机与仓库实证规律

结合 2024-2026 前沿小目标检测论文与本仓库前期 50+ 组纯从零 R18 实验的横向复盘，我们锁定了三条核心铁律：
1. **保留原生 `3x Conv3x3 + MaxPool2d(3, 2, 1)` Stem**：微小无人机（`4x4 ~ 12x12 px`）在纯从零训练下需要 `MaxPool2d` 保留局部峰值包络；替换 Stem 在本仓库多轮实测中稳定掉点 `-0.7% ~ -1.5%`。
2. **主干坚持 100% 全秩稠密卷积（`groups=1`）**：在小规模数据集（5,200 张训练图）纯从零条件下，窄通道深度可分离卷积或大分组重参数分支缺乏跨通道梯度耦合，导致前期 `Scratch8 / R18Budget8 / DualStream` 停滞在 `val 0.606 ~ 0.651`；而保留全秩稠密 `3x3 BasicBlock` 并重构跨尺度/频谱信息流的 `T1_ContextReturn`（`val 0.6690`）与 `T8_MeanDetail`（`val 0.6662`）显著超越同期原生 R18（`0.6575`）。
3. **重分配 `P5 (Stage 5)` 冗余容量**：原生 R18 在 `P5` 堆叠了 `8.39M`（`42.2%`）参数，但验证集 `99.96%` 的匹配查询来自 `P3`、`0%` 来自 `P5`。将 `P5` 内部宽度重分配为 `256 -> 384 -> 384 -> 512 out`（保持 `512ch` 出口使 Neck/Decoder 结构与初始权重哈希 100% 字节一致），单模块释放 `3.23M` 参数与 `2.58 GFLOPs`，同时支撑全部 7 个前沿改进骨干在部署态下参数量与 GFLOPs 均明显低于原生 R18。

---

## 二、8 组实验矩阵（前沿论文来源与原创改进）

默认排程将 `00_Baseline_R18` 与旗舰主模型 `07_F7_AeroVSetNet` 以及核心单项机制 `F1~F4` 置于前 6 个槽位，在 6 张卡（如 `2,3,4,5,6,7`）上**第一波即可并行拉起主力模型与核心消融**，`F5/F6` 在最先空出的两张卡上自动续接：

| 槽位 | 实验名 | 代号 | 前沿论文来源 | 针对纯从零微小无人机 R18 的原创改进 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | `00_Baseline_R18` | `R18` | RT-DETR-R18 (CVPR 2024) | 逐位等价原生 RT-DETR-R18 纯从零基线（`19.87M / 58.01G`） |
| 2 | `07_F7_AeroVSetNet` | `F7` | **集大成原创主模型** (`F1+F4+F2+F3`) | 融合平滑二进星门 V-Cycle (`P4->P2`) + `TriDRFD` 峰值相位回传 (`P2->P3`) + 平移不变 `IsoHBS` 频谱抑噪 + 零开销全秩 `DenseDEConv` 折叠 |
| 3 | `01_F1_StarVCycle_R18` | `F1` | OverLoCK (CVPR 2025 Oral) + StarNet (CVPR 2024) | 解决 `P2` 语义盲区与 `Nearest(4x)` 块状伪影：用确定性 4x 二进双线性星门调制（`h*(1+0.5*tanh(g))+b`）驱动全秩 `P2_2` 在 `160x160` 精看并回注 `P3/P4` |
| 4 | `02_F2_IsoSET_SpectralR18` | `F2` | SET (CVPR 2025) | 解决 `T8` 的 $2\times 2$ 块状平移敏感性：引入平移不变三频带单位分解（`B_H + B_M + B_L = x`），零直流前景残差送入全秩 `BasicBlock`，平滑抗混叠低频流送入深层，叠加 `P2->P3` 高频子格回注 |
| 5 | `03_F3_DenseDEConv_R18` | `F3` | DEConv (IEEE TIP 2024) | 全秩（`groups=1`）四分支零直流差分重参数卷积（常规 `3x3` + 零直流中心差分 `CDC` + 四向反对称梯度差分 `XDC` + `1x1`），`model.fuse()` 精确折叠为单层标准 `3x3`（部署零额外开销） |
| 6 | `04_F4_DRFD_RemCED_R18` | `F4` | DRFD (IEEE TGRS 2024) + RemDet CED (AAAI 2025) | `P2->P3` 与 `P3->P4` 采用三路互补下采样（`2x2` 子格相位 + `MaxPool` 峰值包络 + `3x3` 邻域连续性）与星门通道混合，MACs 减半同时防止极小目标幅值衰减 |
| 7 | `05_F5_FDConv_FreqBand_R18` | `F5` | FDConv (CVPR 2025) + FADC (CVPR 2024) | 无 `cuFFT` 确定性纯空域三频带动态调制（`SpatialFBM`），依据局部中/高频能量自适应抑制天空直流与高频树叶杂波 |
| 8 | `06_F6_SCSA_LWGA_R18` | `F6` | LWGANet (AAAI 2026 Oral) + SCSA (2025) | `P3/P4` 半宽稠密双尺度分组残差 + 1D 水平/垂直多尺度条带协同注意力（`SMSA+PCSA`），定向抑制天际线、楼宇边缘等一维背景虚警 |

---

## 三、自检、门禁、6 卡 / 8 卡 200 轮训练与评测指令

### 1. 单元测试与零训练配对速度门禁
```bash
python -m unittest UAV_Frontier_R18_Suite.test_suite -v
python -u UAV_Frontier_R18_Suite/speed_gate.py --device 2 --warmup 10 --iters 20 --rounds 3
```

### 2. 服务器 6 卡（`2,3,4,5,6,7`）一键 200 轮训练
- **全量 8 组自动 `6 + 2` 排队（推荐，绝不触碰 `0,1` 卡）**：
```bash
GPUS=2,3,4,5,6,7 EPOCHS=200 DATA=dataset/DUT-Anti-UAV.yaml bash UAV_Frontier_R18_Suite/launch_8.sh
```
- **仅跑第一波 6 组（`00, F7, F1, F2, F3, F4`，一轮跑完无需第二波等待）**：
```bash
GPUS=2,3,4,5,6,7 EPOCHS=200 ONLY=wave6 DATA=dataset/DUT-Anti-UAV.yaml bash UAV_Frontier_R18_Suite/launch_8.sh
```

### 3. 200 轮训练完成后的统一同卡评测（先 `val` 选型，后 `test` 报告）
```bash
python -u UAV_Frontier_R18_Suite/evaluate.py --data dataset/DUT-Anti-UAV.yaml --device 2 --epochs 200 --split val
python -u UAV_Frontier_R18_Suite/evaluate.py --data dataset/DUT-Anti-UAV.yaml --device 2 --epochs 200 --split test
```
