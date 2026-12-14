# UAV_R18_DualStream_Suite: 面向微小无人机检测的 RT-DETR 2x2x2 全因子消融套件

本套件围绕 `DUT-Anti-UAV`（可扩展至 `Det-Fly`、`NPS-Drones`、`TIB-Net`）上的 **100% 纯从零训练（无任何预训练权重、外部数据或外部教师）** 路线，在不修改原生 RT-DETR Neck（`AIFI 1024 + 4x RepC3(n=3)`）、原生三尺度 `RTDETRDecoder`（`3` 层、`300` 查询）以及严格锁定 `ultralytics/cfg/anti_detr_default.yaml` 优化与数据增强参数（统一跑满 `200 Epochs, patience=0`）的前提下，采用 **相位对齐（`P`）、非对称无人机双流骨干（`D`）、训练期 `P2` 浅层辅助监督（`A`）** 三个正交二值开关构建完整的 **`2 x 2 x 2 = 8` 组严格因果消融实验**。

---

## 一、实证归因基础（2,600 张验证集 TIDE / Oracle 与五分支梯度审计）

通过 `UAV_R18_DualStream_Suite/diagnose_checkpoint.py` 对已有 150 轮权重在 `DUT-Anti-UAV val`（2,600 图，2,620 个实例）上的定量分解：

1. **梯度反传核查（纠偏假设）**：
   - `RTDETRDetectionModel` 的 `Encoder` 顶层辅助损失（`L_enc`）不经过 `refer_bbox.detach()`，在初始阶段贡献到达 `Stage2 (P2)` 总梯度范数的 `90.7%`（`1816.2 / 2003.3`）；去掉查询 `detach()` 仅使 `P2` 梯度范数变为 `1.41` 倍。
   - `P2 (160x160)` 与 `P3 (80x80)` 全图 `100%` 空间位置均有非零梯度；收敛后 `74.4%` 的 `P2` 梯度能量集中在前景框内，`25.1%` 集中在紧邻环带，**不存在所谓按面积比例推导的“99.8% 零梯度饥饿”**。
   - 真正限制浅层高分辨率特征表达的是 **`Stride-8 (80x80)` 串行下采样的雅可比秩瓶颈**：原生 R18 中 `P2` 无任何跨层直连通路，所有反传至 `P2` 的梯度均经过 `Stage3[0]` 步长 2 卷积低通投影，导致 `Stride-4` 亚网格高频边界信息缺乏满秩监督与前向保真出口。
2. **定位误差与 TIDE / Oracle 分解**：
   - **查询尺度来源**：R18 中 **`2536 / 2537`（`99.96%`）** 的匹配正样本查询源自 `P3 (80x80)`，`P4` 仅 `1` 个，`P5` 为 `0` 个（而原生 R18 在 `P5` 堆叠了 `8.39M / 42.2%` 的整网参数）。
   - **TIDE 与 Oracle 反事实增益（验证集 `mAP50:95` 基线 `0.6508`）**：
     - `TIDE-Dupe`：`-0.17 pp`；`TIDE-Miss`：`+0.29 pp`；`TIDE-Bkg`（背景杂波误检）：`+1.35 pp`（`AP50` 上为 `+1.96 pp`）；
     - `Oracle-Center`（仅将中心替换为真值）：**`+5.04 pp`**（`AP75 +5.32 pp`）；
     - `Oracle-WH`（仅将宽高替换为真值）：**`+10.70 pp`**（`AP75 +12.10 pp`，`AP85 +23.13 pp`）——**边界尺度扩散误差是中心误差的 `2.12` 倍**；
     - `Oracle-Box`（总定位误差上限）：**`+31.63 pp`**。
   - **有符号四边扩张与右下偏移**：R18 预测框呈系统性向外膨胀（`dw` 均值 `+0.38 px`，`dh` 均值 `+0.51 px`），且右/下边外扩（`+0.22 / +0.37 px`）大于左/上边（`-0.16 / -0.14 px`）；同时 `Decoder` 第 1->2 层平均匹配 `IoU` 仅提升 `+0.0007`（`0.8296 -> 0.8303`），证明边界信息上限在进入解码器前的 `P3` 特征上已基本固化。

---

## 二、三项正交机制的数学与结构设计

### 1. 开关 `P`：多速率二进网格空间相位对齐（`phase`）
- **下采样捷径零相位对齐**：原生 ResNet-D 下采样主支路 `Conv3x3(s=2, p=1)` 采样中心位于二进网格 $(2i, 2j)$，而捷径 `AvgPool2d(2, 2, 0)` 平均 $\{2i, 2i+1\} \times \{2j, 2j+1\}$，一阶空间矩（质心）偏移至 $(2i+0.5, 2j+0.5)$。开启 `P` 时统一替换为 `AvgPool2d(3, 2, 1, count_include_pad=False)`，冲激响应一阶矩严格位于 $(2i, 2j)$，新增 `0` 参数、`0` GFLOPs。
- **跨尺度二进晶格确定性插值**：在卷积晶格 $x_k(p) = 2^k p$ 上，`nearest` 上采样对奇子格引入 $-0.5$ 网格相位偏移，常规 `bilinear(align_corners=False)` 按像素框中心 $2^k(p+0.5)$ 建模亦存在半步偏移。开启 `P` 时（当 `D=1` 存在跨尺度上采样），采用纯张量算术实现的二进晶格线性插值 `dyadic_upsample_2x`：偶点 $\tilde{U}[2p] = X[p]$ 零模糊精确重合，奇中点 $\tilde{U}[2p+1] = \frac{1}{2}(X[p] + X[\min(p+1, N-1)])$，CUDA 反向传播 100% 确定性且 `0` 参数开销。

### 2. 开关 `D`：非对称无人机高低分辨率双流骨干（`dual`）
- **P5 容量重分配**：保持原生 `MaxPool` Stem 与 `P3(128) / P4(256) / P5(512)` 出口接口不变，仅将 `P5` 第二个 `BasicBlock` 内部隐藏宽度由 `512` 收缩为 `256`（释放 `2.36M` 参数与 `1.89 GFLOPs`），用于支撑 `Stride-4` 窄高分流。
- **窄通道 `Stride-4` 驻留流与无人机物理对比度混合（`UAVContrastMix -> UAVResBlock`，`32ch @ 160x160`）**：
  训练期在 $5 \times 5$ 支撑域上并行提取四路物理互补特征并各自独立 `BN` 归一化：
  1. `3x3` 局部核心深度卷积（局部表观纹理）；
  2. 零直流点目标对比核 $K_{\text{pt}} = \delta_{0,0} - \frac{1}{9}\mathbf{1}_{3\times 3}$（$\sum K_{\text{pt}} = 0$，针对 `< 8 px` 远距点状无人机）；
  3. 零直流外环局部对比核 $K_{\text{ann}} = \frac{1}{9}\mathbf{1}_{3\times 3} - \frac{1}{16}(\mathbf{1}_{5\times 5} - \mathbf{1}_{3\times 3})$（$\sum K_{\text{ann}} = 0$，计算内 `3x3` 机身均值减去外围 16 邻域天空环均值，消除均匀云层/天空背景且避免 `8-20 px` 无人机机身自抵消）；
  4. `1x5 + 5x1` 正交条带深度卷积（显式捕获固定翼翼展与多旋翼机臂的水平/垂直延展尺度）。
  部署时通过 `switch_to_deploy()` 将四路线性分支精确代数折叠为 **单层 `5x5` 深度卷积 + `1x1` 点卷积**（数值误差 `< 1e-5`）。
- **级联跨尺度语义残差回注与相位保持子格读出（`SubCellPhaseReadout`）**：
  建立 $P_4 \xrightarrow{2\times} P_3 \xrightarrow{2\times} H$ 级联语义残差反馈，抑制大范围结构化背景杂波；末端通过 `pixel_unshuffle(r=2)` + `1x1 ConvNorm` 将 $2 \times 2$ 子像素相位完整读出并残差注入 $P_3$，部署时精确代数折叠为单层 `Conv2d(32, 128, k=2, s=2)`，推理期零 `pixel_unshuffle` 重排开销。

### 3. 开关 `A`：训练期 `P2` 浅层辅助监督（`aux`）
- 仅使用训练批次原有 GT 标注，在 `Stride-4 (160x160)` 特征上监督：
  1. CenterNet 式尺度自适应高斯中心热力图（Penalty-Reduced Focal Loss）；
  2. 峰值网格连续亚像素中心偏移 $\mathbf{o}^* = \mathbf{c}/4 - \lfloor \mathbf{c}/4 \rfloor - 0.5$（`L1` 损失）；
  3. 基于平滑正距离 $\hat{\mathbf{d}} = \text{softplus}(\mathbf{z}) + 0.05$ 的四边边界回归，采用感受野尺度加权 $w_k = [1 + (\max(w_k, h_k)/48)^2]^{-1}$ 下的 **`GIoU + 0.5 * Log-L1`** 联合损失。
- 辅助预测绝不进入主推理路径；在 `fork_rng` 下独立初始化，不扰动主干与检测头初始权重；部署时由 `switch_to_deploy()` / `model.fuse()` **物理删除**，删除前后主检测输出逐位完全一致（`torch.equal`）。

---

## 三、8 组 2x2x2 全因子消融矩阵与逐阶段开销拆解

| GPU | 实验名 | 代号 | `P` 相位对齐 | `D` 双流骨干 | `A` P2辅助监督 | 训练参数 (M) | 部署参数 (M) | 部署 GFLOPs |
|---:|---|---|:---:|:---:|:---:|---:|---:|---:|
| 0 | `F000_Baseline_R18` | `V000` | 关 | 关 | 关 | 20.0830 | **19.8730** | **58.0129** |
| 1 | `F100_Phase` | `VP00` | 开 | 关 | 关 | 20.0830 | **19.8730** | **58.0129** |
| 2 | `F010_Dual` | `V0D0` | 关 | 开 | 关 | 17.8016 | **17.5914** | **57.7278** |
| 3 | `F110_Phase_Dual` | `VPD0` | 开 | 开 | 关 | 17.8016 | **17.5914** | **57.7278** |
| 4 | `F001_Aux` | `V00A` | 关 | 关 | 开 | 20.1018 | **19.8730** | **58.0129** |
| 5 | `F101_Phase_Aux` | `VP0A` | 开 | 关 | 开 | 20.1018 | **19.8730** | **58.0129** |
| 6 | `F011_Dual_Aux` | `V0DA` | 关 | 开 | 开 | 17.8111 | **17.5914** | **57.7278** |
| 7 | `F111_Phase_Dual_Aux` | `VPDA` | 开 | 开 | 开 | 17.8111 | **17.5914** | **57.7278** |

### 部署态逐阶段参数与计算量对比（`torch.utils.flop_counter`, `640x640`）

| 阶段 / 子模块 | `F000_Baseline_R18` (`D=0`) | `F010/F110/F011/F111` (`D=1`) | 差值 |
|---|---:|---:|---:|
| `Stem (0..3)` | 0.0286M / 5.8393G | 0.0286M / 5.8393G | 0 / 0 |
| `Stage2 P2 (160x160, 64ch)` | 0.1519M / 7.7595G | 0.1519M / 7.7595G | 0 / 0 |
| `Stage3 P3 (80x80, 128ch)` | 0.5249M / 6.7109G | 0.5249M / 6.7109G | 0 / 0 |
| `Stage4 P4 (40x40, 256ch)` | 2.0984M / 6.7109G | 2.0984M / 6.7109G | 0 / 0 |
| `Stage5 P5 (20x20, 512ch out)` | 8.3912M / 6.7109G | 6.0316M / 4.8234G | -2.3596M / -1.8875G |
| `hr.entry + block1 + block2 (@160)` | - | 0.0244M / 1.2353G | +0.0244M / +1.2353G |
| `hr.sem_4to3 + sem_3toh` | - | 0.0370M / 0.1573G | +0.0370M / +0.1573G |
| `hr.readout (S2D 2x2 s=2 @80)` | - | 0.0165M / 0.2097G | +0.0165M / +0.2097G |
| **Backbone 合计** | **11.1950M / 33.7314G** | **8.9134M / 33.4463G** | **-2.2817M / -0.2851G** |
| `Native Neck (AIFI + CCFM)` | 4.7601M / 16.2727G | 4.7601M / 16.2727G | 0 / 0 |
| `Native RTDETRDecoder (3L, 300Q)` | 3.9179M / 8.0089G | 3.9179M / 8.0089G | 0 / 0 |
| **整机部署合计** | **19.8730M / 58.0129G** | **17.5914M / 57.7278G** | **-2.2817M / -0.2851G** |

---

## 四、自检、门禁、八卡训练与评测指令

### 1. 单元测试、零训练速度复杂度门禁与两轮冒烟测试
```bash
python -m unittest UAV_R18_DualStream_Suite.test_suite -v
python -u UAV_R18_DualStream_Suite/speed_gate.py --device 0 --warmup 12 --iters 25 --rounds 4
python -u UAV_R18_DualStream_Suite/train_queue.py --gpus 0 --only all --data dataset/DUT-Anti-UAV.yaml --smoke --execute
python -u UAV_R18_DualStream_Suite/evaluate.py --smoke --device 0 --warmup 2 --iters 3 --rounds 2
```

### 2. 服务器 8 卡非 DDP 一键后台训练（200 Epochs，严格锁定 `anti_detr_default.yaml`）
```bash
GPUS=0,1,2,3,4,5,6,7 DATA=dataset/DUT-Anti-UAV.yaml bash UAV_R18_DualStream_Suite/launch_8.sh
```
（默认 `EPOCHS=200`；若需指定部分空闲卡自动排队，例如 `GPUS=0,2,3,4,5,6,7`，直接修改 `GPUS=` 即可；如需归档旧目录重跑，末尾追加 `--force-restart`。）

### 3. 验证集筛选、因子主效应/交互效应分解与独立测试集报告
严格先在 `val` 上完成模型与因子评估（输出标准 11 列表、逐档 `AP50..AP95` 及 `2x2x2` Yates 主效应/交互效应表），选定方案后再在 `test` 及跨数据集上做最终泛化验证：
```bash
python -u UAV_R18_DualStream_Suite/evaluate.py --data dataset/DUT-Anti-UAV.yaml --device 0 --split val
python -u UAV_R18_DualStream_Suite/evaluate.py --data dataset/DUT-Anti-UAV.yaml --device 0 --split test
```

### 4. 对任意训练完成权重运行定位误差分解与 TIDE / Oracle 诊断
```bash
python -u UAV_R18_DualStream_Suite/diagnose_checkpoint.py \
  --weights Final_UAV_R18_DualStream/DUT-Anti-UAV/F111_Phase_Dual_Aux/weights/best.pt \
  --data dataset/DUT-Anti-UAV.yaml --split val --device 0 \
  --out Final_UAV_R18_DualStream/DUT-Anti-UAV/_diagnostics/F111_val_diag.json
```
