# 11 最终优先级推荐与实验推进决策树

---

## 一、Top-3 综合首选推荐排序（理论机制与静态验证双重支撑）

在严格遵循 `HRNetStarFast + RTDETRDecoder` 不可改动基线（固有下界 `6.78M / 42.31 GFLOPs`）的前提下，本轮五套方案已**全部达成且优于阶段压缩指标**（总参数 `7.30—7.64M ≤ 8.8M`、总算力 `43.87—44.39 GFLOPs ≤ 45.0`、`Neck ≤ 2.08 GFLOPs ≤ 2.2`、`RW_B1` 降低 `83%—88%`、Deploy `FP64` 相对误差 $< 5 \times 10^{-15}$）。结合不同研究重点，建议按如下顺位投入 RTX 4090 / A30 实验验证：

### 🥇 第一推荐（论文主力精度+速度全能首选）：`NeckH (PALP-Neck)`
- **CPU 实测静态指标**：部署参数 **`7.58M`**（Neck `0.81M`）、全网算力 **`44.32 GFLOPs`**（Neck `2.01`，降幅 `84.0%`）、Neck 模块全系列最少仅 **`57` 个**（比 `Exp27` 少 39.4%，比 `Neck E` 少 63.0%）、`RW_B1 = 83.57 MB`（降幅 `86.8%`）、`Rel64 = 2.79e-15`。
- **入选第一顺位理由**：
  1. **直接切中极微小目标 `AP75` 核心物理矛盾**：针对 `6×6` px 目标 `<= 0.445 px` 的亚像素敏感阈值，以无平滑 `L3` 拉普拉斯细节带直通与静态可折叠 `4×4` 多相转置卷积替代 `Nearest + RepC3(3×3)` 与 `grid_sample`；
  2. **部署最纯净**：100% 静态重参数化为常规卷积与分组转置卷积，无需任何动态非规则内存操作，最容易同时收获 `TIB-Net / DUT-Anti-UAV` 上的 `AP75` 优势与 `TensorRT FP16` 端到端低延迟。

### 🥈 第二推荐（最强协同机理与抗动态杂波首选）：`NeckG (COSI-Neck)`
- **CPU 实测静态指标**：部署参数 **`7.64M`**（Neck `0.86M`）、全网算力 **`44.35 GFLOPs`**（Neck `2.05`，降幅 `83.7%`）、Neck 模块 **`76` 个**、`RW_B1 = 107.59 MB`（降幅 `83.0%`）、分群正交残余 $|\langle \mathbf{R}_\perp, \mathbf{X}_a \rangle|_{\max} = \mathbf{5.482 \times 10^{-7}}$、`Rel64 = 2.73e-15`。
- **入选第二顺位理由**：
  1. **SCI 论文理论创新天花板最高**：与 `HRNetStarFast` Backbone 内部 6 轮跨尺度交互产生严密的“提出问题—线性代数分离”闭环故事；
  2. **专治 `Det-Fly` 空对空负迁移痛点**：有望从数学根源抑制跨尺度共有山林/云层背景干扰的重复放大，最适合重点验证与 `HRNetStarFast` 的**正向交叉交互效应 $\Delta_{\text{inter}}$**。

### 🥉 第三推荐（工业极限吞吐与部署零障碍基准）：`NeckJ (HF-RepNeck)`
- **CPU 实测静态指标**：部署参数 **`7.42M`**（Neck `0.64M`）、全网算力 **`44.25 GFLOPs`**（Neck `1.95`，降幅 `84.5%`）、Neck 模块 **`66` 个**、`RW_B1 = 96.26 MB`（降幅 `84.8%`）、训练 `7.60M` 无损坍缩至部署 `7.42M`、`Rel64 = 2.51e-15`。
- **入选第三顺位理由**：
  1. **RTX 4090 / A30 真实推理最稳健保障**：利用上采样通道线性交换律将缩放权重全部吸收回前置 `1×1` 卷积，再以 `3×3 + 1×3 + 3×1 + 1×1 + ID_BN` 五分支训练折叠成单层标准 `3×3` 卷积，配合 `50%` 单头部分注意力彻底摆脱 `Launch-Bound` 与 `Memory-Bound`。

---

## 二、补充定位建议：`NeckI` 与 `NeckF` 的高价值使用方式

1. **`NeckI (SMEC-Neck)`（全系列最小 `7.30M / 43.87 GF`、`Neck 0.52M / 1.56 GF`）**：
   - 若实机消融确认 `NPS-Drones` 上的 `810` 张纯背景误检（`BG-FPR`）是制约系统落地的主要瓶颈，应立即把 `NeckI` 升级为 **`#2`** 主候选测试；
   - **独立插件迁移价值**：其核心单点组件 `SoftSNREnergyCalibrator` 可零改造插拔进 `NeckH` 或 `NeckG` 的输出端口，作为 `Neck + SoftSNR` 的最终集成升级点（属于二次消融）。
2. **`NeckF (SPC-Neck)`（全系列最低 `RW_B1 = 75.95 MB`、Depth=1 并发图）**：
   - 极佳的拓扑消融对照方案，建议在验证阶段用以回答“脱离传统 `FPN+PAN` 串联循环后仅依赖一跳全尺度直连 DAG 能走到什么水平”。

---

## 三、关联在训 `Neck A—E` 实验结果的动态推进决策树

```mermaid
flowchart TD
    Start["汇总正在运行/即将完成的<br/>Exp27, Exp28 及 Neck A—E 结果"] --> Check1{"瓶颈诊断 1:<br/>Neck A/E 是否虽降GFLOPs<br/>但 RTX 4090 FPS 仍然极慢?<br/>(验证 138/154碎片化瓶颈)"}
    Check1 -->|是| Act1["立即在 DUT + Det-Fly 优先启动:<br/>1. SlimNative (128ch对照)<br/>2. NeckH (57 Mods) & NeckJ (66 Mods)"]
    Check1 -->|否| Check2{"瓶颈诊断 2:<br/>Neck C (DySample) 是否<br/>大幅拉升 AP75 但破坏部署速率?"}

    Check2 -->|是| Act2["首选 NeckH (PALP-Neck):<br/>无 grid_sample 多相转置 +<br/>L3 直通复现并超越 AP75 收益"]
    Check2 -->|否| Check3{"瓶颈诊断 3:<br/>Det-Fly 空对空 AP75 是否依然掉点,<br/>且 NPS-Drones 纯空白误检偏高?"}

    Check3 -->|是| Act3["并行启动:<br/>NeckG (COSI-Neck 正交抑杂波) +<br/>NeckI (SMEC-Neck 软SNR压虚警)"]
    Check3 -->|否| Act4["全量对比 Top-3 (NeckH, G, J) + NeckF<br/>与双主干 (R18 / HRNetStarFast) 14模型矩阵"]

    Act1 --> Final["基于 4 数据集与 TensorRT FPS 实测:<br/>锁定 1 套旗舰架构进论文正文<br/>+ 若需 <40 GFLOPs 则扩展联动 Exp12 主干"]
    Act2 --> Final
    Act3 --> Final
    Act4 --> Final
```
