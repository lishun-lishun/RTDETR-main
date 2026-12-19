# RGC_ODP_Suite：区域场景全局校准主干（RGC-R18）+ 正交双路保秩颈部（ODP-CCFM）

本套件面向 `DUT-Anti-UAV`（兼容后续 `Det-Fly / NPS-Drones / TIB-Net` 泛化验证）在 **OneWarp 锁定新基线**（同时兼容 `native` 原生训练对照）上的 **Backbone + Neck 协同结构创新**。全程严格采用纯从零训练配方（`pretrained=False`、纯 `FP32`、`batch=8`、`imgsz=640`、开启确定性与 EMA），零修改原生 `ultralytics/` 代码，与 `OneWarp` 及 `PhaseFDR_Suite (PSD + FDR/LQE)` 完全正交。

---

## 一、实证因果依据（`E0` 与 `B1` 双模型全量 `val` 2,600 图复现，零 `test` 接触）

1. **主干远端高秩场景盲区（`RGC-R18` 依据）**：
   - `S4 (40×40, 256ch)` 拥有全网最高有效特征秩（`E0: 38.8` / `B1: 52.8`）。在 1,597 张 `<16 px` 验证图上，抹除目标局部 `80×80 px` 的 `S4` 仅使 `AP50:95` 微降 `-0.17 / -0.84`，而**抹除 `>80 px` 远端场景区域的 `S4` 则导致 `AP50:95` 暴跌 `-3.06 / -5.14`（`AP50` 跌 `-4.02 / -5.32`）**。
   - 原生 R18 在 `S3 / S4` 仅有局部 `3×3` 块，远端 `S4` 语境被迫绕道 `S5 -> Layer 8` 才能进 `AIFI`，而在 `Layer 8` 有效秩被压缩约 **78%**（跌至 `10.1 / 10.7`）；同时原生 `Layer 3 MaxPool(3,2,1)` 实测为 `<8 px` 目标提供了 **`+152%`** 的峰值对比度提升，绝不能移除。
2. **颈部记忆特征秩坍缩（`ODP-CCFM` 依据）**：
   - 原生 `CCFM` 的 `RepC3[256, 0.5]` 无跨块侧向残差，经三层 `128` 维 `SiLU` 非负瓶颈混合一维前景分类与二维几何定位后，解码器实际读取的记忆特征 `M3 / M4` 有效秩在双模型上均坍缩至 **`1.8–2.3` 与 `3.0–3.2`**（`< 1.3%` 通道利用率），且 `<8 px` 局部对比度在 `latP3 -> X3` 融合时被粗路冲淡。

---

## 二、模块清单与原位无损挂载

| 模块 | 挂载层 (`rtdetr-r18.yaml`) | 核心机制 | 初始态 (`t=0`) |
|---|---|---|---|
| **`RGC-R18` 主干** | `Layer 5 (S3)`, `Layer 6 (S4)` | 确定性整除池化抽取 `8×8 = 64` 区域场景原型；`S4` 经二维正余弦位置编码 `MHSA` 建立全局场景字典，逐像素检索场景背景期望并以 `(Q_local - C_scene) * sigmoid(Gate(C_scene))` 对比门控回写主干；100% 保留 `Stem + MaxPool` 与 `S2/S5 BasicBlock` | `gamma = 0`（输出逐位等于原生 R18） |
| **`S4ToAIFIBridge`** | `Layer 8` (`[-1, 6]`) | `proj(S5) + gamma_8 * ConvNorm1x1(AvgPool2x2(S4))`，零新增 `AIFI` token，直传 `S4` 高秩场景表征 | `gamma_8 = 0` |
| **`ODPRepC3`** | `Layer 13–14 (Y4)`, `Layer 18–19 (X3)` | 零拷贝 `TuplePack` + `RepC3` 语义主路 $H_{\text{sem}}$ 并联紧致 `64ch` 零直流细几何支路 $G(F - \text{AvgPool}_{3\times 3}(F))$，逐像素通道均值 Gram–Schmidt 正交投影 $\langle G_{\perp}, H_{\text{sem}}\rangle_C \equiv 0$；训练期附加 4 组结构化粗路屏蔽（`Y4: 0.05`, `X3: 0.12`，推理零开销） | 标量 `alpha = 0`（部署时精确折叠入 `BN`） |

`attach(model, cfg, seed)` 采用原位子类化挂载：**全部 533 个原生参数键名与初始数值 100% 不变**，可直接 `load_state_dict(..., strict=False)` 无映射加载任意原生 / OneWarp 检查点。

---

## 三、`2×2` 实验矩阵与运行流程

| 组别 | 简称 | Backbone (`RGC-R18`) | Neck (`ODP-CCFM`) | 轮次 / 用途 |
|---|---|---|---|---|
| `B_Baseline` | `B` | 关 | 关 | 同批基线对照 |
| `R_RGC` | `R` | 开 | 关 | 新主干独立效应 |
| `O_ODP` | `O` | 关 | 开 | 新颈部独立效应 |
| `RO_RGC_ODP` | `RO` | 开 | 开 | 主干+颈部协同完整版 |

### 1. 单元测试与单卡融合延迟测速
```bash
python -m unittest RGC_ODP_Suite.tests.test_rgc_odp -v
python RGC_ODP_Suite/tools/speed.py --device 0 --rounds 6 --out RGC_ODP_Suite/speed_5060ti.json
```

### 2. 第 1 步：40 分钟零冷启动 6 轮热微调快速证伪筛选（仅用 `train` + `val`，禁碰 `test`）
基于已训好的 OneWarp 基线权重（例如 `B_Baseline_s0_onewarp_e200/weights/best_e150.pt`）四臂成对微调 6 轮，直接检验门控唤醒（`|gamma|, |alpha| >= 0.02`）、`M3` 有效秩抬升（`>= 1.5x`）与 `val` 净增益：
```bash
W=runs/PhaseFDR/round1/B_Baseline_s0_onewarp_e200/weights/best_e150.pt
for ARM in B R O RO; do
  python -u RGC_ODP_Suite/tools/screen_finetune.py --weights "$W" --arm "$ARM" --aug onewarp --epochs 6 --seed 0 --device 0 --out "runs/RGC_ODP/screen/s0_${ARM}.json"
done
```

### 3. 第 2 步：Linux 服务器 8 卡同批 `2×2` 200 轮正式训练与 `val` 判定
```bash
# 仅预检配置、数据路径与输出锁（不启动训练）
ROUND=2x2 AUG=onewarp GPUS=0,1,2,3,4,5,6,7 bash RGC_ODP_Suite/launch.sh

# 2 轮冒烟验证（24 train / 2 val）
ROUND=2x2 AUG=onewarp GPUS=0,1,2,3,4,5,6,7 SMOKE=1 APPROVE_RUN=1 bash RGC_ODP_Suite/launch.sh

# 正式后台启动 8 卡 2x2（seeds 0, 1 x 4 arms，200 轮）
ROUND=2x2 AUG=onewarp GPUS=0,1,2,3,4,5,6,7 APPROVE_RUN=1 nohup bash RGC_ODP_Suite/launch.sh > rgc_odp_2x2.out 2>&1 &

# 全部 [DONE] 后：在 val 上执行双口径 AP + 有效秩/对比度机理评测与预注册判定
python RGC_ODP_Suite/tools/evaluate.py --round 2x2 --aug onewarp --out rgc_odp_2x2_e150.json
python RGC_ODP_Suite/tools/evaluate.py --round 2x2 --aug onewarp --weights best --out rgc_odp_2x2_e200.json
```
