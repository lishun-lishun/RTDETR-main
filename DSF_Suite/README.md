# DSF_Suite：致密软前景监督（Dense Soft-Foreground）

设计与证据见 [reports/dsf_dense_soft_foreground_design_zh.md](../reports/dsf_dense_soft_foreground_design_zh.md)。**已关闭（2026-12-18）：**D0–D7 已训练，未通过预先登记的规则，结果见设计报告第 8 节。

- 原生 RT-DETR-R18，640 拉伸输入，从头训练，原始标签，同一划分，配方与 E0 完全相同（ANTI_DETR_RECIPE，200 轮，保存 `best_e150.pt`）。
- 只在 Neck 的 X3（第 19 层，256×80×80）上加一个前景分支；Backbone、其余 Neck、Decoder、匹配和原有损失都不变。

## 机制

| 部件 | 定义 | 代码 |
|---|---|---|
| 软目标 T | 各向异性高斯 σ = max(0.25·框边, 2 px)，3σ 截断；`prps` 再乘以 0.5 + 0.5·C（C 为框内灰度与外环中值之差的绝对值，在支撑域内归一化）；按目标取最大，8×8 最大池化到 80×80 | `core.soft_target` |
| 前景分支 | DW3×3 → PW 256→64 → BN → ReLU → DW3×3 → PW 64→1，偏置 −4.6 | `core.DSFHead` |
| 损失 | Quality Focal Loss（β=2），全部 6400 个位置，按 max(1, ΣT) 归一化，λ=1；只加进总损失，日志里的三项 RT-DETR 损失不变 | `core.quality_focal`、`DSFModel.loss` |
| U0 `aux` | 只在训练时有分支；推理时跳过，图与原生完全相同 | `DSFRepC3.forward` |
| U2 `gate` | **`add`（采用，默认）**：X3 + (1−sg(σ(m)))·U(D(X3))，D = PW 256→64 → DW3×3，U = PW 64→256 零初始化；`replace`（原登记形式，延迟未达标，保留作对照）：X3 + γ·(1−sg(σ(m)))·(Sm(X3) − X3)，γ 零初始化 | `core.DSFSmoother` |
| U1 `select` | top-k 选择分数为 log σ(s_enc) + 0.5·log p，p 在 P4、P5 上平均池化；Encoder 损失仍用原生 s_enc | `core.DSFDecoder` |

## 实验臂（`specs.py`）

| 臂 | 内容 |
|---|---|
| D0 / D1 | 原生 R18，seed 0 / 1 |
| D2 | U0，gauss 目标（对比度项的对照） |
| D3 / D4 | U0，prps 目标，seed 0 / 1 |
| D5 / D6 | U2 gate（`add`），prps 目标，seed 0 / 1（主方案） |
| D7 | U1 select，prps 目标 |

判定规则见设计报告 5.2 节；机制指标 P-D1、P-D2、P-D4 和新场景子集的 AP 都用 `tools/probe.py` 测；P-D3 没有现成工具。

## 验证（本机，2026-12-17）

- `python -m unittest DSF_Suite.tests.test_dsf -v`：13/13 通过。覆盖以下内容：
  - 配置与原生 YAML 一致；
  - 原生参数与全局 RNG 与 E0 逐位相同；
  - 初始化时 aux、gate（两种形式）的输出和三项 RT-DETR 损失与 E0 逐位相同；
  - U0 推理不调用分支；
  - 软目标性质（4 px 目标所在单元为 1，亮暗对称，无对比度时退化为 gauss，宽度随尺度变化）；
  - 所有新参数都有梯度，gate 不会通过检测损失训练前景图；
  - U1 改变了 top-k；
  - EMA 深拷贝、checkpoint 往返、`fuse()` 部署。
- 冒烟训练（2 轮，24 张 train / 2 张 val）：D3、D7、以及改为 `add` 之后的 D5 均打印 `[VERIFIED]`；DSF 损失约 1.1，不主导总损失。
- `tools/probe.py` 在 E0 上复现了设计报告第 2 节的数字（3–8 px：far>GT 0.208，near HN 0.695）。

## 延迟（`tools/speed.py --graph`，RTX 5060 Ti，fused，CUDA graph，相对 D0）

| 臂 | +参数 | GFLOPs | FP16 b1 | FP16 b8 | FP32 b1 | FP32 b8 |
|---|---:|---:|---:|---:|---:|---:|
| D0 原生 | 0 | 58.01 | 3.93 ms | 27.75 ms | 13.30 ms | 76.90 ms |
| D3 U0 aux | 19k（只在训练时） | 58.01 | −0.0% | +0.1% | +0.1% | +0.0% |
| **D5 U2 gate `add`（采用）** | 53k | 58.69 | +2.2% | **+2.9%** | +1.8% | +3.8% |
| U2 gate `replace`（对照，未采用） | 53k | 58.69 | +2.5% | +3.5% | +2.0% | +4.0% |
| D7 U1 select | 19k | 58.26 | +1.8% | +1.1% | +1.2% | +1.7% |

**说明：**
- 预先登记的延迟门限是 FP16 batch 1、batch 8 都 ≤ +3%。原登记的 `replace` 形式在 FP16 batch 8 上为 +3.4% 到 +3.5%（两次测量），**未通过**；`add` 形式为 +2.8% 到 +2.9%，通过，紧贴门限。
- **决定（2026-12-17，用户）：**D5/D6 改用 `add`。代价是机制变弱：`add` 只能用 64 维低秩修正去近似“抑制背景”，而 `replace` 是把背景特征换成它的平滑版本。如果 U2 有效，论文里要如实写成“背景门控的低秩修正”。
- FLOPs 只多 1.2%，开销主要来自 256×80×80 张量上的逐元素访存。前景分支本身约 +0.9%。
- 已经做过的优化：部署时把 γ 折进最后的 1×1 卷积，用两次 `addcmul`；数学上等价，单测覆盖。
- 本机没有 Triton，无法用 torch.compile 融合逐元素操作；TensorRT 会把这些操作融进卷积尾部，部署时开销可能更低，但这里没有测。

## 运行

```bash
python DSF_Suite/tools/generate.py --check
python DSF_Suite/tools/train_one.py --exp D5                  # 只做检查并打印计划
python DSF_Suite/tools/train_one.py --exp D5 --smoke --execute  # 冒烟训练
APPROVE_RUN=1 bash DSF_Suite/launch_8.sh                      # D0..D7 分别在 GPU 0..7 上
python DSF_Suite/tools/probe.py runs/DSF/D5_U2_Gate_seed0_e200/weights/best_e150.pt --seen DSF_Suite/data/val_nn_train.npy
python DSF_Suite/tools/speed.py --graph --extra 'D5replace={"use": "gate", "gate_form": "replace"}'
```

`--seen` 用的是 `DSF_Suite/data/val_nn_train.npy`：每张 val 图（按文件名排序，共 2600 张）到 train 的最近缩略图距离（< 0.05 视为已见场景，占 84%），由 `scene_overlap.py` 只用 val/train 图像算出，不含任何标签。
