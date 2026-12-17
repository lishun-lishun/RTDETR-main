# SubStride_Suite：SSG-DETR（Sub-Stride Geometry DETR）

问题诊断、历史复盘、方法推导和预注册判据见 [重新设计报告](../reports/substride_redesign_zh.md)。

## 要解决的问题

E0 在 val 上的情况：
- AP50 0.941，但 AP75 只有 0.746，AP90 只有 0.224；
- ≤16 px 目标的尺寸误差约是中心误差的 2 倍，<8 px 框的面积是 GT 的 1.24 倍；
- 这类小框的回归在 Decoder 第 0 层之后就不再改进。

原因：
- 采样位置和框大小成正比。框小于一个 stride 时，采样点塌缩在同一个格子里（亚步长采样塌缩），后两层读不到新的边界证据。
- 修正所需的几何信息在 640 输入里仍然存在，但 R18 的 stem 卷积已经把它丢掉了。

## 三个创新点

三个开关都能单独开关、自由组合：

| 位置 | 模块 | 开关 | 关闭时的行为 |
|---|---|---|---|
| Backbone | **A 像素多相分解 Tap**：`pixel_unshuffle(4)` 把 640 输入无损折叠到 stride 4，经轻量 1×1 / DW 投影得到 64 ch 的几何图 G。不改 R18 主干 | `fine: pixel` | `fine: s2`：G 改用 R18 自己的 S2（第 4 层） |
| Neck | **B 语义门控拉普拉斯细层**：F = ((I − P)G) ⊙ σ(语义门(Neck P3))。P 是到 2×2 块常数信号的正交投影（一层 Haar），所以 F 只含 stride 8 网格表示不了的细节、与 P3 严格正交；粗尺度语义门压掉背景杂波 | `band: true` | F = G |
| Decoder | **C 步长感知可变形采样**：① 采样范围下限 √(wh² + (κ·stride)²)；② 每层加一路读 F 的细层分支（8 头 × 4 点，按 query 门控，输出零初始化） | `floor: true`；细层随 `fine` 开启 | 原生采样 |

**等价性**：
- floor 关闭时，SSG 的推理输出和训练损失与原生 R18 逐位相同；
- 原生参数与同 seed 的 E0 哈希一致；
- 新模块使用独立的随机数生成器初始化（`core.isolated_rng`），CPU 和所有 GPU 的全局 RNG 状态保持不变。
  c672a8f 及更早的版本只恢复 CPU 状态，SSG 各组训练时 GPU 上的去噪噪声序列与 S0/S7 不同；S0/S7 不受影响。

**约束**：
- 只用 640 输入，不读原始帧，从零训练，配方与 Base_R18 相同；
- 不修改 ultralytics 核心文件；
- 权重里含 `SSGDecoder` / `SSGModel`，加载时需要仓库里有本套件。

## 文件

| 路径 | 作用 |
|---|---|
| [core.py](core.py) | `PixelPolyphaseTap`（A）、`LaplacianFineLevel`（B）、`FineBranch` 与 `SSGDecoder`（C）、`SSGModel`、`attach`、`trace_mode`、统计 |
| [validator.py](validator.py) | `SSGValidator`：在官方验证器基础上收集预测，用于分尺度指标 |
| [metrics.py](metrics.py) | 与验证器一致的分尺度 AP（AP50/75/80/90、AP50:95）、尺寸偏差、事后尺寸校准对照；无 GT 的背景图计为误检 |
| [coverage.py](coverage.py) | 采样点实际覆盖：跨度、最近邻间距、触及 / 有效格子数、去掉尺度后的 \|Δp\| |
| [specs.py](specs.py) | S0–S7 |
| [tools/generate.py](tools/generate.py) | 生成并校验 YAML。S0、S7 与原生 R18 逐字节一致 |
| [tools/train_one.py](tools/train_one.py) | 单实验入口：配对初始化、运行时审计、`ssg_metrics.jsonl`、第 150 轮快照 `best_e150.pt` |
| [launch_8.sh](launch_8.sh) | 8 卡启动器，默认 S0–S7 依次对应 GPU 0–7 |
| [tools/evaluate.py](tools/evaluate.py) | 官方指标 + 分尺度 AP + 尺寸偏差 + 细层门值；`--calibrate` 跑校准对照 |
| [tools/diagnose.py](tools/diagnose.py) | 机制诊断：逐层面积比 / IoU、采样范围（以 stride 为单位）、采样点覆盖（`coverage`）、注意力质量、细层门值、score–IoU 相关、oracle |
| [tools/speed.py](tools/speed.py) | 配对测速：batch 1 / 16，FP32 / FP16，参数量，FLOPs |
| [tools/summarize.py](tools/summarize.py) | 汇总 150 轮内和 200 轮内的最佳结果及相对基线的差值 |
| [tests/test_ssg.py](tests/test_ssg.py) | 25 项单元测试（其中 2 项需要 GPU） |

## 实验

所有组都训练 200 轮。lrf=1.0，warmup 之后学习率恒定，所以 200 轮的前 150 轮就等于 150 轮协议。
`best_e150.pt` 保存前 150 轮内的最佳权重，`best.pt` 保存 200 轮内的最佳权重。

| ID | 内容 | 回答的问题 |
|---|---|---|
| S0 | 原生 R18 | 同批基线 |
| S1 | 只开 C-floor | 只修采样塌缩是否就有效 |
| **S2** | **完整模型：A + B + C** | 主模型 |
| S3 | 完整模型，细层改用 R18 S2（去掉 A） | 细层是否必须取自像素 |
| S4 | 完整模型，去掉 B | 带通和语义门是否必要 |
| S5 | 完整模型，去掉 C-floor | 在完整模型中采样下限是否必要 |
| S6 | 完整模型，seed 1 | 主模型第二个种子 |
| S7 | 原生 R18，seed 1 | 基线第二个种子 |

**判据（只看 val，`best_e150`）**：
- S2 − S0 ≥ +1.0 mAP50:95；
- S6 − S7 同号，且 ≥ +0.5；
- 增益要超过事后校准对照（E0 + 校准为 +1.00）。

机制预测 P1–P6 见报告第 6 节，用 `tools/diagnose.py` 检查。test 只在模型选定后评估一次。

## 本地验证（2026-12-16，RTX 5060 Ti，PyTorch 2.10）

| 检查项 | 结果 |
|---|---|
| 单元测试 25 项 | 全部通过（含 2 项 GPU 随机数一致性测试） |
| 初始化等价 | 原生参数与 E0 一致，CPU 和 CUDA 的全局随机数状态都不受影响（S0/S1/S2 的去噪噪声序列相同）；floor 关闭时 eval 输出和 train 损失与原生逐位相同 |
| 带通性质、多相分解无损 | 2×2 块常数输入经带通后为 0；输出每个 2×2 块均值为 0，与 PG 正交；`pixel_shuffle(pixel_unshuffle(x)) == x` |
| 部署融合 | `model.fuse()` 把 A、B 中的 BN 全部折叠进卷积，输出与融合前一致（误差 <1e-4） |
| 梯度 | 所有新增参数都有有限、非零的梯度；零初始化的输出投影第一步就有梯度 |
| EMA 拷贝和权重保存 / 加载 | 输出逐位一致 |
| `tools/diagnose.py` 跑 E0 | 与独立诊断脚本的数值完全一致（面积比 1.343 → 1.240，采样范围 0.33 / 0.12 / 0.04 stride，oracle +6.20 / +3.23） |
| 冒烟训练 S0、S1、S2、S3、S4（2 轮） | 全部 `[VERIFIED]`；S2 细层输出占比从 1.3e-5 增至 3.7e-5，说明零初始化分支在学习 |
| `tools/evaluate.py` 读取 SSG 权重 | 通过官方验证器加载 `SSGModel`，正常输出分尺度表和门值 |
| 新增参数 | S2：+351k（R18 的 +1.8%） |

代价实测见下节。

## 代价（参数量、FLOPs、真实延迟）

本机实测（2026-12-16，RTX 5060 Ti，Windows，PyTorch 2.10，TF32 关）。模型都先经过 `model.fuse()`，即部署形态；
随机权重，同一输入，多轮交替计时，每格为 300 次的中位数。服务器 GPU 上应复测：
`python SubStride_Suite/tools/speed.py --out <dir>/_speed.json`。

| 实验 | 参数量 (M) | 新增参数 | GFLOPs | FP32 bs1 (ms) | FP32 bs16 (img/s) | FP16 bs1 (ms) | FP16 bs16 (img/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 原生 R18 | 19.873 | — | 58.01 | 18.51 | 117.5 | 10.86 | 258.6 |
| S1 只开 floor | 19.873 | 0 | 58.01 | 18.80（+1.6%） | 117.5（0%） | 10.76（−0.9%） | 258.2（−0.2%） |
| S3 去掉 A | 20.216 | 343k | 58.42 | 20.59（+11.2%） | 112.1（−4.6%） | 12.63（+16.3%） | 244.0（−5.6%） |
| S4 去掉 B | 20.208 | 335k | 58.60 | 20.31（+9.7%） | 110.9（−5.6%） | 12.76（+17.5%） | 242.4（−6.3%） |
| S5 去掉 floor | 20.224 | 351k | 58.81 | 20.23（+9.3%） | 108.7（−7.5%） | 12.74（+17.3%） | 237.6（−8.1%） |
| **S2 完整模型** | **20.224** | **351k（+1.8%）** | **58.81（+1.4%）** | **20.43（+10.4%）** | **108.5（−7.7%）** | **12.91（+18.8%）** | **237.2（−8.3%）** |

训练每步（batch 8，640，FP32，前向 + 反向 + AdamW）：S0 312 ms，S2 342 ms（+9.6%）。

说明：
- FLOPs 由 `torch.utils.flop_counter` 统计（卷积、矩阵乘、einsum）。`grid_sample` 受访存限制，计算量很小，未计入。
- 实际开销高于 FLOPs 比例，原因是 stride 4（160×160×64）特征图的访存。batch 16 时，A、B 和细层分支各占约 1/3。
- batch 1 时主要是 kernel 启动开销。在 Windows 桌面 GPU 上，这部分偏大。
- 已做的、不改变计算结果的优化：
  - 统计量留在 GPU 上，前向中没有同步；
  - floor 常数缓存在 GPU 上，不在前向中拷贝；
  - 偏移、点权重和门共用一个线性层；
  - 采样网格用一次 addcmul 算出；
  - 门折叠进点权重；
  - 部署时折叠 BN。

## 服务器命令

在服务器项目根目录、`ultralytics_rtdetr` 环境下执行。本套件尚未提交，需要先提交并推送，服务器才能拉取。

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main && conda activate ultralytics_rtdetr && git fetch origin && git checkout codex/uav-research-integration && git pull --ff-only origin codex/uav-research-integration
python -m unittest SubStride_Suite.tests.test_ssg -v
APPROVE_RUN=0 DATA=dataset/DUT-Anti-UAV.yaml bash SubStride_Suite/launch_8.sh
```

冒烟测试：

```bash
mkdir -p runs && out=$(mktemp -d runs/SubStride_smoke_XXXXXX) && APPROVE_RUN=1 SMOKE=1 ONLY=S0,S1,S2,S3 GPUS=0,1,2,3 DATA=dataset/DUT-Anti-UAV.yaml PROJECT="$out" bash SubStride_Suite/launch_8.sh; echo "OUT=$out"
```

正式 8 卡训练：

```bash
mkdir -p runs && out=$(mktemp -d runs/SubStride_XXXXXX) && { nohup env APPROVE_RUN=1 SMOKE=0 ONLY=S0,S1,S2,S3,S4,S5,S6,S7 GPUS=0,1,2,3,4,5,6,7 DATA=dataset/DUT-Anti-UAV.yaml SEED=0 PROJECT="$out" bash SubStride_Suite/launch_8.sh >"$out/master.log" 2>&1 </dev/null & echo "PID=$! OUT=$out LOG=$out/master.log"; }
```

每个实验的输出目录为 `<OUT>/<实验名>_seed<S>_e200/`，包含：
- `recipe_check.json`；
- `results.csv`；
- `weights/best_e150.pt`、`best.pt`、`last.pt`；
- `ssg_metrics.jsonl`：每轮验证时小 / 大 query 的细层门值，以及细层输出相对原生跨注意力输出的范数比。

## 结果分析

```bash
python SubStride_Suite/tools/summarize.py --project "$out"
for e in S0_R18_Baseline S2_SSG_Full; do python SubStride_Suite/tools/evaluate.py --weights "$out/${e}_seed0_e200/weights/best_e150.pt" --split val --calibrate --out "$out/${e}_seed0_e200/_eval_val"; done
for e in S0_R18_Baseline S1_Floor_Only S2_SSG_Full S3_Full_minus_A; do python SubStride_Suite/tools/diagnose.py --weights "$out/${e}_seed0_e200/weights/best_e150.pt" --split val --out "$out/${e}_seed0_e200/_diag_val.json"; done
python SubStride_Suite/tools/speed.py --out "$out/_speed.json"
```

模型选定之后，只对最终的 S0 / S2（以及 S7 / S6）各跑一次 `evaluate.py --split test`。
