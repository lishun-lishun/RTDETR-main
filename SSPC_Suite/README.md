# SSPC_Suite：M1 SSConv + M3 测量锚框（G0 之后的修订版 SSPC-DETR）

## 本轮六组实验

在两台 Linux 服务器的仓库根目录分别运行对应行。每条命令用 `nohup` 后台启动一个单卡进程。去掉 `--execute` 只检查配置、数据路径和输出目录。

| 服务器 | GPU | 实验 | Backbone 的 M1 位置 | Neck | M3 | 启动命令 |
|---|---:|---|---|---|---|---|
| 4090 | 3 | A2 | S3、S4、S5 | 4 处 | 关 | `bash SSPC_Suite/launch.sh 4090 A2 --execute` |
| 4090 | 4 | A4 | S3、S4、S5 | 4 处 | 关 | `bash SSPC_Suite/launch.sh 4090 A4 --execute` |
| 4090 | 5 | A5 | S3、S4、S5 | 4 处 | 开 | `bash SSPC_Suite/launch.sh 4090 A5 --execute` |
| A30 | 0 | A8 | S4、S5 | 4 处 | 开 | `bash SSPC_Suite/launch.sh A30 A8 --execute` |
| A30 | 1 | A9 | S5 | 4 处 | 开 | `bash SSPC_Suite/launch.sh A30 A9 --execute` |
| A30 | 2 | A10 | 无 | 4 处 | 开 | `bash SSPC_Suite/launch.sh A30 A10 --execute` |

把实验编号换成 `all` 可一次并行启动该机的三组。每台机器在单独启动和批量启动中选一种。脚本会检查所有选中配置、GPU 数量和已有输出，遇到同名目录会停止，避免覆盖或续跑。

- A2 和 A4 比较尺度选择与独立核求和。A2 和 A5 比较是否启用 M3。
- A5 → A8 → A9 → A10 依次移除 S3、S4、S5 的 M1。四组保留相同的 Neck 和 M3，共有层在相同 seed 下逐位相同地初始化。A10 的“仅 Neck”仅指 M1。M3 仍在解码器输入处读取第 19、22、25 层的尺度码。
- 正式训练使用 DUT-Anti-UAV，随机初始化，200 轮，640×640，batch 8，workers 4，seed 0。使用 AdamW、lr0 0.0001、lrf 1.0、动量 0.9、2000 个迭代步预热。关闭 AMP、TF32、余弦退火、提前停止和预训练。
- 输出在 `runs/SSPC/<4090或A30>/<实验全名>_seed0_e200/`。验证集选出的前 150 轮最佳、全程最佳和最后一轮权重分别保存在 `weights/best_e150.pt`、`weights/best.pt`、`weights/last.pt`。每组的 `recipe_check.json` 记录模型与 EMA 审计结果。
- 进程号及日志路径会打印到终端，并写入 `runs/SSPC/<4090或A30>/_logs/seed0_*/launch.log`。同目录有每组的 `.log` 和 `.pid` 文件。
- 指定其他数据配置可设置 `SSPC_DATA`，另开一轮可设置新的 `SSPC_ROOT`。硬件不同会影响计时，请在同一设备上比较各模型速度。

## 模块

| 模块 | 位置 | 内容 | 初始化 |
|---|---|---|---|
| **M1 SSConv** | Backbone：S3、S4、S5（第 5、6、7 层）第二个 BasicBlock 之后；Neck：4 个 RepC3（第 14、19、22、25 层），位于 RepConv 链之后、cv3 之前 | 各向异性扩张 {1,2}² 共 4 个尺度，**共享同一个** DW 3×3 核；d=2 的轴先做固定的 3 抽头高斯抗混叠（σ=0.87，即 [0.253, 0.493, 0.253]）；逐像素 softmax 选尺度（共享的 1×1 选择器 u、尺度先验 c_d、温度 τ）；输出 x + γ·BN(PW(Σ α_d y_d))；同时给出尺度码 [s_x, s_y, H] ∈ [0,1]³ | γ = 0 |
| **M3 测量锚框** | Decoder 输入 | log w = log(0.05·2^l) + b_x[l]·[q, 1]，h 同理；memory 写入 m ← m + E q。q 来自第 19、22、25 层（X3、F4、F5）的尺度码。送入 Decoder 的 refer_bbox 仍然 detach | b = 0，E = 0 |
| 对照 M1-sum | 位置同 M1 | 每个尺度用独立的核，z = Σ y_d：不做选择，不出尺度码，FLOPs 相同 | γ = 0 |
| 对照 M3-fixed | 同 M3 | q 恒为 0：只学每层的锚框尺度（b 的常数列），不写入 memory | b = 0 |

**等价性：**
- 原生参数与同 seed 的 E0 逐位相同。新模块用独立的随机数生成器初始化（复用 `SubStride_Suite.core.isolated_rng`），全局 CPU/CUDA 的 RNG 状态不变。
- 由于 γ、b、E 都从 0 开始，每个臂在初始化时的推理输出和训练损失都与原生 R18 **逐位相同**（`test_exact_native_outputs_and_loss_at_init`）。

**实现说明（速度）：**
- 在 FP16 下，cuDNN 只有方形 3×3 和 5×5、通道乘数为 1 的 DW 卷积有快速路径。扩张卷积和非方形卷积都要慢 5–10 倍。
- 所以 d=2 的 3×3 核写成等价的 5×5 稠密核（tap 之间填 0）。这与扩张卷积逐元素相等，由测试保证。
- 抗混叠写成 3×3 DW 核，加权求和用 `addcmul` 链，不用 `stack`。
- 与报告 5.2 节的唯一差别：高斯截断为 3 抽头。原设计按 3σ 截断是 7 抽头；3 抽头的 σ 相同，几乎就是标准的 [1,2,1]/4 抗混叠滤波器。

## 原始配置索引

保留 A0–A7 的历史定义。当前 `launch.sh` 仅允许上表的六组选项。

| ID | 内容 | 回答的问题 |
|---|---|---|
| A0 / A1 | 原生 R18，seed 0 / 1 | 基线与噪声 |
| A2 / A3 | M1，seed 0 / 1 | 问题①：尺度空间共享卷积 |
| A4 | M1-sum | 规则 R3：选择与权重共享是否必要 |
| A5 / A6 | M1 + M3，seed 0 / 1 | 问题③：测量锚框 |
| A7 | M1 + M3-fixed | 排除“M3 只是学了更好的层常数” |

**判定规则（报告 12.4 节）：**
- A5/A6 − A0/A1：AP50:95 ≥ +0.8，AP75 ≥ +1.2，AP50 ≥ 0；
- 加校准后仍 ≥ +0.5；新场景子集 ≥ +0.8；
- 机制指标至少满足一条，用 `tools/probe.py` 检验。

## 用法

```bash
python SSPC_Suite/tools/generate.py --check
python -m unittest discover -s SSPC_Suite/tests -v
SMOKE=1 APPROVE_RUN=1 ONLY=A5 GPUS=0 bash SSPC_Suite/launch_8.sh        # 冒烟：2 轮，24 张 train / 2 张 val
bash SSPC_Suite/launch.sh 4090 all                                    # 预览 4090 三组
bash SSPC_Suite/launch.sh A30 all                                     # 预览 A30 三组
python SubStride_Suite/tools/evaluate.py --weights <run>/weights/best_e150.pt --split val --calibrate --out <run>/_eval_val
python SSPC_Suite/tools/probe.py --weights <run>/weights/best_e150.pt --out <run>/_probe_val.json
python SSPC_Suite/tools/speed.py --exps A2 A4 A5 A8 A9 A10 --graph --batch 1 8 --dtype fp16 fp32
```

- `SubStride_Suite/tools/evaluate.py` 对任何 ultralytics RT-DETR 权重都适用，所以 SSPC 的权重直接用它评估：官方指标、分尺度 AP、尺寸偏差，以及在 train 上拟合的事后校准对照。
- `probe.py` 给出：
  - P-M1a：GT 中心处尺度码与 log GT 宽/高的 Spearman 相关；
  - P-M3a：Encoder 提议在各尺寸箱的 log 尺寸偏差；
  - b、τ、c_d 的学习值。
- 每轮的 γ、τ、c_d、b、‖E‖ 记录在 `<run>/sspc_metrics.jsonl`（同时记录训练中的模型和 EMA）。
- 权重文件里含 `SSPCDecoder`、`SSPCModel`、`SSBasicBlock`、`SSRepC3`，加载时需要仓库里有本套件。

## 本地验证（RTX 5060 Ti，2026-12-17）

- 15 项模型测试覆盖配置、初始输出和损失、共享层初始化、梯度、EMA、权重读写与融合。另有 2 项 Bash 测试用模拟 GPU 和短进程检查卡号、参数和日志。
- A2、A4、A5、A8、A9、A10 各完成两轮冒烟训练，使用 24 张训练图、2 张验证图和 workers 0。六组初始原生参数的哈希一致，模型和 EMA 的 M1 位置及 M3 连接检查通过。
- **`probe.py`** 在冒烟权重上能跑通。
- **SubStride 的回归测试**有 1 项报错。原因与本套件无关：本地 numpy 2.5 已移除 `np.trapz`，而 ultralytics 的 `compute_ap` 还在调用它。

**速度**（`speed.py --graph`：融合 BN；CUDA graph 回放，相当于部署引擎、去掉 kernel 启动开销；所有模型的锚框和位置编码都预先计算，查询选择走同一实现）：

| 配置 | 新增参数 | GFLOPs | FP16 b1 | FP16 b8 | FP32 b1 | FP32 b8 |
|---|---:|---:|---:|---:|---:|---:|
| A0 原生 | 0 | 58.01 | 3.93 ms | 27.8 ms | 13.3 ms | 76.9 ms |
| A2 M1（7 处） | 427k | 59.59 | +16.2% | +14.0% | +12.3% | +15.9% |
| A4 M1-sum | 463k | 59.57 | +11.1% | +10.1% | +9.5% | +14.2% |
| A5 M1+M3（7 处） | 428k | 59.61 | +19.1% | +15.8% | +13.3% | +17.0% |
| M1+M3，Backbone 只放 S4、S5（预先登记的回退） | 410k | 59.21 | +15.6% | +11.3% | +10.5% | +12.1% |
| M1+M3，Backbone 只放 S5 | 341k | 58.90 | +12.9% | +9.2% | +8.7% | +9.8% |
| M1+M3，只放 Neck | 73k | 58.65 | +11.2% | +8.4% | +6.7% | +8.4% |

- **FLOPs 只增加 2.7%，延迟却增加 13–19%：**每处约 15 个小 kernel，访存受限。
- **全设计和预先登记的回退都超过 +10% 的速度门限；**只有“只放 Neck”接近门限。
- 继续压缩需要融合 kernel（Triton，本机 Windows 环境没有）。也可以在 Linux 服务器上用 `torch.compile` 融合逐元素运算后重测。
- 以上是早期 RTX 5060 Ti 测速记录。三种缩减 Backbone 的配置现对应 A8、A9、A10。
