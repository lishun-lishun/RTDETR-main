# RT-DETR 原生 R18 的 A1–A8 骨干实验

八组都用从零训练的单类别 RT-DETR。训练入口、配方检查、测速与评测复用 `UAV_Scratch_8_Suite`，新实验注册表和输出目录独立。默认选择 `all` 只训练 A1–A8。零训练测速另建随机初始化的原生 R18 作参照。

## 开始训练

在仓库根目录激活已有 RT-DETR 环境，确认物理 GPU 0–7 均可用，运行以下一行。

```bash
bash UAV_R18_A_Suite/launch_8.sh
```

脚本先检查数据路径、模型 YAML、配方、输出冲突和可见卡数，再用 `nohup` 后台启动。八个训练进程各自使用独立的 `CUDA_VISIBLE_DEVICES`，进程内均为 `cuda:0`，不启用 DDP。终端显示 `QUEUE_PID` 与主日志路径。看主日志的八条 `[START]`，再检查分组日志的 `[DEVICE]` 和 `[LOCK]`。

- 数据由 `dataset/DUT-Anti-UAV.yaml` 提供。若默认路径缺少图像，启动器还会检查仓库旁的 `../DUT-Anti-UAV` 和 `../DUT-Anti-UAV/DUT-Anti-UAV`。单独使用队列脚本时可用 `--data` 指向自己的 YAML。
- 正式训练保存到 `Final_UAV_R18_A/DUT-Anti-UAV/<实验名>/`。每组有 `weights/best.pt`、`weights/last.pt`、`results.csv`、`args.yaml`、`recipe_check.json`。主日志在数据集目录下的 `_logs/master_*.log`，分组日志在 `_logs/<批次>/`。
- 脚本有队列和实验目录锁。遇到非空实验目录默认退出。需要从零重跑时，显式加 `--force-restart`，旧结果先移入同级 `_previous/`，新目录从第 1 轮开始记录。
- 仅打印八组安排可用 `python UAV_R18_A_Suite/train_queue.py --gpus 0,1,2,3,4,5,6,7 --only all`。仅运行一组可用 `python -u UAV_R18_A_Suite/train_single_exp.py --exp A4 --device 3 --execute`。

## 与原生 R18 的差别

| GPU | 实验名 | 唯一考察的结构变化 |
|---:|---|---|
| 0 | A1_EarlyBranch | P4 从 P3 首个块取输入，P3 第二块只产生 P3 输出 |
| 1 | A2_DetailRelay | 在 A1 上将 P2 前 16 个通道做 2×2 空间转通道，替换 P3 残差变换输入的前 64 通道 |
| 2 | A3_SemanticRelay | 在 A1 上将 P4 首块输出重排到 P3 分辨率，替换残差变换输入的后 64 通道 |
| 3 | A4_BidirectionalExchange | 在 A1 上同时启用 A2 和 A3 两项替换 |
| 4 | A5_PhaseSelective | 原始串行结构，只将 P3 下采样捷径的平均池化和 1×1 投影替换为 2×2、步长 2、4 组卷积 |
| 5 | A6_CenterAligned | 原始串行结构，只将同一捷径的池化换为 3×3、步长 2、填充 1，边界不计填充 |
| 6 | A7_PolarityPreserving | 第三个 Stem 卷积保留 32 个自由响应和 16 对归一化后的正负响应，部署时物化对应卷积核和偏置 |
| 7 | A8_DirectionalRep | P3 下采样主路首个 3×3 卷积做可逆方向重参数化，部署时折叠为常规卷积 |

A1–A4 都把 P3 首块的完整输出 X 保留在恒等捷径，仅修改残差变换的输入。P4 首块先读取 X，后续 P4、P5 不依赖 P3 第二块。用 A2−A1、A3−A1 分别估计细节、语义路径的作用，用 A4−A3−A2+A1 检验交互。四组还应分别与原生 R18 比，避免把提前分流的影响归给跨尺度路径。

A5 的投影权重数仍为 128×16×2×2 = 8192，分组改变了捷径可用的通道。A6 同时改变池化窗口和内部采样中心。A7 训练期比 R18 减少 4,640 个独立参数。A8 令 P 为两个正交 Sobel 方向的投影，有效核 K = W + P(W)/2。由同一随机核 K₀ 初始化 W₀ = K₀ − P(K₀)/3，利用 P² = P 恢复初始 K₀。

## 训练配方与边界

- 对齐 `UAV_10Backbones_Suite/configs/00_Baseline_R18.yaml`。只调整骨干和对应的绝对层号。640 输入时 P3、P4、P5 分别为 128×80×80、256×40×40、512×20×20。保留原生 AIFI 1024、四个深度为 3 的 RepC3、三层 RTDETRDecoder 和 300 个查询。匹配器、损失和数据增强逻辑沿用原生 R18。
- 从 YAML 在内存中随机创建模型，不读已有权重，不允许断点续训。所有模型共享同一随机初值的原生 Neck 和 Decoder，初始权重哈希记录在 `recipe_check.json`。训练后的验证和独立评测会读取该组新产生的权重。
- 启动时核对 `ultralytics/cfg/anti_detr_default.yaml`，随后核对 `args.yaml` 与运行时状态。正式训练为 150 轮、640、batch 8、4 workers、AdamW、β₁ 0.9、lr0 0.0001、lrf 1、weight_decay 0.0001、warmup 2000 次迭代、seed 0。AMP、TF32、余弦调度、mosaic、mixup 和 copy-paste 均关闭。
- 对齐本仓库 R18 的单卡训练口径，实际每批 8 张，梯度累积 1。YAML 中 `micro_batch=2` 与 `test_batch=16` 属于另一套显存受限包装器，检查原值但不传入 Ultralytics。独立评测 batch 为 8。
- 保留 `deterministic=True`。原生 CUDA `grid_sample` 反向可能发出非确定性警告，不能保证逐位复现。

## 自检与评测

下面依次是单元测试、同卡零训练测速、单卡逐组冒烟、冒烟权重独立回载。测速应在空闲卡进行。

```bash
python -m unittest UAV_R18_A_Suite.test_suite UAV_Scratch_8_Suite.test_suite -v
python -u UAV_R18_A_Suite/speed_gate.py --device 0 --warmup 12 --iters 25 --rounds 4
python -u UAV_R18_A_Suite/train_queue.py --gpus 0 --only all --data dataset/DUT-Anti-UAV.yaml --smoke --execute
python -u UAV_R18_A_Suite/evaluate.py --smoke --device 0 --warmup 2 --iters 3 --rounds 2
```

[两轮冒烟记录](measurements/smoke.tsv)使用真实 DUT-Anti-UAV 的 24 张训练图和 2 张验证图。冒烟输出隔离在 `Final_UAV_R18_A/_smoke/`。这些小样本结果只验证流程，不能用于精度排序。

完整训练结束后，先在验证集选择方案，再在测试集报告结果。评测会检查配方、训练轮数、权重和初始哈希，输出标准 11 列及逐档 AP。

```bash
python -u UAV_R18_A_Suite/evaluate.py --data dataset/DUT-Anti-UAV.yaml --device 0 --split val
python -u UAV_R18_A_Suite/evaluate.py --data dataset/DUT-Anti-UAV.yaml --device 0 --split test
```

输出在 `Final_UAV_R18_A/DUT-Anti-UAV/_eval_summary/<split>/`。仅核验训练文件可加 `--audit-only`。若需要同批原生 R18，单独用 `--exp R18` 运行单卡脚本，并在评测时加 `--only R18,A1,A2,A3,A4,A5,A6,A7,A8`。默认评测只读取八份候选权重，不计算相对未训练基线的精度变化。

## 零训练实测

[首轮完整记录](measurements/rtx5060ti.json)使用 RTX 5060 Ti 和 PyTorch 2.7.0+cu128。测试随机初始化的整机，先用一次合成输入校准独立测速副本的 BN 统计量，不做反向传播。部署融合后均为 19,873,044 个参数、58.012928 GFLOPs，按 `torch.utils.flop_counter` 统计。该数值不反映重排、拼接等访存开销。单类别输出为 1×300×5，融合前后选中的 Top-300 集合均未变化，输出最大绝对偏差不超过 2.39×10⁻⁷。

640×640 合成输入，每种模式预热 12 次，再交替顺序测 4 轮，每轮每模型 25 次。用 CUDA Event 记录每张图的中位延迟，单位为 ms。变化量按未舍入的同轮 R18 计算，负数表示变快。FP16 只用于推理测速。

| 实验 | FP16 b16 | 同轮 R18 | 延迟变化 | FP32 b1 | 同轮 R18 | 延迟变化 |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 4.450 | 4.527 | -1.71% | 16.605 | 16.794 | -1.13% |
| A2 | 4.231 | 4.193 | +0.91% | 18.137 | 17.389 | +4.30% |
| A3 | 4.199 | 4.190 | +0.22% | 16.967 | 16.961 | +0.04% |
| A4 | 4.206 | 4.185 | +0.49% | 16.703 | 16.707 | -0.02% |
| A5 | 4.157 | 4.172 | -0.38% | 16.779 | 16.842 | -0.37% |
| A6 | 4.192 | 4.182 | +0.25% | 16.854 | 16.774 | +0.48% |
| A7 | 4.187 | 4.211 | -0.55% | 16.819 | 16.923 | -0.61% |
| A8 | 4.166 | 4.174 | -0.20% | 16.788 | 16.742 | +0.28% |

首轮 A1、A5、A7 两项中位延迟都不高于配对基线。A3、A4、A6、A8 至少有一项略高，但两项差异都在 0.5% 以内。A2 的 FP32 b1 高 4.30%，另一个辅助项 FP16 b1 高 21.38%。A1 的 FP16 b16 出现长尾，P95 为 48.75 ms。

针对首轮长尾和单图耗时偏高的两组，使用相同设置[复测 A1 和 A2](measurements/rtx5060ti_repeat_a1_a2.json)。A1 的 FP16 b16 和 FP32 b1 延迟相对同轮 R18 分别为 −0.08% 和 −0.65%，FP16 b16 的 P95 回落到 4.32 ms。A2 的主项分别为 +0.27% 和 +1.10%，辅助项 FP16 b1 为 +1.02%。两次数据均保留。单次桌面显卡测试存在波动，不能据此断言稳定加速，也不能推断 RTX 4090 上的验证集延迟或检测精度。

测速写入 `Final_UAV_R18_A/_gate/`，可用 `--out` 指定其他目录。加 `--structure-only` 只做结构、部署等价性及复杂度检查。加 `--require-speed` 会在任一候选的 FP16 b16 或 FP32 b1 延迟超过同轮 R18 时返回非零状态。八卡脚本按指定顺序训练全部候选，不依据本地测速删减实验。
