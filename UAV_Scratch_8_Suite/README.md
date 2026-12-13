# RT-DETR 从零训练的八组骨干实验

在仓库根目录运行下列命令。GPU 0 重跑原生 R18，GPU 1 提供紧凑残差对照，GPU 2–6 分别测试五种设计，GPU 7 检验 Z1 的分区约束。

| GPU | 实验 | 主要变量 | 部署参数 M | GFLOPs | FP16 b16 耗时比 | FP32 b1 耗时比 |
|---|---|---|---:|---:|---:|---:|
| 0 | 00_Baseline_R18 | 原生 R18 | 19.873 | 58.013 | 1.000 | 1.000 |
| 1 | 01_CompactResNet_Scratch | 单流残差，压缩深层宽度 | 12.440 | 43.906 | 0.757 | 0.812 |
| 2 | 02_Z1_DetailBridgeNet | P1 到 P3 的 4×4 旁路，每个 2×2 分区独立去均值 | 12.578 | 46.213 | 0.792 | 0.834 |
| 3 | 03_Z2_IsoFoldNet | 将 32×2×2 折成 128 通道，使用 Cayley 正交矩阵和带符号残差 | 12.632 | 44.588 | 0.768 | 0.801 |
| 4 | 04_Z3_NullSpaceNet | P3 入口末 32 个核的行和与列和各自为零 | 12.440 | 43.906 | 0.767 | 0.819 |
| 5 | 05_Z4_ScaleShareNet | P3、P4 共享零均值核，直流分量和 BN 分开 | 11.813 | 41.419 | 0.760 | 0.794 |
| 6 | 06_Z5_DualDepthNet | 拼接每层入口与末端特征，仅末端进入下一层 | 11.695 | 41.445 | 0.783 | 0.803 |
| 7 | 07_Z1_UnconstrainedBridge | Z1 同形状、同初始化，去除分区约束 | 12.578 | 46.213 | 0.776 | 0.844 |

优先比较 02 与 07、04 与 01，两对分别只改变一项核约束。其余整机比较同时涉及宽度或深度，不能单独归因于某个算子。Z2 的保范数结论仅适用于正交折叠层。Z4 在部署时展开为两套静态卷积，训练参数和部署参数分别统计。

## 训练协议

- 与 `UAV_10Backbones_Suite/configs/00_Baseline_R18.yaml` 对齐。单类别，骨干出口为 128/256/512 通道，步长 8/16/32。只重排必要的绝对索引，保留原生 AIFI 1024、四个深度为 3 的 RepC3、3 层 Decoder、300 个查询、匹配器和损失。
- 每次从 YAML 在内存随机构建，禁用预训练和续训。所有组使用同一随机初值的原生 Neck 和 Decoder，通过 `initial_head_sha256` 核验。训练完成后的验证与独立评测才读取本次保存的模型。
- 启动时核对 `ultralytics/cfg/anti_detr_default.yaml`，训练器创建后核对 `args.yaml`、有效批量、优化器和精度。150 轮，640，真实 batch 8，4 workers，AdamW，lr0 0.0001，lrf 1，β₁ 0.9，权重衰减 0.0001，warmup 2000 次迭代，seed 0。AMP、TF32、余弦调度、mosaic、mixup、copy-paste 均关闭。
- 沿用上述 R18 启动器的单卡口径。配置中的 `micro_batch=2` 与 `test_batch=16` 属于单独的显存受限包装器，本套件检查它们的原值，训练使用实际 batch 8、累积 1。独立评测使用 batch 8。
- 开启 `deterministic=True`。原生 CUDA 的 grid_sample 反向可能发出非确定性警告，不能保证逐位复现。

## 八卡后台训练

```bash
bash UAV_Scratch_8_Suite/launch_8.sh
```

脚本先检查数据集、配方、模型 YAML、目录冲突和可见卡数，再用 nohup 并发启动。每个训练进程只看见一张卡，进程内统一使用 cuda:0，无 DDP。终端打印队列 PID 与主日志。请确保 GPU 0–7 均可用。

- 数据入口为 `dataset/DUT-Anti-UAV.yaml`。若该文件的根目录不存在，会尝试仓库旁边的 `../DUT-Anti-UAV` 和 `../DUT-Anti-UAV/DUT-Anti-UAV`。可以在下方队列命令用 `--data` 指定其他有效 YAML。
- 正式输出在 `Final_UAV_Scratch_8/DUT-Anti-UAV/<实验名>/`，含 `weights/best.pt`、`weights/last.pt`、`results.csv`、`args.yaml` 和 `recipe_check.json`。队列及分组日志在同一数据集目录的 `_logs/`。
- 默认遇到已有非空结果目录会停止。明确需要重跑时追加 `--force-restart`，相应目录先归档至 `_previous/`。同一输出目录上的重复队列受进程锁保护。

## 自检与评测

单元测试、单卡零训练测速、只打印训练计划、单卡顺序冒烟、冒烟权重回载分别运行以下命令。

```bash
python -m unittest UAV_Scratch_8_Suite.test_suite -v
python -u UAV_Scratch_8_Suite/speed_gate.py --device 0 --warmup 12 --iters 25 --rounds 4
python -u UAV_Scratch_8_Suite/train_queue.py --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3,4,5,6,7 --only all
python -u UAV_Scratch_8_Suite/train_queue.py --data dataset/DUT-Anti-UAV.yaml --gpus 0 --only all --smoke --execute
python -u UAV_Scratch_8_Suite/evaluate.py --smoke --device 0 --warmup 2 --iters 3 --rounds 2
```

冒烟在 `Final_UAV_Scratch_8/_smoke/` 使用 24 张训练图和 2 张验证图，跑 2 轮。[本机记录](measurements/smoke.tsv)仅检验训练、保存与回载，不能用于排序。正式训练结束后，先在 val 上选择方案，再在 test 上报告结果。

```bash
python -u UAV_Scratch_8_Suite/evaluate.py --data dataset/DUT-Anti-UAV.yaml --device 0 --split val
python -u UAV_Scratch_8_Suite/evaluate.py --data dataset/DUT-Anti-UAV.yaml --device 0 --split test
```

评测前校验初始哈希、配方、连续轮数和训练完成标志。结果保存在 `_eval_summary/<split>/`。使用 `--only 00,02,07` 可评测指定组，默认带上同批 R18。使用 `--audit-only` 只核验训练产物。

## 如何解读零训练测速

[原始记录](measurements/rtx5060ti.json)来自单张 RTX 5060 Ti、PyTorch 2.7.0+cu128，使用合成输入和融合后的完整单类别模型。对独立测速副本做一次合成输入 BN 校准，不执行反向更新。每种模式预热 12 次，4 轮交替顺序，每轮每模型 25 次。按 CUDA Event 统计单图中位耗时。表中每个比值为候选与同轮配对 R18 的中位耗时之比，越小越快。单独计时的 00 行不作为其他组的分母。

FP16 只用于推理测速。辅助项 FP16 b1 在 02、03、04 上慢于配对 R18。零训练数值不能推断 4090 的真实数据集 val 延迟或模型精度。测速结果保存在 `Final_UAV_Scratch_8/_gate/`。可加 `--require-speed` 在任一主项变慢时返回非零状态，或加 `--structure-only` 仅核验结构、融合与复杂度。

本次随机初始化时 02、04 在融合前后各有一个 Top-300 候选发生替换，原始框最大偏差分别为 0.05、0.075。脚本记录原始结果与分数误差，只在边界分差与浮点误差相符时额外对齐候选做诊断。诊断钩子在计时前移除，训练和评测均保持原生选择逻辑。
