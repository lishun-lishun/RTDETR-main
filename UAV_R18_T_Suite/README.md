# RT-DETR R18 计算预算下的 T1–T8 骨干实验

目标是在 DUT-Anti-UAV 上只训练随机初始化的模型，考察多尺度计算顺序对定位的影响。历史预训练 HRNet 的 test AP50:95 为 0.741，作为挑战目标。正式实验以同批从零训练的 R18 为对照。此目录没有 150 轮精度结果。

## 在 Linux 服务器上运行

在已有 RT-DETR 环境的仓库根目录执行。先确认 0–7 卡可用。下列启动器已经使用 nohup，终端会显示 QUEUE_PID、MASTER 及每组日志路径。

```bash
ONLY=full GPUS=0,1,2,3,4,5,6,7 bash UAV_R18_T_Suite/launch_8.sh
```

首批按 T1–T8 顺序每卡一个进程，空闲卡按顺序接手 R18、T4_none、T4_up、T4_down，无需等其余卡完成。仅向子进程暴露一张物理卡，进程内使用 --device 0。不启用 DDP。普通启动拒绝已有实验目录。使用 --dry-run 仅预检计划，显式 --force-restart 会先把对应输出改名移至 _previous/，随后重新训练。

| ONLY 或 --only | 模型 |
| --- | --- |
| full | T1–T8、原生 R18、3 个 T4 对照，共 12 组 |
| all（默认） | T1–T8、原生 R18，共 9 组 |
| candidates | 只含 T1–T8 |
| exchange | T4_none、T4_up、T4_down、T4 |
| controls | 只补无交换、仅上行和仅下行，适合完成 all 后运行 |
| R18,T4_up,T4 | 逗号列表，严格按输入顺序调度，拒绝重复 |

只想先做一项实验时，可以直接选物理 GPU。若已设置 CUDA_VISIBLE_DEVICES，只能请求可见设备。

```bash
python -u UAV_R18_T_Suite/train_single_exp.py --exp T4_up --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
```

正式输出位于 `Final_UAV_R18_T/DUT-Anti-UAV/<模型名>/`，含 weights/best.pt、weights/last.pt、results.csv、args.yaml 和 recipe_check.json。日志在同一数据集目录的 _logs 下。冒烟输出隔离到 `Final_UAV_R18_T/_smoke/`。

## 训练完成后筛选

在同一张空闲卡上先跑验证。以下命令假设 12 组均完成。如果只运行了默认的 9 组，将 full 换为 all。评测子集时，评测程序会自动包含原生 R18，确保已有 R18 完整输出。

```bash
python -u UAV_R18_T_Suite/evaluate.py --only full --device 0 --split val --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --warmup 12 --iters 25 --rounds 4 && python UAV_R18_T_Suite/analyze_val.py --dataset DUT-Anti-UAV
```

- 在 `_eval_summary/val/` 查看 selection.md、selection.csv 和标准 11 列表。以本次独立验证的 AP50:95 排序。两项配对延迟 FP16 b16 和 FP32 b1 均须 ≤ 1.05 × R18。每组分别与同轮 R18 比较，不使用单独 R18 行作为所有组的分母。若达标者均未超过基线，会明确提示。
- T4 消融完整时，计算各方向增益及双向交互。双向、仅上行、仅下行和无交换组的公共层初始值一致，关闭的投影没有注册参数。四组的参数和算量略有不同，解释时需同时报告。
- 每个验证模型子目录还含 size_recall.csv。按缩放到 640×640 后真值框短边分为 [0,8)、[8,16)、[16,32)、[32,∞) 四档。每图取前 10 个高分预测，按置信度顺序在全图未匹配的真值中选最大 IoU，分别报告 0.50 与 0.75 下的召回。中心误差为 IoU ≥ 0.50 匹配对的欧氏距离除以真值短边后取中位数。空档留空。这些辅助指标只在独立 val 生成，与原生 AP 分开记录。
- 使用验证集确定入围模型后再打开 test。示例选 T4_up 与基线，按实际入围结果替换。若完整报告所有模型可用 --only full。test 不进入筛选逻辑。

```bash
python -u UAV_R18_T_Suite/evaluate.py --only R18,T4_up --device 0 --split test --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --warmup 12 --iters 25 --rounds 4
```

## 结构、配方和复现

所有模型都输出 128×80×80、256×40×40、512×20×20。只在骨干内改变路径。与 R18 完全相同的原生后端由同一进程内新随机初始化，核验初始哈希。AIFI 前馈宽度 1024，四个 RepC3 均含 3 个块，解码器 3 层、300 查询。没有增加检测尺度或损失项。

复用 [共享训练脚本](../UAV_Scratch_8_Suite/train_single_exp.py) 与 [anti_detr_default.yaml](../ultralytics/cfg/anti_detr_default.yaml)。150 轮，640，真实 batch 8，梯度累积 1，workers 4，AdamW，β₁ 0.9，lr0 0.0001，lrf 1.0，weight_decay 0.0001，warmup 2000 次迭代，seed 0。禁止预训练、恢复、AMP、TF32、余弦调度、mosaic、mixup 和 copy-paste。deterministic 开启，CUDA grid_sample 反向在 warn_only 下仍可能有微小差异。FP16 仅用于推理测速。YAML 里的 micro_batch、test_batch 供另一包装器使用。

| 组别 | 实际路径 | 融合整机 M / G | 本机 FP16 b16 比 | FP32 b1 比 |
| --- | --- | ---: | ---: | ---: |
| R18 | 原生串行 | 19.873 / 58.013 | 1 | 1 |
| T1 | P4 回到 P2，第二遍逐级修正 P3、P4、P5 | 20.259 / 59.953 | 1.0541 | 1.0237 |
| T2 | 先完成 P5，随后逐级生成 P4、P3 | 20.037 / 58.223 | 1.0058 | 0.9814 |
| T3 | P4 上连续三个残差块，按四个子位置读回 P3 | 21.283 / 59.691 | 1.0073 | 1.0224 |
| T4 | P3 和 P4 同步交换，双方均读取交换前的特征 | 20.422 / 59.062 | 0.9983 | 0.9620 |
| T5 | 同时读取上一尺度早层与晚层，各自分配一半宽度 | 19.708 / 57.803 | 0.9962 | 1.0528 |
| T6 | 首次最大池化前分叉，重叠采样旁路至 P4 才汇合 | 20.299 / 57.803 | 0.9852 | 0.9391 |
| T7 | 共享 P2 首块，三路独立输出 | 19.783 / 59.376 | 0.9834 | 0.9627 |
| T8 | 2×2 均值下行，本层残差支路只处理去均值细节 | 19.873 / 58.013 | 1.0042 | 0.9886 |
| T4_none | 无交换 | 20.094 / 58.013 | 0.9779 | 0.9671 |
| T4_up | 只做 P4→P3，保留完整 P3 相加 | 20.127 / 58.118 | 0.9829 | 0.9615 |
| T4_down | 只做 P3→P4 | 20.390 / 58.957 | 0.9781 | 0.9770 |

[本机测速原始记录](measurements/rtx5060ti.json) 使用 RTX 5060 Ti、PyTorch 2.7.0+cu128、融合后的随机模型和合成输入。BN 校准只用于测速副本。T1、T5 各有一项超过 1.05，其余组通过两项主指标。FP16 b1 另列供参考。吞吐和精度均需在目标服务器上使用正式权重复测。

[冒烟记录](measurements/smoke.tsv) 来自 24 张训练图和 2 张验证图，仅验证流程。零训练 T2 的 Top-300 边界有一次近分候选替换。重新加载冒烟权重后，在两张真实图片的融合对照中，T2、T5、T6、T8、T4_up 各出现一次候选替换。固定候选后，最大输出差异小于 2×10⁻⁷。原始输出差异另列，不能宣称逐位等价。正式结果应使用同一部署模式评测。

```bash
python -m unittest discover -s UAV_R18_T_Suite -t . -v
python -u UAV_R18_T_Suite/speed_gate.py --only full --device 0 --warmup 12 --iters 25 --rounds 4
python -u UAV_R18_T_Suite/train_queue.py --only full --gpus 0 --smoke --execute
python -u UAV_R18_T_Suite/verify_smoke.py --only full
```

以上均从仓库根目录运行。测速脚本加 --structure-only 可仅检查 CPU 结构，加 --require-speed 会在任一组超过阈值时返回非零。重新生成模型 YAML 用 `python -m UAV_R18_T_Suite.specs`。
