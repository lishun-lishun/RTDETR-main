# RT-DETR-R18 小目标骨干实验

默认八组包含同批、同初始化的原生 R18 和 A、B、C 的七种非空组合。机制、数学边界、论文和读过的 GitHub 源文件见 [研究记录](RESEARCH.md)。完整实现位于 [backbones.py](backbones.py)。

| GPU | 别名 | 实验目录 | 测什么 |
|---|---|---|---|
| 0 | R18 | 00_Baseline_R18 | 原生三尺度 R18 |
| 1 | A | 01_A_PairedDown | 仅替换 P2→P3 的池化捷径 |
| 2 | B | 02_B_ScaleLift | 提前生成 P4，P3、P4 交换后独立细化 |
| 3 | C | 03_C_ContextRotation | P5 控制 P3 通道对的旋转 |
| 4 | AB | 04_AB_PairedLift | 细节进入两尺度交换 |
| 5 | AC | 05_AC_PairedRotation | 配对捷径与全局条件旋转 |
| 6 | BC | 06_BC_LiftRotation | 两尺度交换与全局条件旋转 |
| 7 | ABC | 07_ABC_PairedLiftRotation | 三因素组合 |

单类检测，P3、P4、P5 通道为 128、256、512。在 640 输入下输出 80×80、40×40、20×20 共 8400 个位置。原生 AIFI、四个深度为 3 的 RepC3、300 查询的三层解码器、匹配和损失保持一致。训练从随机初始化开始。每次构建都从相同的 seed 0 在内存里创建随机 R18，用它的全新 Neck 和 Decoder 保证起点相同。未读任何预训练权重。

共享 [训练器](../UAV_Scratch_8_Suite/train_single_exp.py) 校验 [anti_detr_default.yaml](../ultralytics/cfg/anti_detr_default.yaml)。正式训练 150 轮，batch 8、640、4 workers，AdamW，lr0 0.0001、lrf 1.0、momentum 0.9、warmup_epochs 2000、deterministic 开启。单进程单卡实际 batch 8，梯度累积 1。AMP、TF32、cos_lr、mosaic、mixup 和 pretrained 关闭。此套件使用仓库内置训练器，需在同一仓库根目录运行。

## 预检

```bash
python -m unittest UAV_R18_Lift_Suite.test_suite -v
bash UAV_R18_Lift_Suite/launch_8.sh --dry-run
python -u UAV_R18_Lift_Suite/speed_gate.py --only all --device 0 --require-speed
```

在空闲卡上运行测速。使用随机输入的整机 fused forward，交替测量候选和基线。FP16 b16 与 FP32 b1 任一中位延迟超过配对 R18 的 1.05 倍，带 --require-speed 时返回码为 2。FP16 b1 单列观察。结果在 `Final_UAV_R18_Lift/_gate/gate.tsv`。仅需 CPU 结构核验时使用 `python UAV_R18_Lift_Suite/speed_gate.py --structure-only --only full --out Final_UAV_R18_Lift/_structure`。

## 运行

八卡同时后台启动，脚本先检查数据、GPU 数和输出冲突，随后打印队列 PID 和主日志。每张卡仅对一个进程可见，进程内部使用逻辑设备 0。

```bash
GPUS=0,1,2,3,4,5,6,7 bash UAV_R18_Lift_Suite/launch_8.sh
```

只有一张卡时，用 `GPUS=0 bash UAV_R18_Lift_Suite/launch_8.sh` 串行跑八组。只跑 B 时，用 `GPUS=0 ONLY=B bash UAV_R18_Lift_Suite/launch_8.sh`。以下四个额外对照独立排队，仅在需要解释相应模块的效果时运行。

```bash
GPUS=0,1,2,3 ONLY=controls bash UAV_R18_Lift_Suite/launch_8.sh
```

08_RouteOnly 只移动 P4 入口，09_UntiedLift 解绑 B 的预测和更新权重，10_GainOnly 把 C 的旋转换为等参数标量门控，11_FreeDown 放开 A 的卷积核配对约束。09、10、11 在初始化时分别与 B、C、A 的前向函数相同。

正式输出为 `Final_UAV_R18_Lift/DUT-Anti-UAV/<实验目录>/`，含 `args.yaml`、`recipe_check.json`、`results.csv`、`weights/best.pt`、`weights/last.pt`。队列和逐组日志在同级 `_logs`。发现旧结果会停止，显式传入 `--force-restart` 才会把所选组旧目录移到 `_previous` 再从零启动。

## 冒烟与评测

```bash
python -u UAV_R18_Lift_Suite/train_queue.py --gpus 0 --smoke --only all --execute
python UAV_R18_Lift_Suite/evaluate.py --smoke --only all --audit-only
```

冒烟输出单独位于 `Final_UAV_R18_Lift/_smoke/DUT-Anti-UAV/`，每组取 24 张训练图和 2 张验证图跑两轮。此结果只用于核验训练流程。

正式训练结束后在单张空闲卡运行验证与配对分析。

```bash
python -u UAV_R18_Lift_Suite/evaluate.py --device 0 --only all --split val && python UAV_R18_Lift_Suite/effects.py
```

在 `Final_UAV_R18_Lift/DUT-Anti-UAV/_eval_summary/val/` 查看 `summary_11cols.tsv`、`summary_detailed.csv`、`summary.json`、各模型的 `size_recall.csv` 和 `effects.tsv`。主效应及交互项的单位为百分点。分析脚本拒绝缺组、重复组和冒烟数据。若额外对照也已训练，可将评测的 `--only all` 改为 `--only full`，分析仍只使用八组主矩阵。

验证集确定方案后再运行测试集。下例默认评估全部主组，也可以只评估已定稿的子集，例如 `--only B,AB` 会自动加入同批 R18。测试结果保存在同级 `test/`。

```bash
python -u UAV_R18_Lift_Suite/evaluate.py --device 0 --only all --split test
```
