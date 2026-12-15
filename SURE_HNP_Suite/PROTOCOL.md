# E0–E7 实验协议

## 固定对照

只在 DUT-Anti-UAV 单类训练集训练，验证集选权重和分析机制。确定方案和参数后再独立评估 test。默认 GPU 0–7 依次对应 E0–E7，每卡一个独立进程。启动器可按 `ONLY` 和 `GPUS` 顺序配对。单卡命令使用物理卡号，若外层已限制单卡可用逻辑 0。子进程在导入 torch 前绑定可见设备，向本仓库训练器传入空设备字符串，进程内实际使用 `cuda:0`。

| 对照 | 保持相同的部分 | 可检验问题 |
|---|---|---|
| E1 − E0 | 主干、Neck 和 Decoder 推理映射 | 单模式辅助监督的净影响 |
| E2 − E1 | 原生层、探针规格和采样规则 | 固定双环及四候选联合变化。无法单独归因双环 |
| E3 − E2 | 双环、探针、初始门值 | 全局常数能否优于固定 0.5 |
| E4 − E3 | 双环、探针和初始门值 | 局部动态路由连同路由网络的收益 |
| E5 − E4、E6 − E4 | 同一动态路由基体 | 尺度头及监督、效用 KL 各自的收益 |
| E7 − E5、E7 − E6 | 各已含一个增强因素 | 加入另一因素的条件增益 |
| E7 − E6 − E5 + E4 | 2×2 析因矩阵 | 尺度和效用的交互 |

`E0` 使用 `ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml`。其余在第 5 层后插入节点 6，后续 P4 与 Neck 的 P3 入口均消费该输出，Decoder 读取 `[20,23,26]`。以 640 输入时仍为 80²+40²+20²=8,400 个位置。使用 AIFI 1024、4 个 RepC3（各 3 次）、300 个 query 和 3 层 Decoder。损失保留 VFL、匈牙利匹配和 DN 处理。验证期不添加辅助损失。各组随机种子相同时将原生层参数和 buffers 同步到相同初始值。每组新增组件自主初始化。无教师或预训练权重。

## 训练约束与输出

`tools/train_one.py` 调用 `UAV_Scratch_8_Suite.train_single_exp.recipe` 检查 `ultralytics/cfg/anti_detr_default.yaml`。复用 `UAV_Geometry_8Backbones_Suite` 的数据解析、GPU 绑定和目录锁。保留这两个仓库内套件。默认使用原 10Backbones R18 的整批训练入口。独立累积入口所用的 `micro_batch=2`、`test_batch=16` 参与 YAML 核对，不传入这里的训练器。

| 项目 | 固定值或条件 |
|---|---|
| 默认训练 | 150 轮，patience 0，640，真实 batch 8，梯度累积 1，workers 4，cache false |
| AdamW | lr0 0.0001，lrf 1.0，β₁ 0.9，β₂ 0.999，最大 weight decay 0.0001，cos_lr false |
| 学习率预热 | `warmup_epochs=2000` 在本 fork 的 `ultralytics/engine/trainer.py` 直接作为迭代数。warmup_momentum 0.8，warmup_bias_lr 0 |
| 数据增强 | mosaic、close_mosaic、mixup、copy_paste 为 0。其余沿用本仓库默认值，实测 HSV 0.015/0.7/0.4，translate 0.1，scale 0.5，fliplr 0.5 |
| 数值与状态 | 参数 FP32，AMP、TF32、half、resume、pretrained 均关闭，EMA 启用，max_det 300，plots true，seed 0，deterministic true |
| 探针监督 | 双环宽度 16，探针宽度 32，α 0.1，正样本中心同格仅监督分类，负样本远离全部 GT 外扩 1 格区域，每个 GT 选 8 个，每图上限 32，空图 16 |
| 效用监督 | 温度 0.3，间隔权重分母 0.05，截止 0.0125。1–10 轮权重 0，第 11 轮起逐轮加 0.1，第 20 轮到 1。探针、尺度、效用的基础系数均为 0.1 |

历史 `runs/DEMO/Final_UAV_R18_DualStream/F000_Baseline_R18/args.yaml` 为 200 轮。要复现实验时长，可将整批设为 `EPOCHS=200`。不要将其和 150 轮实验当作同批对照。使用 `SEED=0`、`SEED=1`、`SEED=2` 分开启动整批可检验稳定性，按 seed 配对差值报告均值和标准差。确定性算法启用后 PyTorch 的部分 CUDA 反向算子仍会告警，不能保证逐位复现。

默认输出 `runs/SURE_HNP/<实验全名>_seed<种子>_e<轮数>/`。运行前先检查目标目录不存在。冲突时显式选择其他 `PROJECT`，不覆盖、追加或自动续跑。`--smoke` 强制 2 轮，隔离在 `_smoke`，仅复制原划分中的 24 张训练图和 2 张验证图及相应标签。`recipe_check.json` 检查实际参数、优化器覆盖、权重衰减组、初始哈希、数据量和训练完成状态。`results.csv` 沿用原生三项损失。`sure_metrics.jsonl` 记录额外损失和路由统计。

## 验证口径

- `tools/route_eval.py` 强制 val。在实际融合模型上比较 learned、00、10、01、11、mean 和 shuffle。mean 为每张图的空间平均，shuffle 在 batch 内使用同一位置置换，保持各图分布。默认种子 0/1/2，记录均值和标准差。检查每种干预实际前向的图像数、模式权重及空间方差。
- 输出仓库原生 P、R、AP50–95 各档以及整体 mAP。预测落盘至输出同名 `.runs` 目录。按输入像素的几何平均边长分成 [0,8)、[8,16)、[16,32)、[32,96)、[96,∞) 五档。`--coco` 额外按原图坐标和输入坐标各跑一次 COCOeval（bbox、maxDets=100），空档记为 null。原图面积从框宽高恢复。原生 AP 和 COCO 分档分别报告。
- `diagnostics.py` 用 score≥0.25、IoU≥0.50 按分数降序做一对一匹配。其余预测按与全部 GT 的最大 IoU 分为重复（≥0.50）、定位（[0.10,0.50)）和背景（<0.10）。漏检为未匹配 GT。与 AP 的跨分数积分分开解释。
- `--proxy` 仅用于未剥离的 E2–E7。在整网预测完成后重算探针 q。按同图同一无冲突 GT，取每种固定干预中分数前 10 框里的最大 IoU。对四个 q 和四个 IoU 分别减去该 GT 的均值，合并计算 Pearson 相关。另报无并列最佳时的命中比例。无方差或有效 GT 不足时相关值为 null。此处的 top 10 是本次选定的验证口径，只衡量定位敏感性，不参与训练、选样和预测，也不等于一对一 AP。输出 `negative_yx` 用于抽查困难负样本，`border_fraction` 是采样点处于最外一格的比例。
- 结合 `active_frac`、`route_weighted`、`p_spatial_var`、`p_image_var`、`gate_saturation`、`scale_mae_log2` 判断监督是否真正生效。若 E4 不优于 E3，或 learned、mean、shuffle 等价，局部动态收益缺乏证据。若 E6/E7 对匹配对照无提升，保留负结果。背景类型需人工标注并匹配尺度，当前没有全量背景分组结论。

[运行示例](README.md) · [数学核对](AUDIT.md) · [本机验证](SMOKE_REPORT.md)
