# RT-DETR-R18、T1、T8 的 200 轮公平对照

三次独立训练，显卡 0 跑 R18，显卡 1 跑 T1，显卡 2 跑 T8。每组从随机初始化连续训练 200 轮。全组完成后统一在卡 0 按固定顺序评测九份权重。默认只预检，只有传入 `--execute` 才启动正式实验。

## 历史核查

核对仓库分支 `codex/uav-research-integration`，工作区版本 `4b78c5b`，T 系列原始提交 `9f436a0`。本目录是独立的训练与评测入口。保留原有模型、模块、解析器、训练器与共享配方。

| GPU | 模型 | 原始网络 YAML | 原始骨干行为 |
|---|---|---|---|
| 0 | R18 | [00_Baseline_R18.yaml](../UAV_R18_T_Suite/configs/00_Baseline_R18.yaml) | 与原生 [rtdetr-r18.yaml](../ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml) 单类化后的结构一致 |
| 1 | T1 | [T1_ContextReturn.yaml](../UAV_R18_T_Suite/configs/T1_ContextReturn.yaml) | P4 投影回 P2，重新逐级修正 P3、P4，再生成 P5 |
| 2 | T8 | [T8_MeanDetail.yaml](../UAV_R18_T_Suite/configs/T8_MeanDetail.yaml) | P3、P4 的 2×2 均值传到下一尺度，局部残差变换只读取去均值后的细节，保留完整恒等支路 |

- T1、T8 都直接调用 [UAV_R18_T_Suite/backbones.py](../UAV_R18_T_Suite/backbones.py) 的 `R18TPyramid`。原训练入口为 [train_single_exp.py](../UAV_R18_T_Suite/train_single_exp.py)，配方源为 [UAV_Scratch_8_Suite/train_single_exp.py](../UAV_Scratch_8_Suite/train_single_exp.py) 与 [anti_detr_default.yaml](../ultralytics/cfg/anti_detr_default.yaml)。启动前核验原始骨干、三份 YAML 和 [随机初始化代码](../UAV_Scratch_8_Suite/model.py) 的文件哈希及解析后的网络图。
- 本地历史记录位于 `runs/DEMO/Final_UAV_R18/{R18,T1_ContextReturn,T8}/`。三份 args.yaml 的公共训练参数与共享 150 轮配方相同。历史 CSV 分别有 150、134、150 行，T1 的本地副本没有第 150 轮。R18 的历史 model 指向旧 last.pt，保存的 nbs 为 8，T1/T8 为 64。当前训练器在构造优化器时统一按真实 batch × 累积步数重算 nbs=8。本套件完全不读取旧实验目录。
- 统一在内存中构造同 seed 的新原生 R18，复用新随机初始化的 Neck、Decoder，核对共享后端参数和缓冲区的哈希。只传 P3/8、P4/16、P5/32，通道 128/256/512。AIFI 1024、8 头，四个 RepC3 各 3 个块。原生 Decoder 为 256 维、300 查询、4 采样点、8 头、3 层。损失沿用 RTDETRDetectionLoss 和 VFL，分类/L1/GIoU 损失权重 1/5/2，匈牙利匹配权重 2/5/2。无附加损失、预训练、历史权重、断点续训或 P2 检测头。

## 训练协议

| 项目 | 固定值 |
|---|---|
| 数据 | DUT-Anti-UAV，nc=1。train/val/test 为 5200/2600/2200 张。沿用 [数据 YAML](../dataset/DUT-Anti-UAV.yaml) 的划分。运行时校验样本数、各组 train/val 文件顺序和标注哈希 |
| 模式 | 200 轮，patience=0，固定实际 batch=8、梯度累积 1、640×640、workers=4、cache=False、seed=0、deterministic=True、EMA。单卡单进程，无 DDP |
| 数值 | FP32，AMP/TF32/half 均关闭。训练期间每轮用 EMA 做 FP32 验证。FP16 仅作测速 |
| 优化器 | AdamW，lr0=0.0001，lrf=1.0，betas=(0.9,0.999)，weight_decay=0.0001，cos_lr=False |
| 预热 | warmup_epochs=2000 在本仓库按 **2000 次迭代** 解释，每轮 650 步，约第 4 轮初达到 0.0001 后保持恒定。warmup_bias_lr=0.0，warmup_momentum=0.8 |
| 增强 | mosaic、close_mosaic、mixup、copy_paste 全为 0。HSV 0.015/0.7/0.4，translate=0.1，scale=0.5，fliplr=0.5，flipud、degrees、shear、perspective 全为 0。rect=False，fraction=1.0 |
| 输出 | 每轮验证，max_det=300，plots=True。完整训练参数、数据解析结果和运行时核验见各组 args.yaml、_data/data.yaml、recipe_check.json |

## 在 Linux 服务器运行

脚本依赖服务器现有完整 RT-DETR 仓库与 `ultralytics_rtdetr` 环境，Python 3.10+、PyTorch CUDA、Matplotlib、pycocotools。若缺少 COCO 库，可在同一环境中执行 `python -m pip install pycocotools`。仓库 YAML 中的绝对路径无效时，原有数据加载器会查找相邻的 DUT-Anti-UAV 目录。也可以给启动命令加前缀 `DATA=/绝对路径/DUT-Anti-UAV.yaml`。

如果使用独立压缩包，将其传到项目根目录后执行一次 `python -m zipfile -e UAV_R18_T_200_Suite.zip .`。压缩包只含本目录。以下命令均在项目根目录执行。

### 仅读取配置

```bash
bash UAV_R18_T_200_Suite/launch.sh --dry-run
python -m unittest UAV_R18_T_200_Suite.test_protocol -v
```

### 正式启动，需用户确认后执行

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main && conda activate ultralytics_rtdetr && bash UAV_R18_T_200_Suite/launch.sh --execute
```

启动器检查三张卡是否可见、评测依赖和配置，然后通过 nohup 后台启动，打印主进程 PID、RUN 和日志跟踪命令。它不终止其他进程或保证空闲显存。每次显式启动都创建新目录，避免重复提交同一任务。

```text
runs/R18_T1_T8_200/DUT-Anti-UAV/<时间戳>_<随机串>/
  master.log  master.pid
  _logs/{R18,T1,T8,evaluation}.log
  00_Baseline_R18/   T1_ContextReturn/   T8_MeanDetail/
    args.yaml  recipe_check.json  _data/data.yaml
    results.csv  validation.csv
    weights/{best_e150.pt,best.pt,last.pt}
  _report/
    validation.md  comparison.md  selected_by_val.csv  evaluation_plan.json
    milestones.csv  stage_bests.csv  window_stats.csv  convergence.csv
    curves.csv  training_curves.{pdf,png}  convergence.{pdf,png}
    test_comparison.csv  summary.json
```

## 权重与指标口径

- 验证集评分保持仓库原生 `fitness = 0.1 × AP50 + 0.9 × AP50:95`，以训练器记录的分数为准，同分取靠后的轮次。第 150 轮保存完成后立即复制当时的 best.pt 为 best_e150.pt，包含第 150 轮。best.pt 继续覆盖至第 200 轮，last.pt 固定为第 200 轮。训练结束按仓库惯例统一保存 FP32 EMA，清除优化器。实际来源轮次和文件 SHA-256 写在 recipe_check.json。若 151–200 轮没有更高成绩，两个最佳权重允许相同。
- 训练脚本保留原始 results.csv，并在 validation.csv 记录每轮 P、R、AP50、AP75、AP50:95、fitness 与耗时。正式评测前检查三组完整 200 轮、参数、数据、初始化和九份权重。任一组失败都不进入 test。先生成验证报告及固定权重清单，test 不参与选择或排序。
- 关键轮次为 50、100、150、200。stage_bests.csv 按每 50 轮及从首轮开始的累计区间，列出各验证指标最大值及同轮指标。window_stats.csv 同时统计 131–150 与 181–200 轮的均值和总体标准差（ddof=0）。分析相对同期 R18 的单轮、峰值和窗口均值差。收敛速度用首次 5 轮滑动均值达到 R18 第 131–150 轮均值的轮次衡量，另报前 50/150 轮平均表现和实耗时。单个 seed 的跨轮标准差描述训练波动，不能推断跨 seed 显著性。
- 九份权重按固定顺序在卡 0 以 640、batch 8、FP32 评测同一 test。Precision、Recall、AP50、AP75、AP50:95 采用仓库原生 RTDETRValidator。额外报告 pycocotools 的 COCO_AP50、COCO_AP75、COCO_AP50_95 和 AP_small/medium/large，使用原图像素面积和标准 32²、96² 分界、maxDets=100。无对应真值的档位留空。
- 融合整机在 640 下统计参数量和 GFLOPs，记录实际计数后端。PyTorch FlopCounterMode 不可用时用 THOP 估算，部分函数算子可能漏计。FP32/FP16 各测 batch 1 和 16，CUDA Events 只测模型前向，排除数据加载和后处理。每种模式预热 20 次，3 轮各 50 次，轮换三组顺序。CSV 同报每批中位数与 P95 毫秒、每图摊销毫秒和 FPS，FPS = 1000 × batch / 每批中位毫秒。

### 仅重新生成报告或评测

将 RUN 设为启动器打印的那一个实验目录。以下两条独立执行，第一条只读训练与验证记录，第二条重新评测全部固定权重并刷新该次报告。

```bash
python -m UAV_R18_T_200_Suite.report --run "$RUN"
python -m UAV_R18_T_200_Suite.evaluate --run "$RUN" --device 0
```

### 本地验证范围

在一张 RTX 5060 Ti 上逐组执行两轮隔离短训，使用 24 张训练图、2 张验证图，真实 batch 8、640、FP32。用第一轮模拟快照分界，第二轮模拟终点。三组九份权重通过同一套加载、验证和四种模式短测速，冒烟模式只读验证集。另用测试序列核对了 150/151 轮边界、并列最优、分阶段统计和原图尺寸分桶。使用模拟进程验证三卡调度和失败中止逻辑。没有在本地运行正式 200 轮或读取 test 图像。
