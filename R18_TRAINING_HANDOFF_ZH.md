# RT-DETR 无人机检测训练交接

**当前主基线为 Base_R18，在 SURE 套件中用 `--exp E0` 调用。** 当前批次为 E6–E13，使用 DUT-Anti-UAV 单类别数据、150 轮、纯 FP32、随机初始化。八个实验各占一张卡，E0 需要单独启动。

| 项目 | 位置 |
|---|---|
| 仓库 | [lishun-lishun/RTDETR-main](https://github.com/lishun-lishun/RTDETR-main/tree/codex/uav-research-integration) |
| 分支与核对版本 | `codex/uav-research-integration` · [537d503](https://github.com/lishun-lishun/RTDETR-main/commit/537d50325bb76fcc11bef5f551579044cb06f616) |
| Windows 工作区 | `E:\code\RT-DETR\RTDETR-main` |
| 4090 服务器工作区 | `/home/aigc/disk1/LiShun/muchuan/RTDETR-main` |
| Conda 环境 | `ultralytics_rtdetr` |
| 现有八组训练记录 | `runs/SURE_MUG_V2/E*_seed0_e150/` |

## 1. 项目结构

下列路径均相对于仓库根目录。训练使用仓库自带的 `ultralytics`。

| 路径 | 用途 |
|---|---|
| [dataset/DUT-Anti-UAV.yaml](dataset/DUT-Anti-UAV.yaml) | 单类 UAV 的数据划分 |
| [ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml](ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml) | 原生 Base_R18 网络结构 |
| [ultralytics/cfg/anti_detr_default.yaml](ultralytics/cfg/anti_detr_default.yaml) | 训练配方源文件 |
| [ultralytics/nn/tasks.py](ultralytics/nn/tasks.py) | 模型解析、RTDETRDetectionModel、SURE 模块接入与损失入口 |
| [ultralytics/nn/modules/block.py](ultralytics/nn/modules/block.py) · [head.py](ultralytics/nn/modules/head.py) | 原生残差块和 RTDETRDecoder |
| [ultralytics/models/rtdetr/train.py](ultralytics/models/rtdetr/train.py) · [ultralytics/engine/trainer.py](ultralytics/engine/trainer.py) | RT-DETR 训练器、数据加载、优化器、预热、EMA 和保存 |
| [UAV_Scratch_8_Suite/train_single_exp.py](UAV_Scratch_8_Suite/train_single_exp.py) | 当前入口导入的 `recipe()`，校验并返回正式训练参数。注意目录中 `Scratch` 与 `8` 之间有下划线 |
| [UAV_Geometry_8Backbones_Suite/runtime.py](UAV_Geometry_8Backbones_Suite/runtime.py) | 数据路径解析、单卡绑定、FP32 设置和冒烟数据抽取 |
| [SURE_HNP_Suite/tools/generate.py](SURE_HNP_Suite/tools/generate.py) · [configs/generated/](SURE_HNP_Suite/configs/generated/) | E0–E13 的配置定义和实际训练 YAML |
| [SURE_HNP_Suite/modules/sure_core.py](SURE_HNP_Suite/modules/sure_core.py) · [mug_math.py](SURE_HNP_Suite/modules/mug_math.py) | P3 后的特征分支、辅助监督、双门目标和置信度计算 |
| [SURE_HNP_Suite/training.py](SURE_HNP_Suite/training.py) · [tools/train_one.py](SURE_HNP_Suite/tools/train_one.py) | 配对初始化、单实验训练、运行时检查和逐轮记录 |
| [SURE_MUG_V2/launch_v2.sh](SURE_MUG_V2/launch_v2.sh) → [SURE_HNP_Suite/launch_8.sh](SURE_HNP_Suite/launch_8.sh) | V2 默认选择 E6–E13，调用共用启动器，再逐卡调用 `train_one.py` |

历史名称 `00_Baseline_R18` 对应 `UAV_Scratch8_Suite/configs/00_Baseline_R18.yaml`，原服务器目录为 `Final_UAV_Scratch8/DUT-Anti-UAV/00_Baseline_R18/`。当前同批对照统一使用 E0。旧目录仅用于查历史记录。

## 2. Base_R18 配置

训练 ID 为 `E0`，完整名称为 `E0_R18_Baseline`。[E0 配置](SURE_HNP_Suite/configs/generated/E0_R18_Baseline.yaml)与原生 `rtdetr-r18.yaml` 的内容一致。模板保留 `nc: 80`，实际构造时传入 `nc=1`，类别为 `0: UAV`。缩放参数为 `l: [1.0, 1.0, 1024]`。

| 部分 | 结构 | 输入 640×640 时的输出 |
|---|---|---|
| Stem，层 0–3 | 三个 3×3 ConvNormLayer，通道 32、32、64，步长 2、1、1，ReLU，随后 3×3 MaxPool，步长 2，填充 1 | 64×160×160 |
| P2，层 4 | BasicBlock × 2，通道 64 | 64×160×160 |
| P3，层 5 | BasicBlock × 2，通道 128 | 128×80×80 |
| P4，层 6 | BasicBlock × 2，通道 256 | 256×40×40 |
| P5，层 7 | BasicBlock × 2，通道 512 | 512×20×20 |
| 原生 Neck，层 8–25 | 256 通道投影，P5 使用 `AIFI[1024,8]`。自顶向下两次最近邻上采样、自底向上两次步长 2 卷积，四处 Concat 后各用 `RepC3[256,0.5]`，每处重复数 3 | 三层均为 256 通道，尺寸分别为 80²、40²、20² |
| 原生 Decoder，层 26 | 输入层 `[19,22,25]`，YAML 参数 `[nc,256,300,4,8,3]` | 3 个尺度，合计 8,400 个空间位置，300 个查询 |

- BasicBlock 使用仓库的 `variant='d'`。P3–P5 首块主路下采样，捷径使用均值池化和 1×1 投影。检测只接收 P3/8、P4/16、P5/32，不增加 P2 检测头。
- Decoder 隐藏维度 256，每头每层特征图采样 4 点，8 个注意力头，3 层解码，前馈维度 1024，`dropout=0`。去噪参数为 `nd=100`、`label_noise_ratio=0.5`、`box_noise_scale=1.0`。
- E0 使用原生 [RTDETRDetectionLoss](ultralytics/models/utils/loss.py)，`use_vfl=True`。按分类、L1、GIoU 的顺序，匈牙利匹配代价权重为 `2/5/2`，检测损失权重为 `1/5/2`。E0 不启用 SURE 模块或其辅助损失。

## 3. 数据及训练要求

数据入口为 `dataset/DUT-Anti-UAV.yaml`。使用原划分，本地核对为训练 5,200 张、验证 2,600 张、测试 2,200 张。目录对应 `images/{train,val,test}` 和 `labels/{train,val,test}`。训练和选权重用 train、val，test 留给最终评测。

仓库数据 YAML 的 `path` 指向另一台服务器。使用仓库自带 YAML 且该路径下找不到 `images` 时，加载器依次检查仓库上一级的 `DUT-Anti-UAV/` 和 `DUT-Anti-UAV/DUT-Anti-UAV/`。预检时核对 `[PLAN]` 打印的训练目录，实际解析结果见每组的 `_data/data.yaml`。若数据另存，给启动脚本传 `DATA=/实际路径/DUT-Anti-UAV.yaml`，给 Python 入口传 `--data`。

正式训练的公共参数如下，包含 `recipe()` 对基础 YAML 补充的四项。

```yaml
epochs: 150
patience: 0
batch: 8
gradient_accumulation: 1
imgsz: 640
workers: 4
cache: false
pretrained: false
resume: false
optimizer: AdamW
lr0: 0.0001
lrf: 1.0
momentum: 0.9
weight_decay: 0.0001
warmup_epochs: 2000
warmup_momentum: 0.8
warmup_bias_lr: 0.0
cos_lr: false
amp: false
half: false
mosaic: 0.0
close_mosaic: 0
mixup: 0.0
copy_paste: 0.0
max_det: 300
seed: 0
deterministic: true
plots: true
```

| 项目 | 实际行为 |
|---|---|
| 初始化 | 完全从零训练，禁止加载 ImageNet、COCO 或历史权重。每组按相同 seed 构造全新 E0，实验组复用该次随机初始化的原生层参数及缓冲区，并校验 SHA-256。新增模块独立初始化 |
| 批量与设备 | 一组一张卡、一个进程，无 DDP。每次实际前向 8 张，每步更新一次。基础 YAML 中 `micro_batch=2`、`test_batch=16` 只参与配方核对。训练器按 `batch×2` 创建验证加载器，常规验证批量为 16 |
| 数值精度 | 训练纯 FP32，关闭 AMP、TF32 和 cuDNN benchmark，启用 EMA。启动器设置 `NVIDIA_TF32_OVERRIDE=0`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4` |
| 学习率 | 本仓库将 `warmup_epochs=2000` 按 **2,000 个 batch 迭代**处理。每轮 650 步，约第 4 轮初达到 0.0001，随后保持不变。AdamW 的 `betas=(0.9,0.999)` |
| 其他继承设置 | `hsv_h=0.015`、`hsv_s=0.7`、`hsv_v=0.4`、`translate=0.1`、`scale=0.5`、`fliplr=0.5`，`flipud/degrees/shear/perspective=0`，`rect=False`、`fraction=1.0`、`val=True`、`split=val`。完整配置以每组 `args.yaml` 为准 |

## 4. 当前八组实验

E6–E13 在原始 P3 输出之后插入一个 `SureHNP`，输出仍为 128 通道，同时送往后续骨干和 Neck。后续层号顺延，Decoder 输入索引改为 `[20,23,26]`，三尺度、Neck 和 Decoder 的内部配置保持不变。E0–E7 属于第一版，E8–E13 属于第二版。

| 默认物理卡 | 实验 ID 与名称 | 路由输出 | 尺度监督 | 效用监督 |
|---:|---|---|---|---|
| 0 | E6_Utility_HNP | 四模式 | 关 | 联合 KL |
| 1 | E7_SURE_HNP | 四模式 | 开 | 联合 KL |
| 2 | E8_Marginal_Dynamic | 双门 | 关 | 关 |
| 3 | E9_Marginal_Scale | 双门 | 开 | 关 |
| 4 | E10_Marginal_Utility | 双门 | 关 | 共享置信度 |
| 5 | E11_Marginal_SURE | 双门 | 开 | 共享置信度 |
| 6 | E12_GateConfidence_Utility | 双门 | 关 | 逐门置信度 |
| 7 | E13_GateConfidence_SURE | 双门 | 开 | 逐门置信度 |

八组共用投影宽度 16、双环半径 2 和 3、探针宽度 32、残差系数 `alpha=0.1`。以下为 SURE 分支参数，仅在对应功能启用时生效。

```yaml
probe_weight: 0.1
scale_weight: 0.1
utility_weight: 0.1
warmup_epochs: 10
ramp_epochs: 10
temperature: 0.3
min_gap: 0.05
neg_per_gt: 8
neg_cap: 32
empty_neg: 16
ignore_cells: 1
```

这里的 `sure_hnp.warmup_epochs=10` 单独控制效用损失。第 1–10 轮其系数为 0，第 11–20 轮逐步升到 0.1。特征分支、探针和已启用的尺度监督从第 1 轮开始参与训练。

## 5. 服务器训练命令

以下均在 Linux Bash 下执行。先进入已检出目标分支的项目目录并激活环境。

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main && conda activate ultralytics_rtdetr && git branch --show-current && git rev-parse --short HEAD
```

### 仅检查配置和数据路径

两行分别检查 E0 和现有八组。`APPROVE_RUN=0` 只打印计划、校验配置与数据路径，不启动训练。

```bash
APPROVE_RUN=0 SMOKE=0 ONLY=E0 GPUS=0 DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=150 SEED=0 BATCH=8 PROJECT=runs/SURE_MUG_V2 bash SURE_MUG_V2/launch_v2.sh
APPROVE_RUN=0 SMOKE=0 ONLY=E6,E7,E8,E9,E10,E11,E12,E13 GPUS=0,1,2,3,4,5,6,7 DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=150 SEED=0 BATCH=8 PROJECT=runs/SURE_MUG_V2 bash SURE_MUG_V2/launch_v2.sh
```

### E0 两轮冒烟验证

在可用的 0 卡前台运行。`SMOKE=1` 使用 24 张训练图和 2 张验证图，输出在 `$out/_smoke/`。

```bash
mkdir -p runs && out=$(mktemp -d runs/SURE_smoke_XXXXXX) && APPROVE_RUN=1 SMOKE=1 ONLY=E0 GPUS=0 DATA=dataset/DUT-Anti-UAV.yaml SEED=0 BATCH=8 PROJECT="$out" bash SURE_MUG_V2/launch_v2.sh
```

### 单卡后台训练 Base_R18

以下命令只启动 E0。`GPUS=0` 指物理 0 卡，可按空闲卡号调整。

```bash
mkdir -p runs && out=$(mktemp -d runs/SURE_R18_XXXXXX) && { nohup env APPROVE_RUN=1 SMOKE=0 ONLY=E0 GPUS=0 DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=150 SEED=0 BATCH=8 PROJECT="$out" bash SURE_MUG_V2/launch_v2.sh >"$out/master.log" 2>&1 </dev/null & echo "PID=$! OUT=$out LOG=$out/master.log"; }
```

### 八卡后台复现 E6–E13

这是单独重跑八组的命令。已有八组运行时不要重复启动，也不要和上面的 E0 同时占用 0 卡。`ONLY` 与 `GPUS` 按位置一一配对。

```bash
mkdir -p runs && out=$(mktemp -d runs/SURE_MUG_V2_XXXXXX) && { nohup env APPROVE_RUN=1 SMOKE=0 ONLY=E6,E7,E8,E9,E10,E11,E12,E13 GPUS=0,1,2,3,4,5,6,7 DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=150 SEED=0 BATCH=8 PROJECT="$out" bash SURE_MUG_V2/launch_v2.sh >"$out/master.log" 2>&1 </dev/null & echo "PID=$! OUT=$out LOG=$out/master.log"; }
```

每条正式命令都会打印 PID 和新建的 `OUT` 目录。新目录用于保护已有结果。直接使用 `train_one.py` 时，`--exp` 取 E0–E13，`--project` 指向输出根目录，`--device` 指定物理卡，添加 `--execute` 才启动。若同名实验目录已存在，训练入口会退出。

### 查看当前八组进度和保存内容

读取现有批次各自最新一轮。查看上述新批次时把 `runs/SURE_MUG_V2` 换成该次输出的 `OUT`。

```bash
for f in runs/SURE_MUG_V2/E*_seed0_e150/results.csv; do [ -f "$f" ] || continue; echo "$f"; tail -n 1 "$f" | tr -d " "; done
```

| 相对输出根目录的路径 | 内容 |
|---|---|
| `master.log`、`_logs/seed0_*/E*.log` | 上述后台命令的总日志和逐组训练日志 |
| `E0_R18_Baseline_seed0_e150/` | E0 正式训练目录。其他组沿用 `<完整实验名>_seed0_e150/` |
| 每组的 `args.yaml`、`_data/data.yaml`、`recipe_check.json` | 训练参数、实际数据路径、训练与验证样本数、设备、原生参数哈希、EMA 和 TF32 状态 |
| 每组的 `results.csv`、`weights/best.pt`、`weights/last.pt` | 逐轮训练损失与验证指标、最佳和最后一轮权重 |
| SURE 实验的 `sure_metrics.jsonl` | 每轮分支诊断。E0 无该文件 |

正式训练完成时，入口核验 150 轮记录与权重，写入 `recipe_check.json` 的 `completed=true` 并输出 `[VERIFIED]`。训练期间该字段为 `false`。
