请接手我的 RT-DETR 微小无人机检测项目。先阅读交接文件 `R18_TRAINING_HANDOFF_ZH.md` 和下列源码，按当前基线与训练协议理解项目。本次只交接训练环境和复现方式，保留已有实验、日志及权重，不自动修改代码或启动任务。

## 仓库与当前工作

- GitHub 分支为 [codex/uav-research-integration](https://github.com/lishun-lishun/RTDETR-main/tree/codex/uav-research-integration)，本次核对版本为 `537d503`。
- 本地工作区为 `E:\code\RT-DETR\RTDETR-main`。4090 服务器目录为 `/home/aigc/disk1/LiShun/muchuan/RTDETR-main`，Conda 环境为 `ultralytics_rtdetr`。
- 使用仓库内的 `ultralytics`。原生模型在 `ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml`，模型解析在 `ultralytics/nn/tasks.py`，训练器在 `ultralytics/models/rtdetr/train.py` 和 `ultralytics/engine/trainer.py`。
- 当前已启动的批次是 E6–E13，结果在 `runs/SURE_MUG_V2/E*_seed0_e150/`。先查看各自 `results.csv` 和 `recipe_check.json` 确认进度。该批次不含 E0。
- `SURE_MUG_V2/launch_v2.sh` 调用 `SURE_HNP_Suite/launch_8.sh` 和 `SURE_HNP_Suite/tools/train_one.py`。实验配置在 `SURE_HNP_Suite/configs/generated/`，初始化在 `SURE_HNP_Suite/training.py`，分支实现在 `SURE_HNP_Suite/modules/sure_core.py` 与 `mug_math.py`。E6/E7 为第一版四模式路由，E8–E13 为第二版双门路由，新增模块均接在骨干 P3 输出之后。

## 唯一主基线 Base_R18

当前套件使用 `--exp E0`，对应 `E0_R18_Baseline.yaml`，即原生 RT-DETR-R18。历史名称为 `00_Baseline_R18`。模型 YAML 的 `nc: 80` 在构造时覆盖为单类 `nc=1`。

Stem 为三个 3×3 卷积，通道 32/32/64，步长 2/1/1，随后是步长 2 的最大池化。P2–P5 分别为 64/128/256/512 通道，每阶段 2 个 BasicBlock。检测仅用 P3/8、P4/16、P5/32，输入 640 时分别为 80×80、40×40、20×20。保留原生 Neck 和 Decoder，不加 P2 检测头。Neck 使用 256 通道、AIFI[1024,8]、四处 RepC3[256,0.5]，每处重复 3 次。E0 的 RTDETRDecoder 输入层为 [19,22,25]，参数为 [nc,256,300,4,8,3]。保持原生匈牙利匹配与检测损失。E0 关闭所有 SURE 分支及辅助监督。

## 正式训练要求

数据为 `dataset/DUT-Anti-UAV.yaml`，类别 0 为 UAV，训练/验证/测试分别为 5200/2600/2200 张。保持原有划分，使用 val 选权重，test 仅作最终评测。

以 `ultralytics/cfg/anti_detr_default.yaml` 和 `UAV_Scratch_8_Suite/train_single_exp.py` 中的 `recipe()` 为准。所有模型随机初始化，不加载 ImageNet、COCO 或历史 checkpoint。单卡单进程，无 DDP，纯 FP32，关闭 TF32，启用 EMA。

```python
dict(
    epochs=150, patience=0, batch=8, gradient_accumulation=1,
    imgsz=640, workers=4, cache=False, pretrained=False, resume=False,
    optimizer="AdamW", lr0=0.0001, lrf=1.0, momentum=0.9, weight_decay=0.0001,
    warmup_epochs=2000, warmup_momentum=0.8, warmup_bias_lr=0.0,
    cos_lr=False, amp=False, half=False, mosaic=0.0, close_mosaic=0,
    mixup=0.0, copy_paste=0.0, max_det=300, deterministic=True, seed=0, plots=True,
)
```

每卡真实 batch 为 8。`warmup_epochs=2000` 在这个仓库中按 2000 次迭代计算。另有 `sure_hnp.warmup_epochs=10`，仅控制已开启的效用监督，第 11–20 轮逐步升至完整权重。各组附加参数见 `SURE_HNP_Suite/tools/generate.py` 的 `SPECS` 和 `SETTINGS`。

## 复现命令

在服务器项目根目录和上述 Conda 环境下执行。以下命令供用户明确需要重跑时使用。先预检 E0，核对数据路径和实际参数。

```bash
APPROVE_RUN=0 SMOKE=0 ONLY=E0 GPUS=0 DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=150 SEED=0 BATCH=8 PROJECT=runs/SURE_MUG_V2 bash SURE_MUG_V2/launch_v2.sh
```

单独训练 E0 时使用空闲的物理 0 卡。

```bash
mkdir -p runs && out=$(mktemp -d runs/SURE_R18_XXXXXX) && { nohup env APPROVE_RUN=1 SMOKE=0 ONLY=E0 GPUS=0 DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=150 SEED=0 BATCH=8 PROJECT="$out" bash SURE_MUG_V2/launch_v2.sh >"$out/master.log" 2>&1 </dev/null & echo "PID=$! OUT=$out LOG=$out/master.log"; }
```

重新训练当前八组时，物理卡 0–7 依次对应 E6–E13。两个正式命令均使用 0 卡，避免同时启动。

```bash
mkdir -p runs && out=$(mktemp -d runs/SURE_MUG_V2_XXXXXX) && { nohup env APPROVE_RUN=1 SMOKE=0 ONLY=E6,E7,E8,E9,E10,E11,E12,E13 GPUS=0,1,2,3,4,5,6,7 DATA=dataset/DUT-Anti-UAV.yaml EPOCHS=150 SEED=0 BATCH=8 PROJECT="$out" bash SURE_MUG_V2/launch_v2.sh >"$out/master.log" 2>&1 </dev/null & echo "PID=$! OUT=$out LOG=$out/master.log"; }
```

正式命令会打印新输出目录 `OUT`，每个实验保存 `args.yaml`、`recipe_check.json`、`results.csv`、`weights/best.pt` 和 `weights/last.pt`。E6–E13 另有 `sure_metrics.jsonl`。
