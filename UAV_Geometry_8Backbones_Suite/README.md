# K01–K08 与双基线实验

在 RTDETR-main 根目录运行下列命令。套件只依赖当前项目和 PyTorch 环境。训练和测速需要 CUDA。推荐使用支持 `torch.utils.flop_counter` 的 PyTorch 版本。

## 模型与对照

| 实验 | 改动 | 需要验证的性质 |
|---|---|---|
| 00_Baseline_R18 | 原生 R18 | 同一批次的速度参照 |
| 00_Baseline_HRNet | BaseHRNetV2W18，显式关闭内部预训练 | 同一批次的精度参照 |
| K01_LatePyramidNet | P4 和 P5 从同一深层 P3 独立生成 | P4 的改变不影响 P5 |
| K02_MeanConsistentNet | 将 P3 的每个 2×2 区域均值向 P4 投影插值 | 校正前后区域内两点差值不变 |
| K03_BipolarNet | 将正负局部极值偏差与步长卷积拼接 | 常量偏移不改变极值偏差 |
| K04_RevStageNet | P3 和 P4 的通道加性耦合 | 同尺度耦合块可以逆向恢复 |
| K05_CovarianceNet | 对 16 通道中心化特征做归一化协方差衰减 | 约束分支的能量不增 |
| K06_ScaleCommutatorNet | 两种下采样顺序共享同一卷积 | 逐点线性对照的交换差为零 |
| K07_MomentAlignedNet | 对三个 4×4 下采样核施加一阶矩约束 | 约束在融合后写入普通卷积核 |
| K08_TransportNet | 五方向局部传输并屏蔽越界方向 | 传输分支逐通道总和保持不变 |

新骨干均在 640 输入下输出 128×80×80、256×40×40、512×20×20 三个张量。HRNet 保持原生输出通道 36、72、144。十组都使用原生输入映射、AIFI [1024, 8]、四处深度 3 的 RepC3 [256, 0.5]、RTDETRDecoder [nc, 256, 300, 4, 8, 3]。没有教师、辅助监督或损失补丁。各模型可能同时存在通道宽度和深度差异，筛选出候选后仍需等预算单因素消融。

## 安装和测试

```bash
python UAV_Geometry_8Backbones_Suite/install.py --apply
python UAV_Geometry_8Backbones_Suite/install.py --check
python -m unittest UAV_Geometry_8Backbones_Suite.test_geometry -v
```

安装器只在 `ultralytics/nn/tasks.py` 中注册八个类和对应的多输出分支。重复执行不会重复插入。十份 YAML 已随套件提供。若要重新生成，执行 `python UAV_Geometry_8Backbones_Suite/specs.py`。

## 独立速度与结构检查

在一张空闲 GPU 上执行。也可附加 `--structure-only`，只在 CPU 核对融合、前向和模型规模。

```bash
python -u UAV_Geometry_8Backbones_Suite/speed_gate.py --device 0 --only all
```

零训练检查使用一次固定随机样本的 BN 统计校准，避免随机初始化的 HRNet 在 FP16 下溢出。此过程只作用于用于测速的临时模型，无梯度、无参数更新，不修改训练模型、权重或训练配方。正式评测直接加载训练权重。

- 结果保存在 `runs/geometry_8backbones/_gate/gate.tsv` 和 `gate.json`。
- 融合前后核对三个 Decoder 输入和 300 个输出，必要时对齐因 top-k 同分而置换的查询。再次融合必须保持输出一致。
- 参数按融合后整机统计。优先采用 PyTorch FlopCounterMode，缺失时使用 THOP，记录计数器名称。部分逐元素、池化及访存操作不会计入 GFLOPs。只在同一计数器下比较。
- 每组与 R18 在同一张卡上交替测速。三种模式均报告每张图中位耗时、P95、FPS 和相对耗时。默认预热 20 次，每轮测 50 次，共 3 轮。
- 约束为新模型 9–13M、≤48 GFLOPs，FP16 b16 及 FP32 b1 的耗时分别 ≤ 配对 R18 的 1.05 倍。FP16 b1 单独报告。退出码 0 表示当前项目全部通过，1 表示检查或推理错误，2 表示超预算或超时。结构检查没有速度结论。队列可用 `--only` 选择过关模型。

## 训练协议

`train_single_exp.py` 中的 `ANTI_DETR_RECIPE` 是十组唯一的正式配方。每个进程从模型 YAML 独立初始化。开训前核对模板和生成的 args.yaml，在训练器就绪后检查实际 AdamW、批量、累积步数、AMP、TF32、确定性开关及模型 dtype。训练结束再次读取 args.yaml，检查 CSV 连续轮数、损失、best.pt 和 last.pt。通过后写入 recipe_check.json。

- 150 轮，patience=0，imgsz=640，实际 batch=8，梯度累积 1，workers=4，seed=0，deterministic=True，plots=True。
- AdamW，lr0=0.0001，lrf=1.0，weight_decay=0.0001，momentum=0.937，warmup_epochs=2000，warmup_momentum=0.8，warmup_bias_lr=0.0。
- pretrained、amp、cos_lr、half 和 TF32 均关闭。mosaic、close_mosaic、mixup、copy_paste 全部为 0。max_det=300。
- 采用本轮明确指定的 AdamW beta1=0.937。仓库共享 YAML 仍为 0.9。当前脚本不采用旧入口的 micro_batch=2 与四步累积，也不乘四放大 warmup。此仓库将 warmup_epochs 解释为数据迭代数。历史 0.707 仅作参照。
- PyTorch 的 deterministic=True 在本项目中使用 warn_only=True。CUDA grid_sample 反向可能存在不可消除的数值差异。可选 TensorBoard 计算图追踪可能对 RT-DETR 的无标注输入发出警告，训练有效性以训练器和文件核对结果为准。

## 先跑两轮冒烟

```bash
python -u UAV_Geometry_8Backbones_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3,4,5,6,7 --only all --smoke --execute
python UAV_Geometry_8Backbones_Suite/verify_runs.py --smoke
python UAV_Geometry_8Backbones_Suite/eval_10exps.py --smoke --device 0 --warmup 2 --iters 4 --rounds 1
```

冒烟使用 train 里按文件名排序的 24 张有标注图片、val 的 2 张有标注图片，复制到各自输出目录，只训练 2 轮。每轮 3 个完整 batch。只使用验证集做冒烟评测，不能将这些数值写成正式精度。保存到 `runs/geometry_8backbones/_smoke/DUT-Anti-UAV/`，不会覆盖正式结果。

## 正式训练

单卡示例，物理 GPU 6 上运行 K07。

```bash
python -u UAV_Geometry_8Backbones_Suite/train_single_exp.py --exp K07 --device 6 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --execute
```

Linux 八卡后台运行。建议在独立日志目录启动，避免覆盖上次日志。

```bash
log=$(mktemp -d -p . geometry_logs_XXXXXX) && { nohup python -u UAV_Geometry_8Backbones_Suite/train_queue.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3,4,5,6,7 --only all --execute >"$log/master.log" 2>&1 </dev/null & echo "PID=$! LOG=$log/master.log"; }
```

- 不加 `--execute` 只打印计划。队列按 R18、HRNet、K01 至 K08 的顺序发放，首批八个，空卡按顺序补位。每个进程只看到一张 GPU，绝不启用 DDP。已有 CUDA_VISIBLE_DEVICES 时，指定的物理编号必须属于可见范围。首次加载数据时同项目下的标签缓存会串行初始化。
- `--only r18,hrnet,K02,K07` 可选择子集。`--project` 改变根目录，需要训练、验收、评测三者使用相同路径。默认训练输出为 `runs/geometry_8backbones/DUT-Anti-UAV/<实验名>/weights/best.pt` 和 `last.pt`。分进程日志在同级 `_logs/<批次>/`。
- **仅在明确要删除选定实验旧结果时加 `--force-restart`**。开启后先删除对应实验子目录再创建。正式和冒烟使用不同路径。未开启时已有完整结果会通过核验后跳过，残缺或配方不符的目录会报错，不会追加旧 CSV。正在运行的实验受进程锁保护。
- 自定义数据可通过 `--data` 指定含 path、train、val、test、names 的 YAML。仓库默认 DUT 路径未挂载时会检查仓库同级的 DUT-Anti-UAV 目录，包括双层同名目录。

## 正式统一评测

```bash
python UAV_Geometry_8Backbones_Suite/verify_runs.py
python -u UAV_Geometry_8Backbones_Suite/eval_10exps.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --split test
```

先用 `--split val` 做模型选择，冻结选择后再运行 test。同卡评测只读取当前项目内核验完毕的 best.pt，使用 FP32 计算精度，速度用独立副本测试。只选部分模型时会自动包含同批 R18。结果写入 `_eval_summary/<split>/` 下的 summary_11cols.tsv、summary_detailed.csv、summary.json 和 summary_report.md。详细表包含逐档 AP 和相对同批基线的百分点差值。若产生非有限预测，对应速度标记为 INVALID，保留其他测量和精度并返回非零状态。
