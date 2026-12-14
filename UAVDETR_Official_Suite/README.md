# UAV-DETR 双卡复现实验

此目录单独启动 [wd-sir/UAVDETR](https://github.com/wd-sir/UAVDETR/tree/e51d1d81bdf8e2c339344c5b5f3e5d22c8aa80ee)。第一次准备环境时通过 Git 下载上述固定提交，保存在本目录 .runtime/ 下。之后复用缓存并核验版本。运行时使用上游的 ultralytics、模型解析、训练器、数据增强、匹配器和损失实现。没有修改主项目的 ultralytics 或训练配方。

## 对照口径

- 输入压缩包 UAVDETR_Official_Suite.zip 的 SHA256 为 `a8b5b7c540b7d17bc495b8194e2331e78a595de825a03b1c081e77410a0e4bdf`。保留其中的模型 YAML，每次启动对照[上游模型](https://github.com/wd-sir/UAVDETR/blob/e51d1d81bdf8e2c339344c5b5f3e5d22c8aa80ee/ultralytics/cfg/models/UAV-DETR.yaml)解析后的结构。压缩包中的进程内注册和 loss 补丁由上游原生实现取代。
- 从[训练入口](https://github.com/wd-sir/UAVDETR/blob/e51d1d81bdf8e2c339344c5b5f3e5d22c8aa80ee/train.py)读取有效的 train 参数。其余参数来自[上游默认配置](https://github.com/wd-sir/UAVDETR/blob/e51d1d81bdf8e2c339344c5b5f3e5d22c8aa80ee/ultralytics/cfg/default.yaml)。正式运行仅替换数据集、设备和输出路径，使用项目内的 YAML 副本。上游默认 pretrained=True，但从 YAML 初始化，train.py 的 model.load 已注释。没有加载额外权重。
- 640、300 轮、全局 batch 16、workers 4、AdamW、lr0 0.0001、lrf 1、momentum 0.9、weight_decay 0.0001、warmup_epochs 2000 次迭代、warmup_bias_lr 0.1、seed 0、deterministic=True、AMP/余弦调度/mosaic/mixup 关闭。四尺度 WTConv、SWSA、SBA、RepNCSPELAN4、128 维 300 queries 3 层 Decoder，使用上游 Inner-CIoU (0.8) 和 NWD 等权组合。
- 每个实验独立 torchrun --standalone，2 个 rank 共训同一模型。上游训练器把 nbs 从默认 64 改成全局 batch 16，梯度累积为 1，每个进程训练 batch 8。初始 args.yaml 可能显示 nbs=64，查看 rank0.json 和 rank1.json 可核实生效值。验证由 rank 0 执行，batch 16。没有额外学习率缩放或 SyncBN 转换。
- 上游示例的数据集路径属于作者本机。本套件默认在本项目 DUT-Anti-UAV 划分上训练。数据、软件环境与双卡运行方式可能影响结果，不保证复现论文数字。环境依赖沿用当前 PyTorch + CUDA，非作者整机环境镜像。

## Linux 使用

在项目根目录激活服务器已有的 ultralytics_rtdetr 环境。首次准备需连接 GitHub，缺少依赖时还需连接 pip 源。脚本在 .runtime/venv 隔离补充依赖，不升级原环境中的 PyTorch。每个新 Python 进程先锁定上游代码，避免混入主项目同名模块。

```bash
bash UAVDETR_Official_Suite/prepare.sh
python -m unittest UAVDETR_Official_Suite.test_suite -v
```

双卡冒烟测试保留真实的 640 和 8+8，临时复制 32 张训练图与 2 张验证图，只跑 1 轮。此命令在前台运行。完成后检查两份 rank 记录、轮次与 best/last 权重。

```bash
UAVDETR_Official_Suite/.runtime/venv/bin/python -u UAVDETR_Official_Suite/train_uavdetr.py --dataset DUT-Anti-UAV --gpus 0,1 --smoke --execute
```

正式训练使用下列后台启动器。每次启动都另建目录，避免覆盖。可以指定任意两张空闲物理卡。外层 CUDA_VISIBLE_DEVICES 若已设置，所选卡必须在其可见范围内。

```bash
bash UAVDETR_Official_Suite/launch.sh --dataset DUT-Anti-UAV --gpus 0,1
```

使用自己的数据划分时加 `--data /absolute/path/to/data.yaml`。也可在四个数据集都准备好时按给定顺序同时运行四组，每组独占两张卡。该命令包括 DUT，不要与上面的正式训练重复启动。

```bash
bash UAVDETR_Official_Suite/launch.sh --datasets DUT-Anti-UAV Det-Fly TIB-Net NPS-Drones --gpus 0,1,2,3,4,5,6,7
```

默认查找 dataset/同名.yaml 或项目同级数据集目录，缺少独立验证集时停止。非标准布局请每组分别指定 --data。可以用训练脚本不带 --execute 预检，不占卡。

## 保存与评测

启动器打印 PID、总日志和每个数据集的 train.log。目录为 `Final_UAVDETR_Official/run_<时间>_<随机串>/<数据集>/`。冒烟目录使用 smoke_ 前缀。每个实验单独保存数据 YAML、标签缓存、设置和 rank 记录。正式训练子目录 train/ 内有 args.yaml、results.csv、weights/best.pt、weights/last.pt。请确认 train.log 有两条不同 rank 的 [READY]。评测时将路径换成对应的数据集目录。

```bash
UAVDETR_Official_Suite/.runtime/venv/bin/python UAVDETR_Official_Suite/val_uavdetr.py --run Final_UAVDETR_Official/run_实际批次/DUT-Anti-UAV --split test --device 0
```

check.py 默认在 CPU 检查 640 前向及小输入两步反向，可加 --gloo 验证两个 CPU 进程的梯度同步。以上均无法替代服务器上的双卡 NCCL 冒烟测试。
