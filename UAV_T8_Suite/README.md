# T8_MeanDetail 骨干消融

所有命令在仓库根目录执行。默认只跑 V1–V8，目标目录为
`Final_UAV_T8/DUT-Anti-UAV/<实验名>/`。原始 R18 与 T8 可单独跑作同批对照。

## 启动

```bash
# 预检，不训练
bash UAV_T8_Suite/launch_8.sh --dry-run

# 八卡后台并行，GPU 0 至 7 顺序对应 V1 至 V8
GPUS=0,1,2,3,4,5,6,7 ONLY=all bash UAV_T8_Suite/launch_8.sh

# 单卡按 V1 至 V8 顺序排队，和八卡命令任选其一
GPUS=0 ONLY=all bash UAV_T8_Suite/launch_8.sh

# 只跑单个模型，前台
python -u UAV_T8_Suite/train_single_exp.py --exp V6 --device 0 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --execute
```

启动器内置 nohup，打印队列 PID 与 master 日志路径。每个子进程只看见分配到的一张物理卡，进程内使用逻辑卡 0。请将 GPUS 限定在当前允许使用的卡内。不同实验独立优化，无 DDP。可用 `DATA=/path/to/dataset.yaml` 指定服务器上的单类别数据配置。默认使用仓库的 DUT 配置及共享数据路径解析逻辑。

可选 `ONLY=V1,V3`、`ONLY=controls`（R18 与 T8）、`ONLY=full`（八组及两个对照）。默认拒绝已有实验目录。明确指定 `--force-restart` 时先将对应旧目录移到 `_previous/` 再从零开始。输出包含 `args.yaml`、`recipe_check.json`、`results.csv`、`weights/best.pt`、`weights/last.pt`。队列日志在数据集目录的 `_logs/`。

## 设计与约束

继承原始 T8 的 Stem 和三尺度接口。输出通道为 128、256、512，步长为 8、16、32。原生 AIFI、四个 RepC3、三层 300 查询 Decoder 和损失保持一致。V4 与 V8 只在骨干内使用 P2，未增加第四个检测尺度。

| 实验 | 相对原版 T8 的改动 | 部署参数 M | GFLOPs |
|---|---|---:|---:|
| V1_AdaptiveSplit | 每通道学习减去的均值比例，初值 1 | 19.873 | 58.013 |
| V2_DetailCarry | 对变换后的残差取均值，通过初值为零的 tanh 系数传入下一层 | 19.873 | 58.013 |
| V3_ContextDetail | 低分辨率上下文经 1×1 投影和两倍 sigmoid 调制细节，初始倍率 1 | 19.955 | 58.118 |
| V4_EarlySplit | 将 P2 第二块改为处理细节，更新后池化，P3 首块改为步长 1 | 19.873 | 58.013 |
| V5_DualBand | 两个频带在各自分辨率上各产生一半通道，在第二个卷积前拼接 | 19.873 | 56.597 |
| V6_MeanPreserve | 将细节更新投影到局部零均值空间，保证加法后、ReLU 前均值不变 | 19.873 | 58.013 |
| V7_RepDetail | 首次激活前并联 3×3、1×1 和恒等 BN，推理合并成 3×3 | 19.873 | 58.013 |
| V8_ContextReturn | 将初始 P4 回流到 P2，依次修正 P3 和 P4，保留 T8 的两次分解 | 19.996 | 59.114 |

表中为单类别、640 正方形输入、融合后整机、PyTorch FlopCounterMode 统计。部分逐元素和访存操作未计入，速度须另测。V1–V3 在相同随机种子下初始输出与原 T8 相同。

复用 `UAV_Scratch_8_Suite` 的配方核验和队列，锁定 `ultralytics/cfg/anti_detr_default.yaml`。150 轮，真实 batch 8，梯度累积 1，640，AdamW，lr0=0.0001，lrf=1.0，momentum=0.9，warmup 2000 次迭代，seed 0，deterministic=True。随机初始化，不加载检查点，不启用 AMP、TF32、余弦调度或 Mosaic。

## 验证与评测

```bash
python -m unittest UAV_T8_Suite.test_suite -v
python UAV_T8_Suite/speed_gate.py --structure-only --only full
python UAV_T8_Suite/speed_gate.py --device 0 --only all --require-speed
python -u UAV_T8_Suite/train_queue.py --gpus 0 --only all --smoke --execute
python UAV_T8_Suite/evaluate.py --smoke --audit-only
python -u UAV_T8_Suite/evaluate.py --device 0 --only all --split val
python -u UAV_T8_Suite/evaluate.py --device 0 --only all --split test
```

测速使用随机初始化模型与 R18 配对，`--require-speed` 检查 FP16 b16、FP32 b1 延迟均不超过 R18 的 1.05 倍。冒烟只取 24 张训练图和 2 张验证图，训练 2 轮，保存在独立的 `Final_UAV_T8/_smoke/` 下。正式评测只读取完成训练并通过审计的模型，指定 `--only full` 需要同时完成两个对照。先以验证集选型，测试集用于最终报告。
