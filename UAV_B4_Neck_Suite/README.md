# B4 的八组等参数 Neck 实验

## 研究问题

原始 [B4](../UAV_10Backbones_Suite/backbones.py) 已将经语义门控的 P2 细节折叠进 80 通道的 P3。原生 Neck 把 P3 投影到 256 通道，并将 P4 上采样后在 80×80 网格上拼接，经过 128 通道的 RepC3 隐层后再返回 256 通道。这个结构有两个值得检验的问题。

1. 粗尺度信息在一个 2×2 小格内完全相同。三层高分辨率空间卷积是否都值得保留？融合能否保留 B4 已经编码的局部差异？
2. 原始 PAN 将混合了 P4 信息的 F3 再送回 P4。重复携带同一份上下文对定位、误检和召回有什么影响？

这些是可验证的假设。原模型是否损失了有用细节，仍须结合完整训练的检测结果判断。

## 数学约束与消融

设 X 为第 13 层投影后的 P3，Y 为第 11 层 40×40 上下文，A 为 2×2 平均池化，U 为 2 倍最近邻上采样，R 为原版 RepC3，方括号表示通道拼接。定义 D(X) = X − U(A(X))。

主方案 N02 使用 **F = X + U(R([Y, A(X)]))**。由于 A(U(Z)) = Z，直接得到 D(F) = D(X)。这保证每个 2×2 格内、每个通道的相对差值保持不变。约束只作用于投影后的 P3，不能推出信息无损、去噪或检测精度必然提高。保留的局部变化也可能来自背景。

| 编号 | 对照 | 改动 | 优先检查 |
| --- | --- | --- | --- |
| N00 | 原始 B4 | 沿用 04_B4_FullStage1_S3.yaml | 所有指标的配对参照 |
| N01 P3Residual | N00 | 保持 80×80 融合，输出加 X | 单独检验直接旁路，核对 AP75 |
| N02 CellResidual | N01 | 原 RepC3 整体移到 40×40，更新量回到 P3 | 检验格内差异约束和实际延迟 |
| N03 PeakContrast | N02 | 用 2×2 最大值减均值作为粗尺度摘要 | 当微弱目标被平均时能否改善召回，关注纹理误检 |
| N04 BoundedGain | N02 | 改为 X × U(2 sigmoid(R))，门控增益限定在 0 到 2 之间 | 检验抑制背景的效果与召回代价 |
| N05 SplitRefine | N01、N02 | 前两层空间卷积在 40×40，另一投影分支与最后一层在 80×80 | 检验保留一次精细空间修正是否值得，观察 AP75 至 AP90 |
| N06 DualScale | N02 | P4 上也应用相同的父网格更新，在 20×20 处理来自 P5 的上下文 | 检验二级约束的速度收益及定位代价 |
| N07 NativePAN | N02 | 解码器仍接收 F，PAN 起点改用 X | 检验重复回传上下文造成的影响 |
| N08 DetailPAN | N07 | PAN 只接收 D(X)，均值项由 P4 路径负责 | 检验去掉低频回传对小目标定位与大目标召回的影响 |

八组是同一研究问题的竞争方案和消融对照。最终选型以验证集为准。建议先看 N02，再比较 N06、N08 是否带来额外收益。N01 是保留原计算量的直接对照。N05 用于检验粗网格更新是否过强。没有额外教师、训练损失或第四尺度检测头。为控制预算，首轮暂缓了动态采样、额外的高分辨率注意力以及新增 P2 检测头。

## 训练一致性

- 直接复用 [B4 训练器](../UAV_10Backbones_Suite/train_single_exp.py) 的 load_base_cfg_overrides。150 轮，batch 8，640，4 workers，AdamW，lr0 0.0001，lrf 1.0，β₁ 0.9，weight_decay 0.0001，warmup 2000 步，AMP 和余弦退火均关闭，seed 0，deterministic 开启，mosaic、mixup 和 copy_paste 关闭。
- 训练器 pretrained=False，同时原 B4 骨干构造参数为 True。沿用 W18 前端权重。启动后检查实际匹配的张量，将来源、哈希、默认 BN 警告和训练参数存入 b4_run.json。若日志提示 W18 的 BN 统计全部为默认值，先核实文件来源，必要时设置 RTHRNET_PRETRAINED 指向与历史 B4 一致且已验证的文件。不能只凭加载成功认定它是已训练权重。
- 每个 YAML 都从原 B4 模板生成，仅添加 b4_neck 选择项。解析后由 [necks.py](necks.py) 复用已有层修改连接。B4 前端、AIFI、三尺度 256 通道、300 个查询、Decoder、匹配与损失保持不变。DUT 单类模型训练态 12,250,164 参数，融合后 11,411,806 参数。
- 依赖同一仓库中的 UAV_10Backbones_Suite、UAV_Geometry_8Backbones_Suite、RTDETR_Exp31_32_Ablation 和 ultralytics。队列与评测工具复用了现有通用函数，训练配方取自 B4。只发本文件夹时，在同一版本项目根目录运行一次 install.py --apply 补齐两个解析入口。已注册时重复执行不会改变文件。

## 服务器启动

以下命令在已有的 RTDETR-main 仓库根目录执行。安装、单元测试及八卡任务预览不启动训练。

```bash
python UAV_B4_Neck_Suite/install.py --apply && python -m unittest UAV_B4_Neck_Suite.test_suite -v && python -u UAV_B4_Neck_Suite/train_queue.py --gpus 0,1,2,3,4,5,6,7 --only all --data dataset/DUT-Anti-UAV.yaml
```

本轮跳过 GPU 1，GPU 0、2、3、4、5、6 依次运行 N01 至 N06。GPU 7 同时启动 N07 和 N08 两个独立进程，分别保存日志和权重。两组各用 batch 8，需给两组都预留显存。脚本先预览任务，再使用原 B4 的线程和内存分配环境变量后台启动，打印队列 PID 与唯一的 master 日志路径。

```bash
bash UAV_B4_Neck_Suite/launch_8.sh --gpus 0,2,3,4,5,6,7 --share-gpu 7 --force-restart
```

--gpus 列出互不重复的物理卡号。--share-gpu 只为指定卡追加一个并发进程。去掉 --share-gpu 7 时，七张卡会先启动七组，最后一组等待空闲卡。若八张卡均可用，需要恢复原先每卡一组的安排，改用以下命令。两条启动命令只选一条。

```bash
bash UAV_B4_Neck_Suite/launch_8.sh --force-restart
```

--force-restart 将本套件同名旧实验移动到 _previous，再从空目录开始。省略时跳过已完成实验，从有效 last.pt 恢复未完成实验。原 Final_UAV_10Backbones 不会被覆盖。每个任务的训练输出位于 Final_UAV_B4_Necks/DUT-Anti-UAV/实验名/，含 weights/best.pt、weights/last.pt、results.csv、args.yaml、b4_run.json。队列日志位于同级 _logs 时间戳子目录。各项目内的锁防止重复运行同名任务。

单卡单组、可选的本轮 B4 参照、八组短测的示例如下。三条独立选择，避免与正式队列同时占用同一张卡。

```bash
CUDA_VISIBLE_DEVICES=6 python -u UAV_B4_Neck_Suite/train_single_exp.py --exp N02 --device 0 --data dataset/DUT-Anti-UAV.yaml --execute
python -u UAV_B4_Neck_Suite/train_queue.py --gpus 0 --only N00 --data dataset/DUT-Anti-UAV.yaml --execute
python -u UAV_B4_Neck_Suite/train_queue.py --gpus 0,1,2,3,4,5,6,7 --only with_base --smoke --execute
```

all 只启动八个新方案，with_base 增加 N00。--smoke 使用隔离目录 _smoke 和 24 张训练图、2 张验证图，跑 2 轮。仅检查训练、保存、加载和评测是否可用。

## 结构检查与正式评测

空闲单卡执行零训练配对测速。额外计算 128 输入下原生检测损失与反向传播，640 输入下融合前后的特征及预测误差。对照每组全部参数初值与融合后参数量。结果写入 Final_UAV_B4_Necks/_gate/。

```bash
python -u UAV_B4_Neck_Suite/verify.py --device 0 --backward --benchmark
```

完整训练结束后用同一张空闲卡评测。默认优先使用本套件 N00，缺少时读取原始 04_B4_FullStage1_S3。也可通过 --reference 指定原 B4 实验目录。校验配方和轮数，若历史记录没有 W18 哈希会提示。默认在 val 上选型，锁定结构后再用 --split test 和 --only 指定最终方案。

```bash
python -u UAV_B4_Neck_Suite/evaluate.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --only all --split val
```

评测输出在 Final_UAV_B4_Necks/DUT-Anti-UAV/_eval_summary/val/。标准表为 summary_11cols.tsv。详细 CSV 记录相对 B4 的 AP 变化（百分点）、逐级 AP、配对延迟比值和原 B4 的 γ。val_P3_detail_relative_change 为均匀抽取验证图计算的 ‖D(F)−D(X)‖₂ / ‖D(X)‖₂，仅反映特征变化。--probe-images 0 可关闭。测速不含预处理、后处理和该诊断。

论文报告应对入选模型补充重复训练、匹配初始化与同卡测速。验证集改善与推理耗时同时达标后再描述为精度和速度共同提升。

## 本地验证记录

[本地检查表](local_checks.tsv) 记录原版和八个候选的参数、计算量及延迟，负的延迟变化表示更快。使用 RTX 5060 Ti 和 PyTorch 2.7.0，输入 640×640，单类别。对每个候选与原 B4 交替进行 CUDA 事件计时，使用合成输入和融合后的整网，统计每图耗时中位数。首测预热 6 次，每轮 12 次，共 2 轮。N02、N06、N08 复测预热 10 次，每轮 25 次，共 4 轮。比较分母为各自配对的 B4。表中空白表示没有复测，代码压缩包内的 measurements 目录保留两轮原始统计。

N02 两次配对的 FP16 b16 和 FP32 b1 延迟均下降。N06 的计算量最低，FP32 b1 复测慢了 2.0%。N08 的 FP32 b1 复测慢了 6.7%。测试期间单图推理时间有波动，需在空闲目标卡复核。

九组均完成了两轮冒烟训练与权重重新加载。两张验证图上的 P3 格内差异约束只用于查错，冒烟阶段 AP 均为零。本机 W18 文件的哈希以 c87cb83c 开头，前端的 BN 运行统计为全默认值。核验服务器与历史 B4 的初始化来源后再做正式比较。本次没有执行 150 轮训练。
