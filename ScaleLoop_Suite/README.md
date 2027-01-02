# ScaleLoop_Suite：所有尺度共用一套算子，每个目标按自己的大小来量

只用 val，原生增强，不用预训练，只有一条前向通路，损失和匹配都是原生的。`B`、`QG` 与 `BalanceConv_Suite` 里的同名实验相同，已经跑过的不用重跑。

## 1. 结构

| 部分 | 做法 | 依据（原生 R18，val） |
|---|---|---|
| 骨干 | 均衡卷积 + 细节增益（`BalanceConv_Suite` 的 QG）。S3、S4、S5 都是 128 通道，是**同一个阶段连用三次**：步长 1 的 3×3 卷积核共用，每次的入口（步长 2）和 BatchNorm 各用各的 | 检测器只用到 S5 的 512 个方向里的 32 个、S4 的 256 个里的 64 个；64 px 以上的训练框只占 12%，只服务粗尺度的卷积核又宽又缺样本 |
| 颈部 | S2 用像素重排变成步长 8，归一化后加到 S3 的横向连接上。可选：金字塔各层共用一套卷积核 | 小于 16 px 的目标在 S3 上只占一两个格子 |
| 解码器 | 中心点移动、查询位置编码、特征层选择都按框的边长来量（`SizeWise_Suite`） | 原生解码器读哪一层几乎和目标大小无关 |

三个创新点：1 骨干（QG + 连用三次的尾部），2 颈部，3 解码器。`A` 后面的数字表示在原生 R18 上加了哪几个。

| 实验 | 骨干 | 颈部 | 解码器 | 参数量 | 用途 |
|---|---|---|---|---:|---|
| `B_Baseline` | 原生 | 原生 | 原生 | 20.08 M | 对照 |
| `A1_Backbone` | QG + 连用三次 | 原生 | 原生 | 9.79 M | 只加骨干 |
| `A2_Neck` | 原生 | 细节 + 共用核 | 原生 | 17.40 M | 只加颈部 |
| `A3_Decoder` | 原生 | 原生 | 按尺寸 | 20.08 M | 只加解码器 |
| `A12_BackboneNeck` | QG + 连用三次 | 细节 + 共用核 | 原生 | 7.10 M | 骨干 + 颈部 |
| `A13_BackboneDecoder` | QG + 连用三次 | 原生 | 按尺寸 | 9.79 M | 骨干 + 解码器 |
| `A23_NeckDecoder` | 原生 | 细节 + 共用核 | 按尺寸 | 17.40 M | 颈部 + 解码器 |
| **`FS_FullSharedNeck`** | QG + 连用三次 | 细节 + 共用核 | 按尺寸 | 7.10 M | 完整结构 |
| **`F_Full`** | QG + 连用三次 | 细节，各层各用一套核 | 按尺寸 | 9.85 M | 完整结构的另一个版本 |
| `QG_Backbone` | QG | 原生 | 原生 | 20.08 M | 对照：骨干的前一半 |
| `D_Decoder` | QG | 原生 | 按尺寸 | 20.08 M | 在 QG 上逐个加 |
| `N_DetailNeck` | QG | 细节，各层各用一套核 | 按尺寸 | 20.15 M | 同上 |
| `NS_SharedNeck` | QG | 细节 + 共用核 | 按尺寸 | 17.40 M | 同上 |
| `FSW_NarrowTail` | QG + 同样变窄，但不共用 | 细节 + 共用核 | 按尺寸 | 7.99 M | `FS` 的消融：收益来自共用还是来自变窄 |
| `FNG_FullNoGain` | QG 去掉细节增益 + 循环 | 细节 + 共用核 | 按尺寸 | 7.10 M | `FS` 的消融：细节增益贡献多少；与 `G`（原生 R18 + 细节增益，BalanceConv_Suite）配对 |
| `A1NG_BackboneNoGain` | QG 去掉细节增益 + 循环 | 原生 | 原生 | 9.79 M | `A1` 去掉细节增益；完整结构用 `FNG` 时，它是“只加骨干” |
| `A12NG_BackboneNeckNoGain` | QG 去掉细节增益 + 循环 | 细节 + 共用核 | 原生 | 7.10 M | `FNG` 换回原生解码器（创新点 1 + 2）；`FNG` 减它就是解码器在完整版里的贡献 |
| `FDN_FullDetailNorm` | QG 去掉细节增益 + 细节归一化 + 循环 | 细节 + 共用核 | 按尺寸 | 7.10 M | `FNG` 的首层加细节归一化（`detail_norm.py`，训练和推理相同，没有参数）；对照是 `FNG`。目标值 -0.2 按 DUT 训练图定，换数据集要重算：增强后与未增强训练图比值的中点。还没有训练结果 |
| `FSA_ShapesAdaptive` | QG 去掉细节增益 + 可学习形状 + 第一层卷积核随图片调整 + 循环 | 细节 + 共用核 | 按尺寸 | 7.12 M | `FSN` 把归一化放进第一层卷积（`adaptive.py`，训练和推理相同，不改图片，没有目标值）；对照是 `FNG` 和 `FSN`。五个种子、三个数据集：`bash ScaleLoop_Suite/run_seeds.sh 1`（0～3 卡）和 `2`（4～7 卡） |
| `FNN_FullNormOnly` | QG 去掉细节增益 + 细节归一化 + 循环 | 细节 + 共用核 | 按尺寸 | 7.10 M | `FSN` 去掉可学习形状；对照是 `FNG`，`FSN` 减它就是可学习形状的贡献。还没有训练结果 |
| `A1N_BackboneNormOnly` | 同 `FNN` | 原生 | 原生 | 9.79 M | 创新点 1 加细节归一化；对照是 `A1NG`。还没有训练结果 |
| `FSNC_ShapesNormConv` | `FSN` 的正式写法：归一化由第一层卷积自己完成，每张图一个 5×5 卷积核（`detail_norm.py` 的 `NormConvLayer`），训练和推理相同 | 细节 + 共用核 | 按尺寸 | 7.12 M | 等于创新点 1（`A1C`）+ 2（`A2`）+ 3（`A3`）；对照是 `B`。还没有训练结果 |
| `A1C_BackboneShapesNormConv` | 同 `FSNC` | 原生（卷积核的训练方式同 `FSNC`，推理时结构不变） | 原生 | 9.82 M | 创新点 1 单独；对照是 `B`。还没有训练结果 |
| `FNGD_FullDeeper` | QG 去掉细节增益 + 循环，每级 3 个残差块 | 细节 + 共用核 | 按尺寸 | 7.10 M | `FNG` 的循环骨干每级多走一遍第二个残差块的卷积核，只多了 BatchNorm；对照是 `FNG`。还没有训练结果 |
| `A1NGD_BackboneDeeper` | 同 `FNGD` | 原生 | 原生 | 9.79 M | `FNGD` 的骨干单独放在原生 R18 上；完整结构用 `FNGD` 时，它是“只加骨干”。还没有训练结果 |

`A1NGD_s9` 和 `FNGD_s9` 在 DUT 上用 4、5 卡，每张卡跑一个：`bash ScaleLoop_Suite/run_deeper_s9.sh`（先加 `smoke` 试跑，加 `status` 看进度）。

DUT 上的消融表（`B`、`A1NG`、`A2`、`A3`、`A12NG`、`FNG`，种子 6～10，都不带细节增益）：`python ScaleLoop_Suite/tools/ablation.py start --gpus 4,5,6,7`，只跑缺的，跑完的不动，中断的接着跑；先用 `smoke` 试跑，用 `status` 看进度。

种子可选 6～13。

共用的核在训练好的模型里只存一份，参数量按一份算。推理前 `fuse()` 会把 BatchNorm 并进卷积核，每次使用各有一份缩放过的核，所以融合后 `F` 是 10.53 M、`FS` 是 10.40 M、`FNGD` 是 11.29 M（原生 19.87 M）。论文里要写清楚是哪一种。

## 2. 筛选结果（不是正式结果）

筛选程序用 FP16，200 轮，学习率和增强与正式训练相同。表中是相对 QG 的领先，val AP50:95 / AP50。

| 结构 | 种子 | 对照：同一台机器的 QG，160～200 轮均值 | 对照：另一台服务器的 FP32 QG，120～136 轮 |
|---|---|---:|---:|
| `FS_FullSharedNeck` | 8 | **+1.16 / +0.30** | +0.98 / −0.10 |
| `NS_SharedNeck` | 8 | +0.90 / +0.22 | +0.59 / −0.23 |
| `N_DetailNeck` | 8 | +0.79 / +0.64 | +0.40 / +0.15 |

- `FS` 按目标大小看：小于 8 px +3.15，8～16 px +1.57，16～64 px 约为 0，64 px 以上 +2.35。
- 领先随训练变小：第 24～56 轮约 +2.1～+2.3，到 200 轮剩上面的数。
- 对 val 图像做自助抽样，AP50:95 的提升可靠（`FS` 95% 区间 +0.44～+1.60），AP50 的提升还不确定（−0.45～+0.89）。
- **骨干尾部**单独用没有再提高精度：到第 72 轮为止，相对同机 QG −0.05 / +0.04，相对另一台服务器的 QG 约 −0.6 / −0.3（到第 64 轮）。它省的是一半参数。
- **颈部**不配新解码器时没有提升：在 QG 上只加颈部，第 24 轮 −0.08，当时就停了。它要和按尺寸的解码器一起用，所以消融表里要有 `A23` 和 `A13`。
- 颈部共用核大约损失 0.4 AP50，所以 `F` 和 `FS` 都要训练后再定。

延迟（RTX 5060 Ti，FP16，相对原生 R18）：

| | 批量 8 | 批量 1 | GFLOPs |
|---|---:|---:|---:|
| `B_Baseline`（`QG` 融合后相同） | 30.3 ms | 10.7 ms | 58.0 |
| `N_DetailNeck` / `NS_SharedNeck` | +3.6% / +3.5% | +8.3% / +8.5% | 58.9 |
| `F_Full` / `FS_FullSharedNeck` | −4.5% / −4.0% | +6.4% / +6.8% | 47.7 |

## 3. 训练

### 论文用的 60 个实验：都在 `runs/final_model/<数据集>/`

| 数据集 | 原生 R18（`B`） | 创新点 1 / 2 / 3 单独（`A1C` / `A2` / `A3`） | 最终结构（`FSNC`） | 合计 |
|---|---:|---:|---:|---:|
| DUT | 5（迁移） | 5 + 5（迁移） + 5（迁移） | 5 | 25 |
| Det-Fly | 5（迁移） | 5 + 5 + 5 | 5 | 25 |
| TIB-Net | 5 | 不做消融 | 5 | 10 |

种子都是 6～10。20 个以前跑完的直接迁移，其余 40 个由同一个队列训练，每张卡最多 3 个程序（别的程序也算在内）。

```bash
python ScaleLoop_Suite/tools/pool.py check       # 每个实验的状态、每张卡还能加几个；不启动、不移动
python ScaleLoop_Suite/tools/pool.py move        # 把 20 个跑完的移到 runs/final_model；有一个不符合就一个都不动，旧位置留链接
python ScaleLoop_Suite/tools/pool.py start       # 后台训练；中断后再执行一次同样的命令就接着跑
python ScaleLoop_Suite/tools/pool.py status      # 进度和预计结束时间
python ScaleLoop_Suite/tools/pool.py stop        # 只停这个队列自己启动的训练
```

### 接力：每张卡 2 个，跑完一个自动补下一个

```bash
python ScaleLoop_Suite/tools/relay.py smoke --gpus 4,5,6       # 清单里每种结构试跑 2 轮，几分钟
python ScaleLoop_Suite/tools/relay.py start --gpus 4,5,6       # 正式开始，自动转到后台，退出登录不影响
python ScaleLoop_Suite/tools/relay.py status                   # 各跑到第几轮、每轮几分钟、预计什么时候全部跑完
python ScaleLoop_Suite/tools/relay.py add A13_s8 A13_s9        # 在末尾加实验，运行中也可以
python ScaleLoop_Suite/tools/relay.py drop A2_s11 A2_s12       # 从清单里去掉；正在跑的会停下
python ScaleLoop_Suite/tools/relay.py stop                     # 不再启动新的；加 --runs 连正在跑的一起停
```

默认清单是五个种子的消融，共 22 个：`B`、`QG` 只补种子 12（8～11 已有），`A1`、`A2`、`A3`、`FS` 各跑种子 8～12。先跑完每个部分的种子 8，再一个种子一个种子地跑 `FS`、`A1`、`A3`，单独颈部 `A2` 的其余种子在最后。清单在 `runs/ScaleLoop/relay/queue.txt`，一行一个，随时可以用编辑器调顺序。这个文件在第一次 `start` 时按默认清单生成，之后以它为准。

- 服务器重启、断电或 `stop` 之后，再执行一次同样的 `start`：跑完的不动，中断的从 `last.pt` 接着跑，没开始的照常排队。
- 某个实验报错不影响其他实验。它会自动重试，连续三次没有新的轮次才放弃；放弃的在 `status` 里列出，原因在 `relay.log`。一张卡上 10 分钟内就报错的，这张卡先歇 10 分钟，再错就歇 20、40 分钟。卡死的（1 小时没有新轮次）会结束后从断点接着跑。每个训练约占 7.1 GB 显存，卡上空闲不到 7.5 GB 时先等着。
- 不要直接 `kill` 某个训练，接力会把它续上；要去掉就用 `drop`。
- 用 `launch.sh` 手动启动的实验也算占位，不会重复启动。
- `B`、`QG` 由 `BalanceConv_Suite` 训练，结果在 `runs/BalanceConv/round_main/`，和前面几个种子放在一起；其余在 `runs/ScaleLoop/round_main/`。训练日志在 `runs/ScaleLoop/relay/logs/`。

### 手动启动

`JOBS=GPU:实验,...`，每张卡最多 2 个实验，一次全部启动，不排队。不加 `APPROVE_RUN=1` 只做检查。

```bash
# 三个创新点的消融，种子 8；对照 B_s8、QG_s8 用 BalanceConv_Suite 已经跑完的
JOBS=4:A1_s8,4:A2_s8,5:A3_s8,5:A13_s8,6:A23_s8,6:FS_s8 SMOKE=1 APPROVE_RUN=1 PROJECT=runs/ScaleLoop/smoke bash ScaleLoop_Suite/launch.sh      # 试跑 2 轮
JOBS=4:A1_s8,4:A2_s8,5:A3_s8,5:A13_s8,6:A23_s8,6:FS_s8 APPROVE_RUN=1 nohup bash ScaleLoop_Suite/launch.sh > scaleloop.out 2>&1 &
```

输出在 `runs/ScaleLoop/round_main/<实验>_native_e200/`，第 150 轮另存 `weights/best_e150.pt`。已有同名目录时会报错，不会覆盖。

### 中断后续训

用原来的 `JOBS`，最前面加上 `RESUME=1`。从 `last.pt` 接着跑，写回原目录；`last.pt` 损坏时自动改用 `best.pt`；已经跑完的不会动。随机数按种子和轮次重新设定，结果等价，但不会逐位相同。

```bash
JOBS=4:FS_s8,4:F_s8 RESUME=1 bash ScaleLoop_Suite/launch.sh                                                 # 只检查停在哪一轮
JOBS=4:FS_s8,4:F_s8 RESUME=1 APPROVE_RUN=1 nohup bash ScaleLoop_Suite/launch.sh > scaleloop_resume.out 2>&1 &
```

## 4. 看结果

```bash
python ScaleLoop_Suite/tools/compare.py --control B      # 相对同种子的原生 R18，每 10 轮的领先，AP50:95 和 AP50；消融表用这个
python ScaleLoop_Suite/tools/compare.py                  # 相对同种子的 QG
python ScaleLoop_Suite/tools/compare.py --judge FS_FullSharedNeck --epochs 191 200      # 按规则判定
```

同一台服务器上 `BalanceConv_Suite` 的 `B`、`QG` 会自动读取。判定规则：至少两个种子，AP50:95 平均领先不低于 +0.5（前 100 轮为 +0.3），每个种子都大于 0，AP50 平均不低于对照。

## 5. 测试和测速

```bash
python -m unittest ScaleLoop_Suite.tests.test_core -v
python -m unittest ScaleLoop_Suite.tests.test_relay -v      # 接力，不占显卡
python -m unittest ScaleLoop_Suite.tests.test_pool -v       # final_model 的迁移和队列，不占显卡
python ScaleLoop_Suite/tools/speed.py --dtype fp16 --out ScaleLoop_Suite/speed.json
```

## 6. 相关工作，论文里要引用

- 跨尺度共用卷积核：SEPC、WSMS-Net、MSWS-Net、TridentNet。它们在颈部、并行分支或多尺度输入之间共用；这里是骨干的相邻阶段共用同一组核，每次有自己的入口和 BatchNorm。
- 像素重排保留细节：SPD-Conv。
- 解码器：Plain DETR（框的重参数化）、AdaMixer（对数尺度和按尺度选层）。
