# ScaleLoop_Suite：所有尺度共用一套算子，每个目标按自己的大小来量

只用 val，原生增强，不用预训练，只有一条前向通路，损失和匹配都是原生的。`B`、`QG` 与 `BalanceConv_Suite` 里的同名实验相同，已经跑过的不用重跑。

## 1. 结构

| 部分 | 做法 | 依据（原生 R18，val） |
|---|---|---|
| 骨干 | 均衡卷积 + 细节增益（`BalanceConv_Suite` 的 QG）。S3、S4、S5 都是 128 通道，是**同一个阶段连用三次**：步长 1 的 3×3 卷积核共用，每次的入口（步长 2）和 BatchNorm 各用各的 | 检测器只用到 S5 的 512 个方向里的 32 个、S4 的 256 个里的 64 个；64 px 以上的训练框只占 12%，只服务粗尺度的卷积核又宽又缺样本 |
| 颈部 | S2 用像素重排变成步长 8，归一化后加到 S3 的横向连接上。可选：金字塔各层共用一套卷积核 | 小于 16 px 的目标在 S3 上只占一两个格子 |
| 解码器 | 中心点移动、查询位置编码、特征层选择都按框的边长来量（`SizeWise_Suite`） | 原生解码器读哪一层几乎和目标大小无关 |

| 实验 | 骨干尾部 | 解码器 | 颈部 | 参数量 | 用途 |
|---|---|---|---|---:|---|
| `B_Baseline` | 原生 | 原生 | 原生 | 20.08 M | 对照 |
| `QG_Backbone` | 原生宽度 | 原生 | 原生 | 20.08 M | 对照 |
| `D_Decoder` | 原生宽度 | 按尺寸 | 原生 | 20.08 M | 只加解码器 |
| `N_DetailNeck` | 原生宽度 | 按尺寸 | 细节 | 20.15 M | 再加颈部 |
| `NS_SharedNeck` | 原生宽度 | 按尺寸 | 细节 + 共用核 | 17.40 M | 颈部共用核 |
| `R_Loop` | 连用三次 | 原生 | 原生 | 9.79 M | 只换骨干尾部 |
| `RD_LoopDecoder` | 连用三次 | 按尺寸 | 原生 | 9.79 M | |
| **`F_Full`** | 连用三次 | 按尺寸 | 细节 | 9.85 M | 完整结构，颈部各层用自己的核 |
| **`FS_FullSharedNeck`** | 连用三次 | 按尺寸 | 细节 + 共用核 | 7.10 M | 完整结构，颈部也共用核 |
| `FSW_NarrowTail` | 同样变窄，但不共用 | 按尺寸 | 细节 + 共用核 | 7.99 M | `FS` 的消融：收益来自共用还是来自变窄 |

除 `B` 外都带均衡卷积和细节增益。种子可选 8～13。

共用的核在训练好的模型里只存一份，参数量按一份算。推理前 `fuse()` 会把 BatchNorm 并进卷积核，每次使用各有一份缩放过的核，所以融合后 `F` 是 10.53 M、`FS` 是 10.40 M（原生 19.87 M）。论文里要写清楚是哪一种。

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
- `R_Loop` 单独用没有提高精度：到第 64 轮为止，相对同机 QG −0.14 / +0.06，相对另一台服务器的 QG 约 −0.6 / −0.2。连用三次省的是参数，精度要靠和解码器、颈部一起用。
- 颈部共用核大约损失 0.4 AP50，所以 `F` 和 `FS` 都要训练后再定。

延迟（RTX 5060 Ti，FP16，相对原生 R18）：

| | 批量 8 | 批量 1 | GFLOPs |
|---|---:|---:|---:|
| `B_Baseline`（`QG` 融合后相同） | 30.3 ms | 10.7 ms | 58.0 |
| `N_DetailNeck` / `NS_SharedNeck` | +3.6% / +3.5% | +8.3% / +8.5% | 58.9 |
| `F_Full` / `FS_FullSharedNeck` | −4.5% / −4.0% | +6.4% / +6.8% | 47.7 |

## 3. 训练

`JOBS=GPU:实验,...`，每张卡最多 2 个实验。不加 `APPROVE_RUN=1` 只做检查。

```bash
JOBS=4:FS_s8,4:F_s8 SMOKE=1 APPROVE_RUN=1 PROJECT=runs/ScaleLoop/smoke bash ScaleLoop_Suite/launch.sh      # 试跑 2 轮
JOBS=4:FS_s8,4:F_s8,5:FS_s9,5:F_s9 APPROVE_RUN=1 nohup bash ScaleLoop_Suite/launch.sh > scaleloop.out 2>&1 &
```

输出在 `runs/ScaleLoop/round_main/<实验>_native_e200/`，第 150 轮另存 `weights/best_e150.pt`。已有同名目录时会报错，不会覆盖。

### 中断后续训

用原来的 `JOBS`，加上 `RESUME=1`。从 `last.pt` 接着跑，写回原目录；`last.pt` 损坏时自动改用 `best.pt`；已经跑完的不会动。随机数按种子和轮次重新设定，结果等价，但不会逐位相同。

```bash
JOBS=4:FS_s8,4:F_s8 RESUME=1 bash ScaleLoop_Suite/launch.sh                                                 # 只检查停在哪一轮
JOBS=4:FS_s8,4:F_s8 RESUME=1 APPROVE_RUN=1 nohup bash ScaleLoop_Suite/launch.sh > scaleloop_resume.out 2>&1 &
```

## 4. 看结果

```bash
python ScaleLoop_Suite/tools/compare.py                  # 相对同种子的 QG，每 10 轮的领先，AP50:95 和 AP50
python ScaleLoop_Suite/tools/compare.py --control B      # 相对原生 R18
python ScaleLoop_Suite/tools/compare.py --judge FS_FullSharedNeck --epochs 191 200      # 按规则判定
```

同一台服务器上 `BalanceConv_Suite` 的 `B`、`QG` 会自动读取。判定规则：至少两个种子，AP50:95 平均领先不低于 +0.5（前 100 轮为 +0.3），每个种子都大于 0，AP50 平均不低于对照。

## 5. 测试和测速

```bash
python -m unittest ScaleLoop_Suite.tests.test_core -v
python ScaleLoop_Suite/tools/speed.py --dtype fp16 --out ScaleLoop_Suite/speed.json
```

## 6. 相关工作，论文里要引用

- 跨尺度共用卷积核：SEPC、WSMS-Net、MSWS-Net、TridentNet。它们在颈部、并行分支或多尺度输入之间共用；这里是骨干的相邻阶段共用同一组核，每次有自己的入口和 BatchNorm。
- 像素重排保留细节：SPD-Conv。
- 解码器：Plain DETR（框的重参数化）、AdaMixer（对数尺度和按尺度选层）。
