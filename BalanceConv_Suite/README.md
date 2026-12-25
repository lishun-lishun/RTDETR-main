# BalanceConv_Suite：均衡卷积 + 细节增益（只改 R18 骨干的卷积）

只用 val，原生增强，不用预训练。neck、解码器、损失、匹配都是原生的。

## 1. 结构

| 实验 | 改动 | 说明 |
|---|---|---|
| `QG_Balance_DetailGain` | 骨干 23 个卷积换成均衡卷积，第一个卷积再加细节增益 | 本方法 |
| `G_DetailGain` | 只有第一个卷积的细节增益 | 消融 |
| `B_Baseline` | 原生 R18 | 对照 |

- **均衡卷积**：`W = c · V`，优化器更新的是 V；`c = sqrt(F_S5 / fan_in)` 是按每层输入连接数算出的固定系数（第一层约 13，S5 的 3×3 卷积为 1）。初始函数和原生 R18 相同，各层训练时以相同的相对速度更新。
- **细节增益**：训练时第一个卷积的输入按图随机增强横向、纵向的最细一级细节，`g ~ U(0, 1)`；推理时关闭。
- **推理**：`merge()` 合并成普通卷积，权重能直接载入原生 R18，参数量和计算量不变。

## 2. 已有结果（val AP50:95，相对同种子原生 R18 的领先，每 10 轮平均）

| 实验 | 种子 | 21–30 轮 | 31–40 轮 | 41–50 轮 | 之后 |
|---|---|---|---|---|---|
| QG | 8 | +4.03 | +3.69 | +3.31 | +3.12（51–58 轮） |
| QG | 9 | +4.72 | +4.24 | +4.03 | +4.03（51–57 轮） |
| G | 8 | +0.59 | +0.54 | +0.57（到 45 轮） | — |
| G | 9 | +0.57 | +0.26 | +0.48 | +0.57（51–56 轮） |

这批训练在 45–58 轮时停止，还没有 200 轮的结果；QG 的领先随训练在缩小，最终结论以 150、200 轮为准。

## 3. 训练

`JOBS=GPU:实验,...`，每张卡最多 2 个实验。不加 `APPROVE_RUN=1` 只做检查。

```bash
JOBS=4:QG_s8 SMOKE=1 APPROVE_RUN=1 PROJECT=runs/BalanceConv/smoke bash BalanceConv_Suite/launch.sh      # 试跑 2 轮
JOBS=4:QG_s8,4:QG_s9,5:G_s8,5:G_s9,6:B_s8,6:B_s9 APPROVE_RUN=1 nohup bash BalanceConv_Suite/launch.sh > balanceconv.out 2>&1 &
```

多个种子（注册了 8～13）。每张卡放同一个种子的一对，已经跑过的种子不要再写：

```bash
JOBS=4:B_s9,4:QG_s9,5:B_s10,5:QG_s10,6:B_s11,6:QG_s11 APPROVE_RUN=1 nohup bash BalanceConv_Suite/launch.sh > seeds.out 2>&1 &
```

输出在 `runs/BalanceConv/round_main/<实验>_native_e200/`，第 150 轮另存 `weights/best_e150.pt`。已有同名目录时会报错，不会覆盖。

### 中断后续训

服务器重启等原因中断时，从 `last.pt` 接着跑，写回原目录；`last.pt` 损坏时自动改用 `best.pt`。随机数按种子和轮次重新设定，结果等价，但不会逐位相同。

```bash
python BalanceConv_Suite/tools/resume.py                                    # 只检查：每个实验停在哪一轮
nohup python BalanceConv_Suite/tools/resume.py 4:B_s9,4:QG_s9 > resume.out 2>&1 &      # GPU:实验，每张卡最多 2 个
```

## 4. 看结果

```bash
python BalanceConv_Suite/tools/compare.py                                                   # 每 10 轮 AP50:95 和 AP50 的领先，所有种子的均值和标准差
python BalanceConv_Suite/tools/compare.py --judge QG_Balance_DetailGain --epochs 141 150    # 按规则判定
```

判定规则：至少两个种子，AP50:95 平均领先 ≥ +0.3 且每个种子都为正，AP50 的平均值不低于对照。所有开始训练的种子都算，不能挑。

对照默认用本套件的 `B_Baseline`；同一台服务器上已有的 `runs/PhaseConv/round_main`、`restart_main` 里同种子的 `B_Baseline` 也会自动读取。

## 5. 测试和测速

```bash
python -m unittest BalanceConv_Suite.tests.test_core -v
python BalanceConv_Suite/tools/speed.py --out BalanceConv_Suite/speed.json
```
