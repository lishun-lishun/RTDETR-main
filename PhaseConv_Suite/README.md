# PhaseConv_Suite：双相位骨干、PhaseConv 与去 PAN 的 Neck

基线 B = 原生 RT-DETR-R18，训练增强也保持原生（2026-12-21 用户决定，不用 OneWarp）。从零训练，单帧 640，原始标签，同一划分。本套件只导入 `PhaseFDR_Suite`，不修改它。

## 1. 结构

| 组 | 内容 |
|---|---|
| B | 原生 R18，不改任何东西 |
| **D** | 双相位骨干：原图与错开 1 像素的图共用权重通过 Stem、S2、S3，在 S3 之后平均 |
| **DT** | D + 去掉 PAN 的 Neck（TDN） |
| **C** | D，且 S3 的卷积换成 PhaseConv，合并时保留“差”（PhaseMerge） |
| CT、DTFL、CTFL、M、CA | 备用组合与消融，未列入本轮 |

**为什么用双相位：** 步长 8 的特征只保留 64 个采样位置中的 1 个，目标移动 1 像素，小目标的框就会变。

**PhaseConv：** 把两个相位拆成 e = (x0 + x1) / 2 和 o = (x0 − x1) / 2，输出 y0 = We\*e + Wo\*o、y1 = We\*e − Wo\*o。

- Wo = We：两个共享权重的独立相位，即 Parallel Grid Pooling（arXiv 1803.11370）。
- Wo = 0：先平均再卷积，即模糊下采样。
- 交换两个输入，两个输出随之交换。初始 Wo = We，因此 C 与 D 从同一个函数开始训练。

相关工作必须引用：Parallel Grid Pooling、BlurPool、APS / LPS / TIPS（多相位采样）、G-CNN。新颖性只做了初步检索，投稿前要细查。

## 2. 依据（`reports/phase_bank_20261220`，只用 val）

冻结的原生 R18，不训练，只改结构，ΔAP50:95：

| 两个相位的合并位置 | E0 | B1 |
|---|---:|---:|
| 第三层卷积后 | −0.76 | −0.18 |
| 池化后 | −0.18 | −0.05 |
| S2 后 | +0.56 | +0.50 |
| **S3 后** | **+0.62** | **+0.63** |

合并太早没有收益。

**原生基线**上微调 3 轮，相对同权重、同样微调的对照（val，ΔAP50:95）：

| 结构 | E0 | B1 | 平均 | 平均 AP50 / AP75 |
|---|---:|---:|---:|---:|
| 双相位（D） | +1.03 | +0.39 | **+0.71** | +0.63 / +0.57 |
| 双相位 + 去 PAN（DT） | +0.80 | +0.56 | **+0.68** | +0.60 / +0.48 |

- 原生微调让对照自己下降了 0.34 / 0.48。与微调前的原始权重相比，D 为 +0.70 / −0.10，DT 为 +0.47 / +0.07。
- 收益与不训练时（+0.62 / +0.63）相当，没有看到训练带来额外收益。
- D 在 B1 上 ≥ 64 px 下降 1.75，DT 为 −0.23。

在 OneWarp 数据上微调 3 轮（换基线之前的结果，不能与上表混用）：

| 结构 | E0 | B1 | 平均 |
|---|---:|---:|---:|
| 双相位（D） | +0.70 | +0.87 | **+0.78** |
| PhaseConv 用于全部层（CA） | +0.72 | +1.04 | +0.88 |
| S2 减为 1 个残差块 | −1.75 | – | – |
| S2 减为 1 个残差块 + 双相位 | −0.96 | −1.16 | −1.06 |

- PhaseConv 比 D 多 0.10，在噪声范围内，**目前不能说它有额外收益**。
- CA 的 FP16 b8 延迟 +95%，不可用，所以 C 只在 S3 使用 PhaseConv。**C 这个版本没有单独做过微调筛选。**
- PhaseConv 没有在原生基线上筛选过。
- 以上都是从已有权重出发的短程微调、单个 seed，不能代替从零训练。

## 3. 延迟（RTX 5060 Ti，相对 B，`speed_5060ti.json`）

| 组 | 参数 M | GFLOPs | FP32 b1 | FP32 b8 | FP16 b1 | FP16 b8 |
|---|---:|---:|---:|---:|---:|---:|
| B | 19.87 | 58.0 | 18.52 ms | 80.85 ms | 10.92 ms | 30.68 ms |
| D | 19.87 | 78.3 | +19.8% | +32.0% | +10.9% | +48.7% |
| **DT** | 17.48 | 72.2 | +12.2% | +23.0% | +2.9% | **+40.1%** |
| C | 20.41 | 78.5 | +21.7% | +45.3% | +15.9% | +56.2% |
| CT | 18.02 | 72.4 | +15.1% | +36.7% | +6.4% | +47.6% |
| DTFL | 17.72 | 72.4 | +17.6% | +23.7% | +13.2% | +42.8% |

**DT 的 FP16 b8 为 +40%，超过原定的 35% 上限**，其余三项在限内。

## 4. 训练：第 1 轮（`main`，原生基线，seed 8 / 9，8 组）

默认 `AUG=native`。OneWarp 训练的结果不能与这一轮比较，也不能混在同一张表里。

```bash
GPUS=0,1,2,3,4,5,6,7 bash PhaseConv_Suite/launch.sh                              # 只检查
GPUS=0,1,2,3,4,5,6,7 SMOKE=1 APPROVE_RUN=1 bash PhaseConv_Suite/launch.sh          # 试跑 2 轮
GPUS=0,1,2,3,4,5,6,7 APPROVE_RUN=1 nohup bash PhaseConv_Suite/launch.sh > phaseconv.out 2>&1 &
```

只有 4 张卡时按 seed 分两批，每批包含自己的 B：

```bash
ONLY=B_s8,D_s8,DT_s8,C_s8 GPUS=0,1,2,3 APPROVE_RUN=1 nohup bash PhaseConv_Suite/launch.sh > phaseconv_s8.out 2>&1 &
ONLY=B_s9,D_s9,DT_s9,C_s9 GPUS=0,1,2,3 APPROVE_RUN=1 nohup bash PhaseConv_Suite/launch.sh > phaseconv_s9.out 2>&1 &   # 上一批结束后
```

**中断后续跑**（`tools/resume_one.py`，在原目录里从 `weights/last.pt` 接着训练，已完成的跳过）：

```bash
GPUS=0,1,2,3,4,5,6,7 bash PhaseConv_Suite/resume.sh                               # 只检查，列出每个模型停在第几个 epoch
GPUS=0,1,2,3,4,5,6,7 APPROVE_RUN=1 nohup bash PhaseConv_Suite/resume.sh > phaseconv_resume.out 2>&1 &
ONLY=D_DualPhase_s8,C_PhaseConv_s9 GPUS=0,1 APPROVE_RUN=1 nohup bash PhaseConv_Suite/resume.sh > phaseconv_resume.out 2>&1 &   # 只续其中几个
```

- 模型、EMA、AdamW 状态、best 分数和 epoch 数都从 `last.pt` 恢复，配方与锁定配方逐项核对。
- 断点之后的数据顺序、增强和去噪噪声按 seed 与断点 epoch 重新播种，否则会重放第 1、2…个 epoch 的数据。因此续跑结果与不中断时等价，但不是逐位相同。
- `results.csv` 先截到 `last.pt` 的 epoch（原文件保存为 `results.csv.bak_<epoch>`）；断点 epoch 写入 `recipe_check.json` 的 `resumed_after_epoch`。
- 若 `last.pt` 在写入时损坏，加载会报错；这时只能从头重训该组。

评估：

```bash
python PhaseConv_Suite/tools/evaluate.py --round main --out phaseconv_main.json > eval_phaseconv.txt 2>&1
```

## 5. 判定规则（训练前写定，val，`best_e150.pt`，两个 seed）

1. **D、DT、C 相对 B：** AP50:95 ≥ +0.5，AP75 ≥ +0.8，AP50 ≥ −0.1，两个 seed 都为正，COCO 口径平均为正。
2. **C 相对 D：** AP50:95 ≥ +0.2 且两个 seed 都为正，否则保留更简单、更快的 D。
3. ≥ 64 px 平均低于 −1.0 时判为 `PASS EXCEPT LARGE TARGETS`，论文必须写明。
4. 抖动比（候选 / 对照，< 16 px）只报告，不参与判定。

单次 AP50:95 的标准差约 0.33，两个 seed 平均差的标准误也约 0.33，所以接近门槛的结果需要再补 seed；第 2 条只能发现较大的差别。

## 6. 测试

```bash
python -m unittest PhaseConv_Suite.tests.test_core PhaseConv_Suite.tests.test_rules -v
```
