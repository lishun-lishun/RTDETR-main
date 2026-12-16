# SPARC_Suite：PTQ 与 CA-DN

针对 Base_R18 在 DUT-Anti-UAV 上的两类置信度排序失效，提供两项只在训练期生效的改进。问题证据和方法设计见 [方案文档](../reports/sparc_detr_innovation_design_zh.md)。

| 方法 | 针对的问题 | 推理开销 | 新增参数 |
|---|---|---|---|
| **PTQ** 像素容差质量目标 | VFL 用 IoU 作软标签，极小目标即使框得一样准，分数也更低 | 0 | 0 |
| **CA-DN** 背景干扰去噪 | 单类别下 DN 的标签噪声失效，从未训练 Decoder 拒绝远处的背景干扰物 | 0 | 0 |

**不修改 ultralytics 核心文件。** 训练入口在构建原生 R18 后，把 Decoder 换成子类 `SparcDecoder`，并设置 `SparcCriterion`。保存权重时临时换回原生类，所以 `best.pt` 和 `last.pt` 都是纯 RT-DETR，不依赖本套件即可加载、评测和部署。

## 文件

| 路径 | 作用 |
|---|---|
| [core.py](core.py) | `ptq_iou`、`SparcCriterion`、`mine_clutter`、`SparcDecoder`、`attach`、`plain` |
| [specs.py](specs.py) | P0–P7 的定义与轮数 |
| [tools/generate.py](tools/generate.py) | 生成并校验 `configs/generated/*.yaml`。P0、P6 与原生 `rtdetr-r18.yaml` 逐字节一致，其余在其后追加 `sparc` 块 |
| [tools/train_one.py](tools/train_one.py) | 单实验入口：配对初始化、运行时审计、逐轮 `sparc_metrics.jsonl`、权重纯净性检查 |
| [launch_8.sh](launch_8.sh) | 8 卡启动器，默认 P0–P7 依次对应 GPU 0–7 |
| [tools/diagnose.py](tools/diagnose.py) | 机制诊断：按尺寸统计候选覆盖率、top-1 命中、漏检分类、分数与 IoU 的关系 |
| [tools/summarize.py](tools/summarize.py) | 汇总同一项目的 P0–P7，给出相对同批基线的差值 |
| [tests/test_sparc.py](tests/test_sparc.py) | 9 项 CPU 单元测试 |

## 实验

协议与 Base_R18 相同：`anti_detr_default` 配方、随机初始化、batch 8、AdamW、lr0=1e-4、FP32、TF32 关闭、启用 EMA。每组都先按 seed 构建 E0，实验组使用同一 seed 构建，并校验 SHA-256 与 E0 完全相同。

| ID | 内容 | 轮数 | 回答的问题 |
|---|---|---:|---|
| P0 | 原生 R18 | 150 | 同批基线 |
| P1 | PTQ（δ=2 px） | 150 | 问题 1 的方法是否有效 |
| P2 | CA-DN（困难背景） | 150 | 问题 2 的方法是否有效 |
| **P3** | **PTQ + CA-DN** | 150 | 主模型 |
| P4 | MAL，即仓库 `MALoss`，对所有尺寸做相同的目标变换 | 150 | 增益是否来自"尺度感知" |
| P5 | CA-DN 改用随机的远处位置 | 150 | 增益是否来自"困难干扰物" |
| P6 | 原生 R18 | 200 | 长训练基线 |
| P7 | PTQ + CA-DN | 200 | 增益在长训练下是否保持 |

### 关键参数

在 `core.py` 和 `specs.py` 中设置；生成的 YAML 会展开写出全部取值。

| 参数 | 值 | 说明 |
|---|---|---|
| `ptq_delta_px` | 2.0 | 640 输入下每边外扩的像素数，δ=0 即原 IoU |
| `cadn.num` | 8 | 每图 clutter 查询数 |
| `cadn.start_epoch` / `full_epoch` | 3 / 10 | 从 0 开始计数。第 4 轮开始启用，到第 11 轮线性增加到满额，避开 2000 次迭代的 warmup |
| `cadn.iou_thr` | 0.1 | 候选与每个 GT 的 IoU 都必须小于该值 |
| `cadn.margin_factor` / `stride_factor` | 1.0 / 2.0 | 候选中心必须落在每个 GT 外扩 max(1×目标边长, 2×步长) 后的范围之外 |
| `cadn.jitter` | 0.2 | 沿用 CDN 的角点抖动方式，幅度为半宽的 0.2 倍 |
| `cadn.peak_kernel` | 3 | 每层分数图做 3×3 局部极大值筛选 |

若某张图找不到合格的背景位置（例如近景无人机占满画面），该图的 clutter 位置按原生 CDN 的补位方式填充：零向量嵌入、零框 logit。

## 本地验证（2026-12-16）

环境：RTX 5060 Ti、PyTorch 2.10.0+cu128。

| 检查项 | 结果 |
|---|---|
| 单元测试 9 项 | 全部通过 |
| CA-DN 未激活时，与原生 R18 的损失 | 逐位一致 |
| 推理输出 | 与原生 R18 完全一致 |
| P1、P3、P5 的初始化 | 与 E0 的哈希相同 |
| clutter 查询的注意力隔离 | 正确 |
| 梯度 | 能回传到共享的 DN 嵌入 |
| 冒烟训练（2 轮，24 张训练图、2 张验证图） | P0、P3、P4、P5 均输出 `[VERIFIED]`，权重中没有序列化本套件的类 |
| clutter 查询的 Encoder 分数（冒烟） | P3 困难挖掘平均约 0.80–0.83，P5 随机挑选约 0.62–0.63 |
| 训练集中能挖到背景位置的图片比例（用 E0 权重，抽 400 张） | 96.5% |
| 训练耗时（batch 8，640） | 每步从 325 ms 增至 330 ms，+1.5% |
| `diagnose.py` 在 E0 Val 权重上 | 与方案文档中的诊断数字完全一致 |

**需要监测**：在训练好的 E0 Encoder 上，训练集中被选中的背景位置平均分数只有 0.049，而验证集上背景误检的分数约 0.4。训练后期，在训练集上挖到的负样本可能偏弱。`sparc_metrics.jsonl` 的 `clutter_enc_score` 会逐轮记录这个值。

## 服务器命令

在服务器项目根目录、`ultralytics_rtdetr` 环境下执行。先确认服务器上的代码包含 `SPARC_Suite/`。

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main && conda activate ultralytics_rtdetr
python -m unittest SPARC_Suite.tests.test_sparc -v
```

只检查配置和数据路径，不训练：

```bash
APPROVE_RUN=0 DATA=dataset/DUT-Anti-UAV.yaml bash SPARC_Suite/launch_8.sh
```

两轮冒烟测试。冒烟模式下 CA-DN 从第 0 轮开始启用：

```bash
mkdir -p runs && out=$(mktemp -d runs/SPARC_smoke_XXXXXX) && APPROVE_RUN=1 SMOKE=1 ONLY=P0,P3 GPUS=0,1 DATA=dataset/DUT-Anti-UAV.yaml PROJECT="$out" bash SPARC_Suite/launch_8.sh
```

正式 8 卡训练，P0–P7 依次对应物理卡 0–7：

```bash
mkdir -p runs && out=$(mktemp -d runs/SPARC_XXXXXX) && { nohup env APPROVE_RUN=1 SMOKE=0 ONLY=P0,P1,P2,P3,P4,P5,P6,P7 GPUS=0,1,2,3,4,5,6,7 DATA=dataset/DUT-Anti-UAV.yaml SEED=0 PROJECT="$out" bash SPARC_Suite/launch_8.sh >"$out/master.log" 2>&1 </dev/null & echo "PID=$! OUT=$out LOG=$out/master.log"; }
```

第二轮种子复核：把 `SEED` 改成 1 或 2，`ONLY` 只保留通过首轮的组和对应基线，例如 `ONLY=P0,P3 GPUS=0,1`。

每个实验的输出目录为 `<OUT>/<实验名>_seed<S>_e<轮数>/`，包含：

- `args.yaml`、`recipe_check.json`（训练完成后 `completed=true`）
- `results.csv`、`weights/best.pt`、`weights/last.pt`
- `sparc_metrics.jsonl`：每轮的 clutter 数、能挖到背景的图片比例、被选位置的 Encoder 分数

## 结果分析

```bash
python SPARC_Suite/tools/summarize.py --project "$out" --seed 0
for e in P0_R18_Baseline_seed0_e150 P1_PTQ_seed0_e150 P2_CADN_seed0_e150 P3_PTQ_CADN_seed0_e150; do
  python SPARC_Suite/tools/diagnose.py --weights "$out/$e/weights/best.pt" --data dataset/DUT-Anti-UAV.yaml --split val --out "$out/_diag/$e.json"
done
```

**精度提升和对应机制必须同时成立：**

- **PTQ（P1、P3）**：各尺寸的"分数/IoU"和相同 IoU 下的分数差距要缩小；短边 <8 px 的 Encoder Top-300 覆盖率要高于 84.9%；"没有候选"的漏检要少于 91 个。
- **CA-DN（P2、P3）**：远处背景压过正确框的漏检要少于 109 个，且 P5 的下降幅度应小于 P2。
- **副作用**：top-1 命中率@0.75 和近邻框压过的漏检数（12 个）不能明显变差。
- **长训练**：P7 相对 P6 的提升必须保持，否则说明只是收敛更快。

这些基准数字来自 E0 的 Val 诊断，正式比较以同批 P0 和 P6 的诊断结果为准。测试集只用于锁定方案后的最终报告。
