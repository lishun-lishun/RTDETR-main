# ZoomQuery_Suite：尺度门控的原始分辨率精修

问题证据和方案推导见 [尺度诊断报告](../reports/scale_adaptive_diagnosis_zh.md)。

**要解决的问题：** 1080p 画面缩放到 640 后，远距离无人机只剩约 9 px，导致：
- ≤16 px 目标的 AP@0.8 只有 0.19–0.57；
- 框系统性偏大，<8 px 时面积是 GT 的 1.24 倍，训练集上同样偏大。

冻结特征的探针实验表明：网络内部特征（包括 stride 4）补不回这部分信息，原始分辨率像素可以；而且只对小框有效，对大框有害。

**做法：** 在 Decoder 最后一层之前，对当前框 √(宽×高) 小于 τ（输入像素）的 query：
1. 在**原始帧**上按当前框取 2 倍上下文的小块（40×40，2×2 超采样）；
2. 用轻量 CNN 编码，再加上 4 个几何量（框宽、框高、两个方向的原图像素/输入像素比）；
3. 结果乘以门值 g = σ((τ − s)/1.5) 后加到 query 的内容向量上；
4. 最后一层据此修正框和分数。

**数量上限：** 每张图最多处理 32 个匹配 query（门内当前分数最高的）。训练时另外最多处理 96 个去噪 query。训练和推理用同一套规则。

**等价性保证：**
- 输出投影是零初始化，所以初始化时输出和损失与原生 R18 逐位相同；
- 原生参数与同 seed 的 E0 哈希一致；
- 新模块用独立随机数生成器初始化，不消耗全局随机数。

**数据：** `ZoomDataset` 精确记录"原始帧像素 → 增强后 640 输入"的 3×3 变换（拉伸、平移缩放、翻转），并对原始帧施加同一组 HSV 扰动。640 图像、标签和随机数流都与原生 `RTDETRDataset` 逐像素一致。

**不修改 ultralytics 核心文件。** 权重里含 `ZoomDecoder`，加载时需要仓库里有本套件。

## 文件

| 路径 | 作用 |
|---|---|
| [core.py](core.py) | `ZoomDecoder`、`ZoomEncoder`、`sample_patches`、`attach`、证据上下文 `CTX`、统计 |
| [data.py](data.py) | `ZoomDataset`（原始帧 + 变换记录）、`ZoomValidator`、`set_context` |
| [metrics.py](metrics.py) | 与验证器一致的分尺度 AP、尺寸偏差、事后尺寸校正 |
| [specs.py](specs.py) | Z0–Z7 |
| [tools/generate.py](tools/generate.py) | 生成并校验 YAML。Z0、Z5、Z6 与原生 R18 逐字节一致 |
| [tools/train_one.py](tools/train_one.py) | 单实验入口：配对初始化、运行时审计、`zoom_metrics.jsonl`、第 150 轮快照 `best_e150.pt` |
| [launch_8.sh](launch_8.sh) | 8 卡启动器，默认 Z0–Z7 依次对应 GPU 0–7 |
| [tools/evaluate.py](tools/evaluate.py) | 官方验证器指标 + 分尺度 AP + 尺寸偏差 + 放大统计；`--calibrate` 跑校正对照 |
| [tools/speed.py](tools/speed.py) | 配对测速（单帧、批大小 1，最坏情况每帧 32 块） |
| [tools/summarize.py](tools/summarize.py) | 汇总 150 轮内和 200 轮内的最佳结果及相对基线的差值 |
| [tests/test_zoom.py](tests/test_zoom.py) | 10 项单元测试 |

## 实验

配方与 Base_R18 相同（`anti_detr_default`，从零训练，batch 8，AdamW，lr0=1e-4，FP32，TF32 关，EMA）。

所有组都训练 200 轮。lrf=1.0，warmup 之后学习率恒定，因此 200 轮的前 150 轮就等于 150 轮协议。`best_e150.pt` 保存前 150 轮内的最佳权重，`best.pt` 保存 200 轮内的最佳权重。这样一组实验同时回答"150 轮比较"和"长训练是否保持"两个问题。

| ID | 内容 | 回答的问题 |
|---|---|---|
| Z0 | 原生 R18 | 同批基线 |
| **Z1** | **ZoomQuery，原始帧，τ=12** | 主模型 |
| Z2 | 同一模块，但小块取自 640 输入 | 增益来自原始像素，还是只是多了一个模块 |
| Z3 | 同一模块，不门控（所有 query 都按分数取前 32） | 尺度门控是否必要 |
| Z4 | τ=16 | 门限敏感性。测试集 8–16 px 目标更多 |
| Z5 | 原生 R18，输入 960 | 直接给整图更多像素，精度和开销对比 |
| Z6 | 原生 R18，seed 1 | 基线第二个种子 |
| Z7 | ZoomQuery，seed 1 | 主模型第二个种子 |

Z5 的计算量约为 2.25 倍，会最晚结束。

## 本地验证（2026-12-16，RTX 5060 Ti，PyTorch 2.10）

| 检查项 | 结果 |
|---|---|
| 单元测试 10 项 | 全部通过 |
| 数据集与原生 `RTDETRDataset` 的一致性 | 用 DUT 真实图片、12 组随机种子测试：640 图像和标签逐像素一致 |
| 变换记录 | 原图标注经 T 映射后与增强后标注的误差 <0.05 px，左右翻转已覆盖 |
| 原图与 640 输入同一窗口的小块 | 内容一致 |
| 初始化等价 | 原生参数与 E0 哈希一致；eval 输出、train 损失与原生逐位相同 |
| E0 权重 + 零初始化 ZoomQuery，在验证集上评测 | 0.9414 / 0.6539，各尺度逐位等于 E0。每张图门控选中 30.8 个匹配 query，平均门值 0.545 |
| 冒烟训练 Z0、Z1、Z2、Z3、Z5（2 轮） | 全部 `[VERIFIED]`，训练和验证都没有缺证据的前向。Z3 每张图放大 32 个匹配 query 和 96 个去噪 query |
| 推理延迟（1080p 单帧，FP32，最坏情况 32 块） | 原生 19.0 ms，ZoomQuery 21.9 ms（+2.9 ms）。新增参数 1.12 M，计算约 0.42 GMACs/帧 |
| 训练每步（batch 8） | 359 → 396 ms（+10%）。在训练好的 Decoder 上，每图放大 16 个匹配 query 和 40 个去噪 query |

Z1 在冒烟中只放大了去噪 query。这是因为刚初始化的框从 32–128 px 的锚框开始，2 轮内还缩不到 12 px 以下。正式训练的验证阶段必须出现被放大的匹配 query，否则 `train_one.py` 会报错。

### 必须超过的对照：事后尺寸校正

在 E0 训练集预测上，按预测尺寸拟合宽高缩放，再用到验证集。这个对照不需要训练，成本为零：

| | AP50 | AP50:95 | <8 px AP50:95 | 8–16 px AP50:95 |
|---|---:|---:|---:|---:|
| E0 | 0.9414 | 0.6539 | 0.4002 | 0.6206 |
| E0 + 校正 | 0.9417 | **0.6639（+1.00）** | 0.4415 | 0.6312 |

**ZoomQuery 必须超过 Z0 + 校正**，才能说明增益不只是校准。对 Z1 也做同样的校正，可以看两者能否叠加。

## 服务器命令

在服务器项目根目录、`ultralytics_rtdetr` 环境下执行。先拉取包含本套件的分支：

```bash
cd /home/aigc/disk1/LiShun/muchuan/RTDETR-main && conda activate ultralytics_rtdetr && git fetch origin && git checkout codex/uav-research-integration && git pull --ff-only origin codex/uav-research-integration
python -m unittest ZoomQuery_Suite.tests.test_zoom -v
APPROVE_RUN=0 DATA=dataset/DUT-Anti-UAV.yaml bash ZoomQuery_Suite/launch_8.sh
```

冒烟测试：

```bash
mkdir -p runs && out=$(mktemp -d runs/ZoomQuery_smoke_XXXXXX) && APPROVE_RUN=1 SMOKE=1 ONLY=Z0,Z1,Z3 GPUS=0,1,2 DATA=dataset/DUT-Anti-UAV.yaml PROJECT="$out" bash ZoomQuery_Suite/launch_8.sh; echo "OUT=$out"
```

正式 8 卡训练：

```bash
mkdir -p runs && out=$(mktemp -d runs/ZoomQuery_XXXXXX) && { nohup env APPROVE_RUN=1 SMOKE=0 ONLY=Z0,Z1,Z2,Z3,Z4,Z5,Z6,Z7 GPUS=0,1,2,3,4,5,6,7 DATA=dataset/DUT-Anti-UAV.yaml SEED=0 PROJECT="$out" bash ZoomQuery_Suite/launch_8.sh >"$out/master.log" 2>&1 </dev/null & echo "PID=$! OUT=$out LOG=$out/master.log"; }
```

每个实验的输出目录为 `<OUT>/<实验名>_seed<S>_e200/`，包含：
- `recipe_check.json`；
- `results.csv`；
- `weights/best_e150.pt`、`best.pt`、`last.pt`；
- `zoom_metrics.jsonl`：每轮训练和验证中，每图被放大的匹配 / 去噪 query 数、平均门值，以及缺证据的前向数（必须为 0）。

## 结果分析

```bash
python ZoomQuery_Suite/tools/summarize.py --project "$out"
for e in Z0_R18_Baseline_seed0_e200 Z1_ZoomQuery_seed0_e200 Z2_Zoom640_Control_seed0_e200 Z3_ZoomQuery_Ungated_seed0_e200; do
  python ZoomQuery_Suite/tools/evaluate.py --weights "$out/$e/weights/best_e150.pt" --split val --calibrate --out "$out/_eval/$e"
done
python ZoomQuery_Suite/tools/speed.py --frame 1920x1080 --out "$out/_eval/speed_4090.json"
```

**判定标准（全部在验证集上）：**

1. **主效果**：Z1 相对 Z0 的 AP50:95，在 150 轮和 200 轮时都为正，且 Z7 − Z6 方向一致。
2. **不是校准**：Z1 > Z0 + 校正。
3. **原始像素起作用**：Z1 > Z2。
4. **门控起作用**：Z1 ≥ Z3；Z3 的 ≥32 px 档不应优于 Z1。
5. **机制**：增益集中在 <8 和 8–16 px 两档；<8 px 的面积比从 1.24 向 1.0 靠拢；≥32 px 两档不下降。
6. **开销**：与 Z5（输入 960）比较精度提升和延迟增加。

测试集只用于锁定方案后的最终报告：`--split test`。

## 注意

- **协议偏离**：模型额外读取原始帧的小块，偏离了"只输入 640"的协议。论文中需要说明，并配上 Z5 的对照。
- **albumentations**：如果服务器装了 albumentations，增强里有概率各 1% 的模糊、灰度、CLAHE，只作用于 640 图像，原始帧不受影响。
- **提交时要强制加入测试目录**：仓库 `.gitignore` 忽略了 `tests/`，提交时需要 `git add -f ZoomQuery_Suite/tests`。
- **本机环境**：本机临时依赖中的 numpy 2.5 删除了 `np.trapz`，仓库自带的 ultralytics 验证器会因此报错。服务器环境训练过 E0，不受影响。
