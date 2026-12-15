# SURE-HNP V2 · 双门边缘效用监督（MUG）

当前实现基于 `6d80967` 已集成的 [SURE-HNP](../SURE_HNP_Suite/README.md)。新模型继续使用 `SURE_HNP_Suite.modules.sure_core.SureHNP`。新增的双门数学计算只有[一份源码](../SURE_HNP_Suite/modules/mug_math.py)。本仓库已经接入，不需要再次运行附件的补丁安装器。核对结果见[审计与验证记录](REPORT.md)。

## 研究问题

V1 用四个 logits 建模 00、10、01、11，但输出投影线性且无偏，前向只使用两个边缘量。V2 将路由头改成两个 sigmoid 门，使预测自由度与融合公式一致，同时保留四种探针候选。实验检验直接预测门值是否有利于优化，以及分别估计每个门的置信度能否改善监督。

| 编号 | GPU | 结构 | 尺度 | 效用监督 | 主要对照 |
|---|---:|---|---|---|---|
| E6 | 0 | V1 四 logits | 无 | 联合 KL | 对照 E10 |
| E7 | 1 | V1 四 logits | 有 | 联合 KL | 对照 E11 |
| E8 | 2 | 双门 | 无 | 无 | 与 E4 比路由参数化 |
| E9 | 3 | 双门 | 有 | 无 | 与 E5 比路由参数化 |
| E10 | 4 | 双门 | 无 | 共享置信度 | 与 E8 比效用监督 |
| E11 | 5 | 双门 | 有 | 共享置信度 | 与 E9 比效用监督 |
| E12 | 6 | 双门 | 无 | 逐门置信度 | 与 E10 比置信度 |
| E13 | 7 | 双门 | 有 | 逐门置信度 | 与 E11 比置信度 |

E10−E6、E11−E7 同时改变路由参数化和监督目标。只用这两组差值无法归因给某一个因子。E8−E4、E9−E5 需要同协议 E4/E5。默认八卡队列只重跑 E6、E7 两个旧组。

## 数学与限制

令 `Uᵢ = 0.1 Wₒ Rᵢ`，输出为 `Y = X + g₁U₁ + g₂U₂`。`gᵢ = sigmoid(zᵢ)` 的初值均为 0.5。两个环都参与计算。正常推理不构造四维分布。记录诊断时才还原乘积分布，或在固定、平均和打乱干预时计算有效门。平均乘积分布的结果未必仍为乘积分布，但门的边缘平均保持一致。

共享探针以相同的坐标和目标比较 `X、X+U₁、X+U₂、X+U₁+U₂`。对损失向量 ℓ 计算以下目标，使用 FP32 并截断标签梯度。

```text
s = −(ℓ − min ℓ) / T                 T = 0.3
d₁ = LSE(s₁₀, s₁₁) − LSE(s₀₀, s₀₁)
d₂ = LSE(s₀₁, s₁₁) − LSE(s₀₀, s₁₀)
tᵢ = sigmoid(dᵢ)                     Δᵢ = T dᵢ
KLᵢ = BCEWithLogits(zᵢ, tᵢ) − H_Ber(tᵢ)
w(a) = 0 if a < 0.0125 else min(a / 0.05, 1)
L_route = balanced_mean(Σᵢ w(aᵢ) KLᵢ)
```

LSE 为 logsumexp。E10/E11 用共同的 `aᵢ = max ℓ − min ℓ`。E12/E13 用 `aᵢ = |Δᵢ|`。对门求和后沿用原有正负组平衡，不除以权重之和。第 1–10 轮效用系数为零，第 11–20 轮线性爬升至 0.1。探针和可选尺度项系数各为 0.1。尺度头仍供推理使用。

`t₁=q₁₀+q₁₁`、`t₂=q₀₁+q₁₁`，其中 `q=softmax(s)`。当预测分布为两门乘积时，联合 KL 等于目标互信息加两个边缘 KL。只有在目标分布被截断梯度且使用相同权重时，互信息项对路由梯度才无影响。V1 的任意四 logits 联合参数化和 E12/E13 的非统一权重都不能据此推导出优化等价。若 q 仅偏好 00 和 11 且二者等概率，两门目标都为 0.5，无法表达这种相关性。U₁、U₂ 近共线时，输出仍不能唯一反推贡献。

## 运行

从仓库根目录执行。保持 V1 的 150 轮、640、真实 batch 8、AdamW、无预训练、FP32、关闭 AMP/TF32、seed 0。学习率预热 2000 次迭代与效用预热 10 轮是两个独立的时间表。只有整批基线都是 200 轮时才统一设置 `EPOCHS=200`。

```bash
python SURE_HNP_Suite/tools/generate.py --check
python -m unittest discover -s SURE_HNP_Suite/tests -v
python SURE_MUG_V2/test_mug.py --host . --device cuda:0
python SURE_HNP_Suite/tools/host_smoke.py --device cuda:0 --size 640 --backward
```

以下命令只做启动预检，逐项打印模型、GPU、配方和目录。它不会在实体卡上验证显存。

```bash
APPROVE_RUN=0 GPUS=0,1,2,3,4,5,6,7 EPOCHS=150 bash SURE_MUG_V2/launch_v2.sh
```

单卡抽样冒烟只训练 2 轮，使用 24 张 train、2 张 val 的隔离副本。多卡训练需显式启用 `APPROVE_RUN=1`。以下三行是分别使用的命令，后两行按实验需求二选一。已有输出会报错，另选 `PROJECT` 可以保留历史结果。

```bash
python -u SURE_HNP_Suite/tools/train_one.py --exp E11 --project runs/SURE_MUG_V2 --device 0 --smoke --execute
APPROVE_RUN=1 GPUS=0,1,2,3,4,5,6,7 EPOCHS=150 bash SURE_MUG_V2/launch_v2.sh
APPROVE_RUN=1 ONLY=E8,E9,E10,E11,E12,E13 GPUS=0,1,2,3,4,5 EPOCHS=150 bash SURE_MUG_V2/launch_v2.sh
```

正式输出形如 `runs/SURE_MUG_V2/E11_Marginal_SURE_seed0_e150/`，含 `weights/best.pt`、`weights/last.pt`、`args.yaml`、`recipe_check.json`、`results.csv` 和 `sure_metrics.jsonl`。八卡日志按独立子目录放在 `_logs` 下。单独调用 V1 入口时记得传入 `--project runs/SURE_MUG_V2`。

## 分析与部署

只传入可信的未剥离权重。验证使用 val。`--coco` 可选，依赖 pycocotools。部署副本移除训练探针，保留尺度头，并核对重载后推理输出。

```bash
d=runs/SURE_MUG_V2/E11_Marginal_SURE_seed0_e150
python SURE_HNP_Suite/tools/route_eval.py --weights "$d/weights/best.pt" --data dataset/DUT-Anti-UAV.yaml --device 0 --out "$d/route_val.json" --proxy --coco
python SURE_HNP_Suite/tools/strip_checkpoint.py --weights "$d/weights/best.pt" --out "$d/weights/deploy.pt"
python SURE_MUG_V2/diagnose.py --weights "$d/weights/best.pt" --data dataset/DUT-Anti-UAV.yaml --device cpu --batch 2 --epoch 20 --out "$d/gradients.json"
python SURE_HNP_Suite/tools/benchmark.py --device 0 --only E6,E7,E8,E9,E10,E11,E12,E13 --out runs/SURE_MUG_V2/fused.json
```

`diagnose.py` 使用自己的进程和模型实例，不执行优化器步骤。`--weights` 可接多个权重，省略时使用配对随机初始化模型。`--epoch` 只模拟辅助损失系数的轮次。固定读取排序后的训练图，直接缩放且关闭增强，记录 batch 哈希。输出逐组梯度范数、与主任务的比值、两两余弦和展平残差列矩阵 [U₁,U₂] 的条件数。梯度为零时余弦记为 null。

训练指标中的双元素数组顺序为近门、远门。`mug_active` 统计达到间隔阈值的比例，`mug_kl` 为未加权 KL，`route_weighted` 为实际加入总损失的项。`gate_spatial_var` 在图内计算并按图取平均，`gate_image_var` 是各图门均值的方差。`--proxy` 的 `active_gate_counts` 仅计无冲突 GT，和含正负点的训练统计分母不同。
