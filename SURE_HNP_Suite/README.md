# SURE-HNP Suite — RT-DETR-R18 第一阶段实验

本文介绍 V1 的 E0–E7。新增的 [V2 双门路由 E8–E13](../SURE_MUG_V2/README.md) 沿用本套件的解析、训练和验证入口。生成器与整网检查默认覆盖全部 14 组，原版八卡脚本仍默认启动 E0–E7。

针对 DUT-Anti-UAV 的跨图像尺度变化与复杂背景，在不更换原生 Stem、P2–P5、Neck、Decoder 的前提下，验证局部邻域信息的可学习调节及检测效用监督是否优于固定或普通动态权重。没有外部预训练权重、外部教师或推理时 GT。第一阶段有八组对照，暂不涉及 P2 相位支路或动态 Neck。

## 1. 插入位置与数学

输入 640×640。保留原生 PResNet-18 的第0–5层。新增节点位于完整原生 P3 Stage 之后、P4 之前。输出 128×80×80，同时送给 P4 和 Neck 的 P3 投影。P4/P5 仍为 256×40×40 / 512×20×20。Neck AIFI、四个 RepC3、300 queries、3 decoder layers 不改变。原生 Decoder 输入索引 [19,22,25] 变为 [20,23,26]（显式引用，保证 host save 缓存）。E0 原始 YAML 不改，E1 为恒等 tap，E2–E7 仅在此处新增模块。

```
Y0 = native_P3(P2)                         # B,128,H,W
Z = GroupNorm(1, Conv1x1(Y0,16))             # B,16,H,W
R1 = DWConv5x5_ring(Z)                      # Chebyshev radius=2, 16 positions
R2 = DWConv7x7_ring(Z)                      # Chebyshev radius=3, 24 positions
p = softmax(logits,dim=1)                   # 00,10,01,11
G1 = p10+p11
G2 = p01+p11
Y = Y0 + 0.1 * Conv1x1(G1*R1+G2*R2,128)   # bias=False
```

两个环形采样集合互不重叠（仅就本层采样坐标而言），有效感受野仍然会重叠。学习的卷积权重只有 16/24 个位置。实际用 dense masked depthwise 卷积执行，不能声称稀疏加速。核心残差 Y0 永远保留。为了让所有候选模式严格共享变换，输出投影为无 bias、无 BN/激活的线性映射。新增位置放在 P3 stage 之后而非替换 BasicBlock 内部卷积，避免干扰原生 block 实现。GroupNorm 会使用当前样本空间统计。路由因此能依赖局部邻域以外的信息。

局部描述符 C = concat(Z, mean3, ringmean5, ringmean7, abs(Z-ringmean5), abs(Z-ringmean7))，用 valid-pixel 归一化，边界无零填充均值偏差。96→32 的 1×1 Conv+SiLU 生成条件表征。动态 route head 输出4个 logits，末层零初始化，初始 p 均为 0.25、两个 gate 均为0.5。固定模式不构造 router。静态模式只有4个全局可学习 logits。尺度版本另有一个 32→1 head，预测 t=log2(sqrt(w*h))（w,h 是归一化宽高），将 (t+4)/4 裁剪至 [-3,3] 后输入 route head。这里前景判别由共同的训练探针实现。路由只接收描述符及可选的预测尺度。

四个模式的 soft 概率边际只产生两个 gate，故不同模式概率可能得到相同输出。KL 学习的是探针候选分布，并不意味着四种概率在最终任务中都可辨识。不要把 p 当作真实因果贡献或置信概率。软加权不跳过专家，不能自动节省 FLOPs。

## 2. 公平实验矩阵

| ID | 邻域 | Router | Scale | Utility | 同规格 Probe |
|---|---|---|---|---|---|
| E0_R18_Baseline | 无 | 无 | 无 | 无 | 无 |
| E1_R18_Aux | 无 | 无 | 无 | 无 | 单模式 |
| E2_Fixed_HNP | 双环 | 固定0.5/0.5 | 无 | 无 | 四模式 |
| E3_Static_HNP | 双环 | 全局可学习 | 无 | 无 | 四模式 |
| E4_Dynamic_HNP | 双环 | 空间动态 | 无 | 无 | 四模式 |
| E5_Scale_HNP | 双环 | 空间动态 | 有 | 无 | 四模式 |
| E6_Utility_HNP | 双环 | 空间动态 | 无 | 有 | 四模式 |
| E7_SURE_HNP | 双环 | 空间动态 | 有 | 有 | 四模式 |

E2–E7 共同的 ring 分支和探针宽度相同。Router 本身导致参数差异，不宣称严格等参数。E1 仅有一个实际模式，无法完全匹配四模式探针学习。关键比较包括 E1−E0（普通辅助监督）、E3−E2（静态学习）、E4−E3（空间动态）、E5−E4（尺度）、E6−E4（效用）、E7−E5、E7−E6（分别在另一因素已启用时的增益），交互项为 E7−E6−E5+E4。每次先用指定 seed 创建全新的原生 E0，按拓扑带 buffers 复制所有原生层，并核对权重 SHA-256。新增模块用自身初始化。

## 3. 训练期共享探针

同一层内每个真实框中心落入一个 feature cell。相同 cell 中多个目标发生冲突时，仅监督 objectness，不回归其歧义几何。负样本候选必须在所有标注框及额外一格忽略带之外，使用基础 Y0 的共享 probe 分数挑选 top-K（每目标8个，每图最多32。无目标图16个），各模式共用坐标。由于可能存在漏标，困难背景是候选负样本，仍需人工抽查。

PointProbe 使用 Linear(128,32)+LayerNorm+SiLU+Linear(32,5)，输出 object logit、相对网格中心的 dx/dy、log2 normalized w/h。共享一个 probe，四个模式等权训练。由于输出投影线性，可以在采样点计算投影并构造四个候选 [Y0, Y0+u1, Y0+u2, Y0+u1+u2]，不执行四次整网，也不保存四张完整候选 feature maps。用于 hard negative mining 的基础 dense probe 分数在 no_grad 且 autocast 禁用下计算，避免 AMP 缓存无梯度权重转换影响之后的 probe backward。

每模式局部损失 ell= BCE(logit,obj) + I_geo*mean₄ SmoothL1(box,GT, β=0.25)，尺度监督使用 SmoothL1(β=0.5)。probe 优化按正/负组平衡的平均分类损失 + 有效正样本平均几何损失。utility target q=softmax(-stopgrad(ell)/T), T=.3。route loss=KL(q||p)，乘以基于模式损失极差的置信系数 min(1,gap/.05)，极差低于 .0125 时为0。正负组平衡，**不除以置信权重之和**，防止小间隔监督被重新放大。

L = L_native + .1*L_probe + .1*L_scale(if enabled) + .1*ramp*L_route(if enabled)。前10 epoch 不启用效用损失，第11–20 epoch 线性增至1。从第一轮开始仍然训练基础特征、探针和主任务的路由梯度。所有权重都是待校准起点，非最优超参。原生 loss wrapper 保持三个原有 loss items 的数量与顺序。附加 loss 只进入 total，并单独写日志。无额外 GT 输入到推理 forward。

**解释范围**  探针的局部损失是最终检测效用的代理。四个候选由共享训练过程共同学习，存在自举偏差。即使代理目标拟合良好，也不证明最终 AP 提升。固定/平均/打乱/四种模式的完整模型干预是必要的验证。该实验未使用独立 probe/EMA teacher，后续可研究，但不能事后只保留有效模式而不报告。

## 4. 在当前仓库运行

已接入的工作区无需再次安装。以下命令均在仓库根目录运行，使用已有的 RT-DETR 训练环境。只拷贝了新套件到其他同版本工作区时，先检查 `tools/install.py`，需要补宿主接口时再显式运行 `python SURE_HNP_Suite/tools/install.py --repo . --apply`。安装器只补 `tasks.py` 三处接口，保留原文件备份。模块源码仅位于本目录。

```bash
python SURE_HNP_Suite/tools/install.py --repo .
python SURE_HNP_Suite/tools/generate.py --check
python -m unittest discover -s SURE_HNP_Suite/tests -v
python SURE_HNP_Suite/tools/host_smoke.py --device cuda:0 --size 640 --backward
python SURE_HNP_Suite/tools/benchmark.py --device 0 --out runs/SURE_HNP/fused.json
```

单卡两轮抽样验证与正式训练分别写到 `_smoke` 和正式实验目录。重复运行需要另选 `--project`。多卡脚本默认只核对配置，启用 `APPROVE_RUN=1` 才实际训练。

```bash
python -u SURE_HNP_Suite/tools/train_one.py --exp E7 --device 0 --smoke --execute
python -u SURE_HNP_Suite/tools/train_one.py --exp E7 --device 0 --execute
GPUS=0,1,2,3,4,5,6,7 bash SURE_HNP_Suite/launch_8.sh
APPROVE_RUN=1 GPUS=0,1,2,3,4,5,6,7 EPOCHS=150 DATA=dataset/DUT-Anti-UAV.yaml bash SURE_HNP_Suite/launch_8.sh
```

单卡与八卡正式命令是两种可选启动方式。正式 E7 默认输出 `runs/SURE_HNP/E7_SURE_HNP_seed0_e150`，每组有 `args.yaml`、`results.csv`、`recipe_check.json`、`weights/{best,last}.pt`，E1–E7 另有逐轮 `sure_metrics.jsonl`。多卡日志放在 `runs/SURE_HNP/_logs/` 的独立子目录。筛选示例为 `ONLY=E0,E7 GPUS=0,1 SMOKE=1 APPROVE_RUN=1 bash SURE_HNP_Suite/launch_8.sh`。详见 [实验协议](PROTOCOL.md)。

## 5. 验证与部署

仅加载自己可信的本地 checkpoint。以 E7 为例，先用保留探针的权重做验证，然后另存部署副本。`--coco` 依赖 pycocotools，省略该参数可使用仓库原生指标。无需代理分析时移除 `--proxy`。E0/E1 只传 `--modes learned`，也要移除 `--proxy`。

```bash
d=runs/SURE_HNP/E7_SURE_HNP_seed0_e150
python SURE_HNP_Suite/tools/route_eval.py --weights "$d/weights/best.pt" --device 0 --data dataset/DUT-Anti-UAV.yaml --out "$d/route_val.json" --coco --proxy
python SURE_HNP_Suite/tools/strip_checkpoint.py --weights "$d/weights/best.pt" --out "$d/weights/deploy.pt"
```

`route_eval.py` 只用 val。剥离工具只删除训练探针和训练附属状态，保留动态路由依赖的尺度头，并比较保存前后所有推理输出。`deploy.pt` 只供推理，仍需本仓库自定义模块。

## 6. 证据与范围

[代码与数学核对](AUDIT.md) 列出原包差异、实现边界和仓库内相近机制。[实测报告](SMOKE_REPORT.md) 记录本机测试、采样训练与测速。`CODE_AGENT_PROMPT.md`、`TEST_RESULTS.txt` 和 `REFERENCES.md` 为原包所附材料，描述原型交付时的状态。
