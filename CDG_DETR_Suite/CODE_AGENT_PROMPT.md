# Code Agent 执行任务：CDG-DETR 从零训练研究原型的集成、审查和验证

你是熟悉 PyTorch、RT-DETR、Ultralytics 8.0.201 派生仓库以及微小目标检测的研究工程师。工作目录 `/home/aigc/disk1/LiShun/muchuan/RTDETR-main`，目标分支 `codex/uav-research-integration`。压缩包 `CDG_DETR_Suite` 放在项目根目录。不要改动其他历史实验，不要未经授权push或重置仓库。

## 研究动机与不可变约束

现有 scratch R18 test mAP50:95≈0.705、HRNet scratch≈0.672、HRNet pretrained≈0.741（不同协议需确认），大量历史骨干未显著超过原版。研究对象是复杂背景下的通用微小目标检测。三大问题：空间结构信息衰减、目标与背景混淆、跨尺度融合干扰。当前版本只验证精度机制，禁止先压缩P5；不使用任何ImageNet/COCO或其他外部权重、蒸馏、测试集适配。原生R18 Stem/MaxPool、P4/P5、AIFI、P4 FPN、PAN、三尺度300 queries/3层Decoder和匹配损失保持不变。允许训练期辅助监督，必须有同等监督的原生R18对照。阅读README和实现，不要再仅凭名称设计新模块。

## 第0阶段：审计和停止条件

1. 对照实际tasks.py、Blocks/BasicBlock/RepC3、R18 YAML、训练器、EMA、dataset和criterion。检查parser是否真的按输入索引构造、nc=1、loss包装是否被其他猴子补丁覆盖、AMP/DDP/EMA是否兼容，所有参数是否进入optimizer。若当前训练配方与历史不同，先恢复等协议；检查预训练关闭后模型初始化无隐式load，不能用不同增强/seed/训练轮次制造涨点。
2. 审计历史 WTConv、DoG、HRBridge、SemanticRelay、SPD、Haar、PhasePriorDown、OrthogonalSubspaceFusion、LaplacianDetailPreservingP3、SCRE/SPLF 及Exp32等。输出“具体公式/张量数据流/参数化/监督/历史结果”差异表。若新机制与旧失败方案等价，停止该组实验，提出最小有依据修改，不要掩盖重复。文献参考见REFERENCES。
3. 审计CDPC反例：对称斜线四方向 variation均0，残差可能很大，不能称背景分离。测试低对比、不同方向、连续纹理、噪声、边界以及尺度；验证自适应权重对实际训练特征是否非均匀且有价值。固定方向对照C0。若等价或方向权重退化，不要增加复杂门控掩盖问题。
4. 验证GPT相位编码及几何头梯度路径，检查P2/P3实际空间对齐；注意原生stride2主路和avgpool shortcut nominal相位不一致，禁止在此实验额外偷偷改下采样。C1等参数池化。GPF只保证2×2局部差分且仅局部通道；不得扩大到最终检测框。C2同参数bilinear对照。检查保护通道是否有有效梯度、是否受后续融合覆盖。
5. 检查辅助标签为增强后归一化xywh，禁止将漏标误认为可靠负样本；训练集抽查高分困难负样本，禁止以验证或测试图像提供训练监督。记录center collision率、ignore比例、负样本分数、每类aux loss、梯度范数；注意任务梯度冲突和正负样本平衡。第5–15轮hard mining渐进开启，必须核实callback实际生效。检查无GT、多GT、极小框、边界框、FP16、NaN、cache清除、EMA deepcopy、训练/部署strip前后输出一致；若不通过，停止8卡训练。

## 第1阶段：实现与本地/主机验证

运行unittest和install dry-run，审查diff再apply；执行host_smoke CPU/GPU全模型shape/forward/backward和真实640 benchmark。测试至少一个完整训练batch和validation；核对E0与仓库原生R18在同seed、同输入及同权重下输出/主loss相等。验证辅助头不会在普通predict、eval或部署调用中参与计算。确认checkpoint可保存、EMA可加载，strip后独立保存并比较真实权重输出；禁止自动覆盖原文件。生成明确PASS/FAIL报告，不可伪造测试结果。

## 第2阶段：原本的八组矩阵

E0原生、E1辅助监督、E2 CDPC+监督、E3 GPT+监督、E4 GPF+监督、E5 CDPC+GPT+监督、E6完整结构不监督、E7完整结构+监督。统一DUT-Anti-UAV train/val/test官方划分、640、150 epoch、seed0、AdamW、lr0=1e-4、lrf=1；以历史R18 args.yaml复核其余参数。优先E0–E3，再E4–E7；如资源要求并行八卡，先通过上述门槛。另5个C对照按README执行。该矩阵非全析因，若有效要补必要的纯结构及等预算普通卷积控制、等容量通道分流控制、随机vs困难负样本及有无rank的完整小矩阵。不允许仅靠完整E7涨点就声称三个机制都有效。

## 第3阶段：报告与决策

记录各模型 Params train/deploy、同口径GFLOPs（未计动态算子单独注明）、RTX4090 FP32 b1和FP16 b1/b16 latency/FPS、显存、训练耗时；记录val AP50/AP75/AP90/APsmall/mAP50:95、按目标大小和背景类别的AP/Recall/FP每图、TIDE误差、中心/边界像素误差、浅层判别探针、特征梯度和辅助损失。按相同目标尺寸对比不同背景；难背景划分仅由预先定义规则或人工标注，不用预测结果选子集。使用val选择后再一次性test，并至少3 seed验证有效性和方差。精度目标0.720是期望而非承诺；若E1与E7无显著差距，不能声称结构创新有效；若E2等不优于控制则停止对应机制，回到误差分析。先证明有效再轻量化，不在首轮压缩P5。

交付：源代码及变更diff、8组及补充yaml、完整训练与测速指令、实际结果CSV/Markdown、失败原因、数学机制审查与剩余限制。只报告已完成的真实测试，禁止虚构AP或GFLOPs。
