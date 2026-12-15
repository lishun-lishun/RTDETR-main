# 为什么在 R18 的三个尺度边界做实验

## 观察和可证伪的假设

在本地 DUT-Anti-UAV 上，按本仓库 RT-DETR 的非等比缩放把归一化框的短边乘以 640，统计实际进入模型的像素数。这里只使用训练和验证标注。统计不包含训练时随机增强。

| 划分 | 图像 | 标注框 | <8 | [8,16) | [16,32) | [32,64) | ≥64 | 短边中位数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 5200 | 5246 | 826 | 2579 | 915 | 355 | 571 | 12.44 |
| val | 2600 | 2620 | 450 | 1262 | 437 | 195 | 276 | 12.39 |

65.3% 的验证目标短边小于两个 P3 网格间距。这个比例让我们优先考察采样与尺度间信息传递。它本身不能证明误差发生在哪一层。A1–A8 里 A3 在用户提供的 test 表中有 0.8115 的 AP75 和 0.7090 的 mAP50:95，说明单项定位改善与多阈值平均改善可以相差很大。过往 test 表只作背景。本轮先在 val 上定方案，避免继续借测试集调结构。

### A　配对降采样 PairedDown

[RT-DETR 的 BasicBlock](https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetr_pytorch/src/nn/backbone/presnet.py) 在 P2→P3 的捷径里先均值池化再投影。2×2 内零均值的变化不会进入这条捷径，主分支仍然能看见。参考 [WTConv 的滤波基](https://github.com/BGU-CS-VIL/WTConv/blob/main/wtconv/util/wavelet.py)、[UAV-DETR 的 BasicBlock_WTConv](https://github.com/wd-sir/UAVDETR/blob/e51d1d81bdf8e2c339344c5b5f3e5d22c8aa80ee/ultralytics/nn/extra_modules/block.py#L6083) 和 [SFDNet 的分频实现](https://github.com/ManOfStory/SFDNet/blob/7d0dd44af1693d16642943ee45b26a576a0d4e20/detection/mmdet/mmdetection-3.3.0/mmdet/models/necks/asd.py)，这里把约束放到捷径的卷积核上，保留主分支两层 3×3 卷积。

使用归一化 2×2 Haar 基，常量基生成 M，其余三基生成 D。每一对输出核为 M+D 和 M−D，BN 之前两者平均给出 M，半差给出 D。输入 64 通道，输出 64 对通道，分别进入原残差相加与 ReLU。该捷径的 256 维局部输入降到 128 维，存在信息损失。BN 和激活之后也没有严格和差恒等式。融合后只保留一次有偏置的 2×2 步长 2 卷积。

**验证**　若 A 相对 R18 提升小框 R75，再比较 A 和 11_FreeDown。后者从相同卷积核出发，训练时解除配对，部署形状相同但可训练参数更多。若二者相近，优先归因于替换池化。若小框 R50 或精确率下降，检查背景高频响应。

### B　两尺度预测与更新 ScaleLift

串行 R18 先完成 P3 的两个块再进入 P4。B 在第一个 P3 块后就生成第一份 P4，使第二个 P3 块能利用粗尺度信息。借鉴 [RevCol 的跨列连接](https://github.com/megvii-research/RevCol/blob/1680848ca82e844d06ff38b3ca557e4a10b2e66d/models/revcol.py) 与 [WINNet 的预测和更新](https://github.com/jjhuangcs/WINNet/blob/932ff2612afc8ebbc113921dcc28e51340d0e0ab/utils/networks.py)，只做一次跨层交换。K 为无偏置的 128→256 通道、2×2 步长 2 卷积。K* 为复用同一权重的转置卷积。初始 K 乘 0.25，减小刚启动时的交换幅度。

```text
输入   x = P3 的第一个块输出      y = P4 的第一个块作用于 x
预测   d = x − K* y
更新   u = y + K d
反解   y = u − K d              x = d + K* y
输出   P3 = P3 的第二个块(d)    P4 = P4 的第二个块(u)
```

只对形状匹配的两输入映射 (x,y)→(d,u) 存在上述代数逆。K* 没有被当作 K 的逆。可逆性由两步相加减保证，解耦权重后仍可逆。共享约束的作用是让预测和更新采用互为伴随的算子，减少自由度。整个骨干包含降维、ReLU 和后续卷积，无法据此宣称可逆。B 会增加两次真实卷积运算，权重共享不能消除延迟。

**验证**　B 对 R18 是整体拓扑效应。08_RouteOnly 对 R18 测移位，B 对 08 测交换，B 对 09_UntiedLift 测共享约束。09 从相同函数出发，用两个独立可学习的核。若只有移位有效，保留 08。若边界误差减小但中大目标下降，检查提前生成 P4 的代价。

### C　全局条件通道旋转 ContextRotation

借鉴 [ConvNeur 的全局与局部分工](https://github.com/ZhenyuYang01/ConvNeur/blob/da1fb4722a15e513e23e2646d459dd498065abaa/model/convneur.py) 和 [RoPE-ViT 的成对旋转](https://github.com/naver-ai/rope-vit/blob/main/self-attn/rope_self_attn.py)。P5 经空间平均后用无偏置 512→64 线性层预测每张图片的 64 个角度，线性层置零初始化。每个角度作用于 P3 中相邻两个通道，整张图共享。这里不使用位置编码。

```text
[a′]   [cos θ  −sin θ] [a]
[b′] = [sin θ   cos θ] [b]
```

每个位置每对通道的平方和在实数运算中保持，初始映射为恒等。后面的 Neck 可以解读变化后的通道方向。整图平均可能被背景主导，也可能只学到近似常量旋转。此时不能推断有用的场景自适应。

**验证**　C 对 R18 测总体作用，C 对 10_GainOnly 测等参数的旋转与标量门控差异。10 使用 1+tanh 的增益且初始恒等。重点看 R 与 AP75 是否同向，单独报告 FP16 b1 的小矩阵代价。

## 判断依据

默认八组覆盖三个二值因素的全部组合。每个因素取其余两因素固定时的四个配对差值，再求均值。两因素交互取两次差分后对第三因素平均，三因素取三次差分。例子为 AB 在 C 关闭时等于 AB − A − B + R18。根据不同背景下差值的正负判断能否组合。四个背景不能视作四次独立训练，不能据此计算跨种子的显著性。

先用验证集筛查 AP50、AP75、mAP50:95 和短边小于 16 像素的 Top-10 R75。分桶召回按真实目标短边分组，对最多十个候选框按类别分数贪心匹配，属于定位诊断，与原生 AP 分开报告。部署比较以目标卡上相邻测得的 R18 为分母，同时检查 FP16 b16 和 FP32 b1 的延迟比是否不超过 1.05。保留成功的单项和最小有效组合，再安排独立种子复核。当前正式脚本固定种子 0。历史 HRNet 0.741 使用了预训练，可作参考目标，主对照仍为本轮从零训练 R18。

## 论文和代码核对记录

检索日期为 2026-12-14。检索覆盖 R18 无人机检测、微小目标分频、跨尺度可逆连接、轻量全局上下文和通道旋转。论文由本地 PDF、期刊页面或 arXiv 手工核对。采用的机制均链接到读过的公开实现，本文代码在本仓库独立编写。仅有仓库首页或缺少官方实现的条目作背景。自动书目核验工具缺失，末列 [UNVERIFIED] 仅表示自动核验未完成。所有外部数据都按原论文条件理解。本次检索不能证明首创性。

| 论文 | 作者和出处 | 对应代码 | 证据与适用范围 | 自动核验 |
|---|---|---|---|---|
| [Haar wavelet downsampling: A simple but effective downsampling module for semantic segmentation](https://doi.org/10.1016/j.patcog.2023.109819) | Xu 等 · Pattern Recognition 2023 | [Down_wt](https://github.com/apple1986/HWD/blob/main/HWD.py) | HWD 已实现 Haar 降采样，将四个子带拼接再用 1×1 卷积投影。A 的待验证部分是低频共享、高频反号的通道配对约束。 | [UNVERIFIED] |
| [DETRs Beat YOLOs on Real-time Object Detection](https://arxiv.org/abs/2304.08069) | Zhao 等 · CVPR 2024 | [PResNet / BasicBlock](https://github.com/lyuwenyu/RT-DETR/blob/main/rtdetr_pytorch/src/nn/backbone/presnet.py) | COCO 上 R50 报告 53.1 AP。此处以官方 R18 的分段深度和下采样捷径为对照，跑分以本仓库为准。 | [UNVERIFIED] |
| [UAV-DETR: DETR for Anti-Drone Target Detection](https://arxiv.org/abs/2603.22841) | Yang 等 · arXiv 2026 | [BasicBlock_WTConv](https://github.com/wd-sir/UAVDETR/blob/e51d1d81bdf8e2c339344c5b5f3e5d22c8aa80ee/ultralytics/nn/extra_modules/block.py#L6083) | 表 4 在已有损失和多尺度融合时，加入频域骨干后 mAP50:95 从 60.61 变为 59.19，再加入编码器为 62.56。该表不支持直接外推到 DUT 的三尺度骨干。 | [UNVERIFIED] |
| [MP-RTDETR: scale- and geometry-aware real-time transformer detection for dense UAV and street-view scenes](https://link.springer.com/article/10.1007/s44443-026-01553-1) | Xiang 等 · JKSUCIS 2026 | [TinyBackbone](https://github.com/Duoduo-Shadow/MP-RTDETR/blob/main/src/models/mp_rtdetr.py) | 论文在 VisDrone 报告相对 R18 的 AP50 增加 2.96 个百分点。公开代码入口使用 TinyBackbone，输出步长为 4、8、16，另改查询。不能作为三尺度 R18 同构复现。 | [UNVERIFIED] |
| [Adaptive Spectrum-Aware Feature Disentangled Network for Small Object Detection](https://arxiv.org/abs/2606.29029) | Guo 等 · ECCV 2026 | [ASD](https://github.com/ManOfStory/SFDNet/blob/7d0dd44af1693d16642943ee45b26a576a0d4e20/detection/mmdet/mmdetection-3.3.0/mmdet/models/necks/asd.py) | 区分多个互补频段并用原型蒸馏。公开实现将分频放在 Neck，不能解释为纯 R18 骨干收益。 | [UNVERIFIED] |
| [Wavelet Convolutions for Large Receptive Fields](https://arxiv.org/abs/2407.05848) | Finder 等 · ECCV 2024 | [create_2d_wavelet_filter](https://github.com/BGU-CS-VIL/WTConv/blob/main/wtconv/util/wavelet.py) | 用多级小波扩展感受野。A 只取单级二维基的构造，部署时合成卷积权重。 | [UNVERIFIED] |
| [Reversible Column Networks](https://arxiv.org/abs/2212.11696) | Cai 等 · ICLR 2023 | [SubNet](https://github.com/megvii-research/RevCol/blob/1680848ca82e844d06ff38b3ca557e4a10b2e66d/models/revcol.py) | 跨列的多尺度可逆连接。论文 XL 的 88.2% ImageNet-1K Top-1 使用了 IN22K 预训练，不能作为从零训练依据。 | [UNVERIFIED] |
| [WINNet: Wavelet-inspired Invertible Network for Image Denoising](https://arxiv.org/abs/2109.06381) | Huang 与 Dragotti · IEEE TIP 2022 | [LiftingStep](https://github.com/jjhuangcs/WINNet/blob/932ff2612afc8ebbc113921dcc28e51340d0e0ab/utils/networks.py) | 用预测、更新两步分离图像细节，任务是图像去噪。B 改为 R18 两层间的共享线性算子。 | [UNVERIFIED] |
| [Efficiency Follows Global-Local Decoupling](https://arxiv.org/abs/2603.19567) | Yang 等 · CVPR 2026 | [ConvNeur Block](https://github.com/ZhenyuYang01/ConvNeur/blob/da1fb4722a15e513e23e2646d459dd498065abaa/model/convneur.py) | 全局记忆与局部特征分工，再调制局部响应。原模型含记忆分支，C 只读取已有 P5。 | [UNVERIFIED] |
| [Rotary Position Embedding for Vision Transformer](https://arxiv.org/abs/2403.13298) | Heo 等 · ECCV 2024 | [apply_rotary_emb](https://github.com/naver-ai/rope-vit/blob/main/self-attn/rope_self_attn.py) | 二维位置编码旋转注意力的查询与键。C 只参考成对旋转的代数形式，没有位置编码或注意力矩阵。 | [UNVERIFIED] |
| [Dome-DETR: DETR with Density-Oriented Feature-Query Manipulation for Efficient Tiny Object Detection](https://arxiv.org/abs/2505.05741) | Hu 等 · ACM MM 2025 | [Dome-S-AITOD](https://github.com/RicePasteM/Dome-DETR/blob/2dde3bc1946a3e9fad9abd0612b59fc39bd6b861/configs/dome/Dome-S-AITOD.yml) | 论文报告 AI-TOD-v2 与 VisDrone 分别提升 3.3 和 2.5 AP，涉及密度引导的特征与查询分配，此轮不改查询。 | [UNVERIFIED] |
| [Reviving the Discarded High-Resolution Feature for Transformer-Based Tiny Object Detection](https://arxiv.org/abs/2611.07994) | Wang 等 · NeurIPS 2026 作者标注 | 未核实 | 高分辨率特征结合辅助监督和查询设计，最佳变体在 VisDrone 提升 1.6 AP。未核实作者实现，仅作为背景。 | [UNVERIFIED] |
| [Anti-DETR: End-to-end anti-drone visual detection network based on wavelet convolution](https://doi.org/10.1016/j.neucom.2026.132935) | Zhang 等 · Neurocomputing 2026 | [仓库首页](https://github.com/Image-Zhang/anti-detr) | 论文的高分辨率检测头和骨干需分开看。未在作者仓库核实 GWRN 源码，只使用本地论文作背景。 | [UNVERIFIED] |
| [UAV Small Target Detection Method Based on Frequency-Enhanced Multi-Scale Fusion Backbone](https://doi.org/10.3390/drones10020106) | Zhong 等 · Drones 2026 | [仓库首页](https://github.com/Zd-hub/UAV-Small-Target-Detection-Method-Based-on-Frequen-cy-Enhanced-Multi-Scale-Fusion-Backbone) | R18 上综合频率增强、多核融合和损失优化。本次只作背景，未把论文的联合增益记到单个模块。 | [UNVERIFIED] |
