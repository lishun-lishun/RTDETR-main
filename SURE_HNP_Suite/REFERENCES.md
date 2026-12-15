# 相关工作与差异审查线索

- HCC-DETR: A high-resolution network with context injection and dynamic fusion for aerial imagery, Digital Signal Processing 185 (2026) 106539, DOI https://doi.org/10.1016/j.dsp.2026.106539. 用户上传原文 Table 5/6：CIGLA+HFE 与再加入 CADF 的 AP 30.6→31.3，APs 23.3→23.3，APm 40.0→41.6（VisDrone val）。HFE 不适宜直接用于混合尺度任务：P2–P4 取代 P3–P5，114 GFLOPs vs baseline 57。SURE 第一阶段保持三尺度接口和 P5。本文不是 HCC-DETR 复现。
- SKNet, CVPR 2019: Selective Kernel Networks, https://arxiv.org/abs/1903.06586. 动态加权多卷积核不构成独立原创点。
- TridentNet, ICCV 2019: Scale-Aware Trident Networks for Object Detection, https://arxiv.org/abs/1901.01892. 感受野与尺度相关研究。
- LSKNet, ICCV 2023: Large Selective Kernel Network for Remote Sensing Object Detection, https://arxiv.org/abs/2303.09030. 空间位置相关感受野选择，必须比较实质差异。
- ASFF, Learning Spatial Fusion for Single-Shot Object Detection, https://arxiv.org/abs/1911.09516. 空间自适应融合已有相关工作。
- Dynamic Head, CVPR 2021, https://arxiv.org/abs/2106.08322. 尺度/空间/任务感知的检测头。
- RT-DETRv3, https://arxiv.org/abs/2409.08475. 密集辅助正样本监督已有先例。
- 本包的候选区别：互斥采样位置环集合、共享局部检测探针比较四种信息加入方式、效用软目标对动态路由的显式监督。并不保证学术原创性。特别要检索 ring/annular convolution、counterfactual expert routing、utility-guided routing、dynamic receptive field 和 task-aware expert selection 的相关工作；不能因为名称不同而声称创新。
