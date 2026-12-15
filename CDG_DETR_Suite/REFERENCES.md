# 相关工作与差异审查起点

- Anti-DETR, Neurocomputing 2026, DOI 10.1016/j.neucom.2026.132935：WTConv/GWRN、MRFPN、HIFI；本方案不采用小波或直方图注意力。
- UAV-DETR, arXiv:2603.22841：WTConv、窗口注意力、SBA融合、Inner-CIoU/NWD；本方案保留原生三尺度Decoder与原损失。
- HRNet, Deep High-Resolution Representation Learning for Visual Recognition, TPAMI：高分辨率信息持续传播；本方案窄支路，不复制四分支。
- FreqFusion, arXiv:2408.12879：跨尺度特征一致性与边界恢复；本方案局部差异保护仅为数学约束候选。
- RT-DETRv3, arXiv:2409.08475：训练期密集辅助监督；本方案研究浅层几何和困难背景，而非宣称辅助监督本身原创。
- DEIM, CVPR 2025：DETR匹配与训练收敛；本方案不更改匹配。
- OHEM, CVPR 2016：困难样本挖掘已有成熟研究；排序及hard negative本身非原创。
- SPD-Conv, arXiv:2208.03641：Space-to-depth已用于小目标检测，PixelUnshuffle非原创。
- OverLoCK, CVPR 2025, arXiv:2502.20087：上下文条件局部特征；CDPC的多方向对称邻域预测须进一步与中心差分、局部对比、方向滤波、红外弱小目标方法做数学级比较。

本文件是相关工作审查起点而非完整系统综述，未证明新颖性。
