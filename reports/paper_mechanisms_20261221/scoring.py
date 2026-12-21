"""Weighted score of every mechanism (0-10 each). Order: problem 25 %, maths 20 %, evidence 15 %, room for own research 15 %, params + latency 15 %, feasibility 10 %. Class is set by hand: a refuted premise or a failed equivalent in this repository means D whatever the score."""
W = (.25, .20, .15, .15, .15, .10)
T = [("PSC+TDN 采样密度重分配（自研）", 8, 8, 4, 7, 6, 8, "A"), ("PSC 相位分组卷积（自研）", 8, 8, 5, 7, 4, 9, "A"), ("FDR+LQE 分布式框回归（D-FINE 类，已实现）", 7, 8, 6, 3, 7, 9, "A"),
     ("对抗特征扰动（SET-API / UGS-UR）", 5, 5, 6, 6, 9, 6, "B"), ("TDN 去 PAN 的 Neck（自研）", 5, 7, 6, 4, 10, 10, "B"), ("椭圆辅助监督（ReDHF-EGSS）", 5, 6, 5, 4, 9, 6, "B"),
     ("Decoder 3 层减 2 层", 3, 6, 6, 2, 9, 10, "C"), ("非均匀分箱+熵损失（UGS）", 6, 5, 4, 3, 9, 7, "C"), ("AvgPool 下采样（EagleConv 的结构部分）", 5, 6, 6, 2, 8, 9, "C"), ("双中心高斯核（EagleConv-DDF）", 4, 5, 6, 3, 7, 8, "C"), ("FDConv", 3, 6, 7, 3, 5, 6, "C"),
     ("归一化流定位损失（TOLF）", 4, 5, 4, 3, 7, 6, "D"), ("P1/S2 高分辨率回注（ReDHF-CSDF+FSQI）", 6, 6, 6, 3, 1, 5, "D"), ("背景平滑（SET-HBS）", 4, 2, 5, 3, 9, 4, "D"), ("高通+补丁注意力（HS-FPN）", 4, 3, 5, 2, 4, 6, "D"), ("StarNet/SPD/OKM/MSDA（STRUAV）", 4, 4, 3, 1, 4, 6, "D"), ("HG/CSCM/SAHC（Eagle-YOLO）", 4, 3, 5, 1, 6, 8, "D"), ("查询共识平均（自研设想）", 5, 4, 2, 5, 9, 9, "D")]
R = sorted(((sum(a * b for a, b in zip(W, t[1:7])), t) for t in T), key=lambda r: ("ABCD".index(r[1][7]), -r[0]))
print("| 机制 | 问题匹配 | 数学机制 | 证据 | 创新空间 | 参数延迟 | 可实现 | **加权分** | 类 |\n|---|---:|---:|---:|---:|---:|---:|---:|:-:|")
for s, t in R: print(f"| {t[0]} | " + " | ".join(map(str, t[1:7])) + f" | **{s:.2f}** | {t[7]} |")
