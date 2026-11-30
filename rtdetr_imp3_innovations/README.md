# RT-DETR Innovation 3 (Head / Matching / Loss) Package

包含 4 个针对无人机极小目标、**零或近零推理开销**的 RT-DETR 第三创新点候选模块（适配 4 卡在 `DUT-UAV` 上并行筛选）：

- `imp3_a_scale_adaptive_cdn.py`: `Imp3A_ScaleAdaptiveCDN` — 尺度自适应对比去噪（0 推理开销）
- `imp3_b_saliency_query_sel.py`: `Imp3B_SaliencyQuerySel` — 局部峰值显着性引导 Query 筛选（< 0.001M 参数，< 0.05ms）
- `imp3_c_scale_matcher_o2m.py`: `Imp3C_ScaleMatcherO2M` — 小目标中心距离平滑匹配 + 末层辅助 O2M 监督（0 推理开销）
- `imp3_d_scale_mpdiou.py`: `Imp3D_ScaleMPDIoU` — MPDIoU 回归损失 + 温和尺度感知 VFL（0 推理开销）
- `smoke_test.py`: 4 个模块的 forward + backward 冒烟验证脚本
- `CODE_AGENT_PROMPT.md`: 直接发给 Code Agent 的四卡并行执行提示词（已对齐 `--batch 8 --micro-batch 8` 与 Base 超参）
