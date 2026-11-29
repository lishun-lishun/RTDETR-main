# RT-DETR Neck Innovations Package

包含 5 个针对无人机小目标检测、兼顾**减参提速 + 与 HRNetStarFast 协同提精**的 RT-DETR Neck 改进模块：

- `neck_a_lcd_reppconv.py`: 方向 1 — 零参数局部差分增强 (LCDE) + 重参数化部分卷积 (`LCDRepPConvC3`)
- `neck_b_star_rep.py`: 方向 2 — 非对称星型重参数化 (`AsymRepConv` + `StarRepC3`)
- `neck_c_dysample_gate.py`: 方向 3 — 极轻量亚像素动态上采样 (`DySampleLite`) + 语义门控 (`SemanticGate`)
- `neck_d_dyt_strip_aifi.py`: 方向 4 — 动态 Tanh 轴向条带编码器 (`DynamicTanh` + `DyTStripAIFI`)
- `neck_e_maxconv_down.py`: 方向 5 — 极值协同无损下采样 (`MaxConvDown`)
- `smoke_test.py`: 模块冒烟测试与 `convert_to_deploy()` 等价性验证脚本
- `CODE_AGENT_PROMPT.md`: 直接发给 Code Agent 的完整执行提示词（已对齐 `--batch 8 --micro-batch 8` 与 Base 超参）
