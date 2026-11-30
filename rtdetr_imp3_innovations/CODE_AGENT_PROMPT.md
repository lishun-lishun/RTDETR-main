# 给 Code Agent 的执行提示词（RT-DETR 创新点 3 四卡并行筛选 — DUT-UAV）

我已将 4 个零/近零推理开销的 RT-DETR 创新点 3 参考模块代码包 `rtdetr_imp3_innovations/` 放到项目目录中。我现在有 4 张空闲 GPU，准备在 `DUT-UAV`（DUT Anti-UAV）数据集上并行筛选第三个创新点（替代此前效果不佳的 `Imp3_Loss_InnerNWD`）。请你基于 `RTDETR-main` 的 `codex/uav-research-integration` 分支完成集成、冒烟验证与四卡并行启动。

### 一、严格对齐原则
1. 所有实验的训练超参数（epochs、lr、optimizer、weight_decay、warmup、imgsz、seed=0、数据增强、评估方式等）必须与原始 `RT-DETR-R18_seed0` 100% 保持一致。
2. 训练命令必须显式设置：`--batch 8 --micro-batch 8`。
3. 先检查仓库中 `DUT-UAV` 数据集的配置路径，以及 `RT-DETR-R18_seed0` 在 `DUT-UAV` 上是否已有基准测试结果；如果没有，请同步提示我以便安排基线对照。

### 二、需要实现的 4 个创新点 3 候选方案（模块化开关，互不干扰）
请参考 `rtdetr_imp3_innovations/` 中的参考实现，在 `RT-DETR-R18` 基线上分别实现以下 4 个独立可切换的改进方案：

1. **`Imp3A_ScaleAdaptiveCDN`**（参考 `imp3_a_scale_adaptive_cdn.py`，纯训练期，零推理开销）：
   - 在 RT-DETR 的 `get_contrastive_denoising_training_group` 中接入 `apply_scale_adaptive_cdn_box_noise`；
   - 按 GT 归一化面积 `area = w * h` 动态缩放正样本去噪幅度：`scale_i = base_scale * clamp((area / 0.01) ** 0.25, 0.25, 1.0)`，负样本保持原幅度。
2. **`Imp3B_SaliencyQuerySel`**（参考 `imp3_b_saliency_query_sel.py`，近零开销）：
   - 在 Encoder 输出展平做 Top-K Query Selection 之前，接入 `LocalSaliencyBias(hidden_dim=256)`，对各尺度特征计算 `MaxPool3x3 - AvgPool3x3` 局部峰值显着性偏置并残差加到 `enc_outputs_class` 上。
3. **`Imp3C_ScaleMatcherO2M`**（参考 `imp3_c_scale_matcher_o2m.py`，纯训练期，零推理开销）：
   - 在 `HungarianMatcher` 中对小目标（`area < 0.01`）累加 `compute_small_target_center_cost`（权重 1.0）；
   - 在训练阶段对 Decoder 最后一层增加 `AuxiliarySmallO2MLoss(top_k=2, small_area_thresh=0.01, loss_weight=0.25)`，推理阶段完全不执行。
4. **`Imp3D_ScaleMPDIoU`**（参考 `imp3_d_scale_mpdiou.py`，纯训练期，零推理开销）：
   - 用 `mpdiou_loss` 替代原版 `GIoU Loss`；
   - 在 VFL 正样本上应用 `compute_scale_aware_vfl_weights(boost_alpha=0.5, ref_area=0.01)` 的温和尺度加权。

### 三、冒烟测试与 4 卡并行启动
1. 先运行 `python -m rtdetr_imp3_innovations.smoke_test` 确认参考模块无误；
2. 集成到 RT-DETR 后，对 4 个完整模型各跑一遍 dummy forward + backward 冒烟测试，确认无 NaN、无维度报错，且 `Imp3A / Imp3C / Imp3D` 参数量与 `RT-DETR-R18` 完全一致（19.87M），`Imp3B` 新增参数 < 0.001M；
3. 冒烟通过后，为我生成并启动 4 张空闲卡的并行训练与 `test` split 评测脚本（严格使用 `--batch 8 --micro-batch 8`），在 `DUT-UAV` 上分别运行 `Imp3A`、`Imp3B`、`Imp3C`、`Imp3D`，最后按我的标准 Markdown 消融表格式汇总结果。

请先检查 `DUT-UAV` 数据集路径以及 CDN / QuerySelection / Matcher / Criterion 的代码位置，向我简要汇报后再开始集成与冒烟测试。
