# AutoPath-L2 Suite (V1 保留 + V2 五大核心升级)

## 四个对照实验（均严格锁定 `exp31_legacy` 超参，Neck/Head 100% 与原版一致）
- **V1（保留原版）**：
  - `01_AutoPathL2_Exp32`（基于 `03_Imp1_Exp32_Backbone`）
  - `02_AutoPathL2_HRNet`（基于 `02_Baseline_HRNet`）
- **V2（针对五大核心缺陷升级）**：
  - `03_AutoPathL2V2_Exp32`（基于 `03_Imp1_Exp32_Backbone`）
  - `04_AutoPathL2V2_HRNet`（基于 `02_Baseline_HRNet`）

## V2 针对五大核心缺陷的改进
1. **硬成本 STE + 无截断温度退火 Sigmoid + 10× 门控学习率**：直接对真实硬裁剪成本施加约束，消除软成本与硬裁剪脱节、截断梯度饱和与门控学不动的问题。
2. **分支级节点-路径显式协同（Synergy Loss）+ 每支最小深度锚点保护**：源分支节点活力下降时联动惩罚对应出边，关键路径梯度反向拉住源分支节点，杜绝分支退化为纯 Identity。
3. **高分辨率高频保真约束（Stage2-P2 → Stage4-P3 `HF-Fidelity`）+ P2/P3 成本保护**：训练期零显存增量保住微小无人机高频空间响应，推理期 `0.00 ms` 开销。
4. **部署态实测 GPU 延迟 LUT**：训练启动前对融合部署态块与融合边在当前 GPU 上实测 FP16 毫秒延迟，彻底消除训练态（如 `RepStarFast` 多分支）与真实部署延迟的偏差。
5. **三阶段课程调度（Warmup 0–10 → 退火联合搜索 10–95 → 拓扑冻结微调 95–150）**：第 95 轮永久冻结二值拓扑，留出 55 轮让卷积权重和 BN 在最终部署拓扑上充分收敛；训练完直接 `RTDETR("best.pt") -> model.fuse()` 即可物理加速。

## 运行步骤
```bash
unzip -o AutoPath_L2_V1V2_Package.zip -d .
python AutoPath_L2_Suite/install.py --apply
python AutoPath_L2_Suite/prepare_configs.py --smoke --device cuda:0

# 4 张空闲卡同时跑 V1 + V2（或用 --only v1 / --only v2 分批跑）
python AutoPath_L2_Suite/train_queue.py --gpus 0,1,2,3 --only all --execute

# 空闲单卡统一评测 + 配对纯 FP16/FP32 测速
CUDA_VISIBLE_DEVICES=0 python AutoPath_L2_Suite/eval_autopath.py
```
