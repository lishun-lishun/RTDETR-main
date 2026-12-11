# AutoPath-L2 Backbone Suite (`01_AutoPathL2_Exp32` & `02_AutoPathL2_HRNet`)

## 核心设计
- **全程端到端自学习节点 + 路径选择**：取消固定 `budget`，为 Stage 1-4 的所有可跳过残差块（节点）与跨尺度融合边（路径）分配可学习拉伸 Sigmoid + STE 二值门控，联合硬件感知（计算量 + 高分辨率访存）稀疏目标全程自学习，100% 继承 `hrnetv2_w18` 预训练权重。
- **双骨干对称对照（参数与 Neck 100% 与原版一致）**：
  - `01_AutoPathL2_Exp32`：严格对齐 `03_Imp1_Exp32_Backbone`（`HRNetRepStarFast` + Slim Exp32 Neck）
  - `02_AutoPathL2_HRNet`：严格对齐 `02_Baseline_HRNet`（`BaseHRNetV2W18` + Native RT-DETR Neck）
- **零额外部署脚本、训练完直接加速**：所有门控均实现标准 `switch_to_deploy()`，任意标准测试代码调用 `RTDETR("best.pt")` + `model.fuse()`（或 `model.val()`）时自动物理删除失活节点与失活路径、解包保留节点并融合 Conv+BN，精度误差 `< 1e-4`，直接获得真实推理加速。

## 运行步骤
```bash
# 1. 解压并注册模块（幂等，支持 --uninstall 一键还原）
unzip -o AutoPath_L2_Backbone_Package.zip -d .
python AutoPath_L2_Suite/install.py --apply

# 2. 生成两套配置文件并做全链路冒烟测试（梯度 + 物理剪枝 + fuse等价性 + ckpt直读）
python AutoPath_L2_Suite/prepare_configs.py --smoke

# 3. 启动两个实验训练（严格锁定 exp31_legacy 超参，非 DDP 一卡一进程）
python AutoPath_L2_Suite/train_queue.py --gpus 0,1 --execute

# 4. 空闲单卡统一评测与配对纯 FP16/FP32 测速
CUDA_VISIBLE_DEVICES=0 python AutoPath_L2_Suite/eval_autopath.py
```
