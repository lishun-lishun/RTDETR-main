# RT-DETR Neck v9 (NeckN9 - NeckN12)

本轮四个候选全部建立在 `DUT-Anti-UAV` 已取得实测正增益的四项机制（`NeckN2 CDCRep`、`NeckY CoarsePathDrop`、`NeckW PANGradient`、`NeckX CentroidShift`）之上，严格保持各自父模型（`Baseline_R18` 与 `Imp1_Backbone_HRNetStarFast`）的部署参数量、计算量、单分支算子图与配对随机初始化完全不变，并通过 `CachedDeviceAIFI` 消除原生 `AIFI` 每帧 CPU 位置编码构建与跨设备拷贝。

| 注册模型名（`R18_` / `Imp1_`） | 修改位置（R18 / Imp1 层号） | 核心机制与消融角色 | 部署开销（相对父模型） |
| :--- | :--- | :--- | :---: |
| `NeckN9_P3DualCDC` | `9, 19` / `5, 15` | 仅在 `F3` 使用双频带中心差分重参数化（50% 通道 `theta=0` 保留低频前景能量稳 `AP50`，50% 通道学习各向异性中心差分提 `AP75-AP95`），修复全四层 `N2` 对 `AP50` 的轻微抑制。 | `+0.00M` / `+0.00G` |
| `NeckN10_DecoupledP3` | `9, 18, 20` / `5, 14, 16` | 纯训练期双向 `P3` 解耦：前向 `P4->P3` 随机屏蔽粗支路（`NeckY`, `p=0.15`）+ 反向 `F4->F3` 半梯度保护（`NeckW`, `0.5x`），训练期与部署期均零额外参数。 | `+0.00M` / `+0.00G` |
| `NeckN11_DecoupledCentroid` | `9, 18, 19, 20` / `5, 14, 15, 16` | 双向 `P3` 解耦（`Y + W`）叠加 `F3` 反对称亚像素质心对齐核（`NeckX`，仅 512 个标量参数，兼顾高 `Precision` 与 `AP50` 召回）。 | `+0.00M` / `+0.00G` |
| `NeckN12_DecoupledDualCDC` | `9, 18, 19, 20` / `5, 14, 15, 16` | 双向 `P3` 解耦（`Y + W`）叠加 `F3` 双频带中心差分重参数化（`N9`），与 `Y / W / N9 / N10` 构成完整正交消融矩阵。 | `+0.00M` / `+0.00G` |

## 验证与测速

```bash
python rtdetr_neck_v9/verify.py
CUDA_VISIBLE_DEVICES=0 python rtdetr_neck_v9/verify.py --bench
```
