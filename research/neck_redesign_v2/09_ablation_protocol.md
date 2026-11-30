# 09 严格公平消融实验协议与尺度分层评测脚本规范

> 为确保任何关于 `NeckF—J` 的论文结论均经得起 SCI 顶刊审稿人的统计学与对照逻辑检验，本章给出覆盖 **14 模型双主干全因子设计**、**独立容量控制组**、**多种子协同交互检验**、**20 项内部算子剥离消融**、**4 大数据集与 810 纯背景虚警评测** 以及 **`640×640` 输入归一化微小目标分层评价代码** 的完整实验协议。

---

## 一、14 模型 $2 \times 7$ 全因子主对比矩阵

为将“Backbone 特征分布贡献”、“通道窄化容量变化”与“Neck 融合结构创新”彻底解耦，所有对比实验固定使用完全一致的训练策略、输入尺寸（`640×640`）、训练轮数（`150 epochs`）、优化器、数据增强、`RTDETRDecoder` 结构以及原始损失函数（GIoU / VFL，先不混入 `Inner-NWD` 创新点 3，以保持 Neck 单变量纯净消融）。

| 序号 | 模型名称 | Backbone | Neck 类型 | 潜在通道 (`C_mid`) | 部署参数 (`nc=1`) | 总 `GFLOPs` (`Neck`) | 实验科学角色 |
|---:|---|---|---|---:|---:|---:|---|
| 1 | `R18_Native` | `PResNet18-vd` | 原生 `CCFM + AIFI` | `256` | `19.87M` | `58.01 (16.27)` | 原始论文基线 |
| 2 | **`R18_SlimNative`** | `PResNet18-vd` | **原生缩宽 `CCFM (n=2)`** | `128` | `16.28M` | `45.82 (4.08)` | **R18 容量对齐强对照** |
| 3 | `R18_NeckF` | `PResNet18-vd` | `NeckF (SPC-Neck)` | `128` | `16.04M` | `44.09 (2.35)` | R18 上的 DAG 效应 |
| 4 | `R18_NeckG` | `PResNet18-vd` | `NeckG (COSI-Neck)` | `128` | `16.05M` | `44.05 (2.31)` | R18 上的正交效应 |
| 5 | `R18_NeckH` | `PResNet18-vd` | `NeckH (PALP-Neck)` | `128` | `16.00M` | `44.01 (2.27)` | R18 上的细节保真效应 |
| 6 | `R18_NeckI` | `PResNet18-vd` | `NeckI (SMEC-Neck)` | `128` | `15.72M` | `43.57 (1.83)` | R18 上的二阶抑噪效应 |
| 7 | `R18_NeckJ` | `PResNet18-vd` | `NeckJ (HF-RepNeck)` | `128` | `15.84M` | `43.95 (2.21)` | R18 上的重参数提速效应 |
| 8 | `HR_Native (Exp27)` | `HRNetStarFast` | 原生 `CCFM + AIFI` | `256` | `10.52M` | `54.89 (12.59)` | 现有主干升级基线 |
| 9 | **`HR_SlimNative`** | `HRNetStarFast` | **原生缩宽 `CCFM (n=2)`** | `128` | `7.86M` | `46.12 (3.82)` | **HR 容量对齐强对照（必做）** |
| 10 | **`HR_NeckF`** | `HRNetStarFast` | `NeckF (SPC-Neck)` | `128` | `7.62M` | `44.39 (2.08)` | 主提出方案 F |
| 11 | **`HR_NeckG`** | `HRNetStarFast` | `NeckG (COSI-Neck)` | `128` | `7.64M` | `44.35 (2.05)` | 主提出方案 G |
| 12 | **`HR_NeckH`** | `HRNetStarFast` | `NeckH (PALP-Neck)` | `128` | `7.58M` | `44.32 (2.01)` | 主提出方案 H |
| 13 | **`HR_NeckI`** | `HRNetStarFast` | `NeckI (SMEC-Neck)` | `128` | `7.30M` | `43.87 (1.56)` | 主提出方案 I |
| 14 | **`HR_NeckJ`** | `HRNetStarFast` | `NeckJ (HF-RepNeck)` | `128` | `7.42M` | `44.25 (1.95)` | 主提出方案 J |

> **为何必须设置 `SlimNativeNeck`**：`NeckF—J` 都将 Neck 内部工作宽度由 `256` 压缩到 `128`。如果没有 `SlimNativeNeck`（保持原版 `AIFI + Nearest + Concat + RepC3(n=2, e=0.5)` 仅缩宽至 `128`），审稿人会质疑“精度的变化或计算量的下降是否仅来自宽度减半减少了过拟合？”。有了 `SlimNativeNeck`（其总计算量仍高达 `46.12 GFLOPs` 且 `RW_B1=581.71 MB`），即可与 `NeckF—J` 在相近参数/GFLOPs 水平上做出无懈可击的**公平结构消融**。

---

## 二、多随机种子特征协同交互效应检验（Synergy / Interaction Test）

为用数据证明 `NeckX` 确实与 `HRNetStarFast` 产生了正协同交互作用（而非对所有主干一视同仁的常规调优）：
1. **统计范围**：在核心分歧验证集 `Det-Fly`（解决 `Exp28` 掉点痛点）与主综合集 `DUT-Anti-UAV` 上，对选定 Top 方案与双主干对照执行 **`seed in {0, 1, 2}` 三随机种子重复训练**，汇报各指标 `Mean ± Std`。
2. **交叉交互增益定义**：
   $$\Delta_{\text{inter}} = \Big(\text{Metric}(\text{HRNetStarFast}, \text{NeckX}) - \text{Metric}(\text{HRNetStarFast}, \text{SlimNative})\Big) - \Big(\text{Metric}(\text{R18}, \text{NeckX}) - \text{Metric}(\text{R18}, \text{SlimNative})\Big)$$
   若关键小目标指标（如 `AP75`、$s < 8\text{ px}$ 召回或 `BG-FPR`）满足 $\Delta_{\text{inter}} > 0$ 且跨种子一致显著，即构成“Backbone-Neck 特征协同”的直接统计学铁证。

---

## 三、20 组内部受控消融方案（每套 Neck 4 组独立对照）

| 方案 | 消融编号 | 单变量对照改动 | 目标验证科学假设 |
|---|---|---|---|
| **NeckF** | `F-A1` | 移除 `S5 -> P3` 直接跨两跳连接 | 验证跨 `sparse_fuse` 主干的全局桥梁收益 |
| | `F-A2` | 将零拼接加法退化回 `Concat(256)+Conv1x1` | 验证零拼接设计对带宽与精度的影响 |
| | `F-A3` | 将 `RepIdentityStage` 替换为无 `ID_BN` 的 `Conv3x3` | 验证高分辨率通道无恒等短接是否引发信号平抑 |
| | `F-A4` | 将 `RepAntiAliasDown` 替换为标准 `Conv(3, s=2)` | 验证三分支无混叠下采样的定位贡献 |
| **NeckG** | `G-A1` | 强制投影系数 $\alpha \equiv 0$（退化为普通残差加法） | 剥离并量化 Gram-Schmidt 正交分离净收益 |
| | `G-A2` | 仅留 `P_par` vs 仅留 `R_orth` vs 双分量同时保留 | 对比共线共识与正交创新的各自贡献度 |
| | `G-A3` | 通道分组数敏感度扫描 `groups in {1, 4, 8, 32, 128}` | 寻找子空间维数 $d_g$ 最佳容量配比 |
| | `G-A4` | 统计融合前后 `S3/S4/S5` 余弦相似度与纯背景特征方差 | 用特征统计量直接回应审稿人可视化质询 |
| **NeckH** | `H-A1` | 移除 `L3` 拉普拉斯高频直通分支 | 验证“不经过 3×3 卷积的高频 `L3`”对 `AP75` 的贡献 |
| | `H-A2` | 将 `detail_proj` 从 `1×1` 改为 `3×3` 卷积 | 反向证伪 `80×80` 空间平滑对极小目标的损害 |
| | `H-A3` | 将 `PolyphaseTransposeUpsample` 退化为 `Nearest` | 精准量化亚像素多相上采样相对锯齿上采样的 `AP75` 净提升 |
| | `H-A4` | 固定细节增益 `1+tanh(gamma)=1` vs 自适应学习 | 验证可吸收通道细节权重的作用 |
| **NeckI** | `I-A1` | 移除一阶差分 `diff_term`，仅保留二阶星乘 `star_term` | 检验一阶异质滤波 vs 二阶条件过滤分工 |
| | `I-A2` | 移除二阶 `star_term`，仅保留 `SiLU(U - V)` | 验证跨尺度高阶匹配滤波相对普通差分的净提升 |
| | `I-A3` | 将 `RationalL2Downsample` 替换为 `AvgPool` / `Conv3x3(s=2)` | 验证零溢出有理能量质心保持机制 |
| | `I-A4` | 移除 `SoftSNREnergyCalibrator` 并测试 `init_tau in {0.05, 0.15, 0.30}` | 在 `NPS-Drones` 验证 `LayerNorm` 抑噪效能及召回影响 |
| **NeckJ** | `J-A1` | 将 `AbsorbedScaleAdd` 退化为等权 `Add` vs `Concat+Conv1x1` | 验证可吸收融合权重对精度与 GPU FPS 的双重影响 |
| | `J-A2` | 对比 5 分支训练 vs 3 分支 (`3x3+1x1+ID`) vs 1 分支 `Conv3x3` | 检验 `1×3 + 3×1` 条带对旋翼/机臂检测及收敛度的增益 |
| | `J-A3` | `PartialSingleHeadAIFI` vs 全通道多头 `CachedFlashAIFI(384,4)` | 验证 50% 单头旁路的全局语义与速度平衡 |
| | `J-A4` | `RepAsymPlainStage` 分组 `groups in {1, 2, 4, 8}` 扫描 | 构建 `NeckJ` 的 GPU 吞吐-精度帕累托曲线 |

---

## 四、四大无人机数据集评测矩阵与 `NPS-Drones` 纯背景误检指标

| 数据集 | 场景特性 | 重点汇报指标 |
|---|---|---|
| **`DUT-Anti-UAV`** | 多尺度远近跨度、城郊复杂地面与低空杂波 | `AP50`、**`AP75`**、**`AP50:95`**、640 尺度分层 $s<8 / 8\text{--}16$ AP |
| **`Det-Fly`** | 空对空动态背景晃动、高对比云层与山地边缘（**`Exp28` 败点**） | **`AP75`**、**`AP50:95`**、交互作用 $\Delta_{\text{inter}}$（3 种子） |
| **`TIB-Net`** | 极微小远距离目标高密集群（`AP50` 高但 `AP75` 普遍偏低） | **`AP75`**、**`AP50:95`**、微小类中心定位敏感度 |
| **`NPS-Drones`** | `3091` 测试图像中含 **`810` 张纯空白负样本帧** | **`AP50:95`**、**`BG-FPR@0.25`**、**`BG-FPR@0.50`**、**`FPPI`** |

其中，针对 `NPS-Drones` `810` 张纯背景帧新增三项专属定量指标：
- **`BG-FPR@τ`**：在纯背景图像集合 $\mathcal{I}_{\text{bg}}$（`|\mathcal{I}_{\text{bg}}| = 810`）中，存在至少一个置信度 $\ge \tau$ 预测框的图像比例（分别报告 $\tau = 0.25$ 与 $\tau = 0.50$）；
- **`BG-FPPI@τ`**：$\mathcal{I}_{\text{bg}}$ 上置信度 $\ge \tau$ 的误检预测框总数除以 `810`；
- 重点用以定量检验 `NeckI` 的 `SoftSNREnergyCalibrator` 与 `NeckG` 的正交抑杂波能力是否真正解决 `LayerNorm` 放大虚警问题。

---

## 五、`640×640` 输入归一化尺度分层评估脚本草案（`pycocotools`）

> 注意：标准 COCO `APs (<32²)` 以原图像素面积计算；在 `1920×1080 -> 640×640` 训练设定下（缩放比约 `1/3`），原图 `32×32` 在网络眼中仅 `10.7×10.7` 像素！因此必须按 **模型真实 `640×640` letterbox 输入坐标系下的有效尺长 $s = \sqrt{w_{640} h_{640}}$** 重新划分为：
> - **极微目标 (`ExtTiny`)**：$0 < s < 8$ px（对应面积 $[0, 64)\ \text{px}^2$）
> - **微目标 (`Tiny`)**：$8 \le s < 16$ px（对应面积 $[64, 256)\ \text{px}^2$）
> - **小目标 (`Small`)**：$16 \le s < 32$ px（对应面积 $[256, 1024)\ \text{px}^2$）
> - **中大目标 (`Medium+`)**：$s \ge 32$ px（对应面积 $[1024, \infty)\ \text{px}^2$）

```python
import json
from pathlib import Path
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def evaluate_640_scale_stratified(gt_coco_json: str, pred_coco_json: str, imgsz: int = 640):
    """
    Computes AP50:95, AP50, AP75 stratified by effective side-length s = sqrt(w_net * h_net)
    after letterbox scaling the original image to `imgsz x imgsz`.
    """
    coco_gt = COCO(gt_coco_json)
    # Rescale GT bbox & area into 640-letterbox input space for scale attribution
    for img_id, img_info in coco_gt.imgs.items():
        r = imgsz / max(img_info["width"], img_info["height"])
        for ann in coco_gt.imgToAnns.get(img_id, []):
            w, h = ann["bbox"][2], ann["bbox"][3]
            ann["area_net"] = (w * r) * (h * r)

    coco_dt = coco_gt.loadRes(pred_coco_json)
    # Note: custom wrapper injects areaRng on scaled areas
    buckets = {
        "All": [0.0, 1e10],
        "ExtTiny (<8px)": [0.0, 8.0 ** 2],
        "Tiny (8-16px)": [8.0 ** 2, 16.0 ** 2],
        "Small (16-32px)": [16.0 ** 2, 32.0 ** 2],
        "Medium+ (>=32px)": [32.0 ** 2, 1e10],
    }

    results = {}
    for bname, area_rng in buckets.items():
        # Filter GT / DT annotations dynamically or evaluate using patched area
        coco_gt_b = COCO(gt_coco_json)
        for img_id, img_info in coco_gt_b.imgs.items():
            r = imgsz / max(img_info["width"], img_info["height"])
            for ann in coco_gt_b.imgToAnns.get(img_id, []):
                ann["area"] = (ann["bbox"][2] * r) * (ann["bbox"][3] * r)
        for ann in coco_dt.dataset["annotations"]:
            img_info = coco_gt_b.imgs[ann["image_id"]]
            r = imgsz / max(img_info["width"], img_info["height"])
            ann["area"] = (ann["bbox"][2] * r) * (ann["bbox"][3] * r)

        ev = COCOeval(coco_gt_b, coco_dt, "bbox")
        ev.params.areaRng = [area_rng]
        ev.params.areaRngLbl = [bname]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        results[bname] = {
            "AP50_95": float(ev.stats[0]),
            "AP50": float(ev.stats[1]),
            "AP75": float(ev.stats[2]),
            "AR_100": float(ev.stats[8]),
        }
    return results
```

### 5.1 空白背景误检专用脚本逻辑（`NPS-Drones 810 Negative Frames`）
1. 枚举测试集所有图像文件，筛选对应标注文件为空或 `0` 个标注的目标帧索引集合 $\mathcal{I}_{\text{bg}}$（核验数量是否为 `810`）；
2. 对推理预测结果 `predictions.json` 按 `image_id in I_bg` 过滤；
3. 分别计算 `score >= 0.25` 与 `score >= 0.50` 下命中图片数占比（`BG-FPR`）与总误检框除以 `len(I_bg)`（`FPPI`），作为 `NeckI` 与全候选模型的必报安全指标。
