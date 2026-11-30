# 05 创新方案 NeckH：多相子像素与拉普拉斯细节保持金字塔（PALP-Neck）

---

## 10.1 方法名称

- **中文名称**：多相子像素与拉普拉斯细节保持金字塔
- **英文名称**：Polyphase Sub-Pixel & Laplacian Detail-Preserving Pyramid
- **英文缩写**：**PALP-Neck**
- **YAML 注册模块名称**：`NeckH_PALPPyramid`（核心自定义算子为 `PolyphaseTransposeUpsample`、`LaplacianDetailPreservingP3`、`CoarseBandFuse`、`CachedFlashAIFI`、`RepAntiAliasDown`、`ConvBNAct`）

---

## 10.2 研究动机

1. **传统融合在 `P3` 上采样与 `RepC3` 阶段造成的物理损伤**：
   - 如 [02_problem_analysis.md](file:///E:/code/RT-DETR/RTDETR-main/research/neck_redesign_v2/02_problem_analysis.md) 推导所示，对于 `6×6` 像素的极微小无人机，要想达到 `IoU >= 0.75`（即直接决定 `AP75`），双轴中心定位误差必须控制在 **$\delta \le 0.445\text{ px}$**（仅相当于 `P3/8` 特征图上的 `0.0556` 个网格单元）。
   - 然而，原始 CCFM 的 `nn.Upsample(scale_factor=2, mode='nearest')` 将粗特征像素复制到 $2\times 2$ 块，造成系统性的 $\pm 0.25$ 网格（输入空间 $\pm 2.0\text{ px}$）零阶保持偏移；随后在 `80×80` 上串联多层 `RepC3(3×3)` 低通滤波，又把 `HRNetStarFast` 通过 `HaarP2FoldTransition` 好不容易保住的 stride-8 亚像素锐利峰值扩散平滑，严重拉低 `AP75` 与 `AP50:95`。
2. **现有改进方案（含 `Neck C` 的 `DySample`）的部署与带宽瓶颈**：
   - `Neck C` 通过动态偏移预测 + `F.grid_sample` 对齐上采样特征，但在 GPU 上属于非规则随机离散访存（实测 [verify_out.txt](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_out.txt) 显示 `Imp1_NeckC_SubPixelDyGate` 的 Neck 读写量仍高达 `633.65 MB`，模块数 `100` 个，且给 TensorRT 量化与多相内核融合带来兼容性阻力）。
3. **PALP-Neck 与现有方案的本质差异及与 `HRNetStarFast` 的协同机理**：
   - **频带解耦原则**：采用经典的 **Burt-Adelson 拉普拉斯分解** 在 `80×80` 的 `Z3` 上严格拆出 `40×40` 粗语义带 `Z3_coarse = AvgPool2x2(Z3)` 与 **零 `3×3` 平滑高通细节带** `L3 = Z3 - Z3_low`；跨尺度语义混合与重参数精炼只在 `40×40` 进行，高频亚像素边缘带 `L3` 仅通过可静态折叠系数的 `1×1` 投影直接注入最终 `F3`，**从拓扑与物理算子上杜绝 `3×3` 卷积抹平极小目标冲激响应**。
   - **可无损折叠的多相转置上采样（完全舍弃 `grid_sample`）**：`PolyphaseTransposeUpsample` 在训练期由“固定 `4×4` 精确双线性转置核 + 零初始化分组转置卷积残差 `ConvTranspose2d(4, s=2, p=1, groups=G) + BN`”并联构成；部署时 **100% 静态坍缩为单个规则 `nn.ConvTranspose2d(128, 128, 4, 2, 1, groups=4, bias=True)`**，同时兼得可学习亚像素相移校正能力与零动态采样开销量。
   - **与 `HRNetStarFast` 协同**：`HRNetStarFast` 的 `S3 (36ch)` 经过 `HaarP2FoldTransition` 与 6 轮融合已蕴含高信噪比高频结构；`NeckH` 还让自底向上的下采样 `RepAntiAliasDown` 直接采自纯净投影 `Z3` 而非输出 `F3`，使 `F3` 专职保留最锐利的亚像素高频点目标信息给 `RTDETRDecoder`。

---

## 10.3 网络结构

### 10.3.1 总体结构流程图

```mermaid
flowchart TB
    subgraph NeckH["NeckH (PALP-Neck) 频带解耦与多相上采样拓扑 (57个Neck模块, 0次Concat)"]
        direction LR
        S3["S3 [B,C3,80,80]"] --> Z3["ConvBNAct 1x1(no act)<br/>Z3 [B,128,80,80]"]
        S4["S4 [B,C4,40,40]"] --> Z4["ConvBNAct 1x1(no act)<br/>Z4 [B,128,40,40]"]
        S5["S5 [B,C5,20,20]"] --> P5p["ConvBNAct 1x1"] --> Z5["CachedFlashAIFI(384,4)<br/>Z5 [B,128,20,20]"]

        Z4 --> CBF1["CoarseBandFuse(up=True,g=4)<br/>Y4 [B,128,40,40]"]
        Z5 -->|PolyphaseTranspose x2| CBF1

        Z3 --> LDP3["LaplacianDetailPreservingP3<br/>(80x80 无3x3平滑直通L3)"]
        CBF1 --> LDP3
        LDP3 --> F3["F3 [B,256,80,80]"]

        Z3 --> D34["RepAntiAliasDown(g=2)<br/>D3->4 [B,128,40,40]"]
        CBF1 --> CBF2["CoarseBandFuse(up=False,g=4)<br/>F4_lat [B,128,40,40]"]
        D34 --> CBF2

        CBF2 --> D45["RepAntiAliasDown(g=2)<br/>D4->5 [B,128,20,20]"]
        Z5 --> CBF3["CoarseBandFuse(up=False,g=2)<br/>F5_lat [B,128,20,20]"]
        D45 --> CBF3

        CBF2 --> Out4["ConvBNAct(128->256)<br/>F4 [B,256,40,40]"]
        CBF3 --> Out5["ConvBNAct(128->256)<br/>F5 [B,256,20,20]"]
    end
```

### 10.3.2 核心模块 `LaplacianDetailPreservingP3` 内部数据流

```mermaid
flowchart LR
    Z3["Z3 [B,128,80,80]"] --> AP["AvgPool2d(2,2)<br/>Z3_coarse [B,128,40,40]"]
    AP --> DW["固定DW-ConvTranspose4x4_bilin<br/>Z3_low [B,128,80,80]"]
    Z3 --> Sub["L3 = Z3 - Z3_low<br/>(纯stride-8高频细节带)"]
    DW --> Sub

    AP --> Add4["Z3_coarse + Y4<br/>[B,128,40,40]"]
    Y4["Y4 [B,128,40,40]"] --> Add4
    Add4 --> RMix["RepIdentityBlock(g=2)<br/>U4 [B,128,40,40]"]
    RMix --> Poly["PolyphaseTransposeUpsample(g=4)<br/>F3_sem [B,128,80,80]"]

    Sub --> DProj["DetailProj 1x1(g=2) * (1+tanh(gamma))<br/>(部署期静态缩放进权重)"]
    Poly --> AddOut["F3_sem + F3_det"]
    DProj --> AddOut
    AddOut --> Out1["OutProj 1x1(128->256) -> F3"]
```

### 10.3.3 节点级 Tensor Shape 契约（`R18` / `HRNetStarFast`）

| 节点序号 (`R18 / HR`) | 模块名称与参数 | 输入节点 | 输出 Tensor Shape | 功能定位 |
|---|---|---|---|---|
| `8—10 / 4—6` | `ConvBNAct(128, k=1, act=False)` × 3 | `S3, S4, S5` | `Z3[80×80], Z4[40×40], P5_proj[20×20]` (`128ch`) | 潜空间线性对齐 |
| `11 / 7` | `CachedFlashAIFI(384, 4)` | `P5_proj` | `Z5 [B, 128, 20, 20]` | 零 H2D 同步全局语义编码 |
| `12 / 8` | `CoarseBandFuse(128, up_src=True, up_g=4, rep_g=4)` | `[Z4, Z5]` | `Y4 [B, 128, 40, 40]` | 多相上采样与粗尺度语义混合 |
| `13 / 9` | `LaplacianDetailPreservingP3(256, groups=4)` | `[Z3, Y4]` | **`F3 [B, 256, 80, 80]`** | **Burt-Adelson 拉普拉斯分解直通输出** |
| `14 / 10` | `RepAntiAliasDown(128, groups=2, act=True)` | **`Z3`** | `D3->4 [B, 128, 40, 40]` | 从纯净 `Z3` 直接无混叠下采样 |
| `15 / 11` | `CoarseBandFuse(128, up_src=False, up_g=4, rep_g=4)` | `[Y4, D3->4]` | `F4_lat [B, 128, 40, 40]` | 中尺度语义与空间详情融合 |
| `16 / 12` | `RepAntiAliasDown(128, groups=2, act=True)` | `F4_lat` | `D4->5 [B, 128, 20, 20]` | 下采样至 `P5` |
| `17 / 13` | `CoarseBandFuse(128, up_src=False, up_g=4, rep_g=2)` | `[Z5, D4->5]` | `F5_lat [B, 128, 20, 20]` | 高层特征回流增强 |
| `18—19 / 14—15` | `ConvBNAct(256, k=1, act=True)` × 2 | `F4_lat, F5_lat` | **`F4 [B, 256, 40, 40], F5 [B, 256, 20, 20]`** | 升维至 Decoder 256 维标准接口 |
| `20 / 16` | `RTDETRDecoder(nc, 256, 300, 4, 8, 3)` | `[F3, F4, F5]` | `[B, 300, 4+nc]` | 端到端查询解码 |

---

## 10.4 数学原理

### 10.4.1 Burt-Adelson 拉普拉斯细节带无损分离

在 `LaplacianDetailPreservingP3` 中，对对齐后的 stride-8 特征 $\mathbf{Z}_3 \in \mathbb{R}^{B \times C \times 80 \times 80}$ 执行精确高低频带分离：
$$\mathbf{Z}_{3,\text{coarse}} = \text{AvgPool}_{2\times 2}(\mathbf{Z}_3) \in \mathbb{R}^{B \times C \times 40 \times 40}$$
$$\mathbf{Z}_{3,\text{low}} = \text{ConvTranspose}_{4\times 4,\,s=2,\,p=1}^{\text{dw}}\!\left(\mathbf{Z}_{3,\text{coarse}};\, \mathbf{K}_{\text{bilin}}^{\text{dw}}\right), \qquad \mathbf{K}_{\text{bilin}} = \mathbf{k}_{1d} \otimes \mathbf{k}_{1d}, \quad \mathbf{k}_{1d} = [0.25, 0.75, 0.75, 0.25]$$
由此严格定义无法在低分辨率表示的局部微弱目标与锐利边界带：
$$\mathbf{L}_3 = \mathbf{Z}_3 - \mathbf{Z}_{3,\text{low}}$$
语义混合操作**退后一步在 $40\times 40$ 尺度上完成**，高频残差 $\mathbf{L}_3$ 通过门控可吸收支路无平滑汇合：
$$\mathbf{U}_4 = \text{RepIdentityBlock}_{g=2}(\mathbf{Z}_{3,\text{coarse}} + \mathbf{Y}_4), \qquad \mathbf{F}_3 = \text{Conv}_{1\times 1}\!\Big(\text{PolyUp}(\mathbf{U}_4) + \big(1 + \tanh(\gamma)\big)\,\text{Conv}_{1\times 1}^{(g=2)}(\mathbf{L}_3)\Big)$$
其中可学习标量 $\gamma$ 初始为 $0$（初始细节增益 $1 + \tanh(0) = 1.0$），严格有界于 $(0, 2)$。由于 $\gamma$ 是与输入无关的静态全局标量，且 $\text{detail\_proj}$ 未设激活函数，在调用 `switch_to_deploy()` 时，$(1 + \tanh(\gamma))$ 直接乘入 `detail_proj.conv` 折叠后的权重与偏置中，推理期**零额外乘法开销**。

### 10.4.2 多相子像素转置卷积的训练-部署严格等价证明

`PolyphaseTransposeUpsample` 旨在让网络以常规转置卷积自动校准上采样相位误差，避免 `Nearest` 的网格锯齿：
- **训练期**由“精确双线性固定支路”与“零初始化可学习多相残差支路”并联构成：
  $$\mathbf{Y}_{\text{train}} = \text{ConvTranspose}_{4\times 4,\,g=G}(\mathbf{X};\, \mathbf{W}_{\text{bilin}}) + \text{BN}\!\left(\text{ConvTranspose}_{4\times 4,\,g=G}(\mathbf{X};\, \mathbf{W}_{\text{res}})\right)$$
  由于 `res_bn.weight` 与 `res_bn.bias` 在构造时初始化为 `0`，模型第 0 步严格等价于无锯齿双线性上采样，不破坏预训练阶段特征尺度分布。
- **部署期等价折叠**：对 PyTorch 分组 `ConvTranspose2d`，权重张量形状为 $[C_{\text{in}},\, C_{\text{out}}/G,\, 4,\, 4]$，其中第 $(c_{\text{in}}, c_{\text{out,local}})$ 个切片映射到的真实输出通道索引为 $c_{\text{out}} = \lfloor c_{\text{in}} / c_g \rfloor \cdot c_g + c_{\text{out,local}}$（$c_g = C/G$）。令 $\sigma_{c_{\text{out}}} = \sqrt{\text{var}_{c_{\text{out}}} + \epsilon}$，则等价折叠核与偏置为：
  $$\mathbf{W}_{\text{eq}}[c_{\text{in}}, c_{\text{out,local}}] = \mathbf{W}_{\text{bilin}}[c_{\text{in}}, c_{\text{out,local}}] + \mathbf{W}_{\text{res}}[c_{\text{in}}, c_{\text{out,local}}] \cdot \frac{\gamma_{c_{\text{out}}}}{\sigma_{c_{\text{out}}}}$$
  $$b_{\text{eq}}[c_{\text{out}}] = \beta_{c_{\text{out}}} - \mu_{c_{\text{out}}} \cdot \frac{\gamma_{c_{\text{out}}}}{\sigma_{c_{\text{out}}}}$$
  合并后整体简化为**单一 `nn.ConvTranspose2d(c, c, 4, 2, 1, groups=G, bias=True)`**。

### 10.4.3 重参数化边界与静态验证结果（9.4 节）

- **全静态算子折叠**：除 `CachedFlashAIFI`（标准固定权重 Transformer 编码层）外，`NeckH` 的跨尺度混合与上下采样通道（`PolyphaseTransposeUpsample`、`RepIdentityBlock`、`RepAntiAliasDown`、`1+tanh(gamma)` + `detail_proj`、`ConvBNAct`）**100% 为纯线性静态重参数化，不含任何动态采样网格或输入依赖路由核**。
- **CPU `FP64` 无误差实测**（见 [verify_out.txt](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_out.txt)）：
  - `R18_NeckH_PALPPyramid`：`Rel64 = 2.47e-15`，`Rel32 = 1.32e-06`，部署后可训练参数 `Gr = 0`；
  - `Imp1_HR_NeckH_PALPPyramid`：`Rel64 = 2.79e-15`，`Rel32 = 1.52e-06`，`Gr = 0`。

---

## 10.5 复杂度分析（理论推导与 CPU 实测）

| 模型配置 | Neck 参数 (M) | 全网部署参数 (M) | Neck 模块数 (全网) | Neck GFLOPs | 全网 GFLOPs | Neck 读写量 `RW_B1` (MB) | 单算子峰值激活 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_R18` (Native CCFM) | `4.76` | `19.87` | `102 (295)` | `16.27` | `58.01` | `690.82` | `25.00` |
| `Exp27_HRNetStarFast_Native` | `3.74` | `10.52` | `94 (619)` | `12.59` | `54.89` | `633.37` | `25.00` |
| `Imp1_HR_SlimNative` (容量对照) | `1.09` | `7.86` | `103 (625)` | `3.82` | `46.12` | `581.71` | `12.50` |
| **`R18_NeckH_PALPPyramid`** | **`0.89`** | **`16.00`** | **`57 (260)`** | **`2.27`** | **`44.01`** | **`87.50`** | **`12.50`** |
| **`Imp1_HR_NeckH_PALPPyramid`** | **`0.81`** | **`7.58`** | **`57 (592)`** | **`2.01`** | **`44.32`** | **`83.57`** | **`12.50`** |

> 注：在 `nc=80` 下，`Imp1_HR_NeckH_PALPPyramid` 为 `7.68M` 部署参数、`44.67 GFLOPs`。相比 `Exp27`，`NeckH` 将 Neck 计算量削减 **`84.0%`**（`12.59 -> 2.01 GFLOPs`）、Neck 模块数降至全系列最低的 **`57` 个**（比 `Exp27` 少 `39.4%`，比 `Neck E` 的 `154` 个减少 `63.0%`），Neck 显存流量 `RW_B1` 大幅下降 **`86.8%`**（`633.37 -> 83.57 MB`）。

---

## 10.6 实现方案

### 10.6.1 核心模块 PyTorch 实现代码（来自 [verify_necks_fj.py](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_necks_fj.py#L458-L611)）

> 共用组件 `_fuse_conv_bn_to_conv`、`ConvBNAct`、`CachedFlashAIFI`、`RepAntiAliasDown` 与 `RepIdentityBlock` 见 [03_neck_f_design.md](file:///E:/code/RT-DETR/RTDETR-main/research/neck_redesign_v2/03_neck_f_design.md)。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class PolyphaseTransposeUpsample(nn.Module):
    """
    Deploy-fusible sub-pixel polyphase upsampler without grid_sample:
      Train : Fixed exact 4x4 bilinear transposed kernel + zero-init ConvTranspose2d(4, s=2, p=1, g=G) + BN
      Deploy: Single nn.ConvTranspose2d(c, c, 4, 2, 1, groups=G, bias=True) with FP64 diff < 1e-13!
    """

    def __init__(self, c: int, groups: int = 4):
        super().__init__()
        self.c = int(c)
        g = int(groups)
        self.groups = g if (self.c % g == 0) else 1
        c_g = self.c // self.groups

        k1d = torch.tensor([0.25, 0.75, 0.75, 0.25], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d)  # [4, 4]
        w_init = torch.zeros(self.c, c_g, 4, 4, dtype=torch.float32)
        for ch_idx in range(self.c):
            w_init[ch_idx, ch_idx % c_g] = k2d
        self.register_buffer("bilin_kernel", w_init)

        self.res_deconv = nn.ConvTranspose2d(
            self.c, self.c, kernel_size=4, stride=2, padding=1, groups=self.groups, bias=False
        )
        self.res_bn = nn.BatchNorm2d(self.c)
        nn.init.constant_(self.res_bn.weight, 0.0)
        nn.init.constant_(self.res_bn.bias, 0.0)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            std = torch.sqrt(self.res_bn.running_var + self.res_bn.eps)
            scale = self.res_bn.weight / std
            c_g = self.c // self.groups
            w_scaled = self.res_deconv.weight.clone()
            for c_in in range(self.c):
                grp = c_in // c_g
                for c_out_local in range(c_g):
                    c_out = grp * c_g + c_out_local
                    w_scaled[c_in, c_out_local] *= scale[c_out]
            b_eq = self.res_bn.bias - self.res_bn.running_mean * scale
            w_eq = self.bilin_kernel.to(dtype=w_scaled.dtype) + w_scaled

            fused = nn.ConvTranspose2d(
                self.c, self.c, kernel_size=4, stride=2, padding=1, groups=self.groups, bias=True
            ).to(device=w_eq.device, dtype=w_eq.dtype)
            fused.weight.copy_(w_eq)
            fused.bias.copy_(b_eq)
            self.res_deconv = fused.requires_grad_(False)
            for attr in ("res_bn", "bilin_kernel"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.res_deconv(x)
        base = F.conv_transpose2d(
            x, self.bilin_kernel.to(dtype=x.dtype), stride=2, padding=1, groups=self.groups
        )
        res = self.res_bn(self.res_deconv(x))
        return base + res


class LaplacianDetailPreservingP3(nn.Module):
    """
    Exact Burt-Adelson decomposition at P3 (80x80):
      Z3_coarse = AvgPool2x2(Z3) [40x40]
      Z3_low    = DWConvTranspose4x4_bilin(Z3_coarse) [80x80]
      L3        = Z3 - Z3_low [80x80] (intrinsic stride-8 high-freq detail, NEVER 3x3 smoothed!)
      U4        = RepIdentityBlock(40x40)(Z3_coarse + Y4)
      F3_sem    = PolyphaseTransposeUpsample(80x80)(U4)
      F3        = Out1x1(F3_sem + (1 + tanh(gamma)) * DetailProj1x1(L3))
    """

    def __init__(self, c_list: List[int], c_out: int = 256, groups: int = 4):
        super().__init__()
        assert len(c_list) == 2
        c = c_list[0]
        assert c_list[1] == c
        k1d = torch.tensor([0.25, 0.75, 0.75, 0.25], dtype=torch.float32)
        k2d = torch.outer(k1d, k1d).view(1, 1, 4, 4).repeat(c, 1, 1, 1)
        self.register_buffer("dw_bilin", k2d)
        self.c = c
        self.coarse_mix = RepIdentityBlock(c, groups=2, act=True)
        self.poly_up = PolyphaseTransposeUpsample(c, groups=groups)
        self.detail_proj = ConvBNAct(c, c, k=1, g=2, act=False)
        self.gamma = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.out_proj = ConvBNAct(c, c_out, k=1, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.coarse_mix.switch_to_deploy()
        self.poly_up.switch_to_deploy()
        with torch.no_grad():
            scale = (1.0 + torch.tanh(self.gamma.float())).to(dtype=self.detail_proj.conv.weight.dtype)
            if hasattr(self.detail_proj, "bn") and isinstance(self.detail_proj.bn, nn.BatchNorm2d):
                self.detail_proj.conv = _fuse_conv_bn_to_conv(self.detail_proj.conv, self.detail_proj.bn)
                delattr(self.detail_proj, "bn")
            self.detail_proj.conv.weight.mul_(scale)
            if self.detail_proj.conv.bias is not None:
                self.detail_proj.conv.bias.mul_(scale)
            self.detail_proj.conv.requires_grad_(False)
            self.detail_proj.fused = True
        self.out_proj.switch_to_deploy()
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        z3, y4 = inputs[0], inputs[1]
        z3_coarse = F.avg_pool2d(z3, kernel_size=2, stride=2)
        z3_low = F.conv_transpose2d(
            z3_coarse, self.dw_bilin.to(dtype=z3.dtype), stride=2, padding=1, groups=self.c
        )
        l3 = z3 - z3_low
        u4 = self.coarse_mix(z3_coarse + y4)
        f3_sem = self.poly_up(u4)
        if getattr(self, "fused", False):
            f3_det = self.detail_proj(l3)
        else:
            scale = (1.0 + torch.tanh(self.gamma.float())).to(dtype=z3.dtype)
            f3_det = scale * self.detail_proj(l3)
        return self.out_proj(f3_sem + f3_det)


class CoarseBandFuse(nn.Module):
    """Aligns X_src to X_target via PolyphaseTransposeUpsample (if up) or adds directly, then RepIdentityBlock."""

    def __init__(self, c_list: List[int], c_out: int = 128, up_src: bool = True, up_groups: int = 4, rep_groups: int = 2):
        super().__init__()
        assert len(c_list) == 2 and c_list[0] == c_out and c_list[1] == c_out
        self.up = PolyphaseTransposeUpsample(c_out, groups=up_groups) if up_src else nn.Identity()
        self.refine = RepIdentityBlock(c_out, groups=rep_groups, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        if hasattr(self.up, "switch_to_deploy"):
            self.up.switch_to_deploy()
        self.refine.switch_to_deploy()
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        return self.refine(inputs[0] + self.up(inputs[1]))
```

### 10.6.2 `parse_model` 注册扩展

```python
elif m is PolyphaseTransposeUpsample:
    c2 = ch[f]
    args = [ch[f], *args]
elif m in (LaplacianDetailPreservingP3, CoarseBandFuse):
    c1_list = [ch[x] for x in f]
    c2 = args[0]
    args = [c1_list, c2, *args[1:]]
```

### 10.6.3 双主干完整 YAML 草案

#### 方案 A：`RT-DETR-R18 + NeckH_PALPPyramid`
```yaml
nc: 80
scales:
  l: [1.00, 1.00, 1024]

backbone:
  - [-1, 1, ConvNormLayer, [32, 3, 2, None, False, 'relu']]  # 0
  - [-1, 1, ConvNormLayer, [32, 3, 1, None, False, 'relu']]  # 1
  - [-1, 1, ConvNormLayer, [64, 3, 1, None, False, 'relu']]  # 2
  - [-1, 1, nn.MaxPool2d, [3, 2, 1]]                         # 3
  - [-1, 1, Blocks, [64, BasicBlock, 2, 2, 'relu']]          # 4-P2/4
  - [-1, 1, Blocks, [128, BasicBlock, 2, 3, 'relu']]         # 5-P3/8
  - [-1, 1, Blocks, [256, BasicBlock, 2, 4, 'relu']]         # 6-P4/16
  - [-1, 1, Blocks, [512, BasicBlock, 2, 5, 'relu']]         # 7-P5/32

head:
  - [5, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                        # 8  Z3
  - [6, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                        # 9  Z4
  - [7, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                        # 10 P5_proj
  - [10, 1, CachedFlashAIFI, [384, 4]]                                    # 11 Z5
  - [[9, 11], 1, CoarseBandFuse, [128, True, 4, 4]]                       # 12 Y4
  - [[8, 12], 1, LaplacianDetailPreservingP3, [256, 4]]                   # 13 F3 (256ch)
  - [8, 1, RepAntiAliasDown, [128, 2, True]]                              # 14 D3->4
  - [[12, 14], 1, CoarseBandFuse, [128, False, 4, 4]]                     # 15 F4_lat
  - [15, 1, RepAntiAliasDown, [128, 2, True]]                             # 16 D4->5
  - [[11, 16], 1, CoarseBandFuse, [128, False, 4, 2]]                     # 17 F5_lat
  - [15, 1, ConvBNAct, [256, 1, 1, None, 1, True]]                        # 18 F4
  - [17, 1, ConvBNAct, [256, 1, 1, None, 1, True]]                        # 19 F5
  - [[13, 18, 19], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]]             # 20
```

#### 方案 B：`HRNetStarFast + NeckH_PALPPyramid`
```yaml
nc: 80
scales:
  l: [1.00, 1.00, 1024]

backbone:
  - [-1, 1, HRNetStarFast, [True]]                                        # 0
  - [0, 1, HRNetFeature, [0]]                                             # 1-P3/8
  - [0, 1, HRNetFeature, [1]]                                             # 2-P4/16
  - [0, 1, HRNetFeature, [2]]                                             # 3-P5/32

head:
  - [1, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                        # 4  Z3
  - [2, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                        # 5  Z4
  - [3, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                        # 6  P5_proj
  - [6, 1, CachedFlashAIFI, [384, 4]]                                     # 7  Z5
  - [[5, 7], 1, CoarseBandFuse, [128, True, 4, 4]]                        # 8  Y4
  - [[4, 8], 1, LaplacianDetailPreservingP3, [256, 4]]                    # 9  F3 (256ch)
  - [4, 1, RepAntiAliasDown, [128, 2, True]]                              # 10 D3->4
  - [[8, 10], 1, CoarseBandFuse, [128, False, 4, 4]]                      # 11 F4_lat
  - [11, 1, RepAntiAliasDown, [128, 2, True]]                             # 12 D4->5
  - [[7, 12], 1, CoarseBandFuse, [128, False, 4, 2]]                      # 13 F5_lat
  - [11, 1, ConvBNAct, [256, 1, 1, None, 1, True]]                        # 14 F4
  - [13, 1, ConvBNAct, [256, 1, 1, None, 1, True]]                        # 15 F5
  - [[9, 14, 15], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]]              # 16
```

---

## 10.7 预期性能与风险（研究假设 / 待验证目标）

| 评价维度 | 评估等级 / 实测数值 | 说明 |
|---|---|---|
| 参数量 & GFLOPs | **极高**（`7.58M` / `44.32 GFLOPs`） | Neck 计算量下降 `84.0%`，Neck 模块数仅 **`57` 个**（全方案最少） |
| 亚像素边界定位与 `AP75` | 待验证（研究假设：最强候选之一） | `80×80` 高频拉普拉斯细节带完全绕过 `3×3` 低通平滑，且多相转置核可消除 `Nearest` 相位偏移 |
| GPU 真实推理速度 | **极高（理论最优/次优）** | 无任何 `grid_sample` 或动态点积路由，部署态全由标准 `Conv / ConvTranspose2d` 与缓存 SDPA 组成，`RW_B1` 仅 `83.57 MB` |
| 理论创新性 | **极高（9/10）** | Burt-Adelson 频带解耦 + 无 `grid_sample` 可重参数多相子像素上采样 |

**潜在失败风险**：
1. 在 `Det-Fly` 等具有极强高频背景干扰的空对空画面中，如果 `L3` 直通分支权重过大（$1+\tanh(\gamma) \to 2$），可能把树梢/云边缘高频噪声一同送入 `F3`；需通过受控消融验证 $1+\tanh(\gamma)$ 退火规律及在必要时于 `F3` 接入 `NeckI` 式底噪门控的收益。
2. `PolyphaseTransposeUpsample` 与 `dw_bilin` 均采用 `kernel_size=4, stride=2, padding=1` 转置卷积，在 TensorRT 旧版导出时如使用过小的分组 `groups` 需实测 FP16 引擎编译性能；本方案采用 `groups=4`（每组 `32` 通道，契合 Tensor Core Warp 宽度）。

---

## 10.8 论文创新性分析

1. **最接近的已有论文**：`FreqFusion` (Chen et al., *IEEE TPAMI* 2024) 的频域滤波融合与 `SFA-DETR` (2025) 的频空感知特征金字塔。
2. **是否仅为模块重组**：**否**。`FreqFusion` 与 `DySample` 依赖动态输入自适应核或 `grid_sample` 插值，无法在推理期折叠为静态低延迟算子；而 `NeckH` 首次在 RT-DETR 中将 **Burt-Adelson 拉普拉斯保真直通** 与 **零 `grid_sample` 可折叠 `4×4` 多相转置卷积** 统一到一个 57-模块轻量结构内。
3. **真正新增的机制**：语义混合从 `80×80` 退居 `40×40` 粗带完成、高频带 `L3` 永不经过空间平滑卷积，以及利用 `ConvTranspose2d(4, s=2, p=1)` 群体通道映射律实现双线性初态零扰动 + 亚像素多相重参数化坍缩。
4. **为何适合微小无人机与 `HRNetStarFast`**：恰好切中 `HRNetStarFast` 最宝贵的 stride-8 高频微弱信号在原生 `RepC3` 中被 `3×3` 模糊与 `Nearest` 错位的核心痛点，直击 `AP75` 与 `AP50:95`。
5. **审稿人可能质疑与所需实验**：审稿人可能质疑“多相转置卷积是否会带来棋盘伪影？”以及“Burt-Adelson 拆带相比普通残差跳跃连接的净收益何在？”。**关键消融证明**：对比 `Nearest` 替换 `PolyphaseTransposeUpsample`、`移除 L3 细节直通`、对比 `Conv3x3` 替代 `detail_proj(1×1)`，并可按标准流程评估 **640 输入尺度 $s<8\text{ px}$ 极小无人机组的 `AP75`**。
6. **是否适合作为独立论文创新点**：**极其适合作为核心方法（首选候选 #1）**。
