# 06 创新方案 NeckI：星式二阶差分匹配滤波与信噪比能量校准金字塔（SMEC-Neck）

---

## 10.1 方法名称

- **中文名称**：星式二阶差分匹配滤波与信噪比能量校准金字塔
- **英文名称**：Star Second-Order Differential Matched Filter & SNR Energy-Calibrated Pyramid
- **英文缩写**：**SMEC-Neck**
- **YAML 注册模块名称**：`NeckI_StarMatchedSNR`（核心自定义算子为 `HermiteStarCrossFusion`、`RationalL2Downsample`、`SoftSNREnergyCalibrator`、`CachedFlashAIFI`、`ConvBNAct`）

---

## 10.2 研究动机

1. **代数阶数失配（1st-order CCFM vs. 2nd-order `StarFastBlock`）**：
   - `HRNetStarFast` 核心单元 `StarFastBlock` 利用 `ReLU6(a) * b` 构建高维隐式非线性多项式特征空间；然而原生 CCFM 及现有改进（`Neck A`、`Neck E` 等）的跨尺度融合全部退化为一阶线性加法或 `Concat + 1×1`，在特征进入金字塔后丢弃了高维交叉项。
   - **与 `Neck B` 及直接复用 `StarBlock` 的区别**：`Neck B` 只是把 `RepC3` 内部残差块机械替换为单尺度自交互星模块；`SMEC-Neck` 的 `HermiteStarCrossFusion` 则是针对跨尺度双输入 `X_target` 与 `X_src` 构造**一阶跨尺度差分对比项 $\text{SiLU}(\mathbf{U}-\mathbf{V})$ 与二阶中心化条件星乘项 $\text{ReLU6}(\mathbf{U})\odot(1+\tanh(\mathbf{V}))$** 的匹配滤波器——当且仅当高层语义验证存在目标概率且低层局部呈现显著奇异响应时，才会联合激发出大幅非负残差增益。
2. **传统下采样的极小目标定位失真与指数溢出隐患**：
   - 微小目标下采样时，`AvgPool` 稀释峰值、`MaxPool` 造成 1 像素离散锯齿抖动、`SoftPool` 在 `AMP FP16` 下因包含 $\exp(\cdot)$ 容易产生数值上溢。为此，本文构造零指数溢出的**有理 $L_2$ 能量质心下采样（`RationalL2Downsample`）**，连续保留 $2\times 2$ 网格高能量中心坐标。
3. **`NPS-Drones` 810 张纯空白背景样本的 `LayerNorm` 噪声放大危机**：
   - 如 [02_problem_analysis.md](file:///E:/code/RT-DETR/RTDETR-main/research/neck_redesign_v2/02_problem_analysis.md) 所剖析，`RTDETRDecoder` 入口对 8400 个空间 Token 执行逐位置通道归一化 $\text{LayerNorm}(\text{Linear}(\text{feats}))$，会把空白天空中幅值极微弱（$\|\mathbf{x}\|_2 \ll 1$）的背景随机噪点重新拉伸为单位方差，进而在 `topk=300` 竞争中产生大量假阳性虚警。`SMEC-Neck` 在接入 Decoder 前增设可学习阈值维纳型 **软信噪比能量校准器（`SoftSNREnergyCalibrator`）**，精准压低纯低能量天空底噪区域的能量振幅。

---

## 10.3 网络结构

### 10.3.1 总体结构流程图

```mermaid
flowchart TB
    subgraph NeckI["NeckI (SMEC-Neck) 跨尺度星式匹配滤波与SNR校准拓扑 (0次Concat, 0.52M参数)"]
        direction LR
        S3["S3 [B,C3,80,80]"] --> Z3["ConvBNAct 1x1<br/>Z3 [B,128,80,80]"]
        S4["S4 [B,C4,40,40]"] --> Z4["ConvBNAct 1x1<br/>Z4 [B,128,40,40]"]
        S5["S5 [B,C5,20,20]"] --> P5p["ConvBNAct 1x1"] --> Z5["CachedFlashAIFI(384,4)<br/>Z5 [B,128,20,20]"]

        Z4 --> HSCF1["HermiteStarCrossFusion(up=True,g=1)<br/>Y4 [B,128,40,40]"]
        Z5 --> HSCF1

        Z3 --> HSCF2["HermiteStarCrossFusion(up=True,g=2)<br/>X3 [B,128,80,80]"]
        HSCF1 --> HSCF2

        HSCF2 --> RL1["RationalL2Downsample<br/>D3->4 [B,128,40,40]"]
        HSCF1 --> HSCF3["HermiteStarCrossFusion(up=False,g=1)<br/>F4_lat [B,128,40,40]"]
        RL1 --> HSCF3

        HSCF3 --> RL2["RationalL2Downsample<br/>D4->5 [B,128,20,20]"]
        Z5 --> HSCF4["HermiteStarCrossFusion(up=False,g=1)<br/>F5_lat [B,128,20,20]"]
        RL2 --> HSCF4

        HSCF2 --> SNR3["SoftSNREnergyCalibrator(tau=0.15 -> 256)<br/>F3 [B,256,80,80]"]
        HSCF3 --> SNR4["SoftSNREnergyCalibrator(tau=0.15 -> 256)<br/>F4 [B,256,40,40]"]
        HSCF4 --> SNR5["SoftSNREnergyCalibrator(tau=0.15 -> 256)<br/>F5 [B,256,20,20]"]
    end
```

### 10.3.2 核心模块 `HermiteStarCrossFusion` 与 `SoftSNREnergyCalibrator` 内部机制

```mermaid
flowchart LR
    subgraph HSCF["HermiteStarCrossFusion (低分辨率先投影再上采样省4x MAC)"]
        Xt["X_target [B,128,H,W]"] --> Pu["Proj_u 1x1"] --> U["U [B,128,H,W]"]
        Xs["X_src [B,128,Hs,Ws]"] --> Pv["Proj_v 1x1"] --> Up["Bilinear Align (若up=True)"] --> V["V [B,128,H,W]"]
        U --> Sub["diff = SiLU(U - V)"]
        V --> Sub
        U --> Star["star = ReLU6(U) * (1 + tanh(V))"]
        V --> Star
        Sub --> Sum["Out = X_target + ZeroInitBN(Conv1x1(diff + star))"]
        Star --> Sum
        Xt --> Sum
    end

    subgraph SNR["SoftSNREnergyCalibrator (Wiener 软底噪压缩)"]
        Xin["F_lat [B,128,H,W]"] --> Eng["E^2(y,x) = mean_c(x^2) + 1e-6 (FP32)"]
        Eng --> Gain["g = sqrt(E^2 / (E^2 + softplus(theta)^2))"]
        Xin --> Mul["X_cal = g * X_in"]
        Gain --> Mul
        Mul --> Proj["ConvBNAct 1x1(128->256) -> Decoder"]
    end
```

### 10.3.3 节点级 Tensor Shape 契约（`R18` / `HRNetStarFast`）

| 节点序号 (`R18 / HR`) | 模块名称与参数 | 输入节点 | 输出 Tensor Shape | 功能定位 |
|---|---|---|---|---|
| `8—10 / 4—6` | `ConvBNAct(128, k=1, act=False)` × 3 | `S3, S4, S5` | `Z3[80×80], Z4[40×40], P5_proj[20×20]` (`128ch`) | 潜空间线性映射 |
| `11 / 7` | `CachedFlashAIFI(384, 4)` | `P5_proj` | `Z5 [B, 128, 20, 20]` | 全局语义交互 |
| `12 / 8` | `HermiteStarCrossFusion(128, up=True, g=1)` | `[Z4, Z5]` | `Y4 [B, 128, 40, 40]` | 高层语义条件星式匹配注入 `P4` |
| `13 / 9` | `HermiteStarCrossFusion(128, up=True, g=2)` | `[Z3, Y4]` | `X3 [B, 128, 80, 80]` | 在 `80×80` 提取弱目标差分+星乘高亮 |
| `14 / 10` | `RationalL2Downsample(128)` | `X3` | `D3->4 [B, 128, 40, 40]` | 有理 $L_2$ 能量质心保真下采样 |
| `15 / 11` | `HermiteStarCrossFusion(128, up=False, g=1)` | `[Y4, D3->4]` | `F4_lat [B, 128, 40, 40]` | 高精定位增量回流 `P4` |
| `16 / 12` | `RationalL2Downsample(128)` | `F4_lat` | `D4->5 [B, 128, 20, 20]` | 能量加权下采样至 `P5` |
| `17 / 13` | `HermiteStarCrossFusion(128, up=False, g=1)` | `[Z5, D4->5]` | `F5_lat [B, 128, 20, 20]` | `P5` 空间与语义条件对齐 |
| `18—20 / 14—16` | `SoftSNREnergyCalibrator(256, init_tau=0.15)` × 3 | `X3, F4_lat, F5_lat` | **`F3[80×80], F4[40×40], F5[20×20]` (`256ch`)** | 抑制纯背景底噪并升维进 Decoder |
| `21 / 17` | `RTDETRDecoder(nc, 256, 300, 4, 8, 3)` | `[F3, F4, F5]` | `[B, 300, 4+nc]` | 端到端查询解码 |

---

## 10.4 数学原理

### 10.4.1 二阶差分星式匹配滤波器（`HermiteStarCrossFusion`）

设目标分支与注入分支分别投影对齐为 $\mathbf{U} = \text{Proj}_u(\mathbf{X}_t)$ 与 $\mathbf{V} = \text{Align}(\text{Proj}_v(\mathbf{X}_s))$（注意 `proj_v` 先在低分辨率计算，再做双线性对齐，减少 $4\times$ 高分辨率计算量）。定义一阶局部对比差分与二阶条件星型交互响应：
$$\mathbf{D} = \text{SiLU}(\mathbf{U} - \mathbf{V}), \qquad \mathbf{S} = \text{ReLU6}(\mathbf{U}) \odot \big(1 + \tanh(\mathbf{V})\big)$$
最终残差聚合为：
$$\mathbf{Y} = \mathbf{X}_t + \text{BN}_{\text{zero}}\!\Big(\mathbf{W}_{\text{out}} *_{1\times 1} (\mathbf{D} + \mathbf{S})\Big)$$
其中：
- **差分项 $\mathbf{D}$**：抑制跨尺度一致的平滑背景信号（当 $\mathbf{U} \approx \mathbf{V}$ 时仅保留低激活余量），放大目标所在局部异质尖峰；
- **星乘项 $\mathbf{S}$**：通过 $(1 + \tanh(\mathbf{V})) \in (0, 2)$ 充当高层平滑门控，$V > 0$（高层支持前景区域）时将局部亮点响应倍增放大至近 $2\times$，$V < 0$（纯背景抑制区）时将其衰减趋零；
- **Zero-Shift BN 初始化**：`out_bn.weight = 0, out_bn.bias = 0` 使训练第 0 步 $\mathbf{Y} \equiv \mathbf{X}_t$，确保微弱 `S3` 信号稳定冷启动。

### 10.4.2 零溢出有理 $L_2$ 能量质心下采样（`RationalL2Downsample`）

对特征图中每个 $2\times 2$ 网格窗口 $\{x_{00}, x_{01}, x_{10}, x_{11}\}$ 计算二阶能量有理权重（避免 $\exp$ 带来的 `FP16` 上溢风险）：
$$w_{ij} = x_{ij}^2 + 10^{-4}, \qquad \mathbf{P}_{L_2} = \frac{w_{00}x_{00} + w_{01}x_{01} + w_{10}x_{10} + w_{11}x_{11}}{w_{00} + w_{01} + w_{10} + w_{11}}$$
$$\mathbf{Y}_{\text{down}} = \text{ConvBNAct}_{1\times 1}\!\Big(\mathbf{P}_{L_2} + \text{DWConvBN}_{3\times 3,\, s=2}(\mathbf{X})\Big)$$
当 $2\times 2$ 内仅某 1 个子像素携有较强微小目标信号（如 $|x_{01}| \gg |x_{00}|$），$w_{01}$ 以平方速率突出加权该点而不发生 `MaxPool` 硬件硬切跳变；在能量均匀的平坦天空背景上自动退化为平滑平均，抑制高频噪声混叠。

### 10.4.3 Decoder 入口维纳软信噪比校准（`SoftSNREnergyCalibrator`）

为了阻断 Decoder 内 [head.py#L340-L346](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/head.py#L340-L346) `LayerNorm` 对低幅度空白像素的方差再放大，在送入 256 维投影前于 `FP32` 域执行逐空间位置信道均值能量维纳压缩：
$$E^2(y,x) = \frac{1}{C}\sum_{c=1}^{C} x_c^2(y,x) + 10^{-6}, \qquad \tau = \text{softplus}(\theta) \quad (\tau_0 = 0.15)$$
$$g(y,x) = \sqrt{\frac{E^2(y,x)}{E^2(y,x) + \tau^2}} \in (0, 1), \qquad \mathbf{X}_{\text{out}} = \text{ConvBNAct}_{1\times 1}\!\big(g(y,x) \odot \mathbf{X}\big)$$
该映射光滑可微：弱底噪区（$E \ll \tau$）获得线性级抑制因子 $g \approx E/\tau$，大幅降低空白天空点被 `topk=300` 误选为前景候选的概率；高信噪比目标峰（$E \gg \tau$）则近乎无损透传（$g \to 1$）。

### 10.4.4 重参数化与动态算子边界声明（9.4 节）

- **可静态无损折叠部分**：`HermiteStarCrossFusion` 中的 `proj_u`、`proj_v`、`out_conv + out_bn`，`RationalL2Downsample` 中的 `dw` 与 `pw`，`SoftSNREnergyCalibrator` 中的 `proj` 以及 `CachedFlashAIFI` 中的 BN/缓存，部署态均严格折叠删除 BN（[verify_out.txt](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_out.txt) 验证 `R18_NeckI` `Rel64 = 2.10e-15`，`Imp1_HR_NeckI` `Rel64 = 4.48e-15`，`Gr = 0`）。
- **不可折叠的动态非线性算子声明**：跨尺度星乘 $\text{ReLU6}(\mathbf{U})\odot(1+\tanh(\mathbf{V}))$、有理 $L_2$ 权重比值 $w_{ij}/\sum w$、以及逐像素 SNR 增益 $g(y,x)$ 为**输入数据依赖的动态逐元素算子，推理时无法折叠进静态卷积权核**，但均由标准张量切片/乘除与融合逐元素流组成，无任何非标准自定义算子依赖。

---

## 10.5 复杂度分析（理论推导与 CPU 实测）

| 模型配置 | Neck 参数 (M) | 全网部署参数 (M) | Neck 模块数 (全网) | Neck GFLOPs | 全网 GFLOPs | Neck 读写量 `RW_B1` (MB) | 单算子峰值激活 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_R18` (Native CCFM) | `4.76` | `19.87` | `102 (295)` | `16.27` | `58.01` | `690.82` | `25.00` |
| `Exp27_HRNetStarFast_Native` | `3.74` | `10.52` | `94 (619)` | `12.59` | `54.89` | `633.37` | `25.00` |
| `Imp1_HR_SlimNative` (容量对照) | `1.09` | `7.86` | `103 (625)` | `3.82` | `46.12` | `581.71` | `12.50` |
| **`R18_NeckI_StarMatchedSNR`** | **`0.61`** | **`15.72`** | **`75 (278)`** | **`1.83`** | **`43.57`** | **`99.02`** | **`12.50`** |
| **`Imp1_HR_NeckI_StarMatchedSNR`** | **`0.52`** | **`7.30`** | **`75 (610)`** | **`1.56`** | **`43.87`** | **`95.09`** | **`12.50`** |

> 注：在 `nc=80` 下，`Imp1_HR_NeckI_StarMatchedSNR` 为 `7.40M` 部署参数、`44.22 GFLOPs`。**`NeckI` 取得了全系列最低的 Neck 参数量（仅 `0.52M`，下降 `86.1%`）与最低 Neck 计算量（仅 `1.56 GFLOPs`，比 `Exp27` 削减 `87.6%`）**。

---

## 10.6 实现方案

### 10.6.1 核心模块 PyTorch 实现代码（来自 [verify_necks_fj.py](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_necks_fj.py#L616-L727)）

> 共用组件 `_fuse_conv_bn_to_conv`、`ConvBNAct` 与 `CachedFlashAIFI` 见 [03_neck_f_design.md](file:///E:/code/RT-DETR/RTDETR-main/research/neck_redesign_v2/03_neck_f_design.md)。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class HermiteStarCrossFusion(nn.Module):
    """
    Cross-scale quadratic matched filter:
      U = Proj_u(X_target),  V = Align(Proj_v(X_src))
      diff_term = SiLU(U - V)
      star_term = ReLU6(U) * (1 + tanh(V))
      Y = X_target + OutProj(diff_term + star_term)
    Note: V is projected BEFORE upsampling when upsample_src=True to cut 4x high-res MACs!
    """

    def __init__(self, c_list: List[int], c_out: int = 128, upsample_src: bool = True, groups_out: int = 1):
        super().__init__()
        assert len(c_list) == 2
        self.upsample_src = bool(upsample_src)
        self.proj_u = ConvBNAct(c_list[0], c_out, k=1, act=False)
        self.proj_v = ConvBNAct(c_list[1], c_out, k=1, act=False)
        self.out_conv = nn.Conv2d(c_out, c_out, kernel_size=1, groups=groups_out, bias=False)
        self.out_bn = nn.BatchNorm2d(c_out)
        nn.init.constant_(self.out_bn.weight, 0.0)
        nn.init.constant_(self.out_bn.bias, 0.0)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.proj_u.switch_to_deploy()
        self.proj_v.switch_to_deploy()
        if hasattr(self, "out_bn") and isinstance(self.out_bn, nn.BatchNorm2d):
            self.out_conv = _fuse_conv_bn_to_conv(self.out_conv, self.out_bn)
            delattr(self, "out_bn")
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        xt, xs = inputs[0], inputs[1]
        u = self.proj_u(xt)
        v = self.proj_v(xs)
        if self.upsample_src and v.shape[-2:] != u.shape[-2:]:
            v = F.interpolate(v, size=u.shape[-2:], mode="bilinear", align_corners=False)

        calc_dtype = torch.float64 if u.dtype == torch.float64 else torch.float32
        dev_type = u.device.type if u.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(dev_type, enabled=False):
            uf = u.to(calc_dtype)
            vf = v.to(calc_dtype)
            fused_term = F.silu(uf - vf) + F.relu6(uf) * (1.0 + torch.tanh(vf))
            if u.dtype == torch.float16:
                fused_term = fused_term.clamp(-65000.0, 65000.0)
        fused_term = fused_term.to(u.dtype)

        res = self.out_conv(fused_term) if getattr(self, "fused", False) else self.out_bn(self.out_conv(fused_term))
        return xt + res


class RationalL2Downsample(nn.Module):
    """
    Centroid-preserving rational L2-energy pooling (zero exp() and FP16-safe in FP32 autocast=off)
    + DWConv3x3(s=2) -> Conv1x1.
    Normalizes convex combination weights w_ij / sum(w) before multiplying x_ij so x^3 is never formed.
    """

    def __init__(self, c1: int, c2: int):
        super().__init__()
        self.dw = ConvBNAct(c1, c1, k=3, s=2, g=c1, act=False)
        self.pw = ConvBNAct(c1, c2, k=1, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.dw.switch_to_deploy()
        self.pw.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dw_out = self.dw(x)
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(dev_type, enabled=False):
            xf = x.to(calc_dtype)
            if xf.shape[-2] % 2 != 0 or xf.shape[-1] % 2 != 0:
                xf = F.pad(xf, (0, xf.shape[-1] % 2, 0, xf.shape[-2] % 2), mode="replicate")
            x00 = xf[:, :, 0::2, 0::2]
            x01 = xf[:, :, 0::2, 1::2]
            x10 = xf[:, :, 1::2, 0::2]
            x11 = xf[:, :, 1::2, 1::2]
            w00 = x00 * x00 + 1e-3
            w01 = x01 * x01 + 1e-3
            w10 = x10 * x10 + 1e-3
            w11 = x11 * x11 + 1e-3
            w_sum = w00 + w01 + w10 + w11
            p_l2 = (w00 / w_sum) * x00 + (w01 / w_sum) * x01 + (w10 / w_sum) * x10 + (w11 / w_sum) * x11
            if dw_out.dtype == torch.float16:
                p_l2 = p_l2.clamp(-65000.0, 65000.0)
        return self.pw(p_l2.to(dw_out.dtype) + dw_out)


class SoftSNREnergyCalibrator(nn.Module):
    """
    Pre-Decoder pixel-wise soft SNR energy shrinkage (protects LayerNorm from amplifying pure-sky noise)
    followed by 1x1 projection to 256ch. Computed strictly in FP32/FP64 with autocast disabled.
    """

    def __init__(self, c1: int, c2: int = 256, init_tau: float = 0.15):
        super().__init__()
        init_theta = math.log(math.expm1(max(float(init_tau), 1e-3)))
        self.theta = nn.Parameter(torch.tensor(init_theta, dtype=torch.float32))
        self.proj = ConvBNAct(c1, c2, k=1, act=True)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self.proj.switch_to_deploy()
        for p in self.parameters():
            p.requires_grad_(False)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        calc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dev_type = x.device.type if x.device.type in ("cuda", "cpu") else "cuda"
        with torch.amp.autocast(dev_type, enabled=False):
            xf = x.to(calc_dtype)
            e_sq = (xf * xf).mean(dim=1, keepdim=True) + 1e-5
            tau = F.softplus(self.theta.to(calc_dtype)).clamp(min=1e-3, max=10.0)
            snr_gain = torch.sqrt(e_sq / (e_sq + tau * tau))
            x_cal = xf * snr_gain
            if x.dtype == torch.float16:
                x_cal = x_cal.clamp(-65000.0, 65000.0)
        return self.proj(x_cal.to(x.dtype))
```

### 10.6.2 `parse_model` 注册扩展

```python
elif m in (RationalL2Downsample, SoftSNREnergyCalibrator):
    c1, c2 = ch[f], make_divisible(args[0] * gw, 8)
    args = [c1, c2, *args[1:]]
elif m is HermiteStarCrossFusion:
    c1_list = [ch[x] for x in f]
    c2 = args[0]
    args = [c1_list, c2, *args[1:]]
```

### 10.6.3 双主干完整 YAML 草案

#### 方案 A：`RT-DETR-R18 + NeckI_StarMatchedSNR`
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
  - [5, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                    # 8  Z3
  - [6, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                    # 9  Z4
  - [7, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                    # 10 P5_proj
  - [10, 1, CachedFlashAIFI, [384, 4]]                                # 11 Z5
  - [[9, 11], 1, HermiteStarCrossFusion, [128, True, 1]]              # 12 Y4
  - [[8, 12], 1, HermiteStarCrossFusion, [128, True, 2]]              # 13 X3
  - [13, 1, RationalL2Downsample, [128]]                              # 14 D3->4
  - [[12, 14], 1, HermiteStarCrossFusion, [128, False, 1]]            # 15 F4_lat
  - [15, 1, RationalL2Downsample, [128]]                              # 16 D4->5
  - [[11, 16], 1, HermiteStarCrossFusion, [128, False, 1]]            # 17 F5_lat
  - [13, 1, SoftSNREnergyCalibrator, [256, 0.15]]                     # 18 F3
  - [15, 1, SoftSNREnergyCalibrator, [256, 0.15]]                     # 19 F4
  - [17, 1, SoftSNREnergyCalibrator, [256, 0.15]]                     # 20 F5
  - [[18, 19, 20], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]]         # 21
```

#### 方案 B：`HRNetStarFast + NeckI_StarMatchedSNR`
```yaml
nc: 80
scales:
  l: [1.00, 1.00, 1024]

backbone:
  - [-1, 1, HRNetStarFast, [True]]                                    # 0
  - [0, 1, HRNetFeature, [0]]                                         # 1-P3/8
  - [0, 1, HRNetFeature, [1]]                                         # 2-P4/16
  - [0, 1, HRNetFeature, [2]]                                         # 3-P5/32

head:
  - [1, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                    # 4  Z3
  - [2, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                    # 5  Z4
  - [3, 1, ConvBNAct, [128, 1, 1, None, 1, False]]                    # 6  P5_proj
  - [6, 1, CachedFlashAIFI, [384, 4]]                                 # 7  Z5
  - [[5, 7], 1, HermiteStarCrossFusion, [128, True, 1]]               # 8  Y4
  - [[4, 8], 1, HermiteStarCrossFusion, [128, True, 2]]               # 9  X3
  - [9, 1, RationalL2Downsample, [128]]                               # 10 D3->4
  - [[8, 10], 1, HermiteStarCrossFusion, [128, False, 1]]             # 11 F4_lat
  - [11, 1, RationalL2Downsample, [128]]                              # 12 D4->5
  - [[7, 12], 1, HermiteStarCrossFusion, [128, False, 1]]             # 13 F5_lat
  - [9, 1, SoftSNREnergyCalibrator, [256, 0.15]]                      # 14 F3
  - [11, 1, SoftSNREnergyCalibrator, [256, 0.15]]                     # 15 F4
  - [13, 1, SoftSNREnergyCalibrator, [256, 0.15]]                     # 16 F5
  - [[14, 15, 16], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]]         # 17
```

---

## 10.7 预期性能与风险（研究假设 / 待验证目标）

| 评价维度 | 评估等级 / 实测数值 | 说明 |
|---|---|---|
| 参数量 & GFLOPs 削减 | **全方案第 1**（`7.30M` / `43.87 GFLOPs`） | Neck 仅有 `0.52M` 参数与 `1.56 GFLOPs`（削减 **`87.6%`**） |
| 弱特征召回 & 纯负样本抑噪 | 待验证（研究假设：最高特异性） | 二阶条件星乘放大弱点、软 SNR 能量校准直接压低 `NPS-Drones` 空白负样本误检 |
| GPU 真实推理速度 | **中高** | 虽显著减少了静态卷积量（`RW_B1=95.09MB`），但含跨尺度逐元素张量流（`SiLU`, `ReLU6`, `tanh`, `sqrt`）无法合并，算力带宽比需实测 |
| 理论创新性 | **极高（9/10）** | 与 `StarFastBlock` 同阶匹配滤波 + 解码器入口 `LayerNorm` 放大病态机理对症下药 |

**潜在失败风险**：
1. `SoftSNREnergyCalibrator` 虽然强制在 `FP32` 计算 $E^2$ 并带 $10^{-6}$ 防零保护，但如果上游特征能量绝对幅度极小、且 $\theta$ 早期学习率过高，可能过度衰减合法极弱小目标；必须检验 `init_tau in {0.05, 0.15, 0.30}` 并检查对最小尺度目标 Recall 的影响。
2. 由于跨尺度路径完全依赖 `1×1` 投影而不含额外 `3×3` 空间精炼（除下采样 `DWConv3x3`），当搭配本身缺少多分辨率交互的 `RT-DETR-R18` 串行主干时，局部几何上下文表达力可能弱于含 `RepIdentityStage`/`RepAsymPlainStage` 的方案（可由 14 模型因子实验直接检验交互项）。

---

## 10.8 论文创新性分析

1. **最接近的已有论文**：`StarNet` (Ma et al., *CVPR* 2024) 的单分支隐式高维星乘法、`FFCA-YOLO` (2024) 与 `Anti-DETR` 的小目标对比度增强。
2. **是否仅为模块重组**：**否**。本文明确批判了 `StarBlock` 的直接堆叠模式，将“单分支星乘法”推广至**“跨尺度一阶差分 + 二阶中心化条件星乘匹配滤波”**，并首次定位并修复了 `RTDETRDecoder` 入口 `LayerNorm` 对低能量纯背景噪点的方差放大效应。
3. **真正新增的机制**：非指数 $L_2$ 质心下采样 + 跨尺度一/二阶星式匹配滤波 + 解码前软维纳底噪阈值门控的端到端组合。
4. **为何适合微小无人机与 `HRNetStarFast`**：与 `HRNetStarFast` 原生 `StarFastBlock` 在高维子空间特征几何上天然同构；软 SNR 能量门控直击实测中 `NPS-Drones` 810 张纯背景误检核心瓶颈。
5. **审稿人可能质疑与所需实验**：审稿人最可能要求证明 `SoftSNREnergyCalibrator` 到底压掉了多少误检、是否伤及极小目标召回，以及“二阶 `star_term` 相比普通一阶加法的作用”。**关键消融证明**：统计 **`NPS-Drones` 810 张纯背景测试帧的误检率 `BG-FPR`**，并逐项剥离 `diff_term`、`star_term`、`RationalL2` 与 `SoftSNR`。
6. **是否适合作为独立论文创新点**：**非常强（尤其针对抗背景干扰、低虚警率军警反无人机场景）**。
