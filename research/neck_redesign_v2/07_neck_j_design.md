# 07 创新方案 NeckJ：硬件优先零拼接权重吸收重参数化金字塔（HF-RepNeck）

---

## 10.1 方法名称

- **中文名称**：硬件优先零拼接权重吸收重参数化金字塔
- **英文名称**：Hardware-First Zero-Concat Scale-Absorbed Reparameterized Neck
- **英文缩写**：**HF-RepNeck**
- **YAML 注册模块名称**：`NeckJ_HFRepNeck`（核心自定义算子为 `PartialSingleHeadAIFI`、`AbsorbedScaleAdd`、`RepAsymPlainStage`、`RepAntiAliasDown`、`ConvBNAct`）

---

## 10.2 研究动机

1. **解决“参数减半但 RTX 4090 真实推理反跌 37%”的硬件悖论**：
   - 如 [02_problem_analysis.md](file:///E:/code/RT-DETR/RTDETR-main/research/neck_redesign_v2/02_problem_analysis.md) 第三章诊断所示，`Exp27` 部署参数从 `R18` 的 `19.87M` 砍到 `10.52M`，但 RTX 4090 `FP16 B16` 帧率暴跌至 `320.5 FPS`（`-36.9%`），`FP32 B1` 暴跌至 `26.8 FPS`（`-36.6%`）。根本瓶颈是：**算子碎片化导致的 Kernel Launch-Bound（总模块 `619` 个，Neck `94` 个、`Neck E` 达 `154` 个）、高分辨率 `Concat(512)` 显存读写风暴（`633.37 MB` / `25.00 MB` 单算子峰值）及 `AIFI` 隐式 H2D 同步停顿**。
2. **与 `BiFPN`、`Slim Neck V2` 与 `RepViT` 的本质区别**：
   - 传统 `BiFPN` 采用运行时动态归一化权重 $w_i / (\sum w_j + \epsilon)$，推理期无法消除额外标量乘加 Kernel；而常见 `Concat(512)` 需在显存中拷贝并倍增输入通道数。
   - **线性交换吸收律（`AbsorbedScaleAdd`）**：当使用 `Nearest` 上采样且尺度融合权重采用静态逐通道参数 $\boldsymbol{\gamma}_a, \boldsymbol{\gamma}_b$ 时，**高阶尺度上的 `Conv1x1` 投影、BN 与 $\boldsymbol{\gamma}_b$ 均与 `Nearest` 上采样严格线性可交换！** 因此既可在训练期先对低分辨率 `20×20` / `40×40` 特征施加投影（省去 $4\times$ 高分辨率 MACs），又能在 `switch_to_deploy()` 时把两侧 **$\boldsymbol{\gamma}_a, \boldsymbol{\gamma}_b$ 与 `BN` 100% 静态吸收进两枚无 BN `Conv1x1` 权核中**，彻底消除 `Concat` 与权重计算 Kernel。
3. **五分支非对称重参数化单卷积坍缩（`RepAsymPlainStage`）与轻量单头 `AIFI`**：
   - 微小无人机在空中常呈现水平机翼/机架与竖直起落架/云台等**强各向异性条状微特征**。训练期于 `RepAsymPlainStage` 并行部署 **`3×3 + 1×3 + 3×1 + 1×1 + Identity_BN`** 五条梯度支路（比原生无 `bn` 的 `RepConv` 多出十字方向条带卷积与恒等 BN 保护），部署时 **无损零误差折叠为单个 `nn.Conv2d(128, 128, 3, 1, 1, groups=G, bias=True)` + `SiLU`**，向 Tensor Core 提交大密度单卷积内核！
   - 同步以 **`PartialSingleHeadAIFI`** 取代 `AIFI`：仅对 `50%` 通道（`64ch`）做单头设备缓存 Flash SDPA，另一半 `64ch` 空间恒等旁路无损保留纹理秩序。

---

## 10.3 网络结构

### 10.3.1 总体结构流程图（训练态五分支扩展 vs. 部署态极简单卷积）

```mermaid
flowchart TB
    subgraph NeckJ["NeckJ (HF-RepNeck) 零拼接权重吸收与单卷积坍缩架构 (66个Neck模块)"]
        direction LR
        S3["S3 [B,C3,80,80]"] --> Z3["ConvBNAct 1x1(no act)<br/>Z3 [B,128,80,80]"]
        S4["S4 [B,C4,40,40]"] --> Z4["ConvBNAct 1x1(no act)<br/>Z4 [B,128,40,40]"]
        S5["S5 [B,C5,20,20]"] --> P5p["ConvBNAct 1x1"] --> PAIFI["PartialSingleHeadAIFI<br/>(64ch SDPA + 64ch直通)<br/>Z5 [B,128,20,20]"]

        Z4 --> ASA1["AbsorbedScaleAdd(up=True)<br/>M4 [B,128,40,40]"]
        PAIFI --> ASA1
        ASA1 --> R1["RepAsymPlainStage(g=4)<br/>Y4 [B,128,40,40]"]

        Z3 --> ASA2["AbsorbedScaleAdd(up=True)<br/>M3 [B,128,80,80]"]
        R1 --> ASA2
        ASA2 --> R2["RepAsymPlainStage(g=8)<br/>X3 [B,128,80,80]"]

        R2 --> D34["RepAntiAliasDown(g=4)<br/>D3->4 [B,128,40,40]"]
        R1 --> ASA3["AbsorbedScaleAdd(up=False)<br/>N4 [B,128,40,40]"]
        D34 --> ASA3
        ASA3 --> R3["RepAsymPlainStage(g=4)<br/>F4_lat [B,128,40,40]"]

        R3 --> D45["RepAntiAliasDown(g=2)<br/>D4->5 [B,128,20,20]"]
        PAIFI --> ASA4["AbsorbedScaleAdd(up=False)<br/>N5 [B,128,20,20]"]
        D45 --> ASA4
        ASA4 --> R4["RepAsymPlainStage(g=2)<br/>F5_lat [B,128,20,20]"]

        R2 --> O3["ConvBNAct 1x1 -> F3 [256]"]
        R3 --> O4["ConvBNAct 1x1 -> F4 [256]"]
        R4 --> O5["ConvBNAct 1x1 -> F5 [256]"]
    end
```

### 10.3.2 核心重参数算子 `AbsorbedScaleAdd` 与 `RepAsymPlainStage` 折叠图

```mermaid
flowchart LR
    subgraph Train["训练期 (多分支丰富的各向异性梯度与尺度自适应)"]
        direction TB
        T1["Xa -> Conv1x1 -> BN * gamma_a"] --> TAdd["+ -> SiLU"]
        T2["Xb -> Conv1x1 -> BN * gamma_b -> Up_nearest"] --> TAdd
        TAdd --> Br["5并联分支: 3x3+BN | 1x3+BN | 3x1+BN | 1x1+BN | ID_BN"] --> TOut["SiLU(Sum)"]
    end

    Train -->|switch_to_deploy 无损折算 FP64 diff ~ 1e-15| Deploy

    subgraph Deploy["部署期 (0Concat, 0BN, 0冗余乘加)"]
        direction TB
        D1["Xa -> Conv1x1_eq_a(含gamma_a&BN)"] --> DAdd["+ -> SiLU"]
        D2["Xb -> Conv1x1_eq_b(含gamma_b&BN) -> Up_nearest"] --> DAdd
        DAdd --> DConv["单一标准 Conv2d(c,c,3,1,1,groups=G,bias=True)"] --> DOut["SiLU"]
    end
```

### 10.3.3 节点级 Tensor Shape 契约（`R18` / `HRNetStarFast`）

| 节点序号 (`R18 / HR`) | 模块名称与参数 | 输入节点 | 输出 Tensor Shape | 功能定位 |
|---|---|---|---|---|
| `8—10 / 4—6` | `ConvBNAct(128, k=1, act=False)` × 3 | `S3, S4, S5` | `Z3[80×80], Z4[40×40], P5_proj[20×20]` (`128ch`) | 统一 128 维潜空间 |
| `11 / 7` | `PartialSingleHeadAIFI(attn_ratio=0.5, cm=256)` | `P5_proj` | `Z5 [B, 128, 20, 20]` | 50% 单头缓存 SDPA + 50% 空间直通 |
| `12—13 / 8—9` | `AbsorbedScaleAdd(128, up=True)` $\rightarrow$ `RepAsymPlainStage(128, g=4)` | `[Z4, Z5]` | `Y4 [B, 128, 40, 40]` | 权重吸收融合与五分支重参数精炼 |
| `14—15 / 10—11` | `AbsorbedScaleAdd(128, up=True)` $\rightarrow$ `RepAsymPlainStage(128, g=8)` | `[Z3, Y4]` | `X3 [B, 128, 80, 80]` | 极简高带宽 `P3` 细节与各向异性特征提取 |
| `16 / 12` | `RepAntiAliasDown(128, g=4, act=True)` | `X3` | `D3->4 [B, 128, 40, 40]` | 三分支无混叠重参数单卷积下采样 |
| `17—18 / 13—14` | `AbsorbedScaleAdd(128, up=False)` $\rightarrow$ `RepAsymPlainStage(128, g=4)` | `[Y4, D3->4]` | `F4_lat [B, 128, 40, 40]` | 中尺度零拼接聚合与精炼 |
| `19 / 15` | `RepAntiAliasDown(128, g=2, act=True)` | `F4_lat` | `D4->5 [B, 128, 20, 20]` | 下采样至 `P5` |
| `20—21 / 16—17` | `AbsorbedScaleAdd(128, up=False)` $\rightarrow$ `RepAsymPlainStage(128, g=2)` | `[Z5, D4->5]` | `F5_lat [B, 128, 20, 20]` | 顶层零拼接聚合与精炼 |
| `22—24 / 18—20` | `ConvBNAct(256, k=1, act=True)` × 3 | `X3, F4_lat, F5_lat` | **`F3[80×80], F4[40×40], F5[20×20]` (`256ch`)** | 升维适配 Decoder |
| `25 / 21` | `RTDETRDecoder(nc, 256, 300, 4, 8, 3)` | `[F3, F4, F5]` | `[B, 300, 4+nc]` | 端到端查询解码 |

---

## 10.4 数学原理

### 10.4.1 `AbsorbedScaleAdd` 静态权重吸收与上采样前移等价定理

设输入双支路特征为 $\mathbf{X}_a \in \mathbb{R}^{B \times C \times H \times W}$ 和 $\mathbf{X}_b \in \mathbb{R}^{B \times C \times (H/2) \times (W/2)}$。训练态前向公式为：
$$\mathbf{Y}_{\text{train}} = \text{SiLU}\!\Big(\boldsymbol{\gamma}_a \odot \text{BN}_a(\mathbf{W}_a *_{1\times 1} \mathbf{X}_a) + \text{Up}_{\text{nearest}}\big(\boldsymbol{\gamma}_b \odot \text{BN}_b(\mathbf{W}_b *_{1\times 1} \mathbf{X}_b)\big)\Big)$$
其中 $\boldsymbol{\gamma}_a, \boldsymbol{\gamma}_b \in \mathbb{R}^{1\times C\times 1\times 1}$ 为可学习逐通道融合权重（初始化 `0.5`）。
**等价折叠推导**：对于任意 $k \in \{a, b\}$，令 $\sigma_k = \sqrt{\text{var}_k + \epsilon}$。则通道逐元素仿射算子定义为 $\mathcal{A}_k(z) = \gamma_k \left(\frac{\alpha_k}{\sigma_k}(z - \mu_k) + \beta_k\right)$。由于最近邻上采样 $\text{Up}_{\text{nearest}}$ 仅在空间维度 $(H,W)$ 复制像素，与纯逐通道运算 $\mathbf{W}_b$ 及 $\mathcal{A}_b$ 满足严格交换律，部署期经 `_fuse_conv_bn_to_conv(conv_k, bn_k, extra_scale=gamma_k)` 直接计算：
$$\mathbf{W}_{\text{eq}, k} = \mathbf{W}_k \cdot \frac{\boldsymbol{\gamma}_k \odot \boldsymbol{\alpha}_k}{\boldsymbol{\sigma}_k}, \qquad \mathbf{b}_{\text{eq}, k} = \boldsymbol{\gamma}_k \odot \left(\boldsymbol{\beta}_k - \boldsymbol{\mu}_k \odot \frac{\boldsymbol{\alpha}_k}{\boldsymbol{\sigma}_k}\right)$$
部署前向退化为无 `BN`、无 $\boldsymbol{\gamma}$、无 `Concat` 的极简序列：
$$\mathbf{Y}_{\text{deploy}} = \text{SiLU}\!\Big((\mathbf{W}_{\text{eq},a} *_{1\times 1} \mathbf{X}_a + \mathbf{b}_{\text{eq},a}) + \text{Up}_{\text{nearest}}(\mathbf{W}_{\text{eq},b} *_{1\times 1} \mathbf{X}_b + \mathbf{b}_{\text{eq},b})\Big)$$

### 10.4.2 五分支非对称重参数化单卷积折叠定理（`RepAsymPlainStage`）

设群数 $G \in \{2, 4, 8\}$，$c_g = C / G$。训练期五条同群并联支路加和为：
$$\mathbf{Z} = \text{BN}_{33}(\mathbf{W}_{3\times 3} * \mathbf{X}) + \text{BN}_{13}(\mathbf{W}_{1\times 3} * \mathbf{X}) + \text{BN}_{31}(\mathbf{W}_{3\times 1} * \mathbf{X}) + \text{BN}_{11}(\mathbf{W}_{1\times 1} * \mathbf{X}) + \text{BN}_{\text{id}}(\mathbf{X})$$
部署期将各卷积与各自 `BN` 折叠为 $(\mathbf{K}_{33}, \mathbf{b}_{33})$、$(\mathbf{K}_{13}, \mathbf{b}_{13})$、$(\mathbf{K}_{31}, \mathbf{b}_{31})$、$(\mathbf{K}_{11}, \mathbf{b}_{11})$，将 $\text{BN}_{\text{id}}$ 等价表征为单位冲激核 $\mathbf{K}_{\text{id}}[i, i \bmod c_g, 1, 1] = \alpha_{\text{id},i}/\sigma_{\text{id},i}$。通过精确空间对称零填充相加：
$$\mathbf{K}_{\text{eq}} = \mathbf{K}_{33} + \text{Pad}_{[0,0,1,1]}(\mathbf{K}_{13}) + \text{Pad}_{[1,1,0,0]}(\mathbf{K}_{31}) + \text{Pad}_{[1,1,1,1]}(\mathbf{K}_{11}) + \mathbf{K}_{\text{id}}$$
$$\mathbf{b}_{\text{eq}} = \mathbf{b}_{33} + \mathbf{b}_{13} + \mathbf{b}_{31} + \mathbf{b}_{11} + \mathbf{b}_{\text{id}}$$
从而将训练期的 **5 条分支（含 5 个 `BN`）与 4 次加法** 无损坍缩为**仅 1 枚标准密集/分组卷积 `nn.Conv2d(c, c, 3, 1, 1, groups=G, bias=True)` + `SiLU`**。

### 10.4.3 重参数化边界与静态验证结果（9.4 节）

- **静态算子纯度**：与 `NeckH` 同属纯静态可坍缩体系——`AbsorbedScaleAdd`、`RepAsymPlainStage`、`RepAntiAliasDown` 与 `ConvBNAct` 100% 坍缩为固定权重常规卷积，完全不包含任何 `Concat`、`grid_sample` 或动态点积掩码。
- **CPU `FP64` 无误差实测**（[verify_out.txt](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_out.txt)）：
  - `R18_NeckJ_HFRepNeck`：`Rel64 = 1.20e-15`，`Rel32 = 9.21e-07`，参数由训练期 `16.00M` 纯净压缩至部署期 **`15.84M`**，`Gr = 0`；
  - `Imp1_HR_NeckJ_HFRepNeck`：`Rel64 = 2.51e-15`，`Rel32 = 1.26e-06`，参数由训练期 `7.60M` 纯净压缩至部署期 **`7.42M`**，`Gr = 0`。

---

## 10.5 复杂度分析（理论推导与 CPU 实测）

| 模型配置 | Neck 参数 (M) (Deploy) | 全网参数 Train -> Deploy (M) | Neck 模块数 (全网) | Neck GFLOPs | 全网 GFLOPs | Neck 读写量 `RW_B1` (MB) | 单算子峰值激活 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline_R18` (Native CCFM) | `4.76` | `20.08 -> 19.87` | `102 (295)` | `16.27` | `58.01` | `690.82` | `25.00` |
| `Exp27_HRNetStarFast_Native` | `3.74` | `10.67 -> 10.52` | `94 (619)` | `12.59` | `54.89` | `633.37` | `25.00` |
| `Imp1_HR_SlimNative` (容量对照) | `1.09` | `7.92 -> 7.86` | `103 (625)` | `3.82` | `46.12` | `581.71` | `12.50` |
| **`R18_NeckJ_HFRepNeck`** | **`0.72`** | `16.00` -> **`15.84`** | **`66 (269)`** | **`2.21`** | **`43.95`** | **`100.20`** | **`12.50`** |
| **`Imp1_HR_NeckJ_HFRepNeck`** | **`0.64`** | `7.60` -> **`7.42`** | **`66 (601)`** | **`1.95`** | **`44.25`** | **`96.26`** | **`12.50`** |

> 注：在 `nc=80` 下，`Imp1_HR_NeckJ_HFRepNeck` 为 `7.52M` 部署参数、`44.60 GFLOPs`。相比 `Exp27`，`NeckJ` 削减了 **`84.5%`** Neck GFLOPs 与 **`84.8%`** `RW_B1` 访存量，同时仅依靠纯单路卷积、`1×1` 和 `Nearest` 实现极低的 CUDA 调度开销。

---

## 10.6 实现方案

### 10.6.1 核心模块 PyTorch 实现代码（来自 [verify_necks_fj.py](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_necks_fj.py#L732-L922)）

> 共用组件 `_fuse_conv_bn_tensors`、`_fuse_conv_bn_to_conv`、`ConvBNAct` 与 `RepAntiAliasDown` 见 [03_neck_f_design.md](file:///E:/code/RT-DETR/RTDETR-main/research/neck_redesign_v2/03_neck_f_design.md)。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple


class PartialSingleHeadAIFI(nn.Module):
    """
    50% spatial bypass + 50% Single-Head Flash SDPA with cached sin-cos pos embedding
    and lightweight Conv1x1 FFN.
    """

    def __init__(self, c1: int = 128, attn_ratio: float = 0.5, cm: int = 256):
        super().__init__()
        self.c1 = int(c1)
        self.c_att = int(round(self.c1 * attn_ratio))
        self.c_att -= self.c_att % 4
        self.c_id = self.c1 - self.c_att
        self.qkv = nn.Conv2d(self.c_att, 3 * self.c_att, kernel_size=1, bias=True)
        self.attn_proj = ConvBNAct(self.c_att, self.c_att, k=1, act=False)
        self.merge = ConvBNAct(self.c1, self.c1, k=1, act=False)
        self.ffn1 = ConvBNAct(self.c1, cm, k=1, act=True)
        self.ffn2 = ConvBNAct(cm, self.c1, k=1, act=False)
        self._pos_cache: Dict[Tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}
        self.fused = False

    def _get_pos(self, w: int, h: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (w, h, device, dtype)
        pos = self._pos_cache.get(key)
        if pos is None:
            if len(self._pos_cache) > 16:
                self._pos_cache.clear()
            gw = torch.arange(w, device=device, dtype=torch.float32)
            gh = torch.arange(h, device=device, dtype=torch.float32)
            gw, gh = torch.meshgrid(gw, gh, indexing="ij")
            pd = self.c_att // 4
            omega = 1.0 / (10000.0 ** (torch.arange(pd, device=device, dtype=torch.float32) / pd))
            ow = gw.flatten()[..., None] @ omega[None]
            oh = gh.flatten()[..., None] @ omega[None]
            pos = torch.cat([torch.sin(ow), torch.cos(ow), torch.sin(oh), torch.cos(oh)], dim=1).transpose(0, 1).view(1, self.c_att, h, w)
            pos = pos.to(dtype=dtype)
            self._pos_cache[key] = pos
        return pos

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        self._pos_cache.clear()
        self.attn_proj.switch_to_deploy()
        self.merge.switch_to_deploy()
        self.ffn1.switch_to_deploy()
        self.ffn2.switch_to_deploy()
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        x_a, x_id = torch.split(x, [self.c_att, self.c_id], dim=1)
        pos = self._get_pos(w, h, x.device, x.dtype)
        qkv = self.qkv(x_a)
        q, k, v = torch.split(qkv, [self.c_att, self.c_att, self.c_att], dim=1)
        pos_q = F.conv2d(pos, self.qkv.weight[: self.c_att], None)
        pos_k = F.conv2d(pos, self.qkv.weight[self.c_att : 2 * self.c_att], None)
        q = (q + pos_q).flatten(2).transpose(1, 2).unsqueeze(1)
        k = (k + pos_k).flatten(2).transpose(1, 2).unsqueeze(1)
        v = v.flatten(2).transpose(1, 2).unsqueeze(1)
        y_a = F.scaled_dot_product_attention(q, k, v).squeeze(1).transpose(1, 2).reshape(b, self.c_att, h, w)
        y_a = self.attn_proj(y_a)
        h_feat = x + self.merge(torch.cat([y_a, x_id], dim=1))
        return h_feat + self.ffn2(self.ffn1(h_feat))


class AbsorbedScaleAdd(nn.Module):
    """
    Zero-Concat Scale-Absorbed Fusion:
      Train : gamma_a * ConvBN_a(X_a) + Upsample_nearest(gamma_b * ConvBN_b(X_b))
      Deploy: gamma_a, gamma_b & BN absorbed losslessly into Conv1x1_a and Conv1x1_b!
              Conv1x1_b runs BEFORE Nearest Upsample (strictly commutative, 4x fewer FLOPs!).
    """

    def __init__(self, c_list: List[int], c_out: int = 128, upsample_b: bool = True):
        super().__init__()
        assert len(c_list) == 2
        self.upsample_b = bool(upsample_b)
        self.conv_a = nn.Conv2d(c_list[0], c_out, 1, bias=False)
        self.bn_a = nn.BatchNorm2d(c_out)
        self.conv_b = nn.Conv2d(c_list[1], c_out, 1, bias=False)
        self.bn_b = nn.BatchNorm2d(c_out)
        self.gamma_a = nn.Parameter(torch.full((1, c_out, 1, 1), 0.5))
        self.gamma_b = nn.Parameter(torch.full((1, c_out, 1, 1), 0.5))
        self.act = nn.SiLU(inplace=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            if hasattr(self, "bn_a"):
                self.conv_a = _fuse_conv_bn_to_conv(self.conv_a, self.bn_a, extra_scale=self.gamma_a)
                delattr(self, "bn_a")
            if hasattr(self, "bn_b"):
                self.conv_b = _fuse_conv_bn_to_conv(self.conv_b, self.bn_b, extra_scale=self.gamma_b)
                delattr(self, "bn_b")
            for attr in ("gamma_a", "gamma_b"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True
        return self

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        xa, xb = inputs[0], inputs[1]
        if getattr(self, "fused", False):
            ya = self.conv_a(xa)
            yb = self.conv_b(xb)
        else:
            ya = self.gamma_a * self.bn_a(self.conv_a(xa))
            yb = self.gamma_b * self.bn_b(self.conv_b(xb))
        if self.upsample_b and yb.shape[-2:] != ya.shape[-2:]:
            yb = F.interpolate(yb, size=ya.shape[-2:], mode="nearest")
        return self.act(ya + yb)


class RepAsymPlainStage(nn.Module):
    """
    5-branch Asymmetric Structural Reparameterization:
      Train : Conv3x3 + Conv1x3 + Conv3x1 + Conv1x1 + Identity_BN -> SiLU (grouped)
      Deploy: Collapses with FP64 diff < 1e-13 into ONE SINGLE nn.Conv2d(c, c, 3, 1, 1, groups=g, bias=True) -> SiLU!
    """

    def __init__(self, c1: int, c2: int, groups: int = 1):
        super().__init__()
        assert c1 == c2
        self.c = int(c1)
        g = int(groups)
        self.groups = g if (self.c % g == 0) else 1
        self.conv3x3 = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.groups, bias=False)
        self.bn3x3 = nn.BatchNorm2d(self.c)
        self.conv1x3 = nn.Conv2d(self.c, self.c, (1, 3), 1, (0, 1), groups=self.groups, bias=False)
        self.bn1x3 = nn.BatchNorm2d(self.c)
        self.conv3x1 = nn.Conv2d(self.c, self.c, (3, 1), 1, (1, 0), groups=self.groups, bias=False)
        self.bn3x1 = nn.BatchNorm2d(self.c)
        self.conv1x1 = nn.Conv2d(self.c, self.c, 1, 1, 0, groups=self.groups, bias=False)
        self.bn1x1 = nn.BatchNorm2d(self.c)
        self.bn_id = nn.BatchNorm2d(self.c)
        self.act = nn.SiLU(inplace=False)
        self.fused = False

    def switch_to_deploy(self):
        if getattr(self, "fused", False):
            return self
        with torch.no_grad():
            k33, b33 = _fuse_conv_bn_tensors(self.conv3x3, self.bn3x3)
            k13, b13 = _fuse_conv_bn_tensors(self.conv1x3, self.bn1x3)
            k31, b31 = _fuse_conv_bn_tensors(self.conv3x1, self.bn3x1)
            k11, b11 = _fuse_conv_bn_tensors(self.conv1x1, self.bn1x1)

            c_in_g = self.c // self.groups
            kid = torch.zeros_like(k33)
            for i in range(self.c):
                kid[i, i % c_in_g, 1, 1] = 1.0
            std_id = torch.sqrt(self.bn_id.running_var + self.bn_id.eps)
            t_id = (self.bn_id.weight / std_id).reshape(-1, 1, 1, 1)
            b_id = self.bn_id.bias - self.bn_id.running_mean * self.bn_id.weight / std_id

            k_eq = (
                k33
                + F.pad(k13, [0, 0, 1, 1])
                + F.pad(k31, [1, 1, 0, 0])
                + F.pad(k11, [1, 1, 1, 1])
                + kid * t_id
            )
            b_eq = b33 + b13 + b31 + b11 + b_id

            fused = nn.Conv2d(self.c, self.c, 3, 1, 1, groups=self.groups, bias=True).to(
                device=k_eq.device, dtype=k_eq.dtype
            )
            fused.weight.copy_(k_eq)
            fused.bias.copy_(b_eq)
            self.conv3x3 = fused.requires_grad_(False)
            for attr in ("bn3x3", "conv1x3", "bn1x3", "conv3x1", "bn3x1", "conv1x1", "bn1x1", "bn_id"):
                if hasattr(self, attr):
                    delattr(self, attr)
        self.fused = True
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if getattr(self, "fused", False):
            return self.act(self.conv3x3(x))
        return self.act(
            self.bn3x3(self.conv3x3(x))
            + self.bn1x3(self.conv1x3(x))
            + self.bn3x1(self.conv3x1(x))
            + self.bn1x1(self.conv1x1(x))
            + self.bn_id(x)
        )
```

### 10.6.2 `parse_model` 注册扩展

```python
elif m is PartialSingleHeadAIFI:
    c2 = ch[f]
    args = [ch[f], *args]
elif m is AbsorbedScaleAdd:
    c1_list = [ch[x] for x in f]
    c2 = args[0]
    args = [c1_list, c2, *args[1:]]
elif m is RepAsymPlainStage:
    c1, c2 = ch[f], make_divisible(args[0] * gw, 8)
    args = [c1, c2, *args[1:]]
```

### 10.6.3 双主干完整 YAML 草案

#### 方案 A：`RT-DETR-R18 + NeckJ_HFRepNeck`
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
  - [5, 1, ConvBNAct, [128, 1, 1, None, 1, False]]           # 8  Z3
  - [6, 1, ConvBNAct, [128, 1, 1, None, 1, False]]           # 9  Z4
  - [7, 1, ConvBNAct, [128, 1, 1, None, 1, False]]           # 10 P5_proj
  - [10, 1, PartialSingleHeadAIFI, [0.5, 256]]               # 11 Z5
  - [[9, 11], 1, AbsorbedScaleAdd, [128, True]]              # 12 M4
  - [12, 1, RepAsymPlainStage, [128, 4]]                     # 13 Y4
  - [[8, 13], 1, AbsorbedScaleAdd, [128, True]]              # 14 M3
  - [14, 1, RepAsymPlainStage, [128, 8]]                     # 15 X3
  - [15, 1, RepAntiAliasDown, [128, 4, True]]                # 16 D3->4
  - [[13, 16], 1, AbsorbedScaleAdd, [128, False]]            # 17 N4
  - [17, 1, RepAsymPlainStage, [128, 4]]                     # 18 F4_lat
  - [18, 1, RepAntiAliasDown, [128, 2, True]]                # 19 D4->5
  - [[11, 19], 1, AbsorbedScaleAdd, [128, False]]            # 20 N5
  - [20, 1, RepAsymPlainStage, [128, 2]]                     # 21 F5_lat
  - [15, 1, ConvBNAct, [256, 1, 1, None, 1, True]]           # 22 F3
  - [18, 1, ConvBNAct, [256, 1, 1, None, 1, True]]           # 23 F4
  - [21, 1, ConvBNAct, [256, 1, 1, None, 1, True]]           # 24 F5
  - [[22, 23, 24], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]] # 25
```

#### 方案 B：`HRNetStarFast + NeckJ_HFRepNeck`
```yaml
nc: 80
scales:
  l: [1.00, 1.00, 1024]

backbone:
  - [-1, 1, HRNetStarFast, [True]]                           # 0
  - [0, 1, HRNetFeature, [0]]                                # 1-P3/8
  - [0, 1, HRNetFeature, [1]]                                # 2-P4/16
  - [0, 1, HRNetFeature, [2]]                                # 3-P5/32

head:
  - [1, 1, ConvBNAct, [128, 1, 1, None, 1, False]]           # 4  Z3
  - [2, 1, ConvBNAct, [128, 1, 1, None, 1, False]]           # 5  Z4
  - [3, 1, ConvBNAct, [128, 1, 1, None, 1, False]]           # 6  P5_proj
  - [6, 1, PartialSingleHeadAIFI, [0.5, 256]]                # 7  Z5
  - [[5, 7], 1, AbsorbedScaleAdd, [128, True]]               # 8  M4
  - [8, 1, RepAsymPlainStage, [128, 4]]                      # 9  Y4
  - [[4, 9], 1, AbsorbedScaleAdd, [128, True]]               # 10 M3
  - [10, 1, RepAsymPlainStage, [128, 8]]                     # 11 X3
  - [11, 1, RepAntiAliasDown, [128, 4, True]]                # 12 D3->4
  - [[9, 12], 1, AbsorbedScaleAdd, [128, False]]             # 13 N4
  - [13, 1, RepAsymPlainStage, [128, 4]]                     # 14 F4_lat
  - [14, 1, RepAntiAliasDown, [128, 2, True]]                # 15 D4->5
  - [[7, 15], 1, AbsorbedScaleAdd, [128, False]]             # 16 N5
  - [16, 1, RepAsymPlainStage, [128, 2]]                     # 17 F5_lat
  - [11, 1, ConvBNAct, [256, 1, 1, None, 1, True]]           # 18 F3
  - [14, 1, ConvBNAct, [256, 1, 1, None, 1, True]]           # 19 F4
  - [17, 1, ConvBNAct, [256, 1, 1, None, 1, True]]           # 20 F5
  - [[18, 19, 20], 1, RTDETRDecoder, [nc, 256, 300, 4, 8, 3]] # 21
```

---

## 10.7 预期性能与风险（研究假设 / 待验证目标）

| 评价维度 | 评估等级 / 实测数值 | 说明 |
|---|---|---|
| 参数量 & GFLOPs | **极高**（`7.42M` / `44.25 GFLOPs`） | Neck 参数 `0.64M`、计算量下降 `84.5%` |
| RTX 4090 / TensorRT 吞吐 | **全方案硬件友好度最高**（待 CUDA 实测） | 部署期 100% 坍缩为单路高密度规则卷积/Add/Nearest，无任何 `Concat` 或动态散射 |
| 微小无人机精度 | 待验证（研究假设：高性价比精度-速度最优帕累托点） | 五分支非对称卷积捕获旋翼/机臂纹理，单头部分 `AIFI` 在保持 `50%` 空间旁路基础上不丢细节 |
| 工程落地与创新性 | **高（8.5/10）** | 与工业部署 `TensorRT` 零障碍，但精密度亚像素保护不如 `NeckH` |

**潜在失败风险**：
1. `AbsorbedScaleAdd` 仍保留了 `Nearest` 上采样，如果直接与 `NeckH` 竞争极严格边界精度 `AP75`，可能存在 0.25 网格的零阶锯齿天花板（可通过与 `NeckH` 同场对照清晰量化这部分差异）。
2. `RepAsymPlainStage` 在 `P3 (80×80)` 采用 `groups=8`（每组 `16` 通道）以控制计算量；如果通道间交互不足，全依赖后续 `1×1`（`F3` 升维与 `D3->4`）完成跨组混洗，需通过 `groups in {1, 2, 4, 8}` 消融寻找最佳速度-精度甜点。

---

## 10.8 论文创新性分析

1. **最接近的已有论文**：`RepViT` (Wang et al., *CVPR* 2024)、`SHViT` (Yun & Ro, *CVPR* 2025) 与 `Slim Neck V2` (*EAAI* 2024)。
2. **是否仅为模块重组**：**否**。`BiFPN` 与现有重参数金字塔从未解决“可学习缩放融合权重能否吸收回前置投影卷积并与上采样线性交换”这一理论工程痛点；本方案还结合本地代码 `RepConv(bn=False)` 无恒等保护缺陷提出面向无人机条状几何的五分支对称零填充坍缩结构。
3. **真正新增的机制**：上采样可交换静态通道权重吸收定理（`AbsorbedScaleAdd`）+ 部分单头注意力与五分支各向异性单卷积重参数架构协同。
4. **为何适合微小无人机与 `HRNetStarFast`**：专门填补了“轻量化主干因碎片算子和 `Concat` 访存导致 RTX 4090 降速 37%”的核心产业应用空白，可完美扮演论文中“工业级实时部署版本 / 效率帕累托最优线”。
5. **审稿人可能质疑与所需实验**：审稿人会追问“五分支训练与普通 `Conv3x3` 直接训练的净精度差距有多大？”以及“`PartialSingleHeadAIFI` 砍掉一半注意力通道和头部数量对全局场景过滤是否有负面影响？”。**关键消融证明**：实测 **RTX 4090 FP16 B16 & FP32 B1 真实 FPS 与 TensorRT latency**，并对比 `1-branch vs 3-branch vs 5-branch RepAsym` 与 `MultiHead AIFI vs PartialSingleHeadAIFI`。
6. **是否适合作为独立论文创新点**：**非常强（尤其作为偏重工业推理速度优化的 SCI 论文主方案或对比消融核心基石）**。
