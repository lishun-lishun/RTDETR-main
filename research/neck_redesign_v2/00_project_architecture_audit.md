# 00 现有项目真实架构与代码审计报告

> 本报告基于本地仓库 `E:\code\RT-DETR\RTDETR-main` 实际源码、YAML 配置与纯 CPU 静态剖析脚本（[audit_models.py](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/audit_models.py) 与 [verify_necks_fj.py](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_necks_fj.py)）逐行核验，**未依据外部 RT-DETR-L 资料进行推测**。

---

## 一、原始基线 `RT-DETR-R18` 真实架构与代码核验

### 1.1 配置与 `PResNet18-vd` 主干实现

原始基线配置文件为 [rtdetr-r18.yaml](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml)（`nc: 80` 默认占位，训练单类无人机数据时由 `RTDETRDetectionModel` 覆写为 `nc: 1`，`scales: l: [1.00, 1.00, 1024]`）。其 Backbone 定义在 [block.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/block.py#L372-L530)，核心事实如下：

1. **Deep Stem（0—3 层）**：
   - 层 0：`ConvNormLayer(3, 32, k=3, s=2, act='relu')` $\rightarrow$ `[B, 32, 320, 320]`（`P1/2`）
   - 层 1：`ConvNormLayer(32, 32, k=3, s=1, act='relu')` $\rightarrow$ `[B, 32, 320, 320]`
   - 层 2：`ConvNormLayer(32, 64, k=3, s=1, act='relu')` $\rightarrow$ `[B, 64, 320, 320]`
   - 层 3：`nn.MaxPool2d(kernel_size=3, stride=2, padding=1)` $\rightarrow$ `[B, 64, 160, 160]`（`P2/4`）
2. **PResNet18-vd 四个残差阶段（4—7 层，`variant='d'`）**：
   - 均由 `Blocks` 构造 `BasicBlock`（`expansion = 1`，每个 Stage 堆叠 `2` 个块）；首块下采样旁路采用 ResNet-D 的 `AvgPool2d(2, 2, ceil_mode=True) + Conv1x1+BN`（Stage 2 首块步长为 1，`shortcut=False`）。
   - **层 4（S2，stride=4）**：`[B, 64, 160, 160]`（`0.152M` 参数，`7.759 GFLOPs`）—— **未送入 Neck**。
   - **层 5（S3，stride=8）**：`[B, 128, 80, 80]`（`0.525M` 参数，`6.711 GFLOPs`）—— **送入 Neck**。
   - **层 6（S4，stride=16）**：`[B, 256, 40, 40]`（`2.098M` 参数，`6.711 GFLOPs`）—— **送入 Neck**。
   - **层 7（S5，stride=32）**：`[B, 512, 20, 20]`（`8.391M` 参数，`6.711 GFLOPs`）—— **送入 Neck**。
   - 主干总计（部署态融合后）：**`11.195M` 参数、`33.73 GFLOPs`**。

### 1.2 原始 `RT-DETR-R18` Hybrid Encoder（8—25 层）精确实现

1. **输入投影与 `AIFI`（8—10 层）**：
   - 层 8（`input_proj.2`）：`Conv(512, 256, k=1, s=1, act=False)` $\rightarrow$ `[B, 256, 20, 20]`。
   - 层 9（`AIFI`）：在 [rtdetr-r18.yaml](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml#L26) 中配置为 `AIFI, [1024, 8]`（即 `d_model=256, cm=1024, num_heads=8, normalize_before=False` Post-LN），输入输出均为 `[B, 256, 20, 20]`（`0.790M` 参数，`0.793 GFLOPs`）。
   - **关键代码隐患**：审计 [transformer.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/transformer.py#L81-L105) 发现，`AIFI.forward()` 每次前向均在 **CPU 上即时重新构造** 2D 正余弦位置编码 `build_2d_sincos_position_embedding(w, h, c)`，再调用 `.to(device=x.device, dtype=x.dtype)` 执行 Host-to-Device（H2D）拷贝并隐式触发 GPU-CPU 同步点！
   - 层 10（`Y5`）：`Conv(256, 256, k=1, s=1, act=True)` $\rightarrow$ `[B, 256, 20, 20]`。
2. **CCFM Top-Down 路径（11—19 层）**：
   - 层 11：`nn.Upsample(scale_factor=2, mode='nearest')` $\rightarrow$ `[B, 256, 40, 40]`。
   - 层 12（`input_proj.1`）：对层 6（`S4`）施加 `Conv(256, 256, 1, 1, act=False)` $\rightarrow$ `[B, 256, 40, 40]`。
   - 层 13：`Concat(dim=1)` 拼接 `[11, 12]` $\rightarrow$ `[B, 512, 40, 40]`。
   - 层 14（`fpn_blocks.0`）：`RepC3(512, 256, n=3, e=0.5)` $\rightarrow$ `[B, 256, 40, 40]`（`0.607M` 参数，`1.940 GFLOPs`）。
   - 层 15（`Y4`）：`Conv(256, 256, 1, 1, act=True)` $\rightarrow$ `[B, 256, 40, 40]`。
   - 层 16：`nn.Upsample(scale_factor=2, mode='nearest')` $\rightarrow$ `[B, 256, 80, 80]`。
   - 层 17（`input_proj.0`）：对层 5（`S3`）施加 `Conv(128, 256, 1, 1, act=False)` $\rightarrow$ `[B, 256, 80, 80]`。
   - 层 18：`Concat(dim=1)` $\rightarrow$ `[B, 512, 80, 80]`。
   - 层 19（`X3 / F3`）：`RepC3(512, 256, n=3, e=0.5)` $\rightarrow$ `[B, 256, 80, 80]`（**`0.607M` 参数，高达 `7.759 GFLOPs`**）。
3. **CCFM Bottom-Up PAN 路径（20—25 层）**：
   - 层 20：`Conv(256, 256, 3, 2, act=True)` $\rightarrow$ `[B, 256, 40, 40]`（`0.590M` 参数，`1.887 GFLOPs`）。
   - 层 21：`Concat(dim=1)` 拼接 `[20, 15(Y4)]` $\rightarrow$ `[B, 512, 40, 40]`。
   - 层 22（`F4`）：`RepC3(512, 256, n=3, e=0.5)` $\rightarrow$ `[B, 256, 40, 40]`（`0.607M` 参数，`1.940 GFLOPs`）。
   - 层 23：`Conv(256, 256, 3, 2, act=True)` $\rightarrow$ `[B, 256, 20, 20]`。
   - 层 24：`Concat(dim=1)` 拼接 `[23, 10(Y5)]` $\rightarrow$ `[B, 512, 20, 20]`。
   - 层 25（`F5`）：`RepC3(512, 256, n=3, e=0.5)` $\rightarrow$ `[B, 256, 20, 20]`（`0.607M` 参数，`0.485 GFLOPs`）。
4. **`RepC3` 与 `RepConv` 的真实代码细节**：
   - 由 [block.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/block.py#L242-L256) 与 [conv.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/conv.py#L170-L268) 证实：`RepC3(c1, c2, n, e)` 计算 `c_ = int(c2 * e)`（`256 * 0.5 = 128`），通过 `cv1(c1->128)` 送入 `n` 个 `RepConv(128, 128)`，与 `cv2(c1->128)` **逐元素相加** 后再经 `cv3(128->256)` 升回 256 维。
   - **重要发现**：[conv.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/conv.py#L179-L188) 中 `RepConv` 默认参数 `bn=False`！因此标准 `RepC3` 内部的 `RepConv` 训练态仅有 `3×3 + 1×1` 双分支，**没有内部 Identity BN 恒等直通支路**。
5. **`RTDETRDecoder` 接口契约（层 26）**：
   - 见 [head.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/head.py#L200-L396)：接收 `[19(F3), 22(F4), 25(F5)]`，3 尺度通道均为 `256`，stride 为 `[8, 16, 32]`（Token 数为 `6400 + 1600 + 400 = 8400`）。
   - `self.input_proj` 使用 `nn.Sequential(nn.Conv2d(256, 256, 1, bias=False), nn.BatchNorm2d(256))`，未在 `BaseModel.fuse()` 中合并。随后 `enc_output` 对 8400 个 Token 执行 `Linear(256, 256) + LayerNorm(256)`，选出 Top-300 Query 送入 3 层 `DeformableTransformerDecoderLayer`（`d_ffn=1024, n_heads=8, n_points=4`）。在 `nc=1` 下，Decoder 占据 **`3.918M` 参数与 `8.01 GFLOPs`**。

### 1.3 原始 `RT-DETR-R18` Neck 结构与 Tensor Shape 流程图

```mermaid
flowchart LR
    S3["Backbone S3 (L5)<br/>[B, 128, 80, 80]"] --> P3["Conv1x1 (L17, no act)<br/>[B, 256, 80, 80]"]
    S4["Backbone S4 (L6)<br/>[B, 256, 40, 40]"] --> P4["Conv1x1 (L12, no act)<br/>[B, 256, 40, 40]"]
    S5["Backbone S5 (L7)<br/>[B, 512, 20, 20]"] --> P5["Conv1x1 (L8, no act)<br/>[B, 256, 20, 20]"]

    P5 --> AIFI["AIFI(256, 1024, 8) (L9)<br/>[B, 256, 20, 20]"]
    AIFI --> Y5["Conv1x1 Y5 (L10)<br/>[B, 256, 20, 20]"]
    Y5 --> Up1["Upsample nearest x2 (L11)<br/>[B, 256, 40, 40]"]

    Up1 --> Cat1["Concat (L13)<br/>[B, 512, 40, 40]"]
    P4 --> Cat1
    Cat1 --> Rep1["RepC3(n=3, e=0.5) (L14)<br/>[B, 256, 40, 40]"]
    Rep1 --> Y4["Conv1x1 Y4 (L15)<br/>[B, 256, 40, 40]"]
    Y4 --> Up2["Upsample nearest x2 (L16)<br/>[B, 256, 80, 80]"]

    Up2 --> Cat2["Concat (L18)<br/>[B, 512, 80, 80]"]
    P3 --> Cat2
    Cat2 --> X3["RepC3(n=3, e=0.5) F3 (L19)<br/>[B, 256, 80, 80]"]

    X3 --> Down1["Conv3x3 s=2 (L20)<br/>[B, 256, 40, 40]"]
    Down1 --> Cat3["Concat (L21)<br/>[B, 512, 40, 40]"]
    Y4 --> Cat3
    Cat3 --> F4["RepC3(n=3, e=0.5) F4 (L22)<br/>[B, 256, 40, 40]"]

    F4 --> Down2["Conv3x3 s=2 (L23)<br/>[B, 256, 20, 20]"]
    Down2 --> Cat4["Concat (L24)<br/>[B, 512, 20, 20]"]
    Y5 --> Cat4
    Cat4 --> F5["RepC3(n=3, e=0.5) F5 (L25)<br/>[B, 256, 20, 20]"]

    X3 --> Dec["RTDETRDecoder (L26)<br/>[300 Queries, 8400 Tokens]"]
    F4 --> Dec
    F5 --> Dec
```

---

## 二、`HRNetStarFast` 主干网络架构与特征特性审计

`HRNetStarFast` 定义在 [exp6_speed.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/exp6_speed.py) 中，继承自 [hrnet_lite_suite.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/hrnet_lite_suite.py#L632-L885) 的 `BaseHRNetV2W18`，配置参数为 `prune_stage4_p2=True, sparse_fuse=True, lite_block_type="star_fast", lite_min_channels=72, stage1_blocks=4, stage3_modules=4, stage4_modules=2, blocks_per_branch=3`。

### 2.1 分层拓扑、通道配置与跨尺度交互统计

| 阶段 | 分辨率分支 (`[H, W]`) | 通道配置 | 核心模块类型与深度 | 跨尺度交互机制 |
|---|---|---|---|---|
| **Stem** | `160×160` (`P2/4`) | `3 -> 64 -> 64` | 2× `Conv3x3(s=2)+BN+ReLU` | 串行下采样 |
| **Stage 1 (`layer1`)** | `160×160` (`P2/4`) | `64 -> 256` | `4× _Bottleneck(planes=64)` | 无 |
| **Transition 1 + Stage 2** | `[P2: 160×160, P3: 80×80]` | `[18, 36]` | `1× HRM(2分支, 3× _BasicBlock)` | 全连接双向融合（1 轮） |
| **Transition 2 + Stage 3** | `[P2: 160×160, P3: 80×80, P4: 40×40]` | `[18, 36, 72]` | `4× HRM(3分支, 3块)`: `18/36ch` 用 `_BasicBlock`，`72ch` 用 `StarFastBlock(g=4, e=1.25)` | **`sparse_fuse=True` 相邻分支融合（4 轮）** |
| **Transition 3 (`HaarP2Fold`)** | `P2(160×160) -> P3(80×80)` + `P4->P5(20×20)` | `18×4->36`, `72->144` | **无损 2D Haar 小波折叠 + 零偏置门控残差注入 P3** | 显式将 `P2` 高频子带无损折叠注入 `P3` |
| **Stage 4（裁剪 P2）** | `[P3: 80×80, P4: 40×40, P5: 20×20]` | `[36, 72, 144]` | `2× HRM(3分支, 3块)`: `36ch` 用 `_BasicBlock`，`72/144ch` 用 `StarFastBlock(g=4, e=1.25)` | **`sparse_fuse=True` 相邻分支融合（2 轮）** |

### 2.2 `StarFastBlock` 实现与部署态折叠审计

见 [hrnet_lite_suite.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/hrnet_lite_suite.py#L405-L453)：
- 训练态：`sconv(3×3, groups=4)+BN` $\rightarrow$ `f12(1×1, C->2.5C)+BN` 分块为 `(a, b)` $\rightarrow$ `ReLU6(a) * b`（Star 元素级乘法） $\rightarrow$ `g(1×1, 1.25C->C)+BN(Zero-Shift)` $\rightarrow$ `ReLU(x + out)`。
- 部署态：`switch_to_deploy()` 将 `BN` 无损折入 `sconv`、`f12`、`g` 并 `delattr` 删除所有 `BN`（**无 `Identity` 残留**），最终折叠为 3 个无 BN 卷积。
- **关键对比差异（相对于 `PResNet18-vd`）**：
  1. `HRNetStarFast` 最终输出 `[S3: 36ch@80×80, S4: 72ch@40×40, S5: 144ch@20×20]`：通道数仅为 `PResNet18-vd`（`[128, 256, 512]`）的 **28%**，总参数仅 **`2.859M`**（减少 **74.5%**），但 `GFLOPs` 为 **`34.30`**（略高于 `PResNet18-vd` 的 `33.73`，因长期维持 `160×160` 与 `80×80` 高分辨率卷积）。
  2. **Backbone 内部已完成 6 轮跨尺度特征交互 + `HaarP2Fold` 高分辨率注入**：`S3/S4/S5` 进入 Neck 前**已经蕴含多尺度上下文**；由于 Stage 3/4 采用 `sparse_fuse=True`（`abs(i - j) > 1` 跳过），**`P3` 与 `P5` 之间虽经历两跳间接传播，但缺少直接的 `S5 -> P3` 一步全局语义桥接**。
  3. 因此，**原始针对串行金字塔设计的 `CCFM` 双向 FPN+PAN 并不是最适合 `HRNetStarFast` 的融合架构**——它不仅把窄至 `36ch` 的 `S3` 盲目线性升维 `7.11×` 到 `256ch`，还用低效串行的 `Concat(512) + RepC3(n=2)` 重复融合已高度相关的高/低分辨率特征。

---

## 三、现有模型与 `Neck A—E` 子系统实测静态剖析（纯 CPU 核验）

通过 [verify_necks_fj.py](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_necks_fj.py) 在 `nc=1`（与第 4.1 节无人机评测口径完全一致，部署 `fuse()` 后 `Grads=0`）下测得全模型与子系统分解如下：

| 模型名称 | Train / Deploy Params (M) | Backbone / Neck / Decoder Params (M) | 总模块数 (Neck模块) | 总 GFLOPs (Neck GFLOPs) | Neck 特征读写量 `RW_B1` (MB) | Neck 单算子峰值激活 (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `Baseline_R18` | `20.08 / 19.87` | `11.20 / 4.76 / 3.92` | `295 (102)` | `58.01 (16.27)` | `690.82` | `25.00` |
| `Exp12_StarHR_Balanced` | `9.74 / 9.59` | `1.93 / 3.74 / 3.92` | `471 (94)` | `41.82 (12.59)` | `633.37` | `25.00` |
| `Exp27_HRNetStarFast_Native` | `10.67 / 10.52` | `2.86 / 3.74 / 3.92` | `619 (94)` | `54.89 (12.59)` | `633.37` | `25.00` |
| `Exp28_HRNetStarFast_HiLoHaar` | `10.03 / 9.87` | `2.86 / 3.09 / 3.92` | `623 (96)` | `53.37 (11.07)` | `517.70` | `25.00` |
| `Imp1_NeckA_LCDRepPConv` | `9.82 / 9.77` | `2.86 / 2.99 / 3.92` | `670 (138)` | `51.12 (8.82)` | `328.69` | `25.00` |
| `Imp1_NeckB_StarRepCCFM` | `11.46 / 10.52` | `2.86 / 3.74 / 3.92` | `646 (114)` | `54.89 (12.59)` | `270.09`\* | `25.00` |
| `Imp1_NeckC_SubPixelDyGate` | `10.69 / 10.54` | `2.86 / 3.76 / 3.92` | `625 (100)` | `54.93 (12.62)` | `633.65` | `25.00` |
| `Imp1_NeckD_DyTStripAIFI` | `10.48 / 10.33` | `2.86 / 3.55 / 3.92` | `622 (97)` | `54.57 (12.27)` | `635.01` | `25.00` |
| `Imp1_NeckE_MaxConvDownRep` | `8.78 / 8.72` | `2.86 / 1.95 / 3.92` | `688 (154)` | `49.03 (6.73)` | `324.78` | `25.00` |

> \*注：`RW_B1` 由叶子 `nn.Module` 前向 Hook 统计输入与输出张量读写字节数之和（FP32 `B=1`）。`Imp1_NeckB_StarRepCCFM` 内部 `F.silu` 与 `torch.sigmoid` 以函数形式而非 `nn.Module` 调用，导致函数内中间张量读写未计入叶子 Hook，实际内存访问量与 `Exp27` 同级；其余模型均以 `nn.Module` 实现，可直接对比。

### 3.1 历史探索与正在训练的 `Neck A—E` 代码审计小结

1. **正在训练的 `Neck A—E`**（源码位于 [rtdetr_neck_innovations/](file:///E:/code/RT-DETR/RTDETR-main/rtdetr_neck_innovations/)）：
   - 全部沿用与 `Exp27` 完全一致的 **4 次 `Concat(512)` + 双向 FPN+PAN 拓扑**，仅局部替换了 `RepC3`、上采样、`AIFI` 或下采样。
   - **Neck A (`LCDRepPConv`)** 与 **Neck E (`MaxConvDownRep`)** 虽然削减了 Neck GFLOPs，但将 Neck 子模块碎片化膨胀至 **`138` 与 `154` 个**（全网高达 **`670` 与 `688` 个模块**），且总 GFLOPs 仍为 `51.12` 与 `49.03`（距离 `≤45.0` 目标尚有 `4.0–6.1` GFLOPs 差距）。
   - **Neck B** 总 GFLOPs（`54.89`）和 Deploy Params（`10.52M`）与 `Exp27` 几乎无异（因 YAML 未减宽）。
   - **Neck C** 在 `80×80` 和 `40×40` 上引入了 `F.grid_sample`（在 TRT/边缘端非连续访存受限，且 GFLOPs 略升至 `54.93`）。
   - **Neck D** 仅改动了 `20×20` 处占用 `<0.6 GFLOPs` 的 `AIFI`，对 `P3/P4` 占主导的 `11.7 GFLOPs` 未做处理。
2. **项目内历史 Neck 套件**：[neck_arena.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/neck_arena.py)（`Exp20–25`）、[sfgd_neck.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/sfgd_neck.py)（`Exp15–19`）与 [lite_gd.py](file:///E:/code/RT-DETR/RTDETR-main/ultralytics/nn/modules/lite_gd.py) 提供了有价值的工程教训：例如 `Exp20` 的 `GatherDistributeGate` 仍把结果作为额外残差与原分支再 `Concat(512)`，未能消除 `RepC3` 与双向路径冗余；`Exp28` 的 2D Haar 小波拆分与逆变换在四个数据集上宏平均仅带来 `+0.13` AP50:95 且导致 `Det-Fly` 下降 `-0.77`。
3. **关键物理下界发现（Section 9.1 约束下的数学边界）**：
   - 在严格冻结 `HRNetStarFast`（`2.859M / 34.30 GFLOPs`）与 `RTDETRDecoder`（`nc=1` 下 `3.918M / 8.01 GFLOPs`；`nc=80` 下 `4.019M / 8.36 GFLOPs`）的前提下，**模型固有下界为 `6.78M` 参数与 `42.31 GFLOPs`（`nc=1`）/ `42.66 GFLOPs`（`nc=80`）**。
   - 因此，任何“不改 Backbone 与 Decoder”的 Neck 改进，**阶段目标 `≤ 45.0 GFLOPs` 要求 Neck 本身必须被压缩至 `≤ 2.69 GFLOPs`（相比 `Exp27` 的 `12.59 GFLOPs` 削减 `79%+`）**；而理想目标 `< 40.0 GFLOPs` 在固定 34.30 GFLOPs 主干下存在数学不可达边界，必须通过联动 `Exp12` 的 `StarHRBalancedBackbone`（`21.23 GFLOPs`）才能实现。
