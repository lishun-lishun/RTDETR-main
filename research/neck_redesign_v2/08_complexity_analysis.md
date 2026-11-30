# 08 计算复杂度、显存带宽与 GPU 推理优化全量分析

> 本章全部静态复杂度、参数量、模块碎片数、`RW_B1` 访存字节数、峰值激活及部署等价误差均通过 [verify_necks_fj.py](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_necks_fj.py) 在纯 CPU（`CUDA_VISIBLE_DEVICES=-1`）上于 `640×640` 输入下实测获得，原始日志见 [verify_out.txt](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_out.txt)。对于尚未运行训练或 TensorRT 实机测速的 GPU FPS 数值，本章仅提供基于硬件 Roofline 与架构特征的定性/定量分析机制与可复现测试脚本，**不编造任何未测 FPS 数值**。

---

## 一、29 组配置全量静态指标总表（CPU 实测 `verify_out.txt`）

### 1.1 `HRNetStarFast` 与现有基线 / `Neck A—E` 对照组（`nc=1`）

| 模型配置 | 训练参数 (M) | 部署参数 (M) | Subsystems `BB / Neck / Dec` (M) | 总模块数 (`Neck`) | 总 `GFLOPs` (`Neck`) | Neck `RW_B1` (MB) | 单算子峰值 (MB) | `Rel32` 部署误差 |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `Baseline_R18` (Native) | `20.08` | `19.87` | `11.20 / 4.76 / 3.92` | `295 (102)` | `58.01 (16.27)` | `690.82` | `25.00` | `1.34e-06` |
| `Exp12_StarHR_Balanced` | `9.74` | `9.59` | `1.93 / 3.74 / 3.92` | `471 (94)` | `41.82 (12.59)` | `633.37` | `25.00` | `1.47e-06` |
| `Exp27_HRNetStarFast_Native` | `10.67` | `10.52` | `2.86 / 3.74 / 3.92` | `619 (94)` | `54.89 (12.59)` | `633.37` | `25.00` | `1.66e-06` |
| `Exp28_HRNetStarFast_HiLoHaar` | `10.03` | `9.87` | `2.86 / 3.09 / 3.92` | `623 (96)` | `53.37 (11.07)` | `517.70` | `25.00` | `2.09e-06` |
| `Imp1_NeckA_LCDRepPConv` | `9.82` | `9.77` | `2.86 / 2.99 / 3.92` | `670 (138)` | `51.12 (8.82)` | `328.69` | `25.00` | `2.47e-06` |
| `Imp1_NeckB_StarRepCCFM` | `11.46` | `10.52` | `2.86 / 3.74 / 3.92` | `646 (114)` | `54.89 (12.59)` | `270.09`\* | `25.00` | `2.76e-06` |
| `Imp1_NeckC_SubPixelDyGate` | `10.69` | `10.54` | `2.86 / 3.76 / 3.92` | `625 (100)` | `54.93 (12.62)` | `633.65` | `25.00` | `1.67e-06` |
| `Imp1_NeckD_DyTStripAIFI` | `10.48` | `10.33` | `2.86 / 3.55 / 3.92` | `622 (97)` | `54.57 (12.27)` | `635.01` | `25.00` | `2.37e-06` |
| `Imp1_NeckE_MaxConvDownRep` | `8.78` | `8.72` | `2.86 / 1.95 / 3.92` | `688 (154)` | `49.03 (6.73)` | `324.78` | `25.00` | `1.81e-06` |
| `R18_NeckA_LCDRepPConv` | `18.58` | `18.53` | `11.20 / 3.42 / 3.92` | `338 (138)` | `51.30 (9.56)` | `337.30` | `25.00` | `1.03e-06` |
| `R18_NeckE_MaxConvDownRep` | `17.53` | `17.49` | `11.20 / 2.38 / 3.92` | `356 (154)` | `49.21 (7.47)` | `333.40` | `25.00` | `1.03e-06` |

> \*注：`Imp1_NeckB_StarRepCCFM` 内部分别使用了 `F.silu` 与 `torch.sigmoid` 函数而非独立 `nn.Module` 封装，因此叶子模块前向 Hook 未捕获其内部张量读写，真实 `RW_B1` 与 `Exp27` 处于同量级；所有配置部署 `fuse()` 后 `requires_grad` 参数均为 `0`。

### 1.2 独立对照 `SlimNativeNeck` 与方案 `NeckF—J` 双主干全量表（`nc=1`）

| 主干 + Neck | 训练/部署参数 (M) | `BB / Neck / Dec` (M) | 总模块 (`Neck`) | 总 `GFLOPs` (`Neck`) | Neck 降幅 (vs 同主干 Native) | `RW_B1` (MB) | 峰值激活 (MB) | `Rel64` 严格校验 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`R18` + `SlimNative`** | `16.32 / 16.28` | `11.20 / 1.17 / 3.92` | `293 (103)` | `45.82 (4.08)` | `-74.9%` | `585.64` | `12.50` | `8.63e-16` |
| **`R18` + `NeckF (SPC-Neck)`** | `16.13 / 16.04` | `11.20 / 0.93 / 3.92` | `262 (59)` | `44.09 (2.35)` | `-85.6%` | **`79.88`** | `12.50` | `1.91e-15` |
| **`R18` + `NeckG (COSI-Neck)`** | `16.14 / 16.05` | `11.20 / 0.94 / 3.92` | `279 (76)` | `44.05 (2.31)` | `-85.8%` | `111.52` | `12.50` | `1.93e-15` |
| **`R18` + `NeckH (PALP-Neck)`** | `16.07 / 16.00` | `11.20 / 0.89 / 3.92` | **`260 (57)`** | `44.01 (2.27)` | `-86.0%` | `87.50` | `12.50` | `2.47e-15` |
| **`R18` + `NeckI (SMEC-Neck)`** | `15.73 /` **`15.72`** | `11.20 /` **`0.61`** `/ 3.92` | `278 (75)` | **`43.57 (1.83)`** | **`-88.8%`** | `99.02` | `12.50` | `2.10e-15` |
| **`R18` + `NeckJ (HF-RepNeck)`** | `16.00 / 15.84` | `11.20 / 0.72 / 3.92` | `269 (66)` | `43.95 (2.21)` | `-86.4%` | `100.20` | `12.50` | `1.20e-15` |
| **`HR` + `SlimNative`** | `7.92 / 7.86` | `2.86 / 1.09 / 3.92` | `625 (103)` | `46.12 (3.82)` | `-69.7%` | `581.71` | `12.50` | `1.98e-15` |
| **`HR` + `NeckF (SPC-Neck)`** | `7.72 / 7.62` | `2.86 / 0.84 / 3.92` | `594 (59)` | `44.39 (2.08)` | `-83.5%` | **`75.95`** | `12.50` | `2.30e-15` |
| **`HR` + `NeckG (COSI-Neck)`** | `7.73 / 7.64` | `2.86 / 0.86 / 3.92` | `611 (76)` | `44.35 (2.05)` | `-83.7%` | `107.59` | `12.50` | `2.73e-15` |
| **`HR` + `NeckH (PALP-Neck)`** | `7.66 / 7.58` | `2.86 / 0.81 / 3.92` | **`592 (57)`** | `44.32 (2.01)` | `-84.0%` | `83.57` | `12.50` | `2.79e-15` |
| **`HR` + `NeckI (SMEC-Neck)`** | `7.32 /` **`7.30`** | `2.86 /` **`0.52`** `/ 3.92` | `610 (75)` | **`43.87 (1.56)`** | **`-87.6%`** | `95.09` | `12.50` | `4.48e-15` |
| **`HR` + `NeckJ (HF-RepNeck)`** | `7.60 / 7.42` | `2.86 / 0.64 / 3.92` | `601 (66)` | `44.25 (1.95)` | `-84.5%` | `96.26` | `12.50` | `2.51e-15` |

### 1.3 COCO-80 通用检测标准口径下的 `HRNetStarFast + NeckF—J`（`nc=80`）

| 模型配置 (`nc=80`) | 输出 Shape | 训练/部署参数 (M) | Decoder 参数 (M) | 总 `GFLOPs` (`Neck`) | `Rel64` |
|---|---|---:|---:|---:|---:|
| `Imp1_HR_SlimNative_nc80` | `(1, 300, 84)` | `8.02 / 7.96` | `4.02` | `46.47 (3.82)` | `2.68e-15` |
| `Imp1_HR_NeckF_SPCDAG_nc80` | `(1, 300, 84)` | `7.82 / 7.72` | `4.02` | `44.74 (2.08)` | `2.30e-15` |
| `Imp1_HR_NeckG_COSIPyramid_nc80` | `(1, 300, 84)` | `7.83 / 7.74` | `4.02` | `44.71 (2.05)` | `2.73e-15` |
| `Imp1_HR_NeckH_PALPPyramid_nc80` | `(1, 300, 84)` | `7.76 / 7.68` | `4.02` | `44.67 (2.01)` | `2.79e-15` |
| `Imp1_HR_NeckI_StarMatchedSNR_nc80` | `(1, 300, 84)` | `7.42 / 7.40` | `4.02` | `44.22 (1.56)` | `4.48e-15` |
| `Imp1_HR_NeckJ_HFRepNeck_nc80` | `(1, 300, 84)` | `7.70 / 7.52` | `4.02` | `44.60 (1.95)` | `2.51e-15` |

---

## 二、42.31 GFLOPs 固有物理下界数学证明与“理想目标”联合轻量路径

依据 9.1 节实验隔离原则（冻结 `HRNetStarFast` 与 `RTDETRDecoder` 结构不变），全模型计算量和参数满足严格可加分解：
$$\text{Params}_{\text{total}} = \underbrace{2.859\text{M}}_{\text{HRNetStarFast}} + \text{Params}_{\text{Neck}} + \underbrace{3.918\text{M}}_{\text{Decoder }(nc=1)} \ge \mathbf{6.78\text{M}}$$
$$\text{GFLOPs}_{\text{total}} = \underbrace{34.30}_{\text{HRNetStarFast}} + \text{GFLOPs}_{\text{Neck}} + \underbrace{8.01}_{\text{Decoder }(nc=1)} \ge \mathbf{42.31\text{ GFLOPs}} \quad (nc=80:\ 42.66\text{ GFLOPs})$$

由此得出两项严格工程结论：
1. **阶段目标全部达标（`≤ 8.8M` 参数、`≤ 45.0 GFLOPs`、`Neck ≤ 2.2 GFLOPs`）**：
   - `Exp27` 为 `10.52M / 54.89 GFLOPs`，即使最极端的 `Neck E` 也仍为 `8.72M / 49.03 GFLOPs`（Neck `6.73`）；而即便把原生 CCFM 简单缩宽至 128 维（`Imp1_HR_SlimNative`），总计算量仍高达 **`46.12 GFLOPs`**（Neck `3.82`），依然无法触达 `45.0` 线。
   - **全部五个创新方案 `NeckF—J` 将 Neck 压缩至 `1.56–2.08 GFLOPs`（`0.52–0.86M` 参数），使总网稳步跨入 `7.30–7.64M` 参数与 `43.87–44.39 GFLOPs` 区间，100% 达成甚至超越阶段压缩指标。**
2. **理想目标（`< 40 GFLOPs`）的数学可达路径**：
   - 在 34.30 GFLOPs 主干 + 8.01 GFLOPs 解码器不变的前提下，即便 Neck 退化为 `0 GFLOPs` 也绝无可能低于 `42.31 GFLOPs`。
   - 从 [verify_out.txt](file:///C:/Users/shun/.gemini/antigravity/brain/a7cea4d6-e194-443e-8406-002c539e1581/scratch/verify_out.txt) 可见，项目内已有更轻量的并行主干 `Exp12` (`StarHRBalancedBackbone`)：其 Backbone + Decoder 合计仅 `1.93 + 3.92 = 5.85M` 参数、`41.82 - 12.59 = 29.23 GFLOPs`（其中 Backbone 占 **`21.22 GFLOPs`**）。
   - 若未来作为联合系统消融将 `NeckF—J`（`1.56–2.08 GFLOPs`）与 `Exp12` 主干联用，按各阶段独立 GFLOPs 叠加推算（**未经单独脚本联合实跑的算术推算值**），总参数可进一步降至 **`~6.37–6.71M`**、总计算量降至 **`~30.79–31.31 GFLOPs`**（显著突破 `< 40 GFLOPs` 理想线）。

---

## 三、硬件访存、模块碎片数与 GPU Roofline 瓶颈改进对比

```mermaid
flowchart LR
    subgraph Roof["从 Launch-Bound & HBM-Bound 向高效稠密流收敛"]
        direction TB
        E27["Exp27 (Native CCFM)<br/>Neck模块: 94 (总619)<br/>RW_B1: 633.37 MB<br/>峰值激活: 25.00 MB<br/>含 AIFI CPU-H2D 停顿"] --> NeckF_J["NeckF—J 新设计体系<br/>Neck模块: 57—76 (总592—611)<br/>RW_B1: 75.95—107.59 MB (-83%至-88%)<br/>峰值激活: 12.50 MB (-50%)<br/>含缓存 AIFI / 0-Concat / 单卷积坍缩"]
    end
```

1. **`Concat(512)` 与显存带宽解放**：`Exp27` 的 `RW_B1 = 633.37 MB` 和 `25.00 MB` 单算子激活峰值全部被 `NeckF—J` 削减至 **`75.95—107.59 MB`**（降低 **`83.0%—88.0%`**）和 **`12.50 MB`**（减半），极大提升在 `FP16 B16` 批处理下的 HBM 带宽宽裕度。
2. **Kernel 发射数量收敛**：`NeckH (57)`、`NeckF (59)` 与 `NeckJ (66)` 显著低于 `Exp27 (94)`，更远低于正在训练中的 `Neck A (138)` 与 `Neck E (154)`；加之彻底根除 `AIFI` 每前向 CPU-GPU `pos_embed` 同步点，预期将显著改善 `FP32 B1` 的 Launch-Bound 延迟。
3. **静/动态算子硬件分级**：
   - **一级静态纯卷积/转置体系（TensorRT INT8/FP16 最友好）**：`NeckF`、`NeckH`、`NeckJ`（融合后跨尺度空间交互与精炼 100% 坍缩为常规固定权卷积/转置卷积）；
   - **二级纯张量代数流（原生 CUDA 并行、无自定义算子）**：`NeckG`（分群点积归一化）、`NeckI`（跨尺度星式非线性 + 有理 $L_2$ 池化 + 软 SNR 门控）。

---

## 四、RTX 4090 / NVIDIA A30 真实 GPU 延迟与 TensorRT Profiling 实验协议

> 待当前显卡空闲后，可直接使用如下独立 CUDA Profiling 协议测得**真实部署态 PyTorch FP32 (B1)、FP16+AMP (B16) 与 TensorRT Engine FP16 (B1/B16)** 实机吞吐率与端到端延迟（`torch.cuda.Event` 异步计时，`Warmup = 200`, `Timed = 1000`）：

```python
import time
import torch

def benchmark_deploy_gpu(model, imgsz=640, batch=1, fp16=False, warmup=200, iters=1000):
    assert torch.cuda.is_available(), "Run only on free RTX 4090 / A30 GPU node."
    device = torch.device("cuda:0")
    model = model.eval().fuse(verbose=False).to(device)
    x = torch.randn(batch, 3, imgsz, imgsz, device=device, dtype=torch.float16 if fp16 else torch.float32)
    if fp16:
        model = model.half()

    torch.backends.cudnn.benchmark = True
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = model(x)
        torch.cuda.synchronize()
        timings_ms = []
        for _ in range(iters):
            starter.record()
            _ = model(x)
            ender.record()
            torch.cuda.synchronize()
            timings_ms.append(starter.elapsed_time(ender))

    timings_ms.sort()
    p50 = timings_ms[int(0.50 * iters)]
    p95 = timings_ms[int(0.95 * iters)]
    mean_ms = sum(timings_ms) / iters
    fps = (batch * 1000.0) / mean_ms
    return {"mean_ms": mean_ms, "p50_ms": p50, "p95_ms": p95, "fps": fps}
```

### 4.1 强制记录指标清单（写入论文效率对比表）
1. **PyTorch `FP32 Batch=1`**：Latency (`Mean / P50 / P95` ms) 与 FPS（专门检验 `AIFI` 缓存与模块碎片减半对 Launch-Bound 的解决效果）；
2. **PyTorch `FP16 Batch=16`**：吞吐 FPS 与峰值显存 `torch.cuda.max_memory_allocated()`（专门检验 `RW_B1` 减半对 HBM 带宽瓶颈的收益）；
3. **TensorRT 8+/10 `FP16` Engine (`trtexec --fp16`)**：Latency (ms) 与 FPS（对比静态算子群 `NeckF/H/J` 与动态算子群 `NeckG/I` 及 `NeckC` `grid_sample` 在工业引擎层面的图融合效率）。
