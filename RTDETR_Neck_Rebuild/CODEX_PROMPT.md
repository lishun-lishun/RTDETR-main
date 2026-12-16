# Codex 实施任务：Exp31/Exp32 七种 Neck，含四种完整重构

你是熟悉 PyTorch、Ultralytics RT-DETR、HRNet、结构重参数化及目标检测科研实验的工程师。当前仓库 `lishun-lishun/RTDETR-main`，分支 `codex/uav-research-integration`。我已提供 `RTDETR_Neck_Rebuild/` 的完整初始代码。你的任务不是再给一份方案，而是基于真实仓库落实、验证、整理七种独立可插拔 Neck。不要只写文档或空壳。

## 1. 先审计，不破坏现有成果

读取 `PROJECT_HANDOFF_ZH.md`、`reports/neck_v4_dut_diagnosis.md`、`RTDETR_Exp31_32_Ablation/README.md`、03/04 纯骨干 YAML、07/08 历史 Full YAML、`ultralytics/nn/modules/exp6_speed.py`、`hrnet_lite_suite.py`、Exp32 RepStarFastBlock 源码、`ultralytics/nn/tasks.py`、原生 Decoder/criterion、`train_8exp.py` 与现有统一评测器。盘点 A–Z、N1–N50 的真实结果及服务器可见的日志，缺失标记 unknown，不把未训练视为失败。保存 git HEAD、git status、数据 YAML、训练口径、GPU/CUDA/Torch。若实际父配置变化，报告差异再更新生成器。禁止覆盖、删除原模型、权重、实验输出。禁止自动训练150轮，禁止自动推送远程。只允许新增研究目录和最小必要的显式 opt-in parser 注册、独立训练/评测入口；不改变旧模型行为。

## 2. 必须实现七种独立结构

N51 NFPCF：P3 原生 36 通道直接保留，输出256；64证据+192上下文与96+160两种预算；P4 先压缩再上采样。保留其余三处 RepC3、AIFI、PAN、Decoder。对照取消直接原生保留、同容量普通融合，报告参数差值。原生切片逐元素等于输入是必测性质。

N52 CBGF：P3 同时进入 Decoder 与 PAN，利用双输出 autograd.Function 在 backward 获取两条路径梯度，按样本计算内积并只移除 PAN 与直达检测梯度冲突的分量。lambda=0 对照必须与普通梯度一致；lambda=1 时负冲突投影后内积约0；正冲突不改；支持 None gradient、FP16/AMP、梯度累积及 DDP 时每 rank 独立的行为说明。eval 不增加参数，不使用持续 hook。新增诊断开关记录余弦相似度分布、负冲突率、两路径范数，日志不保留计算图。

N53 PRCF：P4低分辨率投影，预测器从停止梯度的 P3 下采样预测停止梯度的 P4 投影；检测分支使用 P4 减 detach(pred)，不允许检测 loss 更新预测器。训练 loss 外加辅助预测误差，原始 matcher/criterion 不变。确保 predictor 有梯度、Backbone 不受辅助损失反传、验证不加 aux；`n53_control` 保留相同辅助预测监督但使用原始 P4，另设计 aux=0/普通窄融合对照。记录预测残差能量、目标方差、aux loss，防止特征退化；在没有诊断证据前不能说残差是真正的新信息。任何 cache 在 loss finally 清理，EMA/保存无残留 autograd 图。

N54 NMP：删除原始 CCFM，输入[36,72,144]，在原生通道上进行一次同步相邻有向消息传递。所有节点读上一轮特征，down 先降采样再投影，up 先投影再放大；有界可学习边系数，轻量局部残差，P5 原生通道 AIFI，末端分别投影至256。区别于原 CCFM 串行路径和历史 N18 hub；设无消息/无 AIFI 等对照。

N55 LCP：删除 AIFI 与 CCFM，所有尺度低维投影，读入32个学习潜 token（64维4头），潜空间自注意力，三尺度密集 query 回读，原生局部路径独立保留；位置编码与尺度编码必须正确，禁止在 P3 建立 6400×6400 全注意力。对比无 token、16/32 tokens（必要时），记录 P3 信息损失与实际 SDPA latency。不能只用 THOP 未覆盖算子结果证明 GFLOPs。

N56 DSEP：删除原 CCFM，独立细节向上（PixelUnshuffle+投影，禁止称整个操作无损）与语义向下（低维 AIFI + 上采样），两路直到各输出节点才 concat 96+160；任何合流后的 F3/F4 不允许重新作为上行/下行输入。对比只细节、只语义及普通双向融合，检查高 IoU 定位。与 N19 的 F4 合流再参与图不同。

N57 LIP：删除原始 CCFM，投影至64维，P3/P4、更新后的 P4/P5 做两级 lifting：R=F-a*Up(P(C))，U=C+b*D(R)。保持有界 gain，不在提升加减步骤插入破坏逆映射的激活；输出为原生特征与 R3/R4/AIFI(U5) 的组装。验证每个提升对在 eval FP64 可逆（逆误差<=1e-10），禁止声称整个 Neck 可逆。对比普通残差、去 update、去 predict；检查是否只是重复 HRNet 融合。所有四个全重构方案保持三尺度 256 输出与 Decoder 300 queries/3 layers/8 heads 不变。

## 3. 工程实现与验收

先审计交付的 `modules.py`, `install.py`, `generate_configs.py`, `trainer.py`, `train.py`, `verify.py`, `evaluate.py`, `benchmark.py`。实际 fork 中使用原生 Conv、RepC3、AIFI，不许将 tests 中的 doubles 当生产模块。检查 `parse_model` 返回 tuple 通道、模块索引和 save list，避免触发 list-backbone 特殊路径。先 dry-run 安装，保证幂等、可撤销，最小 diff；生成 Exp31/Exp32 各11份配置，完整核对输出与父配置。确保所有新模块可通过 `RTDETR(yaml)` 构建、训练入口可正常启动，真实训练用 RebuildTrainer；新增必要的可重入、断点续训（含 N53 aux）和 checkpoint 安全加载支持。

依次跑：真实依赖的 core tests；全部22个配置640x640 forward、三个尺度形状，非方形192x256 forward；空GT/单GT/多GT loss及FP32和CUDA AMP backward；验证梯度、无NaN、无漏梯度；同 seed 公共层（backbone、AIFI/CCFM保留部分、decoder）逐张量初始化对齐；真实 EMA checkpoint 保存重载、训练1轮的合成/小样本 smoke、resume；`model.eval().fuse()` 前后特征与预测数值等价，扰动 BN 后再检查，实际使用原生 fuse 逻辑；N52 eval 与原生同图；N57 latent inverse；可行时验证 ONNX 导出（若不支持，说明具体算子/限制，不强行改语义）。每项必须记录结果、失败及原因，不许伪造数据。测试失败时在独立目录内修复，不降低验收标准来掩盖问题。

## 4. 科研评估

优先利用现有纯 Exp31/32 best.pt，诊断 P3 原生信息可恢复性、前景背景可分性、跨尺度 CKA/预测误差、Encoder Top300 初始候选覆盖、最终 Decoder 300框 oracle IoU/最高分 IoU、F3 双路径梯度冲突率。按 resize 后短边 <8、8–16、16–32、>=32 像素分组，并报告 COCO 官方面积分组 AP；背景负样本/误检分开统计。不要把 CKA 相关性直接当作冗余证明；不要把最终候选覆盖当 Encoder Top300。先 DUT Val，结构冻结后才 DUT Test，Det-Fly、NPS-Drones、TIB-Net 泛化。对照父模型使用同一 `exp31_legacy` 配方，batch 8、640、150 轮、AdamW、lr0 0.0001、lrf 0.1、权重衰减 0.0001、余弦调度、AMP、warmup 5.0、mosaic 0.0、close_mosaic 0、seed 0、`deterministic=False` 和 `pretrained=False`。核对已有父模型的 `args.yaml` 与划分，有差异时用同配方重跑配对基线。

目标是精度优先且不显著牺牲实际延迟。每个方案至少报告 AP50/AP75/AP50:95/AP_small、Precision/Recall/F1、params（训练与融合部署分开）、GFLOPs（明确MAC/FLOP口径与 attention 覆盖）、实际 RTX4090 FP16 b1/b16、FP32 b1、峰值显存、p50/p95（若采集逐次延迟）和 paired latency ratio。统一相同输入、预热、同步、设备、版本、fuse、交替测量，区分纯forward与端到端延迟。输出 JSON/CSV/Markdown；首轮 seed0 筛选，保留有明显收益的两至三个结构后用 seed0/1/2 验证；不在 Test 调参。不承诺新方法提升，负结果保留。不要未经我允许启动正式长训练。

## 5. 最终交付

- 完整可插拔代码和配置，带说明与真实测试日志。
- 每项结构的数学推导、实际计算图、与 A–Z/N1–N50 最近似方法的差异和 2025–2026 相关论文排重（准确 DOI/arXiv、注明预印本、区分航拍目标与无人机自身检测），不可声称未证实的首次提出。
- 单行 Linux 命令（每项独立、物理卡可选、CUDA_VISIBLE_DEVICES 后使用正确逻辑 device），训练默认 dry-run，正式必须显式 --execute。提供 14 个主实验（两骨干×七方案）和必要对照命令，不自动执行长训练。
- 审计报告：git diff、真实通过项/未通过项、环境限制、待实测项目、所有方案参数与实测复杂度；明确我接下来应该先跑哪些。

先做工程与诊断，再给我建议，不要把“已接入、能前向、能训练、完整训练后有效”混为一谈。
