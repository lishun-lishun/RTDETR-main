# AutoPath-L2 Suite (V1 + V2 + V3 三代递进对照)

## 六组对照实验（均锁定 `exp31_legacy` 超参，Neck/Head 100% 与原版一致）
- **V1（保留原版基线搜索）**：`01_AutoPathL2_Exp32`、`02_AutoPathL2_HRNet`
- **V2（保留 5 大工程改进版）**：`03_AutoPathL2V2_Exp32`、`04_AutoPathL2V2_HRNet`
- **V3（信息需求驱动自适应拓扑版）**：`05_AutoPathL2V3_Exp32`、`06_AutoPathL2V3_HRNet`

## V3 四大核心升级（全部推理期 0.00 ms 开销）
1. **信息价值驱动的节点-路径协同**：追踪训练期节点残差创新度 `info_ema = ||B(x)-x|| / ||x||` 与路径非冗余度 `novelty_ema = 1 - |cos(op(f_j), f_i)|`，按信息权重计算分支供给度 $I_j$，高价值浅层节点与非冗余跨尺度路径自动获得保护。
2. **目标感知高分辨率细节保真（GT 框前景/背景 SCR）**：利用训练批次的真实无人机标注框构造 `P3 (80×80)` 膨胀前景掩码 $M_{\text{fg}}$ 与背景掩码 $M_{\text{bg}}$，定向保住微小无人机高频空间细节并抑制复杂背景无效高频杂波。
3. **整网级边际真实延迟 LUT**：在融合后的完整 Backbone 内实测剔除各类节点/路径原型后的端到端 FP16 边际延迟 $\Delta T = T_{\text{full}} - T_{\text{without}}$，真实反映显存访问与整网执行效率。
4. **自适应收敛冻结 + Train/EMA/Deploy 拓扑严格一致 + `best_frozen.pt` 择优**：基于滑动窗口门控翻转率（`≤2%`）、边际延迟达标和验证 mAP 稳定性自适应触发冻结，实时同步二值拓扑至 `trainer.ema.ema`，并从冻结后微调阶段单独择优保存 `weights/best_frozen.pt`。

## 运行步骤
```bash
unzip -o AutoPath_L2_V1V2V3_Package.zip -d .
python AutoPath_L2_Suite/install.py --apply
python AutoPath_L2_Suite/prepare_configs.py --smoke --device cuda:0

# 按需运行 V3 / V2 / V1 或全部六组（非 DDP 一卡一进程）
python AutoPath_L2_Suite/train_queue.py --gpus 0,1 --only v3 --execute
python AutoPath_L2_Suite/train_queue.py --gpus 0,1,2,3 --only all --execute

# 空闲单卡统一评测 + 配对纯 FP16/FP32 测速（自动优先测 V3 的 best_frozen.pt）
CUDA_VISIBLE_DEVICES=0 python AutoPath_L2_Suite/eval_autopath.py
```
