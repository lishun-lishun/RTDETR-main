# RTDETR Neck Rebuild | N51–N57

## R18 训练

`--backbone r18` 直接接入原版 `rtdetr-r18.yaml` 的 P3、P4、P5，通道分别为 128、256、512。共享层按原版 R18 成对初始化，Decoder 沿用三尺度、256 通道和 300 个查询。N51 保留全部 128 个 P3 通道，较宽的证据分支对照为 `n51_160`。N53 在训练总损失中加入预测辅助项，可用 `n53_control` 和 `--aux-weight 0.0` 做对照。

将套件放到 Linux 仓库根目录。下面的单卡命令依次训练 7 组，沿用 R18_base 的 150 轮、640、batch 8、AdamW、AMP、warmup 3.0、mosaic 1.0、close_mosaic 15 和 seed 0。将两处设备编号设成同一物理卡号。

```bash
python RTDETR_Neck_Rebuild/install.py --apply
for variant in n51 n52 n53 n54 n55 n56 n57; do
  extra=()
  if [[ "$variant" == n52 ]]; then extra=(--diag-n52); fi
  CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Neck_Rebuild/train.py --backbone r18 --variant "$variant" --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 "${extra[@]}" --execute || break
done
```

模型输出在 `runs/neck_rebuild/DUT-Anti-UAV/r18_<variant>_seed0/`。只跑一项时保留循环中的对应编号。

## Exp31 和 Exp32 配置

针对分支 `codex/uav-research-integration`，以 `RTDETR_Exp31_32_Ablation/configs/03_imp1_exp31_hrnetstarfast.yaml`、`04_imp1_exp32_hrnetrepstarfast.yaml` 为父模型。不是历史 Full 模型（不启用 HiLoHaar、InnerNWD）。默认输出 P3/P4/P5 = 256 通道，Decoder [nc,256,300,4,8,3] 不变。四个全重构方案相互独立；不做七模块堆叠。

|编号|机制|默认配置|与历史方案的区别与风险|
|---|---|---|---|
|N51 NFPCF|直接保留原生 P3 36 通道，低维上下文|64+192，双输入64；另96+160|不是普通相加旁路；下游可覆盖其证据，尚需验证|
|N52 CBGF|按样本投影 PAN 冲突梯度|lambda=1；0为同图对照|不同于 W/N10/N15 标量缩放；同任务路径冲突并非已证实|
|N53 PRCF|预测粗尺度可预测成分，只融合残差|64通道，aux=.05|预测器单独监督；相比 SumDiff/正交融合有显式预测目标；残差并不等价于互信息|
|N54 NMP|36/72/144 原生宽度相邻尺度同步消息传递|一轮；144ch AIFI|区别于 N18 P4 hub、N20 先上后下；与 HRNet 交换单元有明显亲缘，创新须靠针对性消融|
|N55 LCP|学习32个全局潜在 token，所有尺度读写|64维、4头|区别于空间 GD hub：无固定空间汇聚中心；局部路径保留，但潜在瓶颈可能漏掉微小目标；注意 SDPA 算子耗时|
|N56 DSEP|细节独立向上，语义独立向下，末端按通道组装|64内部、96细节+160语义|N19 双向路径在 F4 合流；这里每一尺度均分离两通路、无输出反馈；相位投影仍可能丢信息|
|N57 LIP|两级预测-更新提升分解，原生旁路|64潜空间|不是 N22 零空间滤波或 N23 插值；提升对在 eval 下可逆，但前后投影、AIFI及整个 Neck 不可称无损|

## 安装与验证

将整个 `RTDETR_Neck_Rebuild/` 放在仓库根目录，与 `ultralytics/` 同级。先 `git status`，不覆盖旧文件。

```bash
python RTDETR_Neck_Rebuild/install.py
python RTDETR_Neck_Rebuild/install.py --apply
python RTDETR_Neck_Rebuild/generate_configs.py
python RTDETR_Neck_Rebuild/tests/test_core.py
python RTDETR_Neck_Rebuild/verify.py --backbone exp31 --variant n54 --device cuda:0
python RTDETR_Neck_Rebuild/verify.py --backbone all --variant all --device cuda:0
```

安装仅在 tasks.py 添加带 sentinel 的 import 与 parser 分支，可 `python RTDETR_Neck_Rebuild/install.py --uninstall --apply` 撤销。若 anchor 已改变，停止并由 Codex 按真实代码调整，不做盲目替换。返回 tuple 通道描述，以避免 fork 中 list-backbone 特殊路径。`NRFeature` 分别选择输出。现有模型不需使用任何新模块。先核对 `git diff`。

`LOCAL_TEST_LOG.txt` 是本交付环境的隔离 CPU 测试，使用明确标注的 Conv/RepC3/AIFI test doubles；不代表真实 fork、GPU、EMA、ONNX 或完整训练验证。实际运行不得使用 `--standalone` 模式替代真实验证。请按 Codex 提示执行完整验收并记录 commit、GPU、Torch/CUDA。注意 N55 的 MHA 不应依赖未覆盖 attention 的 THOP 数值；报告统计口径与 unsupported ops。N52 在 eval 返回两个相同输入，不增加参数，仍需实际测速。

## 训练

默认只打印，追加 `--execute` 才训练。环境使用用户已有 `ultralytics_rtdetr`。CUDA_VISIBLE_DEVICES 和 --device 使用同一个物理卡号。

```bash
CUDA_VISIBLE_DEVICES=2 python RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n54 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 2 --seed 0
CUDA_VISIBLE_DEVICES=2 python RTDETR_Neck_Rebuild/train.py --backbone exp31 --variant n54 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 2 --seed 0 --execute
```

Exp31 与 Exp32 默认使用 `exp31_legacy`。训练 150 轮、640 输入、batch 8、AdamW、AMP、seed 0、warmup 5.0、mosaic 0.0、close_mosaic 0 和 `deterministic=False`。这两种骨干的新实验保存在 `runs/neck_rebuild_exp31_legacy/`，历史实验保留原路径。`trainer.py` 复制父模型所有映射共享层的初始化，包括 backbone 与 decoder；新形状层独立初始化。N53 不更改 matcher 和原始 DETR criterion，仅在模型 loss 外加辅助预测项，训练目标确实改变，因此需对照 `n53_control`（相同预测器监督但融合原始粗特征）以及 aux=0 机制对照。验证阶段不加入辅助项。N53 的三项既有 loss 日志保持原样；Codex 需独立记录 aux 数值，避免将总 loss 与其他模型直接作数值比较。

Exp31 与 Exp32 各有 11 份 YAML（n51、n51_96、n51_control、n52、n52_control、n53、n53_control、n54、n55、n56、n57）。Exp31 与 Exp32 输出 `runs/neck_rebuild_exp31_legacy/<dataset>/<backbone>_<variant>_seed<seed>/`，可用 `--resume` 恢复同配方的检查点。

## 评估与测速

```bash
python RTDETR_Neck_Rebuild/evaluate.py --weights runs/neck_rebuild_exp31_legacy/DUT-Anti-UAV/exp31_n54_seed0/weights/best.pt --data dataset/DUT-Anti-UAV.yaml --device 0 --output runs/neck_rebuild/exp31_n54_val.json
python RTDETR_Neck_Rebuild/benchmark.py --parent /path/to/parent/best.pt --candidate /path/to/candidate/best.pt --device cuda:0 --batch 1 --precision fp16
```

`evaluate.py` 提供原生指标基本入口。正式论文使用项目现有统一评测器的同一 COCO 协议补齐 AP_small/AP_medium/AP_large、AP75/85/90、AR、F1 及按短边分组的候选覆盖/排序数据，不把 COCO 面积分组与 resize 后短边分组混用。测试集须在结构冻结之后才评测。

## 参考依据（用于动机，不声称这些论文已验证本方案）
- HRNet: https://arxiv.org/abs/1908.07919
- Perceiver: https://proceedings.mlr.press/v139/jaegle21a.html
- PCGrad: https://arxiv.org/abs/2001.06782
- STRUAV-DETR: https://ieeexplore.ieee.org/abstract/document/11684786/
- UAV-DETR (Anti-Drone): https://arxiv.org/abs/2603.22841
- CME-DETR: https://www.sciencedirect.com/science/article/pii/S0262885626003197
- FBAD-DETR: https://www.sciencedirect.com/science/article/abs/pii/S1568494626014444

研究假设及名称均暂定，需检索相近结构、实验验证后再写论文创新声明。未提交任何远程仓库改动。
