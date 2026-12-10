# Exp32 + HiLoHaar + Imp3V3_AmbiguityCost Suite (DUT-Anti-UAV)

## 包含实验
- **主目标**：`09_Full_Exp32_HiLoHaar_AmbiguityCost`（`06_Imp1_Imp2_Exp32_HiLoHaar` + `imp3_v3: ambiguity_cost`，`9.87M / 53.44G`，0 推理开销）
- **可选配套消融行（加 `--all3` 同时跑）**：
  - `07b_Imp1_Imp3_Exp32_AmbiguityCost`（`03_Imp1_Exp32_Backbone` + `imp3_v3: ambiguity_cost`）
  - `05b_Imp3_HRNet_AmbiguityCost`（`02_Baseline_HRNet` + `imp3_v3: ambiguity_cost`）

## 运行步骤
```bash
unzip -o Exp32_HiLoHaar_AmbiguityCost_Package.zip -d .
python Exp32_HiLoHaar_AmbiguityCost_Suite/prepare_configs.py --smoke

# 仅跑 09（单卡）
python Exp32_HiLoHaar_AmbiguityCost_Suite/train_queue.py --gpus 0 --execute

# 或多卡同时补齐 09 + 07b + 05b 形成完整 AmbiguityCost 消融表
python Exp32_HiLoHaar_AmbiguityCost_Suite/train_queue.py --gpus 0,1,2 --all3 --execute

# 空闲单卡统一评测对比
CUDA_VISIBLE_DEVICES=3 python Exp32_HiLoHaar_AmbiguityCost_Suite/eval_combined.py
```
