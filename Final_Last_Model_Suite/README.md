# Final_Last_Model 9-Experiment Full Ablation Suite (DUT-Anti-UAV)

Locks all 9 full-factorial ablation experiments to the exact original `exp31_legacy` recipe (`epochs=150, patience=0, batch=8, imgsz=640, AdamW, lr0=0.0001, lrf=0.1, momentum=0.9, weight_decay=0.0001, warmup_epochs=5.0, cos_lr=True, amp=True, mosaic=0.0, close_mosaic=0, mixup=0.0, copy_paste=0.0, seed=0, deterministic=False, workers=8, plots=True, pretrained=False`) and saves all checkpoints, training logs, and evaluation summaries strictly under `Final_Last_Model/DUT-Anti-UAV/`.

## 9 Experiments & Exact Repository Pairing
1. `01_Baseline_R18`: `ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml` (`RTDETRTrainer`)
2. `02_Baseline_HRNet`: `RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml` (`RTDETRTrainer`)
3. `03_Imp1_Exp32_HRNetRepStarFast`: `RTDETR_Exp31_32_Ablation/configs/04_imp1_exp32_hrnetrepstarfast.yaml` (`RTDETRTrainer`)
4. `04_Imp2_R18_NeckN55`: `rtdetr_neck_v17/configs/r18_neck_n55_latent_context.yaml` (`PyramidTrainer` via `paired_head: {4: 18}`)
5. `05_Imp3_R18_AmbiguityCost`: `rtdetr_imp3_v3/configs/r18_ambiguity_cost.yaml` (`Imp3V3Criterion(mode='ambiguity_cost')`)
6. `06_Imp1_Imp2_Exp32_NeckN55`: `RTDETR_Neck_Rebuild/configs/exp32_n55.yaml` (`RebuildTrainer` via `nr_pair`)
7. `07_Imp1_Imp3_Exp32_AmbiguityCost`: `03_Imp1` + `imp3_v3: ambiguity_cost` (`Imp3V3Criterion(mode='ambiguity_cost')`)
8. `08_Imp2_Imp3_R18_NeckN55_AmbiguityCost`: `04_Imp2` + `imp3_v3: ambiguity_cost` (`PyramidTrainer` + `Imp3V3Criterion(mode='ambiguity_cost')`)
9. `09_Final_Ours_Full_Exp32_NeckN55_AmbiguityCost`: `06_Imp1_Imp2` + `imp3_v3: ambiguity_cost` (`RebuildTrainer` + `Imp3V3Criterion(mode='ambiguity_cost')`)

## Usage
```bash
# 1. Generate 9 YAMLs & run forward + fuse + init_criterion + 1-batch backward smoke test
python Final_Last_Model_Suite/prepare_configs.py --smoke

# 2. Launch multi-GPU queue training (all outputs & logs saved under Final_Last_Model/DUT-Anti-UAV/)
mkdir -p Final_Last_Model/DUT-Anti-UAV && nohup env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 python -u Final_Last_Model_Suite/train_9exp.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --gpus 0,1,2,3 --execute > Final_Last_Model/DUT-Anti-UAV/_master_train.log 2>&1 </dev/null &

# 3. Clean single-GPU evaluation (results saved under Final_Last_Model/DUT-Anti-UAV/_eval_summary/)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 python -u Final_Last_Model_Suite/eval_9exp.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --force
```
