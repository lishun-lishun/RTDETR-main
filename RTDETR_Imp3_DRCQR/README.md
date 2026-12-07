# RTDETR_Imp3_DRCQR: 第三创新点（动态区间亚像素精修与跨注意力解耦查询救援）

完全独立隔离包（零侵入原仓库源码），部署态 `net.fuse()` 后 **`+0.00 M` 参数、`+0.00 GFLOPs`、`+0.00 ms` 推理延迟**。

## 1. 预设实验队列（统一保存至 `Final_Lishun_muchuan_model/<Dataset>/<ModelName>/`）

| 编号与目录名 | 母体结构 | 自动匹配配方 (`--recipe auto`) | 说明 |
| --- | --- | --- | --- |
| `01_R18_DRCQR_BaseR18` | `01_baseline_r18.yaml` | `base_r18` (`mosaic=1.0, close_mosaic=15, warmup=3.0, deterministic=True`) | 单 R18 + 第三创新点（开启 Base_R18 精度提升参数） |
| `01b_R18_DRCQR_Legacy` | `01_baseline_r18.yaml` | `exp31_legacy` (`mosaic=0.0, close_mosaic=0, warmup=5.0, deterministic=False`) | 单 R18 + 第三创新点（1:1 同配方对齐 21 模型表 `01_Baseline_R18`） |
| `02_HRNet_DRCQR` | `02_baseline_hrnet.yaml` | `exp31_legacy` | 单 HRNetV2-W18 + 第三创新点 |
| `03_Exp31_DRCQR` | `03_imp1_exp31_hrnetstarfast.yaml` | `exp31_legacy` | `31` (`HRNetStarFast`) + 第三创新点 |
| `04_Exp32_DRCQR` | `04_imp1_exp32_hrnetrepstarfast.yaml` | `exp31_legacy` | `32` (`HRNetRepStarFast`) + 第三创新点 |
| `05_Exp31_N51_DRCQR` | `exp31_n51.yaml` | `exp31_legacy` | `31 + N51 (NFPCF)` + 第三创新点（10.28M 精度档） |
| `06_Exp32_N51_DRCQR` | `exp32_n51.yaml` | `exp31_legacy` | `32 + N51 (NFPCF)` + 第三创新点（10.28M 精度档主推） |
| `07_Exp32_N55_DRCQR` | `exp32_n55.yaml` | `exp31_legacy` | `32 + N55 (LCP)` + 第三创新点（7.04M 极速档主推） |
| `08_Exp31_N55_DRCQR` | `exp31_n55.yaml` | `exp31_legacy` | `31 + N55 (LCP)` + 第三创新点（7.04M 极速档） |
| `09_Exp31_N57_DRCQR` | `exp31_n57.yaml` | `exp31_legacy` | `31 + N57 (LIP)` + 第三创新点（7.05M 提升金字塔） |
| `10_Exp32_N57_DRCQR` | `exp32_n57.yaml` | `exp31_legacy` | `32 + N57 (LIP)` + 第三创新点（7.05M 提升金字塔） |
| `11_Exp31_N53_DRCQR` | `exp31_n53.yaml` | `exp31_legacy` | `31 + N53 (PRCF)` + 第三创新点（10.43M 高召回档） |
| `12_Exp32_N53_DRCQR` | `exp32_n53.yaml` | `exp31_legacy` | `32 + N53 (PRCF)` + 第三创新点 |
| `13_Exp32_N52_DRCQR` | `exp32_n52.yaml` | `exp31_legacy` | `32 + N52 (CBGF)` + 第三创新点（10.52M 冲突梯度投影） |
| `14_Exp31_N52_DRCQR` | `exp31_n52.yaml` | `exp31_legacy` | `31 + N52 (CBGF)` + 第三创新点 |

## 2. 8 卡动态队列一键后台启动（自动抢占空闲卡、支持中断自动续训）

```bash
mkdir -p Final_Lishun_muchuan_model && nohup bash RTDETR_Imp3_DRCQR/run_8gpu.sh 0,1,2,3,4,5,6,7 dataset/DUT-Anti-UAV.yaml >> Final_Lishun_muchuan_model/drcqr_master.log 2>&1 </dev/null &
```

若希望仅先跑最核心的 8 个模型（一轮 8 卡直接结束），传入第三个参数 `core8`：
```bash
mkdir -p Final_Lishun_muchuan_model && nohup bash RTDETR_Imp3_DRCQR/run_8gpu.sh 0,1,2,3,4,5,6,7 dataset/DUT-Anti-UAV.yaml core8 >> Final_Lishun_muchuan_model/drcqr_master.log 2>&1 </dev/null &
```

## 3. 单空卡标准 11 列 + AP50..AP95 测试集统一评测

```bash
CUDA_VISIBLE_DEVICES=0 python -u RTDETR_Imp3_DRCQR/eval_drcqr.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --save-root Final_Lishun_muchuan_model --split test --device 0
```
