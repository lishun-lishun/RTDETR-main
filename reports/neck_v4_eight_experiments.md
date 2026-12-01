# Neck V4: eight DUT-Anti-UAV training experiments

The four Neck candidates are separate hypotheses, each with an R18 and an Imp1 (HRNetStarFast) YAML. The Backbone, AIFI settings, Decoder, Loss and 300 queries are unchanged. These are not four validated paper contributions.

| Candidate | Neck mechanism | R18 key | Imp1 key |
| --- | --- | --- | --- |
| O | P3/P4 peak contrast added before P5 AIFI; direct P3 boundary residual | `R18_NeckO_HiResPeakAIFI` | `Imp1_NeckO_HiResPeakAIFI` |
| P | Center-surround contrast and Star interaction refine F3/F4/F5 | `R18_NeckP_DoGStarCCFM` | `Imp1_NeckP_DoGStarCCFM` |
| Q | Nearest plus subpixel upsampling and bidirectional pixel shuffle alignment | `R18_NeckQ_SubPixelBiAlign` | `Imp1_NeckQ_SubPixelBiAlign` |
| R | Three-scale gather hub and coordinate cross-hair injection | `R18_NeckR_CoordAxialGD` | `Imp1_NeckR_CoordAxialGD` |

All eight YAMLs parsed and passed the repository's local structural smoke test on an RTX 5060 Ti. The check exercised 640 forward, FP64 pre-decoder fusion, AMP forward/backward and empty-GT, plus train CLI dry-runs. It did not run full training or measure AP. Conv-BN folding does not remove each candidate's active pooling, shuffle or gating operations at inference.

The local sequential FP16 batch-16 throughput diagnostic was slower than each corresponding native Neck baseline for all eight candidates. R18 baseline was 4.13 ms/image; O/P/Q/R were 4.38/4.60/4.36/4.39. Imp1 baseline was 8.13 ms/image; O/P/Q/R were 8.31/8.58/8.34/8.61. This Windows 5060 Ti timing is not an RTX 4090 acceptance result. If 4090 measurements confirm a slowdown, the affected candidate fails the stated speed constraint even if AP improves.

From the repository root on the Linux server, each command uses one selected physical GPU. `CUDA_VISIBLE_DEVICES=N` remaps that GPU to logical `--device 0`. All eight commands use the same DUT dataset YAML with separate `val` and `test` splits. `--micro-batch 8` is a compatibility argument in this trainer; active batch size is `--batch 8`.

```bash
CUDA_VISIBLE_DEVICES=0 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckO_HiResPeakAIFI --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=1 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckO_HiResPeakAIFI --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=2 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckP_DoGStarCCFM --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=3 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckP_DoGStarCCFM --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=4 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckQ_SubPixelBiAlign --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=5 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckQ_SubPixelBiAlign --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=6 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model R18_NeckR_CoordAxialGD --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=7 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --model Imp1_NeckR_CoordAxialGD --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
```

The script's common recipe is AdamW, `lr0=1e-4`, `lrf=0.1`, five warmup epochs, cosine schedule, AMP and mosaic=0. Results are saved under `final_model/DUT-Anti-UAV/<model key>/`. Existing baseline runs can be used for comparison only if their data split, training recipe, epoch count and code version match these experiments. Select candidates on Val; evaluate Test once after selection.
