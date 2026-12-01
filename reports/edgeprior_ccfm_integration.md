# EdgePriorCCFM Neck integration and verification

## Scope and design

The repository already contained `RepEdgePAN` at commit `8abd70c`. Its two semantic gates remain active after fusion. A same-device RTX 5060 Ti diagnostic found its FP16 batch-16 throughput slower than both corresponding native CCFM baselines, so it is retained only as a gated ablation candidate.

`EdgePriorCCFM` replaces the four native RepC3 stages with `RepEdgeC3` and both stride-2 downsamplers with `RepEdgeAntiAliasDown`. Training has asymmetric 1×3/3×1 edge branches and an average-pooling branch. `convert_to_deploy()` folds them into standard 3×3 convolutions. Native Concat, AIFI, P3/P4/P5 decoder inputs, decoder layers, 300 queries, backbone and loss remain unchanged. The `EdgePriorCCFM96` control narrows the internal RepC3 hidden width from 128 to 96 channels while keeping each stage's 256-channel output. Both backbone pairings have separate YAMLs.

The new downsampler has its own YAML symbol, `RepEdgeAntiAliasDown`. The historical Neck V2 `RepAntiAliasDown` registration is restored; a legacy alias inside the RepEdgePAN module permits old pickled class paths to load. Odd feature sizes are padded consistently before the training branches and the deployed convolution.

## Local verification (not paper accuracy)

Hardware: NVIDIA RTX 5060 Ti, PyTorch 2.7.0+cu128. The target RTX 4090 and all training datasets were unavailable locally. No training or AP evaluation was run.

`python rtdetr_neck_innovations/verify_repedge_pan.py --variant edgeprior96 --skip-speed` passed YAML parsing for `nc=1/80`, 640×640 forward and fused output shape, FP16 AMP backward with empty and multiple GT, finite gradients, EMA deepcopy and `torch.save`/`torch.load` output equality, training CLI dry-runs, and no residual pre-decoder BatchNorm after `model.fuse()`. Unit FP64 max absolute differences were at most `5.773e-15` for the new downsampler (including odd spatial dimensions). Full pre-decoder FP64 fusion max absolute differences were `7.105e-15` (R18) and `1.892e-10` (Imp1), below `1e-4`.

| Model | Fused params (M) | GFLOPs at 640 | FP16 b16 ms/image | FP32 b1 ms/image |
| --- | ---: | ---: | ---: | ---: |
| Native R18 | 19.87 | 58.01 | 4.11 | 14.68 |
| R18 + EdgePriorCCFM96 | 18.93 | 53.32 | 3.91 | 12.97 |
| Native Imp1 | 10.52 | 54.89 | 8.11 | 23.38 |
| Imp1 + EdgePriorCCFM96 | 9.84 | 51.49 | 7.98 | 23.24 |

These are one serial, same-card diagnostic using 20 warmups and the median of three 40-iteration blocks. FP16 b16 is throughput time divided by 16, not single-image latency. A repeat measured R18 FP32 b1 at 25.25 ms (baseline) versus 29.24 ms (candidate), and Imp1 baseline FP32 b1 at 55.44 ms versus 22.77 ms in the candidate. The large run-to-run drift makes the local FP32 speed result inconclusive: one run passed the speed gate and one failed. A subsequent interleaved paired benchmark found stable FP16 b16 candidate/baseline ratios of `0.959` (R18) and `0.988` (Imp1), but FP32 b1 ratio spreads of `23.9%` and `16.1%`, so it explicitly rejected speed acceptance. The 4090 acceptance check must be repeated under a stable target-card load. The 128-channel `EdgePriorCCFM` has the same fused params and GFLOPs as native CCFM but did not reliably pass the local speed gate. The existing gated `RepEdgePAN` was slower in FP16 b16 on this card.

## Server commands

Run from the repository root. `CUDA_VISIBLE_DEVICES=N` makes the selected physical GPU appear as logical `--device 0` inside the process. Use the same data YAML, image size, training recipe, epoch count and seed for each baseline/candidate pair. Ensure the data YAML has a separate `val` split; the suite's automatic resolver falls back to `test` if no validation directory exists.

```bash
CUDA_VISIBLE_DEVICES=0 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --model Baseline_R18 --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=1 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --model R18_Neck_EdgePriorCCFM96 --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=2 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --model Imp1_Backbone_HRNetStarFast --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
CUDA_VISIBLE_DEVICES=3 python RTDETR_Final_Paper_Suite/train_final_suite.py --dataset DUT-Anti-UAV --model Imp1_Neck_EdgePriorCCFM96 --device 0 --epochs 150 --batch 8 --micro-batch 8 --seed 0 --execute
```

For other datasets, repeat these commands with `--dataset Det-Fly`, `--dataset NPS-Drones`, or `--dataset TIB-Net`. The suite uses identical AdamW, learning rate and augmentation settings across these keys. Run 128-channel `R18_Neck_EdgePriorCCFM` and `Imp1_Neck_EdgePriorCCFM` as capacity controls before attributing a gain to the edge/anti-alias prior.

```bash
CUDA_VISIBLE_DEVICES=0 python rtdetr_neck_innovations/verify_repedge_pan.py --variant edgeprior96
python RTDETR_Final_Paper_Suite/eval_final_suite_8gpu.py --gpus 0 --split val --datasets DUT-Anti-UAV,Det-Fly,NPS-Drones,TIB-Net --models Baseline_R18,R18_Neck_EdgePriorCCFM96,Imp1_Backbone_HRNetStarFast,Imp1_Neck_EdgePriorCCFM96
```

Use `--split test` with the same evaluator only after selecting the method on validation data. Check that all expected rows are present and compare paired runs at the same epoch and seed. Repeat promising candidates with at least three seeds. AP50, AP75, AP50:95 and target-card 4090 speed remain **unverified**; no paper gain or originality claim follows from the integration checks.
