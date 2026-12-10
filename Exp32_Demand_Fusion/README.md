# Exp32_Demand_Fusion — Backbone feature exchange suite

## 1. Scope and source basis

Independent implementation for `lishun-lishun/RTDETR-main`, branch `codex/uav-research-integration`, read from GitHub. Source files inspected:

- `ultralytics/nn/modules/hrnet_lite_suite.py` (blob `f4170050c8cf8a115054290efc5447b0b588d2ec`): `_HighResolutionModule.branches`, `fuse_layers`, `forward`, `BaseHRNetV2W18.forward`, deploy conversion.
- `ultralytics/nn/modules/exp28_plus.py` (blob `5cfcfd0d9df8377fcd6f5b62f9f330bcb72dc04f`): actual `HRNetRepStarFast` parent.
- `ultralytics/nn/tasks.py` (blob `8706b3200cd72625f9be82a192df753433a366a9`): native multi-output parser branch, `RTDETRDetectionModel.loss`, recursive `switch_to_deploy`.
- `RTDETR_Exp31_32_Ablation/configs/02_baseline_hrnet.yaml` and `04_imp1_exp32_hrnetrepstarfast.yaml`: exact full/slim Native Neck sources.
- `Exp32_Spatial_Backbone/train.py`, `paired_trainer.py`, `prepare_configs.py`, and actual `ultralytics/engine/trainer.py` for recipe, paired initialization and training contract.

Source links: https://github.com/lishun-lishun/RTDETR-main/tree/codex/uav-research-integration . No existing repository files have been modified remotely. `install.py --apply` performs a small, explicit parser registration only. The core new modules replace Stage3/4, not the original classes on disk. The two YAML source snapshots in `snapshots/` are semantically transcribed; `example_configs/` holds 38 examples (19 per neck) for inspection only. They are NOT the live experiment manifest; generate live configs from the current repository before training.

## 2. Controls and experiments

All variants preserve original Stem, Stage1, Stage2, transitions (including Haar P2 Fold), every native branch block and branch widths. Stage3 contains four rounds, three blocks per branch per round (18/36/72 ch). Stage4 contains two rounds, three blocks per branch per round (36/72/144 ch). Outputs at 640: P3 `[B,36,80,80]`, P4 `[B,72,40,40]`, P5 `[B,144,20,20]`. R0 uses the original class, not a reimplementation. Fixed sparse variants remove native edges physically but retain every original branch block and ReLU. Stage2 still has its two original cross-scale edges; transition/fold are not counted as HR fusion edges.

| ID | Stage3 | Stage4 | Mechanism |
|---|---|---|---|
| R0 | native ×4 | native ×2 | original Exp32 |
| R1 | native at round 4 | native ×2 | Stage3 late |
| R2 | native at rounds 2,4 | native ×2 | Stage3 half |
| R3 | native ×4 | native at round 2 | Stage4 late |
| R4 | native at round 4 | native at round 2 | minimal |
| R5 | none | none | no HR fusion in Stage3/4 |
| R6 | native at rounds 2,4 | native at round 2 | same edge budget as L1/L2 |
| D1 | bank mean at round 4 | bank mean at round 2 | static bank control |
| D2 | query at round 4 | query at round 2 | spatial demand weighting |
| D3 | query+null at round 4 | query+null at round 2 | reject unnecessary information |
| D4 | query+null at rounds 2,4 | query+null at round 2 | more exchange |
| D5 | query+null at round 4 | native ×2 | localize change to Stage3 |
| L1 | retain 8 of 16 | retain 4 of 8 | learned hard budget, no cost penalty |
| L2 | retain 8 of 16 | retain 4 of 8 | cost-aware learning |
| L3 | retain 4 of 16 | retain 2 of 8 | tighter cost-aware budget |
| C1 | full refresh every round | full refresh every round | shared mapper control |
| C2 | refresh 1,3, hold 2,4 | refresh 1, hold 2 | stale cache control |
| C3 | refresh 1,3; delta 2,4 | refresh 1; delta 2 | low-rank increment |
| C4 | refresh 1; delta 2,3,4 | refresh 1; delta 2 | accumulation/drift stress test |

One-based round numbers above; Python specs use zero-based. R0–R6 native edge counts, including Stage2: 26,14,18,22,10,2,14. L1/L2 retain 14, L3 retains 8 at deployment. DSFB/CFUR remove original Stage3/4 edges, but have their own encode/read ops and must NOT be compared using edge count alone.

## 3. DSFB

Anchor at middle resolution: Stage3 80×80, Stage4 40×40. Source map `M_i = E_i(A_i(X_i))`, bank width d=16. High resolution average pool before projection, low resolution project before nearest upsample (linearity commutes with nearest interpolation). Source-specific value encoder, shared query/key 1×1 maps to d_q=8. For receiver i, score `q_i·k_j/sqrt(8)` at each aligned position, excluding self. D3/D4/D5 add one fixed zero-logit, zero-value null source. `R_i = Σ_{j≠i} softmax(s)_j M_j`. Map R_i through a receiver projection and align to the native resolution; `Y_i = ReLU(X_i + tanh(g_i) Read_i(R_i))`. g_i=0.1 initial. D1 simply means other sources. No destructive replacement of X_i. D4 shares bank weights between its two reads. Query scores/softmax calculated FP32 then cast to activation dtype. This is spatially adaptive information selection, not sparse GPU execution. Null is not a physical skip. Cost reduction must come from fewer exchanges and narrower mappings. The bank is new training/deployment computation.

## 4. LSR

Each original candidate (round, receiver, source) has a trainable scalar logit. Stage-local top-k hard mask h has exactly K ones; train with `g = h + (sigmoid(a)-stopgrad(sigmoid(a)))`. Original maps all execute in training and unpruned validation; detection gradients flow into gate logits, active map weights, inactive maps can receive no detection gradient and their BN statistics still update. Initialization slightly favors evenly spaced late rounds, matching R6 for half budgets. This is a biased STE, not an exact derivative of top-k. Optional surrogate `λ Σ softmax(a)_e c_e`, λ=0.02 (L2/L3), c normalized native convolution MAC estimate. Not measured latency and not an exact expectation of top-k; report as a surrogate only. No extra loss term for L1. Added to total loss by a subclass, not a global loss monkey patch. The native three displayed losses are unchanged; `routes.jsonl` logs training/EMA route logits and selected edges. Stage-wise exact budgets do not enforce every scale or direction; inspect route coverage and compare R6. Search may stall or favor initial edges; if so, investigate candidate warmup/alternating schedule as a separate version, not hidden change.

Deployment `prune_routes()` removes original conv/BN paths from ModuleLists and deletes logits/edge_cost buffer; `switch_to_deploy()` additionally calls original Conv-BN/RepStar fusion. No runtime routing or masked unused convs after export. Topology selected from checkpoint (normally EMA). Native detection loss retained; inference-only deployed checkpoint NOT suitable for resume. No per-image conditional execution in LSR. Compare full predictions and route mask before/after prune/fuse. Record actual selected path list.

## 5. CFUR

Separate stage-local cache, never between images or batches. Align every source to middle grid A_i before full/low-rank encoding. C1 re-encodes every round. C2 reuses stale bank between keyframes and skips alignment and encoders on hold rounds. C3/C4 update cache by `M_i^t = M_i^{t-1} + U_i V_i (A_i(X_i^t)-A_i(X_i^{t-1}))`, rank r=4. At keyframes use full `E_i(A_i(X_i))`. V and U initialized using leading SVD of each full encoder's weight; both nonzero. Detection loss trains both. Bias cancels for differences. If full shared linear map used in place of UV the update is algebraically exact; rank4 is approximate and may drift, especially C4. No detach of native snapshots in actual train forward; all are local to this forward, no tensor graph kept on modules. Mean of other two cache sources used for residual reads each round (same reader in C1–C4). All full-encode/bank read/gain initializations paired across CFUR variants. Fixed keyframe schedule, not input-adaptive execution. A true per-image conditional refresh is deliberately not claimed. Diagnostic `relative_bank_l2` compares memory with current full-encoder output on chosen validation images; no diagnostic overhead in normal inference. No explicit consistency loss in this version. If drift large, consider train-only consistency as a new independent variant.

Source encoding projection MACs at 640 only, assuming d16/r4: Stage3 full each round = 126×16×6400=12.9024M; delta each = 4×(126+3×16)×6400=4.4544M. Stage4 full =252×16×1600=6.4512M; delta=4×(252+48)×1600=1.92M. C1 total 64.512M MAC; C3 total 43.0848M MAC (−33.2% for the source encoding ONLY, not whole backbone). C2 less source compute than C3 but more stale. Delta alignment, subtraction, cache writes, decoder/read cost not included. Measure actual latency.

## 6. Setup and experiment commands

Extract into `RTDETR-main/` (not into `ultralytics/`). Activate existing `ultralytics_rtdetr` env. Run from repo root. `RTHRNET_PRETRAINED` should explicitly point at identical local W18 ImageNet checkpoint, recorded SHA256. Do not use a pretrained detection model.

```bash
python -m Exp32_Demand_Fusion.install
python -m Exp32_Demand_Fusion.install --apply
python -m Exp32_Demand_Fusion.prepare_configs --neck both
python -m Exp32_Demand_Fusion.verify --neck paper_native --exp all --device cuda:0 --imgsz 160 --backward
python -m Exp32_Demand_Fusion.verify --neck paper_native --exp D3 --device cuda:0 --imgsz 640
python -m Exp32_Demand_Fusion.verify --neck paper_native --exp L2 --device cuda:0 --imgsz 640
python -m Exp32_Demand_Fusion.verify --neck paper_native --exp C3 --device cuda:0 --imgsz 640
```

The verify integration script intentionally disables ImageNet download for synthetic smoke tests. Train uses actual W18 weights. Run the standalone CPU operator checks with `python -m Exp32_Demand_Fusion.tests.test_ops`. The verification command above also exercises the actual parser, detection loss, optimizer, EMA update, deployment and checkpoint reload.

Default `paper_native` uses AIFI [1024,8], RepC3 n=3; `slim_exp32` uses [512,8], n=2. Each cohort has own R0; never compare deltas across cohorts. Both have Native GIoU, no HiLoHaar, no InnerNWD. Default recipe exp31_legacy: 150 epochs, batch8, imgsz640, AdamW lr0=1e-4, lrf=.1, momentum=.9, wd=1e-4, warmup5, cosine, AMP, mosaic0, mixup0, deterministic=False, workers8, seed0. Existing trainer's actual warmup implementation is unchanged. Seed-controlled common-weight pairing is not a claim of deterministic training. Source configs and code hashes logged per run.

Dry run (no training):
```bash
python -m Exp32_Demand_Fusion.train --neck paper_native --exp D3 --data dataset/DUT-Anti-UAV.yaml --dataset DUT-Anti-UAV --device 0
```

Actual single GPU runs (explicit --execute):
```bash
python -u -m Exp32_Demand_Fusion.train --neck paper_native --exp R0 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
python -u -m Exp32_Demand_Fusion.train --neck paper_native --exp D3 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 1 --execute
python -u -m Exp32_Demand_Fusion.train --neck paper_native --exp L2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 2 --execute
python -u -m Exp32_Demand_Fusion.train --neck paper_native --exp C3 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 3 --execute
```

Use only free GPUs; do not execute all commands blindly. The suite intentionally lacks auto-queue, auto nohup and auto resume. `--epochs 2` creates a distinct smoke directory, never qualifies for final 150-epoch paper comparison. Run directory: `Final_Exp32_Demand_Fusion/<neck>/<dataset>/<exp>_seed<seed>_e<epochs>/`. If a run directory exists, it refuses to overwrite. Resume support is a Codex integration task with strict checkpoint identity, not implemented here. If dataset resolver falls back, actual paths logged; val and test must differ. SHA of resolved data yaml is not a hash of all image content; for formal experiments record split image/label manifest hash and dataset version too.

Explicit evaluation on val first. Use the exact resolved YAML under the run directory (`_yamls/DUT-Anti-UAV.yaml`). Example with D3:
```bash
RUN=Final_Exp32_Demand_Fusion/paper_native/DUT-Anti-UAV/D3_seed0_e150
python -m Exp32_Demand_Fusion.evaluate --weights "$RUN/weights/best.pt" --data "$RUN/_yamls/DUT-Anti-UAV.yaml" --split val --device 0 --out "$RUN/eval_val.json"
```
Test requires `--split test --frozen-test`, after choosing structure on val. Script rejects mismatching architecture/config/code or incomplete runs unless explicitly using monitor mode for val. Formal e150 compare still requires manual confirmation of completed 150-epoch training and unique split. Eval includes P/R/F1/AP50/AP75/AP50:95 and AP by IoU. Size-bin AP/COCO APsmall, shift stability and center error should be added by Codex using the project's existing evaluator, matching exact transforms and ignored-box semantics. No stale cache or directory scan.

Inference-only export for LSR (or other variants), optional explicit deploy check:
```bash
RUN=Final_Exp32_Demand_Fusion/paper_native/DUT-Anti-UAV/L2_seed0_e150
python -m Exp32_Demand_Fusion.deploy --weights "$RUN/weights/best.pt" --out "$RUN/deploy.pt" --device cuda:0
```

Benchmark explicit checkpoints on same free GPU, alternating order, FP32 b1 and FP16 b1/b16, median and p95 per-image GPU time. `--flops` uses one profiler, if unsupported reports an error (not zero). FLOPs for unsupported ops may be undercounted. End-to-end detection preprocessing/NMS not included.
```bash
BASE=Final_Exp32_Demand_Fusion/paper_native/DUT-Anti-UAV
python -m Exp32_Demand_Fusion.benchmark --weights "$BASE/R0_seed0_e150/weights/best.pt" "$BASE/L2_seed0_e150/weights/best.pt" --device cuda:0 --out "$BASE/r0_l2_bench.json" --flops
python -m Exp32_Demand_Fusion.profile_stages --weights "$BASE/L2_seed0_e150/weights/best.pt" --device cuda:0 --out "$BASE/l2_stage_profile.json"
python -m Exp32_Demand_Fusion.diagnose --weights "$BASE/C3_seed0_e150/weights/best.pt" --image /actual/validation/image.jpg --device cuda:0 --out "$BASE/c3_trace.json"
```
`diagnose.py` image example is a placeholder; replace with actual validation path. It uses direct resize for internal mechanism diagnosis, not AP comparison. Profile hooks run separately from unhooked latency.

## 7. Recommended order and limits

First R0,R1,R2,R3,R4,R5,R6 to establish reduction frontier. Then D1,D2,D3,D4,D5; L1,L2,L3; C1,C2,C3,C4. On compute-limited machine, R0/R4/R6/D3/L2/C1/C2/C3 are a first wave (not complete controls). Run all candidates at fixed training recipe; select on validation. Use 3 seeds for shortlisted methods, compare mean±std and paired seed differences. Predeclare e.g. noninferiority tolerance −0.2 percentage points on AP50:95/AP75; target b1 and b16 latency decrease ≥10%, separately measured. Not a predicted result. If accuracy/speed conflict, report Pareto set. Use same parent Neck across all. Cross dataset DUT/Det-Fly/NPS/TIB after selection.

Known limits: no proof of exact overall information preservation or novel literature priority. DSFB maps at middle grid, may lose useful details in messages, retains original native features. Soft gates do not skip ops. LSR has fixed task-level sparsity, not image-conditioned routing. Inactive candidate map weights may be poorly trained; monitor route stability and coverage. CFUR has fixed schedules and approximate delta, cached tensor memory and read cost could outweigh arithmetic reduction. Use `verify.py` to repeat full-model checks in the target environment.
