# Exp32 Cooperative Neck — 12 specialized Neck designs

Target fork: `lishun-lishun/RTDETR-main`, `codex/uav-research-integration`, audited commit `505e8b71041aeb5d8945adff89d4494f0903bfe7`. The installer checks exact git blob identities of the existing demand-fusion operators, backbone and slim YAML. It edits only the parser import and class tuple in `ultralytics/nn/tasks.py`; it does not edit the original Demand Fusion implementation or existing weights. Use a separate Git worktree or finish current experiments first. The old evaluator verifies tasks.py hashes, so use the old checkout for old provenance-checked evaluation. Do not commit the installer backup file.

## 1. What is implemented

The registered compound layer `CooperativeBackboneNeck` explicitly executes the original backbone and a replacement Neck, returns exactly three tensors of 256 channels, and reuses the fork's `HRNetFeature` selectors and original `RTDETRDecoder` (256 hidden dim, 300 queries, 4 sampling points, 8 heads, 3 layers). It intentionally does NOT have an attribute named `backbone`, because the fork treats such modules specially in predict. F3/F4/F5 spatial sizes 80/40/20 at input 640. Backbone raw output widths 36/72/144. All variants use the native P5 144→256 Conv-BN (no activation) and AIFI(256,512,8), unless LF0 uses the full unchanged native head. No optional InnerNWD or other losses. Native head CCFM removed for all twelve specialized variants.

| ID | Actual computation | Learned content | Explicit caveat |
|---|---|---|---|
| NR1 | independent 1×1 projections and P5 AIFI | projections/AIFI | essential no-CCFM control, not claimed novel |
| NR2 | encode G5−E5 once at 20², width 32, direct messages to P3/P4 | encoder/read/gains | no PAN; AIFI delta not guaranteed new semantic information |
| NR3 | four adjacent receiver/source residuals in common middle-grid 32ch codes | encoders/predictors/read/gains; stopped-target L1 with weight .02 | prediction residual is candidate complement, not mathematically independent information |
| NL1 | frozen actual L2 topology + 0–2 selected compact compensation edges | bridge enc/read/gain, active backbone weights | plan must derive from actual L2 checkpoint; structural heuristic is provisional |
| NL2 | 24 existing candidate backbone edges + six simultaneous Neck edges, one MAC cap | 30 shared routing logits, candidate mappings/gains | global cost constrained prefix, not optimal knapsack or per-image dynamic routing |
| NL3 | one direct G5→P3 compact 32ch bridge | bridge/gain | full AIFI context, unlike NR2 delta; P4 remains independent |
| ND1 | live Stage4 D3 Q/K weights (including Null), learned log-weight prior + current query | source encoders,Q/K, prior maps, readers, gains | historical demand need not indicate sufficiency; zero-init prior starts as current query only |
| ND2 | P3 + local mean-subtracted context used as query, P4/G5 provide keys and values, Null | Q/K/V/read/gain | local contrast is not a guaranteed foreground mask |
| ND3 | raw 36ch bypass + learned 28ch detail, 192ch query-enriched semantic projection | detail/semantic projections and fine query | structural separation, not proof of statistical disentanglement |
| NC1 | live C3 pre-read cache; 4ch current/cache probes; calibrated reliability; extra AIFI innovation | probes/tau/mixing/read/gain; .02 calibration loss | full oracle encoding only in training |
| NC2 | directly read live C3 pre-read 16ch cache; additional compact AIFI delta | mixing/read/gain, semantic delta projection | cache corresponds to pre-read features, not exact final outputs |
| NC3 | update cache after final residual read with original rank-4 factors; add encoded AIFI delta to M5 | existing delta factors and new read/mix/gains | approximate low-rank update, not exact full encoding |

All source/receiver ordering is `(receiver, source)`; indices 0,1,2 correspond to P3,P4,P5 in Stage4 and Neck. For Stage3 they correspond to P2,P3,P4. No cached activations or global tensor state. D3 and C3 state return helpers reproduce exact source ops and are checked against native forward in tests. Auxiliary losses are collected via a temporary forward hook only inside training loss, always removed in finally. Only detached scalar telemetry persists. ND1, NC1/2/3 require genuine live state; no diagnostic CPU summaries or substitute synthetic memory in production.

### NL2 budget and deployment

Native Stage3/4 candidate map MAC estimates and Neck bridge MAC estimates are measured in the same units at input 640, excluding interpolation, pool, BN, memory access. The hard mask selects a deterministic score-sorted feasible prefix with cumulative cost <= fraction * all candidate MACs (default .5). It may leave unused capacity; this is not an optimal knapsack solver. STE training executes all candidate paths for route gradients. Soft cost term .02*sum(sigmoid(logit)*cost)/cap. In inference, physical deletion of both backbone and Neck maps and removal of router logits/cost buffer occur before fusion. Stage2 unchanged. NL2 is JOINT architecture optimization, not Neck-only ablation. Budget is on candidate maps, not total detector FLOPs. No claim that FPS improves without benchmark.

### NL1 plans

NL1 and `LF0` use exactly the same frozen L2 topology extracted from a completed validation-best L2 `best.pt`, not the trained weights. Fresh paired initialization is used for both. Plan stores checkpoint SHA, source and resolved dataset SHA, Stage3/4 routes, chronological reachability, and compensation edges. Stage3 lineage begins at Stage3 inputs; Stage4 reachability begins at Stage4 inputs; these are topology summaries not actual information sufficiency. Default choice is explicitly marked `structural_heuristic_NOT_VALIDATED`. To validate compensation, generate six single-edge plans with `--edges i:j`, train NL1 for each, and evaluate on val with matched zero-edge NL1 (`--edges none`); compare the final selected Neck to LF0 separately; use `edge_scores.py` to construct score input, then generate a selected plan with `--scores`. Final multi-edge plan itself still needs validation. No use of test for selection. No automatic training queue. LF0 is a matched topology control in addition to original L2-N0, which continues learning routes. No fabricated route plan accepted by training: smoke demo lacks dataset provenance.

### Controls

12 specialized + six cross controls (`L2_NR1,L2_NR2,D3_NR1,D3_NR2,C3_NR1,C3_NR2`) + `LF0` + three mechanism controls `NR3_noaux,ND1_noprior,NC1_noaux` = 22 new configurations. Four existing R0/L2/D3/C3 native Neck models are N0, so total 26 main/control models (additional NL1 probes not included). Do not retrain N0 unless provenance or seed/recipe differs. Compare each to corresponding N0; NL1 specifically to LF0; NL2 report joint optimization separately. NR3/NC1 auxiliary weights .02 are starting values; their noaux controls isolate supervision. ND1 prior initialized zero; no-prior control removes the entire history branch. D3 and C3 cross controls reuse backbone without state extraction.

## 2. Installation (repository root)

Extract folder into RTDETR-main. Keep original experiment directories intact.

```bash
python -m Exp32_Cooperative_Neck.install
python -m Exp32_Cooperative_Neck.install --apply
python -m Exp32_Cooperative_Neck.prepare_configs --exp all
python -m Exp32_Cooperative_Neck.tests.test_ops
python -m Exp32_Cooperative_Neck.tests.test_composition_stub --upstream-ops Exp32_Demand_Fusion/ops.py
python -m Exp32_Cooperative_Neck.verify --exp all --device cuda:0 --imgsz 160 --backward
```

Generation without a real L2 plan skips NL1/LF0 (20 generated configurations); verify all can test their synthetic topology, never a formal experiment. Test on a free GPU only. For actual resolution also run `verify --exp NR2/ND1/NL2/NC3 --imgsz 640` individually (choose one ID, not slash expression). Installation is reversible via `install --uninstall --apply`, but use separate checkouts for old and new models. Source mismatch is a hard failure, not permission to blindly update expected hashes. Review changed source.

### Formal NL1 plan

```bash
python -m Exp32_Cooperative_Neck.plans --weights Final_Exp32_Demand_Fusion/slim_exp32/DUT-Anti-UAV/L2_seed0_e150/weights/best.pt --out Exp32_Cooperative_Neck/configs/l2_plan.json
python -m Exp32_Cooperative_Neck.prepare_configs --exp all --plan Exp32_Cooperative_Neck/configs/l2_plan.json
```

`--edges 0:2` is a P5→P3 candidate, `--edges 1:0` P3→P4. Six possible single-edge plans: 0:1,0:2,1:0,1:2,2:0,2:1. Separate JSON output paths for each. Generate a zero-edge plan with `--edges none`, train/evaluate zero-edge NL1 and all six single-edge NL1 probes. Train LF0 separately as the frozen-topology native CCFM control. Example score collection:

```bash
python -m Exp32_Cooperative_Neck.edge_scores --baseline reports/NL1_zero_val.json --probes reports/e01.json reports/e02.json reports/e10.json reports/e12.json reports/e20.json reports/e21.json --benchmark reports/edge_bench.json --out reports/edge_scores.json
python -m Exp32_Cooperative_Neck.plans --weights Final_Exp32_Demand_Fusion/slim_exp32/DUT-Anti-UAV/L2_seed0_e150/weights/best.pt --scores reports/edge_scores.json --out Exp32_Cooperative_Neck/configs/l2_validated.json
```

Default `--latency-weight .1` means mAP percentage points per ms. All seven zero/single-edge probe runs should use same seed, recipe, matched fixed topology, same GPU. LF0 measures the original CCFM rather than the marginal value of an edge. Validation score >0 selects up to two edges; interaction of selected edges still needs validation. Structural plan available before probes only after L2 completes.

## 3. Train

```bash
python -u -m Exp32_Cooperative_Neck.train --exp NR2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 0 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NL2 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 1 --execute
python -u -m Exp32_Cooperative_Neck.train --exp ND1 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 2 --execute
python -u -m Exp32_Cooperative_Neck.train --exp NC3 --dataset DUT-Anti-UAV --data dataset/DUT-Anti-UAV.yaml --device 3 --execute
```

All train from fresh paired initialization, identical recipe: 150 epochs, batch8, imgsz640, AdamW lr=.0001, lrf=.1, momentum=.9, wd=.0001, warmup5, cosine, AMP, no mosaic/mixup/copy-paste, seed0, W18 ImageNet. Data resolver reused from original. No pretrained detector checkpoint warm-start or resume support. `--epochs 2` distinct smoke output; formal evaluation rejects it. `--execute` required, else dry-run. `--device` physical index, do not mix with conflicting CUDA_VISIBLE_DEVICES. For NL1 and LF0 include `--plan .../l2_plan.json`. For NL2 only `--budget-fraction` can be changed (default .5), distinct run name. Output `Final_Exp32_Cooperative_Neck/slim_exp32/<dataset>/<config_id>_seed0_e150/`; `config_id` contains budget or plan hash for relevant experiments. Refuse existing dirs. `launch.json` records source/config/data/pretrained SHA and Git status, `complete.json` produced only after successful training, `routes_aux.jsonl` stores per-epoch route report and *last-batch* auxiliary terms (not means). Validate val/test independence and real dataset identity; image content itself is not hashed by YAML hash.

## 4. Evaluation, benchmark, deployment

Use the resolved data YAML recorded in `launch.json`, not guessed location. Exact checkpoint and explicit output path, no auto scanning or cache. New evaluate only accepts completed 150-epoch best weights. Old baselines can use their old evaluator on original checkout; benchmark all explicitly specified checkpoints together using the new benchmark in the new checkout.

```bash
python -m Exp32_Cooperative_Neck.evaluate --weights <new-run>/weights/best.pt --data <resolved-yaml> --device 0 --out reports/NR2_val.json
python -m Exp32_Cooperative_Neck.benchmark --weights <R0-best.pt> <NR2-best.pt> <NL2-best.pt> --device cuda:0 --flops --out reports/bench.json
python -m Exp32_Cooperative_Neck.deploy --weights <NL2-best.pt> --out reports/NL2_deploy.pt --device cuda:0
```

`--split test --frozen-test` only after architecture selection. Benchmark uses physical route removal + original fuse, CUDA events FP32 b1/FP16 b1/FP16 b16, 30 warmups, 100 samples ×3, median and p95, alternating order, copies FP32 reference before each precision conversion; supported FLOPs only (not comparable to historical different profiler). All GPU workloads should be idle during timing. Deploy verifies matched prediction set and repeated fuse, records actual retained routes; inference-only file not suitable for resume. Only load your own trusted checkpoints (PyTorch pickle). Full ONNX/TensorRT export not implemented/tested here.

## 5. Verification scope and limits

Local PyTorch CPU tests: actual new operators (10 tests); 22 compound test-double variants with exact upstream `ops.py` blob SHA f70fb59... (stub native backbone/Conv/AIFI, not actual detector). D3/C3 helper equality tested bit-for-bit on the test-double stage using actual upstream ops; route cap, prune equivalence, no inter-image cache contamination, finite gradients. Real fork `verify.py` is provided but not executed in the author environment. It checks actual parser, output shapes, native-state equivalence, nonempty/empty target loss, AMP, new gradients and changes, EMA, route prune, full prediction set equivalence, repeated fusion and checkpoint reload. Actual full integration/CUDA/150-epoch training/latency remains pending. NR3 predictor may collapse, LSR inactive candidate weights may be undertrained, ND1/NC state overhead may erase savings. None of the designs establishes novelty or performance without experiments and literature review.
