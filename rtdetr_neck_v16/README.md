# RT-DETR Neck v16 (`N43` - `N50`)

8 accuracy-driven Neck designs on `RT-DETR-R18` strictly locked to `Baseline_R18` (`E0_seed0`), synthesized directly from the `DUT-Anti-UAV Test` empirical laws of `N13`, `N15`, `N31`, `N34`, and `N36`.

## Model Keys & Configs

| Key | Config | Core Mechanism | Deploy Overhead |
| :--- | :--- | :--- | :--- |
| `R18_NeckN43_SwishBetaTopDownCDC` | `configs/r18_neck_n43_swish_beta_topdown_cdc.yaml` | Top-Down-Only `CDC` (`N13`: `0.9660` AP50) + `CoarseDrop(0.15)` + pure 2-scalar `SwishBetaRepC3` (curing `N36`'s 256-dim `chan_delta` decay while keeping `0.5521` AP85) | `+0.00M / +0.00G` |
| `R18_NeckN44_CondPAN_SwishBetaCDC` | `configs/r18_neck_n44_cond_pan_swish_beta_cdc.yaml` | Shared `CoarseDropGain` + `ConditionalPANDown` (`N15`: `F1=0.9610`) + Top-Down-Only `CDC` + Clean Bottom-Up `SwishBetaRepC3(CDC=False)` | `+0.00M / +0.00G` |
| `R18_NeckN45_CleanLatentCDCBypass` | `configs/r18_neck_n45_clean_latent_cdc_bypass.yaml` | `128`-ch latent `P3` split (`N34`: record `0.8036` AP75) + `CoarseDrop(0.15)` + `SwishBetaConv` (`F3`) + Clean `SwishBetaRepC3(CDC=False)` (`F4/F5`) | `-0.33M / -1.36G` |
| `R18_NeckN46_PreUpCDCBypass` | `configs/r18_neck_n46_preup_cdc_bypass.yaml` | Half-width (`128`-ch) pre-upsample coarse projection + pure local `P3/P4` shortcut bypass + Top-Down `CDC` + `CoarseDrop(0.15)` + `SwishBeta` (`19.68M / 56.05G`) | `-0.20M / -1.97G` |
| `R18_NeckN47_ZeroIdCDCRepCCFM` | `configs/r18_neck_n47_zeroid_cdc_rep.yaml` | Zero-initialized Identity Residual `BatchNorm2d` inside 3-layer `RepC3` stacks (`#14/#19` with `CDC`, `#22/#25` clean) + `CoarseDrop(0.15)` + `SwishBeta` | `+0.00M / +0.00G` |
| `R18_NeckN48_PeakEnergyRepPAN` | `configs/r18_neck_n48_peak_energy_rep_pan.yaml` | Border-exact 3-branch collapsible `PeakEnergyRepDown` (`3x3_s2 + 1x1_s2 + AvgPool2x2_1x1`) at `#20/#23` + Top-Down `CDC` + `CoarseDrop` + `SwishBeta` | `+0.00M / +0.00G` |
| `R18_NeckN49_ActAlignedTopDownCDC` | `configs/r18_neck_n49_act_aligned_topdown_cdc.yaml` | Fixes `act=False -> SiLU` distribution mismatch on `#12 (L4)` & `#17 (L3)` lateral projections + Top-Down `CDC` + `CoarseDrop` + `SwishBeta` | `+0.00M / +0.00G` |
| `R18_NeckN50_DualScaleDropCDC` | `configs/r18_neck_n50_dual_scale_drop_cdc.yaml` | Progressive dual-scale `CoarseDropConcat` (`p=0.10` at `#13 P5->P4`, `p=0.15` at `#18 P4->P3`) + Top-Down `CDC` + `SwishBeta` | `+0.00M / +0.00G` |
