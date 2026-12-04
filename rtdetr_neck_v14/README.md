# RT-DETR Neck v14 (`N29` - `N36`)

8 non-overlapping Neck innovations on `RT-DETR-R18` strictly aligned with `Baseline_R18` (`E0_seed0`), grounded in empirical diagnostics across `NeckA~Z` and `NeckN1~N28` on `DUT-Anti-UAV`.

## Model Keys & Configs

| Key | Config | Core Mechanism | Deploy Overhead |
| :--- | :--- | :--- | :--- |
| `R18_NeckN29_AllScaleCDCPathDrop` | `configs/r18_neck_n29_all_scale_cdc_drop.yaml` | 4-scale `CDCRepC3` (`N2`: `0.7072` mAP50:95) + `P4->P3` `CoarseDropConcat(0.15)` (`N13`: `0.9660` mAP50) + `CachedDeviceAIFI` | `+0.00M / +0.00G` |
| `R18_NeckN30_MexicanHatRepCCFM` | `configs/r18_neck_n30_mexican_hat_rep.yaml` | 2nd-order Laplacian-of-Gaussian (`[-1,-2,-1; -2,12,-2; -1,-2,-1]/12`) zero-crossing surround clamp on `F3/F4` to suppress `<16 px` box halo bloat | `+0.00M / +0.00G` |
| `R18_NeckN31_PreUpScaleNormCCFM` | `configs/r18_neck_n31_preup_scalenorm.yaml` | Pre-upsample `1x1` coarse projection + decoupled per-scale BatchNorm fusion, eliminating `512`-ch `Concat`s (`19.74M / 56.18G`) | `-0.13M / -1.84G` |
| `R18_NeckN32_LocalContrastRepCCFM` | `configs/r18_neck_n32_local_contrast_rep.yaml` | Collapsible channel-wise local contrast filter `x - sigmoid(alpha)*AvgPool3x3(x)` for low-SNR sky/cloud background removal | `+0.00M / +0.00G` |
| `R18_NeckN33_AnisoBoxClampCCFM` | `configs/r18_neck_n33_aniso_box_clamp.yaml` | Decoupled 1D horizontal `1x3` and vertical `3x1` curvature-clamp branches for asymmetric UAV `w / h` boundary tightening | `+0.00M / +0.00G` |
| `R18_NeckN34_LatentCDCBypassPAN` | `configs/r18_neck_n34_latent_cdc_bypass.yaml` | `128`-ch latent `P3` split (`H -> F3` for Decoder only, `H -> PAN` directly) + pure `L3` shortcut bypass + `CDCRepConv` (`19.55M / 56.65G`) | `-0.33M / -1.36G` |
| `R18_NeckN35_ConditionalCDC_PAN` | `configs/r18_neck_n35_conditional_cdc_pan.yaml` | Shared per-image `CoarseDropGain` + `ConditionalPANDown` (`N15`: `F1=0.9610`) + 4-scale `CDCRepC3` (`N2`) + `CachedDeviceAIFI` | `+0.00M / +0.00G` |
| `R18_NeckN36_ScaleTempRepCCFM` | `configs/r18_neck_n36_scale_temp_rep.yaml` | Pre-activation learnable scale log-temperature + channel affine calibration across `[F3, F4, F5]` for Top-300 query selection, folded into `cv3` | `+0.00M / +0.00G` |
