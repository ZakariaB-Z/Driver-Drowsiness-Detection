# Video-Based Driver Drowsiness Detection (`UTA-RLDD` & `SUST-DDD`)

**Cross-Domain & Subject-Disjoint Temporal Benchmark (`V1`–`V4`) & Real-Time 9-Model Webcam Prototype**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.11+cu128](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MediaPipe 0.10](https://img.shields.io/badge/MediaPipe-0.10-0097A7)](https://developers.google.com/mediapipe)
[![OpenCV 4.11](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![CUDA](https://img.shields.io/badge/CUDA-RTX%205060%20Laptop-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-zone)
[![Jupyter Notebooks](https://img.shields.io/badge/Jupyter-19%20Notebooks-F37626?logo=jupyter&logoColor=white)](notebooks/)

> [!IMPORTANT]
> **Academic Research Prototype Disclaimer:** This repository and all included models (`V1`, `V2`, `V3-C`, `V3-B`, `V4`) are an academic deep learning research prototype trained and evaluated exclusively on the UTA Real-Life Drowsiness Dataset (`UTA-RLDD`) and the Sivas University of Science and Technology Driver Drowsiness Dataset (`SUST-DDD`, binary `NORMAL` vs. `DROWSY`). They are **not** certified automotive safety systems and must never be deployed as a standalone safety control in real vehicles.

---

## 1. Overview

Driver drowsiness manifests gradually across **tens of seconds** (slow blinks, rising PERCLOS, micro-nods, yawning), whereas short `3.0 s` raw-pixel models readily memorize static driver identity, eyeglasses, and room illumination. Using a strictly **subject-disjoint 5-fold split** of `UTA-RLDD` (`60` subjects; Folds `1–4` = `48` training/CV subjects; held-out Test `Fold 5` = `12` unseen subjects `49–60`, `25` videos), this project investigates four architectures across **calibration-free (`ZeroCal`)** and **25–30 s open-eye startup-calibrated (`StartupCal30s`)** deployment regimes:

1. **`V1` Baseline — `GrayResNet18_BiGRU_Attn` (`12.01M` params):** Pretrained 1-channel grayscale `ResNet-18 + 2-layer BiGRU + Temporal Attention` over `3.0 s` (`30`-frame @ `10.0 FPS`) `160×160` face ROIs.
2. **`V2` Biomimetic Net — `BioOcularTemporalNet` (`98,833` params):** Dilated causal `1D-TCN (GroupNorm)` + `BiGRU` + dual `30.0 s` Context Attention / `3.0 s` Focal Mean-Max readout over `24` identity- and lighting-invariant ocular/oral/head kinematics + grayscale patch scalar cues (`10.0 FPS`).
3. **`V3-C` From-Scratch Ablation — `BioOcularCNN1D_LSTM` (`93,553` params):** Controlled from-scratch ablation replacing V2's dilated TCN+BiGRU with a multi-scale `1D-CNN + LSTM` on the exact same `24` biometric features and `30.0 s` (`300`-step) windowing.
4. **`V3-B` From-Scratch Pixel Patches — `OcularPatchCNN2D_LSTM` (`78,529` params, `[Experimental / Confounded]`):** From-scratch `2D-CNN + LSTM` trained on 3-channel tight grayscale eye-pair (`24×48`) and mouth (`16×24`) patches `[Ch0: Z-norm, Ch1: Motion, Ch2: Open-State Residual]`, audited specifically for overfitting (`V3B-ZeroCal`) and cross-session pixel-template shortcuts (`V3B-StartupCal30s*`).
5. **`V4` Multi-Domain & Multi-Horizon Net — `V4MultiHorizonBioNet` (`111,313` params):** Jointly trained across `62` CV drivers (`48` `UTA-RLDD Folds 1–4` + `14` `SUST-DDD CV1–4`) using a **strict superset `32`-feature representation** (`0..23` exact `V2` channels + `24..31` un-cancelled near-eye, yawn, and road-scanning yaw kinematics), causal prefix-horizon masking (`7.0–30.0 s` before left-padding), padding-aware attention, and `3.0 s` / `10.0 s` / `30.0 s` multi-horizon pooling.

---

## 2. Executive Highlights & Recommended Deployment Pairing

| Model Family | Params | Input Representation & Window | Calibration Regime | `UTA Fold 5` Clip AUC | `SUST Fold 5` Clip AUC | Generalization Verdict |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **`V1` (`GrayResNet18_BiGRU_Attn`)** | `12.01M` | `3.0 s` `160×160` 1-ch face ROI | None | `0.5638` | — | Memorized static faces/lighting (`tau* = 0.05`) |
| **`V2` (`BioOcularTemporalNet`)** | `98,833` | `30.0 s` `24` biometric cues | `ZeroCal` / `StartupCal30s` | `0.7720` / `0.9375` | `0.6610` / `0.5152` | Strongest single-domain `UTA` `ZeroCal` & `0.9690` Subj-Macro AUC |
| **`V3-C` (`BioOcularCNN1D_LSTM`)** | `93,553` | `30.0 s` `24` biometric cues | `ZeroCal` / `StartupCal30s` | `0.7453` / `0.9367` | `0.6316` / `0.5016` | **Best `UTA` `StartupCal30s` (`96.00%` Vid Acc, `0.0806` ECE)** |
| **`V3-B` (`OcularPatchCNN2D_LSTM`)** | `78,529` | `30.0 s` `24×48` eyes + `16×24` mouth | `ZeroCal` / `StartupCal30s` | `0.8013` / `0.9751*` | — | *Experimental*: `ZeroCal` collapses on 3 drivers; `StartupCal30s*` confounded by session template (`0.9663` open-eye residual AUC) |
| **`V4` (`V4MultiHorizonBioNet`)** | `111,313` | `6–30 s` `32` superset cues (`UTA+SUST`) | `ZeroCal` / `StartupCal30s` | `0.7699` / **`0.9385`** | **`0.8140`** / **`0.6816`** | **Best cross-domain & real-drive robustness (`+0.1530` / `+0.1664` on `SUST Fold 5`)** |

### Recommended Deployment Pairing
- **Multi-Domain & Real-Drive Calibration-Free (`ZeroCal`):** **`V4-ZeroCal`** ([`models/v4_zerocal_ensemble_jit.pt`](models/v4_zerocal_ensemble_jit.pt)) — recommended when operating across varied smartphone mounts, camera angles, and unseen real driving without a startup baseline (**`0.8140` Clip AUC / `0.8181` Driver-Macro AUC / `77.43%` Acc `@ 0.50`** on unseen `SUST Fold 5`, `p = 3.127e-08` vs. `V2-ZeroCal`), while matching `V2-ZeroCal` on fixed-camera `UTA Fold 5` (**`0.7699` Clip AUC, `0.7768` Subj-Macro AUC, `0.0998` ECE**).
- **Same-Session Startup-Calibrated (`StartupCal30s`):** **`V4-StartupCal30s`** ([`models/v4_startupcal30s_ensemble_jit.pt`](models/v4_startupcal30s_ensemble_jit.pt)) and **`V3C-StartupCal30s`** ([`models/v3c_startupcal30s_ensemble_jit.pt`](models/v3c_startupcal30s_ensemble_jit.pt)) — both excel after a `25–30 s` open-eye calibration pass (`0.9385` vs. `0.9367` `UTA Fold 5` Clip AUC, `92.00%` vs. `96.00%` Video Acc, `0.0671` vs. `0.0806` ECE), with `V4-StartupCal30s` retaining significantly stronger real-drive generalization on `SUST Fold 5` (`0.6816` vs. `0.5016`, `0.7415` Driver-Macro AUC, `0.0433` ECE).

---

## 3. Unseen Test `Fold 5` (`Subjects 49–60`) 4-Way Benchmark

All unseen evaluations follow a strict **single-shot test protocol** after all architecture, feature, and calibration choices (`T`, `tau*`) were frozen on Folds `1–4` (exact counts: `5,264` unfiltered clips across `25` videos / `12` subjects for `ZeroCal`; `5,144` post-`30 s` non-calibration clips for `StartupCal30s`).

### Table A — Calibration-Free Regime (`ZeroCal`, `N = 5,264` Clips, `12` Subjects, `25` Videos)

| Model & Threshold | Granularity | `N` | Accuracy | Prec (`DROWSY`) | Recall (`DROWSY`) | Spec (`NORMAL`) | F1 | F2 | ROC-AUC | AP | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V1 Baseline` (`@ tau*=0.05`)** | Clip-Level | `5,264` | `0.5682` | `0.5999` | `0.5606` | `0.5768` | `0.5796` | `0.5681` | `0.5638` | `0.6192` | `0.4097` |
| **`V1 Baseline` (`@ 0.50`)** | Clip-Level | `5,264` | `0.5524` | `0.5924` | `0.5034` | `0.6079` | `0.5443` | `0.5190` | `0.5638` | `0.6192` | `0.4097` |
| **`V1 Baseline` (`@ tau*=0.05`)** | Subject-Macro | `12` | `0.5663` | `0.5712` | `0.5673` | `0.5822` | `0.5156` | `0.5369` | `0.6739` | — | — |
| **`V1 Baseline` (`@ tau*=0.05`)** | Video-Level | `25` | `0.5600` | `0.5625` | `0.6923` | `0.4167` | `0.6207` | `0.6618` | `0.5256` | `0.6275` | `0.3874` |
| **`V2-ZeroCal` (`@ OOF tau*=0.40`)** | Clip-Level | `5,264` | `0.6685` | `0.7153` | `0.6240` | `0.7189` | `0.6665` | `0.6403` | `0.7720` | `0.8057` | `0.1472` |
| **`V2-ZeroCal` (`@ OOF tau*=0.40`)** | Subject-Macro | `12` | `0.6650` | **`0.7772`** | `0.6242` | `0.7210` | `0.6353` | `0.6214` | **`0.7710`** | — | — |
| **`V2-ZeroCal` (`@ OOF tau*=0.40`)** | Video-Level | `25` | `0.7600` | `0.7692` | **`0.7692`** | `0.7500` | `0.7692` | `0.7692` | `0.8333` | `0.8332` | `0.1613` |
| **`V3C-ZeroCal` (`@ OOF tau*=0.40`)** | Clip-Level | `5,264` | `0.6531` | `0.7011` | `0.6043` | `0.7084` | `0.6491` | `0.6215` | `0.7453` | `0.7825` | **`0.1393`** |
| **`V3C-ZeroCal` (`@ OOF tau*=0.40`)** | Subject-Macro | `12` | `0.6437` | `0.7474` | `0.5874` | `0.7119` | `0.6027` | `0.5871` | `0.7360` | — | — |
| **`V3C-ZeroCal` (`@ OOF tau*=0.40`)** | Video-Level | `25` | `0.6800` | `0.7273` | `0.6154` | `0.7500` | `0.6667` | `0.6349` | `0.8013` | `0.7883` | `0.2104` |
| **`V3B-ZeroCal` (`@ OOF tau*=0.50`)** † | Clip-Level | `5,264` | **`0.7187`** | **`0.7754`** | **`0.6619`** | **`0.7829`** | **`0.7141`** | **`0.6819`** | **`0.8013`** | **`0.8357`** | `0.1654` |
| **`V3B-ZeroCal` (`@ OOF tau*=0.50`)** † | Subject-Macro | `12` | `0.7099` | `0.7527` | **`0.6488`** | **`0.7821`** | **`0.6701`** | **`0.6527`** | `0.7558` | — | — |
| **`V3B-ZeroCal` (`@ OOF tau*=0.50`)** † | Video-Level | `25` | **`0.8000`** | **`0.8333`** | **`0.7692`** | **`0.8333`** | **`0.8000`** | **`0.7813`** | **`0.8397`** | **`0.8625`** | `0.2566` |

> † *High Cross-Driver Variance:* `V3B-ZeroCal` overfit Folds `1–4` (`OOF Clip AUC = 0.6206`, `T = 4.1945`) and failed completely on three Fold-5 drivers (Subject `52 = 0.1635`, Subject `59 = 0.3816`, Subject `57 = 0.4431` AUC).

### Table B — Startup-Calibrated Regime (`StartupCal30s`, Post-`30 s` `N = 5,144` Clips, `12` Subjects, `25` Videos)

| Model & Threshold | Granularity | `N` | Accuracy | Prec (`DROWSY`) | Recall (`DROWSY`) | Spec (`NORMAL`) | F1 | F2 | ROC-AUC | AP | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V2-StartupCal30s` (`@ OOF tau*=0.25`)** | Clip-Level | `5,144` | `0.8668` | `0.8330` | `0.9442` | `0.7748` | `0.8851` | `0.9196` | **`0.9375`** | **`0.9364`** | `0.0969` |
| **`V2-StartupCal30s` (`@ 0.50`)** | Clip-Level | `5,144` | `0.8878` | **`0.9185`** | `0.8708` | **`0.9080`** | `0.8940` | `0.8800` | **`0.9375`** | **`0.9364`** | `0.0969` |
| **`V2-StartupCal30s` (`@ OOF tau*=0.25`)** | Subject-Macro | `12` | `0.8678` | `0.8702` | `0.9520` | `0.7755` | `0.8976` | `0.9254` | **`0.9690`** | — | — |
| **`V2-StartupCal30s` (`@ 0.50`)** | Subject-Macro | `12` | `0.8913` | **`0.9510`** | `0.8761` | **`0.9095`** | `0.8955` | `0.8798` | **`0.9690`** | — | — |
| **`V2-StartupCal30s` (`@ OOF tau*=0.25`)** | Video-Level | `25` | `0.8400` | `0.7647` | **`1.0000`** | `0.6667` | `0.8667` | `0.9420` | **`0.9615`** | **`0.9589`** | `0.1777` |
| **`V2-StartupCal30s` (`@ 0.50`)** | Video-Level | `25` | `0.9200` | `0.9231` | `0.9231` | **`0.9167`** | `0.9231` | `0.9231` | **`0.9615`** | **`0.9589`** | `0.1777` |
| **`V3C-StartupCal30s` (`@ OOF tau*=0.25`)** | Clip-Level | `5,144` | `0.8750` | `0.8369` | **`0.9564`** | `0.7782` | `0.8926` | **`0.9298`** | `0.9367` | `0.9288` | **`0.0806`** |
| **`V3C-StartupCal30s` (`@ 0.50`)** | Clip-Level | `5,144` | **`0.8933`** | `0.9153` | `0.8855` | `0.9025` | **`0.9002`** | `0.8913` | `0.9367` | `0.9288` | **`0.0806`** |
| **`V3C-StartupCal30s` (`@ OOF tau*=0.25`)** | Subject-Macro | `12` | `0.8758` | `0.8747` | **`0.9615`** | `0.7781` | **`0.9051`** | **`0.9342`** | `0.9487` | — | — |
| **`V3C-StartupCal30s` (`@ 0.50`)** | Subject-Macro | `12` | **`0.8954`** | `0.9474` | `0.8861` | `0.9040` | `0.8992` | `0.8875` | `0.9487` | — | — |
| **`V3C-StartupCal30s` (`@ OOF tau*=0.25`)** | Video-Level | `25` | `0.8800` | `0.8125` | **`1.0000`** | `0.7500` | `0.8966` | `0.9559` | **`0.9615`** | **`0.9589`** | `0.1847` |
| **`V3C-StartupCal30s` (`@ 0.50`)** | Video-Level | `25` | **`0.9600`** | **`0.9286`** | **`1.0000`** | **`0.9167`** | **`0.9630`** | **`0.9848`** | **`0.9615`** | **`0.9589`** | `0.1847` |
| *`V3B-StartupCal30s*` (`@ tau*=0.25`)* | Clip-Level | `5,144` | `0.9460` | `0.9698` | `0.9295` | `0.9655` | `0.9492` | `0.9373` | `0.9751` | `0.9841` | `0.0625` |
| *`V3B-StartupCal30s*` (`@ 0.50`)* | Clip-Level | `5,144` | `0.9592` | `0.9988` | `0.9259` | `0.9987` | `0.9610` | `0.9397` | `0.9751` | `0.9841` | `0.0625` |
| *`V3B-StartupCal30s*` (`@ tau*=0.25`)* | Subject-Macro | `12` | `0.9462` | `0.9826` | `0.9179` | `0.9653` | `0.9101` | `0.9145` | `0.9831` | — | — |
| *`V3B-StartupCal30s*` (`@ 0.50`)* | Video-Level | `25` | `0.9600` | `1.0000` | `0.9231` | `1.0000` | `0.9600` | `0.9375` | `0.9679` | `0.9786` | `0.0624` |

*(Bold indicates best among unconfounded biometric/baseline systems; see Section 4 for why `V3B-StartupCal30s*` is excluded from deployment recommendations.)*

### Statistical Significance (`Fold 5`, `B = 2,000` Bootstrap & Exact McNemar Tests)

| Comparison (`A` vs. `B`) | `AUC_A` | `AUC_B` | `Delta AUC` | Clip `95% CI` | Subject-Cluster `95% CI` | `Acc_A` vs. `Acc_B` | `McNemar p` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V3C-ZeroCal` vs. `V1` (`@ tau*`)** | `0.7453` | `0.5638` | `+0.1816` | `[+0.1635, +0.1981]` | `[-0.0397, +0.3672]` | `0.6531` vs. `0.5682` | `2.140e-21` |
| **`V3C-ZeroCal` vs. `V2-ZeroCal` (`@ 0.40`)** | `0.7453` | `0.7720` | `-0.0266` | `[-0.0308, -0.0224]` | `[-0.0870, +0.0161]` | `0.6531` vs. `0.6685` | `2.806e-04` |
| **`V3C-ZeroCal` vs. `V3B-ZeroCal` (`@ tau*`)** | `0.7453` | `0.8013` | `-0.0560` | `[-0.0695, -0.0431]` | `[-0.2152, +0.0983]` | `0.6531` vs. `0.7187` | `2.033e-17` |
| **`V3C-StartupCal` vs. `V2-StartupCal` (`@ 0.25`)** | `0.9367` | `0.9375` | `-0.0008` | `[-0.0026, +0.0010]` | `[-0.0251, +0.0081]` | **`0.8750`** vs. `0.8668` | `5.706e-03` |
| **`V3C-StartupCal` vs. `V2-StartupCal` (`@ 0.50`)** | `0.9367` | `0.9375` | `-0.0008` | `[-0.0026, +0.0010]` | `[-0.0251, +0.0081]` | **`0.8933`** vs. `0.8878` | `6.934e-03` |

### Folds `1–4` Out-of-Fold Cross-Validation Summary (`48` Subjects)

| Model | Params | OOF Clip AUC | OOF Video AUC | Acc | Recall | Spec | F1 | F2 | `T` | `tau*` | Raw ECE $\rightarrow$ Cal ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V2-ZeroCal`** | `98,833` | `0.8027` | `0.8703` | `0.7226` | `0.7869` | `0.6578` | `0.7400` | `0.7674` | `1.3564` | `0.40` | `0.0465` $\rightarrow$ `0.0419` |
| **`V3C-ZeroCal`** | `93,553` | `0.8040` | `0.8614` | `0.7204` | `0.7804` | `0.6601` | `0.7369` | `0.7624` | `1.2550` | `0.40` | `0.0607` $\rightarrow$ `0.0670` |
| **`V3B-ZeroCal`** | `78,529` | `0.6206` | `0.6352` | `0.6187` | `0.5387` | `0.6992` | `0.5863` | `0.5568` | `4.1945` | `0.50` | `0.1892` $\rightarrow$ `0.0448` |
| **`V2-StartupCal30s`** | `98,833` | **`0.9025`** | `0.9388` | `0.8091` | **`0.9085`** | `0.7040` | `0.8303` | **`0.8755`** | `1.1284` | `0.25` | `0.0321` $\rightarrow$ `0.0273` |
| **`V3C-StartupCal30s`** | `93,553` | `0.8964` | **`0.9498`** | **`0.8119`** | `0.9053` | **`0.7130`** | **`0.8319`** | `0.8744` | `1.3436` | `0.25` | `0.0598` $\rightarrow$ `0.0381` |
| **`V3B-StartupCal30s`** | `78,529` | `0.9575` | `0.9702` | `0.8842` | `0.9011` | `0.8663` | `0.8889` | `0.8962` | `1.0957` | `0.25` | `0.0529` $\rightarrow$ `0.0513` |

![Unified 4-Way ROC, PR, and Calibration Curves on Unseen Test Fold 5](outputs/figures/14_v3_4way_roc_pr_calibration.png)

![Unseen Test Fold 5 Confusion Matrices and 12-Subject Breakdown](outputs/figures/14_v3_confusion_and_per_subject.png)

---

## 4. Scientific Integrity Audit: Why `V3B-StartupCal30s*` Is Flagged `[Confounded]`

In UTA-RLDD, each driver recorded their `NORMAL` (`0`) and `DROWSY` (`10`) videos in separate sessions, while `StartupCal30s` derives its open-eye prototype strictly from the first `30 s` of the `NORMAL` video. Auditing zero-parameter residuals (`mean(|R_t|) = mean(|I_t - P_bar_cal|)`) on **strictly wide-open-eye frames (`rel_ear >= 0.90`)** revealed a strong cross-session pixel-template shortcut:

| Zero-Parameter Open-Eye Confounder Check | Fold 4 (`All`, `N=4,922`) | Fold 4 (`Open-Eye`, `N=4,272`) | Fold 5 (`All`, `N=5,144`) | Fold 5 (`Open-Eye`, `N=4,594`) | Fold-5 Open-Eye Subj-Macro AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`V2 / V3-C` Biometric `(1 - rel_ear)`** | `0.8816` | `0.6800` | `0.7519` | **`0.4740`** *(chance)* | **`0.4976`** *(no shortcut)* |
| **`V3-B` Eyes Residual `mean(|R_t|)`** | `0.9582` | `0.9341` | `0.9753` | **`0.9685`** | **`0.9999`** |
| **`V3-B` Mouth Residual `mean(|R_t|)`** | `0.9816` | `0.9754` | `0.9278` | **`0.9140`** | **`0.9684`** |
| **`V3-B` Combined Residual `mean(|R_t|)`** | `0.9754` | `0.9589` | `0.9738` | **`0.9663`** | **`0.9999`** |

Input $\times$ gradient saliency across `50` Fold-5 clips further confirmed why `V3-B` failed cleanly without a cross-session reference and why `V3B-StartupCal30s*` exploited template shift:
- **`V3B-ZeroCal` (Fold 5):** `76.05%` on static `Ch0` (only `8.31%` on `Ch1` motion, `15.65%` `Ch2`), with `64.75%` of eye attribution falling outside the core eyelid/iris (`33.63%` eyebrow top + `31.12%` border/cheek vs. `35.25%` core eyelid/iris).
- **`V3B-StartupCal30s*` (Fold 5):** `54.16%` `Ch0` + `36.16%` residual `Ch2` (only `9.68%` `Ch1` motion), with **`66.64%`** outside the core eyelid/iris (`37.52%` eyebrow top + `29.12%` border/cheek vs. `33.36%` core eyelid/iris).
- By contrast, **`V2`** and **`V3-C`** operate on compact landmark-derived kinematics (`rel_ear`, `PERCLOS_15s`, `closure_streak`, `brow_rel`, `rel_eye_contrast`), showing zero open-eye shortcut (`0.4740` Clip AUC on Fold 5) and sharp `300`-step attention spikes onto true slow blinks.

![V3-B Spatial Saliency and Temporal Attention on Unseen Fold 5](outputs/figures/14_v3_saliency_and_temporal_attention.png)

![V2 Temporal Attention and Biometric Feature Attribution](outputs/figures/08_v2_temporal_and_feature_attribution.png)

---

## 5. External Cross-Dataset Generalization (`SUST-DDD`, Zero Weight Retraining)

To test true **Out-of-Distribution (OOD)** generalization across an unseen real-world driving dataset without retraining model weights, we evaluated the **4 frozen `UTA-RLDD` biometric ensembles** (`V2-ZeroCal`, `V3C-ZeroCal`, `V2-StartupCal30s`, `V3C-StartupCal30s`) directly on **`SUST-DDD`** (*Sivas University of Science and Technology Driver Drowsiness Dataset* — `10.0 s` `720×1280` real-drive smartphone `.mp4` videos):
- **Dataset Scope & Integrity:** `2,074` raw clips (`975` `DROWSY` / `1,099` `NORMAL`) across `20` drivers. `Person 17` (`60` drowsy-only clips, `0` alert clips) was excluded across both regimes so every table evaluates the exact same **`19` complete two-class drivers** (`16` Male, `3` Female): **`2,014` `ZeroCal` clips** and **`1,957` post-`30 s` `StartupCal30s` clips** (`57` initial alert baseline clips excluded).
- **Biometric Extraction Quality (`Notebook 16`):** Across all `2,014` real-drive clips, `MediaPipe FaceDetection` achieved **`99.66%`** and `FaceMesh` achieved **`98.99%`** hit rates (`52.57 MB` biometric cache). Each isolated `10.0 s` sequence (`~100` frames @ `10.0 FPS`) was left-padded (`100 -> 300`) to match live webcam startup warmup.

### Pure Zero-Shot External Benchmark (`19` Drivers, Frozen UTA-RLDD `T` & `tau*`)

| Model & Frozen UTA Rule | Granularity | `N` | Accuracy | Prec (`DROWSY`) | Recall (`DROWSY`) | Spec (`NORMAL`) | F1 | F2 | ROC-AUC | AP | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V2-ZeroCal` (`@ UTA tau*=0.40`)** | `10.0 s` Clip/Video | `2,014` | **`0.6177`** | `0.5805` | `0.5716` | `0.6561` | **`0.5760`** | `0.5733` | **`0.6289`** | **`0.5831`** | **`0.0725`** |
| **`V2-ZeroCal` (`@ UTA tau*=0.40`)** | `3.0 s` Sub-Clip | `6,042` | **`0.6071`** | `0.5787` | `0.4969` | `0.6988` | **`0.5347`** | `0.5114` | **`0.6077`** | **`0.5648`** | **`0.0942`** |
| **`V2-ZeroCal` (`@ UTA tau*=0.40`)** | Driver-Macro (`19`) | `19` | **`0.6142`** | — | `0.5699` | `0.6144` | **`0.5229`** | `0.5407` | **`0.6220`** | — | — |
| **`V2-ZeroCal` (`@ 0.50`)** | `10.0 s` Clip/Video | `2,014` | `0.6053` | `0.6027` | `0.3847` | `0.7889` | `0.4696` | `0.4147` | **`0.6289`** | **`0.5831`** | **`0.0725`** |
| **`V3C-ZeroCal` (`@ UTA tau*=0.40`)** | `10.0 s` Clip/Video | `2,014` | `0.5953` | `0.5672` | `0.4612` | `0.7070` | `0.5087` | `0.4791` | `0.6132` | `0.5717` | `0.0957` |
| **`V3C-ZeroCal` (`@ UTA tau*=0.40`)** | Driver-Macro (`19`) | `19` | `0.5935` | — | `0.4570` | `0.6335` | `0.4492` | `0.4467` | `0.5984` | — | — |
| **`V3C-ZeroCal` (`@ 0.50`)** | `10.0 s` Clip/Video | `2,014` | `0.5938` | **`0.6136`** | `0.2863` | **`0.8499`** | `0.3905` | `0.3205` | `0.6132` | `0.5717` | `0.0957` |
| **`V2-StartupCal30s` (`@ UTA tau*=0.25`)** | `10.0 s` Post-Cal | `1,957` | `0.5095` | `0.4815` | `0.6393` | `0.3954` | `0.5493` | `0.6000` | `0.5419` | `0.5022` | `0.2482` |
| **`V2-StartupCal30s` (`@ 0.50`)** | `10.0 s` Post-Cal | `1,957` | `0.5345` | `0.5024` | `0.4590` | `0.6008` | `0.4797` | `0.4671` | `0.5419` | `0.5022` | `0.2482` |
| **`V3C-StartupCal30s` (`@ UTA tau*=0.25`)** | `10.0 s` Post-Cal | `1,957` | `0.4962` | `0.4733` | **`0.6885`** | `0.3273` | `0.5610` | **`0.6311`** | `0.5382` | `0.5170` | `0.2363` |
| **`V3C-StartupCal30s` (`@ 0.50`)** | `10.0 s` Post-Cal | `1,957` | `0.5330` | `0.5006` | `0.4831` | `0.5768` | `0.4917` | `0.4865` | `0.5382` | `0.5170` | `0.2363` |

### Key Cross-Dataset Scientific Findings (`UTA-RLDD` $\rightarrow$ `SUST-DDD`)
1. **`ZeroCal` Beats Static `StartupCal30s` Under Multi-Drive Smartphone Angle Shifts:** Contrary to fixed-camera `UTA-RLDD`, **`V2-ZeroCal`** significantly outperformed **`V2-StartupCal30s`** on real-drive `SUST-DDD` (`0.6289` vs. `0.5419` AUC, `0.6198` vs. `0.5095` Acc on `N=1,957`, `Delta AUC = -0.0889`, Driver-Cluster `95% CI [-0.1659, -0.0036]`, McNemar `p = 3.465e-15`; and `V3C-ZeroCal` vs. `V3C-StartupCal30s` `p = 2.467e-12`). Because `SUST-DDD` drivers remounted smartphones between trips and turned/glanced during active city driving, static baseline ratios (`ear_p85`, `pitch_p50`, `yaw_p50`, `contrast_p85`) from the first `3` alert clips drifted on later drives (`StartupCal30s ECE = 0.236–0.248`), whereas `ZeroCal`'s rolling self-referenced normalization stayed well-calibrated (`ECE = 0.0725`).
2. **Strong `V2-ZeroCal` Driver-Specific Signal Despite `10.0 s` Horizon Truncation:** `V2-ZeroCal` (`16` Male `0.6313` AUC / `3` Female `0.6274` AUC) exceeded chance on the majority of drivers—reaching `0.9270` (`sust_p03`), `0.8911` (`sust_p06`), `0.7570` (`sust_p08`), and `0.7523` (`sust_p05`)—while the `10.0 s` clip cap vs. UTA-RLDD's `30.0 s` window truncated long-horizon blink/PERCLOS accumulation (`1 - rel_ear` open-eye AUC = `0.6084` across `N = 1,699`).
3. **Why Scalar Calibration Alone Does Not Bridge Domain Shift (`SUST-Val 5 -> SUST-Test 14`):** Fitting `1`-parameter Temperature (`T_sust`) + threshold (`tau*_sust`) on `SUST-Val` (`5` drivers) preserved rank order on held-out `SUST-Test` (`14` drivers: `V2-ZeroCal = 0.6059`, `V3C-ZeroCal = 0.5895`) and flattened `StartupCal30s` probabilities (`T_sust = 8.00`, lowering ECE to `0.0229–0.0317` at the cost of collapsing recall to `0.1910` / `0.0466`). Bridging `UTA-RLDD` $\rightarrow$ `SUST-DDD` cleanly motivates training on shorter `6–30 s` windows and per-session rather than cross-session baselines in future work.

![SUST-DDD Zero-Shot ROC, PR, and Reliability Curves](outputs/figures/17_sust_external_roc_pr_calibration.png)

![SUST-DDD 19-Driver Zero-Shot AUC Heatmap and Confusion Matrices](outputs/figures/17_sust_per_driver_and_confusion.png)

---

## 6. Multi-Domain & Multi-Horizon `V4` (`UTA-RLDD` + `SUST-DDD`, `Notebook 18`)

To close the cross-dataset domain gap identified in Section 5 while preserving fixed-camera `UTA-RLDD` accuracy, [`notebooks/18_v4_multidataset_training_and_benchmark.ipynb`](notebooks/18_v4_multidataset_training_and_benchmark.ipynb) trains **`V4MultiHorizonBioNet`** (`111,313` params, zero `BatchNorm`) jointly on `62` CV drivers (`48` `UTA-RLDD Folds 1–4` across `97` videos + `14` `SUST-DDD CV1–4` drivers across `1,478` clips) using cached biometric sequences (`5.28 s` cache build) and holds both unseen test folds (`UTA Fold 5` `12` drivers; `SUST Fold 5` `5` drivers `{sust_p03, sust_p08, sust_p15, sust_p19, sust_p20}`, completely disjoint from Section 5's `SUST-Val` feature audit) untouched until final single-shot evaluation:

- **Strict Superset `32`-Feature Vector:** Channels `0..23` preserve `V2`/`V3-C`'s exact `24` features (`600`-frame rolling causal normalization in `ZeroCal`; full `6`-stat `ref_stats` in `StartupCal30s`), while channels `24..31` add `8` un-cancelled real-drive kinematics (`max_ear`, `delta_max_ear`, `raw_low_ear_5s`, `raw_low_ear_15s`, `max_ear_p10_5s`, `yawn_streak_5s`, `delta_yaw_abs`, `yaw_std_5s`).
- **4-Fold Joint OOF Performance (`Folds 1–4`, `62` Drivers):**
  - **`V4-ZeroCal`** (`T = 2.0820`, `tau* = 0.55`): `UTA OOF Clip AUC = 0.7719` (`Vid AUC = 0.8202`, `ECE = 0.0635`), `SUST OOF Clip AUC = 0.6839` (`14-Driver Macro AUC = 0.6975`, `ECE = 0.0326`).
  - **`V4-StartupCal30s`** (`T = 1.3491`, `tau* = 0.35`): `UTA OOF Clip AUC = 0.8979` (`Vid AUC = 0.9473`, `Acc = 0.8302`, `Rec = 0.9021`, `ECE = 0.0431`), `SUST OOF Clip AUC = 0.6769` (`14-Driver Macro AUC = 0.7030`, `ECE = 0.0748`).

### Dual Locked Unseen Test Benchmark (`UTA Fold 5` + `SUST Fold 5`)

| Domain & Sample Size | Model & Threshold | Clip Acc | Clip Rec | Clip Spec | Clip F1 | Clip F2 | Clip AUC | ECE | Driver/Subj AUC | Vid Acc (`25`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`UTA Fold 5` (`5,264` ZeroCal)** | **`V2-ZeroCal` (`@ 0.40`)** | `0.6685` | `0.6240` | `0.7189` | `0.6665` | `0.6403` | **`0.7720`** | `0.1472` | `0.7710` | **`0.7600`** |
| **`UTA Fold 5` (`5,264` ZeroCal)** | **`V3C-ZeroCal` (`@ 0.40`)** | `0.6531` | `0.6043` | `0.7084` | `0.6491` | `0.6215` | `0.7453` | `0.1393` | `0.7360` | `0.6800` |
| **`UTA Fold 5` (`5,264` ZeroCal)** | **`V4-ZeroCal` (`@ 0.55`)** | `0.6391` | `0.5481` | **`0.7420`** | `0.6172` | `0.5738` | `0.7699` | **`0.0998`** | **`0.7768`** | `0.6400` |
| **`UTA Fold 5` (`5,264` ZeroCal)** | **`V4-ZeroCal` (`@ 0.50`)** | **`0.6691`** | **`0.6698`** | `0.6683` | **`0.6825`** | **`0.6748`** | `0.7699` | **`0.0998`** | **`0.7768`** | `0.6400` |
| **`UTA Fold 5` (`5,144` Post-30s)** | **`V2-StartupCal30s` (`@ 0.25` / `0.50`)** | `0.8668` / `0.8878` | `0.9442` / `0.8708` | `0.7748` / **`0.9080`** | `0.8851` / `0.8940` | `0.9196` / `0.8800` | `0.9375` | `0.0969` | **`0.9690`** | `0.84` / `0.92` |
| **`UTA Fold 5` (`5,144` Post-30s)** | **`V3C-StartupCal30s` (`@ 0.25` / `0.50`)** | `0.8750` / **`0.8933`** | **`0.9564`** / `0.8855` | `0.7782` / `0.9025` | `0.8926` / **`0.9002`** | **`0.9298`** / `0.8913` | `0.9367` | `0.0806` | `0.9487` | `0.88` / **`0.96`** |
| **`UTA Fold 5` (`5,144` Post-30s)** | **`V4-StartupCal30s` (`@ 0.35` / `0.50`)** | `0.8470` / `0.8620` | `0.9388` / `0.8773` | `0.7378` / `0.8438` | `0.8696` / `0.8735` | `0.9098` / `0.8758` | **`0.9385`** | **`0.0671`** | `0.9385` | `0.88` / `0.92` |
| **`SUST Fold 5` (`536` ZeroCal)** | **`V2-ZeroCal` (`@ 0.40`)** | `0.6511` | `0.3828` | `0.8226` | `0.4611` | `0.4107` | `0.6610` | **`0.0847`** | `0.6649` | — |
| **`SUST Fold 5` (`536` ZeroCal)** | **`V3C-ZeroCal` (`@ 0.40`)** | `0.6250` | `0.2153` | `0.8869` | `0.3093` | `0.2451` | `0.6316` | `0.1077` | `0.6488` | — |
| **`SUST Fold 5` (`536` ZeroCal)** | **`V4-ZeroCal` (`@ 0.55`)** | `0.7481` | `0.3923` | **`0.9755`** | `0.5485` | `0.4428` | **`0.8140`** | `0.1577` | **`0.8181`** | — |
| **`SUST Fold 5` (`536` ZeroCal)** | **`V4-ZeroCal` (`@ 0.50`)** | **`0.7743`** | **`0.5263`** | `0.9327` | **`0.6452`** | **`0.5682`** | **`0.8140`** | `0.1577` | **`0.8181`** | — |
| **`SUST Fold 5` (`521` Post-30s)** | **`V2-StartupCal30s` (`@ 0.25`)** | `0.4971` | `0.4115` | `0.5545` | `0.3963` | `0.4053` | `0.5152` | `0.2616` | `0.5670` | — |
| **`SUST Fold 5` (`521` Post-30s)** | **`V3C-StartupCal30s` (`@ 0.25`)** | `0.4683` | `0.4785` | `0.4615` | `0.4193` | `0.4529` | `0.5016` | `0.2166` | `0.5750` | — |
| **`SUST Fold 5` (`521` Post-30s)** | **`V4-StartupCal30s` (`@ 0.35`)** | `0.6238` | **`0.6124`** | `0.6314` | **`0.5664`** | **`0.5931`** | **`0.6816`** | **`0.0433`** | **`0.7415`** | — |
| **`SUST Fold 5` (`521` Post-30s)** | **`V4-StartupCal30s` (`@ 0.50`)** | **`0.6641`** | `0.3349` | **`0.8846`** | `0.4444` | `0.3715` | **`0.6816`** | **`0.0433`** | **`0.7415`** | — |

### Dual-Domain Statistical Significance (`B = 2,000` Bootstrap & Exact McNemar)

| Comparison | `AUC_A` vs. `AUC_B` | `Delta AUC` | Clip `95% CI` | Driver/Subj-Cluster `95% CI` | `McNemar p` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`UTA Fold 5 ZeroCal: V4 vs. V2`** | `0.7699` vs. `0.7720` | `-0.0021` | `[-0.0086, +0.0046]` | `[-0.0715, +0.0692]` | `4.460e-08` |
| **`UTA Fold 5 StartupCal: V4 vs. V3-C (@ tau*)`** | `0.9385` vs. `0.9367` | `+0.0018` | `[-0.0020, +0.0055]` | `[-0.0286, +0.0433]` | `6.061e-17` |
| **`UTA Fold 5 StartupCal: V4 vs. V3-C (@ 0.50)`** | `0.9385` vs. `0.9367` | `+0.0018` | `[-0.0020, +0.0055]` | `[-0.0286, +0.0433]` | `4.259e-18` |
| **`SUST Fold 5 ZeroCal: V4 vs. V2`** | **`0.8140`** vs. `0.6610` | **`+0.1530`** | `[+0.1151, +0.1942]` | `[+0.0623, +0.2532]` | **`3.127e-08`** |
| **`SUST Fold 5 StartupCal: V4 vs. V2`** | **`0.6816`** vs. `0.5152` | **`+0.1664`** | `[+0.1176, +0.2198]` | `[+0.0879, +0.3188]` | **`8.372e-07`** |

![V4 Multi-Domain Training Curves and OOF Reliability](outputs/figures/18_v4_learning_and_oof_calibration.png)

![V4 vs V2 vs V3-C Dual Unseen Test Benchmark on UTA Fold 5 and SUST Fold 5](outputs/figures/18_v4_dual_unseen_test_benchmark.png)

---

## 7. Real-Time Live Webcam Demos (`Notebooks 19` & `15`) & Exported `.mp4` Clips

### Interactive 9-Model Live Webcam Demo ([`notebooks/19_v4_multimodel_live_webcam_demo.ipynb`](notebooks/19_v4_multimodel_live_webcam_demo.ipynb))
Open [`notebooks/19_v4_multimodel_live_webcam_demo.ipynb`](notebooks/19_v4_multimodel_live_webcam_demo.ipynb) (or the prior 7-model launcher [`notebooks/15_multimodel_live_webcam_demo.ipynb`](notebooks/15_multimodel_live_webcam_demo.ipynb)) to test **all 9 frozen checkpoints** (`V4`, `V3-C`, `V2`, `V3-B`, `V1`) live on your webcam in a single session:
- **Unified `10.0 FPS` Wall-Clock Ingestion:** Keeps webcam preview smooth (`cv2.CAP_DSHOW` with default fallback) while pacing MediaPipe `FaceDetection + FaceMesh` and shared causal buffers strictly at `dt >= 0.10 s`.
- **Single `25.0 s` Unified Calibration Pass:** Simultaneously captures `V4`/`V2`/`V3-C` biometric baselines and `V3-B` open-eye/mouth pixel prototypes so switching among any calibrated models requires zero recalibration.
- **Interactive Picker + Live Hotkeys:** Select your starting model via `ipywidgets` (`Dropdown` + `Threshold` slider + `Launch Webcam` button, or plain-Python fallback) and switch live inside the OpenCV window:
  - `1`–`9`: Jump directly to any preset (`1`: `V4-StartupCal30s`, `2`: `V4-ZeroCal`, `3`: `V3C-StartupCal30s`, `4`: `V3C-ZeroCal`, `5`: `V2-StartupCal30s`, `6`: `V2-ZeroCal`, `7`: `V3B-StartupCal30s`, `8`: `V3B-ZeroCal`, `9`: `V1-Baseline`)
  - `n`: Cycle next model | `c`: Restart `25 s` unified calibration | `+`/`-`: Threshold `±0.05` | `b`: Audio beep | `q`/`ESC`: Quit cleanly
- **Post-Session Multi-Model Timeline:** Cell 4 plots `rel_ear`, `PERCLOS_15s`, `raw_prob`, `smoothed_prob` (`V2AlertSmoother`), and `DROWSY` alert intervals shaded by whichever model was active.

### Exported Unseen Test `Fold 5` Annotated `.mp4` Demos
Generated on completely unseen consented (`Image Publishable = YES`) `Fold 5` drivers (`NORMAL` `s51_0` and backlit `DROWSY` `s51_10` for `V2`; `NORMAL` `s60_0` and `DROWSY` `s55_10` for `V1`) in [`notebooks/09_v2_realtime_alert_and_calibration_demo.ipynb`](notebooks/09_v2_realtime_alert_and_calibration_demo.ipynb) and [`notebooks/05_video_inference_and_alert_demo.ipynb`](notebooks/05_video_inference_and_alert_demo.ipynb):
- **V2 Calibrated (`30 s` clips):** [`outputs/demo_videos/v2_demo_normal_unseen_test.mp4`](outputs/demo_videos/v2_demo_normal_unseen_test.mp4) · [`outputs/demo_videos/v2_demo_drowsy_unseen_test.mp4`](outputs/demo_videos/v2_demo_drowsy_unseen_test.mp4)
- **V1 Baseline (`30 s` clips):** [`outputs/demo_videos/demo_normal_unseen_test.mp4`](outputs/demo_videos/demo_normal_unseen_test.mp4) · [`outputs/demo_videos/demo_drowsy_unseen_test.mp4`](outputs/demo_videos/demo_drowsy_unseen_test.mp4)

![V2 Real-Time Alert Dashboard Snapshots on Unseen Fold 5](outputs/figures/09_v2_alert_dashboard_frames.png)

### Interactive Browser Web Cockpit ([`web/`](web/static/index.html) + [`run_web_app.bat`](run_web_app.bat))
Run [`run_web_app.bat`](run_web_app.bat) (or `python -m uvicorn web.app:app --host 127.0.0.1 --port 8000`) and open `http://127.0.0.1:8000` to use the FastAPI + WebSocket browser cockpit across all 9 checkpoints:
- **Live Camera Mode:** `getUserMedia` native preview + canvas face-box/FaceMesh overlays, `10.0 Hz` WebSocket inference, `1`–`9` hotkeys for mid-stream model hot-swapping, `25.0 s` unified calibration, Web Audio API alarm beep, `160×160` ROI & `V3-B` ocular patch insets, and a `30.0 s` temporal attention heatmap strip. Defaults to **`V4-ZeroCal` (`thr = 0.50`)**.
- **Toggleable Real-Time DMS Safeguards Layer (`ON` by default; Web toggle / Notebook 19 hotkey `G`):** Suppresses false `DROWSY` alerts during everyday camera use while preserving raw-model inspection when toggled `OFF`:
  - *Cold-Start Warmup (`5.0 s`):* suppresses `WARNING` and `DROWSY ALERT` during the first `5.0 s` of valid frontal frames (with median left-padding instead of Frame-0 repetition) so startup blinks/exposure ramps never trigger instant alarms.
  - *Head-Pose & Off-Axis Gate (`|yaw| > 22°`, `|pitch| > 20°`, or FaceMesh lost):* monotonic wrap-free 2D FaceMesh pose estimation; pauses `StartupCal30s` baseline accumulation, freezes the sliding biometric/patch buffer, decays `P(DROWSY)` toward neutral, and displays `LOOKING AWAY / HEAD TURNED (Tracking Paused)`.
  - *Talking vs. Yawning Filter:* separates rapid mouth oscillation (`~2.5 s` window) from true sustained yawns (`MAR >= 0.58` held `>= 1.5 s`), clamping mouth cues only while eyes remain genuinely open (`TALKING FILTERED`) so real micro-sleeps still trigger alerts.
  - *Sustained Confirmation Hysteresis (`3.5 s`):* requires `P(DROWSY) >= threshold` for `3.5` consecutive frontal seconds with an intermediate `WARNING` buildup state before firing `DROWSY ALERT`.
- **Video Upload & Sample Lab:** Drag-and-drop video upload (or 1-click unseen `Fold 5` sample selector), **Smart Calibration Guard** (`>= 45 s` self-calibration, optional alert reference clip, or auto-fallback to `ZeroCal` on short `< 45 s` clips), multi-model overlay comparison, click-to-seek timeline chart, and 1-click **CSV / Annotated MP4** export.

---

## 8. Repository Layout & End-to-End 19-Notebook Pipeline

```text
drowsiness-detection/
├── README.md                                  # Project documentation, dual-domain & V1-V4 benchmarks
├── run_web_app.bat                            # 1-click launcher for the local web cockpit (127.0.0.1:8000)
├── web/                                       # FastAPI + WebSockets automotive research web interface
│   ├── app.py                                 # HTTP/WebSocket endpoints, upload jobs, CSV/MP4 export
│   ├── engine.py                              # Unified 9-model registry, 10 Hz MediaPipe stream & batch analyzer
│   └── static/                                # Dark-cockpit HTML5/CSS/JS SPA (canvas overlays, Web Audio, charts)
├── src/                                       # Shared V1 PyTorch & OpenCV modules
│   ├── config.py                              # Paths, 10 Hz / 160x160 constants, banners
│   ├── dataset.py                             # Clip window dataset & augmentation
│   ├── explainability.py                      # Grad-CAM & TemporalAlertSmoother
│   ├── inference.py                           # StreamingDrowsinessPipeline & renderer
│   ├── models.py                              # GrayResNet18_BiGRU_Attn (V1)
│   └── preprocessing.py                       # Upright rotation & MediaPipe face ROI crop
├── notebooks/                                 # Complete reproducible workflow (01-19)
├── models/                                    # Frozen V1 checkpoint + V2/V3-C/V3-B/V4 TorchScript ensembles & JSONs
└── outputs/                                   # Evaluation JSON summaries, publication figures, and .mp4 demos
    ├── figures/
    └── demo_videos/
```

*(Note: `data/raw/` and `data/processed/` containing UTA-RLDD & SUST-DDD videos and extracted sequences are not tracked in the repository; see Section 9 for dataset setup.)*

| # | Notebook | Purpose |
| :---: | :--- | :--- |
| **`01`** | [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) | UTA-RLDD video audit, orientation metadata fix, face ROI sizing |
| **`02`** | [`notebooks/02_data_preparation_and_split.ipynb`](notebooks/02_data_preparation_and_split.ipynb) | `10.0 FPS` `160×160` grayscale face ROI extraction & subject-disjoint manifest |
| **`03`** | [`notebooks/03_model_training.ipynb`](notebooks/03_model_training.ipynb) | `V1` two-stage training (`GrayResNet18_BiGRU_Attn`, frozen-BN protection) |
| **`04`** | [`notebooks/04_evaluation_and_diagnostics.ipynb`](notebooks/04_evaluation_and_diagnostics.ipynb) | `V1` threshold tuning (`tau* = 0.05`), unseen Fold-5 evaluation & Grad-CAM |
| **`05`** | [`notebooks/05_video_inference_and_alert_demo.ipynb`](notebooks/05_video_inference_and_alert_demo.ipynb) | `V1` streaming video inference & `.mp4` demo export |
| **`06`** | [`notebooks/06_v2_biometric_feature_extraction.ipynb`](notebooks/06_v2_biometric_feature_extraction.ipynb) | Thread-safe per-video MediaPipe `FaceMesh` `24`-feature extraction (`ZeroCal` & `StartupCal30s`) |
| **`07`** | [`notebooks/07_v2_model_training_and_calibration.ipynb`](notebooks/07_v2_model_training_and_calibration.ipynb) | `V2` 4-fold CV training, OOF Temperature Scaling & TorchScript ensemble export |
| **`08`** | [`notebooks/08_v2_evaluation_and_v1_comparison.ipynb`](notebooks/08_v2_evaluation_and_v1_comparison.ipynb) | `V2` vs. `V1` unseen Fold-5 evaluation, bootstrap/McNemar & attribution |
| **`09`** | [`notebooks/09_v2_realtime_alert_and_calibration_demo.ipynb`](notebooks/09_v2_realtime_alert_and_calibration_demo.ipynb) | `V2` real-time streaming dashboard & `.mp4` demos on hardest Fold-5 cases |
| **`10`** | [`notebooks/10_v2_live_webcam_test.ipynb`](notebooks/10_v2_live_webcam_test.ipynb) | `V2` interactive live webcam tester |
| **`11`** | [`notebooks/11_v3c_cnn1d_lstm_training.ipynb`](notebooks/11_v3c_cnn1d_lstm_training.ipynb) | `V3-C` (`BioOcularCNN1D_LSTM`) 4-fold CV training, calibration & TorchScript export |
| **`12`** | [`notebooks/12_v3b_ocular_patch_extraction.ipynb`](notebooks/12_v3b_ocular_patch_extraction.ipynb) | `V3-B` tight `24×48` eye-pair & `16×24` mouth `uint8` patch extraction |
| **`13`** | [`notebooks/13_v3b_patch_cnn2d_lstm_training.ipynb`](notebooks/13_v3b_patch_cnn2d_lstm_training.ipynb) | `V3-B` (`OcularPatchCNN2D_LSTM`) 4-fold CV training, calibration & TorchScript export |
| **`14`** | [`notebooks/14_v3_unified_4way_benchmark.ipynb`](notebooks/14_v3_unified_4way_benchmark.ipynb) | Unified 4-way unseen Fold-5 benchmark, confounder audits & saliency analysis |
| **`15`** | [`notebooks/15_multimodel_live_webcam_demo.ipynb`](notebooks/15_multimodel_live_webcam_demo.ipynb) | **Interactive 7-model live webcam launcher & post-session timeline** |
| **`16`** | [`notebooks/16_sust_ddd_biometric_preparation.ipynb`](notebooks/16_sust_ddd_biometric_preparation.ipynb) | External `SUST-DDD` (`2,014` clips, `19` drivers) biometric extraction & `SUST-Val`/`Test` split |
| **`17`** | [`notebooks/17_sust_ddd_external_cross_dataset_benchmark.ipynb`](notebooks/17_sust_ddd_external_cross_dataset_benchmark.ipynb) | Zero-retraining OOD external benchmark & domain-shift diagnostics on `SUST-DDD` |
| **`18`** | [`notebooks/18_v4_multidataset_training_and_benchmark.ipynb`](notebooks/18_v4_multidataset_training_and_benchmark.ipynb) | **`V4` (`V4MultiHorizonBioNet`) joint `UTA+SUST` training, calibration & dual unseen Fold-5 benchmark** |
| **`19`** | [`notebooks/19_v4_multimodel_live_webcam_demo.ipynb`](notebooks/19_v4_multimodel_live_webcam_demo.ipynb) | **Interactive 9-model live webcam launcher (`V4` + `V3-C` + `V2` + `V3-B` + `V1`) & session timeline** |

---

## 9. Environment Setup, Reproducibility & Citation

### Running Live Webcam Inference with Included Checkpoints
All 9 frozen checkpoints in [`models/`](models/) are self-contained and ready for live inference without downloading UTA-RLDD or SUST-DDD:

```bash
conda create -n drowsiness-detection python=3.11 -y
conda activate drowsiness-detection

# Install PyTorch (CUDA 12.x build recommended; CPU fallback also supported)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install mediapipe==0.10.21 opencv-contrib-python==4.11.0.86 protobuf==4.25.8 numpy pandas scipy scikit-learn matplotlib seaborn ipywidgets jupyter nbformat nbclient fastapi uvicorn websockets python-multipart
python -m ipykernel install --user --name drowsiness-detection --display-name "Python (drowsiness-detection)"
```

Launch the web cockpit with **`run_web_app.bat`** (or `python -m uvicorn web.app:app --host 127.0.0.1 --port 8000` -> `http://127.0.0.1:8000`), or open [`notebooks/19_v4_multimodel_live_webcam_demo.ipynb`](notebooks/19_v4_multimodel_live_webcam_demo.ipynb) under kernel **`Python (drowsiness-detection)`**.

### Reproducing Full Training on UTA-RLDD & SUST-DDD
1. Obtain **`UTA-RLDD`** (`Fold1`–`Fold5` under `data/raw/UTA_RLDD/`) and **`SUST-DDD`** (`drowsiness/` and `not drowsiness/` under `data/raw/SUST_DDD/`).
2. Execute Notebooks `01`–`02` (`160×160` face ROIs), `06` (`24` biometric features), `07` (`V2`), `11` (`V3-C`), `12`–`13` (`V3-B`), `14` (`UTA` 4-way benchmark), `16`–`17` (`SUST-DDD` prep & zero-shot OOD benchmark), and `18` (`V4` joint training & dual Fold-5 benchmark) top-to-bottom.

### Citation
If you use this codebase or benchmark findings, please cite **both** datasets:

```bibtex
@inproceedings{ghoddoosian2019realistic,
  title={A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection},
  author={Ghoddoosian, Reza and Galib, Marnim and Athitsos, Vassilis},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)},
  year={2019},
  doi={10.1109/CVPRW.2019.00027}
}

@inproceedings{yilmaz2022sust,
  title={SUST-DDD: A Real-Drive Dataset for Driver Drowsiness Detection},
  author={Kavalc{\i} Y{\i}lmaz, Esra and Ak{\c{c}}ayol, M. Ali},
  booktitle={Proceedings of the 31st Conference of Open Innovations Association (FRUCT)},
  pages={416--421},
  year={2022},
  doi={10.5281/zenodo.6519933}
}
```
