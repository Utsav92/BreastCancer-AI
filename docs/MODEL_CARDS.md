# Model cards

**FOR RESEARCH AND EDUCATIONAL USE ONLY — NOT FOR CLINICAL DIAGNOSIS.**

Each trained model has a machine-readable record in `experiments/<run>/result.json`: dataset, version, artifact path, partition seed, task, metrics, calibration, limits and applicable system measurements. `best.pt` and `last.pt` use `weights_only=True` loading. Classical `joblib` artifacts require a trusted local source.

| Model | Intended research task | Actual evidence / restrictions |
|---|---|---|
| Logistic Regression and classical baselines | WDBC FNA feature classification | Trained on one small source dataset. Identical stratified partitions; train-only search; validation calibration/threshold. No routine-clinical-record claim. |
| Tabular MLP | WDBC comparison | Random initialization, BCE logits, training-fitted scaler. Deep learning superiority is not presumed. |
| BreastNet-CNN | Single-modality image labels | Randomly initialized residual encoder, group normalization, spatial dropout. BUSI subset training completed; no mammography/pathology performance transfer claim. |
| ViT | Image-label research | Custom patch embeddings, four attention blocks, learned position/class tokens. BUSI subset run completed. Attention weights are not clinical explanations. |
| U-Net | Source-annotated lesion masks | Four skip-connected decoder stages. BUSI subset training completed; empty-mask cases included. No physical dimension inference. |
| Lesion FPN | Lesion localization | Anchor-free three-level network, objectness, class and box losses, CPU NMS. BUSI mask-derived boxes can validate the training pipeline. They do not establish expert-box or mammography detection performance. |
| PathologyNet | Patch/bag tissue classification | Multiscale shared CNN, attention pooling. Architecture tested using synthetic tensors. Real BreaKHis training requires verified patient IDs/terms. |
| MultiViewMammo | Breast-level assessment | Four source view slots, laterality/view embeddings, transformer fusion and per-breast heads. Missing breasts have masked targets. No pathology relabeling. |
| MRIEncoder | Source-supported MRI characterization | 2D, 2.5D slice pooling, compact 3D variants. Synthetic forward/backward validation; no real MRI cohort training. |
| BreastFusion-Mini | Paired MRI and clinical characterization/response | Concatenation, gated and cross-attention variants; missing modality masks. Requires actual source patient pairing. No treatment recommendations. |
| BreastFM-Mini | Experimental compact representation learning | Modality encoders, shared transformer, reconstruction/classification/localization/segmentation heads. Single-modality masked/denoising/contrastive commands available. Cross-modal objectives require a verified paired dataset and are not claimed to have been executed. |

## Evaluation and uncertainty

Malignant is the positive class for WDBC. BUSI three-class order is benign, malignant, normal. Do not compare class-label scores with patient risk. Platt calibration and neural temperature scaling are fitted on validation data. The fixed demonstration abstention threshold is exploratory; it is neither a validated safety system nor an out-of-distribution detector. MC-dropout and ensemble helpers are available for research but no successful uncertainty performance is presumed.

The scientific report records the actual run results. Wisconsin bootstrap intervals use sample resampling because patient IDs are absent. Patient-level interval helpers require reliable groups. Demographic/scanner subgroup results, robust OOD validation and external cohort transfer are not yet measured. The short BUSI runs underfit; normal empty masks can inflate mean segmentation Dice, so foreground-only and empty-mask analyses are required before drawing conclusions.

## Failure modes

Dataset source artifacts, text overlays, acquisition differences, duplicate leakage, missing metadata, rare labels and annotation errors may dominate learned behavior. Heatmap stability is not explanation correctness. High performance on a small WDBC test split is not clinical validation. MRI orientation, DICOM codecs and source metadata require cohort-specific checks; registration is not inferred from unreliable UIDs. Model architecture correctness is different from clinically meaningful learning.

