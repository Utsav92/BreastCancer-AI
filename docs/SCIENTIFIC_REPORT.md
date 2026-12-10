# Scientific development report

FOR RESEARCH AND EDUCATIONAL USE ONLY — NOT FOR CLINICAL DIAGNOSIS.

Generated: 2026-11-30T04:50:11.941612+00:00
Execution host: Windows AMD64; MPS was not validated on this host.

## Measured experiments

Only completed runs with persisted artifacts are reported. These are development results on small cohorts, not clinical validation.

| Model | Dataset | Test n | ROC-AUC | Balanced accuracy | Foreground Dice | Epochs |
|---|---|---:|---:|---:|---:|---:|
| Tabular MLP | wisconsin | 86 | 1.0000 | 1.0000 | — | 1 |
| Lesion FPN | busi | — | — | — | — | 2 |
| Vision Transformer | busi | 11 | 0.5040 | 0.3333 | — | 3 |
| U-Net | busi | 11 | — | — | 0.0000 | 3 |
| BreastNet-CNN | busi | 11 | 0.5595 | 0.4167 | — | 3 |
| Tabular MLP | wisconsin | 86 | 1.0000 | 1.0000 | — | 20 |
| Logistic Regression | wisconsin | 86 | 1.0000 | 0.9844 | — | N/A |
| Support Vector Machine | wisconsin | 86 | 1.0000 | 1.0000 | — | N/A |
| K-Nearest Neighbors | wisconsin | 86 | 0.9974 | 0.9688 | — | N/A |
| Decision Tree | wisconsin | 86 | 0.9505 | 0.9317 | — | N/A |
| Random Forest | wisconsin | 86 | 0.9988 | 0.9844 | — | N/A |
| Extra Trees | wisconsin | 86 | 1.0000 | 0.9844 | — | N/A |
| Gradient Boosting | wisconsin | 86 | 0.9988 | 0.9595 | — | N/A |
| Naive Bayes | wisconsin | 86 | 0.9977 | 0.9815 | — | N/A |
| XGBoost | wisconsin | 86 | 0.9994 | 0.9844 | — | N/A |
| LightGBM | wisconsin | 86 | 1.0000 | 0.9844 | — | N/A |

## Localization development results

Targets are derived from BUSI source masks; these are not expert bounding-box or mammography results.

| Model | Test images | AP at IoU 0.5 | Lesion sensitivity | False positives / image |
|---|---:|---:|---:|---:|
| Lesion FPN | 11 | 0.0012 | 0.2857 | 126.0000 |

## Experimental representation comparison

One labeled training epoch per classifier; the pretrained arm also received one unlabeled masked-reconstruction epoch. Compute budgets therefore differ. Single-seed, same-subset results do not establish a foundation-model or transfer advantage.

| Initialization | Task | Epochs | Final validation loss | Test ROC-AUC | Test balanced accuracy |
|---|---|---:|---:|---:|---:|
| random | supervised classification | 1 | 1.1387 | 0.6369 | 0.3333 |
| supplied pretrained checkpoint | supervised classification | 1 | 1.1353 | 0.6369 | 0.3333 |
| random | masked | 1 | 0.1388 | — | — |

## Provenance and validation boundaries

Wisconsin uses the bundled scikit-learn WDBC dataset (569 observations, malignant=1). All models use the same seeded 398/85/86 development partitions. Preprocessing and three-fold randomized searches fit training data only. Calibration and decision thresholds use validation data; each completed run evaluates its held-out test partition once. Repeated runs on the same test set are development comparisons, not fresh external evidence. The sklearn loader does not supply patient IDs.

BUSI acquisition uses a seeded stratified public subset and records a mirror revision and per-file SHA-256 checksums. The Hugging Face viewer serves JPEG derivatives, including masks; these are not original lossless source assets. Masks are thresholded at 127. This can alter boundaries and must be considered before segmentation research. Exact and candidate near duplicates are connected into split groups before train/validation/test splitting. Near-duplicate review is conservative and automatic; there has been no expert annotation adjudication. Reliable patient IDs are unavailable, so patient-level independence cannot be guaranteed.

Classification ROC-AUC bootstrap intervals on Wisconsin resample observations, not verified patients. Unknown demographics/scanners/institutions are reported as unavailable. Subset imaging results do not establish robust generalization. No external validation, clinical validation, prospective validation, or regulator assessment has been completed.

## Dataset status

- **Wisconsin Diagnostic**: available; 569 local samples. Cite Wolberg, Street and Mangasarian; FNA-derived features, not routine clinical records
- **BUSI**: public subset; 72 local samples. Cite Al-Dhabyani et al.; patient IDs unavailable; mirror provenance must be considered
- **CBIS-DDSM**: awaiting acquisition; 0 local samples. NBIA acquisition; preserve official partitions and audit overlap; label mapping requires pathology metadata
- **BreaKHis**: awaiting acquisition; 0 local samples. Cite Spanhol et al.; patient-grouped partitions; source count inconsistencies documented
- **VinDr-Mammo**: awaiting acquisition; 0 local samples. Credentialing and signed agreement; BI-RADS is assessment, not pathology
- **Duke Breast Cancer MRI**: awaiting acquisition; 0 local samples. Invasive cancer cohort; cannot establish benign-versus-malignant screening performance; substituted Frame of Reference UIDs may be unreliable for alignment
- **BreastDCEDL I-SPY2**: awaiting acquisition; 0 local samples. Pre-prediction-time variables only; retrospective pCR research; no treatment advice
- **Advanced MRI Breast Lesions**: awaiting acquisition; 0 local samples. Use only verified histology and paired records; clinical supporting data covers 200 source patients, not all 632 imaging subjects

## Observed imaging failures and uncompleted evidence

The three-epoch BUSI U-Net predicted empty masks for all seven lesion test cases: foreground Dice 0.0. Four normal empty-mask cases scored Dice 1.0, inflating all-case mean Dice to 0.3636. CNN balanced accuracy was 0.4167 and ViT 0.3333 on eleven held-out subset images. These observed failures must not be interpreted as useful medical performance.

Mammography, histopathology, MRI, paired imaging/clinical fusion and treatment-response models have architectural implementations and synthetic validation, but no real-cohort training results unless explicitly listed above. Manual acquisition, license review, verified label mapping and reliable source identifiers are required. Longer multi-seed foundation experiments and independent cross-dataset transfer remain unmeasured; the one-epoch comparison above does not establish representation quality.

Peak memory values are sampled process RSS and can miss transient allocations. MPS unified-memory peaks require profiling on an Apple Silicon host. Attention weights and saliency maps do not establish clinically meaningful explanations. Abstention thresholds are exploratory and have not been validated as a safety mechanism.