# BreastCancer AI

**FOR RESEARCH AND EDUCATIONAL USE ONLY — NOT FOR CLINICAL DIAGNOSIS.**

A local research workbench with actual dataset acquisition, PyTorch architectures, scikit-learn comparisons, saved checkpoints, scientific evaluation, FastAPI inference and a React dashboard. Scores are loaded from experiment artifacts; an untrained model cannot produce a prediction through the API.

## Two-minute demo

[![BreastCancer AI ultrasound demo](demo-video/renders/delivery-contact-sheet.jpg)](demo-video/renders/BreastCancer-AI-2-minute-demo.mp4?raw=true)

[Watch or download the 1080p demo](demo-video/renders/BreastCancer-AI-2-minute-demo.mp4?raw=true). It shows twelve real public ultrasound scans: four normal, four benign and four malignant **source annotations**, separately from actual saved model scores. The current development CNN abstains on all twelve scans. The video is silent and is not a clinical diagnostic demonstration. [Per-scan provenance and results](demo-video/DEMO_PROVENANCE.md).

The public repository includes source code, experiment reports, the editable demo project and its twelve attributed public sample assets. Bulk datasets, training checkpoints, virtual environments and caches are excluded. Follow the acquisition/training commands below to generate local data and checkpoints; a fresh clone initially shows acquisition and training states rather than fabricated predictions.

## Current evidence

The delivered workspace includes the bundled Wisconsin dataset and a seeded 72-image public BUSI subset (24 source images per category). Ten classical models, a tabular MLP, BreastNet-CNN, U-Net, ViT, a mask-derived-box detector and compact masked-reconstruction pretraining have completed development training. See [the generated scientific report](docs/SCIENTIFIC_REPORT.md) for measured results and [validation records](docs/VALIDATION.md) for executed checks. Short imaging experiments are pipeline validation, not evidence of useful diagnostic performance.

Mammography, BreaKHis, MRI, paired clinical fusion and treatment-response collections have local adapters and training implementations. Their real-cohort training requires acquisition, verified labels and license/access review. The MRI dashboard starts with an explicitly synthetic geometry fixture. It never passes that fixture off as a patient scan.

## Start on Apple Silicon (Python 3.11)

```bash
cd BreastCancer-AI
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Optional classical baselines, SHAP, stain normalization and DICOM codecs:
brew install libomp
python -m pip install -r requirements-optional.txt
python -m pytest -q
```

PyTorch selects Apple MPS when available and CPU otherwise. No CUDA package is required. MPS was **not** tested on the Windows implementation host. For an unsupported operation, use `device: cpu` in a YAML config; `PYTORCH_ENABLE_MPS_FALLBACK=1` can enable supported PyTorch CPU fallbacks when set before importing torch. This is not a guarantee that every third-party operation supports MPS.

```bash
cd frontend
npm ci
npm run build
cd ..
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8018
```

Open [the local dashboard](http://127.0.0.1:8018) and [interactive API documentation](http://127.0.0.1:8018/docs). The backend serves a built frontend when `frontend/dist` exists. For UI development, run `npm run dev` from `frontend` in another terminal and open [the Vite dashboard](http://127.0.0.1:5178). Vite proxies `/api` to port 8018.

On Windows activate the environment with `.venv\Scripts\Activate.ps1`. Do not publish these services to a public interface. The API validates loopback host headers and accepts indexed public sample IDs instead of private medical file uploads.

## Reproduce actual experiments

```bash
python -m scripts.acquire wisconsin
python -m scripts.train --architecture classical --search-iterations 3
python -m scripts.train --architecture mlp --epochs 35

# Representative public subset; never downloads full MRI/mammography archives:
python -m scripts.acquire busi --per-class 24
python -m scripts.audit data/processed/busi/index.json
python -m scripts.train --dataset busi --architecture cnn --config configs/smoke.yaml
python -m scripts.train --dataset busi --architecture unet --config configs/smoke.yaml
python -m scripts.train --dataset busi --architecture vit --config configs/smoke.yaml

# Real masks -> derived research localization targets, not expert box annotations:
python -m scripts.derive_boxes
python -m scripts.train --dataset busi --architecture detector --config configs/smoke.yaml

# Compact representation research, separate from downstream evaluation:
python -m scripts.pretrain --dataset busi --epochs 3 --objective masked
# Substitute the actual checkpoint printed by the preceding command:
python -m scripts.pretrain --dataset busi --epochs 3 --checkpoint experiments/RUN/best.pt --fine-tune

python -m scripts.report
python -m tensorboard.main --logdir experiments
```

`configs/default.yaml` uses small batches, accumulation, clipping and early stopping. Each run writes its seed, explicit partition IDs, learning curves, best/last checkpoints, optimizer/scheduler state and measured memory. Exact epoch-boundary resumption for CNN/ViT/U-Net is available with:

```bash
python -m scripts.resume experiments/RUN/last.pt --dataset busi --architecture cnn
```

The original configuration must match. Training resumes to the original epoch budget; this command does not extend it or silently change splits. Resume should be followed by a fresh explicit evaluation/report step before registering revised metrics. MPS reproducibility is not guaranteed to be bit-exact across hardware/software versions.

## Additional cohorts

Read [DATASETS.md](docs/DATASETS.md) and prepare an index with source-grounded labels and reliable source identifiers. After official acquisition:

```bash
python -m scripts.acquire breakhis --index data/raw/breakhis-index.json
python -m scripts.train --dataset breakhis --architecture pathology
python -m scripts.acquire duke_mri --index data/raw/duke-index.json
python -m scripts.train --dataset duke_mri --architecture mri25d
python -m scripts.train --dataset duke_mri --architecture mri3d
python -m scripts.train --dataset duke_mri --architecture fusion
python -m scripts.acquire ispy2 --index data/raw/ispy2-index.json
python -m scripts.clinical_baseline --dataset ispy2 --estimator logistic
python -m scripts.clinical_baseline --dataset ispy2 --estimator xgboost
```

Use task-specific review before training. Mammography configs must explicitly declare reviewed lesion patches with `lesion_patches: true`; low-resolution whole-mammogram experiments are rejected by the generic trainer. Multiview canonical records carry four view slots and two breast labels. The clinical encoder fits imputation/scaling/vocabularies on training patients only. The fusion dataset rejects mismatched source patient identifiers.

## Components

| Area | Implementation |
|---|---|
| Classical models | Leakage-aware sklearn pipelines; randomized search; validation Platt calibration; exported joblib pipelines; permutation importance |
| Custom networks | MLP, residual CNN, U-Net, anchor-free FPN, ViT, multiscale attention pathology, four-view attention fusion, 2.5D/3D MRI, gated paired fusion, compact representation model |
| Evaluation | ROC/PR, confusion matrix, specificity, balanced accuracy, Brier/ECE/reliability, bootstrap intervals, Dice/IoU/Hausdorff, lesion matching/FROC/AP50 |
| Explanations | Grad-CAM, Grad-CAM++, integrated gradients, occlusion, optional SHAP; no heatmap implies a diagnosis |
| Dashboard | Ten research sections, measured ledgers, actual inference, model training jobs, attribution overlays, explicit access blockers, VTK synthetic volume fixture |

## Governance and limitations

WDBC features originate in FNA images, not ordinary patient medical records. BUSI patient identifiers are unavailable; duplicate grouping cannot guarantee patient independence. Viewer images/masks are JPEG derivatives: segmentation boundaries can differ from original lossless files. Calibration outputs are model scores, not individual cancer risk. Test sets must not be used for tuning. No external validation or subgroup fairness claim has been established. MRI series loading rejects mixed/irregular geometry; advanced acquisition protocols need dedicated validation. Dataset-specific full converters, clinical endpoint adjudication and original-lossless-data studies remain necessary for publication-quality work.

Only load locally produced, trusted joblib artifacts: pickle-based formats can execute code. Keep artifacts under your control. Do not commit patient data or share the workspace through public hosting. Source dataset licenses remain separate from this project's MIT code license.

Clinical deployment would require independent clinical validation, regulatory assessment, professional oversight and an appropriate quality-management process. This software does not provide diagnoses, treatment plans, or assurances about an individual's health.


Original runtime and font notices are bundled under `frontend/public/assets/licenses` and served with production assets.
