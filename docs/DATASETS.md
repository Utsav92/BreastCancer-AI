# Dataset acquisition and provenance

The registry separates source collection descriptions from actual local counts. `DATASET_MANIFEST.csv` is generated from acquisition receipts. Unknown patient/image counts remain blank; expected source sizes never appear as local acquisition counts. Source SHA-256 checksums live in the canonical sample index. Dataset terms must be reviewed independently of the code license.

## Verified references

- [Wisconsin Diagnostic Breast Cancer, UCI](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic): 569 observations, 30 features derived from digitized FNA images. Acquired via sklearn's bundled loader; malignant labels are remapped to 1.
- [BUSI mirror](https://huggingface.co/datasets/MedOtter/BUSI), [original paper](https://doi.org/10.1016/j.dib.2019.104863): the mirror exposes 780 images, masks and three source categories, and declares CC BY 4.0. Acquisition samples 24 per category with seed 42 and records the mirror revision. The dataset viewer serves JPEG derivatives; acquired files retain actual byte checksums even when their local extension is `.png`. Do not use them as lossless original medical assets. Reliable patient IDs are absent.
- [BreaKHis official source](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-BreakHis/): the table lists 7,909 images across magnifications, while prose elsewhere lists 9,109. The table's benign/malignant subtotals also contain inconsistencies. The source has both noncommercial research wording and a CC BY 4.0 footer. Verify the release and clarify applicable terms before acquisition/use. Patient identifiers must be parsed from source filenames and checked against release documentation.
- [CBIS-DDSM](https://www.cancerimagingarchive.net/collection/cbis-ddsm/): use official pathology/ROI metadata and preserve official partitions. NBIA Data Retriever can acquire selected cases. Audit patient overlap before training. No archive was automatically downloaded.
- [VinDr-Mammo v1.0.0](https://physionet.org/content/vindr-mammo/1.0.0/): restricted access through PhysioNet credentialing/agreement. Its assessment/density labels are not pathology-confirmed malignancy labels. Four image slots are grouped by examination and source patient.
- [Duke Breast Cancer MRI](https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/): 922 invasive-cancer patients; source version 3 lists CC BY-NC 4.0. This cohort cannot provide a benign-versus-malignant screening benchmark. TCIA warns that substituted Frame of Reference UIDs may be unreliable for alignment. Validate orientation, position and sequence metadata; never align series by UID alone.
- [BreastDCEDL I-SPY2](https://www.cancerimagingarchive.net/analysis-result/breastdcedl_ispy2/): version 1 (2025-12-23) lists 982 patients, pretreatment NIfTI volumes, source-defined partitions, clinical data and CC BY 4.0. The collection is approximately 54 GB and uses the collection's transfer workflow. No full archive was acquired. Preserve source partitions, review clinical timing and adjudicate pCR outcome availability.
- [Advanced MRI Breast Lesions](https://www.cancerimagingarchive.net/collection/advanced-mri-breast-lesions/): version 2 lists 632 imaging subjects but clinical support for 200 patients. CC BY 4.0 is listed. Only genuinely matched, labeled patients qualify for supervised paired experiments. The full collection is over 600 GB and is not automatically acquired.

Source pages were checked during implementation. Some TCIA direct page fetches failed, and their official indexed descriptions were consulted instead. Always recheck the collection's current access instructions and terms before use.

## Canonical index

Import a JSON list from within `data/`. Real file paths must exist under the project's `data` directory. Example schema below is illustrative and intentionally contains placeholders; it is not a medical record:

```json
[
  {
    "sample_id": "SOURCE_SAMPLE_ID",
    "patient_id": "RELIABLE_SOURCE_PATIENT_ID",
    "path": "data/raw/collection/source-image.png",
    "label": 0,
    "task": "source_supported_characterization",
    "label_provenance": "Official metadata file, field, version and mapping",
    "modality": "histopathology",
    "split": "train",
    "approved_public": false
  }
]
```

Integer class labels must be contiguous from zero. `split` is optional when no official partition exists; when supplied, every row must have an official train/val/test assignment (train/test-only imports derive a validation partition strictly from official training groups). Training fails if patients or duplicate groups overlap official partitions. Imported samples default to hidden from the demonstration interface. Mark only approved public research assets for dashboard use after provenance review.

Optional fields:

- Segmentation: `mask` path, matching image geometry. Normal cases need explicit reference empty masks.
- Detection: pixel-coordinate `boxes: [[x1,y1,x2,y2]]`, `box_labels: [0]`, and annotation provenance. Label categories must be grounded in actual lesion annotations.
- BreaKHis: magnification and subtype from official metadata. Binary and eight-subtype experiments require their own reviewed mappings and sufficient patients per class.
- MRI: a canonical NIfTI path or geometry-documented `.npy`, optional `roi_slice` with annotation provenance. Slice extraction uses canonical RAS axes. A `.npy` path assumes canonical x/y/z orientation and must be documented by the importer.
- Multiview: `views: {"L_CC": "...", "R_CC": "...", "L_MLO": "...", "R_MLO": "..."}` and `breast_labels: [left_label,right_label]`; missing labels are -1 and missing views are explicit empty slots. Use reviewed high-resolution crops for memory-limited experiments; a single downsampled full image is not a lesion-information-preserving pipeline.
- Paired fusion: `imaging_patient_id` and `clinical_patient_id` must equal `patient_id`; `clinical_numeric` and `clinical_categorical` retain only source-observed values. Missing values are not fabricated; training-fitted imputation is a model preprocessing operation. The current fusion trainer consumes an indexed 2D MRI crop; 3D MRI features require a cohort-specific extraction step.
- I-SPY2: `prediction_time` plus `feature_times` for every clinical input. Use timezone-aware ISO timestamps or consistent relative numerical times. All variables must be available by the prediction time. Outcome-revealing fields are rejected. This guard cannot replace expert review of variable meaning.

Patient-level partitions use stratified grouped folds approximating 70/15/15. Small cohorts can have imperfect class balance. Inspect partition support; do not silently claim exact proportions or patient independence where identifiers are unknown. External validation cohorts must remain separate and have compatible targets.

