# Demo provenance

FOR RESEARCH AND EDUCATIONAL USE ONLY — NOT FOR CLINICAL DIAGNOSIS.

120-second ultrasound demonstration. Images are public BUSI source assets. Dataset labels and source-mask contours are reference annotations, separate from the saved model output.

Model: busi-cnn-20261129-151251-cc997d__cnn; version 0.1.0; 3 training epochs.
Calibrated scores use temperature 20.085404. Exploratory abstention threshold: maximum class score < 0.65. All 12 cases abstained.

| Scan | Source label | Partition | Raw top class | Actual decision |
|---|---|---|---|---|
| normal_61 | normal | test | malignant | abstained |
| benign_350 | benign | test | malignant | abstained |
| malignant_197 | malignant | test | malignant | abstained |
| normal_85 | normal | test | normal | abstained |
| benign_139 | benign | test | malignant | abstained |
| malignant_90 | malignant | test | malignant | abstained |
| normal_42 | normal | test | malignant | abstained |
| benign_294 | benign | test | malignant | abstained |
| malignant_120 | malignant | test | malignant | abstained |
| normal_45 | normal | test | malignant | abstained |
| benign_141 | benign | test | malignant | abstained |
| malignant_144 | malignant | validation — used for calibration | malignant | abstained |

Four distinct source-annotated scans per category. Test first, then validation to complete category balance. No training images selected; validation was used for calibration. Curated demonstration, not an evaluation cohort.

Source: https://huggingface.co/datasets/MedOtter/BUSI

Original paper: https://doi.org/10.1016/j.dib.2019.104863

License: CC BY 4.0 as declared by mirror; source citation required

Limitations:
- Source labels are separate from model outputs
- Weak development model; abstention does not imply a negative finding
- Patient identifiers unavailable; patient independence cannot be guaranteed
- Public viewer JPEG derivatives; reference contours are annotations, not AI detections
- For research and education only; not for clinical diagnosis

Video is silent. The connected music catalog returned a reauthentication error; no replacement music or voice was fabricated.