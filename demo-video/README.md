# BreastCancer AI — two-minute ultrasound demo

The delivered MP4 is `renders/BreastCancer-AI-2-minute-demo.mp4`: 1920 × 1080, 30 fps, 120 seconds, silent.

The video shows **12 distinct real public BUSI scans**, with four normal, four benign and four malignant **dataset labels**. The saved CNN's actual calibrated scores and abstentions are separate from those labels. It abstains on all twelve scans. Reference contours are actual dataset annotations, not predicted detections. This is a research demonstration, not a validated diagnostic or an evaluation cohort.

The user selected existing ultrasound scans and actual model outputs instead of mammography X-rays. Eleven samples are from the model's test partition; one malignant validation sample was also used during calibration and is explicitly marked. No training images were selected. Patient identifiers are not available.

## Inspect and edit

- `cases.json`: actual per-scan scores, model IDs, partition, labels and checksums.
- `scan-results.csv`: compact result table.
- `DEMO_PROVENANCE.md`: source citations and boundaries.
- `SPEC.md` and `STORYBOARD.md`: exact timing and visual contract.
- `compositions/`: one editable scene per case, plus explanation and summary.
- `review/`: beat, seam and phone review sheets.
- `delivery-verification.json`: actual encoded-file metadata and decoded-frame verification.
- `renders/delivery-contact-sheet.jpg`: representative frames decoded from the actual MP4.

From this directory, the generated package scripts open the HyperFrames preview, check and render using the pinned CLI version. The root project's `scripts/prepare_demo_video.py` exports actual source and model data; `scripts/build_demo_video.py` authors the scenes; `scripts/verify_demo_video.py` validates the final MP4.

The video is deliberately silent because the connected music service required reauthentication. No voiceover was requested. Add licensed music in HyperFrames after reconnecting the media service if desired. Original image pixels were not recolored or stylized.

**FOR RESEARCH AND EDUCATIONAL USE ONLY — NOT FOR CLINICAL DIAGNOSIS.**

