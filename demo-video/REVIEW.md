# Video review

## Creative decision

Selected the scan-review storyline: actual photographs fill the imaging plate, with source annotations and saved CNN outputs explicitly separated. Twelve distinct public scans are shown for seven seconds each. Normal/benign/malignant colors encode source labels only. Reference contours come from actual BUSI masks and are labeled as annotations, not model detections. No source-pixel grading or generated medical imagery was used.

The unbuilt alternatives are the single-case reference-versus-inference walkthrough and the three-cohort editorial sort; see STORYLINES.md.

## Measured checks

- HyperFrames 0.10.2 check passed: no lint errors, no runtime errors, no layout errors, and all 78 sampled text contrast checks passed.
- Root duration is 120 seconds; composition is 1920 × 1080 at 30 fps.
- Twelve source-asset export checksums, unique sample IDs and real inference receipts were verified.
- Four normal, four benign and four malignant **source labels** are present.
- The saved development CNN abstains on all twelve cases. No confident diagnoses were manufactured.
- Eleven displayed scans are from the test partition. The twelfth is a malignant validation scan, visibly marked as having been used for calibration. This balanced demo is not a performance evaluation cohort.

## Visual inspection

Inspected opening, every scene on beat sheets, the seam strips and the phone sheets. A separate fresh reviewer inspected STORYBOARD.md and all three combined review sheets and reported: **No P0/P1 issues found.** Labels fit; reference contours align with source images; the actual abstention is distinct from the dataset label.

The weakest aspect is the development model itself: calibrated scores are close to uniform, so every case abstains. That scientific limitation is preserved, not hidden. A future video could use a separately validated, stronger checkpoint; the demo must never be edited to imply accuracy it has not measured.

## Intentional warnings and omissions

- The intro and summary each contain twelve image clips because they are twelve-scan contact sheets. The timeline-density warnings are retained intentionally.
- The checker flags some three-to-four-second still periods. These are deliberate reading/scan-inspection holds, not a broken seek loop. Source pixels remain stationary for honest comparison.
- The video is silent. The connected music catalog returned a reauthentication error. There is no voiceover, artificial diagnostic beep or synthesized replacement music. Sound was neither heard nor claimed to have been reviewed.
- The renderer reports that six installed HyperFrames skill documents have optional updates. The pinned CLI used for checks/rendering is 0.10.2; no host skills were changed.

## Delivery verification

Final MP4 metadata and decoded-frame checks are recorded in `delivery-verification.json` after encoding completes. The file is not declared delivered until those checks pass.

