GOAL: Show twelve genuine public ultrasound scans, their normal/benign/malignant dataset labels, and actual saved CNN scores and abstentions without implying clinical diagnosis.
OUTPUT: HyperFrames, 1920 x 1080, 30 fps, H.264 MP4, silent.
TIME: 120 seconds x 30 = 3600 frames.
LOOK: Home workbench #101416, panel #192225, foreground #edf4f1; normal #a0ddc7, benign #a9c9ee, malignant #e9b2c6, abstention #eed09b. No image color grading. Self-hosted Manrope; headings 68–92px, output 60px, body 32px, essential provenance 28px. 110px side margins. Flat photographic imaging plates, 1px separators, zero decorative glow/shadow/grain.
OBJECTS: Real BUSI images; source-mask contours explicitly labeled reference annotations; actual three-class CNN scores; distinct source label and model decision; scan count and dataset sample IDs, never invented patient IDs.
MOTION: One image/label handoff per case, 0.35s power3.out; score bars grow once over 1.2s using the registry animated-bar-chart custom-property pattern. Reference annotation appears after 3.4s. Hold the completed scan for reading. No synthetic scan lines, diagnostic beeps, image morphing or drifting pixels.
SHOTS:
0–8s / frames 0–239: 12-scan overview; real images visible at frame zero; four source examples per category.
8–14s / frames 240–419: Explain source label versus model output; source labels do not equal AI diagnoses.
14–98s / frames 420–2939: Twelve distinct scans, seven seconds each; source image and label, calibrated class scores, actual abstention, raw top class, data partition and reference annotation.
98–110s / frames 2940–3299: Twelve-scan review board; measured abstention count; curated demo, not a performance cohort.
110–120s / frames 3300–3599: Source, model provenance, patient-ID limitation, and research-only close.
BANNED: Fabricated medical imagery or metrics; treating source labels as AI predictions; changing source image contrast/color; simulated detection effects; small floating UI in a dark void; glows; unlabelled heatmaps; decorative particles; continuous zoom; invented patient names; clinical risk percentages; an assurance that normal means cancer-free.
QA: Inspect all twelve case midpoints, opening frame, transitions, reference outline alignment, summary counts and final frame. Check exact 120s/1920x1080/30fps with ffprobe. Verify every video case against cases.json and source checksums. All twelve actual model decisions are abstentions. Eleven scans are test-partition images; one malignant scan is validation and was used for calibration.

