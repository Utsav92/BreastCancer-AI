# Storyboard

A two-minute silent research demo of twelve real BUSI ultrasound scans. Source labels and actual saved CNN outputs are visibly separate. All twelve model decisions are abstentions. Source contours are dataset reference annotations, never model detections. Patient IDs are unavailable.

| Time | Scene | Required visible content |
|---|---|---|
| 0–8 | Overview | Twelve real source images, three source labels, research-only footer |
| 8–14 | How to read | Source annotation versus actual model outputs; class scores are not patient risk |
| 14–21 | normal_61 | Actual ultrasound image; normal source label; abstention; real class scores; reference outline or empty mask; test |
| 21–28 | benign_350 | Actual ultrasound image; benign source label; abstention; real class scores; reference outline or empty mask; test |
| 28–35 | malignant_197 | Actual ultrasound image; malignant source label; abstention; real class scores; reference outline or empty mask; test |
| 35–42 | normal_85 | Actual ultrasound image; normal source label; abstention; real class scores; reference outline or empty mask; test |
| 42–49 | benign_139 | Actual ultrasound image; benign source label; abstention; real class scores; reference outline or empty mask; test |
| 49–56 | malignant_90 | Actual ultrasound image; malignant source label; abstention; real class scores; reference outline or empty mask; test |
| 56–63 | normal_42 | Actual ultrasound image; normal source label; abstention; real class scores; reference outline or empty mask; test |
| 63–70 | benign_294 | Actual ultrasound image; benign source label; abstention; real class scores; reference outline or empty mask; test |
| 70–77 | malignant_120 | Actual ultrasound image; malignant source label; abstention; real class scores; reference outline or empty mask; test |
| 77–84 | normal_45 | Actual ultrasound image; normal source label; abstention; real class scores; reference outline or empty mask; test |
| 84–91 | benign_141 | Actual ultrasound image; benign source label; abstention; real class scores; reference outline or empty mask; test |
| 91–98 | malignant_144 | Actual ultrasound image; malignant source label; abstention; real class scores; reference outline or empty mask; validation — used for calibration |
| 98–110 | Summary | Twelve scan thumbnails; four source labels each; 12/12 abstained; curated demo, not evaluation |
| 110–120 | Provenance | BUSI source, model version/three-epoch scope, unknown patient independence, research-only warning |

Visual constraints: photographic plates fill the left half; readable 28px+ type; no fabricated anatomy or scores; no diagnostic scanning effect; no background music because the catalog connection requires reauthentication. Seven-second case holds intentionally allow scan inspection.