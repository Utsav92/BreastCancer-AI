import json
import platform
from datetime import datetime,timezone
from datasets.registry import ROOT,registry,DISCLAIMER,write_manifest
from inference.service import experiments

def report():
    write_manifest();runs=experiments()
    lines=["# Scientific development report", "",DISCLAIMER,"",f"Generated: {datetime.now(timezone.utc).isoformat()}",f"Execution host: {platform.system()} {platform.machine()}; MPS was not validated on this host.","","## Measured experiments","","Only completed runs with persisted artifacts are reported. These are development results on small cohorts, not clinical validation.","","| Model | Dataset | Test n | ROC-AUC | Balanced accuracy | Foreground Dice | Epochs |","|---|---|---:|---:|---:|---:|---:|"]
    for run in runs:
        for m in run.get("models",[]):
            v=m["metrics"]
            fmt=lambda x:f"{x:.4f}" if isinstance(x,(int,float)) else "—"
            lines.append(f"| {m['name']} | {m['dataset']} | {v.get('n','—')} | {fmt(v.get('roc_auc'))} | {fmt(v.get('balanced_accuracy'))} | {fmt(v.get('foreground_dice',v.get('dice')))} | {len(m.get('history',[])) or 'N/A'} |")
    detections=[(r,m) for r in runs for m in r.get("models",[]) if m["task"]=="detection"]
    if detections:
        lines += ["", "## Localization development results", "", "Targets are derived from BUSI source masks; these are not expert bounding-box or mammography results.", "", "| Model | Test images | AP at IoU 0.5 | Lesion sensitivity | False positives / image |", "|---|---:|---:|---:|---:|"]
        for r,m in detections:
            v=m["metrics"];fmt=lambda x:f"{x:.4f}" if isinstance(x,(int,float)) else "—"
            lines.append(f"| {m['name']} | {r.get('split_sizes',{}).get('test','—')} | {fmt(v.get('map_50'))} | {fmt(v.get('lesion_sensitivity'))} | {fmt(v.get('false_positives_per_image'))} |")
    representation=[r for r in runs if "objective" in r]
    if representation:
        lines += ["", "## Experimental representation comparison", "", "One labeled training epoch per classifier; the pretrained arm also received one unlabeled masked-reconstruction epoch. Compute budgets therefore differ. Single-seed, same-subset results do not establish a foundation-model or transfer advantage.", "", "| Initialization | Task | Epochs | Final validation loss | Test ROC-AUC | Test balanced accuracy |", "|---|---|---:|---:|---:|---:|"]
        for r in representation:
            last=r.get("history",[{}])[-1];metrics=r.get("test_metrics",{})
            fmt=lambda x:f"{x:.4f}" if isinstance(x,(int,float)) else "—"
            lines.append(f"| {r.get('initialization','recorded in source run')} | {r['objective']} | {len(r.get('history',[]))} | {fmt(last.get('val_loss'))} | {fmt(metrics.get('roc_auc'))} | {fmt(metrics.get('balanced_accuracy'))} |")
    lines += ["","## Provenance and validation boundaries","","Wisconsin uses the bundled scikit-learn WDBC dataset (569 observations, malignant=1). All models use the same seeded 398/85/86 development partitions. Preprocessing and three-fold randomized searches fit training data only. Calibration and decision thresholds use validation data; each completed run evaluates its held-out test partition once. Repeated runs on the same test set are development comparisons, not fresh external evidence. The sklearn loader does not supply patient IDs.","","BUSI acquisition uses a seeded stratified public subset and records a mirror revision and per-file SHA-256 checksums. The Hugging Face viewer serves JPEG derivatives, including masks; these are not original lossless source assets. Masks are thresholded at 127. This can alter boundaries and must be considered before segmentation research. Exact and candidate near duplicates are connected into split groups before train/validation/test splitting. Near-duplicate review is conservative and automatic; there has been no expert annotation adjudication. Reliable patient IDs are unavailable, so patient-level independence cannot be guaranteed.","","Classification ROC-AUC bootstrap intervals on Wisconsin resample observations, not verified patients. Unknown demographics/scanners/institutions are reported as unavailable. Subset imaging results do not establish robust generalization. No external validation, clinical validation, prospective validation, or regulator assessment has been completed.","","## Dataset status",""]
    for d in registry():lines.append(f"- **{d['name']}**: {d['status']}; {d['actual_samples']} local samples. {d['restrictions']}")
    lines += ["","## Observed imaging failures and uncompleted evidence","","The three-epoch BUSI U-Net predicted empty masks for all seven lesion test cases: foreground Dice 0.0. Four normal empty-mask cases scored Dice 1.0, inflating all-case mean Dice to 0.3636. CNN balanced accuracy was 0.4167 and ViT 0.3333 on eleven held-out subset images. These observed failures must not be interpreted as useful medical performance.\n\nMammography, histopathology, MRI, paired imaging/clinical fusion and treatment-response models have architectural implementations and synthetic validation, but no real-cohort training results unless explicitly listed above. Manual acquisition, license review, verified label mapping and reliable source identifiers are required. Longer multi-seed foundation experiments and independent cross-dataset transfer remain unmeasured; the one-epoch comparison above does not establish representation quality.","","Peak memory values are sampled process RSS and can miss transient allocations. MPS unified-memory peaks require profiling on an Apple Silicon host. Attention weights and saliency maps do not establish clinically meaningful explanations. Abstention thresholds are exploratory and have not been validated as a safety mechanism."]
    p=ROOT/"docs/SCIENTIFIC_REPORT.md";p.parent.mkdir(exist_ok=True);p.write_text("\n".join(lines),encoding="utf-8");print(p)
if __name__=="__main__":report()

