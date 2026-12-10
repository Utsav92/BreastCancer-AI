from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = "FOR RESEARCH AND EDUCATIONAL USE ONLY — NOT FOR CLINICAL DIAGNOSIS."
SOURCES = [
    dict(id="wisconsin", name="Wisconsin Diagnostic", url="https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic", version="sklearn bundled WDBC", license="CC BY 4.0", restrictions="Cite Wolberg, Street and Mangasarian; FNA-derived features, not routine clinical records", expected_patients=None, expected_images=0, modalities="tabular", labels="benign;malignant", access="bundled"),
    dict(id="busi", name="BUSI", url="https://huggingface.co/datasets/MedOtter/BUSI", version="mirror revision recorded on acquisition", license="CC BY 4.0 (mirror declaration)", restrictions="Cite Al-Dhabyani et al.; patient IDs unavailable; mirror provenance must be considered", expected_patients=None, expected_images=780, modalities="ultrasound", labels="benign;malignant;normal;mask", access="public subset"),
    dict(id="cbis_ddsm", name="CBIS-DDSM", url="https://www.cancerimagingarchive.net/collection/cbis-ddsm/", version="verify downloaded release", license="Verify collection terms at source", restrictions="NBIA acquisition; preserve official partitions and audit overlap; label mapping requires pathology metadata", expected_patients=None, expected_images=None, modalities="mammography", labels="pathology;mass;calcification;ROI", access="manual NBIA"),
    dict(id="breakhis", name="BreaKHis", url="https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-BreakHis/", version="v1 public subset; verify files", license="Source declares CC BY 4.0 and noncommercial research wording; reconcile before use", restrictions="Cite Spanhol et al.; patient-grouped partitions; source count inconsistencies documented", expected_patients=82, expected_images=7909, modalities="histopathology", labels="binary;eight subtypes;magnification", access="manual license review"),
    dict(id="vindr_mammo", name="VinDr-Mammo", url="https://physionet.org/content/vindr-mammo/1.0.0/", version="1.0.0", license="PhysioNet credentialed data-use agreement", restrictions="Credentialing and signed agreement; BI-RADS is assessment, not pathology", expected_patients=None, expected_images=20000, modalities="mammography", labels="BI-RADS;density;findings;views", access="credentialed"),
    dict(id="duke_mri", name="Duke Breast Cancer MRI", url="https://www.cancerimagingarchive.net/collection/duke-breast-cancer-mri/", version="verify downloaded release", license="Verify collection terms at source", restrictions="Invasive cancer cohort; cannot establish benign-versus-malignant screening performance", expected_patients=922, expected_images=None, modalities="MRI;clinical", labels="location;pathology;clinical variables", access="manual NBIA"),
    dict(id="ispy2", name="BreastDCEDL I-SPY2", url="https://www.cancerimagingarchive.net/analysis-result/breastdcedl_ispy2/", version="verify downloaded release", license="Verify collection terms at source", restrictions="Pre-prediction-time variables only; retrospective pCR research; no treatment advice", expected_patients=982, expected_images=None, modalities="MRI;clinical", labels="pCR where available", access="manual NBIA"),
    dict(id="advanced_mri", name="Advanced MRI Breast Lesions", url="https://www.cancerimagingarchive.net/collection/advanced-mri-breast-lesions/", version="verify downloaded release", license="Verify collection terms at source", restrictions="Use only verified histology and paired records", expected_patients=None, expected_images=None, modalities="MRI", labels="histology where available", access="manual NBIA"),
]

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def registry():
    records = []
    for source in SOURCES:
        p = ROOT / "data" / "processed" / source["id"]
        metadata = p / "acquisition.json"
        actual = json.loads(metadata.read_text()) if metadata.exists() else {}
        records.append({**source, "local_path": str(p), "status": actual.get("status", "awaiting acquisition"), "actual_samples": actual.get("samples", 0), "actual_patients": actual.get("patients"), "checksum": actual.get("checksum"), "acquisition": actual})
    return records

# Terms/version information checked against official collection descriptions.
for source in SOURCES:
    if source["id"]=="cbis_ddsm":source.update(license="CC BY 3.0",version="Version 1, 2017-09-14",expected_patients=1566)
    if source["id"]=="duke_mri":source.update(license="CC BY-NC 4.0",version="Version 3, 2022-08-01",restrictions=source["restrictions"]+"; substituted Frame of Reference UIDs may be unreliable for alignment")
    if source["id"]=="ispy2":source.update(license="CC BY 4.0",version="Version 1, 2025-12-23",access="manual Aspera / source subsets")
    if source["id"]=="advanced_mri":source.update(license="CC BY 4.0",version="Version 2, 2024-04-15",expected_patients=632,restrictions=source["restrictions"]+"; clinical supporting data covers 200 source patients, not all 632 imaging subjects")

def write_manifest():
    fields = ["dataset_name", "source_url", "dataset_version", "license", "data_use_restrictions", "number_of_patients", "number_of_images", "number_of_samples", "modalities", "labels", "local_storage_path", "file_checksum", "download_status"]
    with (ROOT / "DATASET_MANIFEST.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for d in registry():
            writer.writerow(dict(zip(fields, [d["name"], d["url"], d["acquisition"].get("version",d["version"]), d["license"], d["restrictions"], d["actual_patients"], d["acquisition"].get("images",d["actual_samples"]) if d["modalities"] != "tabular" else 0, d["actual_samples"], d["modalities"], d["labels"], Path(d["local_path"]).relative_to(ROOT).as_posix(), d["checksum"], d["status"]])))

