# Architecture

The Python project is importable from the repository root. Acquisition writes source receipts and canonical indices under `data/processed`. Index audit validates files/annotations, computes checksums and conservatively groups exact/candidate near duplicates. Split logic keeps patient IDs and duplicate components together and audits official partitions.

`training/experiments.py` runs dataset-specific classical, tabular and image experiments. `training/engine.py` provides shared optimization, loss routing, clipping, accumulation, scheduling, patience, telemetry and checkpoint state. Configuration is YAML. `models/` contains randomly initialized task architectures; pretrained torchvision comparison weights are opt-in. `evaluation/` separates classification, segmentation, calibration and lesion matching metrics. `scripts/pretrain.py` owns experimental representation objectives, with separate downstream evaluation.

The inference registry scans saved result records. It never infers model availability from the existence of an architecture class. Saved artifacts remain local; the service caches at most three loaded models. Public sample routes decode image pixels and omit raw DICOM metadata. Input schemas forbid unknown fields and incompatible model tasks. Image endpoints use approved public sample identifiers rather than private uploads. No uploaded medical image is written to disk.

The FastAPI service binds to loopback and rejects unexpected host headers. CORS admits only the local frontend. Browser requests for model training launch one bounded local process at a time, without user-controlled shell commands. CLI jobs are the operator's responsibility; concurrent CLI processes can exceed dashboard scheduling limits. Failed jobs retain a local error log and never create successful model records. Logs are local operational artifacts, not a privacy-preserving medical record system.

The TypeScript dashboard has ten modules. Plotly consumes persisted measurements. VTK.js renders an explicitly synthetic mathematical volume; real MRI cohort viewers require approved indexed spatial data and metadata review. Missing-cohort pages show access requirements and runnable next steps. The production frontend can be served by FastAPI; Vite development uses a loopback proxy.

## Scope limits

Canonical adapters validate a common index, rather than pretending to automatically reconcile every release-specific clinical spreadsheet and DICOM export. Advanced variants such as U-Net++, transformer U-Net, automatic cross-sequence registration, longitudinal MRI, full publication-ready ablations, robust OOD testing and independent transfer studies require additional cohort-specific work. Interfaces document those limits. No fabricated clinical labels, synthetic pairing or unexecuted performance is substituted.

