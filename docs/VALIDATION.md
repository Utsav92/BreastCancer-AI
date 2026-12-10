# Executed validation

These checks establish software behavior and reproducibility boundaries. They do not establish clinical usefulness.

| Check | Observed result | Receipt |
|---|---|---|
| Pytest | 34 passed; 1 hardware-dependent MPS test skipped on Windows CPU | `pytest-results.xml` |
| Real-artifact integration | 33 checks passed against saved research checkpoints, inference, evaluation, source image/mask routes, SHAP and four CNN attribution methods | `integration-results.json` |
| Tiny-batch architecture learning | 11 architectures reduced loss over 24 optimization steps on explicitly synthetic tensors | `model-sanity-results.json` |
| Frontend | TypeScript check and Vite production build passed | `frontend/package-lock.json`; built `frontend/dist` |
| Browser module navigation | All 10 production dashboard sections loaded without an application alert | `browser-results.json` |
| Browser inference | CNN abstention, U-Net mask, detector box canvas, WDBC checkpoint output and actual Grad-CAM overlay rendered | `browser-results.json` |
| Browser medical visualization | Three orthogonal synthetic slices and an interactive VTK 3D canvas rendered; no real MRI cohort claim | `browser-results.json` |
| Browser training | Dashboard launched and completed a real one-epoch MLP subprocess | `browser-results.json` |
| UI finish review | **ship** — self-hosted display face, readable measurements, accessible icon navigation | `ui-review.md`; desktop/mobile screenshots |
| Artifact provenance | Registered artifacts, portable paths and public-image checksums checked | `artifact-verification.json` |
| CPU inference profiling | 15 registered models profiled, 2 warmups and 8 measurements each; an additional one-epoch UI training checkpoint was created afterward | `inference-profile.json` |
| Uncertainty/explanation stress tests | Actual source, synthetic noise/darkening/brightening, MC dropout and horizontal-flip explanation correlation measured | `uncertainty-results.json` |

The production build warns about the size of the lazy Plotly bundle. It is loaded on chart pages, not required for the overview. MPS execution remains unverified on physical Apple hardware. Dataset-specific clinical endpoint adjudication, external validation and patient-level validation for BUSI/WDBC remain outstanding.

Run `python -m pytest -q`, `python -m scripts.integration_check`, `python -m scripts.model_sanity`, `python -m scripts.verify_artifacts`, and `npm run build` from `frontend` to reproduce the applicable checks. Optional SHAP must be installed for the full integration script. Browser checks were executed with the Playwright CLI against the production service at port 8018; no service responses were mocked.

