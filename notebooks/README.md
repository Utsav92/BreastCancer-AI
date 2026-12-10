# Reproducible exploration

The executable experiment scripts are the primary record. To explore results in a notebook, load `experiments/<run>/result.json`, `history.csv`, and the stored partition IDs. Fit all new preprocessing on the training partition only. Never tune on the saved test outputs. Synthetic fixtures and real research samples must remain explicitly separated.

