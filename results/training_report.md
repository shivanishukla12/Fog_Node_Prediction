# Model Training Report

Fills **Thesis Sec. 7.4** (model training), **Sec. 8.2** (training
results) and **Appendix C**.

Generated 2026-10-08 23:50:04

## Environment (Thesis Table 7.1)

| Item | Value |
|---|---|
| Operating system | Windows 11 (AMD64) |
| Python version | 3.12.10 |
| NumPy | 2.2.2 |
| pandas | 2.3.1 |
| PyTorch | 2.11.0+cpu |
| Random seed | 42 |

## Data split

| Split | Nodes | Observations |
|---|---|---|
| Train | 360 | 21,600 |
| Validation | 120 | 7,200 |
| Test | 120 | 7,200 |

Strategy: grouped by node_id, stratified on node dominant class.

## Hyperparameters and training time

### Random Forest

| Parameter | Value |
|---|---|
| `n_estimators` | 400 |
| `max_depth` | 16 |
| `min_samples_split` | 4 |
| `min_samples_leaf` | 2 |
| `max_features` | sqrt |
| `class_weight` | balanced_subsample |
| `random_state` | 42 |
| `n_jobs` | -1 |
| **training time** | 4.943 s |
| **artefact** | `models/rf.joblib` |

### XGBoost

| Parameter | Value |
|---|---|
| `n_estimators` | 600 |
| `max_depth` | 6 |
| `learning_rate` | 0.06 |
| `subsample` | 0.9 |
| `colsample_bytree` | 0.9 |
| `min_child_weight` | 2 |
| `reg_lambda` | 1.5 |
| `reg_alpha` | 0.1 |
| `objective` | multi:softprob |
| `num_class` | 3 |
| `tree_method` | hist |
| `eval_metric` | mlogloss |
| `early_stopping_rounds` | 40 |
| `random_state` | 42 |
| `n_jobs` | -1 |
| **best iteration (early stop)** | 161 |
| **training time** | 1.517 s |
| **artefact** | `models/xgboost.joblib` |

### LSTM

| Parameter | Value |
|---|---|
| `sequence_length` | 10 |
| `hidden_size` | 64 |
| `num_layers` | 2 |
| `dropout` | 0.25 |
| `learning_rate` | 0.001 |
| `weight_decay` | 1e-05 |
| `batch_size` | 256 |
| `max_epochs` | 80 |
| `patience` | 12 |
| **parameters** | 52,163 |
| **best epoch** | 40 |
| **best validation macro F1** | 0.91619 |
| **training time** | 102.719 s |
| **artefact** | `models/lstm.pt` |

This resolves **Thesis Sec. 5.13** and **Table 4.3 item 5**: an LSTM is
trained and saved, its input shape is `(batch, 10, 7)`, and a single-snapshot request is
mapped to it as described in `app.py` — the dashboard supplies a rolling
history buffer, and when no history is available the current snapshot is
repeated across the window, which the API reports in `sequence_source`.

## LSTM training curve

| Epoch | Train loss | Val accuracy | Val macro F1 |
|---|---|---|---|
| 1 | 0.69180 | 0.8355 | 0.8339 |
| 5 | 0.25504 | 0.9070 | 0.9054 |
| 10 | 0.23167 | 0.9088 | 0.9070 |
| 15 | 0.22296 | 0.9116 | 0.9103 |
| 20 | 0.21445 | 0.9163 | 0.9150 |
| 25 | 0.20594 | 0.9162 | 0.9147 |
| 30 | 0.20310 | 0.9163 | 0.9143 |
| 35 | 0.19547 | 0.9144 | 0.9125 |
| 40 | 0.19521 | 0.9178 | 0.9162 |
| 45 | 0.18832 | 0.9145 | 0.9129 |
| 50 | 0.18495 | 0.9121 | 0.9106 |
| 52 | 0.18145 | 0.9129 | 0.9114 |

## Legacy-schema adapter

The backend README's six-field payload lacks `temp_c` and
`packet_loss_pct`. Two Random Forest regressors estimate them from the
fields the legacy schema does carry, so that documented payload still
works (Thesis Table 4.3 item 1). Held-out fit:

| Estimated field | Test R² |
|---|---|
| `temp_c` | 0.4046 |
| `packet_loss_pct` | 0.5217 |

Requests using the legacy schema receive `legacy_schema: true` and an
`imputed_fields` list in the response, so an estimated input is never
presented as a measured one.

Total pipeline time: 124.62 s.

