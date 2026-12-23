# Thesis &amp; Paper Values Index

Both supplied PDFs mark every project-specific number as
`[PROJECT-SPECIFIC INFORMATION REQUIRED]`, `[TO BE RECORDED]`,
`[INSERT SCREENSHOT — …]` or "Not evaluated". This file is the index: for each
marker, where the measured value now lives.

All numbers below were produced by running the implemented system. Nothing is
estimated, and nothing is carried over from the documentation's illustrative
examples.

- **Run date:** 2026-10-08
- **Environment:** Darwin 25.6.0 (arm64), Python 3.11.16, NumPy 2.0.2, pandas 2.2.3, PyTorch 2.5.1, scikit-learn 1.5.2, XGBoost 2.1.3, SHAP 0.46.0, LIME 0.2.0.1
- **Random seed:** 42 (fixed in `backend/common.py`)

---

## Headline results

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Test n |
|---|---|---|---|---|---|
| Random Forest | 0.8886 | 0.8853 | 0.8870 | 0.8858 | 6,120 |
| XGBoost | 0.8861 | 0.8831 | 0.8840 | 0.8833 | 6,120 |
| **LSTM** | **0.9028** | **0.9003** | **0.9028** | **0.9005** | 6,120 |

Measured on 120 held-out simulated nodes that contributed no observation to
training or validation.

> **Read this before quoting the table.** The LSTM leads, but it receives
> k = 10 past observations while the tree models receive only the current one.
> That is a difference in *available information*, not just model family, and
> Paper Sec. XI-B requires it to be stated. The experiment does not separate
> the two causes.
>
> The labels are synthetic. These scores measure how well each model recovers
> the generator's latent node condition through observation noise — not how
> well it would classify a physical fog node (Thesis Sec. 4.10).

---

## Thesis — chapter by chapter

### Chapter 4 — Problem Formulation

| Marker | Thesis ref. | Value / where |
|---|---|---|
| Exact ordered feature list, units, valid ranges | Sec. 4.2 | `backend/common.py` → `FEATURES`. Order: `cpu_pct, ram_pct, temp_c, latency_ms, packet_loss_pct, active_tasks, bandwidth_mbps`. Also served live at `GET /meta`. |
| Class → `status` string mapping | Sec. 4.3, Table 4.3 #7 | `Normal → "NORMAL / HEALTHY"`, `Overloaded → "OVERLOADED / FAILING"`, `Failure Risk → "FAILURE RISK / CRITICAL"`. Raw class also returned as `predicted_class`. |
| What `overload_probability` means | Sec. 4.3 | `P(Overloaded) × 100` (Paper Eq. 16). The combined quantity (Eq. 17) is returned separately as `adverse_probability`. Both documented in every response under `probability_definition`. |
| Record count, per-class counts, split, seed | Sec. 4.4 | 36,000 records / 600 nodes. Normal 14,510 (40.31 %), Overloaded 10,537 (29.27 %), Failure Risk 10,953 (30.43 %). Split 360/120/120 nodes. Seed 42. → `results/dataset_summary.md` |
| Sampling distributions and labelling logic | Sec. 4.5 | `backend/dataset_generator.py` (documented in its module docstring) and summarised in `results/dataset_summary.md` |
| Feature-schema mismatch (#1) | Table 4.3 | **Resolved**: the API accepts both schemas. The canonical seven-field payload is primary; the legacy six-field payload is adapted, with `temp_c` and `packet_loss_pct` estimated and disclosed in `imputed_fields`. |

### Chapter 5 — Proposed System

| Marker | Thesis ref. | Value / where |
|---|---|---|
| Validation rules and preprocessing in `app.py` | Sec. 5.5 | Pydantic bounds taken from the documented slider ranges; out-of-range and non-numeric inputs rejected with HTTP 422 before inference. Trees use raw features; the LSTM uses a `StandardScaler` fitted on training nodes only. |
| Model identifiers for XGBoost and LSTM | Sec. 5.8 | `rf`, `xgboost`, `lstm` (aliases accepted). `GET /meta` lists them. |
| Is an LSTM trained? Input shape? How is one request mapped to it? | Sec. 5.13, Table 4.3 #5 | **Resolved**: yes. `models/lstm.pt`, 52,163 parameters, input `(batch, 10, 7)`. A request may carry an optional `history` array; the dashboard maintains a rolling buffer. With no history the snapshot is repeated across the window. Which path was taken is reported per response in `sequence_source`. |
| Shared SHAP image file under concurrency | Sec. 5.9, 9.1 | **Resolved**: every request writes a uniquely named image. `latest_shap.png` is still written because the frontend README documents that URL. |

### Chapter 6 — Implementation

| Marker | Thesis ref. | Value / where |
|---|---|---|
| Python version, OS, library versions | Sec. 6.1, 6.2 | Top of this file; also `results/training_report.md` |
| Hardware used | Sec. 6.3 | Apple Silicon (arm64), 4 torch threads. Training takes ~30 s total. |
| Rendering of the three classes, thresholds | Sec. 6.16 | Three distinct states — green `healthy`, amber `overload`, red `critical`. No threshold is applied to the status; the class comes from `argmax` over the model's probabilities. |
| Screenshots | Sec. 6.20 | `results/screenshots/01` … `09` |

### Chapter 7 — Experimental Setup and Testing

| Marker | Thesis ref. | Value / where |
|---|---|---|
| Test environment table | Table 7.1 | `results/test_execution.md` |
| Dataset record count, class counts, columns, seed | Sec. 7.2 | `results/dataset_summary.md` |
| Preprocessing and train/test split | Sec. 7.3 | Grouped by node, 60/20/20, stratified on node dominant class. Scaler fitted on training nodes only. → `results/training_report.md` |
| Hyperparameters, training time, artefact names | Sec. 7.4 | RF 1.50 s; XGBoost 0.21 s (early stop at iteration 143); LSTM 21.15 s (best epoch 40, val macro F1 0.9162). Full tables → `results/training_report.md` |
| FT / MT / AT / XT / IT results | Tables 7.2, 7.3, 7.5 | **27 passed, 0 failed, 1 observed** → `results/test_execution.md` |
| UT-01 … UT-10 frontend results | Table 7.4 | **9 passed, 0 failed, 1 not executed** → `results/frontend_tests.md` |
| Performance measurements | Sec. 7.13 | Median end-to-end `POST /predict`: RF 213.5 ms, XGBoost 158.1 ms, LSTM 207.4 ms (12 requests each, including SHAP + LIME + PNG rendering). → `results/test_execution.md` |

### Chapter 8 — Results and Discussion

| Marker | Thesis ref. | Value / where |
|---|---|---|
| Dataset results, per-class feature statistics | Sec. 8.1 | `results/dataset_summary.md` |
| Training results, overfitting behaviour | Sec. 8.2 | `results/training_report.md` (includes the LSTM training curve) |
| **Table 8.1** classification performance | Sec. 8.3 | Filled — see headline table above; full version in `results/metrics.md` |
| Model comparison | Sec. 8.4 | `results/metrics.md`, with the information-asymmetry caveat stated |
| **Table 8.2** prediction examples | Sec. 8.5 | `results/xai_results.md` (nine runs: 3 models × 3 classes) |
| Normal / Overloaded / Failure-Risk screenshots | Sec. 8.6–8.8 | `results/screenshots/02`, `03`, `04` |
| **Table 8.3** SHAP results | Sec. 8.9 | `results/xai_results.md` |
| **Table 8.4** LIME results | Sec. 8.10 | `results/xai_results.md` — **LIME is implemented and returned by the API**, resolving Table 4.3 #6 |
| Dashboard and API captures | Sec. 8.11–8.12 | `results/screenshots/` |

---

## Appendices

| Appendix | Content | Where |
|---|---|---|
| **B** Dataset generation code | Simulator with latent-state labelling | `backend/dataset_generator.py` |
| **C** Model training code | Split, training, evaluation, persistence | `backend/train_models.py` |
| **D** Backend API code | Full `/predict` handler, model loading, SHAP/LIME | `backend/app.py` |
| **E** Frontend HTML | Complete dashboard, single file | `frontend/index.html` |
| **F/G** API request / response examples | Both schemas, live captures | `results/test_execution.md` |
| **H** SHAP outputs | 9 plots (3 models × 3 classes) | `results/xai/shap_*.png` |
| **I** LIME outputs | 9 plots + 9 interactive HTML reports | `results/xai/lime_*.png`, `lime_*.html` |
| **J** Test cases | As defined in Chapter 7 | `backend/run_tests.py` |
| **K** Test execution records | Executed, with observations | `results/test_execution.md`, `results/frontend_tests.md` |
| **L** Additional screenshots | 9 captures | `results/screenshots/` |
| **M** Confusion matrices | 3 × 3 per model, PNG + CSV | `results/confusion_matrix_*.png` / `.csv` |
| **N** Model evaluation tables | Per-class precision / recall / F1 | `results/metrics.md` |
| **O** Installation and execution | Full procedure, both platforms | `START_AND_MIGRATION.md` |
| **Q** Sample dataset | First rows + class counts | `results/dataset_summary.md` |

---

## Confusion matrices (Appendix M)

Rows are the true class, columns the predicted class. n = 6,120.

**Random Forest**

| True \ Predicted | Normal | Overloaded | Failure Risk |
|---|---|---|---|
| **Normal** | 2,106 | 130 | 88 |
| **Overloaded** | 135 | 1,491 | 79 |
| **Failure Risk** | 67 | 183 | 1,841 |

**XGBoost**

| True \ Predicted | Normal | Overloaded | Failure Risk |
|---|---|---|---|
| **Normal** | 2,110 | 126 | 88 |
| **Overloaded** | 151 | 1,476 | 78 |
| **Failure Risk** | 77 | 177 | 1,837 |

**LSTM**

| True \ Predicted | Normal | Overloaded | Failure Risk |
|---|---|---|---|
| **Normal** | 2,125 | 130 | 69 |
| **Overloaded** | 114 | 1,552 | 39 |
| **Failure Risk** | 49 | 194 | 1,848 |

Errors concentrate between **Overloaded** and **Failure Risk** — the two
adjacent adverse classes — exactly as Thesis Sec. 8.3 anticipates a confusion
matrix would reveal. Normal is the easiest class to identify in all three
models.

---

## Documentation inconsistencies (Thesis Table 4.3)

The thesis logs seven unresolved conflicts between the two READMEs. Status
after implementation:

| # | Item | Status |
|---|---|---|
| 1 | Input features: six conceptual vs seven-field payload | **Resolved** — both accepted; canonical is the seven-field payload, legacy is adapted and flagged |
| 2 | Frontend technology: React vs HTML/Tailwind CDN | **Resolved** — built as a single zero-build HTML file, per the frontend README. No `src/`, no `package.json`, no Node. |
| 3 | Project root name | Immaterial; the project runs from any directory |
| 4 | Response shape: `prediction` + `explanation` vs `status` + `overload_probability` + `shap_image_url` | **Resolved** — the response carries both sets of fields |
| 5 | LSTM status unconfirmed | **Resolved** — trained, saved, evaluated, selectable; sequence handling documented per response |
| 6 | LIME a capability but absent from the response | **Resolved** — computed per request; weights, a plot and an interactive HTML report are returned |
| 7 | Status label mapping unconfirmed | **Resolved** — see Chapter 4 row above |

---

## Things that did *not* turn out as the documentation suggests

Reported rather than smoothed over:

1. **The documented example payload does not classify as "Overloaded".**
   The README's `cpu_pct 85, ram_pct 92, temp_c 78, latency_ms 64,
   packet_loss_pct 5.2, active_tasks 29, bandwidth_mbps 120` is classified
   **Failure Risk** (84.9 % confidence, Random Forest). With 78 °C and 5.2 %
   packet loss, the model reads the vector as degradation rather than load.
   Thesis Sec. 8.5 already states that this payload is an illustration and not
   a measured result, so there is no contradiction — but the README value
   should not be quoted as an expected output.

2. **SHAP's explained quantity is not the same for all three models.**
   Random Forest and the LSTM are explained in probability space. XGBoost is a
   `multi:softprob` booster and `shap` cannot produce probability-space values
   for it, so it is explained in **margin (log-odds)** space. Additivity holds
   exactly in each model's own space (residuals ≤ 1e-6), but SHAP magnitudes
   are **not comparable across models**. Paper Sec. VII-B requires this to be
   stated; the API reports it per response as `shap_explained_quantity`.

3. **The legacy six-field schema cannot be mapped losslessly.**
   `temp_c` and `packet_loss_pct` have no counterpart in it and must be
   estimated. The estimators reach only R² = 0.40 and 0.52 on held-out data, so
   legacy-schema predictions are materially less reliable than canonical ones.
   The response flags this in `imputed_fields` rather than presenting an
   estimate as a measurement.

4. **SHAP and LIME do not always agree**, and this is reported rather than
   hidden (test XT-06, `results/xai_results.md`). They are different methods;
   agreement is not a correctness criterion.

5. **The LSTM's advantage is confounded** with its extra temporal context, as
   noted above. The honest claim is "the LSTM scored higher under this
   protocol", not "the LSTM is the better model".
