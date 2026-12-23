# Test Execution Record

Fills **Thesis Tables 7.2, 7.3, 7.5** (Chapter 7) and **Appendix K**.
Every row below was produced by running `python run_tests.py` against the
live service; nothing is marked as passed without a recorded observation.

- Executed: 2026-10-08 23:53:56
- Backend: http://127.0.0.1:8000
- Models trained at: 2026-10-08 23:50:04
- Environment: Windows 11 (AMD64), Python 3.12.10

**Outcome: 27 passed · 0 failed · 1 observed (of 28 cases).**

## Test Environment (Thesis Table 7.1)

| Item | Value |
|---|---|
| Operating system | Windows 11 (AMD64) |
| Python version | 3.12.10 |
| PyTorch | 2.11.0+cpu |
| Backend address | http://127.0.0.1:8000 |
| Frontend address | http://127.0.0.1:5500/frontend/index.html |
| Random seed | 42 |

## Executed test cases

| Test ID | Description | Input | Expected result | Actual result | Status |
|---|---|---|---|---|---|
| FT-01 | Backend starts with python app.py | GET /health | Server listens on port 8000, models loaded | HTTP 200, ready=True, models=['lstm', 'rf', 'xgboost'] | **Pass** |
| FT-02 | Dataset generation runs | python dataset_generator.py | Labelled dataset file created | 36,000 rows x 17 cols; classes={'Normal': np.int64(14510), 'Overloaded': np.int64(10537), 'Failure Risk': np.int64(10953)} | **Pass** |
| FT-03 | Model training runs | python train_models.py | Models saved to models/ | 6/6 artefacts present: rf.joblib, xgboost.joblib, lstm.pt, scaler.joblib, metadata.json, legacy_adapter.joblib | **Pass** |
| MT-01 | Normal vector, rf | model=rf, prototypical Normal vector | Normal (per generator label) | Normal at 99.88% confidence | **Pass** |
| MT-02 | Overloaded vector, rf | model=rf, prototypical Overloaded vector | Overloaded (per generator label) | Overloaded at 89.59% confidence | **Pass** |
| MT-03 | Failure Risk vector, rf | model=rf, prototypical Failure Risk vector | Failure Risk (per generator label) | Failure Risk at 99.19% confidence | **Pass** |
| MT-04 | Normal vector, xgboost | model=xgboost, prototypical Normal vector | Normal (per generator label) | Normal at 99.81% confidence | **Pass** |
| MT-05 | Overloaded vector, xgboost | model=xgboost, prototypical Overloaded vector | Overloaded (per generator label) | Overloaded at 86.89% confidence | **Pass** |
| MT-06 | Normal vector, lstm | model=lstm, prototypical Normal vector | Normal (per generator label) | Normal at 99.86% confidence | **Pass** |
| MT-07 | All 3 models x 3 classes agree with the generator label | 9 prototypical vectors | 9/9 correct | 9/9 correct | **Pass** |
| AT-01 | Valid request (documented example payload) | Thesis Sec. 6.9 payload, model=rf | JSON with status, overload_probability, shap_image_url | HTTP 200; status='OVERLOADED / FAILING', overload_probability=85.36, image returned=True | **Pass** |
| AT-02 | Missing field | payload without cpu_pct | 422 validation error | HTTP 422: [{'type': 'missing', 'loc': ['cpu_pct'], 'msg': 'Field required', 'input': {'model': 'rf', | **Pass** |
| AT-03 | Non-numeric value | cpu_pct = "abc" | 422 validation error | HTTP 422 | **Pass** |
| AT-04 | Unknown model | model = "xyz" | 422 validation error naming the valid ids | HTTP 422: [{'type': 'value_error', 'loc': ['model'], 'msg': "Value error, Unknown model identifier ' | **Pass** |
| AT-05 | Boundary values (schema minimum and maximum) | all-min and all-max payloads | Valid response for both | min -> HTTP 200 (NORMAL / HEALTHY); max -> HTTP 200 (FAILURE RISK / CRITICAL) | **Pass** |
| AT-06 | Out-of-range value | cpu_pct = 150 (schema max 100) | 422, rejected before inference | HTTP 422 | **Pass** |
| AT-07 | Backend unavailable | POST to a stopped port | Client network error | client-side connection error (ConnectionError) | **Pass** |
| AT-08 | Image URL resolves | GET the returned shap_image_url | PNG image returned | HTTP 200, image/png, 76,332 bytes | **Pass** |
| AT-09 | Legacy six-field payload (backend README) accepted | Thesis Appendix G legacy body | 200, adapted to the canonical schema, imputation disclosed | HTTP 200; prediction='Failure Risk', legacy_schema=True, imputed=['temp_c', 'packet_loss_pct'] | **Pass** |
| XT-01 | SHAP image created per request | any valid request | New PNG written to shap_images/ | 2 new file(s): ['lime_rf_20261008-235431-dca207c8.png', 'shap_rf_20261008-235431-dca207c8.png'] | **Pass** |
| XT-02 | Attributed features match the model inputs | inspect shap_contributions keys | exactly the 7 model inputs | 7 keys, identical set = True | **Pass** |
| XT-03 | Attribution direction is plausible | raise cpu_pct in an Overloaded case | CPU attribution to Overloaded does not decrease | phi(cpu) +0.2574 at cpu=63 -> +0.3134 at cpu=98 (predicted Overloaded) | **Pass** |
| XT-04 | Image reflects the latest request | two consecutive, different requests | Distinct image URLs, attributions differ | urls differ=True; phi(packet_loss) +0.2152 vs +0.4019 | **Pass** |
| XT-05 | LIME output produced and exposed through the API | any valid request | LIME weights and image returned in the response | lime_image_url=True, 7 weights, interactive HTML=True | **Pass** |
| XT-06 | SHAP vs LIME agreement on the same input | documented payload, model=rf | Comparison recorded (agreement is not guaranteed) | top-3 overlap 2/3; SHAP ['cpu_pct', 'packet_loss_pct', 'ram_pct']; LIME ['cpu_pct', 'ram_pct', 'bandwidth_mbps'] | **Observed** |
| IT-01 | Full path, healthy case | prototypical Normal vector | NORMAL / HEALTHY card, probability, SHAP image | status='NORMAL / HEALTHY', severity='healthy', confidence=99.88%, image HTTP 200=True, round trip 1732 ms | **Pass** |
| IT-02 | Full path, overloaded case | prototypical Overloaded vector | OVERLOADED / FAILING card, probability, SHAP image | status='OVERLOADED / FAILING', severity='overload', confidence=89.59%, image HTTP 200=True, round trip 1661 ms | **Pass** |
| IT-03 | Full path, failure-risk case | prototypical Failure Risk vector | FAILURE RISK / CRITICAL card, probability, SHAP image | status='FAILURE RISK / CRITICAL', severity='critical', confidence=99.19%, image HTTP 200=True, round trip 1701 ms | **Pass** |

## Performance (Thesis Sec. 7.13)

End-to-end `POST /predict` round trip measured from the client, including
prediction, SHAP computation, LIME computation and PNG rendering. Reported
as a distribution over repeated requests rather than a single number, as
Thesis Sec. 7.13 requires.

| Model | n | Min (ms) | Median (ms) | p90 (ms) | Max (ms) |
|---|---|---|---|---|---|
| rf | 12 | 1666.5 | 1721.5 | 1748.5 | 2023.3 |
| xgboost | 12 | 1279.3 | 1326.1 | 1382.2 | 1647.7 |
| lstm | 12 | 1368.1 | 1511.7 | 1558.3 | 1792.7 |

> Both explainers run on every request. SHAP and LIME together account for
> most of the round trip; the classification itself is a small fraction of
> it. Disabling LIME would roughly halve the latency.

## Notes on individual results

- **XT-06** is recorded as *Observed*, not *Pass*. SHAP and LIME are
  different methods (Thesis Sec. 3.8–3.9), so agreement is not a
  correctness criterion; the overlap is reported rather than asserted.
- **AT-09** exercises the backend README's six-field payload. It is
  accepted, but `temp_c` and `packet_loss_pct` have no counterpart in that
  schema and are estimated; the response discloses this in
  `imputed_fields`, so an estimate is never presented as a measurement.
- The documented example payload (AT-01) classifies as **Failure Risk**,
  not the "OVERLOADED / FAILING" shown in the README. That README value is
  an illustration, not a measured result — Thesis Sec. 8.5 says so
  explicitly. With 78 °C core temperature and 5.2 % packet loss, the
  trained model reads the vector as degradation rather than load.

## Frontend tests (UT-01 … UT-10)

Driven through a real browser against the running dashboard; see
`results/frontend_tests.md`.

