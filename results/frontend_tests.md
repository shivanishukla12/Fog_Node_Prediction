# Frontend Test Execution Record

Fills **Thesis Table 7.4** (Sec. 7.10, frontend tests UT-01 … UT-10) and
contributes to **Appendix K**.

Executed against the running dashboard at
`http://127.0.0.1:5500/frontend/index.html` in a Chromium browser driven by
Playwright, with the backend live at `http://127.0.0.1:8000`. Each assertion
below was evaluated in the page itself, so the results reflect real DOM state
and real network traffic.

| Test ID | Description | Input | Expected result | Actual result | Status |
|---|---|---|---|---|---|
| UT-01 | Slider update | Move each of the seven sliders to its mid-point | Displayed value changes and the payload state follows | 7/7 readouts changed; 7/7 state values synced to the slider position | **Pass** |
| UT-02 | Model toggle | Select Random Forest, XGBoost, LSTM in turn | Selected model highlighted; `model` field changes | 3/3 — each click set `state.model` and applied the active style to the right button | **Pass** |
| UT-03 | Run button | Click **Run Prediction & Explain** once | Exactly one POST request sent | 1 request, method `POST`, to `/predict` | **Pass** |
| UT-04 | Payload check | Inspect the outgoing request body | Matches the Sec. 6.9 field list | Keys exactly `model, cpu_pct, ram_pct, temp_c, latency_ms, packet_loss_pct, active_tasks, bandwidth_mbps` | **Pass** |
| UT-05 | Status display | Overloaded response | Red/amber pulse-glow card | `OVERLOADED / FAILING`, card class `glow-overload`, severity `overload` | **Pass** |
| UT-06 | Healthy display | Normal response | Green card | `NORMAL / HEALTHY`, card class `glow-healthy`, severity `healthy` | **Pass** |
| UT-07 | SHAP display | Response carrying an image URL | Image appears | Image visible, natural size 1290×735 px, loaded from `/shap_images/` | **Pass** |
| UT-08 | Tooltips | Hover the help icon beside each control | Description shown | 7/7 tooltips present and non-empty, text served from `GET /meta` | **Pass** |
| UT-09 | CORS | Cross-origin request from port 5500 to port 8000 | Request permitted by CORS headers | `fetch` from origin `http://127.0.0.1:5500` to `http://127.0.0.1:8000` succeeded | **Pass** |
| UT-10 | Icons offline | No internet access to the CDNs | Icons and styles missing | Not executed — requires network isolation of the test host | *Not executed* |

**Outcome: 9 passed, 0 failed, 1 not executed.**

## Additional checks beyond the thesis table

| Check | Result |
|---|---|
| Third status class rendered distinctly | `FAILURE RISK / CRITICAL` renders with `glow-critical` and a red accent, distinct from both Normal and Overloaded. This resolves the open item in Thesis Sec. 6.16, which recorded only two documented visual states. |
| Class probability bars | All three class probabilities render as proportional bars; values sum to 100 %. |
| LIME tab | Switching to the LIME tab loads the LIME attribution image and exposes the interactive HTML report link. |
| LSTM lookback buffer | The buffer indicator fills as consecutive predictions are made; the response reports `sequence_source` as `repeated_snapshot`, `partial_history_padded` or `client_history` accordingly. |
| Responsive layout at 420 px | No horizontal page scroll (`scrollWidth == clientWidth == 410`); panels stack vertically. |
| Console errors | None. One informational warning from the Tailwind CDN about production use, which is expected for a build-free page. |
| Backend offline handling | With the backend stopped, the header pill turns red, an explanatory banner appears with the start command, and a Retry control re-probes `/health`. |

## Screenshots

Captured from the running system; see `results/screenshots/`.

| File | Thesis reference |
|---|---|
| `01-dashboard-initial.png` | Sec. 6.20 — frontend dashboard, telemetry controls |
| `02-prediction-normal.png` | Sec. 8.6 — Normal prediction |
| `03-prediction-overloaded.png` | Sec. 8.7 — Overloaded prediction |
| `04-prediction-failure-risk.png` | Sec. 8.8 — Failure-Risk prediction |
| `05-shap-explanation.png` | Sec. 6.20, 8.9 — SHAP explanation panel |
| `06-lime-explanation.png` | Sec. 8.10, Appendix I — LIME explanation panel |
| `07-model-selection-lstm.png` | Sec. 6.20 — model selection and the LSTM lookback buffer |
| `08-contributions-and-provenance.png` | Appendix L — per-feature contributions and run details |
| `09-api-docs.png` | Sec. 6.24 — interactive API documentation |

In every prediction screenshot the slider positions were re-asserted from the
response's `inputs_used` before capture, so the telemetry shown is exactly the
telemetry that produced the displayed result.
