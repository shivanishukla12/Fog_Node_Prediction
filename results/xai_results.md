# Explainable AI Results

Fills **Thesis Sec. 8.9 / Table 8.3** (SHAP results), **Sec. 8.10 / Table 8.4** (LIME results),
**Appendix H** (SHAP outputs) and **Appendix I** (LIME outputs).

Each row is one prototypical held-out observation per class — the member
closest to its class centroid in the test split — submitted to each of the
three models. Images were downloaded from the running service, so they are
exactly what the dashboard renders.

> SHAP values are additive contributions to P(predicted class | X) and sum,
> with the base value, to that probability (Paper Eq. 14). LIME weights are
> coefficients of a locally fitted sparse linear surrogate (Paper Eq. 15).
> **The two are not on the same scale and should not be compared by
> magnitude** — only by which features they rank as influential.

## Table 8.3 — SHAP results

| Model | True class | Predicted | Confidence | Largest positive contributors | Largest negative contributors |
|---|---|---|---|---|---|
| Random Forest | Normal | Normal | 99.90% | Packet Loss (+0.2151), CPU Utilization (+0.1851), Network Latency (+0.0950) | — |
| Random Forest | Overloaded | Overloaded | 88.49% | CPU Utilization (+0.2484), Packet Loss (+0.0786), Core Temperature (+0.0701) | — |
| Random Forest | Failure Risk | Failure Risk | 99.19% | Packet Loss (+0.4002), Network Latency (+0.1106), CPU Utilization (+0.0600) | Active Microservices (-0.0070) |
| XGBoost | Normal | Normal | 99.76% | CPU Utilization (+0.9586), Packet Loss (+0.7023), Network Latency (+0.6789) | — |
| XGBoost | Overloaded | Overloaded | 84.11% | CPU Utilization (+1.3099), Packet Loss (+0.1248), RAM Usage (+0.1133) | — |
| XGBoost | Failure Risk | Failure Risk | 99.41% | Packet Loss (+1.7280), Network Latency (+0.4511), Available Bandwidth (+0.3800) | Active Microservices (-0.0736) |
| LSTM | Normal | Normal | 99.86% | Packet Loss (+0.1557), CPU Utilization (+0.1368), Available Bandwidth (+0.1301) | — |
| LSTM | Overloaded | Overloaded | 90.69% | CPU Utilization (+0.2265), Core Temperature (+0.1004), RAM Usage (+0.0573) | — |
| LSTM | Failure Risk | Failure Risk | 99.99% | Packet Loss (+0.2603), Core Temperature (+0.2417), Network Latency (+0.0584) | — |

## Table 8.4 — LIME results

| Model | True class | Predicted | Features supporting the class | Features opposing the class |
|---|---|---|---|---|
| Random Forest | Normal | Normal | CPU Utilization (+0.2290), Packet Loss (+0.1962), Available Bandwidth (+0.0882) | Core Temperature (-0.0047) |
| Random Forest | Overloaded | Overloaded | CPU Utilization (+0.3664), RAM Usage (+0.0709), Network Latency (+0.0516) | Packet Loss (-0.0687) |
| Random Forest | Failure Risk | Failure Risk | Packet Loss (+0.5190), Network Latency (+0.1439), Core Temperature (+0.1207) | CPU Utilization (-0.0085), RAM Usage (-0.0036) |
| XGBoost | Normal | Normal | CPU Utilization (+0.3088), Packet Loss (+0.2017), Available Bandwidth (+0.1000) | RAM Usage (-0.0293), Active Microservices (-0.0154) |
| XGBoost | Overloaded | Overloaded | CPU Utilization (+0.4986), RAM Usage (+0.0641), Active Microservices (+0.0529) | Packet Loss (-0.0451), Core Temperature (-0.0201) |
| XGBoost | Failure Risk | Failure Risk | Packet Loss (+0.6031), Core Temperature (+0.1672), Network Latency (+0.1420) | Active Microservices (-0.0234), Available Bandwidth (-0.0057) |
| LSTM | Normal | Normal | Available Bandwidth (+0.3483), Packet Loss (+0.1540), CPU Utilization (+0.1187) | — |
| LSTM | Overloaded | Overloaded | CPU Utilization (+0.4380), Active Microservices (+0.1674), RAM Usage (+0.0834) | Core Temperature (-0.0198) |
| LSTM | Failure Risk | Failure Risk | Packet Loss (+0.3804), Core Temperature (+0.3764), Network Latency (+0.2120) | CPU Utilization (-0.0397), Available Bandwidth (-0.0268), Active Microservices (-0.0055) |

## SHAP vs LIME rank agreement (Thesis Sec. 7.9, XT-06)

Overlap between the three most influential features by absolute value.
Disagreement is reported, not hidden: the methods differ, and agreement is
not a correctness criterion.

| Model | Class | SHAP top-3 | LIME top-3 | Overlap |
|---|---|---|---|---|
| Random Forest | Normal | Packet Loss, CPU Utilization, Network Latency | CPU Utilization, Packet Loss, Available Bandwidth | 2/3 |
| Random Forest | Overloaded | CPU Utilization, Packet Loss, Core Temperature | CPU Utilization, RAM Usage, Packet Loss | 2/3 |
| Random Forest | Failure Risk | Packet Loss, Network Latency, CPU Utilization | Packet Loss, Network Latency, Core Temperature | 2/3 |
| XGBoost | Normal | CPU Utilization, Packet Loss, Network Latency | CPU Utilization, Packet Loss, Available Bandwidth | 2/3 |
| XGBoost | Overloaded | CPU Utilization, Packet Loss, RAM Usage | CPU Utilization, RAM Usage, Active Microservices | 2/3 |
| XGBoost | Failure Risk | Packet Loss, Network Latency, Available Bandwidth | Packet Loss, Core Temperature, Network Latency | 2/3 |
| LSTM | Normal | Packet Loss, CPU Utilization, Available Bandwidth | Available Bandwidth, Packet Loss, CPU Utilization | 3/3 |
| LSTM | Overloaded | CPU Utilization, Core Temperature, RAM Usage | CPU Utilization, Active Microservices, RAM Usage | 2/3 |
| LSTM | Failure Risk | Packet Loss, Core Temperature, Network Latency | Packet Loss, Core Temperature, Network Latency | 3/3 |

Mean top-3 overlap across the 9 cases: **2.22 / 3**.

## SHAP additivity check (Paper Eq. 14)

For a correct implementation, base value + Σφᵢ must equal the explained
quantity. **That quantity is not the same for every model**, and Paper
Sec. VII-B requires it to be stated rather than assumed:

- **Random Forest** and **LSTM** are explained in *probability* space, so
  the reconstruction equals P(predicted class | X).
- **XGBoost** is a `multi:softprob` booster. `shap` cannot produce
  probability-space values for a multiclass booster, so it is explained in
  *margin* (log-odds) space and the reconstruction equals the raw margin
  for the predicted class — not its probability. The attributions are
  still exact; only the units differ.

| Model | Class | Explained quantity | Base φ₀ | Σφᵢ | φ₀ + Σφᵢ | Target | Residual |
|---|---|---|---|---|---|---|---|
| Random Forest | Normal | probability | 0.3333 | +0.6656 | 0.9990 | 0.9990 | 1.00e-06 |
| Random Forest | Overloaded | probability | 0.3333 | +0.5516 | 0.8849 | 0.8849 | 1.00e-06 |
| Random Forest | Failure Risk | probability | 0.3333 | +0.6586 | 0.9919 | 0.9919 | 0.00e+00 |
| XGBoost | Normal | margin (log-odds) | 0.7045 | +2.7910 | 3.4955 | 3.4955 | 1.00e-06 |
| XGBoost | Overloaded | margin (log-odds) | 0.3749 | +1.8067 | 2.1816 | 2.1816 | 4.44e-16 |
| XGBoost | Failure Risk | margin (log-odds) | 0.4278 | +3.2145 | 3.6423 | 3.6423 | 0.00e+00 |
| LSTM | Normal | probability | 0.3455 | +0.6531 | 0.9986 | 0.9986 | 0.00e+00 |
| LSTM | Overloaded | probability | 0.3646 | +0.5424 | 0.9069 | 0.9069 | 1.00e-06 |
| LSTM | Failure Risk | probability | 0.2899 | +0.7100 | 0.9999 | 0.9999 | 1.00e-06 |

All residuals are at floating-point tolerance, so SHAP additivity holds for every model once the correct target quantity is used.

## Appendix H — SHAP output images

**Random Forest — Normal**

![SHAP rf Normal](xai/shap_rf_normal.png)

**Random Forest — Overloaded**

![SHAP rf Overloaded](xai/shap_rf_overloaded.png)

**Random Forest — Failure Risk**

![SHAP rf Failure Risk](xai/shap_rf_failure_risk.png)

**XGBoost — Normal**

![SHAP xgboost Normal](xai/shap_xgboost_normal.png)

**XGBoost — Overloaded**

![SHAP xgboost Overloaded](xai/shap_xgboost_overloaded.png)

**XGBoost — Failure Risk**

![SHAP xgboost Failure Risk](xai/shap_xgboost_failure_risk.png)

**LSTM — Normal**

![SHAP lstm Normal](xai/shap_lstm_normal.png)

**LSTM — Overloaded**

![SHAP lstm Overloaded](xai/shap_lstm_overloaded.png)

**LSTM — Failure Risk**

![SHAP lstm Failure Risk](xai/shap_lstm_failure_risk.png)

## Appendix I — LIME output images

LIME output is produced and returned by the API, which resolves the open
item recorded in Thesis Table 4.3 item 6 ("LIME: documented capability,
absent from response"). An interactive HTML report accompanies each plot.

**Random Forest — Normal** · [interactive report](xai/lime_rf_normal.html)

![LIME rf Normal](xai/lime_rf_normal.png)

**Random Forest — Overloaded** · [interactive report](xai/lime_rf_overloaded.html)

![LIME rf Overloaded](xai/lime_rf_overloaded.png)

**Random Forest — Failure Risk** · [interactive report](xai/lime_rf_failure_risk.html)

![LIME rf Failure Risk](xai/lime_rf_failure_risk.png)

**XGBoost — Normal** · [interactive report](xai/lime_xgboost_normal.html)

![LIME xgboost Normal](xai/lime_xgboost_normal.png)

**XGBoost — Overloaded** · [interactive report](xai/lime_xgboost_overloaded.html)

![LIME xgboost Overloaded](xai/lime_xgboost_overloaded.png)

**XGBoost — Failure Risk** · [interactive report](xai/lime_xgboost_failure_risk.html)

![LIME xgboost Failure Risk](xai/lime_xgboost_failure_risk.png)

**LSTM — Normal** · [interactive report](xai/lime_lstm_normal.html)

![LIME lstm Normal](xai/lime_lstm_normal.png)

**LSTM — Overloaded** · [interactive report](xai/lime_lstm_overloaded.html)

![LIME lstm Overloaded](xai/lime_lstm_overloaded.png)

**LSTM — Failure Risk** · [interactive report](xai/lime_lstm_failure_risk.html)

![LIME lstm Failure Risk](xai/lime_lstm_failure_risk.png)

## Explanation cost (Thesis Sec. 9.1 — "no measurements of SHAP's added latency")

| Model | Prediction (ms) | SHAP (ms) | LIME (ms) | Total (ms) |
|---|---|---|---|---|
| Random Forest (Normal) | 13.78 | 105.12 | 106.09 | 224.99 |
| Random Forest (Overloaded) | 16.1 | 158.58 | 106.99 | 281.67 |
| Random Forest (Failure Risk) | 12.88 | 102.48 | 106.89 | 222.25 |
| XGBoost (Normal) | 0.21 | 81.8 | 86.78 | 168.8 |
| XGBoost (Overloaded) | 0.22 | 79.48 | 86.32 | 166.02 |
| XGBoost (Failure Risk) | 0.23 | 75.32 | 83.22 | 158.77 |
| LSTM (Normal) | 0.43 | 126.4 | 93.74 | 220.57 |
| LSTM (Overloaded) | 0.54 | 123.69 | 96.12 | 220.35 |
| LSTM (Failure Risk) | 0.43 | 124.23 | 91.29 | 215.94 |

Tree models use exact TreeSHAP, so SHAP is inexpensive for them. The LSTM
has no tree structure and uses model-agnostic Kernel SHAP with full
coalition enumeration (2⁷ = 128 subsets), which is why its explanation cost
is higher than its prediction cost.

