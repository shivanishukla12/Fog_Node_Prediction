# Classification Results

Fills **Thesis Table 8.1** (Sec. 8.3), **Appendix N**, and the
**Paper Table VIII** reporting template.

Generated 2026-10-08 23:50:04 · seed 42

## Evaluation protocol

- Split: grouped by node_id, stratified on node dominant class
- Held-out test nodes: 120 (7,200 observations)
- Common comparison subset: 6,120 observations (those with a full k=10 lookback window)
- Preprocessing (StandardScaler) fitted on training nodes only.
- No observation of a test node appears in training or validation.

## Table 8.1 — Model performance on the common test subset

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Test set size |
|---|---|---|---|---|---|
| Random Forest | 0.8884 | 0.8850 | 0.8867 | 0.8856 | 6,120 |
| XGBoost | 0.8873 | 0.8842 | 0.8853 | 0.8845 | 6,120 |
| LSTM | 0.9028 | 0.9003 | 0.9028 | 0.9005 | 6,120 |

Weighted averages (same subset):

| Model | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---|---|---|
| Random Forest | 0.8897 | 0.8884 | 0.8888 |
| XGBoost | 0.8883 | 0.8873 | 0.8875 |
| LSTM | 0.9060 | 0.9028 | 0.9035 |

### Tree models on the full test set

For completeness, the two snapshot models scored on every held-out
observation (the LSTM cannot be scored here: the first k-1 samples of
each node have no complete lookback window).

| Model | Accuracy | F1 (macro) | n |
|---|---|---|---|
| Random Forest | 0.8885 | 0.8852 | 7,200 |
| XGBoost | 0.8875 | 0.8842 | 7,200 |

> **Difference in available information** (Paper Sec. XI-B). The LSTM
> receives k=10 past observations; Random Forest and XGBoost receive
> only the current one. Any LSTM advantage therefore reflects both the
> model family and the extra temporal context, and the two causes are
> not separated by this experiment.

## Appendix N — Per-class precision, recall and F1

### Random Forest

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.9121 | 0.9066 | 0.9094 | 2,324 |
| Overloaded | 0.8274 | 0.8716 | 0.8489 | 1,705 |
| Failure Risk | 0.9156 | 0.8819 | 0.8984 | 2,091 |
| **macro avg** | 0.8850 | 0.8867 | 0.8856 | 6,120 |
| **weighted avg** | 0.8897 | 0.8884 | 0.8888 | 6,120 |

### XGBoost

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.9048 | 0.9083 | 0.9066 | 2,324 |
| Overloaded | 0.8315 | 0.8680 | 0.8494 | 1,705 |
| Failure Risk | 0.9163 | 0.8795 | 0.8975 | 2,091 |
| **macro avg** | 0.8842 | 0.8853 | 0.8845 | 6,120 |
| **weighted avg** | 0.8883 | 0.8873 | 0.8875 | 6,120 |

### LSTM

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Normal | 0.9288 | 0.9144 | 0.9215 | 2,324 |
| Overloaded | 0.8273 | 0.9103 | 0.8668 | 1,705 |
| Failure Risk | 0.9448 | 0.8838 | 0.9133 | 2,091 |
| **macro avg** | 0.9003 | 0.9028 | 0.9005 | 6,120 |
| **weighted avg** | 0.9060 | 0.9028 | 0.9035 | 6,120 |

## Appendix M — Confusion matrices

Rows are the true class, columns the predicted class.

### Random Forest

| True \ Predicted | Normal | Overloaded | Failure Risk |
|---|---|---|---|
| **Normal** | 2,107 | 128 | 89 |
| **Overloaded** | 138 | 1,486 | 81 |
| **Failure Risk** | 65 | 182 | 1,844 |

![confusion matrix Random Forest](confusion_matrix_rf.png)

### XGBoost

| True \ Predicted | Normal | Overloaded | Failure Risk |
|---|---|---|---|
| **Normal** | 2,111 | 123 | 90 |
| **Overloaded** | 147 | 1,480 | 78 |
| **Failure Risk** | 75 | 177 | 1,839 |

![confusion matrix XGBoost](confusion_matrix_xgboost.png)

### LSTM

| True \ Predicted | Normal | Overloaded | Failure Risk |
|---|---|---|---|
| **Normal** | 2,125 | 130 | 69 |
| **Overloaded** | 114 | 1,552 | 39 |
| **Failure Risk** | 49 | 194 | 1,848 |

![confusion matrix LSTM](confusion_matrix_lstm.png)

## Interpretation

The labels are synthetic, so these scores measure how well each model
recovers the generator's latent condition through observation noise —
not how well it would classify a physical fog node (Thesis Sec. 4.10).

Two properties make the numbers informative rather than circular:

1. Labels are assigned from the generator's **hidden** state, which the
   models never observe. Accuracy is therefore bounded below 100% by
   irreducible observation noise.
2. Errors concentrate between **Overloaded** and **Failure Risk**, the
   two neighbouring adverse classes, which is the behaviour Thesis
   Sec. 8.3 predicts a confusion matrix would reveal.

