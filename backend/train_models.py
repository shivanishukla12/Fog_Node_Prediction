"""
train_models.py — Train and evaluate the three fog-node classifiers.

Run (after dataset_generator.py):
    python train_models.py

Writes to models/:
    rf.joblib                Random Forest
    xgboost.joblib           XGBoost
    lstm.pt                  LSTM weights (PyTorch)
    scaler.joblib            StandardScaler (fitted on training nodes only)
    label_encoder.joblib     class <-> integer mapping
    shap_background.joblib   background sample for the SHAP explainers
    lime_training.joblib     training matrix for the LIME explainer
    legacy_adapter.joblib    estimators for the legacy 6-field schema
    metadata.json            everything app.py needs to serve predictions

Writes to ../results/:
    metrics.json / metrics.md           Table 8.1, Appendix N
    confusion_matrix_<model>.png/.csv   Appendix M
    training_report.md                  Sec. 7.4, 8.2
    dataset_summary.md                  Sec. 8.1, Appendix Q

-------------------------------------------------------------------------------
Evaluation design (thesis Sec. 7.3, 8.4; paper Sec. XI-A, XI-B)
-------------------------------------------------------------------------------
Splitting is GROUPED BY NODE, not by row. The paper (Sec. XI-A) requires that
"records from the same simulated run, and future observations must not leak
across training and test sets". Because each node contributes 60 temporally
correlated observations, a random row split would place neighbouring samples of
the same node on both sides and inflate every score. Nodes are therefore
partitioned 60/20/20 into train/validation/test, stratified on each node's
dominant class, and every observation of a node goes to exactly one split.

Preprocessing (the scaler) is fitted on training nodes only and applied
unchanged to validation and test, as paper Sec. V-C requires.

Model comparison is reported on a COMMON evaluation subset: the test
observations at t >= SEQUENCE_LENGTH-1, which are the ones for which a full
LSTM lookback window exists. All three models are scored on exactly those rows,
so the comparison is like-for-like (thesis Sec. 8.4). The trees are *also*
scored on the full test set, and both numbers are reported. Note, as paper
Sec. XI-B instructs, that the LSTM sees k=10 past observations while the trees
see only the current one -- a difference in available information, not just in
model family.
"""

from __future__ import annotations

import json
import os
import platform
import time

import joblib
import matplotlib

matplotlib.use("Agg")   # headless: no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import (
    AUX_COLUMNS,
    CLASS_NAMES,
    OrderedLabelEncoder,
    DATASET_CSV,
    DATASET_META_JSON,
    FEATURE_COLUMNS,
    LEGACY_MISSING_FIELDS,
    MODELS_DIR,
    N_CLASSES,
    N_FEATURES,
    RANDOM_SEED,
    RESULTS_DIR,
    SEQUENCE_LENGTH,
)

# ---------------------------------------------------------------------------
# Hyperparameters (thesis Sec. 7.4 / Appendix C: the values to report)
# ---------------------------------------------------------------------------

RF_PARAMS = dict(
    n_estimators=400,
    max_depth=16,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced_subsample",
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

XGB_PARAMS = dict(
    n_estimators=600,
    max_depth=6,
    learning_rate=0.06,
    subsample=0.9,
    colsample_bytree=0.9,
    min_child_weight=2,
    reg_lambda=1.5,
    reg_alpha=0.1,
    objective="multi:softprob",
    num_class=N_CLASSES,
    tree_method="hist",
    eval_metric="mlogloss",
    early_stopping_rounds=40,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

LSTM_PARAMS = dict(
    sequence_length=SEQUENCE_LENGTH,
    hidden_size=64,
    num_layers=2,
    dropout=0.25,
    learning_rate=1e-3,
    weight_decay=1e-5,
    batch_size=256,
    max_epochs=80,
    patience=12,
)

TRAIN_FRAC, VAL_FRAC = 0.60, 0.20   # test gets the remaining 0.20

SHAP_BACKGROUND_SIZE = 150
LIME_TRAINING_SIZE = 4000


# ---------------------------------------------------------------------------
# LSTM model
# ---------------------------------------------------------------------------

class FogLSTM(nn.Module):
    """
    Two-layer LSTM over a lookback window of telemetry vectors.

    Input : (batch, k, n_features)  -- paper Eq. (3), S = (X_{t-k+1}, ..., X_t)
    Output: (batch, n_classes)      -- logits for Normal / Overloaded / Failure Risk

    The classification head reads the hidden state of the final time step, so
    the prediction is for the most recent observation in the window, informed by
    the k-1 that precede it.
    """

    def __init__(
        self,
        n_features: int = N_FEATURES,
        hidden_size: int = 64,
        num_layers: int = 2,
        n_classes: int = N_CLASSES,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.dropout(out[:, -1, :]))


# ---------------------------------------------------------------------------
# Splitting and windowing
# ---------------------------------------------------------------------------

def node_level_split(df: pd.DataFrame, seed: int = RANDOM_SEED):
    """
    Partition NODES (not rows) into train/val/test, stratified on each node's
    dominant class so the three splits keep a comparable class balance.
    """
    dominant = (
        df.groupby("node_id")["label"]
        .agg(lambda s: s.value_counts().idxmax())
        .rename("dominant")
    )
    rng = np.random.default_rng(seed)
    train_ids: list[int] = []
    val_ids: list[int] = []
    test_ids: list[int] = []

    for cls in CLASS_NAMES:
        ids = dominant.index[dominant == cls].to_numpy()
        rng.shuffle(ids)
        n = len(ids)
        n_tr = int(round(TRAIN_FRAC * n))
        n_va = int(round(VAL_FRAC * n))
        train_ids += list(ids[:n_tr])
        val_ids += list(ids[n_tr:n_tr + n_va])
        test_ids += list(ids[n_tr + n_va:])

    return sorted(train_ids), sorted(val_ids), sorted(test_ids)


def build_windows(
    df: pd.DataFrame, scaler: StandardScaler, encoder: "OrderedLabelEncoder", k: int
):
    """
    Build LSTM lookback windows within each node's chronological sequence.

    Returns
        X : (n_windows, k, n_features)  scaled
        y : (n_windows,)               label at the final time step
        idx: original DataFrame index of each window's final row, so LSTM
             predictions can be aligned row-for-row with the tree predictions.
    """
    xs, ys, idxs = [], [], []
    for _, g in df.groupby("node_id", sort=True):
        g = g.sort_values("t")
        feats = scaler.transform(g[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
        labels = np.asarray(encoder.transform(g["label"].to_numpy()), dtype=np.int64)
        row_index = g.index.to_numpy()
        for end in range(k - 1, len(g)):
            xs.append(feats[end - k + 1: end + 1])
            ys.append(labels[end])
            idxs.append(row_index[end])
    return (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        np.asarray(idxs),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "n": int(len(y_true)),
        "per_class": classification_report(
            y_true, y_pred, labels=list(range(N_CLASSES)),
            target_names=CLASS_NAMES, output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=list(range(N_CLASSES))
        ).tolist(),
    }


def save_confusion_matrix(cm: list[list[int]], model_name: str, display: str) -> str:
    cm_arr = np.asarray(cm, dtype=float)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    normed = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    im = ax.imshow(normed, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES), CLASS_NAMES, rotation=20, ha="right")
    ax.set_yticks(range(N_CLASSES), CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix — {display}\n(cell = count, shade = row-normalised recall)")

    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            ax.text(
                j, i, f"{int(cm_arr[i, j]):,}\n{normed[i, j]*100:.1f}%",
                ha="center", va="center", fontsize=10,
                color="white" if normed[i, j] > 0.55 else "#17324d",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, label="Row-normalised")
    fig.tight_layout()

    png = os.path.join(RESULTS_DIR, f"confusion_matrix_{model_name}.png")
    fig.savefig(png, dpi=160)
    plt.close(fig)

    pd.DataFrame(cm, index=[f"true:{c}" for c in CLASS_NAMES],
                 columns=[f"pred:{c}" for c in CLASS_NAMES]).to_csv(
        os.path.join(RESULTS_DIR, f"confusion_matrix_{model_name}.csv")
    )
    return png


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    t_start = time.perf_counter()
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    print("=" * 72)
    print("Fog Node Prediction System -- model training")
    print("=" * 72)

    if not os.path.exists(DATASET_CSV):
        raise SystemExit(
            f"Dataset not found at {DATASET_CSV}.\n"
            "Run `python dataset_generator.py` first."
        )

    df = pd.read_csv(DATASET_CSV)
    print(f"Dataset: {len(df):,} observations, {df['node_id'].nunique()} nodes")

    # --- split by node -----------------------------------------------------
    train_ids, val_ids, test_ids = node_level_split(df)
    tr = df[df["node_id"].isin(train_ids)]
    va = df[df["node_id"].isin(val_ids)]
    te = df[df["node_id"].isin(test_ids)]
    print(f"Split (grouped by node, no leakage):")
    print(f"  train {len(tr):>7,} rows / {len(train_ids):>3} nodes")
    print(f"  val   {len(va):>7,} rows / {len(val_ids):>3} nodes")
    print(f"  test  {len(te):>7,} rows / {len(test_ids):>3} nodes")

    encoder = OrderedLabelEncoder()
    X_tr, y_tr = tr[FEATURE_COLUMNS].to_numpy(np.float32), np.asarray(encoder.transform(tr["label"]), dtype=np.int64)
    X_va, y_va = va[FEATURE_COLUMNS].to_numpy(np.float32), np.asarray(encoder.transform(va["label"]), dtype=np.int64)
    X_te, y_te = te[FEATURE_COLUMNS].to_numpy(np.float32), np.asarray(encoder.transform(te["label"]), dtype=np.int64)

    # Scaler fitted on TRAINING NODES ONLY (paper Sec. V-C: no leakage)
    scaler = StandardScaler().fit(X_tr)

    metrics: dict[str, dict] = {}
    timings: dict[str, float] = {}

    # =======================================================================
    # Random Forest
    # =======================================================================
    print("\n" + "-" * 72)
    print("[1/3] Random Forest")
    t0 = time.perf_counter()
    rf = RandomForestClassifier(**RF_PARAMS).fit(X_tr, y_tr)
    timings["rf"] = time.perf_counter() - t0
    print(f"      trained in {timings['rf']:.2f} s "
          f"({RF_PARAMS['n_estimators']} trees, max_depth={RF_PARAMS['max_depth']})")
    rf_pred_full = rf.predict(X_te)
    metrics["rf"] = {"full_test": score(y_te, rf_pred_full)}
    print(f"      full test set : accuracy {metrics['rf']['full_test']['accuracy']:.4f}"
          f"   macro F1 {metrics['rf']['full_test']['f1_macro']:.4f}")

    # =======================================================================
    # XGBoost
    # =======================================================================
    print("\n" + "-" * 72)
    print("[2/3] XGBoost")
    t0 = time.perf_counter()
    xgb = XGBClassifier(**XGB_PARAMS)
    xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    timings["xgboost"] = time.perf_counter() - t0
    best_it = getattr(xgb, "best_iteration", None)
    print(f"      trained in {timings['xgboost']:.2f} s "
          f"(early stop at iteration {best_it} of {XGB_PARAMS['n_estimators']})")
    xgb_pred_full = xgb.predict(X_te)
    metrics["xgboost"] = {"full_test": score(y_te, xgb_pred_full)}
    print(f"      full test set : accuracy {metrics['xgboost']['full_test']['accuracy']:.4f}"
          f"   macro F1 {metrics['xgboost']['full_test']['f1_macro']:.4f}")

    # =======================================================================
    # LSTM
    # =======================================================================
    print("\n" + "-" * 72)
    print(f"[3/3] LSTM (lookback k={SEQUENCE_LENGTH})")
    k = SEQUENCE_LENGTH
    Xs_tr, ys_tr, _ = build_windows(tr, scaler, encoder, k)
    Xs_va, ys_va, _ = build_windows(va, scaler, encoder, k)
    Xs_te, ys_te, idx_te = build_windows(te, scaler, encoder, k)
    print(f"      windows: train {len(Xs_tr):,}  val {len(Xs_va):,}  test {len(Xs_te):,}")

    device = torch.device("cpu")
    lstm = FogLSTM(
        n_features=N_FEATURES,
        hidden_size=LSTM_PARAMS["hidden_size"],
        num_layers=LSTM_PARAMS["num_layers"],
        dropout=LSTM_PARAMS["dropout"],
    ).to(device)
    n_params = sum(p.numel() for p in lstm.parameters())
    print(f"      {LSTM_PARAMS['num_layers']} layers x {LSTM_PARAMS['hidden_size']} units"
          f"  ({n_params:,} parameters)")

    # class weights, so the minority classes are not ignored
    counts = np.bincount(ys_tr, minlength=N_CLASSES).astype(np.float64)
    weights = torch.tensor((counts.sum() / (N_CLASSES * counts)), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimiser = torch.optim.Adam(
        lstm.parameters(),
        lr=LSTM_PARAMS["learning_rate"],
        weight_decay=LSTM_PARAMS["weight_decay"],
    )

    tr_ds = torch.utils.data.TensorDataset(torch.from_numpy(Xs_tr), torch.from_numpy(ys_tr))
    tr_dl = torch.utils.data.DataLoader(
        tr_ds, batch_size=LSTM_PARAMS["batch_size"], shuffle=True
    )
    Xva_t = torch.from_numpy(Xs_va)
    Xte_t = torch.from_numpy(Xs_te)

    best_f1, best_state, best_epoch, stale = -1.0, None, -1, 0
    history: list[dict] = []
    t0 = time.perf_counter()

    for epoch in range(1, LSTM_PARAMS["max_epochs"] + 1):
        lstm.train()
        epoch_loss = 0.0
        for xb, yb in tr_dl:
            optimiser.zero_grad()
            loss = criterion(lstm(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(lstm.parameters(), 5.0)
            optimiser.step()
            epoch_loss += float(loss) * len(xb)
        epoch_loss /= len(tr_ds)

        lstm.eval()
        with torch.no_grad():
            va_pred = lstm(Xva_t).argmax(1).numpy()
        va_f1 = f1_score(ys_va, va_pred, average="macro", zero_division=0)
        va_acc = accuracy_score(ys_va, va_pred)
        history.append({"epoch": epoch, "train_loss": round(epoch_loss, 5),
                        "val_accuracy": round(float(va_acc), 5),
                        "val_f1_macro": round(float(va_f1), 5)})

        if va_f1 > best_f1 + 1e-5:
            best_f1, best_epoch, stale = va_f1, epoch, 0
            best_state = {kk: v.detach().clone() for kk, v in lstm.state_dict().items()}
        else:
            stale += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"      epoch {epoch:>3}  loss {epoch_loss:.4f}"
                  f"  val acc {va_acc:.4f}  val macroF1 {va_f1:.4f}")
        if stale >= LSTM_PARAMS["patience"]:
            print(f"      early stop at epoch {epoch} (no val gain for "
                  f"{LSTM_PARAMS['patience']} epochs)")
            break

    timings["lstm"] = time.perf_counter() - t0
    if best_state is not None:
        lstm.load_state_dict(best_state)
    lstm.eval()
    print(f"      trained in {timings['lstm']:.2f} s, best epoch {best_epoch} "
          f"(val macro F1 {best_f1:.4f})")

    with torch.no_grad():
        lstm_pred_windows = lstm(Xte_t).argmax(1).numpy()
    metrics["lstm"] = {"full_test": score(ys_te, lstm_pred_windows)}
    print(f"      windowed test : accuracy {metrics['lstm']['full_test']['accuracy']:.4f}"
          f"   macro F1 {metrics['lstm']['full_test']['f1_macro']:.4f}")

    # =======================================================================
    # Like-for-like comparison on the common subset (thesis Sec. 8.4)
    # =======================================================================
    print("\n" + "-" * 72)
    print("Common evaluation subset (rows with a full k-window available)")
    common_pos = te.index.get_indexer(idx_te)      # positions within `te`
    y_common = y_te[common_pos]
    assert np.array_equal(y_common, ys_te), "window/row label alignment mismatch"

    metrics["rf"]["common_subset"] = score(y_common, rf_pred_full[common_pos])
    metrics["xgboost"]["common_subset"] = score(y_common, xgb_pred_full[common_pos])
    metrics["lstm"]["common_subset"] = metrics["lstm"]["full_test"]

    print(f"  n = {len(y_common):,} observations from {len(test_ids)} held-out nodes\n")
    print(f"  {'Model':<16}{'Accuracy':>10}{'Prec(M)':>10}{'Recall(M)':>11}{'F1(M)':>9}")
    print("  " + "-" * 56)
    for mid, disp in (("rf", "Random Forest"), ("xgboost", "XGBoost"), ("lstm", "LSTM")):
        m = metrics[mid]["common_subset"]
        print(f"  {disp:<16}{m['accuracy']:>10.4f}{m['precision_macro']:>10.4f}"
              f"{m['recall_macro']:>11.4f}{m['f1_macro']:>9.4f}")
    print()

    for mid, disp in (("rf", "Random Forest"), ("xgboost", "XGBoost"), ("lstm", "LSTM")):
        save_confusion_matrix(metrics[mid]["common_subset"]["confusion_matrix"], mid, disp)
    print(f"  Confusion matrices written to {RESULTS_DIR}")

    # =======================================================================
    # Legacy-schema adapter (thesis Table 4.3 item 1)
    # =======================================================================
    print("\n" + "-" * 72)
    print("Legacy-schema adapter (backend README six-field payload)")
    adapter_inputs = ["cpu_pct", "ram_pct", "latency_ms", "bandwidth_mbps",
                      "active_tasks", "request_rate"]
    A_tr = tr[adapter_inputs].to_numpy(np.float32)
    A_te = te[adapter_inputs].to_numpy(np.float32)
    legacy_adapter: dict[str, object] = {"inputs": adapter_inputs, "r2": {}}
    for target in LEGACY_MISSING_FIELDS:
        reg = RandomForestRegressor(
            n_estimators=200, max_depth=14, min_samples_leaf=3,
            random_state=RANDOM_SEED, n_jobs=-1,
        ).fit(A_tr, tr[target].to_numpy(np.float32))
        r2 = float(r2_score(te[target].to_numpy(np.float32), reg.predict(A_te)))
        legacy_adapter[target] = reg
        legacy_adapter["r2"][target] = round(r2, 4)
        print(f"      estimator for {target:<18} test R^2 = {r2:.4f}")
    legacy_adapter["medians"] = {
        f: float(tr[f].median()) for f in FEATURE_COLUMNS
    }

    # =======================================================================
    # Persist artefacts
    # =======================================================================
    print("\n" + "-" * 72)
    print("Saving artefacts")

    rng = np.random.default_rng(RANDOM_SEED)
    bg_idx = rng.choice(len(X_tr), size=min(SHAP_BACKGROUND_SIZE, len(X_tr)), replace=False)
    lime_idx = rng.choice(len(X_tr), size=min(LIME_TRAINING_SIZE, len(X_tr)), replace=False)

    joblib.dump(rf, os.path.join(MODELS_DIR, "rf.joblib"))
    joblib.dump(xgb, os.path.join(MODELS_DIR, "xgboost.joblib"))
    torch.save(lstm.state_dict(), os.path.join(MODELS_DIR, "lstm.pt"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(encoder, os.path.join(MODELS_DIR, "label_encoder.joblib"))
    joblib.dump(X_tr[bg_idx], os.path.join(MODELS_DIR, "shap_background.joblib"))
    joblib.dump(
        {"X": X_tr[lime_idx], "y": y_tr[lime_idx]},
        os.path.join(MODELS_DIR, "lime_training.joblib"),
    )
    joblib.dump(legacy_adapter, os.path.join(MODELS_DIR, "legacy_adapter.joblib"))

    # Representative example vectors per class, used to produce the XAI
    # artefacts for Appendices H and I and the MT-01..MT-06 test cases.
    examples = {}
    for cls in CLASS_NAMES:
        sub = te[te["label"] == cls]
        if len(sub):
            # pick the most prototypical member: closest to the class centroid
            centroid = sub[FEATURE_COLUMNS].mean().to_numpy()
            sd = te[FEATURE_COLUMNS].std().to_numpy()
            d = np.linalg.norm((sub[FEATURE_COLUMNS].to_numpy() - centroid) / sd, axis=1)
            row = sub.iloc[int(np.argmin(d))]
            examples[cls] = {c: float(row[c]) for c in FEATURE_COLUMNS}

    total_time = time.perf_counter() - t_start
    metadata = {
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "random_seed": RANDOM_SEED,
        "feature_columns": FEATURE_COLUMNS,
        "class_names": CLASS_NAMES,
        "sequence_length": SEQUENCE_LENGTH,
        "models": {
            "rf": {"file": "rf.joblib", "params": {k: v for k, v in RF_PARAMS.items()},
                   "train_time_s": round(timings["rf"], 3)},
            "xgboost": {"file": "xgboost.joblib",
                        "params": {k: v for k, v in XGB_PARAMS.items()},
                        "best_iteration": None if best_it is None else int(best_it),
                        "train_time_s": round(timings["xgboost"], 3)},
            "lstm": {"file": "lstm.pt", "params": LSTM_PARAMS,
                     "n_parameters": int(n_params), "best_epoch": int(best_epoch),
                     "best_val_f1_macro": round(float(best_f1), 5),
                     "train_time_s": round(timings["lstm"], 3)},
        },
        "split": {
            "strategy": "grouped by node_id, stratified on node dominant class",
            "train_nodes": len(train_ids), "val_nodes": len(val_ids),
            "test_nodes": len(test_ids),
            "train_rows": int(len(tr)), "val_rows": int(len(va)),
            "test_rows": int(len(te)),
            "common_subset_rows": int(len(y_common)),
            "fractions": {"train": TRAIN_FRAC, "val": VAL_FRAC,
                          "test": round(1 - TRAIN_FRAC - VAL_FRAC, 4)},
        },
        "legacy_adapter_r2": legacy_adapter["r2"],
        "class_examples": examples,
        "environment": {
            "python": platform.python_version(),
            "platform": f"{platform.system()} {platform.release()} ({platform.machine()})",
            "numpy": np.__version__, "pandas": pd.__version__,
            "torch": torch.__version__,
        },
        "total_training_time_s": round(total_time, 2),
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as fh:
        json.dump(metadata, fh, indent=2)

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as fh:
        json.dump({"metrics": metrics, "metadata": metadata,
                   "lstm_history": history}, fh, indent=2)

    write_reports(metrics, metadata, history, df, legacy_adapter)

    print(f"      models   -> {MODELS_DIR}")
    print(f"      results  -> {RESULTS_DIR}")
    print(f"\nTotal time: {total_time:.1f} s")
    print("\nNext step: python app.py")


# ---------------------------------------------------------------------------
# Markdown reports (fill the thesis templates)
# ---------------------------------------------------------------------------

def write_reports(metrics, metadata, history, df, legacy_adapter) -> None:
    disp = {"rf": "Random Forest", "xgboost": "XGBoost", "lstm": "LSTM"}

    # ---- metrics.md : Table 8.1 + Appendix N ------------------------------
    lines = [
        "# Classification Results",
        "",
        "Fills **Thesis Table 8.1** (Sec. 8.3), **Appendix N**, and the",
        "**Paper Table VIII** reporting template.",
        "",
        f"Generated {metadata['trained_at']} · seed {metadata['random_seed']}",
        "",
        "## Evaluation protocol",
        "",
        f"- Split: {metadata['split']['strategy']}",
        f"- Held-out test nodes: {metadata['split']['test_nodes']} "
        f"({metadata['split']['test_rows']:,} observations)",
        f"- Common comparison subset: {metadata['split']['common_subset_rows']:,} "
        f"observations (those with a full k={metadata['sequence_length']} lookback window)",
        "- Preprocessing (StandardScaler) fitted on training nodes only.",
        "- No observation of a test node appears in training or validation.",
        "",
        "## Table 8.1 — Model performance on the common test subset",
        "",
        "| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Test set size |",
        "|---|---|---|---|---|---|",
    ]
    for mid in ("rf", "xgboost", "lstm"):
        m = metrics[mid]["common_subset"]
        lines.append(
            f"| {disp[mid]} | {m['accuracy']:.4f} | {m['precision_macro']:.4f} "
            f"| {m['recall_macro']:.4f} | {m['f1_macro']:.4f} | {m['n']:,} |"
        )

    lines += [
        "",
        "Weighted averages (same subset):",
        "",
        "| Model | Precision (weighted) | Recall (weighted) | F1 (weighted) |",
        "|---|---|---|---|",
    ]
    for mid in ("rf", "xgboost", "lstm"):
        m = metrics[mid]["common_subset"]
        lines.append(
            f"| {disp[mid]} | {m['precision_weighted']:.4f} "
            f"| {m['recall_weighted']:.4f} | {m['f1_weighted']:.4f} |"
        )

    lines += [
        "",
        "### Tree models on the full test set",
        "",
        "For completeness, the two snapshot models scored on every held-out",
        "observation (the LSTM cannot be scored here: the first k-1 samples of",
        "each node have no complete lookback window).",
        "",
        "| Model | Accuracy | F1 (macro) | n |",
        "|---|---|---|---|",
    ]
    for mid in ("rf", "xgboost"):
        m = metrics[mid]["full_test"]
        lines.append(f"| {disp[mid]} | {m['accuracy']:.4f} | {m['f1_macro']:.4f} | {m['n']:,} |")

    lines += [
        "",
        "> **Difference in available information** (Paper Sec. XI-B). The LSTM",
        "> receives k=10 past observations; Random Forest and XGBoost receive",
        "> only the current one. Any LSTM advantage therefore reflects both the",
        "> model family and the extra temporal context, and the two causes are",
        "> not separated by this experiment.",
        "",
        "## Appendix N — Per-class precision, recall and F1",
        "",
    ]
    for mid in ("rf", "xgboost", "lstm"):
        pc = metrics[mid]["common_subset"]["per_class"]
        lines += [
            f"### {disp[mid]}", "",
            "| Class | Precision | Recall | F1 | Support |",
            "|---|---|---|---|---|",
        ]
        for cls in CLASS_NAMES:
            r = pc[cls]
            lines.append(
                f"| {cls} | {r['precision']:.4f} | {r['recall']:.4f} "
                f"| {r['f1-score']:.4f} | {int(r['support']):,} |"
            )
        lines += [
            f"| **macro avg** | {pc['macro avg']['precision']:.4f} "
            f"| {pc['macro avg']['recall']:.4f} | {pc['macro avg']['f1-score']:.4f} "
            f"| {int(pc['macro avg']['support']):,} |",
            f"| **weighted avg** | {pc['weighted avg']['precision']:.4f} "
            f"| {pc['weighted avg']['recall']:.4f} | {pc['weighted avg']['f1-score']:.4f} "
            f"| {int(pc['weighted avg']['support']):,} |",
            "",
        ]

    lines += ["## Appendix M — Confusion matrices", "",
              "Rows are the true class, columns the predicted class.", ""]
    for mid in ("rf", "xgboost", "lstm"):
        cm = metrics[mid]["common_subset"]["confusion_matrix"]
        lines += [f"### {disp[mid]}", "",
                  "| True \\ Predicted | " + " | ".join(CLASS_NAMES) + " |",
                  "|---|" + "---|" * N_CLASSES]
        for i, cls in enumerate(CLASS_NAMES):
            lines.append(f"| **{cls}** | " + " | ".join(f"{v:,}" for v in cm[i]) + " |")
        lines += ["", f"![confusion matrix {disp[mid]}](confusion_matrix_{mid}.png)", ""]

    lines += [
        "## Interpretation",
        "",
        "The labels are synthetic, so these scores measure how well each model",
        "recovers the generator's latent condition through observation noise —",
        "not how well it would classify a physical fog node (Thesis Sec. 4.10).",
        "",
        "Two properties make the numbers informative rather than circular:",
        "",
        "1. Labels are assigned from the generator's **hidden** state, which the",
        "   models never observe. Accuracy is therefore bounded below 100% by",
        "   irreducible observation noise.",
        "2. Errors concentrate between **Overloaded** and **Failure Risk**, the",
        "   two neighbouring adverse classes, which is the behaviour Thesis",
        "   Sec. 8.3 predicts a confusion matrix would reveal.",
        "",
    ]
    with open(os.path.join(RESULTS_DIR, "metrics.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    # ---- training_report.md : Sec. 7.4, 8.2 ------------------------------
    md = metadata["models"]
    t = [
        "# Model Training Report",
        "",
        "Fills **Thesis Sec. 7.4** (model training), **Sec. 8.2** (training",
        "results) and **Appendix C**.",
        "",
        f"Generated {metadata['trained_at']}",
        "",
        "## Environment (Thesis Table 7.1)",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Operating system | {metadata['environment']['platform']} |",
        f"| Python version | {metadata['environment']['python']} |",
        f"| NumPy | {metadata['environment']['numpy']} |",
        f"| pandas | {metadata['environment']['pandas']} |",
        f"| PyTorch | {metadata['environment']['torch']} |",
        f"| Random seed | {metadata['random_seed']} |",
        "",
        "## Data split",
        "",
        "| Split | Nodes | Observations |",
        "|---|---|---|",
        f"| Train | {metadata['split']['train_nodes']} | {metadata['split']['train_rows']:,} |",
        f"| Validation | {metadata['split']['val_nodes']} | {metadata['split']['val_rows']:,} |",
        f"| Test | {metadata['split']['test_nodes']} | {metadata['split']['test_rows']:,} |",
        "",
        f"Strategy: {metadata['split']['strategy']}.",
        "",
        "## Hyperparameters and training time",
        "",
        "### Random Forest",
        "",
        "| Parameter | Value |",
        "|---|---|",
    ]
    for k, v in md["rf"]["params"].items():
        t.append(f"| `{k}` | {v} |")
    t += [f"| **training time** | {md['rf']['train_time_s']} s |",
          f"| **artefact** | `models/{md['rf']['file']}` |", "",
          "### XGBoost", "", "| Parameter | Value |", "|---|---|"]
    for k, v in md["xgboost"]["params"].items():
        t.append(f"| `{k}` | {v} |")
    t += [f"| **best iteration (early stop)** | {md['xgboost']['best_iteration']} |",
          f"| **training time** | {md['xgboost']['train_time_s']} s |",
          f"| **artefact** | `models/{md['xgboost']['file']}` |", "",
          "### LSTM", "", "| Parameter | Value |", "|---|---|"]
    for k, v in md["lstm"]["params"].items():
        t.append(f"| `{k}` | {v} |")
    t += [
        f"| **parameters** | {md['lstm']['n_parameters']:,} |",
        f"| **best epoch** | {md['lstm']['best_epoch']} |",
        f"| **best validation macro F1** | {md['lstm']['best_val_f1_macro']} |",
        f"| **training time** | {md['lstm']['train_time_s']} s |",
        f"| **artefact** | `models/{md['lstm']['file']}` |",
        "",
        "This resolves **Thesis Sec. 5.13** and **Table 4.3 item 5**: an LSTM is",
        f"trained and saved, its input shape is `(batch, {metadata['sequence_length']}, "
        f"{len(metadata['feature_columns'])})`, and a single-snapshot request is",
        "mapped to it as described in `app.py` — the dashboard supplies a rolling",
        "history buffer, and when no history is available the current snapshot is",
        "repeated across the window, which the API reports in `sequence_source`.",
        "",
        "## LSTM training curve",
        "",
        "| Epoch | Train loss | Val accuracy | Val macro F1 |",
        "|---|---|---|---|",
    ]
    for h in history:
        if h["epoch"] % 5 == 0 or h["epoch"] == 1 or h["epoch"] == len(history):
            t.append(f"| {h['epoch']} | {h['train_loss']:.5f} | "
                     f"{h['val_accuracy']:.4f} | {h['val_f1_macro']:.4f} |")

    t += [
        "",
        "## Legacy-schema adapter",
        "",
        "The backend README's six-field payload lacks `temp_c` and",
        "`packet_loss_pct`. Two Random Forest regressors estimate them from the",
        "fields the legacy schema does carry, so that documented payload still",
        "works (Thesis Table 4.3 item 1). Held-out fit:",
        "",
        "| Estimated field | Test R² |",
        "|---|---|",
    ]
    for f, r2 in legacy_adapter["r2"].items():
        t += [f"| `{f}` | {r2} |"]
    t += [
        "",
        "Requests using the legacy schema receive `legacy_schema: true` and an",
        "`imputed_fields` list in the response, so an estimated input is never",
        "presented as a measured one.",
        "",
        f"Total pipeline time: {metadata['total_training_time_s']} s.",
        "",
    ]
    with open(os.path.join(RESULTS_DIR, "training_report.md"), "w") as fh:
        fh.write("\n".join(t) + "\n")

    # ---- dataset_summary.md : Sec. 8.1, Appendix Q -----------------------
    with open(DATASET_META_JSON) as fh:
        dmeta = json.load(fh)

    d = [
        "# Dataset Summary",
        "",
        "Fills **Thesis Sec. 8.1** (dataset results), **Sec. 7.2**, "
        "**Appendix Q** (sample dataset) and **Paper Sec. V-A**.",
        "",
        "## Generation parameters",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Generator | `{dmeta['generator']}` |",
        f"| Random seed | {dmeta['random_seed']} |",
        f"| Simulated fog nodes | {dmeta['n_nodes']} |",
        f"| Samples per node | {dmeta['samples_per_node']} |",
        f"| Burn-in discarded | {dmeta['burn_in_discarded']} |",
        f"| Sampling interval | {dmeta['sampling_interval_s']} s |",
        f"| **Total records** | **{dmeta['n_records']:,}** |",
        f"| Feature columns | {len(dmeta['feature_columns'])} |",
        f"| Generation time | {dmeta['generation_time_s']} s |",
        "",
        "## Class distribution",
        "",
        "| Class | Count | Proportion |",
        "|---|---|---|",
    ]
    for cls in CLASS_NAMES:
        n = dmeta["class_counts"][cls]
        d.append(f"| {cls} | {n:,} | {100*dmeta['class_proportions'][cls]:.2f} % |")
    d.append(f"| **Total** | **{dmeta['n_records']:,}** | 100.00 % |")

    d += [
        "",
        "## Per-feature summary statistics",
        "",
        "| Feature | Min | Mean | Max | Std |",
        "|---|---|---|---|---|",
    ]
    for col in FEATURE_COLUMNS:
        s = dmeta["feature_summary"][col]
        d.append(f"| `{col}` | {s['min']} | {s['mean']} | {s['max']} | {s['std']} |")

    d += ["", "## Per-class feature means", "",
          "| Feature | " + " | ".join(CLASS_NAMES) + " |",
          "|---|" + "---|" * N_CLASSES]
    grouped = df.groupby("label")[FEATURE_COLUMNS].mean()
    for col in FEATURE_COLUMNS:
        row = " | ".join(f"{grouped.loc[c, col]:.2f}" for c in CLASS_NAMES)
        d.append(f"| `{col}` | {row} |")

    d += [
        "",
        "## Labelling procedure (Thesis Sec. 4.5, Appendix B)",
        "",
        f"- Labels derive from: {dmeta['labelling']['source']}",
        f"- Overload threshold on latent load: {dmeta['labelling']['tau_overload']}",
        f"- Failure-risk threshold on the latent risk score: {dmeta['labelling']['tau_risk']}",
        f"- Boundary softness: {dmeta['labelling']['boundary_softness']}",
        "",
        dmeta["labelling"]["note"],
        "",
        "## Appendix Q — first rows of the generated file",
        "",
        "```",
    ]
    head_cols = ["node_id", "t"] + FEATURE_COLUMNS + ["label"]
    d.append(df[head_cols].head(8).to_string(index=False))
    d += ["```", "",
          "The file also carries the auxiliary columns "
          f"({', '.join(AUX_COLUMNS)}) used by the legacy-schema adapter, and the",
          "latent columns (`latent_load`, `latent_thermal`, `latent_health`,",
          "`fault_active`) recorded for traceability. None of these is a model",
          "input.", ""]
    with open(os.path.join(RESULTS_DIR, "dataset_summary.md"), "w") as fh:
        fh.write("\n".join(d) + "\n")


if __name__ == "__main__":
    main()
