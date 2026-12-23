"""
app.py — Fog Node Prediction System backend API.

Run (after dataset_generator.py and train_models.py):
    python app.py

Serves on http://127.0.0.1:8000
    GET  /                      service description
    GET  /health                liveness + which models loaded
    GET  /meta                  slider ranges, classes, model ids (for the UI)
    POST /predict               classify one telemetry observation + explain it
    GET  /shap_images/<file>    generated SHAP / LIME images (static)
    GET  /docs                  interactive OpenAPI documentation

-------------------------------------------------------------------------------
Open items from the thesis that this module resolves
-------------------------------------------------------------------------------
Sec. 4.3 / Table 4.3 item 7   the class -> `status` string mapping is defined
                              in common.CLASS_TO_STATUS, and the raw class name
                              is also returned as `predicted_class`.
Sec. 4.3 / Paper Sec. X-B     `overload_probability` is P(Overloaded) x 100
                              (Eq. 16). The combined adverse quantity (Eq. 17)
                              is returned separately as `adverse_probability`,
                              so the two conventions are never conflated.
Sec. 4.2 / Table 4.3 item 1   both documented input schemas are accepted; the
                              legacy one is adapted and flagged.
Sec. 5.5                      validation rules are explicit pydantic bounds
                              taken from the documented slider ranges.
Sec. 5.8 / Table 4.3 item 5   model ids are "rf", "xgboost", "lstm", all three
                              backed by a trained artefact.
Sec. 5.9 / Sec. 9.1           every request writes a UNIQUELY NAMED image, so
                              concurrent users cannot see each other's plots.
                              `latest_shap.png` is still written, because the
                              frontend README documents that URL.
Table 4.3 item 6              LIME is computed and returned, not merely listed.
"""

from __future__ import annotations

import io
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

import joblib
import matplotlib

matplotlib.use("Agg")   # headless rendering; must precede pyplot
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from lime.lime_tabular import LimeTabularExplainer
from pydantic import BaseModel, Field, ValidationError, field_validator

from common import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    CLASS_TO_SEVERITY,
    CLASS_TO_STATUS,
    FEATURE_BY_NAME,
    FEATURE_COLUMNS,
    LEGACY_COLUMNS,
    LEGACY_DIRECT_MAP,
    LEGACY_MISSING_FIELDS,
    MODEL_DISPLAY_NAMES,
    MODEL_IDS,
    MODELS_DIR,
    N_FEATURES,
    OVERLOAD_PROBABILITY_DEFINITION,
    PROJECT_DIR,
    SEQUENCE_LENGTH,
    SHAP_IMAGES_DIR,
    clamp_to_schema,
    feature_metadata,
    resolve_model_id,
)
from train_models import FogLSTM

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "").rstrip("/")
FRONTEND_INDEX = os.path.join(PROJECT_DIR, "frontend", "index.html")


def _request_base_url(request: Request) -> str:
    """Resolve the external base URL from PUBLIC_BASE_URL or proxy headers."""
    if PUBLIC_BASE_URL:
        return PUBLIC_BASE_URL
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host", request.headers.get("host", "")).split(",")[0].strip()
    if host:
        return f"{proto}://{host}"
    return str(request.base_url).rstrip("/")


def _allowed_origins() -> list[str]:
    raw = os.environ.get("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]

# How many generated images to keep on disk before pruning the oldest.
IMAGE_RETENTION = 400

# Dark palette, so the generated plots sit naturally in the dashboard.
PLOT_BG = "#0d1420"
PLOT_FG = "#e6edf7"
PLOT_GRID = "#223049"
COLOUR_POSITIVE = "#ff5470"   # pushes the score toward the predicted class
COLOUR_NEGATIVE = "#38bdf8"   # pushes the score away from it


# ===========================================================================
# Request / response schemas
# ===========================================================================

def _feature_field(name: str):
    spec = FEATURE_BY_NAME[name]
    return Field(
        ...,
        ge=spec.minimum,
        le=spec.maximum,
        description=f"{spec.label} ({spec.unit}). {spec.description}",
        json_schema_extra={"example": spec.default},
    )


class CanonicalRequest(BaseModel):
    """
    The frontend contract (Thesis Table 6.5 / Paper Table V) — authoritative.
    """

    model: str = Field("rf", description=f"One of: {', '.join(MODEL_IDS)}")
    cpu_pct: float = _feature_field("cpu_pct")
    ram_pct: float = _feature_field("ram_pct")
    temp_c: float = _feature_field("temp_c")
    latency_ms: float = _feature_field("latency_ms")
    packet_loss_pct: float = _feature_field("packet_loss_pct")
    active_tasks: int = _feature_field("active_tasks")
    bandwidth_mbps: float = _feature_field("bandwidth_mbps")

    # Optional rolling history for the LSTM. Each entry is one past telemetry
    # vector, oldest first, in FEATURE_COLUMNS order. The current observation
    # must NOT be included: it is appended server-side.
    history: list[list[float]] | None = Field(
        None,
        description=(
            f"Optional past telemetry vectors, oldest first, each of length "
            f"{N_FEATURES} in the order {FEATURE_COLUMNS}. Used by the LSTM to "
            f"form its k={SEQUENCE_LENGTH} lookback window."
        ),
    )

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str) -> str:
        return resolve_model_id(v)   # raises ValueError -> 422

    @field_validator("history")
    @classmethod
    def _check_history(cls, v):
        if v is None:
            return v
        if len(v) > 500:
            raise ValueError("history may contain at most 500 observations")
        for i, row in enumerate(v):
            if len(row) != N_FEATURES:
                raise ValueError(
                    f"history[{i}] has {len(row)} values; expected {N_FEATURES} "
                    f"in the order {FEATURE_COLUMNS}"
                )
        return v


class LegacyRequest(BaseModel):
    """
    The backend README's six-field payload (Thesis Appendix G, Table 4.3 item 1).

    Accepted for compatibility. `temp_c` and `packet_loss_pct` have no
    counterpart here and are estimated by the legacy adapter; the response says
    so in `imputed_fields`.
    """

    model: str = Field("rf", description=f"One of: {', '.join(MODEL_IDS)}")
    cpu_utilization: float = Field(..., ge=0, le=100)
    memory_usage: float = Field(..., ge=0, le=100)
    bandwidth: float = Field(..., ge=0, le=1000)
    queue_length: float = Field(..., ge=0, le=500)
    request_rate: float = Field(..., ge=0, le=2000)
    response_latency: float = Field(..., ge=0, le=1000)

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str) -> str:
        return resolve_model_id(v)


# ===========================================================================
# Artefact registry
# ===========================================================================

class Registry:
    """Loads the trained artefacts once at startup and holds the explainers."""

    def __init__(self) -> None:
        self.ready = False
        self.metadata: dict[str, Any] = {}
        self.models: dict[str, Any] = {}
        self.scaler = None
        self.encoder = None
        self.legacy_adapter: dict[str, Any] = {}
        self.tree_explainers: dict[str, Any] = {}
        self.kernel_explainer = None
        self.lime_explainer = None
        self.background = None
        self.error: str | None = None

    # -- loading ----------------------------------------------------------
    def load(self) -> None:
        required = [
            "metadata.json", "rf.joblib", "xgboost.joblib", "lstm.pt",
            "scaler.joblib", "label_encoder.joblib", "shap_background.joblib",
            "lime_training.joblib", "legacy_adapter.joblib",
        ]
        missing = [f for f in required if not os.path.exists(os.path.join(MODELS_DIR, f))]
        if missing:
            self.error = (
                "Missing trained artefacts: " + ", ".join(missing) +
                ". Run `python dataset_generator.py` then `python train_models.py`."
            )
            print("!! " + self.error)
            return

        p = lambda f: os.path.join(MODELS_DIR, f)   # noqa: E731

        with open(p("metadata.json")) as fh:
            self.metadata = json.load(fh)

        self.scaler = joblib.load(p("scaler.joblib"))
        self.encoder = joblib.load(p("label_encoder.joblib"))
        self.legacy_adapter = joblib.load(p("legacy_adapter.joblib"))
        self.background = joblib.load(p("shap_background.joblib"))

        self.models["rf"] = joblib.load(p("rf.joblib"))
        self.models["xgboost"] = joblib.load(p("xgboost.joblib"))

        lstm_cfg = self.metadata["models"]["lstm"]["params"]
        lstm = FogLSTM(
            n_features=N_FEATURES,
            hidden_size=lstm_cfg["hidden_size"],
            num_layers=lstm_cfg["num_layers"],
            dropout=lstm_cfg["dropout"],
        )
        lstm.load_state_dict(
            torch.load(p("lstm.pt"), map_location="cpu", weights_only=True)
        )
        lstm.eval()
        self.models["lstm"] = lstm

        # --- SHAP explainers ---------------------------------------------
        # Tree ensembles get the exact, fast TreeSHAP algorithm (Paper
        # Sec. 5.16 / [10]). The LSTM is not a tree, so it uses the
        # model-agnostic Kernel explainer over the final time step.
        self.tree_explainers["rf"] = shap.TreeExplainer(self.models["rf"])
        self.tree_explainers["xgboost"] = shap.TreeExplainer(self.models["xgboost"])

        bg_small = self.background[: min(50, len(self.background))]
        self.kernel_explainer = shap.KernelExplainer(
            self._lstm_probability_from_snapshot, self.scaler.transform(bg_small)
        )

        # --- LIME explainer ----------------------------------------------
        lime_data = joblib.load(p("lime_training.joblib"))
        self.lime_explainer = LimeTabularExplainer(
            training_data=lime_data["X"],
            training_labels=lime_data["y"],
            feature_names=FEATURE_COLUMNS,
            class_names=CLASS_NAMES,
            discretize_continuous=True,
            mode="classification",
            random_state=self.metadata.get("random_seed", 42),
        )

        self.ready = True
        print(f"   models loaded      : {', '.join(MODEL_IDS)}")
        print(f"   trained at         : {self.metadata.get('trained_at')}")
        print(f"   LSTM lookback k    : {self.metadata.get('sequence_length')}")

    # -- LSTM helpers -----------------------------------------------------
    # The window that the KernelExplainer / LIME perturbations are evaluated
    # against. Set per request so the explanation is conditioned on the real
    # history the caller supplied.
    _explain_window_scaled: np.ndarray | None = None

    def _lstm_probability_from_snapshot(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Model-agnostic wrapper: map a batch of *single scaled snapshots* to class
        probabilities by substituting each snapshot into the final position of
        the current lookback window.

        Explanations for the LSTM are therefore attributions of the CURRENT
        observation's features, holding the preceding k-1 observations fixed.
        """
        X_scaled = np.atleast_2d(np.asarray(X_scaled, dtype=np.float32))
        n = len(X_scaled)
        if self._explain_window_scaled is None:
            window = np.repeat(X_scaled[:, None, :], SEQUENCE_LENGTH, axis=1)
        else:
            window = np.repeat(
                self._explain_window_scaled[None, :, :].astype(np.float32), n, axis=0
            )
            window[:, -1, :] = X_scaled
        with torch.no_grad():
            logits = self.models["lstm"](torch.from_numpy(window.astype(np.float32)))
            return torch.softmax(logits, dim=1).numpy()

    def predict_proba(self, X_raw: np.ndarray, model_id: str) -> np.ndarray:
        """Class probabilities for raw (unscaled) feature rows."""
        if model_id == "lstm":
            return self._lstm_probability_from_snapshot(self.scaler.transform(X_raw))
        return self.models[model_id].predict_proba(X_raw)


REGISTRY = Registry()


# ===========================================================================
# SHAP / LIME computation
# ===========================================================================

def _normalise_tree_shap(raw, class_index: int, expected) -> tuple[np.ndarray, float]:
    """
    Reduce the many shapes TreeExplainer can return to (values, base_value)
    for one class and one observation.

    shap returns, depending on version and model family:
      * list of (n, n_features) arrays, one per class
      * (n, n_features, n_classes)
      * (n, n_classes, n_features)
      * (n, n_features) for a binary / single-output model
    """
    arr = raw[class_index] if isinstance(raw, list) else np.asarray(raw)
    arr = np.asarray(arr)

    if arr.ndim == 3:
        if arr.shape[1] == N_FEATURES:          # (n, n_features, n_classes)
            values = arr[0, :, class_index]
        else:                                    # (n, n_classes, n_features)
            values = arr[0, class_index, :]
    elif arr.ndim == 2:
        values = arr[0] if arr.shape[-1] == N_FEATURES else arr[:, class_index]
    else:
        values = arr

    base = expected
    if isinstance(base, (list, tuple, np.ndarray)):
        base = np.asarray(base).ravel()
        base = float(base[class_index]) if base.size > class_index else float(base[0])
    return np.asarray(values, dtype=float).ravel()[:N_FEATURES], float(base)


def compute_shap(
    values_raw: np.ndarray, model_id: str, class_index: int, probability: float
) -> tuple[np.ndarray, float, float, str]:
    """
    SHAP attributions for one observation, for the predicted class.

    Returns (values, base_value, explained_value, explained_quantity).

    Paper Sec. VII-B requires the explained quantity to be stated explicitly,
    because it differs by model and explainer:

      * Random Forest  -- sklearn's TreeExplainer attributes the predicted
        CLASS PROBABILITY, so base + sum(phi) reconstructs P(class | X).
      * XGBoost        -- a multi:softprob booster is explained in MARGIN
        (log-odds) space. shap cannot produce probability-space values for a
        multiclass booster, so base + sum(phi) reconstructs the RAW MARGIN for
        the predicted class, not its probability. Reporting it as a probability
        would be wrong, so the margin is what is reported.
      * LSTM           -- Kernel SHAP wraps the softmax output, so the explained
        quantity is again the predicted class probability.
    """
    if model_id in REGISTRY.tree_explainers:
        explainer = REGISTRY.tree_explainers[model_id]
        raw = explainer.shap_values(values_raw.reshape(1, -1), check_additivity=False)
        values, base = _normalise_tree_shap(raw, class_index, explainer.expected_value)

        if model_id == "xgboost":
            margins = REGISTRY.models["xgboost"].predict(
                values_raw.reshape(1, -1), output_margin=True
            )
            explained = float(np.asarray(margins).ravel()[class_index])
            return values, base, explained, "margin"
        return values, base, probability, "probability"

    # LSTM: model-agnostic Kernel SHAP. nsamples = 2**7 enumerates every
    # feature coalition exactly, so no sampling error is introduced.
    scaled = REGISTRY.scaler.transform(values_raw.reshape(1, -1))
    raw = REGISTRY.kernel_explainer.shap_values(scaled, nsamples=128, silent=True)
    values, base = _normalise_tree_shap(
        raw, class_index, REGISTRY.kernel_explainer.expected_value
    )
    return values, base, probability, "probability"


def compute_lime(values_raw: np.ndarray, model_id: str, class_index: int):
    """LIME local surrogate coefficients for one observation."""
    explanation = REGISTRY.lime_explainer.explain_instance(
        data_row=values_raw.astype(np.float64),
        predict_fn=lambda X: REGISTRY.predict_proba(np.asarray(X, dtype=np.float32), model_id),
        labels=(class_index,),
        num_features=N_FEATURES,
        num_samples=1500,
    )
    # map_exp_to_feature_index: LIME reports (feature_index, weight) pairs
    weights = dict(explanation.as_map()[class_index])
    coefficients = np.array([weights.get(i, 0.0) for i in range(N_FEATURES)])
    conditions = {
        FEATURE_COLUMNS[i]: text
        for text, _ in explanation.as_list(label=class_index)
        for i in [_lime_feature_index(text)]
        if i is not None
    }
    return coefficients, explanation, conditions


def _lime_feature_index(condition_text: str) -> int | None:
    """Recover the feature a LIME condition string such as 'cpu_pct > 80.1' refers to."""
    for i, name in enumerate(FEATURE_COLUMNS):
        if name in condition_text:
            return i
    return None


# ===========================================================================
# Plotting
# ===========================================================================

def _style_axes(ax) -> None:
    ax.set_facecolor(PLOT_BG)
    ax.grid(axis="x", color=PLOT_GRID, linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(PLOT_GRID)
    ax.tick_params(colors=PLOT_FG, labelsize=9)


def _contribution_plot(
    contributions: np.ndarray,
    values: np.ndarray,
    title: str,
    subtitle: str,
    footer: str,
    path: str,
) -> None:
    """Horizontal signed-contribution bar chart, largest magnitude at the top."""
    order = np.argsort(np.abs(contributions))      # ascending -> largest on top
    labels, bars = [], []
    for i in order:
        spec = FEATURE_BY_NAME[FEATURE_COLUMNS[i]]
        shown = int(values[i]) if spec.integer else round(float(values[i]), 1)
        labels.append(f"{spec.label}  =  {shown}{'' if spec.unit == 'count' else ' ' + spec.unit}")
        bars.append(contributions[i])

    fig, ax = plt.subplots(figsize=(8.6, 4.9), facecolor=PLOT_BG)
    colours = [COLOUR_POSITIVE if b >= 0 else COLOUR_NEGATIVE for b in bars]
    y = np.arange(len(bars))
    ax.barh(y, bars, color=colours, height=0.66)
    ax.set_yticks(y, labels, color=PLOT_FG)
    _style_axes(ax)
    ax.axvline(0, color=PLOT_FG, linewidth=1.0, alpha=0.55)

    span = max(np.abs(bars).max(), 1e-9)
    for yi, b in zip(y, bars):
        offset = span * 0.022
        ax.text(
            b + (offset if b >= 0 else -offset), yi, f"{b:+.4f}",
            va="center", ha="left" if b >= 0 else "right",
            color=PLOT_FG, fontsize=9, fontweight="600",
        )
    ax.set_xlim(min(0, min(bars)) - span * 0.30, max(0, max(bars)) + span * 0.30)

    ax.set_title(title, color=PLOT_FG, fontsize=13, fontweight="700", loc="left", pad=22)
    ax.text(0, 1.035, subtitle, transform=ax.transAxes, color="#9fb3cd",
            fontsize=9.5, va="bottom")
    fig.text(0.013, 0.015, footer, color="#7d91ab", fontsize=8.2, va="bottom")

    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(path, dpi=150, facecolor=PLOT_BG)
    plt.close(fig)


def save_shap_plot(
    shap_values: np.ndarray, base_value: float, values: np.ndarray,
    predicted_class: str, model_id: str, explained_value: float,
    explained_quantity: str, path: str,
) -> None:
    total = base_value + float(shap_values.sum())
    if explained_quantity == "probability":
        what = f"explaining P({predicted_class} | X) = {explained_value:.4f}"
        raises = f"raises P({predicted_class})"
    else:
        what = (f"explaining the raw margin (log-odds) for {predicted_class} "
                f"= {explained_value:.4f}")
        raises = f"raises the {predicted_class} margin"

    _contribution_plot(
        contributions=shap_values,
        values=values,
        title=f"SHAP attribution — predicted {predicted_class}",
        subtitle=f"{MODEL_DISPLAY_NAMES[model_id]}  ·  {what}",
        footer=(
            f"Additivity check (Paper Eq. 14):  base {base_value:.4f}  +  "
            f"sum of contributions {shap_values.sum():+.4f}  =  {total:.4f}"
            f"      red = {raises},  blue = lowers it"
        ),
        path=path,
    )


def save_lime_plot(
    coefficients: np.ndarray, values: np.ndarray, conditions: dict,
    predicted_class: str, model_id: str, probability: float, path: str,
) -> None:
    _contribution_plot(
        contributions=coefficients,
        values=values,
        title=f"LIME local surrogate — predicted {predicted_class}",
        subtitle=(
            f"{MODEL_DISPLAY_NAMES[model_id]}  ·  sparse linear fit around this "
            f"observation  ·  P({predicted_class} | X) = {probability:.4f}"
        ),
        footer=(
            "Weights are coefficients of a locally fitted surrogate (Paper Eq. 15), "
            "not additive contributions — they are not comparable in scale to SHAP."
            f"      red = supports {predicted_class},  blue = opposes it"
        ),
        path=path,
    )


# ===========================================================================
# Image housekeeping
# ===========================================================================

def prune_images() -> None:
    """Keep the generated-image directory bounded."""
    try:
        files = [
            os.path.join(SHAP_IMAGES_DIR, f)
            for f in os.listdir(SHAP_IMAGES_DIR)
            if f.endswith(".png") and not f.startswith("latest_")
        ]
        if len(files) <= IMAGE_RETENTION:
            return
        files.sort(key=os.path.getmtime)
        for f in files[: len(files) - IMAGE_RETENTION]:
            try:
                os.remove(f)
            except OSError:
                pass
    except OSError:
        pass


# ===========================================================================
# Application
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("=" * 72)
    print("Fog Node Prediction System Using Explainable AI -- backend")
    print("=" * 72)
    REGISTRY.load()
    if REGISTRY.ready:
        display_url = PUBLIC_BASE_URL or f"http://{'127.0.0.1' if HOST == '0.0.0.0' else HOST}:{PORT}"
        print(f"\n   Dashboard  : {display_url}/")
        print(f"   API        : {display_url}/api")
        print(f"   docs       : {display_url}/docs")
        print(f"   SHAP/LIME  : {display_url}/shap_images/\n")
    yield


app = FastAPI(
    title="Fog Node Prediction System Using Explainable AI",
    description=(
        "Classifies a fog node as Normal, Overloaded or Failure Risk from seven "
        "telemetry measurements, and explains each prediction with SHAP and LIME.\n\n"
        f"{OVERLOAD_PROBABILITY_DEFINITION}"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# 1. Allow Frontend Cross-Origin Requests
#    Set ALLOWED_ORIGINS (comma-separated) in production to restrict origins.
_origins = _allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Serve SHAP visualization images
app.mount("/shap_images", StaticFiles(directory=SHAP_IMAGES_DIR), name="shap_images")


@app.exception_handler(ValidationError)
async def _validation_handler(request: Request, exc: ValidationError):
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


# ---------------------------------------------------------------------------
# Informational endpoints
# ---------------------------------------------------------------------------

def _service_info() -> dict:
    return {
        "service": "Fog Node Prediction System Using Explainable AI",
        "version": "1.0.0",
        "ready": REGISTRY.ready,
        "endpoints": {
            "GET /dashboard": "web dashboard",
            "POST /predict": "classify one telemetry observation and explain it",
            "GET /meta": "feature ranges, classes and model identifiers",
            "GET /health": "liveness probe",
            "GET /shap_images/{file}": "generated SHAP and LIME images",
            "GET /docs": "interactive API documentation",
        },
        "classes": CLASS_NAMES,
        "models": MODEL_IDS,
    }


@app.get("/", tags=["meta"])
def root(request: Request):
    accept = request.headers.get("accept", "")
    if "text/html" in accept and os.path.exists(FRONTEND_INDEX):
        return FileResponse(FRONTEND_INDEX, media_type="text/html")
    return _service_info()


@app.get("/api", tags=["meta"])
def api_info() -> dict:
    return _service_info()


@app.get("/dashboard", tags=["ui"], include_in_schema=False)
def dashboard():
    if not os.path.exists(FRONTEND_INDEX):
        raise HTTPException(status_code=404, detail="Frontend dashboard not found.")
    return FileResponse(FRONTEND_INDEX, media_type="text/html")


@app.get("/health", tags=["meta"])
def health() -> dict:
    return {
        "status": "ok" if REGISTRY.ready else "models_not_loaded",
        "ready": REGISTRY.ready,
        "error": REGISTRY.error,
        "models_loaded": sorted(REGISTRY.models.keys()),
        "trained_at": REGISTRY.metadata.get("trained_at"),
    }


@app.get("/meta", tags=["meta"])
def meta() -> dict:
    return {
        "features": feature_metadata(),
        "feature_order": FEATURE_COLUMNS,
        "classes": [
            {
                "name": c,
                "status": CLASS_TO_STATUS[c],
                "severity": CLASS_TO_SEVERITY[c],
                "description": CLASS_DESCRIPTIONS[c],
            }
            for c in CLASS_NAMES
        ],
        "models": [
            {
                "id": mid,
                "name": MODEL_DISPLAY_NAMES[mid],
                "available": mid in REGISTRY.models,
                "uses_history": mid == "lstm",
            }
            for mid in MODEL_IDS
        ],
        "sequence_length": SEQUENCE_LENGTH,
        "probability_definition": OVERLOAD_PROBABILITY_DEFINITION,
        "legacy_schema_fields": LEGACY_COLUMNS,
        "trained_at": REGISTRY.metadata.get("trained_at"),
        "test_metrics": _headline_metrics(),
    }


def _headline_metrics() -> dict:
    """Held-out accuracy per model, shown in the dashboard footer."""
    out: dict[str, dict] = {}
    path = os.path.join(os.path.dirname(MODELS_DIR), "..", "results", "metrics.json")
    try:
        with open(os.path.normpath(path)) as fh:
            data = json.load(fh)
        for mid in MODEL_IDS:
            m = data["metrics"][mid]["common_subset"]
            out[mid] = {
                "accuracy": round(m["accuracy"], 4),
                "f1_macro": round(m["f1_macro"], 4),
                "n": m["n"],
            }
    except (OSError, KeyError, json.JSONDecodeError):
        pass
    return out


# ---------------------------------------------------------------------------
# Schema adaptation
# ---------------------------------------------------------------------------

_LEGACY_ONLY = {"cpu_utilization", "memory_usage", "queue_length",
                "request_rate", "response_latency"}


def _looks_legacy(payload: dict) -> bool:
    keys = set(payload)
    return bool(keys & _LEGACY_ONLY) and not (keys & set(FEATURE_COLUMNS))


def _adapt_legacy(req: LegacyRequest) -> tuple[dict[str, float], list[str]]:
    """Map the six-field legacy payload onto the canonical seven features."""
    canonical: dict[str, float] = {}
    for legacy_name, canonical_name in LEGACY_DIRECT_MAP.items():
        canonical[canonical_name] = clamp_to_schema(
            canonical_name, getattr(req, legacy_name)
        )

    adapter = REGISTRY.legacy_adapter
    row = np.array([[
        canonical["cpu_pct"], canonical["ram_pct"], canonical["latency_ms"],
        canonical["bandwidth_mbps"], canonical["active_tasks"], req.request_rate,
    ]], dtype=np.float32)

    imputed: list[str] = []
    for field in LEGACY_MISSING_FIELDS:
        estimator = adapter.get(field)
        if estimator is not None:
            canonical[field] = clamp_to_schema(field, float(estimator.predict(row)[0]))
        else:
            canonical[field] = adapter["medians"][field]
        imputed.append(field)

    return canonical, imputed


# ---------------------------------------------------------------------------
# LSTM window assembly
# ---------------------------------------------------------------------------

def _build_window(values: np.ndarray, history: list[list[float]] | None):
    """
    Assemble the k x n_features lookback window for the LSTM, and report where
    it came from. Thesis Sec. 5.13 asks exactly this: "how a single request is
    mapped to it".
    """
    k = SEQUENCE_LENGTH
    if not history:
        window = np.repeat(values[None, :], k, axis=0)
        return window, "repeated_snapshot", 0

    past = np.asarray(history, dtype=np.float32)[-(k - 1):]
    window = np.vstack([past, values[None, :]])
    used = len(past)
    if len(window) < k:
        # Not enough history yet: left-pad with the oldest observation.
        pad = np.repeat(window[0][None, :], k - len(window), axis=0)
        window = np.vstack([pad, window])
        return window, "partial_history_padded", used
    return window, "client_history", used


# ---------------------------------------------------------------------------
# Prediction endpoint
# ---------------------------------------------------------------------------

@app.post("/predict", tags=["prediction"])
def predict(request: Request, payload: dict = Body(..., examples=[{
    "model": "rf", "cpu_pct": 85.0, "ram_pct": 92.0, "temp_c": 78.0,
    "latency_ms": 64.0, "packet_loss_pct": 5.2, "active_tasks": 29,
    "bandwidth_mbps": 120.0,
}])) -> dict:
    """
    Classify one fog-node telemetry observation and explain the prediction.

    Accepts either the canonical seven-field payload or the backend README's
    six-field legacy payload (Thesis Table 4.3 item 1).
    """
    t_start = time.perf_counter()

    if not REGISTRY.ready:
        raise HTTPException(status_code=503, detail=REGISTRY.error or "Models not loaded.")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Request body must be a JSON object.")

    # --- validate and normalise the input -------------------------------
    legacy = _looks_legacy(payload)
    imputed: list[str] = []
    try:
        if legacy:
            legacy_req = LegacyRequest(**payload)
            canonical, imputed = _adapt_legacy(legacy_req)
            model_id = legacy_req.model
            history = None
        else:
            req = CanonicalRequest(**payload)
            canonical = {c: getattr(req, c) for c in FEATURE_COLUMNS}
            model_id = req.model
            history = req.history
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=json.loads(exc.json()))

    values = np.array([canonical[c] for c in FEATURE_COLUMNS], dtype=np.float32)

    # --- predict ---------------------------------------------------------
    sequence_source, history_used = "not_applicable", 0
    if model_id == "lstm":
        window, sequence_source, history_used = _build_window(values, history)
        REGISTRY._explain_window_scaled = REGISTRY.scaler.transform(window)
        with torch.no_grad():
            logits = REGISTRY.models["lstm"](
                torch.from_numpy(REGISTRY._explain_window_scaled[None, :, :].astype(np.float32))
            )
            probabilities = torch.softmax(logits, dim=1).numpy()[0]
    else:
        REGISTRY._explain_window_scaled = None
        probabilities = REGISTRY.models[model_id].predict_proba(values.reshape(1, -1))[0]

    class_index = int(np.argmax(probabilities))
    predicted_class = CLASS_NAMES[class_index]
    t_predict = time.perf_counter()

    # --- explain ---------------------------------------------------------
    base_url = _request_base_url(request)
    request_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
    shap_name = f"shap_{model_id}_{request_id}.png"
    lime_name = f"lime_{model_id}_{request_id}.png"

    shap_url: str | None = None
    lime_url: str | None = None
    lime_html_url: str | None = None
    shap_contributions: dict[str, float] = {}
    lime_contributions: dict[str, float] = {}
    explanation_error: str | None = None
    base_value = 0.0

    explained_value = float(probabilities[class_index])
    explained_quantity = "probability"

    try:
        shap_values, base_value, explained_value, explained_quantity = compute_shap(
            values, model_id, class_index, float(probabilities[class_index])
        )
        shap_path = os.path.join(SHAP_IMAGES_DIR, shap_name)
        save_shap_plot(
            shap_values, base_value, values, predicted_class, model_id,
            explained_value, explained_quantity, shap_path,
        )
        # The frontend README documents this fixed URL, so keep it working.
        save_shap_plot(
            shap_values, base_value, values, predicted_class, model_id,
            explained_value, explained_quantity,
            os.path.join(SHAP_IMAGES_DIR, "latest_shap.png"),
        )
        shap_url = f"{base_url}/shap_images/{shap_name}"
        shap_contributions = {
            FEATURE_COLUMNS[i]: round(float(shap_values[i]), 6) for i in range(N_FEATURES)
        }
    except Exception as exc:                     # explanation must not 500 a prediction
        explanation_error = f"SHAP failed: {exc}"
        print(f"!! {explanation_error}")

    t_shap = time.perf_counter()

    try:
        coefficients, lime_exp, conditions = compute_lime(values, model_id, class_index)
        lime_path = os.path.join(SHAP_IMAGES_DIR, lime_name)
        save_lime_plot(
            coefficients, values, conditions, predicted_class, model_id,
            float(probabilities[class_index]), lime_path,
        )
        save_lime_plot(
            coefficients, values, conditions, predicted_class, model_id,
            float(probabilities[class_index]),
            os.path.join(SHAP_IMAGES_DIR, "latest_lime.png"),
        )
        html_name = f"lime_{model_id}_{request_id}.html"
        with open(os.path.join(SHAP_IMAGES_DIR, html_name), "w", encoding="utf-8") as fh:
            fh.write(lime_exp.as_html())
        lime_url = f"{base_url}/shap_images/{lime_name}"
        lime_html_url = f"{base_url}/shap_images/{html_name}"
        lime_contributions = {
            FEATURE_COLUMNS[i]: round(float(coefficients[i]), 6) for i in range(N_FEATURES)
        }
    except Exception as exc:
        msg = f"LIME failed: {exc}"
        explanation_error = f"{explanation_error}; {msg}" if explanation_error else msg
        print(f"!! {msg}")

    t_end = time.perf_counter()
    prune_images()

    # --- rank the drivers, for the dashboard text ------------------------
    ranked = sorted(shap_contributions.items(), key=lambda kv: -abs(kv[1]))
    top_positive = [k for k, v in ranked if v > 0][:3]
    top_negative = [k for k, v in ranked if v < 0][:3]

    overload_probability = float(probabilities[CLASS_NAMES.index("Overloaded")]) * 100.0
    adverse_probability = float(
        probabilities[CLASS_NAMES.index("Overloaded")]
        + probabilities[CLASS_NAMES.index("Failure Risk")]
    ) * 100.0

    response = {
        # ---- documented frontend contract (Thesis Table 6.6) ------------
        "status": CLASS_TO_STATUS[predicted_class],
        "overload_probability": round(overload_probability, 2),
        "shap_image_url": shap_url,

        # ---- resolved ambiguities and added detail ----------------------
        "predicted_class": predicted_class,
        "class_description": CLASS_DESCRIPTIONS[predicted_class],
        "severity": CLASS_TO_SEVERITY[predicted_class],
        "confidence": round(float(probabilities[class_index]) * 100.0, 2),
        "adverse_probability": round(adverse_probability, 2),
        "class_probabilities": {
            CLASS_NAMES[i]: round(float(probabilities[i]) * 100.0, 2)
            for i in range(len(CLASS_NAMES))
        },
        "probability_definition": OVERLOAD_PROBABILITY_DEFINITION,

        # ---- explanations ----------------------------------------------
        "lime_image_url": lime_url,
        "lime_html_url": lime_html_url,
        "shap_contributions": shap_contributions,
        "shap_base_value": round(float(base_value), 6),
        # Paper Sec. VII-B: the explained quantity must be stated explicitly.
        # It is the predicted-class probability for Random Forest and the LSTM,
        # and the raw margin (log-odds) for the multiclass XGBoost booster.
        "shap_explained_quantity": explained_quantity,
        "shap_explained_value": round(float(explained_value), 6),
        "shap_additivity_residual": round(
            abs(float(base_value) + sum(shap_contributions.values()) - float(explained_value)), 9
        ) if shap_contributions else None,
        "lime_contributions": lime_contributions,
        "top_positive_features": top_positive,
        "top_negative_features": top_negative,
        "explanation_error": explanation_error,

        # ---- provenance -------------------------------------------------
        "model": model_id,
        "model_name": MODEL_DISPLAY_NAMES[model_id],
        "model_trained_at": REGISTRY.metadata.get("trained_at"),
        "request_id": request_id,
        "inputs_used": {k: (int(v) if FEATURE_BY_NAME[k].integer else round(float(v), 3))
                        for k, v in canonical.items()},
        "legacy_schema": legacy,
        "imputed_fields": imputed,
        "sequence_source": sequence_source,
        "sequence_length": SEQUENCE_LENGTH if model_id == "lstm" else None,
        "history_observations_used": history_used,
        "timing_ms": {
            "prediction": round((t_predict - t_start) * 1000, 2),
            "shap": round((t_shap - t_predict) * 1000, 2),
            "lime": round((t_end - t_shap) * 1000, 2),
            "total": round((t_end - t_start) * 1000, 2),
        },

        # ---- backward-compatible aliases for the backend README example -
        "prediction": predicted_class,
        "explanation": {
            k: ("High contribution" if abs(v) >= 0.10 else
                "Moderate contribution" if abs(v) >= 0.03 else "Low contribution")
            for k, v in shap_contributions.items()
        },
    }
    return response


# ---------------------------------------------------------------------------

def main() -> None:
    uvicorn.run(
        app,
        host=HOST,
        port=PORT,
        log_level="info",
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


if __name__ == "__main__":
    main()
