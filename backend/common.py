"""
common.py — Shared schema, constants and helpers for the Fog Node Prediction System.

This module is the single source of truth for the items the thesis records as
unresolved, so that dataset_generator.py, train_models.py and app.py cannot
drift apart:

  * Thesis Sec. 4.2 / Table S.1 — the exact ordered list of feature columns,
    with units and valid ranges.
  * Thesis Sec. 4.3 / Table 4.3 item 7 — the mapping from the three class
    labels to the `status` string returned by the API.
  * Thesis Sec. 5.8 / Table 4.3 item 5 — the model identifiers accepted in the
    `model` field of a request.
  * Thesis Sec. 4.2 / Table 4.3 item 1 — the correspondence between the
    frontend (canonical) and backend README (legacy) input schemas.
  * Paper Sec. X-B, Eqs. (16)-(17) — which quantity `overload_probability`
    reports.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BACKEND_DIR)

DATA_DIR = os.path.join(BACKEND_DIR, "data")
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
SHAP_IMAGES_DIR = os.path.join(BACKEND_DIR, "shap_images")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")

DATASET_CSV = os.path.join(DATA_DIR, "fog_node_telemetry.csv")
DATASET_META_JSON = os.path.join(DATA_DIR, "dataset_meta.json")

for _d in (DATA_DIR, MODELS_DIR, SHAP_IMAGES_DIR, RESULTS_DIR):
    os.makedirs(_d, exist_ok=True)


# ---------------------------------------------------------------------------
# Reproducibility (Thesis Sec. 4.4, 7.2 — "the random seed if one was fixed")
# ---------------------------------------------------------------------------

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Feature schema (Thesis Sec. 4.2, Table S.1; Paper Sec. V-B, Table III)
#
# The frontend payload is the canonical contract, as both the paper (Sec. III)
# and the thesis (Sec. 4.2) rule. FEATURE_COLUMNS is the exact ordered list
# consumed by dataset_generator.py, train_models.py and app.py.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    name: str           # API field name / CSV column name
    label: str          # dashboard control label
    unit: str
    minimum: float      # inclusive lower bound accepted by the API
    maximum: float      # inclusive upper bound accepted by the API
    step: float         # dashboard slider step
    default: float      # dashboard initial value (documented example payload)
    integer: bool       # True -> transmitted and validated as an integer
    description: str    # slider tooltip text


FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="cpu_pct", label="CPU Utilization", unit="%",
        minimum=0.0, maximum=100.0, step=0.5, default=85.0, integer=False,
        description="Percentage of processor capacity currently in use on the fog node.",
    ),
    FeatureSpec(
        name="ram_pct", label="RAM Usage", unit="%",
        minimum=0.0, maximum=100.0, step=0.5, default=92.0, integer=False,
        description="Percentage of main memory currently allocated on the fog node.",
    ),
    FeatureSpec(
        name="temp_c", label="Core Temperature", unit="°C",
        minimum=20.0, maximum=110.0, step=0.5, default=78.0, integer=False,
        description="Core temperature of the node. Sustained high values indicate thermal stress.",
    ),
    FeatureSpec(
        name="latency_ms", label="Network Latency", unit="ms",
        minimum=0.0, maximum=1000.0, step=1.0, default=64.0, integer=False,
        description="Round-trip response latency served by the node. Rises sharply as queues build.",
    ),
    FeatureSpec(
        name="packet_loss_pct", label="Packet Loss", unit="%",
        minimum=0.0, maximum=100.0, step=0.1, default=5.2, integer=False,
        description="Percentage of packets dropped on the node's network path.",
    ),
    FeatureSpec(
        name="active_tasks", label="Active Microservices", unit="count",
        minimum=0, maximum=200, step=1, default=29, integer=True,
        description="Number of microservice instances or tasks the node is currently executing.",
    ),
    FeatureSpec(
        name="bandwidth_mbps", label="Available Bandwidth", unit="Mbps",
        minimum=0.0, maximum=1000.0, step=1.0, default=120.0, integer=False,
        description="Network bandwidth still available to the node. Falls as the uplink saturates.",
    ),
)

FEATURE_COLUMNS: list[str] = [f.name for f in FEATURES]
N_FEATURES: int = len(FEATURE_COLUMNS)
FEATURE_BY_NAME: dict[str, FeatureSpec] = {f.name: f for f in FEATURES}

# Auxiliary columns recorded by the generator for traceability and for the
# legacy-schema adapter. They are NOT model inputs.
AUX_COLUMNS: list[str] = ["queue_length", "request_rate"]
LATENT_COLUMNS: list[str] = ["latent_load", "latent_thermal", "latent_health", "fault_active"]


# ---------------------------------------------------------------------------
# Output schema (Thesis Sec. 4.3, Table 4.2; Paper Sec. III, Table II)
# ---------------------------------------------------------------------------

CLASS_NAMES: list[str] = ["Normal", "Overloaded", "Failure Risk"]
CLASS_TO_INDEX: dict[str, int] = {c: i for i, c in enumerate(CLASS_NAMES)}
N_CLASSES: int = len(CLASS_NAMES)


class OrderedLabelEncoder:
    """
    Maps class names to integers in the order declared in CLASS_NAMES.

    sklearn's LabelEncoder sorts class names alphabetically, which would make
    index 0 = "Failure Risk" and index 2 = "Overloaded". Every other part of
    the system -- the API response, the confusion-matrix axes, the dashboard
    status cards -- indexes classes by CLASS_NAMES order. Pinning the encoding
    here guarantees that index i always means CLASS_NAMES[i], end to end.

    It lives in this module rather than in train_models.py so that the pickled
    artefact resolves to a stable import path (`common.OrderedLabelEncoder`)
    regardless of which script is running as __main__.
    """

    def __init__(self) -> None:
        self.classes_ = list(CLASS_NAMES)

    def transform(self, labels):
        return [CLASS_TO_INDEX[str(v)] for v in labels]

    def inverse_transform(self, indices):
        return [CLASS_NAMES[int(i)] for i in indices]

CLASS_DESCRIPTIONS: dict[str, str] = {
    "Normal": "The fog node is operating under normal conditions.",
    "Overloaded": "The fog node is experiencing high resource or request load.",
    "Failure Risk": "The fog node has conditions that may lead to failure.",
}

# Thesis Table 4.3 item 7 / Sec. 6.24 record the class -> `status` mapping as an
# open item: only "OVERLOADED / FAILING" was ever documented. It is resolved
# here, keeping that one documented string for the Overloaded class.
CLASS_TO_STATUS: dict[str, str] = {
    "Normal": "NORMAL / HEALTHY",
    "Overloaded": "OVERLOADED / FAILING",
    "Failure Risk": "FAILURE RISK / CRITICAL",
}

# Dashboard rendering: thesis Sec. 6.16 records only red (overload) and green
# (healthy) and asks how Failure Risk is rendered. Resolved here.
CLASS_TO_SEVERITY: dict[str, str] = {
    "Normal": "healthy",
    "Overloaded": "overload",
    "Failure Risk": "critical",
}


# ---------------------------------------------------------------------------
# Model identifiers (Thesis Sec. 5.8 — "identifiers for XGBoost and LSTM are
# not stated in the documentation, and are recorded as an open item")
# ---------------------------------------------------------------------------

MODEL_IDS: list[str] = ["rf", "xgboost", "lstm"]

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "rf": "Random Forest",
    "xgboost": "XGBoost",
    "lstm": "LSTM",
}

# Tolerated aliases, so that neither README's wording breaks a request.
MODEL_ALIASES: dict[str, str] = {
    "rf": "rf",
    "random_forest": "rf",
    "randomforest": "rf",
    "random forest": "rf",
    "forest": "rf",
    "xgboost": "xgboost",
    "xgb": "xgboost",
    "gradient_boosting": "xgboost",
    "lstm": "lstm",
    "keras_lstm": "lstm",
    "rnn": "lstm",
}


def resolve_model_id(raw: str) -> str:
    """Map a requested model identifier onto a canonical id, or raise."""
    key = str(raw).strip().lower().replace("-", "_")
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    raise ValueError(
        f"Unknown model identifier {raw!r}. Expected one of: {', '.join(MODEL_IDS)}."
    )


# ---------------------------------------------------------------------------
# LSTM sequence configuration
# (Thesis Sec. 5.13 / Paper Eq. (3) — the lookback length k was unspecified)
# ---------------------------------------------------------------------------

SEQUENCE_LENGTH: int = 10        # k in Paper Eq. (3): S = (X_{t-k+1}, ..., X_t)
SAMPLING_INTERVAL_S: int = 5     # nominal seconds between telemetry samples


# ---------------------------------------------------------------------------
# Legacy input schema (Thesis Sec. 4.2, Table 4.1; Table 4.3 item 1)
#
# The backend README documents a different six-field request body. The API
# accepts it and maps it onto the canonical schema. Only four fields have a
# direct counterpart; `queue_length` is read as a backlog count and mapped onto
# `active_tasks`; `request_rate` has no canonical counterpart and is kept as an
# auxiliary signal used by the imputer. `temp_c` and `packet_loss_pct` are not
# present in the legacy schema at all and are estimated, with the estimate
# reported back to the caller in `imputed_fields`.
# ---------------------------------------------------------------------------

LEGACY_COLUMNS: list[str] = [
    "cpu_utilization",
    "memory_usage",
    "bandwidth",
    "queue_length",
    "request_rate",
    "response_latency",
]

# legacy field -> canonical field (direct correspondences only)
LEGACY_DIRECT_MAP: dict[str, str] = {
    "cpu_utilization": "cpu_pct",
    "memory_usage": "ram_pct",
    "response_latency": "latency_ms",
    "bandwidth": "bandwidth_mbps",
    "queue_length": "active_tasks",
}

# Canonical fields with no legacy counterpart; estimated by the legacy adapter.
LEGACY_MISSING_FIELDS: list[str] = ["temp_c", "packet_loss_pct"]


# ---------------------------------------------------------------------------
# Probability reporting (Paper Sec. X-B, Eqs. (16)-(17))
#
# The paper flags as ambiguous whether `overload_probability` is the Overloaded
# class probability alone (Eq. 16) or the combined adverse probability
# (Eq. 17). Resolved here: `overload_probability` is Eq. (16); the combined
# quantity is reported separately as `adverse_probability` (Eq. 17).
# ---------------------------------------------------------------------------

OVERLOAD_PROBABILITY_DEFINITION = (
    "overload_probability = P(Y = Overloaded | X) x 100 (Paper Eq. 16). "
    "adverse_probability = [P(Y = Overloaded | X) + P(Y = Failure Risk | X)] x 100 "
    "(Paper Eq. 17)."
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def clamp_to_schema(name: str, value: float) -> float:
    """Clamp a value into the documented valid range for that feature."""
    spec = FEATURE_BY_NAME[name]
    out = clamp(float(value), spec.minimum, spec.maximum)
    return float(int(round(out))) if spec.integer else out


def feature_metadata() -> list[dict]:
    """Slider metadata served to the dashboard by GET /meta."""
    return [
        {
            "name": f.name,
            "label": f.label,
            "unit": f.unit,
            "min": f.minimum,
            "max": f.maximum,
            "step": f.step,
            "default": f.default,
            "integer": f.integer,
            "description": f.description,
        }
        for f in FEATURES
    ]
