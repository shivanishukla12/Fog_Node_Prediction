"""
dataset_generator.py — Synthetic fog-node telemetry generator.

Run:
    python dataset_generator.py

Writes:
    data/fog_node_telemetry.csv   one row per telemetry observation
    data/dataset_meta.json        generation parameters and class counts

-------------------------------------------------------------------------------
Design rationale (answers thesis Sec. 4.5, 4.10 and Appendix B)
-------------------------------------------------------------------------------
Thesis Sec. 4.10 raises a specific objection to naive synthetic data:

    "if labels are assigned by a deterministic rule over the same features that
     are later given to the classifier, then the classifier is learning to
     reproduce that rule, and high measured accuracy would say more about the
     rule's learnability than about real fog-node behaviour."

This generator is built to avoid that circularity. Each simulated fog node runs
as a small discrete-time dynamical system with three HIDDEN state variables:

    latent_load     in [0, 1]   offered workload intensity
    latent_thermal  in [0, 1]   accumulated thermal stress
    latent_health   in [0, 1]   remaining headroom before failure (1 = healthy)

The seven telemetry features are *noisy observations* of that hidden state, and
the class label is assigned from the HIDDEN state alone. The classifier
therefore never sees the quantity the label was computed from -- it has to infer
it through noise. Consequences:

  * Classes genuinely overlap in observation space, so accuracy is bounded well
    below 100% by irreducible observation noise (Bayes error).
  * The confusion matrix is informative: errors concentrate between the
    neighbouring classes Overloaded and Failure Risk, exactly as thesis
    Sec. 8.3 anticipates.
  * No single feature threshold recovers the label, so SHAP attributions
    distribute across features instead of collapsing onto one.

Physical couplings modelled (so the features are not independent noise):
  * Queueing: latency follows an M/M/1-style 1/(1-rho) blow-up as utilisation
    approaches saturation.
  * Bandwidth: *available* bandwidth falls as the uplink saturates.
  * Thermal inertia: temperature lags load through a first-order filter, so a
    node can be hot while momentarily idle (and vice versa).
  * Faults: independent fault episodes raise packet loss and latency without
    raising CPU load, which is what separates Failure Risk from Overloaded.
  * Memory leaks: a subset of nodes accumulate RAM independently of load.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from common import (
    AUX_COLUMNS,
    CLASS_NAMES,
    DATASET_CSV,
    DATASET_META_JSON,
    FEATURE_COLUMNS,
    LATENT_COLUMNS,
    RANDOM_SEED,
    SAMPLING_INTERVAL_S,
)

# ---------------------------------------------------------------------------
# Generation parameters (thesis Sec. 7.2 / Appendix Q: these are the values to
# report as the dataset configuration)
# ---------------------------------------------------------------------------

N_NODES = 600                 # independent simulated fog nodes
STEPS_PER_NODE = 60           # telemetry samples per node
BURN_IN = 10                  # discarded leading samples per node (transient)

# Hidden-state dynamics
LOAD_PERSISTENCE = 0.82       # AR(1) coefficient of latent_load
LOAD_NOISE_SD = 0.085
THERMAL_PERSISTENCE = 0.88    # first-order thermal lag

# Health degradation is drawn from a two-component mixture: most nodes are
# sound and lose headroom very slowly, while a minority are physically
# degrading (failing fan, ageing NIC, worn storage). This makes latent_health
# bimodal rather than clustered at the decision threshold, which is what gives
# Failure Risk an identity of its own instead of being a noisy band between
# Normal and Overloaded.
P_DEGRADING_NODE = 0.30       # fraction of nodes on a degradation trajectory
HEALTH_DECAY_SOUND = (0.0002, 0.0010)
HEALTH_DECAY_DEGRADING = (0.0055, 0.0150)

# Workload bursts
BURST_PROB = 0.045            # per-step probability a burst starts
BURST_LEN = (3, 12)           # burst duration range, in samples
BURST_SIZE = (0.18, 0.55)     # additive load during a burst

# Fault episodes (network / hardware degradation, independent of load)
FAULT_PROB = 0.016
FAULT_LEN = (2, 9)
FAULT_SEVERITY = (0.25, 1.0)

# Label thresholds on the HIDDEN state
TAU_OVERLOAD = 0.68           # latent_load above this -> load-related stress
TAU_RISK = 0.62               # risk score above this -> Failure Risk
LABEL_BOUNDARY_SOFTNESS = 0.028   # width of the probabilistic boundary band


# ---------------------------------------------------------------------------
# Per-node heterogeneity (thesis Sec. 1.2: "fog environments consist of nodes
# with varying processing power, memory, and network capacity")
# ---------------------------------------------------------------------------

def _sample_node_profile(rng: np.random.Generator) -> dict:
    """Draw the fixed hardware/placement characteristics of one fog node."""
    degrading = bool(rng.random() < P_DEGRADING_NODE)
    decay_range = HEALTH_DECAY_DEGRADING if degrading else HEALTH_DECAY_SOUND
    return {
        # Physical condition trajectory
        "degrading": degrading,
        "health_decay": float(rng.uniform(*decay_range)),
        # Capacity
        "task_capacity": rng.integers(40, 160),         # max concurrent tasks
        "bw_capacity": rng.uniform(150.0, 900.0),       # uplink, Mbps
        "base_latency": rng.uniform(4.0, 22.0),         # unloaded RTT, ms
        # Thermal placement
        "ambient_c": rng.uniform(24.0, 41.0),           # cabinet temperature
        "thermal_gain": rng.uniform(34.0, 58.0),        # deg C per unit stress
        "cooling_quality": rng.uniform(0.70, 1.25),     # <1 = poor cooling
        # Memory behaviour
        "ram_floor": rng.uniform(14.0, 36.0),           # idle RAM, %
        "ram_gain": rng.uniform(38.0, 62.0),            # RAM per unit load, %
        "leak_rate": rng.choice([0.0, 0.0, 0.0, 0.055, 0.14]),  # %/step leak
        # Operating point
        "mean_load": rng.beta(2.2, 2.6),                # long-run mean load
        # Observation noise (sensor quality varies by node)
        "noise_scale": rng.uniform(0.75, 1.5),
    }


# ---------------------------------------------------------------------------
# Hidden state -> observed telemetry
# ---------------------------------------------------------------------------

def _observe(
    load: float,
    thermal: float,
    health: float,
    fault: float,
    ram_leak: float,
    profile: dict,
    rng: np.random.Generator,
) -> dict:
    """Produce one noisy telemetry observation from the hidden state."""
    ns = profile["noise_scale"]

    # --- CPU: near-linear in load, saturating, with measurement jitter ------
    cpu = 100.0 * (0.06 + 0.92 * load ** 0.92)
    cpu += rng.normal(0.0, 4.2 * ns)
    cpu = float(np.clip(cpu, 0.0, 100.0))

    # --- RAM: load-driven plus an independent leak component ---------------
    ram = profile["ram_floor"] + profile["ram_gain"] * load + ram_leak
    ram += rng.normal(0.0, 4.0 * ns)
    ram = float(np.clip(ram, 0.0, 100.0))

    # --- Temperature: thermal state with lag, scaled by cooling quality ----
    # Lost health headroom degrades cooling (a failing fan, clogged intake), so
    # a degrading node runs measurably hotter at the same workload. This is the
    # main channel through which latent_health becomes observable.
    effective_cooling = profile["cooling_quality"] * (0.52 + 0.48 * health)
    temp = profile["ambient_c"] + profile["thermal_gain"] * thermal / effective_cooling
    temp += 11.0 * fault                               # thermal event during a fault
    temp += rng.normal(0.0, 1.9 * ns)
    temp = float(np.clip(temp, 20.0, 110.0))

    # --- Latency: M/M/1-style queueing blow-up as utilisation -> 1 ---------
    # rho is capped below 1 so the expression stays finite.
    rho = min(0.985, 0.97 * load)
    queue_factor = 1.0 / (1.0 - rho)
    latency = profile["base_latency"] * (0.55 + 0.45 * queue_factor)
    latency *= 1.0 + 2.1 * fault                      # faults add delay
    latency *= 1.0 + 3.2 * (1.0 - health) ** 1.5      # retries on a worn link
    latency *= rng.lognormal(0.0, 0.17 * ns)          # multiplicative jitter
    latency = float(np.clip(latency, 0.0, 1000.0))

    # --- Packet loss: congestion tail + fault episodes ---------------------
    congestion = max(0.0, load - 0.72) / 0.28         # 0 until load ~0.72
    loss = (
        9.0 * congestion ** 2                         # queue overflow
        + 14.0 * fault                                # active fault episode
        + 24.0 * (1.0 - health) ** 1.7                # ageing NIC / worn link
    )
    loss *= rng.lognormal(0.0, 0.38 * ns)
    loss += max(0.0, rng.normal(0.08, 0.12))          # small baseline loss
    loss = float(np.clip(loss, 0.0, 100.0))

    # --- Active tasks: Poisson arrivals scaled by capacity and load --------
    lam = max(0.2, profile["task_capacity"] * load * 0.92)
    tasks = int(np.clip(rng.poisson(lam), 0, 200))

    # --- Available bandwidth: falls as the uplink saturates ----------------
    used_fraction = np.clip(0.93 * load + 0.22 * fault, 0.0, 0.995)
    bandwidth = profile["bw_capacity"] * (1.0 - used_fraction)
    bandwidth *= rng.lognormal(0.0, 0.11 * ns)
    bandwidth = float(np.clip(bandwidth, 0.0, 1000.0))

    # --- Auxiliary (not model inputs; recorded for the legacy adapter) -----
    queue_length = int(np.clip(rng.poisson(max(0.2, 46.0 * load ** 2.3)), 0, 500))
    request_rate = float(
        np.clip(profile["task_capacity"] * 2.1 * load * rng.lognormal(0, 0.14),
                0.0, 2000.0)
    )

    return {
        "cpu_pct": round(cpu, 2),
        "ram_pct": round(ram, 2),
        "temp_c": round(temp, 2),
        "latency_ms": round(latency, 2),
        "packet_loss_pct": round(loss, 3),
        "active_tasks": tasks,
        "bandwidth_mbps": round(bandwidth, 2),
        "queue_length": queue_length,
        "request_rate": round(request_rate, 2),
    }


# ---------------------------------------------------------------------------
# Hidden state -> label
# ---------------------------------------------------------------------------

def _risk_score(thermal: float, health: float, fault: float) -> float:
    """
    Composite failure-risk score built from the hidden state only.

    Failure Risk is driven by thermal stress, lost health headroom and active
    fault episodes -- NOT by workload. This is what makes Failure Risk
    separable from Overloaded rather than a mere extension of it.
    """
    return float(
        np.clip(0.52 * thermal + 0.62 * (1.0 - health) + 0.55 * fault, 0.0, 1.5)
    )


def _assign_label(
    load: float, thermal: float, health: float, fault: float,
    rng: np.random.Generator,
) -> str:
    """
    Assign a class from the hidden state, with a soft (probabilistic) boundary.

    The softness term means observations near a threshold are assigned
    stochastically, so the Bayes-optimal classifier cannot reach 100% even with
    perfect knowledge of the hidden state. This is deliberate: it reflects that
    'Overloaded' and 'Failure Risk' are operational judgements, not physical
    facts with a crisp cutoff.
    """
    s = LABEL_BOUNDARY_SOFTNESS
    risk = _risk_score(thermal, health, fault)

    # Failure Risk takes precedence: a node about to fail is reported as such
    # even when it is also busy.
    p_risk = 1.0 / (1.0 + np.exp(-(risk - TAU_RISK) / s))
    if rng.random() < p_risk:
        return "Failure Risk"

    p_over = 1.0 / (1.0 + np.exp(-(load - TAU_OVERLOAD) / s))
    if rng.random() < p_over:
        return "Overloaded"

    return "Normal"


# ---------------------------------------------------------------------------
# One node's run
# ---------------------------------------------------------------------------

def _simulate_node(node_id: int, rng: np.random.Generator) -> list[dict]:
    profile = _sample_node_profile(rng)

    load = float(profile["mean_load"])
    thermal = float(np.clip(load * 0.55 + rng.normal(0, 0.05), 0.0, 1.0))
    health = float(rng.uniform(0.88, 1.0))
    ram_leak = 0.0

    burst_left, burst_amp = 0, 0.0
    fault_left, fault_amp = 0, 0.0

    rows: list[dict] = []
    total_steps = STEPS_PER_NODE + BURN_IN

    for step in range(total_steps):
        # --- workload bursts ----------------------------------------------
        if burst_left == 0 and rng.random() < BURST_PROB:
            burst_left = int(rng.integers(*BURST_LEN))
            burst_amp = float(rng.uniform(*BURST_SIZE))
        burst = burst_amp if burst_left > 0 else 0.0
        burst_left = max(0, burst_left - 1)

        # --- fault episodes -----------------------------------------------
        if fault_left == 0 and rng.random() < FAULT_PROB:
            fault_left = int(rng.integers(*FAULT_LEN))
            fault_amp = float(rng.uniform(*FAULT_SEVERITY))
        fault = fault_amp if fault_left > 0 else 0.0
        fault_left = max(0, fault_left - 1)

        # --- hidden-state update ------------------------------------------
        load = (
            LOAD_PERSISTENCE * load
            + (1.0 - LOAD_PERSISTENCE) * profile["mean_load"]
            + rng.normal(0.0, LOAD_NOISE_SD)
            + burst * (1.0 - LOAD_PERSISTENCE) * 3.0
        )
        load = float(np.clip(load, 0.0, 1.0))

        # Thermal stress lags load; poor cooling raises the steady state.
        thermal_target = 0.17 + 0.78 * load
        thermal = (
            THERMAL_PERSISTENCE * thermal
            + (1.0 - THERMAL_PERSISTENCE) * thermal_target
            + rng.normal(0.0, 0.016)
        )
        thermal = float(np.clip(thermal, 0.0, 1.0))

        # Health erodes faster when hot or faulting, and never recovers fully.
        health -= profile["health_decay"] * (1.0 + 2.4 * thermal ** 2 + 3.1 * fault)
        health += rng.normal(0.0, 0.0012)
        health = float(np.clip(health, 0.0, 1.0))

        # Memory leak accumulates and is occasionally reclaimed by a restart.
        ram_leak += profile["leak_rate"] * (1.0 + load)
        if ram_leak > 45.0 or rng.random() < 0.012:
            ram_leak = 0.0
        ram_leak = float(np.clip(ram_leak, 0.0, 45.0))

        if step < BURN_IN:
            continue   # discard transient

        obs = _observe(load, thermal, health, fault, ram_leak, profile, rng)
        label = _assign_label(load, thermal, health, fault, rng)

        rows.append(
            {
                "node_id": node_id,
                "t": step - BURN_IN,
                "timestamp_s": (step - BURN_IN) * SAMPLING_INTERVAL_S,
                **obs,
                "latent_load": round(load, 4),
                "latent_thermal": round(thermal, 4),
                "latent_health": round(health, 4),
                "fault_active": round(fault, 4),
                "label": label,
            }
        )

    return rows


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate(
    n_nodes: int = N_NODES,
    steps: int = STEPS_PER_NODE,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    global STEPS_PER_NODE
    STEPS_PER_NODE = steps

    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for node_id in range(n_nodes):
        rows.extend(_simulate_node(node_id, rng))

    columns = (
        ["node_id", "t", "timestamp_s"]
        + FEATURE_COLUMNS
        + AUX_COLUMNS
        + LATENT_COLUMNS
        + ["label"]
    )
    return pd.DataFrame(rows)[columns]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the synthetic fog-node telemetry dataset."
    )
    parser.add_argument("--nodes", type=int, default=N_NODES)
    parser.add_argument("--steps", type=int, default=STEPS_PER_NODE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    print("=" * 72)
    print("Fog Node Prediction System -- dataset generation")
    print("=" * 72)
    print(f"  simulated nodes      : {args.nodes}")
    print(f"  samples per node     : {args.steps} (after {BURN_IN} burn-in)")
    print(f"  sampling interval    : {SAMPLING_INTERVAL_S} s")
    print(f"  random seed          : {args.seed}")
    print()

    t0 = time.perf_counter()
    df = generate(n_nodes=args.nodes, steps=args.steps, seed=args.seed)
    elapsed = time.perf_counter() - t0

    df.to_csv(DATASET_CSV, index=False)

    counts = df["label"].value_counts().reindex(CLASS_NAMES).fillna(0).astype(int)
    total = int(len(df))

    print(f"Generated {total:,} observations from {df['node_id'].nunique()} nodes "
          f"in {elapsed:.2f} s")
    print()
    print("Class distribution")
    print("-" * 46)
    for name in CLASS_NAMES:
        n = int(counts[name])
        print(f"  {name:<14s} {n:>7,d}   {100.0 * n / total:5.2f} %")
    print("-" * 46)
    print(f"  {'Total':<14s} {total:>7,d}   100.00 %")
    print()

    print("Per-feature summary (min / mean / max)")
    print("-" * 72)
    for col in FEATURE_COLUMNS:
        s = df[col]
        print(f"  {col:<18s} {s.min():>9.2f}   {s.mean():>9.2f}   {s.max():>9.2f}")
    print()

    meta = {
        "generator": "dataset_generator.py",
        "random_seed": args.seed,
        "n_nodes": int(df["node_id"].nunique()),
        "samples_per_node": args.steps,
        "burn_in_discarded": BURN_IN,
        "sampling_interval_s": SAMPLING_INTERVAL_S,
        "n_records": total,
        "feature_columns": FEATURE_COLUMNS,
        "auxiliary_columns": AUX_COLUMNS,
        "latent_columns": LATENT_COLUMNS,
        "class_names": CLASS_NAMES,
        "class_counts": {k: int(v) for k, v in counts.items()},
        "class_proportions": {
            k: round(float(v) / total, 5) for k, v in counts.items()
        },
        "labelling": {
            "source": "hidden state only (latent_load, latent_thermal, "
                      "latent_health, fault_active)",
            "tau_overload": TAU_OVERLOAD,
            "tau_risk": TAU_RISK,
            "boundary_softness": LABEL_BOUNDARY_SOFTNESS,
            "note": "Labels are not a deterministic function of the seven "
                    "observed features, so classes overlap in observation "
                    "space (thesis Sec. 4.10).",
        },
        "dynamics": {
            "load_persistence": LOAD_PERSISTENCE,
            "load_noise_sd": LOAD_NOISE_SD,
            "thermal_persistence": THERMAL_PERSISTENCE,
            "p_degrading_node": P_DEGRADING_NODE,
            "health_decay_sound": HEALTH_DECAY_SOUND,
            "health_decay_degrading": HEALTH_DECAY_DEGRADING,
            "burst_prob": BURST_PROB,
            "fault_prob": FAULT_PROB,
        },
        "feature_summary": {
            col: {
                "min": round(float(df[col].min()), 3),
                "mean": round(float(df[col].mean()), 3),
                "max": round(float(df[col].max()), 3),
                "std": round(float(df[col].std()), 3),
            }
            for col in FEATURE_COLUMNS
        },
        "generation_time_s": round(elapsed, 3),
    }
    with open(DATASET_META_JSON, "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"Dataset written to : {DATASET_CSV}")
    print(f"Metadata written to: {DATASET_META_JSON}")
    print()
    print("Next step: python train_models.py")


if __name__ == "__main__":
    main()
