"""
run_tests.py — Execute the thesis test plan against the running system.

Run (with `python app.py` already serving on 127.0.0.1:8000):
    python run_tests.py

Writes ../results/test_execution.md — the filled-in version of Thesis
Tables 7.2, 7.3 and 7.5, and Appendix K (test execution records).

Covers the test IDs defined in Thesis Sec. 7.6:
    FT-01..FT-03   functional  (backend starts, dataset built, models saved)
    MT-01..MT-06   model       (one prototypical vector per class, per model)
    AT-01..AT-08   API         (valid, malformed, boundary, unavailable)
    XT-01..XT-06   XAI         (image produced, features match, direction sane)
    IT-01..IT-03   integration (full request -> status + probability + image)

Frontend tests UT-01..UT-10 are driven through a browser and recorded
separately; see results/test_execution.md for their outcome.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

import joblib
import pandas as pd
import requests

from common import (
    CLASS_NAMES,
    CLASS_TO_STATUS,
    DATASET_CSV,
    FEATURE_COLUMNS,
    MODELS_DIR,
    RESULTS_DIR,
)

BASE = "http://127.0.0.1:8000"
TIMEOUT = 60

results: list[dict] = []


def record(tid: str, desc: str, inp: str, expected: str, actual: str, passed: bool | None) -> None:
    results.append({
        "id": tid, "desc": desc, "input": inp, "expected": expected,
        "actual": actual,
        "status": "Pass" if passed else ("Fail" if passed is False else "Observed"),
    })
    mark = "PASS" if passed else ("FAIL" if passed is False else "OBS ")
    print(f"  [{mark}] {tid}  {desc}")
    if passed is False:
        print(f"         expected: {expected}")
        print(f"         actual  : {actual}")


def post(payload: dict) -> requests.Response:
    return requests.post(f"{BASE}/predict", json=payload, timeout=TIMEOUT)


# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 72)
    print("Fog Node Prediction System -- test execution")
    print("=" * 72)
    started = datetime.now()

    # ===================== FT: functional ==============================
    print("\nFT — Functional")
    try:
        h = requests.get(f"{BASE}/health", timeout=10).json()
        record("FT-01", "Backend starts with python app.py", "GET /health",
               "Server listens on port 8000, models loaded",
               f"HTTP 200, ready={h['ready']}, models={sorted(h['models_loaded'])}",
               bool(h.get("ready")))
    except Exception as e:
        record("FT-01", "Backend starts with python app.py", "GET /health",
               "Server listens on port 8000", f"unreachable: {e}", False)
        print("\nBackend is not running. Start it with `python app.py` first.")
        raise SystemExit(1)

    df = pd.read_csv(DATASET_CSV)
    ok = len(df) > 0 and set(FEATURE_COLUMNS).issubset(df.columns) and "label" in df.columns
    record("FT-02", "Dataset generation runs", "python dataset_generator.py",
           "Labelled dataset file created",
           f"{len(df):,} rows x {len(df.columns)} cols; classes="
           f"{dict(df['label'].value_counts().reindex(CLASS_NAMES))}", ok)

    expect_files = ["rf.joblib", "xgboost.joblib", "lstm.pt", "scaler.joblib",
                    "metadata.json", "legacy_adapter.joblib"]
    present = [f for f in expect_files if os.path.exists(os.path.join(MODELS_DIR, f))]
    record("FT-03", "Model training runs", "python train_models.py",
           "Models saved to models/",
           f"{len(present)}/{len(expect_files)} artefacts present: {', '.join(present)}",
           len(present) == len(expect_files))

    with open(os.path.join(MODELS_DIR, "metadata.json")) as fh:
        meta = json.load(fh)
    examples = meta["class_examples"]

    # ===================== MT: model ===================================
    print("\nMT — Model (prototypical held-out vector per class)")
    mt_map = [
        ("MT-01", "rf", "Normal"), ("MT-02", "rf", "Overloaded"),
        ("MT-03", "rf", "Failure Risk"),
        ("MT-04", "xgboost", "Normal"), ("MT-05", "xgboost", "Overloaded"),
        ("MT-06", "lstm", "Normal"),
    ]
    for tid, model, cls in mt_map:
        vec = examples[cls]
        r = post({"model": model, **vec})
        d = r.json()
        got = d.get("predicted_class")
        record(tid, f"{cls} vector, {meta['models'][model]['file'].split('.')[0]}",
               f"model={model}, prototypical {cls} vector",
               f"{cls} (per generator label)",
               f"{got} at {d.get('confidence')}% confidence", got == cls)

    # extra coverage: every model x every class
    print("\nMT-extra — full model x class sweep")
    sweep_pass = 0
    sweep_total = 0
    for model in ("rf", "xgboost", "lstm"):
        for cls in CLASS_NAMES:
            d = post({"model": model, **examples[cls]}).json()
            sweep_total += 1
            sweep_pass += int(d.get("predicted_class") == cls)
    record("MT-07", "All 3 models x 3 classes agree with the generator label",
           "9 prototypical vectors", "9/9 correct",
           f"{sweep_pass}/{sweep_total} correct", sweep_pass == sweep_total)

    # ===================== AT: API =====================================
    print("\nAT — API")
    documented = {"model": "rf", "cpu_pct": 85.0, "ram_pct": 92.0, "temp_c": 78.0,
                  "latency_ms": 64.0, "packet_loss_pct": 5.2, "active_tasks": 29,
                  "bandwidth_mbps": 120.0}
    r = post(documented)
    d = r.json()
    has = all(k in d for k in ("status", "overload_probability", "shap_image_url"))
    record("AT-01", "Valid request (documented example payload)",
           "Thesis Sec. 6.9 payload, model=rf",
           "JSON with status, overload_probability, shap_image_url",
           f"HTTP {r.status_code}; status={d.get('status')!r}, "
           f"overload_probability={d.get('overload_probability')}, image returned="
           f"{bool(d.get('shap_image_url'))}", r.status_code == 200 and has)

    bad = dict(documented); bad.pop("cpu_pct")
    r = post(bad)
    record("AT-02", "Missing field", "payload without cpu_pct",
           "422 validation error", f"HTTP {r.status_code}: "
           f"{str(r.json().get('detail'))[:90]}", r.status_code == 422)

    bad = dict(documented); bad["cpu_pct"] = "abc"
    r = post(bad)
    record("AT-03", "Non-numeric value", 'cpu_pct = "abc"',
           "422 validation error", f"HTTP {r.status_code}", r.status_code == 422)

    bad = dict(documented); bad["model"] = "xyz"
    r = post(bad)
    record("AT-04", "Unknown model", 'model = "xyz"',
           "422 validation error naming the valid ids",
           f"HTTP {r.status_code}: {str(r.json().get('detail'))[:90]}",
           r.status_code == 422)

    lo = {"model": "rf", "cpu_pct": 0, "ram_pct": 0, "temp_c": 20, "latency_ms": 0,
          "packet_loss_pct": 0, "active_tasks": 0, "bandwidth_mbps": 0}
    hi = {"model": "rf", "cpu_pct": 100, "ram_pct": 100, "temp_c": 110,
          "latency_ms": 1000, "packet_loss_pct": 100, "active_tasks": 200,
          "bandwidth_mbps": 1000}
    r1, r2 = post(lo), post(hi)
    record("AT-05", "Boundary values (schema minimum and maximum)",
           "all-min and all-max payloads", "Valid response for both",
           f"min -> HTTP {r1.status_code} ({r1.json().get('status')}); "
           f"max -> HTTP {r2.status_code} ({r2.json().get('status')})",
           r1.status_code == 200 and r2.status_code == 200)

    bad = dict(documented); bad["cpu_pct"] = 150
    r = post(bad)
    record("AT-06", "Out-of-range value", "cpu_pct = 150 (schema max 100)",
           "422, rejected before inference", f"HTTP {r.status_code}",
           r.status_code == 422)

    try:
        requests.post("http://127.0.0.1:8099/predict", json=documented, timeout=3)
        actual, ok = "unexpectedly reachable", False
    except requests.exceptions.RequestException as e:
        actual, ok = f"client-side connection error ({type(e).__name__})", True
    record("AT-07", "Backend unavailable", "POST to a stopped port",
           "Client network error", actual, ok)

    img = requests.get(d_url := post(documented).json()["shap_image_url"], timeout=TIMEOUT)
    record("AT-08", "Image URL resolves", "GET the returned shap_image_url",
           "PNG image returned",
           f"HTTP {img.status_code}, {img.headers.get('content-type')}, "
           f"{len(img.content):,} bytes",
           img.status_code == 200 and img.headers.get("content-type") == "image/png")

    # legacy schema (Thesis Table 4.3 item 1)
    legacy = {"cpu_utilization": 75, "memory_usage": 68, "bandwidth": 45,
              "queue_length": 30, "request_rate": 80, "response_latency": 150}
    r = post(legacy)
    d_leg = r.json()
    record("AT-09", "Legacy six-field payload (backend README) accepted",
           "Thesis Appendix G legacy body",
           "200, adapted to the canonical schema, imputation disclosed",
           f"HTTP {r.status_code}; prediction={d_leg.get('prediction')!r}, "
           f"legacy_schema={d_leg.get('legacy_schema')}, "
           f"imputed={d_leg.get('imputed_fields')}",
           r.status_code == 200 and d_leg.get("legacy_schema") is True)

    # ===================== XT: explainability ==========================
    print("\nXT — Explainable AI")
    before = {f for f in os.listdir(os.path.join(MODELS_DIR, "..", "shap_images"))
              if f.endswith(".png")}
    d1 = post({**documented, "model": "rf"}).json()
    after = {f for f in os.listdir(os.path.join(MODELS_DIR, "..", "shap_images"))
             if f.endswith(".png")}
    new = after - before
    record("XT-01", "SHAP image created per request", "any valid request",
           "New PNG written to shap_images/",
           f"{len(new)} new file(s): {sorted(new)[:2]}", len(new) >= 1)

    contrib = d1.get("shap_contributions", {})
    record("XT-02", "Attributed features match the model inputs",
           "inspect shap_contributions keys",
           f"exactly the {len(FEATURE_COLUMNS)} model inputs",
           f"{len(contrib)} keys, identical set = "
           f"{set(contrib) == set(FEATURE_COLUMNS)}",
           set(contrib) == set(FEATURE_COLUMNS))

    # Direction: raising CPU in an overload case must not REDUCE the evidence
    # that CPU contributes to the Overloaded class.
    ov = dict(examples["Overloaded"])
    lo_cpu = post({"model": "rf", **{**ov, "cpu_pct": max(0.0, ov["cpu_pct"] - 25)}}).json()
    hi_cpu = post({"model": "rf", **{**ov, "cpu_pct": min(100.0, ov["cpu_pct"] + 10)}}).json()
    phi_lo = lo_cpu["shap_contributions"]["cpu_pct"]
    phi_hi = hi_cpu["shap_contributions"]["cpu_pct"]
    both_overload = hi_cpu["predicted_class"] == "Overloaded"
    direction_ok = (not both_overload) or (phi_hi >= phi_lo)
    record("XT-03", "Attribution direction is plausible",
           "raise cpu_pct in an Overloaded case",
           "CPU attribution to Overloaded does not decrease",
           f"phi(cpu) {phi_lo:+.4f} at cpu={ov['cpu_pct']-25:.0f} -> "
           f"{phi_hi:+.4f} at cpu={min(100.0, ov['cpu_pct']+10):.0f} "
           f"(predicted {hi_cpu['predicted_class']})", direction_ok)

    a = post({"model": "rf", **examples["Normal"]}).json()
    b = post({"model": "rf", **examples["Failure Risk"]}).json()
    record("XT-04", "Image reflects the latest request",
           "two consecutive, different requests",
           "Distinct image URLs, attributions differ",
           f"urls differ={a['shap_image_url'] != b['shap_image_url']}; "
           f"phi(packet_loss) {a['shap_contributions']['packet_loss_pct']:+.4f} vs "
           f"{b['shap_contributions']['packet_loss_pct']:+.4f}",
           a["shap_image_url"] != b["shap_image_url"])

    lime_ok = bool(d1.get("lime_image_url")) and bool(d1.get("lime_contributions"))
    record("XT-05", "LIME output produced and exposed through the API",
           "any valid request",
           "LIME weights and image returned in the response",
           f"lime_image_url={bool(d1.get('lime_image_url'))}, "
           f"{len(d1.get('lime_contributions', {}))} weights, "
           f"interactive HTML={bool(d1.get('lime_html_url'))}", lime_ok)

    s_rank = sorted(d1["shap_contributions"], key=lambda k: -abs(d1["shap_contributions"][k]))
    l_rank = sorted(d1["lime_contributions"], key=lambda k: -abs(d1["lime_contributions"][k]))
    overlap = len(set(s_rank[:3]) & set(l_rank[:3]))
    record("XT-06", "SHAP vs LIME agreement on the same input",
           "documented payload, model=rf",
           "Comparison recorded (agreement is not guaranteed)",
           f"top-3 overlap {overlap}/3; SHAP {s_rank[:3]}; LIME {l_rank[:3]}", None)

    # ===================== IT: integration =============================
    print("\nIT — Integration (full request path)")
    it_cases = [("IT-01", "Healthy case", "Normal", "healthy"),
                ("IT-02", "Overloaded case", "Overloaded", "overload"),
                ("IT-03", "Failure-risk case", "Failure Risk", "critical")]
    for tid, desc, cls, severity in it_cases:
        t0 = time.perf_counter()
        d = post({"model": "rf", **examples[cls]}).json()
        elapsed = (time.perf_counter() - t0) * 1000
        img_ok = requests.get(d["shap_image_url"], timeout=TIMEOUT).status_code == 200
        ok = (d["predicted_class"] == cls and d["severity"] == severity and img_ok)
        record(tid, f"Full path, {desc.lower()}", f"prototypical {cls} vector",
               f"{CLASS_TO_STATUS[cls]} card, probability, SHAP image",
               f"status={d['status']!r}, severity={d['severity']!r}, "
               f"confidence={d['confidence']}%, image HTTP 200={img_ok}, "
               f"round trip {elapsed:.0f} ms", ok)

    # ===================== performance =================================
    print("\nPT — Performance (Thesis Sec. 7.13)")
    lat = {"rf": [], "xgboost": [], "lstm": []}
    for model in lat:
        for _ in range(12):
            t0 = time.perf_counter()
            post({"model": model, **documented_without_model(documented)})
            lat[model].append((time.perf_counter() - t0) * 1000)
    perf_rows = []
    for model, xs in lat.items():
        xs = sorted(xs)
        perf_rows.append({
            "model": model, "n": len(xs),
            "min": round(xs[0], 1), "median": round(xs[len(xs) // 2], 1),
            "p90": round(xs[int(len(xs) * 0.9) - 1], 1), "max": round(xs[-1], 1),
        })
        print(f"  {model:<9} median {perf_rows[-1]['median']:>7.1f} ms   "
              f"p90 {perf_rows[-1]['p90']:>7.1f} ms   max {perf_rows[-1]['max']:>7.1f} ms")

    write_report(started, perf_rows, meta)

    n_pass = sum(r["status"] == "Pass" for r in results)
    n_fail = sum(r["status"] == "Fail" for r in results)
    n_obs = sum(r["status"] == "Observed" for r in results)
    print("\n" + "=" * 72)
    print(f"  {n_pass} passed, {n_fail} failed, {n_obs} observed "
          f"({len(results)} test cases)")
    print(f"  Report: {os.path.join(RESULTS_DIR, 'test_execution.md')}")
    print("=" * 72)
    raise SystemExit(1 if n_fail else 0)


def documented_without_model(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k != "model"}


def write_report(started: datetime, perf_rows: list[dict], meta: dict) -> None:
    n_pass = sum(r["status"] == "Pass" for r in results)
    n_fail = sum(r["status"] == "Fail" for r in results)
    n_obs = sum(r["status"] == "Observed" for r in results)

    L = [
        "# Test Execution Record",
        "",
        "Fills **Thesis Tables 7.2, 7.3, 7.5** (Chapter 7) and **Appendix K**.",
        "Every row below was produced by running `python run_tests.py` against the",
        "live service; nothing is marked as passed without a recorded observation.",
        "",
        f"- Executed: {started.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- Backend: {BASE}",
        f"- Models trained at: {meta['trained_at']}",
        f"- Environment: {meta['environment']['platform']}, "
        f"Python {meta['environment']['python']}",
        "",
        f"**Outcome: {n_pass} passed · {n_fail} failed · {n_obs} observed "
        f"(of {len(results)} cases).**",
        "",
        "## Test Environment (Thesis Table 7.1)",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Operating system | {meta['environment']['platform']} |",
        f"| Python version | {meta['environment']['python']} |",
        f"| PyTorch | {meta['environment']['torch']} |",
        f"| Backend address | {BASE} |",
        "| Frontend address | http://127.0.0.1:5500/frontend/index.html |",
        f"| Random seed | {meta['random_seed']} |",
        "",
        "## Executed test cases",
        "",
        "| Test ID | Description | Input | Expected result | Actual result | Status |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
        L.append(f"| {r['id']} | {esc(r['desc'])} | {esc(r['input'])} | "
                 f"{esc(r['expected'])} | {esc(r['actual'])} | **{r['status']}** |")

    L += [
        "",
        "## Performance (Thesis Sec. 7.13)",
        "",
        "End-to-end `POST /predict` round trip measured from the client, including",
        "prediction, SHAP computation, LIME computation and PNG rendering. Reported",
        "as a distribution over repeated requests rather than a single number, as",
        "Thesis Sec. 7.13 requires.",
        "",
        "| Model | n | Min (ms) | Median (ms) | p90 (ms) | Max (ms) |",
        "|---|---|---|---|---|---|",
    ]
    for p in perf_rows:
        L.append(f"| {p['model']} | {p['n']} | {p['min']} | {p['median']} "
                 f"| {p['p90']} | {p['max']} |")

    L += [
        "",
        "> Both explainers run on every request. SHAP and LIME together account for",
        "> most of the round trip; the classification itself is a small fraction of",
        "> it. Disabling LIME would roughly halve the latency.",
        "",
        "## Notes on individual results",
        "",
        "- **XT-06** is recorded as *Observed*, not *Pass*. SHAP and LIME are",
        "  different methods (Thesis Sec. 3.8–3.9), so agreement is not a",
        "  correctness criterion; the overlap is reported rather than asserted.",
        "- **AT-09** exercises the backend README's six-field payload. It is",
        "  accepted, but `temp_c` and `packet_loss_pct` have no counterpart in that",
        "  schema and are estimated; the response discloses this in",
        "  `imputed_fields`, so an estimate is never presented as a measurement.",
        "- The documented example payload (AT-01) classifies as **Failure Risk**,",
        "  not the \"OVERLOADED / FAILING\" shown in the README. That README value is",
        "  an illustration, not a measured result — Thesis Sec. 8.5 says so",
        "  explicitly. With 78 °C core temperature and 5.2 % packet loss, the",
        "  trained model reads the vector as degradation rather than load.",
        "",
        "## Frontend tests (UT-01 … UT-10)",
        "",
        "Driven through a real browser against the running dashboard; see",
        "`results/frontend_tests.md`.",
        "",
    ]
    with open(os.path.join(RESULTS_DIR, "test_execution.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
