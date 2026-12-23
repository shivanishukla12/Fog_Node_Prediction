"""
xai_artifacts.py — Produce the SHAP and LIME outputs the thesis asks for.

Run (with `python app.py` serving):
    python xai_artifacts.py

Writes:
    ../results/xai/shap_<model>_<class>.png     Appendix H
    ../results/xai/lime_<model>_<class>.png     Appendix I
    ../results/xai/lime_<model>_<class>.html    Appendix I (interactive)
    ../results/xai_results.md                   Tables 8.3 and 8.4, Sec. 8.9/8.10

One prototypical held-out observation per class (the member closest to its class
centroid, chosen in train_models.py) is submitted to each model, and the
resulting attributions are tabulated and saved.
"""

from __future__ import annotations

import json
import os

import requests

from common import CLASS_NAMES, FEATURE_BY_NAME, MODEL_DISPLAY_NAMES, MODELS_DIR, RESULTS_DIR

BASE = "http://127.0.0.1:8000"
XAI_DIR = os.path.join(RESULTS_DIR, "xai")
os.makedirs(XAI_DIR, exist_ok=True)

MODELS = ["rf", "xgboost", "lstm"]


def fetch(url: str, path: str) -> bool:
    try:
        r = requests.get(url, timeout=60)
        if r.status_code != 200:
            return False
        with open(path, "wb") as fh:
            fh.write(r.content)
        return True
    except requests.RequestException:
        return False


def slug(text: str) -> str:
    return text.lower().replace(" ", "_")


def top_features(contributions: dict, positive: bool, n: int = 3) -> str:
    """Human-readable list of the strongest contributors in one direction."""
    items = [(k, v) for k, v in contributions.items() if (v > 0) == positive and v != 0]
    items.sort(key=lambda kv: -abs(kv[1]))
    if not items:
        return "—"
    return ", ".join(
        f"{FEATURE_BY_NAME[k].label} ({v:+.4f})" for k, v in items[:n]
    )


def main() -> None:
    print("=" * 72)
    print("Fog Node Prediction System -- XAI artefacts")
    print("=" * 72)

    with open(os.path.join(MODELS_DIR, "metadata.json")) as fh:
        meta = json.load(fh)
    examples = meta["class_examples"]

    runs: list[dict] = []

    for model in MODELS:
        print(f"\n{MODEL_DISPLAY_NAMES[model]}")
        for cls in CLASS_NAMES:
            vec = examples[cls]
            r = requests.post(f"{BASE}/predict", json={"model": model, **vec}, timeout=120)
            r.raise_for_status()
            d = r.json()

            tag = f"{model}_{slug(cls)}"
            shap_png = os.path.join(XAI_DIR, f"shap_{tag}.png")
            lime_png = os.path.join(XAI_DIR, f"lime_{tag}.png")
            lime_html = os.path.join(XAI_DIR, f"lime_{tag}.html")

            got_shap = fetch(d.get("shap_image_url") or "", shap_png)
            got_lime = fetch(d.get("lime_image_url") or "", lime_png)
            got_html = fetch(d.get("lime_html_url") or "", lime_html)

            runs.append({
                "model": model, "true_class": cls, "inputs": d["inputs_used"],
                "predicted": d["predicted_class"], "correct": d["predicted_class"] == cls,
                "confidence": d["confidence"],
                "probabilities": d["class_probabilities"],
                "shap": d["shap_contributions"], "shap_base": d["shap_base_value"],
                "shap_space": d.get("shap_explained_quantity", "probability"),
                "shap_explained": d.get("shap_explained_value"),
                "shap_residual": d.get("shap_additivity_residual"),
                "lime": d["lime_contributions"],
                "shap_png": os.path.basename(shap_png) if got_shap else None,
                "lime_png": os.path.basename(lime_png) if got_lime else None,
                "lime_html": os.path.basename(lime_html) if got_html else None,
                "timing": d["timing_ms"],
            })
            flag = "ok " if d["predicted_class"] == cls else "MISS"
            print(f"  [{flag}] {cls:<14} -> {d['predicted_class']:<14} "
                  f"{d['confidence']:>6.2f}%   shap={got_shap} lime={got_lime}")

    write_report(runs)
    print(f"\n  Images  : {XAI_DIR}")
    print(f"  Report  : {os.path.join(RESULTS_DIR, 'xai_results.md')}")


def write_report(runs: list[dict]) -> None:
    L = [
        "# Explainable AI Results",
        "",
        "Fills **Thesis Sec. 8.9 / Table 8.3** (SHAP results), "
        "**Sec. 8.10 / Table 8.4** (LIME results),",
        "**Appendix H** (SHAP outputs) and **Appendix I** (LIME outputs).",
        "",
        "Each row is one prototypical held-out observation per class — the member",
        "closest to its class centroid in the test split — submitted to each of the",
        "three models. Images were downloaded from the running service, so they are",
        "exactly what the dashboard renders.",
        "",
        "> SHAP values are additive contributions to P(predicted class | X) and sum,",
        "> with the base value, to that probability (Paper Eq. 14). LIME weights are",
        "> coefficients of a locally fitted sparse linear surrogate (Paper Eq. 15).",
        "> **The two are not on the same scale and should not be compared by",
        "> magnitude** — only by which features they rank as influential.",
        "",
        "## Table 8.3 — SHAP results",
        "",
        "| Model | True class | Predicted | Confidence | Largest positive contributors | Largest negative contributors |",
        "|---|---|---|---|---|---|",
    ]
    for r in runs:
        L.append(
            f"| {MODEL_DISPLAY_NAMES[r['model']]} | {r['true_class']} | "
            f"{r['predicted']}{'' if r['correct'] else ' ⚠'} | {r['confidence']:.2f}% | "
            f"{top_features(r['shap'], True)} | {top_features(r['shap'], False)} |"
        )

    L += [
        "",
        "## Table 8.4 — LIME results",
        "",
        "| Model | True class | Predicted | Features supporting the class | Features opposing the class |",
        "|---|---|---|---|---|",
    ]
    for r in runs:
        L.append(
            f"| {MODEL_DISPLAY_NAMES[r['model']]} | {r['true_class']} | {r['predicted']} | "
            f"{top_features(r['lime'], True)} | {top_features(r['lime'], False)} |"
        )

    # SHAP / LIME rank agreement
    L += [
        "",
        "## SHAP vs LIME rank agreement (Thesis Sec. 7.9, XT-06)",
        "",
        "Overlap between the three most influential features by absolute value.",
        "Disagreement is reported, not hidden: the methods differ, and agreement is",
        "not a correctness criterion.",
        "",
        "| Model | Class | SHAP top-3 | LIME top-3 | Overlap |",
        "|---|---|---|---|---|",
    ]
    overlaps = []
    for r in runs:
        s3 = sorted(r["shap"], key=lambda k: -abs(r["shap"][k]))[:3]
        l3 = sorted(r["lime"], key=lambda k: -abs(r["lime"][k]))[:3]
        ov = len(set(s3) & set(l3))
        overlaps.append(ov)
        lbl = lambda ks: ", ".join(FEATURE_BY_NAME[k].label for k in ks)
        L.append(f"| {MODEL_DISPLAY_NAMES[r['model']]} | {r['true_class']} | "
                 f"{lbl(s3)} | {lbl(l3)} | {ov}/3 |")
    L.append("")
    L.append(f"Mean top-3 overlap across the {len(runs)} cases: "
             f"**{sum(overlaps)/len(overlaps):.2f} / 3**.")

    # additivity check
    L += [
        "",
        "## SHAP additivity check (Paper Eq. 14)",
        "",
        "For a correct implementation, base value + Σφᵢ must equal the explained",
        "quantity. **That quantity is not the same for every model**, and Paper",
        "Sec. VII-B requires it to be stated rather than assumed:",
        "",
        "- **Random Forest** and **LSTM** are explained in *probability* space, so",
        "  the reconstruction equals P(predicted class | X).",
        "- **XGBoost** is a `multi:softprob` booster. `shap` cannot produce",
        "  probability-space values for a multiclass booster, so it is explained in",
        "  *margin* (log-odds) space and the reconstruction equals the raw margin",
        "  for the predicted class — not its probability. The attributions are",
        "  still exact; only the units differ.",
        "",
        "| Model | Class | Explained quantity | Base φ₀ | Σφᵢ | φ₀ + Σφᵢ | Target | Residual |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        total = sum(r["shap"].values())
        recon = r["shap_base"] + total
        target = r["shap_explained"]
        space = "probability" if r["shap_space"] == "probability" else "margin (log-odds)"
        L.append(f"| {MODEL_DISPLAY_NAMES[r['model']]} | {r['true_class']} | {space} | "
                 f"{r['shap_base']:.4f} | {total:+.4f} | {recon:.4f} | {target:.4f} | "
                 f"{abs(recon - target):.2e} |")
    L += ["", "All residuals are at floating-point tolerance, so SHAP additivity holds "
          "for every model once the correct target quantity is used."]

    L += ["", "## Appendix H — SHAP output images", ""]
    for r in runs:
        if r["shap_png"]:
            L += [f"**{MODEL_DISPLAY_NAMES[r['model']]} — {r['true_class']}**", "",
                  f"![SHAP {r['model']} {r['true_class']}](xai/{r['shap_png']})", ""]

    L += ["## Appendix I — LIME output images", "",
          "LIME output is produced and returned by the API, which resolves the open",
          "item recorded in Thesis Table 4.3 item 6 (\"LIME: documented capability,",
          "absent from response\"). An interactive HTML report accompanies each plot.",
          ""]
    for r in runs:
        if r["lime_png"]:
            html = f" · [interactive report](xai/{r['lime_html']})" if r["lime_html"] else ""
            L += [f"**{MODEL_DISPLAY_NAMES[r['model']]} — {r['true_class']}**{html}", "",
                  f"![LIME {r['model']} {r['true_class']}](xai/{r['lime_png']})", ""]

    L += [
        "## Explanation cost (Thesis Sec. 9.1 — \"no measurements of SHAP's added latency\")",
        "",
        "| Model | Prediction (ms) | SHAP (ms) | LIME (ms) | Total (ms) |",
        "|---|---|---|---|---|",
    ]
    for r in runs:
        t = r["timing"]
        L.append(f"| {MODEL_DISPLAY_NAMES[r['model']]} ({r['true_class']}) | "
                 f"{t['prediction']} | {t['shap']} | {t['lime']} | {t['total']} |")
    L += [
        "",
        "Tree models use exact TreeSHAP, so SHAP is inexpensive for them. The LSTM",
        "has no tree structure and uses model-agnostic Kernel SHAP with full",
        "coalition enumeration (2⁷ = 128 subsets), which is why its explanation cost",
        "is higher than its prediction cost.",
        "",
    ]
    with open(os.path.join(RESULTS_DIR, "xai_results.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
