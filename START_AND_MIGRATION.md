# Start &amp; Device Migration Guide

**Fog Node Prediction System Using Explainable AI**

How to run this project from scratch, and how to move it to another computer
without breaking anything. Written for someone who did not set the project up.

---

## Contents

1. [What the project is](#1-what-the-project-is)
2. [Prerequisites](#2-prerequisites)
3. [First run on a new machine](#3-first-run-on-a-new-machine)
4. [Everyday start-up (already installed)](#4-everyday-start-up-already-installed)
5. [Verifying the install](#5-verifying-the-install)
6. [Migrating to another device](#6-migrating-to-another-device)
7. [Platform notes: macOS, Windows, Linux](#7-platform-notes)
8. [Troubleshooting](#8-troubleshooting)
9. [Command reference](#9-command-reference)

---

## 1. What the project is

A fog-node condition classifier with explanations. Seven telemetry readings go
in, one of three conditions comes out — **Normal**, **Overloaded**, or
**Failure Risk** — together with SHAP and LIME attributions showing which
readings drove the result.

Three pieces run in sequence:

```
dataset_generator.py  →  data/fog_node_telemetry.csv
        │                 (synthetic fog-node telemetry, 36,000 rows)
        ▼
train_models.py       →  models/  (Random Forest, XGBoost, LSTM + scaler)
        │
        ▼
app.py                →  REST API on http://127.0.0.1:8000
        │
        ▼
frontend/index.html   →  dashboard in a browser (no build step)
```

The first two are **one-off offline steps**. Only `app.py` runs continuously.

> **No database is used anywhere.** The dataset is a CSV file and the models are
> files on disk. There is nothing to install, configure, or connect to.

---

## 2. Prerequisites

| Requirement | Why | Notes |
|---|---|---|
| **Python 3.10 – 3.12** | Backend runtime | 3.11 is what this was built and tested on. Python 3.9 is **too old** — `xgboost` 2.1 and modern `shap` need 3.10+. |
| ~2 GB free disk | PyTorch and its dependencies are large | The venv itself is ~1.5 GB |
| A modern web browser | Dashboard | Chrome, Edge, Firefox or Safari |
| Internet access **on first run** | `pip install`, and the Tailwind/Lucide CDNs the dashboard uses | After install, only the dashboard still wants the CDNs |

Check your Python version:

```bash
python3 --version        # macOS / Linux
python  --version        # Windows
```

If it reports 3.9 or lower, install a newer Python from
[python.org](https://www.python.org/downloads/) before continuing.

---

## 3. First run on a new machine

### Step 1 — Create the virtual environment

From the **project root** (the folder containing `backend/` and `frontend/`):

```bash
# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1

# Windows (cmd.exe)
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

Your prompt should now start with `(.venv)`.

### Step 2 — Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

This takes a few minutes — PyTorch is a large download.

### Step 3 — macOS Apple Silicon only: the OpenMP fix

> Skip this on Windows and Linux. Skip it on Intel Macs that already have
> Homebrew's `libomp`.

`xgboost` needs `libomp.dylib`, which macOS does not ship. If you have
Homebrew:

```bash
brew install libomp
```

**If you do not have Homebrew**, PyTorch already bundles a copy — borrow it:

```bash
cd .venv/lib/python3.11/site-packages
cp torch/lib/libomp.dylib xgboost/lib/libomp.dylib
install_name_tool -add_rpath @loader_path xgboost/lib/libxgboost.dylib
codesign --force --sign - xgboost/lib/libxgboost.dylib
cd ../../../..
```

Verify:

```bash
python -c "import xgboost; print('xgboost OK', xgboost.__version__)"
```

If this prints a version, you are done. If it raises
`Library not loaded: @rpath/libomp.dylib`, see
[Troubleshooting](#8-troubleshooting).

### Step 4 — Generate the dataset

```bash
cd backend
python dataset_generator.py
```

Expect ~36,000 rows across 600 simulated nodes, written to
`backend/data/fog_node_telemetry.csv`. Takes about a second.

### Step 5 — Train the models

```bash
python train_models.py
```

Trains Random Forest, XGBoost and the LSTM, writes them to `backend/models/`,
and writes evaluation tables to `results/`. Takes roughly 30 seconds.

### Step 6 — Start the backend

```bash
python app.py
```

Leave this terminal running. You should see:

```
   models loaded      : rf, xgboost, lstm
   API        : http://127.0.0.1:8000
```

### Step 7 — Open the dashboard

Either open `frontend/index.html` directly in your browser, **or** serve it
(recommended — it matches the documented address):

```bash
# in a SECOND terminal, from the project root
python -m http.server 5500
```

Then visit **<http://127.0.0.1:5500/frontend/index.html>**.

The header should show a green **backend online** pill. Click a scenario preset
and press **Run Prediction & Explain**.

---

## 4. Everyday start-up (already installed)

Once installed, you only need two commands. The dataset and models persist on
disk — **you do not retrain on every start.**

```bash
# Terminal 1 — backend
cd <project root>
source .venv/bin/activate          # Windows: .venv\Scripts\activate
cd backend
python app.py

# Terminal 2 — frontend
cd <project root>
python -m http.server 5500
```

Open <http://127.0.0.1:5500/frontend/index.html>.

Stop either with `Ctrl+C`.

---

## 5. Verifying the install

Run the automated test suite with the backend running:

```bash
cd backend
python run_tests.py
```

A healthy install reports **27 passed, 0 failed, 1 observed**, and writes
`results/test_execution.md`.

A quick manual check:

```bash
curl http://127.0.0.1:8000/health
```

```json
{"status":"ok","ready":true,"models_loaded":["lstm","rf","xgboost"]}
```

And a prediction:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"model":"rf","cpu_pct":95,"ram_pct":88,"temp_c":62,"latency_ms":210,"packet_loss_pct":1.0,"active_tasks":120,"bandwidth_mbps":25}'
```

---

## 6. Migrating to another device

### What to copy, what to rebuild

| Item | Copy it? | Why |
|---|---|---|
| `backend/*.py` | **Yes** | The source code |
| `backend/requirements.txt` | **Yes** | Pins the dependency versions |
| `frontend/index.html` | **Yes** | The dashboard |
| `*.md`, `*.pdf` | **Yes** | Documentation and the thesis/paper |
| `results/` | Optional | Measured results; regenerate if you want fresh numbers |
| `backend/data/` | **No** — regenerate | A CSV rebuilt in ~1 s. Seeded, so it comes back **identical**. |
| `backend/models/` | **No** — retrain | Platform-specific pickles. Retrain in ~30 s. |
| `backend/shap_images/` | **No** | Per-request scratch output |
| `.venv/` | **Never** | Virtual environments hard-code absolute paths and native binaries. Always recreate. |

### The short version

```bash
# On the OLD machine — copy only what matters
cd <project root>
rm -rf .venv backend/shap_images/*.png backend/shap_images/*.html
rm -rf backend/models backend/data
# now zip / copy the folder
```

```bash
# On the NEW machine
# 1. recreate the environment  (Section 3, steps 1-3)
# 2. regenerate and retrain:
cd backend
python dataset_generator.py
python train_models.py
python app.py
```

That is the whole migration. Because `RANDOM_SEED = 42` is fixed in
`backend/common.py`, the regenerated dataset is **byte-for-byte identical** on
any machine, so your results stay reproducible.

### Will the accuracy numbers be identical?

The dataset will be. The model scores should match to within a small tolerance.
Exact equality is not guaranteed across platforms, because:

- `scikit-learn` and `xgboost` use multi-threaded floating-point reductions
  whose summation order varies with core count.
- PyTorch's LSTM kernels differ between CPU architectures (x86-64 vs arm64).

Expect agreement to roughly three decimal places. If you need the numbers in a
written report to match exactly, copy `results/` across rather than
regenerating it, and say which machine produced it — the environment is
recorded at the top of `results/training_report.md`.

### Migrating to a machine with no internet

`pip` needs the network. Pre-download the wheels on a connected machine:

```bash
# connected machine, SAME OS, SAME Python version, SAME CPU architecture
pip download -r backend/requirements.txt -d wheelhouse/
```

Copy `wheelhouse/` across, then on the offline machine:

```bash
pip install --no-index --find-links wheelhouse/ -r backend/requirements.txt
```

Note that the **dashboard** also fetches Tailwind CSS and Lucide icons from
CDNs. Fully offline, the page still works and predictions still run, but it
renders unstyled and without icons. This is the documented behaviour
(Thesis Sec. 6.19, test UT-10).

### Changing the port

If `8000` or `5500` is taken, edit `PORT` near the top of `backend/app.py`.
`PUBLIC_BASE_URL` is derived from it, so the image URLs follow automatically.
The dashboard's `API` constant (top of the `<script>` block in
`frontend/index.html`) must be changed to match.

---

## 7. Platform notes

### macOS (Apple Silicon)

- The `libomp` step in Section 3 is required unless you have Homebrew.
- Gatekeeper may block the re-signed `libxgboost.dylib`. The `codesign --force
  --sign -` command in step 3 ad-hoc signs it, which is enough.
- `python3` in `/usr/bin` is the system Python (often 3.9) — too old. Use a
  Python you installed yourself.

### Windows

- Use `py -3.11 -m venv .venv`, and activate with `.venv\Scripts\activate`.
- If PowerShell refuses to run the activation script:
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
- No `libomp` step is needed; the `xgboost` wheel bundles its own runtime.
- Paths in the original README use `D:\FogNodePrediction\backend`. Nothing
  depends on that location — run from wherever you unpacked the project.

### Linux

- Install the venv module if missing: `sudo apt install python3.11-venv`
- No `libomp` step needed; `libgomp` ships with gcc.

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `XGBoostError: Library not loaded: @rpath/libomp.dylib` | macOS has no OpenMP runtime | Section 3, step 3. As a fallback, `import torch` before `import xgboost` — torch loads a compatible `libomp` into the process. |
| `ModuleNotFoundError: No module named 'fastapi'` | The venv is not active | Re-run the activate command; check for `(.venv)` in your prompt |
| `Missing trained artefacts: ...` on start-up | Steps 4–5 not run | `python dataset_generator.py && python train_models.py` |
| `Address already in use` on port 8000 | Another process holds it | `lsof -ti:8000 \| xargs kill` (macOS/Linux) or `netstat -ano \| findstr :8000` then `taskkill /PID <pid> /F` (Windows) |
| Dashboard shows a red "backend unreachable" banner | `app.py` is not running, or is on a different port | Start it; confirm `curl http://127.0.0.1:8000/health` |
| Predictions do not update; console shows a CORS error | CORS middleware disabled | `CORSMiddleware` is configured in `app.py`; confirm it was not removed |
| SHAP image does not load | Backend started from the wrong directory | `app.py` resolves its paths absolutely, so this should not happen — but always run it from `backend/` |
| Icons and styling missing | No internet access to the CDNs | Expected offline. Predictions still work. |
| `ImportError: numpy.core.multiarray failed to import` | Mixed NumPy 1.x / 2.x binaries | `pip install --force-reinstall -r backend/requirements.txt` |
| Training is very slow | Low core count | Expected; roughly 30 s on 4 cores. Reduce `--nodes` when generating to shrink the dataset. |

### Starting completely over

```bash
cd <project root>
rm -rf .venv backend/models backend/data backend/shap_images results
# then follow Section 3 from step 1
```

Nothing outside the project folder is touched, and no system packages are
installed, so removing the folder removes the project entirely.

---

## 9. Command reference

| Command | Run from | Purpose | Time |
|---|---|---|---|
| `python dataset_generator.py` | `backend/` | Build the synthetic dataset | ~1 s |
| `python dataset_generator.py --nodes 200 --steps 40` | `backend/` | Build a smaller dataset | <1 s |
| `python train_models.py` | `backend/` | Train all three models, write metrics | ~30 s |
| `python app.py` | `backend/` | Start the REST API (long-running) | — |
| `python run_tests.py` | `backend/` | Execute the test plan, write the record | ~30 s |
| `python xai_artifacts.py` | `backend/` | Produce SHAP/LIME outputs per class | ~20 s |
| `python -m http.server 5500` | project root | Serve the dashboard | — |

### Key file locations

```
project/
├── .venv/                      virtual environment (never copied between machines)
├── backend/
│   ├── common.py               shared schema: features, classes, model ids, seed
│   ├── dataset_generator.py    synthetic telemetry simulator
│   ├── train_models.py         trains RF / XGBoost / LSTM
│   ├── app.py                  FastAPI service
│   ├── run_tests.py            automated test plan
│   ├── xai_artifacts.py        SHAP / LIME artefact generator
│   ├── requirements.txt        pinned dependencies
│   ├── data/                   generated dataset        (regenerate)
│   ├── models/                 trained models           (retrain)
│   └── shap_images/            per-request plots        (scratch)
├── frontend/
│   └── index.html              the dashboard, single file, no build
├── results/                    measured results, screenshots, test records
├── START_AND_MIGRATION.md      this file
└── THESIS_VALUES.md            index of every measured value, by thesis section
```

### Settings worth knowing

All in `backend/common.py`:

| Constant | Default | Meaning |
|---|---|---|
| `RANDOM_SEED` | `42` | Makes dataset generation and training reproducible |
| `SEQUENCE_LENGTH` | `10` | LSTM lookback window, in observations |
| `FEATURES` | 7 specs | Feature names, units, valid ranges, slider defaults |
| `CLASS_NAMES` | 3 classes | `Normal`, `Overloaded`, `Failure Risk` |

In `backend/app.py`:

| Constant | Default | Meaning |
|---|---|---|
| `HOST`, `PORT` | `127.0.0.1`, `8000` | Where the API listens |
| `IMAGE_RETENTION` | `400` | Generated plots kept before the oldest are pruned |

Changing the feature list or class names means regenerating the dataset **and**
retraining, since the saved models encode both.
