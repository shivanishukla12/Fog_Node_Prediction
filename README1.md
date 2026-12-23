# Fog Node XAI Monitor - Frontend Dashboard

A modern, responsive, and interactive web interface designed to interface with the Fog Node Overload Predictor and Explainable AI (XAI) backend. The dashboard provides real-time telemetry tuning, multi-model selection (Random Forest, XGBoost, LSTM), instant visual failure warnings, and dynamic SHAP attribution inspection.

---

## Features

* **Interactive Telemetry Sliders:** Adjust system metrics in real time (CPU, RAM, Core Temperature, Network Latency, Packet Loss, Active Microservices, and Bandwidth).
* **Hovering Tooltips:** Interactive Lucide icons over each telemetry feature providing descriptions on hover.
* **Model Switching:** One-click toggle between `Random Forest`, `XGBoost`, and `LSTM` inference targets.


* **Highlighted Output Indicators:** Dynamic status cards with pulse glow animations (critical red glow for overload, green glow for healthy nodes) and probability meters.
* **SHAP Explanation Integration:** Live rendering container for generated SHAP attribution plots fetched directly from the backend's image endpoint.


* **Zero Build Configuration:** Built entirely using HTML5, Tailwind CSS (via CDN), and Lucide Icons—no `npm` install or Node.js toolchain required.

---

## File Structure

```text
FogNodeProject/
├── backend/
│   ├── app.py
│   ├── shap_images/          # Stores generated SHAP plots
│   └── ...
└── frontend/
    ├── index.html            # Main UI dashboard
    └── README.md             # Frontend documentation

```

---

## Prerequisites

* A web browser (Google Chrome, Mozilla Firefox, Microsoft Edge, or Safari).
* VS Code with the **Live Server** extension (recommended for local development).
* The backend server running on `[http://127.0.0.1:8000](http://127.0.0.1:8000)`.



---

## Getting Started

### 1. Launching via VS Code Live Server (Recommended)

1. Open your project root in VS Code.
2. In the Explorer pane, expand the `frontend/` folder.
3. Right-click `index.html` and click **Open with Live Server**.
4. The dashboard will automatically launch at `[http://127.0.0.1:5500/frontend/index.html](http://127.0.0.1:5500/frontend/index.html)`.

### 2. Launching Directly in Browser

Double-click `frontend/index.html` from your file explorer to open it directly as a local file (`file:///.../index.html`).

---

## API Contract

The frontend dispatches a `POST` request to `[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)` when clicking **Run Prediction & Explain**:

### Request Payload

```json
{
  "model": "rf",
  "cpu_pct": 85.0,
  "ram_pct": 92.0,
  "temp_c": 78.0,
  "latency_ms": 64.0,
  "packet_loss_pct": 5.2,
  "active_tasks": 29,
  "bandwidth_mbps": 120.0
}

```

### Expected Response

```json
{
  "status": "OVERLOADED / FAILING",
  "overload_probability": 89.4,
  "shap_image_url": "http://127.0.0.1:8000/shap_images/latest_shap.png"
}

```

---

## Backend Requirements for Frontend Integration

Ensure your `backend/app.py` has CORS enabled and mounts the `shap_images/` static folder:

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI()

# 1. Allow Frontend Cross-Origin Requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2. Serve SHAP visualization images
app.mount("/shap_images", StaticFiles(directory="shap_images"), name="shap_images")

```

---

## Troubleshooting

* **CORS Errors:** If predictions do not trigger updates and the browser console displays a `CORS error`, ensure `CORSMiddleware` is active on the backend.
* **Images Not Loading:** Ensure the backend saves images directly inside `backend/shap_images/` and returns the complete public URL in the JSON response.


* **Icons Not Showing:** Ensure an active internet connection is available so the Lucide Icons CDN and Tailwind CSS can load.