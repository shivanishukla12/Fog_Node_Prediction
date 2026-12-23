# Cloud Deployment Guide — Fog Node XAI Monitor

This project is packaged as a **single Docker web service** where FastAPI serves:
- **Dashboard UI**: `GET /` (or `GET /dashboard`)
- **REST API**: `POST /predict`, `GET /meta`, `GET /health`, `GET /api`, `GET /docs`
- **SHAP / LIME plots**: `GET /shap_images/...`

Dataset generation (`dataset_generator.py`) and model training (`train_models.py`) run automatically during `docker build`, so you do **not** need to commit the ~180 MB `backend/models/` folder to Git.

> **Memory requirement:** PyTorch + Random Forest + SHAP/LIME require roughly **1–1.5 GB RAM** at runtime. Use at least a **2 GB RAM** instance/plan (free 512 MB containers will likely run out of memory).

---

## 1. Push `project/` to GitHub

From inside the `project/` folder:

```bash
git init
git add .
git commit -m "Prepare Fog Node XAI project for cloud deployment"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

---

## 2. Deploy to Render (Blueprint)

1. Go to [dashboard.render.com](https://dashboard.render.com/) -> **New +** -> **Blueprint** (or **Web Service**).
2. Connect your GitHub repository.
3. Render automatically reads `render.yaml` (uses `./Dockerfile`, health check `/health`, `standard` 2 GB RAM plan).
4. Once live, open `https://<your-service>.onrender.com/` for the dashboard and `/docs` for Swagger UI.

---

## 3. Deploy to Railway

1. Go to [railway.com](https://railway.com/) -> **New Project** -> **Deploy from GitHub repo**.
2. Select your repository. Railway detects `railway.toml` and `Dockerfile`.
3. Under **Settings -> Networking**, click **Generate Domain** (port `8000` is auto-detected from `PORT`).
4. Open the generated URL in your browser.

---

## 4. Deploy to Fly.io

1. Install `flyctl` and sign in (`fly auth login`).
2. Change `app = "fog-node-xai"` in `fly.toml` to a unique app name.
3. Deploy from inside `project/`:

```bash
fly launch --no-deploy
fly deploy
```

---

## 5. Optional Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8000` | Listening port (set automatically by Render/Railway) |
| `HOST` | `0.0.0.0` | Bind address |
| `PUBLIC_BASE_URL` | *(auto-detected from request/proxy headers)* | Override public URL used in `shap_image_url` / `lime_image_url` |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins for production lockdown |

---

## 6. Local Docker Test (Optional)

```bash
docker build -t fog-node-xai .
docker run --rm -p 8000:8000 fog-node-xai
```

Then visit `http://127.0.0.1:8000/`.
