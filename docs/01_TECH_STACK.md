# 01 — Tech Stack

Pin exact versions only after the first successful install: run `pip freeze > requirements.lock` and `npm ci` lockfile. The ranges below are known-compatible families.

## 1. Overview

| Layer | Choice | Reason |
|---|---|---|
| Language (ML + API) | **Python 3.11** | Report requirement; TF-compatible |
| Deep learning | **TensorFlow 2.16–2.18 with Keras 3** (`>=2.16,<2.19`) | Report requirement; `.keras` model format |
| Numerics / data | NumPy, pandas, scikit-learn, SciPy | Metrics, class weights, temperature fitting |
| Images | OpenCV (`opencv-python-headless`), Pillow | ROI crop/resize (OpenCV), upload validation (Pillow) |
| Plots | Matplotlib | Confusion matrix, curves, Grad-CAM figures |
| API | **FastAPI + Uvicorn** | Typed, async, auto OpenAPI docs at `/docs` |
| Validation / config | Pydantic v2, pydantic-settings, PyYAML | Schemas + single YAML config |
| Report-faithful UI | **Streamlit** | CO6 in the report |
| Frontend | **React 18 + Vite + TypeScript** | Fast dev loop, strong typing against API |
| Styling | Tailwind CSS | Quick, consistent design tokens |
| Server state | TanStack Query (React Query v5) | Caching, loading/error states |
| Routing | React Router v6 | 4 pages |
| Charts | Recharts | Robustness curves, bar charts |
| Icons | lucide-react | |
| Tests | pytest, pytest-cov, httpx (API tests), Vitest + React Testing Library (UI) | |
| Lint/format | ruff + black (Python), eslint + prettier (TS) | |
| Packaging | **Docker + Docker Compose**, nginx for static frontend | Report requirement |
| Training compute | Google Colab / Kaggle GPU (T4) | Free GPU |
| Version control | Git + GitHub | |
| Tracking (light) | CSV/JSON logs per run (no MLflow needed) | Report: "every run logs hyperparameters and metrics" |

## 2. Python dependencies (`requirements.txt`)

```
tensorflow>=2.16,<2.19
numpy>=1.26,<3        # let pip resolve the NumPy version that matches your TF
pandas>=2.1
scikit-learn>=1.4
scipy>=1.11
opencv-python-headless>=4.9
pillow>=10.2
matplotlib>=3.8
pyyaml>=6.0
tqdm>=4.66

# serving
fastapi>=0.110
uvicorn[standard]>=0.29
python-multipart>=0.0.9      # file uploads
pydantic>=2.6
pydantic-settings>=2.2

# Streamlit client
streamlit>=1.33
requests>=2.31

# dev
pytest>=8.0
pytest-cov>=5.0
httpx>=0.27
ruff>=0.4
black>=24.3
```

Two requirement files are recommended:
- `requirements.txt` — everything (training + serving + dev)
- `requirements-serve.txt` — only what the API container needs (tensorflow-cpu, numpy, opencv-headless, pillow, fastapi, uvicorn, pydantic*, python-multipart, pyyaml, scipy, scikit-learn). Use **`tensorflow-cpu`** in the serving image to keep it small.

## 3. Frontend dependencies (`webapp/package.json`)

```
react, react-dom            ^18
react-router-dom            ^6
@tanstack/react-query       ^5
recharts                    ^2
lucide-react
clsx

devDependencies:
vite, @vitejs/plugin-react, typescript
tailwindcss, postcss, autoprefixer
vitest, @testing-library/react, @testing-library/jest-dom, jsdom
eslint, prettier
```

Node **20 LTS** or newer.

## 4. Datasets and assets

| Asset | Source | Notes |
|---|---|---|
| **GTSRB** (train + test) | Official: INI benchmark site, or Kaggle "GTSRB – German Traffic Sign Recognition Benchmark" | Download manually into `data/raw/`; see `03_PIPELINE.md` §S1 for the two layouts |
| ImageNet weights for MobileNetV2 | Downloaded automatically by Keras on first use (needs internet once) | Cache `~/.keras/models/` |
| Sign names | `artifacts/signnames.csv` (43 rows, listed in `03_PIPELINE.md` Appendix A) | Used by API + UI |

## 5. Tooling / environment

| Tool | Version | Used for |
|---|---|---|
| Git | any | |
| Docker Desktop / Engine | 24+ | Containers |
| Docker Compose | v2 | Orchestration |
| Node.js | 20 LTS | Frontend |
| GNU Make | any (Windows: use WSL2 or `make` via Git-Bash/choco) | Task runner |
| Antigravity | current | AI IDE that builds the code from these docs |

## 6. Hardware assumptions

| Task | Minimum | Comfortable |
|---|---|---|
| Smoke training (tiny subset) | any laptop CPU | |
| Full training M1+M2+M3+AT+DAE | Colab/Kaggle T4 GPU (~1–2 h total) | local GPU on Linux/WSL2 |
| Serving the app | 4-core CPU laptop, 8 GB RAM | |

## 7. Config & environment variables

`configs/config.yaml` holds all ML settings (see `03_PIPELINE.md` §Config). `.env` holds only runtime/service settings:

```
# .env.example
API_HOST=0.0.0.0
API_PORT=8000
ARTIFACTS_DIR=./artifacts
CORS_ORIGINS=http://localhost:5173,http://localhost:8080
MAX_UPLOAD_MB=5
LOG_LEVEL=INFO
DEMO_WARMUP=true
# frontend
VITE_API_BASE=/api
# streamlit
API_URL=http://api:8000
```

## 8. Things deliberately NOT used (and why)

- **PyTorch / Foolbox / ART / CleverHans** — the report implements FGSM directly in TF so it can be explained and unit-tested; keep it a ~15-line function.
- **MLflow / Weights & Biases** — overkill; JSON logs satisfy the report.
- **Database** — nothing needs persistence; uploads are processed in memory and discarded (also a privacy plus).
- **Kubernetes / cloud deploy** — out of scope; Compose is enough. (Optional stretch: deploy `web` + `api` on a free VM or Hugging Face Space.)
- **Recurrent networks** — report §V explicitly excludes them (single-image classification).
