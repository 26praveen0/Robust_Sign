# 02 — Architecture

Two cooperating systems share one code library:

- **Offline (training/evaluation)** — produces *artifacts* (models, calibration, thresholds, metrics, figures).
- **Online (serving)** — loads artifacts once at startup and answers requests.

The **artifacts folder is the only coupling** between them. That is the main design rule.

## 1. System context

```mermaid
flowchart LR
    U[User / Browser] -->|HTTPS| WEB[React web app<br/>nginx :8080]
    U2[Streamlit user] --> ST[Streamlit app :8501]
    WEB -->|/api/* proxy| API[FastAPI service :8000]
    ST -->|HTTP| API
    API --> SVC[InferenceService]
    SVC --> REG[ModelRegistry]
    REG --> ART[(artifacts/<br/>models, calibration,<br/>thresholds, metrics)]
    OFF[Offline pipeline<br/>train / evaluate] -->|writes| ART
    GTSRB[(GTSRB dataset)] --> OFF
```

## 2. Layered architecture (matches report Fig. 5 — each layer depends only on the one below)

```mermaid
flowchart TB
    L4["Layer 4 · Presentation<br/>webapp/ (React) · app/ (Streamlit)"]
    L3["Layer 3 · Service / API<br/>api/ (FastAPI routers, schemas) · services/inference.py"]
    L2["Layer 2 · Domain<br/>attacks/ · defences/ · evaluation/ (gradcam, calibration)"]
    L1["Layer 1 · Core<br/>data/ · models/ · config · artifacts I/O"]
    L4 --> L3 --> L2 --> L1
```

Rules:
- `models/` never imports `attacks/` or `defences/`.
- `attacks/` and `defences/` import `models/` only through the `Classifier` interface.
- `api/` never contains ML logic — it validates, calls `InferenceService`, serialises.
- Frontends never import Python code; they only use the HTTP contract in `04_API_SPEC.md`.

## 3. The connective nodes

These are the pieces that wire everything together. Each node has **one job** and a fixed contract. Build and test them in isolation.

| Node | File | Input → Output | Depends on |
|---|---|---|---|
| **N1 ConfigLoader** | `robustsign/config.py` | `config.yaml` + env → typed `Config` object | — |
| **N2 DataLoader** | `data/loader.py` | raw GTSRB → list of `(path, class, track, roi)` | N1 |
| **N3 TrackSplitter** | `data/split.py` | records → train/val indices, no track overlap | N2 |
| **N4 Preprocessor** | `data/preprocess.py` | image + roi → `uint8 (96,96,3)` RGB; `to_float()` → `[0,1]` | N1 |
| **N5 ModelFactory/Registry** | `models/registry.py` | name → `Classifier` (Keras model) | N1 |
| **N6 Trainer** | `training/*.py` | datasets + config → `.keras` + logs | N3,N4,N5 |
| **N7 Attack (FGSM)** | `attacks/fgsm.py` | `(model, x, y, eps)` → `x_adv` | N5 |
| **N8 Defences** | `defences/*.py` | `AdvTrainer`; `DAEPurifier.purify(x)` → `(x_clean, mse, ssim)` | N5,N7 |
| **N9 Calibrator** | `evaluation/calibration.py` | val logits → temperature `T`, ECE | N5 |
| **N10 GradCAM** | `evaluation/gradcam.py` | `(model, x, class)` → heatmap `(H,W)` in [0,1] | N5 |
| **N11 Evaluator** | `evaluation/run_eval.py` | models+test → `metrics/*.json`, figures, `report_tables.md` | N5–N10 |
| **N12 ArtifactStore** | `services/artifacts.py` | folder → loaded models, T, thresholds, signnames, metrics | N1 |
| **N13 InferenceService** | `services/inference.py` | `PredictRequest` → `PredictResult` (the orchestrator) | N7–N10,N12 |
| **N14 ImageIO** | `services/image_io.py` | bytes ⇄ numpy ⇄ base64 PNG; validation | — |
| **N15 API Gateway** | `api/main.py` + `routers/*` | HTTP ⇄ `InferenceService` | N13,N14 |
| **N16 API Client** | `webapp/src/api/client.ts` | typed `fetch` wrappers | N15 |
| **N17 UI State** | `webapp/src/state/*` | React Query hooks + local form state | N16 |
| **N18 Streamlit Client** | `app/streamlit_app.py` | same flow as React, using `requests` | N15 |
| **N19 Reverse proxy** | `docker/nginx.conf` | `/` → static React, `/api` → `api:8000` | — |

## 4. Core interfaces (write these first; everything else plugs in)

```python
# models/base.py
class Classifier(Protocol):
    name: str
    input_size: int                 # 96
    num_classes: int                # 43
    keras_model: keras.Model        # input [0,1] float32 -> logits (N,43)
    def logits(self, x: np.ndarray) -> np.ndarray: ...        # batch, [0,1]
    def gradcam_model(self) -> keras.Model: ...               # outputs [conv_maps, logits]; None for M1

# attacks/base.py
class Attack(Protocol):
    def generate(self, clf: Classifier, x: Tensor, y: Tensor, eps: float) -> Tensor: ...
    # guarantees: ||x_adv - x||_inf <= eps  and  0 <= x_adv <= 1

# defences/base.py
class Defence(Protocol):
    name: str
    # Input purifier (DAE):   purify(x) -> PurifyResult(x_pure, mse, ssim)
    # Training defence (AT):  produces a new Classifier; no inference-time call

# services/inference.py
class InferenceService:
    def predict(self, req: PredictRequest) -> PredictResult: ...
    def robustness_curve(self, req: CurveRequest) -> CurveResult: ...
```

## 5. Online request flow — `POST /api/predict`

```mermaid
sequenceDiagram
    participant UI as React / Streamlit
    participant API as FastAPI router
    participant SVC as InferenceService
    participant IO as ImageIO
    participant REG as ModelRegistry
    participant ATK as FGSM
    participant DAE as DAEPurifier
    participant CAM as GradCAM

    UI->>API: multipart(image, model, epsilon_255, defences, gradcam, true_label?)
    API->>API: validate (size, type, ranges)
    API->>SVC: PredictRequest
    SVC->>IO: decode -> RGB uint8 -> resize 96x96
    SVC->>REG: get classifier (m1/m2/m3 or AT variant)
    SVC->>REG: logits(x) -> clean top-3 (T-scaled)
    alt epsilon_255 > 0
        SVC->>ATK: x_adv = FGSM(clf, x, y_target, eps)
        Note over SVC,ATK: y_target = true_label or clean top-1
    end
    alt "dae" in defences
        SVC->>DAE: purify(x_adv)
        DAE-->>SVC: x_pure, mse, ssim
    end
    SVC->>REG: logits(final input) -> final top-3 (T-scaled)
    opt gradcam requested and model has conv layers
        SVC->>CAM: heatmap for predicted class
    end
    SVC->>IO: encode images -> base64 PNG
    SVC-->>API: PredictResult
    API-->>UI: JSON
```

Defence semantics (matches report Table X rows):

| `defences` | Classifier used | Pre-processing |
|---|---|---|
| `[]` | base model (m1/m2/m3) | none |
| `["adv_training"]` | adversarially trained variant of the **best** model (`m3_at`) | none |
| `["dae"]` | base model | DAE after the attack |
| `["adv_training","dae"]` | `m3_at` | DAE after the attack |

If `adv_training` is requested, the `model` field must be the best model (or the API replaces it and reports `model_used`).

## 6. Offline flow (see `03_PIPELINE.md` for details)

```mermaid
flowchart LR
    S1[S1 Ingest<br/>+ track split] --> S2[S2 Preprocess<br/>+ cache npz]
    S2 --> S3[S3 Train M1,M2,M3]
    S3 --> S4[S4 FGSM eval<br/>all models]
    S3 --> S5a[S5a Adv. training<br/>best model]
    S3 --> S5b[S5b Train DAE]
    S5a --> S6
    S5b --> S6[S6 Calibrate +<br/>Grad-CAM + final eval]
    S4 --> S6
    S6 --> S7[S7 Export artifacts<br/>→ API loads]
```

## 7. Artifact contract (what serving requires to exist)

```
artifacts/
├─ models/m1.keras m2.keras m3.keras m3_at.keras dae.keras     # missing ones => API marks them unavailable, still boots
├─ calibration.json     {"m1":{"T":1.23}, "m2":{"T":..}, "m3":{"T":..}, "m3_at":{"T":..}}
├─ thresholds.json      {"dae_mse_p95": 0.0031, "dae_mse_p99": 0.0058}
├─ signnames.csv        ClassId,SignName
├─ best_model.json      {"best":"m3","at_variant":"m3_at"}
├─ metrics/             clean.json fgsm.json defences.json calibration.json per_class.json summary.json confusion_matrix.png
├─ figures/             gradcam_*.png, curves.png
└─ samples/             index.json + 24 PNG test images (2–3 per interesting class) with labels
```

The API **must start even if some models are missing** (returns `available:false` in `/api/models`). This lets the frontend be built and tested before training finishes.

## 8. Cross-cutting concerns

| Concern | Decision |
|---|---|
| **Startup** | FastAPI `lifespan`: load artifacts, build `tf.function`s, run one warm-up prediction per available model (so first user request is fast) |
| **Concurrency** | Sync endpoints (`def`, not `async def`) → run in Starlette threadpool; one Uvicorn worker; a `threading.Lock` around Grad-CAM/attack graph creation only |
| **Performance target** | Predict + attack + DAE + Grad-CAM < 2 s on a 4-core laptop CPU (Table VI). Time each stage; return `timings_ms` |
| **Errors** | One JSON error shape `{ "error": {"code","message","details"} }` (see `04_API_SPEC.md`) |
| **Security** | Upload ≤ 5 MB; allowed MIME: jpeg/png/webp/bmp; Pillow `verify()` + max pixels 25 MP (decompression-bomb guard); no files written to disk; CORS allow-list; no auth (demo) |
| **Logging** | Structured: request id, model, eps, defences, timings. No image content logged |
| **Determinism** | FGSM is deterministic. DAE and models are deterministic at inference |
| **Observability (stretch)** | `/api/health` includes model availability, TF version, uptime |
| **Config** | ML config in YAML; service config in env; frontend config in `VITE_*` |

## 9. Deployment topology

```mermaid
flowchart LR
    subgraph docker-compose
      WEB["web (nginx)<br/>:8080"] -->|/api| API["api (uvicorn)<br/>:8000"]
      ST["streamlit<br/>:8501"] --> API
      VOL[("./artifacts<br/>read-only volume")] --> API
    end
    Browser --> WEB
    Browser --> ST
```

- `api` image: `python:3.11-slim`, `tensorflow-cpu`, non-root user, healthcheck on `/api/health`.
- `web` image: multi-stage — `node:20` builds, `nginx:alpine` serves; nginx proxies `/api/` to `api:8000` (so no CORS issue in prod).
- `streamlit` image: reuses the api image's base with `streamlit run app/streamlit_app.py`; enabled via Compose profile `streamlit` **or** always on (your choice).
- Artifacts are **mounted**, not baked in, so models can be swapped without rebuilding.

## 10. Failure modes to design for

| Failure | Behaviour |
|---|---|
| Model file missing | `/api/models` marks `available:false`; `/api/predict` → 409 `MODEL_UNAVAILABLE` |
| Corrupt / non-image upload | 415/422 with `INVALID_IMAGE` |
| ε out of range | 422 `INVALID_PARAMETER` |
| M1 + Grad-CAM | 200, `gradcam: null`, `gradcam_note: "not available for dense model"` |
| `metrics/` empty | `/api/metrics` → 404 `METRICS_NOT_READY`; UI shows "Run evaluation first" |
| Slow first request | warm-up at startup prevents this |
| TF out-of-memory on huge image | prevented by size/pixel limits before decoding to arrays |
