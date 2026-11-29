# 04 — API Specification (FastAPI)

Base URL: `http://localhost:8000` (direct) or `/api` via nginx in Docker. Interactive docs auto-served at `/docs`.
**All paths below are prefixed with `/api`.** Content type is JSON unless stated.

## 0. Conventions

- Images in responses are **base64 PNG strings** with a data-URI prefix: `"data:image/png;base64,...."` (96×96 originals are upscaled ×4 → 384×384 with nearest-neighbour for display; set `display_scale` in config).
- ε is an **integer `epsilon_255`** meaning ε = k/255, allowed `0–16` (UI uses 0–8).
- Probabilities are floats in `[0,1]`.
- Model keys: `m1`, `m2`, `m3`, `m3_at` (adversarially trained variant of the best model; see `/api/models`).
- Defence keys: `adv_training`, `dae`.
- Every non-2xx response uses the **error shape**:

```json
{"error": {"code": "INVALID_IMAGE", "message": "Could not decode image.", "details": {}}}
```

| HTTP | `code` | When |
|---|---|---|
| 400 | `BAD_REQUEST` | malformed multipart |
| 404 | `NOT_FOUND` / `METRICS_NOT_READY` / `SAMPLE_NOT_FOUND` | |
| 409 | `MODEL_UNAVAILABLE` | requested model file not loaded |
| 413 | `FILE_TOO_LARGE` | > `MAX_UPLOAD_MB` |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | not jpeg/png/webp/bmp |
| 422 | `INVALID_IMAGE` / `INVALID_PARAMETER` | undecodable image; out-of-range ε; unknown model/defence |
| 500 | `INTERNAL_ERROR` | unexpected; message generic, details logged server-side |

---

## 1. `GET /api/health`
Liveness + readiness.
```json
{
  "status": "ok",
  "uptime_s": 123.4,
  "tf_version": "2.17.0",
  "models_loaded": ["m1","m2","m3","m3_at"],
  "dae_loaded": true,
  "calibration_loaded": true,
  "metrics_ready": true,
  "version": "1.0.0"
}
```
`status` = `"ok"` if at least one classifier is loaded, else `"degraded"` (still HTTP 200).

## 2. `GET /api/models`
What the UI uses to populate dropdowns and disable unavailable options.
```json
{
  "models": [
    {"key":"m1","name":"M1 – Dense baseline","available":true,"supports_gradcam":false,
     "params":14100000,"temperature":1.18,"is_best":false},
    {"key":"m2","name":"M2 – Custom CNN","available":true,"supports_gradcam":true,"params":300000,"temperature":1.05,"is_best":false},
    {"key":"m3","name":"M3 – MobileNetV2","available":true,"supports_gradcam":true,"params":2400000,"temperature":0.92,"is_best":true},
    {"key":"m3_at","name":"M3 – Adversarially trained","available":true,"supports_gradcam":true,"params":2400000,"temperature":1.01,"is_best":false}
  ],
  "defences": [
    {"key":"adv_training","name":"FGSM adversarial training","available":true,
     "description":"Uses the adversarially trained version of the best model."},
    {"key":"dae","name":"Denoising autoencoder","available":true,
     "description":"Purifies the input before classification."}
  ],
  "best_model":"m3",
  "epsilon": {"min":0,"max":16,"ui_max":8,"unit":"1/255"},
  "input_size": 96
}
```

## 3. `GET /api/classes`
```json
{"classes":[{"id":0,"name":"Speed limit (20km/h)"}, … 43 items]}
```

## 4. `POST /api/predict`  ← the main endpoint
`Content-Type: multipart/form-data`

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `image` | file | one of `image` / `sample_id` | | jpeg/png/webp/bmp ≤ 5 MB |
| `sample_id` | string | one of | | an id from `/api/samples` (server-side image; also supplies `true_label`) |
| `model` | string | no | best model | `m1`/`m2`/`m3` (or `m3_at`) |
| `epsilon_255` | int | no | `0` | 0–16 |
| `defences` | string | no | `""` | comma-separated: `adv_training,dae` |
| `gradcam` | bool | no | `true` | |
| `true_label` | int | no | | 0–42; if absent, the attack targets the model's clean top-1 |
| `adaptive` | bool | no | `false` | stretch: attacker differentiates through DAE+classifier |

**Behaviour:** see sequence diagram in `02_ARCHITECTURE.md` §5. If `adv_training` is in `defences`, the classifier used is `m3_at` (the response states `model_used`).

**Response 200:**
```json
{
  "request_id": "9a1c…",
  "model_requested": "m3",
  "model_used": "m3_at",
  "epsilon_255": 4,
  "defences": ["adv_training","dae"],
  "attack": {"name":"fgsm","target_label":14,"target_source":"clean_prediction",
             "linf_255": 4.0, "adaptive": false},
  "images": {
    "original":     "data:image/png;base64,…",
    "adversarial":  "data:image/png;base64,…",
    "perturbation": "data:image/png;base64,…",
    "purified":     "data:image/png;base64,…",
    "gradcam":      "data:image/png;base64,…"
  },
  "predictions": {
    "clean":    {"top3":[{"class_id":14,"name":"Stop","prob":0.98},{"class_id":17,"name":"No entry","prob":0.01},{"class_id":13,"name":"Yield","prob":0.004}]},
    "attacked": {"top3":[ … ]},
    "final":    {"top3":[ … ], "stage":"purified"}
  },
  "flipped": {"attack_changed_prediction": true, "defence_restored_prediction": true},
  "purifier": {"mse": 0.0021, "ssim": 0.93, "threshold_p95": 0.0031, "suspicious": false},
  "gradcam_note": null,
  "calibration": {"temperature_scaled": true, "T": 1.01},
  "timings_ms": {"decode":3,"attack":210,"purify":40,"classify":55,"gradcam":120,"encode":25,"total":470}
}
```
Field rules:
- `images.adversarial` / `perturbation` are `null` when `epsilon_255 == 0`. `perturbation` is `(x_adv − x)` amplified to be visible (map `[−ε,+ε]` → `[0,255]` around 128).
- `images.purified` is `null` unless `dae` selected.
- `images.gradcam` is `null` when `gradcam=false` or the model has no conv layers; then `gradcam_note` explains (e.g. `"Grad-CAM is not available for the dense model (no convolutional layers)."`).
- `predictions.attacked` is `null` when ε = 0. `predictions.final.stage` ∈ `original | attacked | purified` (what the final prediction was made on).
- `flipped.attack_changed_prediction` = top-1(attacked) ≠ top-1(clean); `defence_restored_prediction` = top-1(final) == top-1(clean) while attack changed it; `null` when not applicable.
- `purifier` is `null` unless `dae` selected. `suspicious` = `mse > threshold_p95`.
- **Grad-CAM is for the final input** (purified if DAE, else attacked, else original) and the predicted class of that input.

## 5. `POST /api/robustness-curve`
For one image: how the prediction changes as ε grows (powers the "Robustness Lab" chart). Same `image`/`sample_id`/`model`/`defences`/`true_label` fields as `/predict` plus:

| Field | Type | Default |
|---|---|---|
| `eps_list` | string (comma ints) | `"0,1,2,3,4,5,6,7,8"` |

**Response:**
```json
{
  "model_used":"m3",
  "defences":[],
  "target_label":14,
  "points":[
    {"epsilon_255":0,"top1":{"class_id":14,"name":"Stop","prob":0.98},"target_prob":0.98,"correct_wrt_target":true},
    {"epsilon_255":2,"top1":{"class_id":14,"name":"Stop","prob":0.71},"target_prob":0.71,"correct_wrt_target":true},
    {"epsilon_255":4,"top1":{"class_id":13,"name":"Yield","prob":0.64},"target_prob":0.12,"correct_wrt_target":false}
  ],
  "first_flip_epsilon_255": 4,
  "timings_ms":{"total":640}
}
```
`target_prob` = probability of the target label (what FGSM is attacking), useful as the line on the chart. Batch the ε values in one forward pass where possible.

## 6. `GET /api/samples`
Demo gallery (so the app can be shown with no uploads).
```json
{"samples":[{"id":"s01","class_id":14,"class_name":"Stop","thumb_url":"/api/samples/s01.png"}, …]}
```
## 6b. `GET /api/samples/{id}.png`
Returns `image/png` (96×96). 404 `SAMPLE_NOT_FOUND`.

## 7. `GET /api/metrics`
Serves the offline evaluation so the **Results** page shows real numbers.
Returns 404 `METRICS_NOT_READY` if `artifacts/metrics/summary.json` is missing.
```json
{
  "summary": { … contents of summary.json … },
  "clean":   { "m1":{"accuracy":0.0,"macro_precision":0.0,"macro_recall":0.0,"macro_f1":0.0,"params":0,"inference_ms":0.0}, "m2":{…}, "m3":{…} },
  "fgsm":    { "m1":{"0":0.0,"1":0.0,"2":0.0,"4":0.0,"8":0.0}, "m2":{…}, "m3":{…},
               "attack_success_rate":{"m1":{"1":0.0,…}, …} },
  "defences":{"none":{"clean":0.0,"2":0.0,"4":0.0,"8":0.0},
               "adv_training":{…}, "dae":{…}, "both":{…} },
  "calibration": {"m3":{"ece_before":0.0,"ece_after":0.0,"T":0.0}, … },
  "per_class_weakest": [{"class_id":0,"name":"","precision":0,"recall":0,"f1":0,"support":0,"most_confused_with":{"class_id":1,"name":""}}],
  "figures": {"confusion_matrix":"/api/figures/confusion_matrix.png",
              "gradcam":["/api/figures/gradcam_1.png"]}
}
```
## 7b. `GET /api/figures/{filename}`
Serves PNGs from `artifacts/metrics/` and `artifacts/figures/` (whitelist `.png`, no path traversal; reject names containing `/`, `..`).

---

## 8. Pydantic models (`api/schemas.py`) — skeleton

```python
class ClassProb(BaseModel):
    class_id: int; name: str; prob: float

class Top3(BaseModel):
    top3: list[ClassProb]
    stage: Literal["original","attacked","purified"] | None = None

class AttackInfo(BaseModel):
    name: Literal["fgsm"] = "fgsm"
    target_label: int
    target_source: Literal["true_label","clean_prediction","sample_label"]
    linf_255: float
    adaptive: bool = False

class Images(BaseModel):
    original: str
    adversarial: str | None = None
    perturbation: str | None = None
    purified: str | None = None
    gradcam: str | None = None

class PurifierInfo(BaseModel):
    mse: float; ssim: float; threshold_p95: float; suspicious: bool

class Flipped(BaseModel):
    attack_changed_prediction: bool | None
    defence_restored_prediction: bool | None

class PredictResponse(BaseModel):
    request_id: str
    model_requested: str; model_used: str
    epsilon_255: int; defences: list[str]
    attack: AttackInfo | None
    images: Images
    predictions: dict[str, Top3 | None]      # clean / attacked / final
    flipped: Flipped
    purifier: PurifierInfo | None
    gradcam_note: str | None
    calibration: dict
    timings_ms: dict[str, int]
```

## 9. Validation rules (server side)

- `epsilon_255`: int, `0 ≤ k ≤ 16`.
- `defences`: subset of `{adv_training, dae}`; unknown → 422.
- `model`: in `/api/models` keys; unavailable → 409.
- File: ≤ `MAX_UPLOAD_MB`, MIME sniffed from bytes (not just extension), Pillow decodes, pixels ≤ 25 MP; EXIF-rotate respected (`ImageOps.exif_transpose`), convert to RGB.
- Exactly one of `image`/`sample_id`.

## 10. CORS & misc

- CORS allow-list from `CORS_ORIGINS`; methods GET/POST; no credentials.
- Response header `X-Request-Id` echoes `request_id`.
- Gzip middleware on JSON responses > 1 KB.
- Simple in-memory rate limit (stretch): 30 requests/min/IP on `/predict`.

## 11. API tests (`tests/test_api.py`, using `httpx`/`TestClient`)

| Test | Expectation |
|---|---|
| health | 200, has `models_loaded` |
| models | contains m1,m2,m3 keys; types correct |
| predict sample ε=0 | 200; `images.adversarial is None`; top3 probs sum ≤ 1 |
| predict ε=8 | 200; `‖adv−orig‖∞ ≤ 8/255` (decode both PNGs at 96×96 scale) |
| predict + dae | `images.purified` present; `purifier` present |
| predict m1 + gradcam | 200; `gradcam is None`; note present |
| bad ε (99) | 422 `INVALID_PARAMETER` |
| not-an-image | 415 or 422 |
| both `image` & `sample_id` | 422 |
| unavailable model | 409 |
| curve | `points` length matches `eps_list`; eps=0 point first |
