# 06 — Build Plan & Antigravity Prompts

How to use: open the repo in Antigravity, put the 7 docs in `docs/`, and paste the **Phase prompts** below **one at a time**. After each phase, run the acceptance checks yourself before moving on. Prefer the agent's planning mode (review its plan before it writes code); keep each phase's diff small enough to review.

> **Master prompt (paste once at the very start, or save it in the agent's rules):**
> "You are building the RobustSign project. The complete specification is in `docs/00_START_HERE.md` through `docs/06_BUILD_PLAN_PROMPTS.md`. Read all of them first. Follow the ground rules in `docs/00_START_HERE.md` §5. We will build in phases; do only the phase I give you, make `make test` pass for everything built so far, then stop and summarise what you built, what you assumed, and anything blocking. Never invent metrics."

## Phase map

| Phase | Output | Needs GPU? | Where |
|---|---|---|---|
| 0 | Repo scaffold, config, Makefile, Docker skeleton | no | local |
| 1 | Data layer (S1–S2) + tests | no | local (data downloaded) |
| 2 | Models, attacks, defences, interfaces + tests | no | local |
| 3 | Training scripts + **smoke training** (proves wiring) | no | local CPU |
| 4 | Evaluation, calibration, Grad-CAM, report tables | no (smoke) | local |
| 5 | **Real training** M1/M2/M3/AT/DAE + real eval | **yes** | Colab/Kaggle |
| 6 | Inference service + FastAPI | no | local |
| 7 | React frontend | no | local |
| 8 | Streamlit client | no | local |
| 9 | Docker Compose, README, polish, demo rehearsal | no | local |

**Parallel tip:** Phases 6–8 only need the *artifact contract* (not the real models). After Phase 4's smoke artifacts exist, you can build the API and frontends while Phase 5 trains on Colab.

---

## Phase 0 — Scaffold

**Prompt**
> Phase 0. Create the repository scaffold exactly as in `docs/00_START_HERE.md` §4: all folders (with `__init__.py` / `.gitkeep`), `pyproject.toml`, `requirements.txt` and `requirements-serve.txt` (per `docs/01_TECH_STACK.md`), `.gitignore` (data, processed, runs, `artifacts/models`, `.env`, `node_modules`, `__pycache__`), `.env.example`, `configs/config.yaml` (copy the YAML from `docs/03_PIPELINE.md`), `robustsign/config.py` (typed loader using pydantic, merges env), a `Makefile` with targets `setup data smoke train eval export api web test lint docker-up`, and a stub `README.md`. Add `artifacts/signnames.csv` from `docs/03_PIPELINE.md` Appendix A. Add a `tests/test_config.py`. Do not write ML code yet.

**Accept:** `make setup` creates venv + installs; `pytest` passes; config loads and exposes `cfg.data.image_size == 96`.

---

## Phase 1 — Data layer (S1–S2)

**Download GTSRB yourself first** and place it in `data/raw/` (official benchmark site or Kaggle mirror; see `docs/03_PIPELINE.md` S1). Tell the agent which layout you have.

**Prompt**
> Phase 1. Implement `robustsign/data/` per `docs/03_PIPELINE.md` S1–S2: `classes.py` (reads signnames.csv), `loader.py` (auto-detect layout A or B, parse class/track/frame from filenames, read ROI), `split.py` (per-class track-level split, `val_fraction` from config, seeded), `preprocess.py` (OpenCV load → **BGR→RGB** → ROI crop → resize 96×96 → uint8; `to_float()`), `augment.py` (tf.data augmentation: rotation ±10°, zoom ±10%, translate, brightness/contrast, **no flips**, clip to [0,1]), and a CLI `python -m robustsign.data.build_cache [--smoke]` that writes `data/processed/{train,val,test}.npz` and index CSVs, prints Table I counts, and saves `reports/figures/samples_grid.png`. `--smoke` takes `smoke.per_class_images` per class (still split by track). Also `make_dataset()` returning `tf.data.Dataset` yielding `(x, onehot, sample_weight)` with class weights. Write tests: `test_split_no_leak`, `test_preprocess_rgb`, `test_augment_range_no_flip`, and a loader test using a tiny fake dataset generated in `tmp_path`.

**Accept:** `make data` (or `make data ARGS=--smoke`) finishes; printed counts: Test ≈ 12,630; no track overlap; the sample grid shows correctly coloured signs (red/blue, not swapped).

---

## Phase 2 — Models, attacks, defences

**Prompt**
> Phase 2. Implement per `docs/02_ARCHITECTURE.md` §4 and `docs/03_PIPELINE.md` S3–S5: `models/base.py` (`Classifier` protocol + wrapper with `logits(x)` and `gradcam_model()`), `m1_dense.py`, `m2_cnn.py`, `m3_mobilenet.py` (Rescaling to [-1,1] inside the model, MobileNetV2 96×96 ImageNet weights, head-only and fine-tune modes, BatchNorm kept frozen), `dae.py`, `registry.py` (name → factory/loader from `artifacts/models`). **All classifiers output logits.** `attacks/fgsm.py` exactly as in the doc (inference mode, sparse CE without label smoothing, clip to [0,1]). `defences/dae_purifier.py` (`purify(x) -> PurifyResult(x_pure, mse, ssim)`) and `defences/adv_training.py` (custom train step: per-sample ε~U(0,8/255), loss = ½(clean+adv)). Tests: `test_model_shapes`, `test_models_output_logits`, `test_fgsm_bounds` (including 8-bit grid alignment), `test_fgsm_raises_loss`, `test_dae_shapes_and_range`. For M3 tests use `weights=None` via a flag so tests run offline and fast.

**Accept:** all tests pass; `python -c "from robustsign.models.registry import build; build('m3')"` works; parameter counts printed for Table VII.

---

## Phase 3 — Training scripts + smoke run

**Prompt**
> Phase 3. Implement `robustsign/training/`: `callbacks.py` (`MacroF1Checkpoint`: macro-F1 on validation each epoch, save best to `artifacts/models/<name>.keras`, early stop patience from config, restore best), `train_classifier.py` (`--model m1|m2|m3 [--smoke]`, M3 two-phase schedule, label smoothing only for M3, run folder `runs/<name>/<ts>/` with `config.yaml`, `history.csv`, `metrics.json`, `curves.png`), `train_adv.py` (adversarial fine-tune of the best model → `m3_at.keras`, checkpoint on mean of clean macro-F1 and ε=4/255 val accuracy), `train_dae.py` (mixed Gaussian + FGSM corruption against the best clean classifier, MSE, writes `dae.keras`). Add Makefile targets `smoke` (runs the whole chain with `--smoke`: data cache → m1 → m2 → m3 → pick best → adv → dae → eval → export) and `train` (full). Mixed precision controlled by config; final Dense layer float32.

**Accept:** `make smoke` completes on CPU in a reasonable time and leaves loadable `.keras` files for m1, m2, m3, m3_at, dae. (Accuracy in smoke mode is irrelevant; wiring is what matters.)

---

## Phase 4 — Evaluation, calibration, Grad-CAM, report tables

**Prompt**
> Phase 4. Implement `robustsign/evaluation/`: `metrics.py` (accuracy, macro P/R/F1, per-class report, confusion matrix, ASR, params, median CPU inference ms), `calibration.py` (fit temperature on validation logits via minimising NLL over log T; ECE with 15 bins; reliability diagram), `gradcam.py` (per `docs/03_PIPELINE.md` S6, handling the nested MobileNetV2 pitfall; `None` for M1), `plots.py`, `pick_best.py` (writes `artifacts/best_model.json`), `run_eval.py` (computes E1–E6 on the TEST set only, writes every file listed in the S6 table plus `thresholds.json` (DAE MSE p95/p99 on clean validation) and `calibration.json`), and `report_tables.py` which writes `report_tables.md` with Markdown tables pre-filled for Report Tables I and VII–XI, plus `summary.json` with pass/fail for each Table VI target. Add `robustsign/export.py` and `scripts/make_samples.py` per S7. Tests: `test_metrics_known`, `test_temperature_fit`, `test_gradcam_shape`, `test_artifacts_contract`.

**Accept:** `make eval && make export` works on smoke artifacts; `artifacts/metrics/*.json`, `report_tables.md`, `samples/index.json` exist; all tests pass.

---

## Phase 5 — Real training (on Colab/Kaggle GPU)

Not an agent prompt — do this yourself:

1. Push the repo to GitHub (without data/models).
2. In Colab/Kaggle (GPU on): `git clone`, `pip install -r requirements.txt`, upload/mount GTSRB into `data/raw/`.
3. `make data && make train && make eval && make export` (or run each stage separately; set `train.mixed_precision: true`).
4. Download the whole `artifacts/` folder (models, calibration, thresholds, metrics, figures, samples) and put it in your local repo's `artifacts/` — it's the only thing the API needs.
5. Open `artifacts/report_tables.md` → paste into your report; check `summary.json` target pass/fail and **write the misses honestly**.

**If a target is missed** (e.g. M2 < 95 %): add a conv per block (M2) or train longer; document it. Never tune on the test set.

**Checkpoint hygiene:** save `.keras` files in Drive (Colab) after each stage so a disconnected session doesn't lose them.

---

## Phase 6 — Inference service + FastAPI

**Prompt**
> Phase 6. Implement `robustsign/services/` (`artifacts.py` loading models/calibration/thresholds/signnames/metrics/samples; `image_io.py` for decode/validate/resize/PNG-base64; `inference.py` with `InferenceService.predict` and `robustness_curve` exactly following `docs/02_ARCHITECTURE.md` §5 and defence semantics) and the FastAPI app in `api/` per `docs/04_API_SPEC.md`: all endpoints, Pydantic schemas, the error shape, upload validation limits, CORS from env, request-id header, startup warm-up in `lifespan`, and graceful behaviour when models are missing. Use sync endpoints. Write `tests/test_api.py` covering every row in the API test table of `docs/04_API_SPEC.md` §11.

**Accept:** `make api` → http://localhost:8000/docs lists all endpoints; `curl -F sample_id=s01 -F epsilon_255=4 -F defences=dae localhost:8000/api/predict` returns the full JSON; predict total time < 2 s on CPU after warm-up (check `timings_ms`).

---

## Phase 7 — React frontend

**Prompt**
> Phase 7. Build `webapp/` exactly per `docs/05_FRONTEND_SPEC.md` §A: Vite + React + TS + Tailwind + React Query + Recharts. Types in `src/api/types.ts` must mirror `docs/04_API_SPEC.md`. Implement the Playground (all interaction rules, flip banner, top-3 bars, Grad-CAM card, perturbation card, purifier badge, timings), Robustness Lab (curve chart + compare-4-configs), Results (all sections incl. copy-as-markdown), About, nav with API status dot and theme toggle, and every state in §A9. Follow the design direction in §A10 (don't use default template styling). Vitest tests per §A11. Dev proxy to `localhost:8000`.

**Accept:** `make web` → app on :5173 talking to the live API; every flow in the demo script (`05` §C) works; `npm run build` and `npm test` pass; Lighthouse accessibility ≥ 90.

---

## Phase 8 — Streamlit client

**Prompt**
> Phase 8. Implement `app/streamlit_app.py` per `docs/05_FRONTEND_SPEC.md` §B, as a thin client of the FastAPI service (`API_URL` env). Include sample picker, error handling with the API error `message`, caching of `/api/models` and `/api/classes`. Keep it under ~200 lines and add a smoke test that imports it.

**Accept:** `streamlit run app/streamlit_app.py` works against the running API.

---

## Phase 9 — Docker, docs, polish

**Prompt**
> Phase 9. Create `docker/Dockerfile.api` (python:3.11-slim, `requirements-serve.txt` with tensorflow-cpu, non-root user, healthcheck on `/api/health`, uvicorn single worker), `docker/Dockerfile.web` (node:20 build → nginx:alpine; `docker/nginx.conf` with SPA fallback and `/api/` proxy to `api:8000`, `client_max_body_size 6m`), a `streamlit` service, and `docker-compose.yml` mounting `./artifacts` read-only, with healthchecks and `depends_on: condition: service_healthy`. Update `README.md`: what the project is, architecture diagram (copy Mermaid from `docs/02`), quick start (docker and local), how to retrain, how to run tests, screenshots placeholder, limitations/ethics. Add `docs/DECISIONS.md` listing every assumption made across phases. Run the full test suite and `docker compose up --build` end-to-end and report results.

**Accept:** the Definition-of-done checklist in `docs/00_START_HERE.md` §6 is fully ticked.

---

## Review checklist after each phase (do this yourself)

- Did `make test` actually run and pass (not "should pass")?
- Did the agent invent any numbers or skip a spec item? Diff against the doc.
- Are there magic numbers instead of config values?
- Is image order RGB and range [0,1] everywhere? (grep for `255` outside the documented places)
- Did it silently catch exceptions? (grep for bare `except:`)

## Common problems & fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| Colours look wrong (blue stop sign) | BGR/RGB mix | Convert right after `cv2.imread` |
| FGSM does nothing / accuracy unchanged | Model in training mode, or gradient through `softmax` with saturated probs, or perturbation applied after normalisation | `training=False`; use logits + CE; apply to raw [0,1] |
| `Gradients are None` in Grad-CAM (M3) | Nested MobileNetV2 layer | Build grad model from the inner base's graph (see S6 pitfalls) |
| Val accuracy suspiciously ~100 % | Leakage | Check `test_split_no_leak`; confirm split by track |
| Calibration made ECE worse | Fitted T on test, or label smoothing makes logits under-confident (T<1 is legal) | Fit on val only; accept T<1 |
| Adversarially trained model has high FGSM accuracy but poor clean | Catastrophic overfitting / label leaking | Mix clean + adv (½/½), randomise ε, report PGD as future work |
| API first request slow (>5 s) | No warm-up | Run warm-up in `lifespan` |
| `tensorflow` won't install on Windows | Wrong Python / platform | Python 3.11, 64-bit; use WSL2 for GPU |
| CORS error in browser | Dev server origin not allowed | Add to `CORS_ORIGINS` or use Vite proxy |
| Docker image huge | Full `tensorflow` | Use `tensorflow-cpu` in `requirements-serve.txt` |

## Stretch goals (only after everything above is green)

1. PGD-10 evaluation attack to expose FGSM-AT's limits (report future work).
2. Adaptive attack through DAE+classifier (`adaptive=true`) with a UI toggle.
3. Drift monitor: warn when upload statistics (mean brightness, DAE error) are out of distribution.
4. Webcam capture in the Playground.
5. Deploy `web` + `api` to a free VM / Hugging Face Space.
6. Export to TFLite and report the size/accuracy trade-off.
