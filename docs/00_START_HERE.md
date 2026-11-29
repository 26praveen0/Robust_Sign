# RobustSign — Build Pack (START HERE)

> Adversarially robust traffic-sign recognition: classify → attack (FGSM) → defend (adversarial training, denoising autoencoder) → explain (Grad-CAM) → calibrate (temperature scaling) → serve (FastAPI + React, plus the Streamlit app from the report).

This pack turns the project report (`Project_report.docx`) into a buildable, demo-able product. Give these files to your AI coding agent (Antigravity) **in the order below, one phase at a time**.

---

## 1. The files (read/feed in this order)

| # | File | What it settles |
|---|------|-----------------|
| 00 | `00_START_HERE.md` | Goal, decisions, repo layout, ground rules, definition of done (this file) |
| 01 | `01_TECH_STACK.md` | Every language, library, version range, tool, and why |
| 02 | `02_ARCHITECTURE.md` | Layers, the connective nodes, data contracts, sequence flows, deployment |
| 03 | `03_PIPELINE.md` | The 7-stage ML pipeline: exact data handling, models, attacks, defences, evaluation, artifacts |
| 04 | `04_API_SPEC.md` | Every HTTP endpoint, request/response JSON, errors, Pydantic models |
| 05 | `05_FRONTEND_SPEC.md` | Pages, components, state, API client, design tokens, demo flow |
| 06 | `06_BUILD_PLAN_PROMPTS.md` | Phase-by-phase prompts to paste into Antigravity + acceptance checks + demo script |

Put all seven in the repo under `docs/` so the agent can always re-read them.

---

## 2. What you will have at the end

1. **Trained models** (M1 dense, M2 CNN, M3 MobileNetV2, M3 adversarially trained, DAE) saved in `artifacts/`.
2. **Evaluation outputs** (accuracy, macro-F1, FGSM curves, defence table, ECE, Grad-CAM figures) in `artifacts/metrics/` and an auto-generated `report_tables.md` to fill the `[ ]` blanks in your report (Tables VII–XI).
3. **FastAPI backend** exposing predict / attack / defend / explain / metrics.
4. **React web app** — the demo you present: upload or pick a sign, choose model, slide ε, toggle defences, see original vs attacked vs purified, top-3 calibrated predictions, Grad-CAM, robustness curve, results dashboard.
5. **Streamlit app** — the report-faithful UI (CO6 in your Table III), a thin client of the same API.
6. **Docker Compose** — one command starts everything.
7. **pytest suite** — splits, shapes, attack bounds, defences, metrics, API.

---

## 3. Decisions I made (change them if you disagree)

| Decision | Why |
|---|---|
| Keep **TensorFlow/Keras, Python 3.11, 96×96 inputs, GTSRB 43 classes** | Exactly matches the report and course outcomes |
| Add **FastAPI + React** as the "real-world" product, keep **Streamlit** as a thin client | You asked for a real frontend + API + connective nodes; the report and CO6 promise Streamlit, so it must still exist |
| Models output **logits** (no softmax layer) | Needed for temperature scaling and clean FGSM gradients |
| **Normalisation lives inside the model** | ε is then measured in true pixel units (report §IV-B, §IX) |
| ε is an **integer k meaning k/255** in the API/UI | Adversarial image stays exactly on the 8-bit grid, so what the user sees is what the model saw |
| Uploaded images have **no ground truth**, so the attack targets the model's own clean prediction unless the user supplies a true label | Otherwise FGSM has no label to attack |
| Defence **DAE is non-adaptive by default** (attacker doesn't see the DAE); an optional `adaptive` flag attacks through DAE+classifier to *demonstrate its limits* | Honest with the report's own limitations section |
| Train on **Colab/Kaggle GPU**, serve on a laptop CPU | Report target: <2 s per image on a laptop |

---

## 4. Repository layout (target)

```
robustsign/
├─ docs/                      # these 7 md files
├─ configs/config.yaml        # single source of truth for all hyper-parameters
├─ data/
│  ├─ raw/                    # GTSRB downloaded here (git-ignored)
│  └─ processed/              # cached uint8 arrays (git-ignored)
├─ robustsign/                # Python package  (report: data/ models/ attacks/ defences/ evaluation/)
│  ├─ config.py
│  ├─ export.py               # S7: write artifacts/ contract
│  ├─ data/        loader.py split.py preprocess.py augment.py classes.py build_cache.py
│  ├─ models/      base.py m1_dense.py m2_cnn.py m3_mobilenet.py dae.py registry.py
│  ├─ attacks/     base.py fgsm.py
│  ├─ defences/    base.py adv_training.py dae_purifier.py
│  ├─ training/    train_classifier.py train_adv.py train_dae.py callbacks.py
│  ├─ evaluation/  metrics.py calibration.py gradcam.py plots.py pick_best.py run_eval.py report_tables.py
│  └─ services/    artifacts.py inference.py image_io.py
├─ runs/                      # per-run logs (git-ignored)
├─ reports/figures/           # data sanity figures
├─ api/                       # FastAPI app
│  ├─ main.py  deps.py  schemas.py  errors.py
│  └─ routers/  health.py models.py predict.py robustness.py metrics.py samples.py figures.py
├─ app/streamlit_app.py       # report-faithful UI (thin client of the API)
├─ webapp/                    # React + Vite + TypeScript frontend
├─ artifacts/
│  ├─ models/ (m1.keras m2.keras m3.keras m3_at.keras dae.keras)
│  ├─ calibration.json  thresholds.json  signnames.csv
│  ├─ metrics/ figures/ samples/
├─ tests/
├─ scripts/ (download_data.md, make_samples.py, smoke_train.sh)
├─ docker/ (Dockerfile.api, Dockerfile.web, nginx.conf)
├─ docker-compose.yml  Makefile  pyproject.toml  requirements.txt  .env.example  README.md
```

---

## 5. Ground rules for the coding agent (paste into the agent's rules/instructions)

1. Read `docs/00`–`docs/06` before writing code; **the docs are the spec**. If something is ambiguous, pick the simplest option consistent with the docs and note it in `docs/DECISIONS.md`.
2. Work **one phase at a time** (see `06_BUILD_PLAN_PROMPTS.md`). Do not start a phase until the previous phase's acceptance checks pass.
3. All hyper-parameters come from `configs/config.yaml`. No magic numbers in code.
4. Images in code are **float32 in [0, 1]**, shape `(H, W, 3)`, RGB. Never BGR (OpenCV loads BGR — convert immediately).
5. Models take `[0,1]` input and return **logits**. Attacks perturb **raw [0,1] pixels**.
6. Every module has type hints, docstrings, and at least one pytest.
7. Fixed seeds everywhere (`seed: 42`), logged to the run folder.
8. Never commit data, models > 100 MB, or secrets. Add them to `.gitignore`.
9. After each phase run `make test` and report what passed. Do not claim a phase done if tests fail.
10. Never invent results. Metrics come only from `run_eval.py` output files.

---

## 6. Definition of done (demo-ready checklist)

- [ ] `make test` passes
- [ ] `docker compose up` starts `api` (8000), `web` (8080), `streamlit` (8501)
- [ ] Upload a sign photo → see original / attacked / purified side by side in < 2 s on CPU
- [ ] ε slider 0–8 changes the attacked image and (usually) flips the prediction at higher ε
- [ ] Turning on "Adversarial training" and/or "DAE" recovers the correct prediction in most cases
- [ ] Grad-CAM overlay shown for conv models, "not available" shown for M1
- [ ] Calibrated confidence displayed (temperature scaling applied)
- [ ] Results page shows Tables VII–XI from real `metrics/*.json`
- [ ] `report_tables.md` generated and pasted into the report; targets in Table VI compared honestly (met / not met)

---

## 7. Honest reality checks

- **Training needs a GPU to be pleasant.** M3 on CPU works but is slow. Use a free Colab/Kaggle GPU for training, then download `artifacts/`. A `--smoke` mode (tiny subset, 2 epochs) lets you verify the *whole wiring* on a laptop in minutes before real training.
- **Native Windows + TensorFlow ≥ 2.11 has no GPU support.** Use WSL2, Colab, or Kaggle for training.
- **Report numbers must be real.** Do not fill Tables VII–XI by hand; use the generated `report_tables.md`.
- **Your report says the app is Streamlit-only.** After this build, update the report's *Deployment* section to say: FastAPI inference service + React web client + Streamlit client, all in Docker Compose.
