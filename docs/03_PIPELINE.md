# 03 — The ML Pipeline (7 stages)

Maps to report §IV (Fig. 2). Each stage is a separate module/CLI with declared inputs, outputs and acceptance checks. Run via `make` targets (see `06`).

```
S1 Ingest+Split → S2 Preprocess+Cache → S3 Train M1/M2/M3 → S4 FGSM eval
                                              ├→ S5a Adversarial training
                                              └→ S5b Denoising autoencoder
                                                      → S6 Calibrate+Explain+Final eval → S7 Export artifacts
```

(The report's text names five stages; Fig. 2 shows seven. This pack uses the seven-stage version, which refines the five.)

---

## Config — `configs/config.yaml` (single source of truth)

```yaml
seed: 42
data:
  raw_dir: data/raw
  processed_dir: data/processed
  image_size: 96
  val_fraction: 0.20            # by TRACK
  num_classes: 43
augment:
  rotation_deg: 10
  zoom: 0.10
  translate: 0.05
  brightness: 0.20              # +/- additive, in [0,1] units
  contrast: 0.20
  horizontal_flip: false        # NEVER true (turn-left vs turn-right)
train:
  batch_size: 64
  mixed_precision: false        # true on GPU
  m1: {lr: 1.0e-3, epochs: 20, dropout: 0.4}
  m2: {lr: 1.0e-3, epochs: 25, dropout: 0.3}
  m3: {lr_head: 1.0e-3, epochs_head: 10, lr_ft: 1.0e-4, epochs_ft: 15,
       unfreeze_from: block_13_expand, label_smoothing: 0.1, head_dropout: 0.2}
  early_stopping: {monitor: val_macro_f1, patience: 5}
attack:
  eps_eval: [0, 1, 2, 4, 8]     # in units of 1/255
adv_training:
  eps_max: 8                    # eps ~ U(0, 8/255)
  epochs: 10
  lr: 1.0e-4
  init_from: best_clean         # start from best clean checkpoint
dae:
  lr: 1.0e-3
  epochs: 30
  gaussian_sigma_max: 0.10
  adv_fraction: 0.5             # share of FGSM-corrupted samples in each batch
  adv_eps_max: 8
  threshold_percentile: 95
calibration:
  ece_bins: 15
gradcam:
  m2_layer: auto                # last Conv/ReLU before GAP
  m3_layer: out_relu            # try block_12_add if heatmap too coarse (3x3 at 96px)
smoke:
  per_class_images: 40
  epochs: 2
```

---

## S1 — Ingest & track-level split

**Goal:** list every image with class, **track id**, and ROI; split train/val **by track** (report §III, Fig. 1).

**Input:** `data/raw/` in one of two layouts (the loader must auto-detect and raise a clear error otherwise):

| Layout | Train | Test |
|---|---|---|
| **A — Official (INI)** | `GTSRB/Final_Training/Images/<00000..00042>/<cls>_<track>_<frame>.ppm` + per-class CSV `GT-<cls>.csv` (`;` separated: `Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId`) | `GTSRB/Final_Test/Images/*.ppm` + `GT-final_test.csv` (same columns, `;`) |
| **B — Kaggle mirror** | `Train/<cls>/<cls>_<track>_<frame>.png` (or similar) + `Train.csv` (`Width,Height,Roi.X1,Roi.Y1,Roi.X2,Roi.Y2,ClassId,Path`) | `Test/*.png` + `Test.csv` |

**Track id:** parsed from filename — the middle number in `<class>_<track>_<frame>` (e.g. `00007_00012_00019.ppm` → class 7, track 12, frame 19). Key = `f"{class}_{track}"`.

**Split algorithm (`data/split.py`):** per class: shuffle that class's tracks with `seed`, assign `max(1, round(0.2·n_tracks))` tracks to validation. (Per-class stratification protects the smallest classes, which have only ~7 tracks.)

**Outputs:** `data/processed/index_train.csv`, `index_val.csv`, `index_test.csv` (columns: `path,class_id,track_key,x1,y1,x2,y2`).

**Acceptance checks (also pytest):**
- `set(train.track_key) ∩ set(val.track_key) == ∅`
- every class appears in both train and val
- val ≈ 20 % of train (±3 %)
- counts printed → fill **Table I** (Train/Validation/Test image counts)
- Test ≈ 12,630 images

---

## S2 — Preprocessing & caching

**Per image** (`data/preprocess.py`):
1. Load with OpenCV → **convert BGR→RGB**.
2. Crop to ROI (clip to image bounds).
3. Resize to 96×96 with `cv2.INTER_AREA` (downscale) / `INTER_LINEAR` (upscale). Aspect distortion is acceptable (signs ≈ square).
4. Keep as **uint8** on disk.

**Cache:** `data/processed/{train,val,test}.npz` with `X (N,96,96,3) uint8`, `y (N,) int16`, `track (N,) str`. Approx 1.1 GB train + 0.35 GB test uncached-in-RAM — fine; if RAM is tight use `np.load(mmap_mode='r')` on `.npy` files instead of `.npz`.

**Model input conversion:** `x = X.astype(float32)/255` → `[0,1]`. **No mean/std here.** Backbone-specific scaling is the model's first layer (so attacks work in true pixel space).

**Class weights:** `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` on train labels. Applied as **per-sample weights** produced inside the `tf.data` pipeline: `(x, y_onehot, w)`. (Do not rely on `class_weight=` with one-hot labels.)

**Augmentation (train only, in `tf.data`, `data/augment.py`):** random rotation ±10°, zoom ±10 %, translation ±5 %, brightness ±0.2, contrast ±0.2, then `clip(0,1)`. **No flips.** Val/test: no augmentation.

**Dataset builder:** `make_dataset(X, y, weights, batch, shuffle, augment)` → `tf.data.Dataset` with `prefetch(AUTOTUNE)`.

**Acceptance checks:**
- cached arrays have shape `(N,96,96,3)`, dtype `uint8`, labels in `[0,42]`
- test saves `reports/figures/samples_grid.png` (visual sanity: 16 images, correct colours — a blue stop sign would mean BGR/RGB bug)
- augmentation test: output in `[0,1]`, same shape, no flip (compare a left-arrow sign class 34 never becomes class 33-like)

---

## S3 — Train the three classifiers

All models: input `(96,96,3)` float `[0,1]`, **output logits `(43)`** (final `Dense(43)` with no activation; if mixed precision, `dtype="float32"` on this layer). Loss uses `from_logits=True`.

### M1 — Dense baseline
`Input → Flatten → Dense(512,ReLU) → Dropout(0.4) → Dense(256,ReLU) → Dropout(0.4) → Dense(43)`

### M2 — Custom CNN
```
Input
Conv(32,3,same)→BN→ReLU→MaxPool(2)       # 48x48
Conv(64,3,same)→BN→ReLU→MaxPool(2)       # 24x24
Conv(128,3,same)→BN→ReLU→MaxPool(2)      # 12x12   ← Grad-CAM layer = this block's ReLU
GlobalAveragePooling2D
Dense(128,ReLU)→Dropout(0.3)→Dense(43)
```
(If M2 misses the 95 % target, double the convs per block — document the change.)

### M3 — MobileNetV2 transfer learning
```
Input → Rescaling(scale=2, offset=-1)          # [0,1] → [-1,1] = MobileNetV2 preprocess
      → MobileNetV2(input 96×96×3, alpha=1.0, include_top=False, weights="imagenet")
      → GlobalAveragePooling2D → Dropout(0.2) → Dense(43)
```
- **Phase A (head):** base frozen, `lr=1e-3`, ≤10 epochs.
- **Phase B (fine-tune):** unfreeze layers from `block_13_expand` upward; **keep all BatchNorm layers frozen** (`trainable=False`); `lr=1e-4`, ≤15 epochs.
- Label smoothing 0.1 (M3 only).

### Training recipe (all)
- Adam; batch 64; seed fixed; class-weighted samples.
- Loss: `CategoricalCrossentropy(from_logits=True, label_smoothing=…)` with one-hot labels.
- **Callback `MacroF1Checkpoint`:** after every epoch compute macro-F1 on the full validation set (sklearn), save the best weights to `artifacts/models/<name>.keras`, stop after 5 epochs without improvement, restore best.
- Logs: `runs/<name>/<timestamp>/{config.yaml,history.csv,metrics.json,curves.png}` (loss/acc curves — required by the report).
- Mixed precision optional (`train.mixed_precision`).

**Outputs:** `m1.keras`, `m2.keras`, `m3.keras`, run folders.

**Acceptance (Table VI targets — report honestly, do not tune on test):**
M3 ≥ 97 %, M2 ≥ 95 %, M1 clearly lower. If a target is missed, record it as *not met* in the report.

**Smoke mode:** `python -m robustsign.training.train_classifier --model m2 --smoke` uses `smoke.per_class_images` per class and `smoke.epochs`; must finish in minutes on CPU and produce a loadable `.keras` — used to prove the wiring end-to-end.

**Best model:** after S4/E1, `evaluation/pick_best.py` writes `artifacts/best_model.json` (highest val macro-F1; expected `m3`).

---

## S4 — FGSM attack & evaluation (E2)

```python
def fgsm(model, x, y, eps):            # x float32 in [0,1]; y int labels; eps float (k/255)
    x = tf.convert_to_tensor(x)
    with tf.GradientTape() as t:
        t.watch(x)
        logits = model(x, training=False)
        loss = tf.keras.losses.sparse_categorical_crossentropy(y, logits, from_logits=True)  # NO label smoothing
    g = t.gradient(loss, x)
    x_adv = x + eps * tf.sign(g)
    return tf.clip_by_value(x_adv, 0.0, 1.0)
```

Rules:
- `training=False` always (BN/dropout in inference mode).
- ε ∈ `{0,1,2,4,8}/255` for evaluation (E2), `k/255` from the API.
- Guarantees to unit-test: `max|x_adv − x| ≤ eps + 1e-6` and `0 ≤ x_adv ≤ 1`; loss(x_adv) ≥ loss(x) on average.
- **8-bit grid:** since `x = uint8/255` and `eps = k/255`, `x_adv·255` is integral → quantising to PNG loses nothing. Test this (`np.allclose(x_adv*255, np.round(x_adv*255))`).
- Zero-gradient case: `tf.sign(0)=0` → no perturbation for that pixel; acceptable, note in docs.

**Evaluate:** for each model M1–M3 on the **test set** and each ε: accuracy, macro-F1, **attack success rate** = `|correct_clean ∧ wrong_adv| / |correct_clean|`.
Output `metrics/fgsm.json`:
```json
{"m1":{"0":0.91,"1":0.6,"2":0.4,"4":0.2,"8":0.1}, "m2":{…}, "m3":{…}, "attack_success_rate":{"m3":{"1":…}}}
```
(keys = integer k; values = accuracy in [0,1]) → **Table IX**.

---

## S5a — Defence 1: FGSM adversarial training (E3)

Applied to the **best** model, initialised from its best clean checkpoint (`init_from: best_clean`).

Custom train step (`defences/adv_training.py`, `training/train_adv.py`), per batch `(x, y, w)`:
1. Draw `eps ~ U(0, 8/255)` (one ε per batch is fine; per-sample is better — choose per-sample if cheap).
2. `x_adv = fgsm(model, x, y, eps)` (inference mode, so BN stats aren't polluted by the attack pass).
3. `loss = 0.5·(CE(model(x)) + CE(model(x_adv)))`, class weights applied; one optimiser step (training mode).
4. Validation each epoch: clean macro-F1 **and** accuracy at ε=4/255 on val. Checkpoint on the **average** of the two (so the model doesn't just give up clean accuracy). Record the weighting rule in the run log.

Keep BN layers frozen for M3. `lr=1e-4`, ≤10 epochs. Output `m3_at.keras`.

**Evaluate:** clean + ε∈{2,4,8} → feeds **Table X** row "+ Adversarial training". Targets: ε=4 accuracy clearly above undefended; clean loss ≤ a few points.

> Known caveat to state in the report: single-step FGSM adversarial training can suffer **catastrophic overfitting / gradient masking** — robustness to FGSM may look high while a stronger attack (PGD) would break it. PGD is future work per the report; optionally add a *stretch* PGD-10 evaluation-only attack to expose this.

---

## S5b — Defence 2: Denoising autoencoder (E4)

```
Encoder: Conv(32,3,s2,same,ReLU) → Conv(64,3,s2,same,ReLU) → Conv(128,3,s2,same,ReLU)    # 96→48→24→12
Decoder: ConvT(64,3,s2,same,ReLU) → ConvT(32,3,s2,same,ReLU) → ConvT(3,3,s2,same,sigmoid) # 12→24→48→96
```
- **Training corruption (per batch):** 50 % Gaussian noise (σ ~ U(0, 0.10)), 50 % FGSM examples against the **best clean classifier** (ε ~ U(0, 8/255)). Target = the clean image. Loss MSE, Adam 1e-3, ≤30 epochs, batch 64, early stop on val MSE.
- **Inference (`DAEPurifier.purify`):** returns `x_pure`, `mse = mean((x_in − x_pure)²)`, `ssim = tf.image.ssim(x_in, x_pure, 1.0)`.
- **Suspicion threshold:** compute `mse` of the DAE on **clean validation** images; `thresholds.json: dae_mse_p95` (95th percentile) and `p99`. At inference, `suspicious = mse > p95`. (State plainly in UI/report: heuristic warning, not a guarantee.)
- Classifier is **not retrained** on purified images in the baseline pipeline (optional stretch: fine-tune head on DAE outputs).

**Evaluate (Table X rows "+ DAE" and "+ Both"):** attack is generated against the classifier **without the DAE** (non-adaptive), then purified, then classified. Also report mean PSNR/SSIM of reconstructions. **Stretch:** adaptive attack through `classifier∘DAE` to show the DAE can be bypassed (supports report §X).

---

## S6 — Calibration, explanation, final evaluation (E1, E5, E6)

### Temperature scaling (`evaluation/calibration.py`) — E5
- Collect **validation logits** for each model.
- Fit scalar `T>0` minimising NLL of `softmax(logits/T)` (optimise `log T` with `scipy.optimize.minimize_scalar` or L-BFGS).
- **ECE** with 15 equal-width confidence bins before and after; also reliability diagram `figures/reliability_<model>.png`.
- Save `calibration.json` (`T` per model) and `metrics/calibration.json` (ECE before/after, T) → **Table XI**.
- Serving always uses `softmax(logits / T)`.
- Fit T only on **validation**, report ECE on **test**.

### Grad-CAM (`evaluation/gradcam.py`) — E6
- Per conv model expose `gradcam_model() → Model(inputs, [conv_feature_maps, logits])`.
- `heatmap = ReLU(Σ_k mean_{h,w}(∂logit_c/∂A_k) · A_k)`, normalised to [0,1], bilinear-upsampled to 96×96, overlaid with a JET-like colormap at α≈0.4.
- **Pitfalls:** (1) MobileNetV2 inside a Functional model is a *nested layer* — you must build the grad model from the inner base's input/outputs (or a flattened model), not `model.get_layer('out_relu')`. Add a unit test that gradients are non-None and heatmap shape matches. (2) At 96 px, `out_relu` is only **3×3** → blocky maps; fall back to `block_12_add` (6×6) via config if needed. (3) M1 has no conv layers → return `None`.
- Class used: the model's predicted class on the (possibly attacked/purified) input.
- Figures for report **Fig. 6**: 3 clean images + their ε=4/255 adversarial versions with overlays → `figures/gradcam_*.png`.

### Final evaluation (`evaluation/run_eval.py`) — E1–E6
Run once all artifacts exist; **test set touched only here**.

| Output file | Content | Report table |
|---|---|---|
| `metrics/clean.json` | per model: accuracy, macro-P, macro-R, macro-F1, params, inference ms/img (median of 200 single-image CPU runs) | **VII** |
| `metrics/per_class.json` | best model: P, R, F1, support per class; five weakest by F1 with most-confused class | **VIII** |
| `metrics/fgsm.json` | accuracy per model per ε, attack success rate | **IX** |
| `metrics/defences.json` | best model: none / +AT / +DAE / +both × clean, ε=2,4,8 | **X** |
| `metrics/calibration.json` | ECE before/after, T | **XI** |
| `metrics/confusion_matrix.png` | 43×43 (best model) | Fig. |
| `metrics/summary.json` | headline numbers + **target pass/fail** for every Table VI row | abstract sentence |
| `figures/*` | curves, Grad-CAM, reliability | figs |
| `report_tables.md` | Markdown tables pre-filled for Tables I, VII–XI | copy into the report |

`summary.json` shape:
```json
{"best_model":"m3","clean_accuracy":{"m1":0.0,"m2":0.0,"m3":0.0},
 "fgsm_4_255":{"undefended":0.0,"adv_training":0.0,"dae":0.0,"both":0.0},
 "targets":[{"name":"M3 clean accuracy","target":">=0.97","value":0.0,"met":true}],
 "app_response_ms_p50":0}
```

---

## S7 — Export artifacts for serving

`robustsign/export.py` (also `make export`):
1. Copy final `.keras` files to `artifacts/models/` with fixed names.
2. Write `calibration.json`, `thresholds.json`, `best_model.json`, `signnames.csv`.
3. `scripts/make_samples.py`: pick ~24 test images (mix of classes; include some the best model gets right) → `artifacts/samples/*.png` + `index.json` `[{id, file, class_id, class_name}]`.
4. Verify: load every model, run a dummy predict, assert output shape `(1,43)`; assert `calibration.json` has a key for every model; print a table. Non-zero exit if anything missing.

**Contract check:** `pytest tests/test_artifacts_contract.py` — loads `artifacts/` exactly as the API will.

---

## Metric definitions (report eqs. 3–8)

Precision = TP/(TP+FP); Recall = TP/(TP+FN); F1 = 2PR/(P+R); macro = unweighted mean over the 43 classes (use `zero_division=0`); Accuracy = correct/total; ASR = (correct-clean ∧ wrong-adv)/correct-clean; ECE = Σ_b (n_b/N)·|acc_b − conf_b|.

## Appendix A — `signnames.csv` (43 classes)

```
ClassId,SignName
0,Speed limit (20km/h)
1,Speed limit (30km/h)
2,Speed limit (50km/h)
3,Speed limit (60km/h)
4,Speed limit (70km/h)
5,Speed limit (80km/h)
6,End of speed limit (80km/h)
7,Speed limit (100km/h)
8,Speed limit (120km/h)
9,No passing
10,No passing for vehicles over 3.5 metric tons
11,Right-of-way at the next intersection
12,Priority road
13,Yield
14,Stop
15,No vehicles
16,Vehicles over 3.5 metric tons prohibited
17,No entry
18,General caution
19,Dangerous curve to the left
20,Dangerous curve to the right
21,Double curve
22,Bumpy road
23,Slippery road
24,Road narrows on the right
25,Road work
26,Traffic signals
27,Pedestrians
28,Children crossing
29,Bicycles crossing
30,Beware of ice/snow
31,Wild animals crossing
32,End of all speed and passing limits
33,Turn right ahead
34,Turn left ahead
35,Ahead only
36,Go straight or right
37,Go straight or left
38,Keep right
39,Keep left
40,Roundabout mandatory
41,End of no passing
42,End of no passing by vehicles over 3.5 metric tons
```

## Appendix B — Unit tests owned by this pipeline

| Test | Asserts |
|---|---|
| `test_split_no_leak` | no shared `track_key` across train/val; all classes in both |
| `test_preprocess_rgb` | known red-pixel image stays red after load→preprocess (RGB order) |
| `test_model_shapes` | every model: `(2,96,96,3)` → `(2,43)`, float32 |
| `test_models_output_logits` | outputs are not already softmax-normalised (rows don't all sum to 1) |
| `test_fgsm_bounds` | `‖x_adv−x‖∞ ≤ ε`, range `[0,1]`, grid-aligned for integer k |
| `test_fgsm_raises_loss` | mean loss increases on a small trained/overfit model |
| `test_dae_shapes_and_range` | in/out `(N,96,96,3)`, output in `[0,1]` |
| `test_metrics_known` | macro-F1/ECE on hand-computed toy cases |
| `test_temperature_fit` | on synthetic over-confident logits, `T>1` and ECE drops |
| `test_gradcam_shape` | heatmap `(96,96)` in `[0,1]` for M2/M3; `None` for M1 |
| `test_artifacts_contract` | every artifact the API needs exists and loads |
