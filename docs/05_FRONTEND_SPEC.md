# 05 — Frontend Specification

Two clients of the same API (`04_API_SPEC.md`):
1. **React web app** (`webapp/`) — the showpiece.
2. **Streamlit app** (`app/streamlit_app.py`) — report-faithful, minimal (CO6).

---

## A. React web app

### A1. Setup
- Vite + React 18 + TypeScript (strict), Tailwind, React Router, TanStack Query, Recharts, lucide-react.
- `vite.config.ts`: dev server `:5173`, proxy `/api` → `http://localhost:8000`.
- `VITE_API_BASE` defaults to `/api`.
- Types in `src/api/types.ts` **mirror the Pydantic models exactly** (copy from `04_API_SPEC.md`). Never use `any`.

### A2. Pages / routes

| Route | Page | Purpose |
|---|---|---|
| `/` | **Playground** | The main demo (upload → attack → defend → explain) |
| `/lab` | **Robustness Lab** | Per-image ε sweep chart + compare defence configs side by side |
| `/results` | **Results** | Real evaluation numbers: Tables VII–XI as charts/tables |
| `/about` | **About** | Pipeline diagram, how it works, limitations & ethics, report abstract |

Top nav: logo "RobustSign", links, theme toggle (light/dark), API status dot (from `/api/health`: green ok / amber degraded / red unreachable).

### A3. Playground layout (desktop ≥ 1024 px: 2 columns; mobile: stacked)

```
┌───────────────────────────── Header / nav ──────────────────────────────┐
│ ┌─ Controls (left, 340px) ─┐ ┌──────────── Results (right) ───────────┐ │
│ │ 1 Image                  │ │  [ Original ] [ Attacked ] [ Purified ] │ │
│ │  dropzone + sample strip │ │   384px each, labels + top-1 chip       │ │
│ │ 2 Model  [select]        │ │  ε badge · "Prediction flipped" badge   │ │
│ │ 3 Attack strength ε      │ │ ─────────────────────────────────────── │ │
│ │  slider 0..8  (k/255)    │ │  Top-3 predictions (3 stages, bars)     │ │
│ │ 4 Defences               │ │ ─────────────────────────────────────── │ │
│ │  ☐ Adversarial training  │ │  Grad-CAM overlay  │ Perturbation map   │ │
│ │  ☐ Denoising autoencoder │ │ ─────────────────────────────────────── │ │
│ │ 5 True label (optional)  │ │  Timings · calibration note · warnings  │ │
│ │ [ Run ]  [ Reset ]       │ └─────────────────────────────────────────┘ │
│ └──────────────────────────┘                                              │
└──────────────────────────────────────────────────────────────────────────┘
```

**Interaction rules**
- Sample gallery (from `/api/samples`) is shown directly under the dropzone — one click loads a sample (works with zero uploads, great for demos).
- Changing ε, model or defences **auto-reruns** (debounced 300 ms) once an image is selected; also a manual **Run** button. Cancel in-flight request on change (AbortController / React Query `signal`).
- Selecting **Adversarial training** forces the model select to show "M3 – Adversarially trained (best model)" and disables other models with a tooltip.
- Models with `available:false` are disabled with tooltip "Not trained yet".
- ε slider: integer ticks 0–8, label `ε = k/255`; show approximate % of full pixel range.
- Image preview shows size/type; client-side reject > 5 MB or non-image before upload.
- Result images are shown **pixelated** (`image-rendering: pixelated`) — they're 96 px upscaled.
- **Compare mode toggle:** keep previous result pinned on the left for before/after.

**Result cards**
- *Original / Attacked / Purified:* image, caption, top-1 label + calibrated confidence chip. Attacked hidden when ε=0; Purified hidden unless DAE on.
- **Flip banner** (top of results):
  - attack changed prediction and defence restored → green: "Attack fooled the model, defence restored it."
  - attack changed, not restored → red: "Prediction changed from *Stop* to *Yield* at ε=4/255."
  - no change → neutral: "Model resisted this attack strength."
- **Top-3 bars:** 3 small horizontal bar groups: Clean | Attacked | Final. Highlight rows whose class changed.
- **Grad-CAM:** overlay image + short caption "Where the model looked (for the final input)". For M1: muted card "Grad-CAM isn't available for the dense model (no conv layers)."
- **Perturbation map:** amplified noise image with caption "Amplified perturbation (max ±ε)".
- **Purifier badge** (when DAE): `MSE 0.0021 · SSIM 0.93`; amber "Suspicious input" chip when `suspicious`, with tooltip "Reconstruction error above the 95th percentile of clean images. A heuristic warning, not a guarantee."
- **Timings accordion:** decode / attack / purify / classify / gradcam / total ms; a green check if total < 2000 ms (Table VI target).
- **Calibration note:** "Confidence is temperature-scaled (T = 1.01)."
- **Disclaimer footer:** "Academic prototype — not for real vehicles."

### A4. Robustness Lab (`/lab`)
- Same image picker (shared component), model + defence selection.
- Calls `POST /api/robustness-curve`; line chart:
  - X: ε (0–8 /255); Y: probability of the **target class** (0–1)
  - Marker where top-1 first changes (`first_flip_epsilon_255`)
  - Table under chart: ε → top-1 label + prob
- **Compare configs button:** runs the curve for 4 configs (none, adv_training, dae, both) in parallel and overlays 4 lines — the single most convincing demo chart.
- Global curve from `/api/metrics` (accuracy vs ε for M1/M2/M3) shown beneath as "Across the whole test set".

### A5. Results page (`/results`)
Loads `/api/metrics`. If 404 `METRICS_NOT_READY`: friendly empty state "Run `make eval` to generate results."
Sections:
1. **Headline cards:** best clean accuracy, accuracy at ε=4 before/after defence, ECE before/after, response time p50. Each with ✓/✗ target badge from `summary.targets`.
2. **Table VII** — Clean performance (table).
3. **Table IX** — Accuracy under FGSM (line chart, one line per model + table toggle).
4. **Table X** — Defence effect (grouped bar chart: configs × ε).
5. **Table XI** — Calibration (before/after ECE, T) + reliability diagram image if present.
6. **Table VIII** — Five weakest classes.
7. **Confusion matrix** image (click to zoom) and **Grad-CAM figures** gallery.
8. Button "Copy as Markdown" for each table (matches `report_tables.md` formatting).

### A6. About page
Static content: 7-stage pipeline diagram (SVG built from the Mermaid flow in `02`), one paragraph per defence, limitations (FGSM is weak; DAE can be bypassed by adaptive attackers; digital-only; GTSRB only), ethics note from the report, links to GitHub/report.

### A7. Folder structure
```
webapp/
├─ index.html  vite.config.ts  tailwind.config.ts  tsconfig.json  package.json
└─ src/
   ├─ main.tsx  App.tsx  routes.tsx  index.css
   ├─ api/        client.ts  types.ts  hooks.ts          # fetch wrappers + React Query hooks
   ├─ components/ Layout.tsx NavBar.tsx StatusDot.tsx ThemeToggle.tsx
   │              ImagePicker.tsx SampleGallery.tsx ModelSelect.tsx EpsilonSlider.tsx
   │              DefenceToggles.tsx ResultCard.tsx FlipBanner.tsx Top3Bars.tsx
   │              GradcamCard.tsx PerturbationCard.tsx PurifierBadge.tsx TimingsPanel.tsx
   │              ErrorState.tsx EmptyState.tsx Skeleton.tsx CopyMarkdownButton.tsx
   ├─ pages/      Playground.tsx Lab.tsx Results.tsx About.tsx
   ├─ state/      usePlaygroundForm.ts                  # form state + debounced run
   └─ lib/        format.ts (pct, ms), mdTable.ts, constants.ts
```

### A8. API client contract (`src/api/client.ts`)
```ts
export async function predict(p: PredictParams, signal?: AbortSignal): Promise<PredictResponse>
//  builds FormData(image|sample_id, model, epsilon_255, defences, gradcam, true_label)
export const getHealth, getModels, getClasses, getSamples, getMetrics, getCurve
// every function: throws ApiError {status, code, message} parsed from the error shape
```
Hooks: `useHealth` (refetch 15 s), `useModels`, `useSamples`, `useMetrics` (staleTime ∞), `usePredict` (`useMutation`), `useCurve`.

### A9. States to handle explicitly (each needs a visible UI)
Loading skeletons · API unreachable (banner with retry) · model unavailable · upload too large / wrong type · server validation error (show `message`) · empty results (no image chosen) · metrics not ready.

### A10. Design direction
**Concept:** a calm "instrument panel" — a lab bench for inspecting a classifier, not a flashy AI toy.
- **Palette (CSS variables / Tailwind tokens):** background `#0B1220` (dark) / `#F7F8FA` (light); surface `#111A2E` / `#FFFFFF`; border `#1F2A44` / `#E4E7EC`; text `#E6EAF2` / `#101828`; muted `#8B97B1` / `#667085`; **accent (signal blue)** `#3B82F6`; **safe** `#22C55E`; **warning** `#F59E0B`; **danger** `#EF4444`. Semantic colours only for outcome states (flipped/restored/suspicious).
- **Type:** Inter (UI) + JetBrains Mono for numbers (ε, probabilities, timings). Tabular numerals.
- **Shape:** 12 px radius cards, 1 px borders, no heavy shadows; 8-pt spacing grid.
- **Motion:** 150 ms fades for result swaps; skeleton shimmer; respect `prefers-reduced-motion`.
- **Accessibility:** WCAG AA contrast; all images have `alt`; focus rings; slider keyboard-operable; colour is never the only signal (icons + text on banners).
- **Responsive:** single column < 1024 px; images wrap; chart heights shrink.

### A11. Frontend tests (Vitest + RTL)
- `EpsilonSlider` emits integers 0–8.
- `Playground` shows flip banner for a mocked flipped response; hides Attacked card when ε=0.
- `ImagePicker` rejects >5 MB / non-image.
- `Results` renders empty state on 404 `METRICS_NOT_READY`.
- `mdTable` output matches expected Markdown.
- Mock the API with `msw` (or `vi.fn()` on `fetch`).

---

## B. Streamlit app (`app/streamlit_app.py`)

A thin client of the API (reads `API_URL`). ~150 lines. Matches report §IV-H exactly.

**Sidebar:** model select (from `/api/models`), ε slider 0–8, checkboxes for defences, Grad-CAM toggle, optional true-label select (from `/api/classes`), sample picker.
**Main:** file uploader (or chosen sample) → on **Run**:
- `st.columns(3)`: Original | Adversarial | Purified (decode base64 data-URI → `st.image`), with top-1 caption.
- `st.progress`-style bars for top-3 (clean / attacked / final).
- Grad-CAM image, timings in an `st.expander`, purifier MSE/SSIM + suspicious warning (`st.warning`).
- `st.error` showing the API error `message` for any failure; `st.spinner` while waiting.
- Cache `/api/models` and `/api/classes` with `st.cache_data`.

---

## C. Demo script (5 minutes)

1. **Open `/`** → click sample "Stop" → M3, ε=0 → "Stop 98 %".
2. Drag ε to 2 → confidence drops; to 4 → prediction flips (red banner). Show **perturbation map**: "invisible to a person".
3. Toggle **Denoising autoencoder** → purified image, prediction restored.
4. Toggle **Adversarial training** → model switches to `m3_at`; keep ε=4 → still correct.
5. Show **Grad-CAM** clean vs attacked (use Compare mode) → attention drifts off the sign.
6. `/lab` → **Compare configs** → 4-line chart; point out first-flip ε per defence.
7. `/results` → the real tables, ✓/✗ against report targets; mention honest limitations (FGSM only; DAE bypassable).
8. Open Streamlit `:8501` → same flow, "this is the course-mandated UI".
