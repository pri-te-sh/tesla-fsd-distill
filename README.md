# tesla-fsd-distill — Tesla-Style 8-Camera Vision Decision Simulator

> Unofficial research experiment inspired by Tesla's 8-camera FSD surround-vision architecture; not affiliated with or endorsed by Tesla, Inc.

Distill multi-camera driving decisions from OpenRouter **`perplexity/pplx-decider-v1.3:free`** (combined with real-world multi-city vehicle telemetry) into a **2.11M-parameter, 4.26 MB ONNX** student that processes **all 8 Tesla-style surround cameras at >115 FPS (~8.5 ms) on CPU** (Mac or Windows via `onnxruntime`).

## Unified 8-Camera Tesla Ring Dataset (1,000 frames, ~136 MB on disk)
All four multi-camera datasets are mapped onto 8 canonical surround cameras (`front_center`, `front_left`, `front_right`, `side_left`, `side_right`, `rear_left`, `rear_right`, `rear_center`):

| Domain | Source | Train | Test |
|---|---|---:|---:|
| **Argoverse 2** | Real US urban (9 cams → 8 canonical) | 200 | 50 |
| **Yaak L2D** | Real European KIA Niro EV (6 cams + CAN gas/brake/steer) | 200 | 50 |
| **OpenScene / nuPlan Mini** | Real nuPlan urban (exact 8-cam ring) | 200 | 50 |
| **CARLA Autopilot** | Simulated multi-camera urban | 200 | 50 |
| **Total** | **4 domains unified** | **800** | **200** |

## 8-Camera CPU Benchmark (200 held-out multi-city test frames)

| Model | Params | Size | Runtime | 8-Cam Latency | GT Steer (5-way) | GT Pedal (3-way) | Teacher Hazard Agree |
|---|---:|---:|---|---:|---:|---:|---:|
| **Teacher:** `perplexity/pplx-decider-v1.3:free` | Cloud | — | OpenRouter API | 325.8 ms | 26.0% | 34.5% | — |
| **Pure Distilled:** `tesla8_distill_fp16.onnx` | 2.11M | **4.26 MB** | `onnxruntime` CPU | **8.13 ms** *(123 FPS)* | 22.5% | 35.0% | **80.5%** |
| **Hybrid:** `tesla8_hybrid_fp16.onnx` | 2.11M | **4.26 MB** | `onnxruntime` CPU | **8.67 ms** *(115 FPS)* | **38.0%** *(73% val)* | **58.5%** *(76% val)* | 76.5% |

Per-domain held-out test accuracy (`tesla8_hybrid_fp16.onnx`):
- **Yaak L2D (European EV CAN):** 50.0% 5-way steer · 62.0% pedal · 80.0% hazard agreement
- **CARLA (unseen town):** 40.0% 5-way steer (+6% vs CARLA-only!) · 76.0% pedal · 94.0% hazard agreement
- **OpenScene / nuPlan:** 38.0% 5-way steer · 54.0% pedal · 70.0% hazard agreement
- **Argoverse 2 (US urban):** 26.0% 5-way steer · 42.0% pedal · 62.0% hazard agreement

## Running Locally (Mac or Windows)

```bash
# Install environment (Python 3.12 via uv)
uv sync --python 3.12

# Launch the interactive 8-camera Tesla-style simulator
uv run streamlit run src/autopilot/app.py --server.port 8502
```

### Reproducing the Data & Training Pipeline
```bash
# 1. Fetch each dataset (all zero-login, compact resized JPEGs)
uv run python -m autopilot.step1_prepare_data      # CARLA (250 frames)
uv run python -m autopilot.step1_prepare_av2       # Argoverse 2 (250 frames)
uv run python -m autopilot.step1_prepare_yaak      # Yaak L2D (250 frames)
uv run python -m autopilot.step1_prepare_openscene # OpenScene / nuPlan Mini (250 frames)
uv run python -m autopilot.step1_unify_datasets    # Merge onto canonical 8-cam ring

# 2. Label via OpenRouter Decisions API (set OPENROUTER_API_KEY in .env)
uv run python -m autopilot.step2_label_8cam

# 3. Train & export FP16-weight ONNX students
uv run python -m autopilot.step3_train_8cam --gt-alpha 0.0 --out-checkpoint artifacts/tesla8/tesla8_distill.pt
uv run python -m autopilot.step4_export_8cam --checkpoint artifacts/tesla8/tesla8_distill.pt --prefix tesla8_distill
uv run python -m autopilot.step3_train_8cam --gt-alpha 0.85 --out-checkpoint artifacts/tesla8/tesla8_hybrid.pt
uv run python -m autopilot.step4_export_8cam --checkpoint artifacts/tesla8/tesla8_hybrid.pt --prefix tesla8_hybrid
```
