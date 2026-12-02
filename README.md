<p align="center">
  <img src="docs/assets/hero_logo.jpg" alt="tesla-fsd-distill — 8-Camera Surround Vision Distillation" width="100%" />
</p>

<h3 align="center">
  Distilling Multi-Camera Vision-Language Driving Decisions into a 4.26 MB, &gt;115 FPS CPU Model — Tested Closed-Loop in a 3D Godot NYC Simulator
</h3>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX_Runtime-CPU_>115_FPS-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime >115 FPS" /></a>
  <a href="https://godotengine.org/"><img src="https://img.shields.io/badge/Godot-4.7_Simulator-478CBF?logo=godotengine&logoColor=white" alt="Godot 4.7" /></a>
  <a href="#2-student-architecture--fp16-onnx-compression"><img src="https://img.shields.io/badge/FP16_ONNX-4.26_MB_(2.11M_params)-10B981" alt="4.26 MB FP16 ONNX" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_(Code)_%2F_CC--BY--NC--SA--4.0_(Weights)-6366F1" alt="License" /></a>
</p>

> [!NOTE]
> **Unofficial Research Experiment:** This project is an independent open-source study inspired by Tesla's 8-camera surround-vision FSD architecture. It is not affiliated with, endorsed by, or connected to Tesla, Inc.

---

<h2 align="center">Live Closed-Loop Autopilot Demo (CPU ONNX in Godot 4.7 NYC)</h2>

<p align="center">
  <img src="docs/assets/autopilot_demo.gif" alt="Live closed-loop Autopilot driving Tesla Model Y Juniper in Godot 4.7 NYC Manhattan using 4.26 MB ONNX model" width="100%" />
</p>
<p align="center">
  <em>Closed-loop Autopilot running <code>tesla8_distill_fp16.onnx</code> (~8 ms CPU inference, ~16–25 ms end-to-end HTTP) inside the infinite-streaming Godot 4.7 NYC Manhattan simulator with a live 9-camera HW4 vision wall, 6-DOF IMU dynamics HUD, and a dual-model local Ollama AI City Director.</em>
</p>

---

## Why This Experiment?

Modern Vision-Language and Decision Models (VLMs) can reason about complex multi-camera driving scenes zero-shot—identifying pedestrians, cut-ins, blocked lanes, and traffic risk—but cloud inference at **~325 ms per frame (~3 Hz)** is far too slow and network-dependent for real-time closed-loop vehicle control.

This repository explores a core research question:

> **Can we distill structured, probabilistic driving judgments from a cloud Decision Model—combined with real-world multi-city vehicle telemetry—into a tiny 2.11M-parameter (4.26 MB) neural network that ingests all 8 surround cameras at >115 FPS on a standard laptop CPU, and test it closed-loop inside a 3D physics driving world?**

### Headline Results

| Metric | Cloud Decision Teacher | Pure Distilled Student ($\alpha = 0.0$) | Hybrid Student ($\alpha = 0.85$) |
| :--- | :---: | :---: | :---: |
| **Model / Runtime** | `perplexity/pplx-decider-v1.3:free` | `tesla8_distill_fp16.onnx` (CPU) | `tesla8_hybrid_fp16.onnx` (CPU) |
| **Parameters / Footprint** | Cloud API | **2,111,279** (**4.26 MB**) | **2,111,279** (**4.26 MB**) |
| **8-Camera Latency (Median)** | 325.8 ms | **8.13 ms** *(123.0 FPS)* | **8.67 ms** *(115.4 FPS)* |
| **Speedup vs. Teacher** | 1.0× | **40.1× faster** | **37.6× faster** |
| **Teacher Hazard Agreement** | — | **80.5%** | **76.5%** |
| **Held-Out GT Steer (5-way)** | 26.0% | 22.5% | **38.0%** *(50.0% on real EV CAN)* |
| **Held-Out GT Pedal (3-way)** | 34.5% | 35.0% | **58.5%** *(76.0% on CARLA)* |

---

## System Architecture

The project spans two tightly coupled halves: an **offline multi-domain distillation pipeline** that compresses a cloud/local Decision VLM into an 8-camera ONNX student, and an **online closed-loop 3D Godot simulator** where that distilled model drives a physics-accurate vehicle through an AI-directed New York City.

```mermaid
flowchart LR
    subgraph OFFLINE["1. Offline Multi-Domain Distillation Pipeline"]
        direction TB
        DS["4 Multi-Camera Datasets<br/>Argoverse 2 · Yaak L2D<br/>OpenScene/nuPlan · CARLA<br/>(1,000 synced frames)"]
        RING["Canonical 8-Cam Ring<br/>front_center/left/right · side_left/right<br/>rear_left/right/center"]
        TEACHER["Decision VLM Teacher<br/>OpenRouter pplx-decider-v1.3<br/>(Ollama d1-omni:600m fallback)<br/>Front + 2x4 Mosaic -> Soft Probs"]
        TRAIN["Hybrid KD + Telemetry Training<br/>Tesla8CamAutopilotModel (2.11M)<br/>KL Div + Soft BCE + Smooth-L1"]
        ONNX["FP16-Weight ONNX Export<br/>4.26 MB · Opset 17<br/>8.1-8.7 ms CPU (8 cams)"]
        DS --> RING --> TEACHER --> TRAIN --> ONNX
        RING -->|"Real CAN / Autopilot GT"| TRAIN
    end

    subgraph ONLINE["2. Online Closed-Loop Godot 4.7 NYC Simulation"]
        direction TB
        GODOT["Godot 4.7 NYC World<br/>Tesla Model Y Juniper (1,980 kg)<br/>9-Cam Suite + 6-DOF IMU"]
        BRIDGE["Python HTTP Bridge<br/>sim_server.py (:8785)<br/>/decide & /npc_director"]
        NPC["Local Dual-Model AI City Director<br/>S1: d1-omni:600m (fast reflexes)<br/>S2: gemma4:e2b (async JSON planner)"]
        GODOT -->|"POST /decide<br/>8 exterior cams + speed + IMU"| BRIDGE
        ONNX -.->|"onnxruntime CPU"| BRIDGE
        BRIDGE -->|"Steer · Throttle · Brake<br/>Hazard · Risk"| GODOT
        GODOT -->|"POST /npc_director<br/>District · Traffic · Jerk"| BRIDGE
        BRIDGE <-->|"Ollama localhost:11434"| NPC
    end
```

---

## Unified 8-Camera Surround Ring Dataset

To prevent the student from overfitting to a single camera rig, lighting style, or simulator domain, four heterogeneous multi-camera autonomous driving datasets (1,000 synchronized frames, ~136 MB compressed on disk) are projected onto one canonical **Tesla-style 8-camera surround ring**:

`[front_center, front_left, front_right, side_left, side_right, rear_left, rear_right, rear_center]`

| Domain | Geographic / Sensor Source | Native Camera Rig | Canonical 8-Cam Mapping | Train | Test |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Argoverse 2** | Real US urban driving | 7 ring cams (9 total) | Direct 7-cam mapping + synthesized `rear_center` stitch (`ring_rear_left` + `ring_rear_right`) | 200 | 50 |
| **Yaak L2D** | Real European KIA Niro EV + CAN bus (`steer`, `gas`, `brake`) | 6 surround cams | Direct front/forward/rear mapping; backward side repeaters shared across `side_*` & `rear_*` | 200 | 50 |
| **OpenScene / nuPlan Mini** | Real multi-city nuPlan urban logs | Exact 8-cam ring (`CAM_F0/L0/R0/L1/R1/L2/R2/B0`) | Exact 1-to-1 camera ring alignment | 200 | 50 |
| **CARLA Autopilot** | Simulated urban multi-camera | 4 surround cams | Direct front/rear mapping; side views mirrored from angled front/rear cameras | 200 | 50 |
| **Unified Total** | **4 domains unified** | — | **704 train / 96 stratified val (12%) / 200 held-out test** | **800** | **200** |

Ground-truth continuous controls $(s_{\text{gt}}, t_{\text{gt}}, b_{\text{gt}})$ are additionally discretized into canonical driving classes:
- **Steering (5-way):** `hard_left` ($s \le -0.18$), `slight_left` ($-0.18 < s \le -0.04$), `straight` ($|s| < 0.04$), `slight_right` ($0.04 \le s < 0.18$), `hard_right` ($s \ge 0.18$), with continuous class anchors $\mathbf{a} = [-0.40, -0.11, 0.00, +0.11, +0.40]$.
- **Pedal (3-way):** `brake` ($b \ge 0.10$), `accelerate` ($t \ge 0.20$), otherwise `coast`.

---

## Scientific Methodology: Hybrid Decision Distillation

### 1. Probabilistic Soft-Target Teacher Querying

Rather than prompting a generative LLM for free-form text (which is noisy and hard to distill), we query a structured **Decisions API** (`perplexity/pplx-decider-v1.3:free` on OpenRouter `/api/alpha/decisions`, with automatic rate-limit fallback to local Ollama `d1-omni:600m` via `/v1/systemone`).

For every frame $i$, the teacher receives:
1. **Image 1:** Full-resolution `front_center` view for fine forward road geometry, lane markings, and traffic signals.
2. **Image 2:** A labeled **$2 \times 4$ surround-view mosaic** ($960 \times 320$ JPEG) packing all 8 canonical exterior cameras (`FRONT-LEFT`, `FRONT-CENTER`, `FRONT-RIGHT`, `REAR-CENTER`, `SIDE-LEFT`, `REAR-LEFT`, `REAR-RIGHT`, `SIDE-RIGHT`).
3. **Context state:** Source domain and instantaneous ego vehicle speed (km/h).

The teacher returns **calibrated probability distributions** over four orthogonal decision heads—preserving *dark knowledge* (uncertainty between `slight_left` vs. `straight`, or `coast` vs. `brake`) that hard one-hot labels discard:
- Steering distribution $\mathbf{q}_s \in \Delta^4$ (5 classes)
- Pedal distribution $\mathbf{q}_p \in \Delta^2$ (3 classes)
- Immediate hazard probability $q_h \in (0, 1)$ (`noul` binary head)
- Ordinal risk distribution $\mathbf{q}_r \in \Delta^2$ over 3 severity levels (`Low`, `Moderate`, `High`), with expected risk score $r = \sum_{k=0}^{2} k \cdot q_{r,k}$

From the teacher's soft distributions we also derive continuous teacher control targets $\mathbf{c}^{(T)} = \big[\sum_{j=1}^{5} q_{s,j} a_j,\; q_{p,\text{acc}},\; q_{p,\text{brk}}\big] \in [-1,1] \times [0,1]^2$.

### 2. Student Architecture & FP16 ONNX Compression

The student network (`Tesla8CamAutopilotModel` in [tesla8_model.py](src/autopilot/tesla8_model.py)) uses a **weight-shared multi-view encoder** with late spatial fusion so all 8 views can be batched through a single ultra-efficient mobile CNN pass:

```text
Input:  X ∈ ℝ^[B × 8 × 3 × 224 × 224]     (ImageNet-normalized 8-camera ring)
   │
   ▼  Reshape [B·8, 3, 224, 224]  ──►  Shared MobileNetV3-Small Backbone (IMAGENET1K_V1)
   │                                    Global AvgPool  ──►  576-d embedding per camera
   ▼  Concatenate 8 camera vectors ──►  z ∈ ℝ^[B × 4608]
   │
   ▼  Fusion Neck:  Linear(4608 → 256) → LayerNorm(256) → Hardswish → Dropout(0.25)
   │
   ├──► Steering Head:   Linear(256 → 5)  ──►  logits ℓ_s  (5-way steering distribution)
   ├──► Pedal Head:      Linear(256 → 3)  ──►  logits ℓ_p  (3-way brake / coast / accel)
   ├──► Hazard Head:     Linear(256 → 1)  ──►  logit  ℓ_h  (immediate hazard probability)
   ├──► Risk Head:       Linear(256 → 3)  ──►  logits ℓ_r  (3-level ordinal scene risk)
   └──► Control Head:    Linear(256 → 3)  ──►  [tanh(u_0), σ(u_1), σ(u_2)]  (steer, thr, brk)
```

- **Parameter count:** `2,111,279` total parameters (shared backbone + 4,608→256 fusion bottleneck + 5 heads).
- **Training protocol:** AdamW ($\text{lr} = 8 \times 10^{-4}$, weight decay $10^{-2}$), cosine annealing schedule to $5\%$ min LR over 20 epochs, batch size 16, `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15)` across all views (~6.5 minutes on Apple Silicon MPS).
- **Weight-only FP16 ONNX export ([step4_export_8cam.py](src/autopilot/step4_export_8cam.py)):** Exported to ONNX Opset 17 with constant folding (`8.46 MB` FP32), then all initializer tensors with $>128$ elements are stored in `float16` with graph-entry `Cast` nodes back to `float32` for exact CPU SIMD execution. This halves model footprint to **4.26 MB** while maintaining PyTorch-vs-ONNX numerical parity within **$1.25 \times 10^{-6}$ to $2.50 \times 10^{-6}$** max absolute difference.

### 3. Multi-Task Hybrid Distillation Objective

To study the trade-off between **pure VLM imitation** and **telemetry-grounded control**, we train with a controllable hybridization coefficient $\alpha \in [0, 1]$ ([step3_train_8cam.py](src/autopilot/step3_train_8cam.py)):

$$
\mathcal{L}_{\text{steer}}^{\text{KD}} = D_{\text{KL}}\!\left(\mathbf{q}_s \,\|\, \mathrm{softmax}(\boldsymbol{\ell}_s)\right), \qquad \mathcal{L}_{\text{pedal}}^{\text{KD}} = D_{\text{KL}}\!\left(\mathbf{q}_p \,\|\, \mathrm{softmax}(\boldsymbol{\ell}_p)\right)
$$

$$
\mathcal{L}_{\text{hazard}}^{\text{KD}} = \mathrm{BCEWithLogits}(\ell_h,\, q_h), \qquad \mathcal{L}_{\text{risk}}^{\text{KD}} = D_{\text{KL}}\!\left(\mathbf{q}_r \,\|\, \mathrm{softmax}(\boldsymbol{\ell}_r)\right), \qquad \mathcal{L}_{\text{ctrl}}^{\text{KD}} = \mathrm{SmoothL1}\!\left(\hat{\mathbf{c}},\, \mathbf{c}^{(T)}\right)
$$

For the three motor-control heads (steering, pedal, continuous controls), we form a convex combination of soft VLM distillation and real-world ground-truth telemetry supervision, while keeping the semantic safety heads (hazard & risk—which raw CAN logs do not label) supervised purely by the VLM teacher:

$$
\mathcal{L}_{\text{total}}(\alpha) = \underbrace{(1-\alpha)\,\mathcal{L}_{\text{steer}}^{\text{KD}} + \alpha\,\mathrm{CE}(\boldsymbol{\ell}_s, y_s)}_{\text{Steering}} + \underbrace{(1-\alpha)\,\mathcal{L}_{\text{pedal}}^{\text{KD}} + \alpha\,\mathrm{CE}(\boldsymbol{\ell}_p, y_p)}_{\text{Pedal}} + 0.5\,\mathcal{L}_{\text{hazard}}^{\text{KD}} + 0.5\,\mathcal{L}_{\text{risk}}^{\text{KD}} + \underbrace{(1-\alpha)\,\mathcal{L}_{\text{ctrl}}^{\text{KD}} + \alpha\,\mathrm{SmoothL1}(\hat{\mathbf{c}}, \mathbf{c}_{\text{gt}})}_{\text{Continuous Controls}}
$$

- **Pure Distillation ($\alpha = 0.0$):** 100% supervised by the VLM's soft probability distributions—zero ground-truth steering/pedal labels required.
- **Hybrid Distillation ($\alpha = 0.85$):** Ground-truth vehicle telemetry calibrates motor actuation while the VLM teacher transfers high-level hazard detection, risk estimation, and soft decision regularization.

### 4. Closed-Loop Control Arbitration

In closed-loop physics simulation, raw sigmoid regression outputs often exhibit small residual "brake leakage" ($\hat{b} \approx 0.10\text{--}0.30$) even during clear cruising, which fights throttle torque. Inside [sim_server.py](src/autopilot/sim_server.py) (`_decode_drivable_controls`), the bridge fuses discrete and continuous heads cleanly:
- **Hybrid steering blend:** $u_{\text{steer}} = \mathrm{clip}\!\big(0.55\,\hat{c}_{\text{steer}} + 0.45\,\sum_j \hat{p}_{s,j} a_j,\; -0.85,\; +0.85\big)$
- **Mutually exclusive brake/throttle arbitration:** Braking engages decisively when $\hat{p}_{\text{haz}} \ge 0.72$, or the pedal head selects `brake` ($\hat{p}_{\text{brk}} \ge 0.45$), or continuous brake dominates throttle ($\hat{c}_{\text{brk}} \ge 0.48$ and $\hat{c}_{\text{brk}} > \hat{c}_{\text{thr}} + 0.10$). Otherwise brake is held at `0.0` and throttle smoothly tapers toward a city cruise ceiling (46 km/h on `accelerate`, 32 km/h on `coast`).

---

## Experimental Evaluation & Ablations

All metrics below are measured on the **200 held-out multi-city test frames** (50 per domain) using `onnxruntime` `CPUExecutionProvider` (60 timed benchmark runs after 8 warmup passes; full JSON logs in [tesla8_distill_benchmark_report.json](artifacts/tesla8/tesla8_distill_benchmark_report.json) and [tesla8_hybrid_benchmark_report.json](artifacts/tesla8/tesla8_hybrid_benchmark_report.json)).

### Overall Benchmark Comparison

| Model | Params | Size | 8-Cam CPU Median (p95) | 1-Thread CPU Median | Throughput | Teacher Steer Agree | Teacher Pedal Agree | Teacher Hazard Agree | Teacher Risk MAE | GT Steer (5-way) | GT Pedal (3-way) | GT Steer MAE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher** (`pplx-decider-v1.3:free`) | Cloud | — | 325.8 ms | — | 3.1 FPS | — | — | — | — | 26.0% | 34.5% | — |
| **Pure KD** (`tesla8_distill_fp16.onnx`, $\alpha=0.0$) | 2.11M | **4.26 MB** | **8.13 ms** *(9.21 ms)* | **25.44 ms** | **123.0 FPS** | **67.0%** | **62.5%** | **80.5%** | **0.184** | 22.5% | 35.0% | 0.1858 |
| **Hybrid** (`tesla8_hybrid_fp16.onnx`, $\alpha=0.85$) | 2.11M | **4.26 MB** | **8.67 ms** *(9.51 ms)* | **27.04 ms** | **115.4 FPS** | 47.5% | 35.5% | 76.5% | 0.201 | **38.0%** | **58.5%** | **0.1671** |

### Per-Domain Breakdown (Held-Out FP16 ONNX)

| Held-Out Domain ($n=50$ each) | Pure KD ($\alpha=0.0$) Steer | Pure KD Pedal | Pure KD Hazard Agree | Hybrid ($\alpha=0.85$) Steer | Hybrid Pedal | Hybrid Hazard Agree |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Yaak L2D** *(European EV CAN)* | 28.0% | 46.0% | 80.0% | **50.0%** | **62.0%** | 80.0% |
| **CARLA** *(Unseen Town)* | 20.0% | 20.0% | **96.0%** | **40.0%** | **76.0%** | 94.0% |
| **OpenScene / nuPlan** *(8-Cam Real)* | 22.0% | 32.0% | 74.0% | **36.0%** | **54.0%** | 70.0% |
| **Argoverse 2** *(US Urban)* | 20.0% | 42.0% | 72.0% | **26.0%** | **42.0%** | 62.0% |

### Key Scientific Takeaways

1. **Decoupling Semantic Safety from Motor Calibration:** Pure distillation ($\alpha = 0.0$) compresses the cloud VLM by **40× in latency** while matching **80.5%** of its hazard judgments and **0.184** MAE on ordinal risk—but cannot surpass the zero-shot teacher's ~26% steering calibration ceiling. Hybrid distillation ($\alpha = 0.85$) combines the best of both worlds: **+15.5 pp** on held-out 5-way steering (**+22.0 pp** on real European EV CAN bus data) and **+23.5 pp** on pedal control, while retaining **76.5% teacher hazard agreement**—transferring semantic hazard awareness from the VLM and fine-grained actuation from real vehicle logs.
2. **Positive Cross-Domain Transfer:** Training jointly across all 4 cities/domains boosted unseen CARLA town steering by **+6 percentage points** compared to training on CARLA alone, indicating the shared `MobileNetV3-Small` encoder learns domain-general road geometry.
3. **Sub-10 ms Edge-CPU Viability:** Even constrained to **a single CPU thread**, the 8-camera FP16 ONNX model runs in **25.4–27.0 ms (~37–39 Hz)**—fast enough for real-time closed-loop control with zero GPU requirement.

---

## The Godot 4.7 NYC Manhattan Simulation World

Evaluating offline accuracy on static frames is not enough—small steering biases or braking delays compound in closed loop. We built a full 3D **Tesla Model Y Juniper (HW4)** testbed in **Godot 4.7** ([sim/godot_tesla_world/](sim/godot_tesla_world/)) to stress-test the distilled ONNX models live in dense urban traffic.

<p align="center">
  <img src="docs/assets/sim_manhattan_crosswalk.jpg" alt="Golden hour NYC crosswalk Autopilot run with 9-camera suite and 6-DOF IMU HUD" width="49%" />
  <img src="docs/assets/sim_intersection_bus.jpg" alt="Distilled Autopilot detecting a crossing city bus and pedestrian in NYC Manhattan" width="49%" />
</p>
<p align="center">
  <em>Left: Cruising past pedestrians at a golden-hour Midtown crosswalk (<code>16.3 ms</code>, <code>Haz 12%</code>). Right: Live intersection stress test as an MTA bus, blue sedan, and pedestrian cross ahead—the distilled 8-camera student raises hazard probability (<code>Haz 39%</code>) and scene risk (<code>Risk 0.75</code>) in real time.</em>
</p>

### Simulator Engineering Highlights

- **Tesla Model Y Juniper (HW4) 6-DOF Physics (`tesla_model_y.gd`):** 1,980 kg `VehicleBody3D` with lowered battery-pack center of mass, 4-wheel suspension/grip & ABS, regenerative braking (kW), and a live **6-DOF IMU telemetry stack** tracking longitudinal/lateral/vertical G-force (with 2D GG-diagram trail), horizontal jerk comfort rating ($\text{m/s}^3$), longitudinal & lateral momentum ($\text{kg}\cdot\text{m/s}$), yaw rate, slip angle, body roll/pitch, and estimated stopping distance.
- **Full 9-Camera Tesla Vision Suite:** Staggered `SubViewport` capture for locked 60 FPS across `front_main`, `front_wide`, `front_bumper`, `left_pillar`, `right_pillar`, `left_repeater`, `right_repeater`, `rear`, and `cabin`—mapped onto `TESLA_8_CAMERAS` when querying `/decide`.
- **Infinite $O(1)$-Memory Manhattan Streaming Engine (`world_builder.gd`):** Streams deterministic $100\text{ m} \times 100\text{ m}$ Manhattan blocks across a $5 \times 5$ active chunk window (~500 m × 500 m, inner $3 \times 3$ full detail + outer skyline LOD) with shared PBR materials/meshes and a fixed entity bubble (**24 mixed NYC vehicles**, **32 animated pedestrians**, **12 park animals**) that recycles ahead of the car at constant ~75 MB memory and 60 FPS. Includes synchronized traffic lights and 3 lighting presets (*NYC Golden Hour*, *Midtown Noon*, *Manhattan Night*).
- **Local Dual-Model AI NPC City Director (`sim_server.py` + Ollama):** Keeps the city unpredictable without external API keys using a Kahneman-style System 1 / System 2 split on `localhost:11434`:
  - **System 1 (`d1-omni:600m` via `/v1/systemone`, ~50–120 ms):** Fast reflex scoring of cab aggression, pedestrian jaywalking, traffic density, and sudden street hazards.
  - **System 2 (`gemma4:e2b` via `/api/chat` with strict JSON Schema):** Asynchronous background City Director planning dynamic Manhattan scenarios and behavioral directives without blocking the 60 FPS physics thread.
- **Built-In Closed-Loop Dataset Recorder (`K` key):** Captures synchronized 9-camera frames + 6-DOF IMU telemetry directly from the simulator for future DAgger / closed-loop fine-tuning rounds.

<details>
<summary><b>Custom Blender-Generated Tesla Model Y Juniper Asset Previews</b></summary>
<br />
<p align="center">
  <img src="sim/assets_src/model_y_preview_front.png" width="48%" alt="Tesla Model Y Juniper Front Render" />
  <img src="sim/assets_src/model_y_preview_rear.png" width="48%" alt="Tesla Model Y Juniper Rear Render" />
</p>
<p align="center"><em>Procedurally built in Blender (<a href="sim/assets_src/build_tesla_model_y.py">build_tesla_model_y.py</a>) and exported to GLB for Godot 4.7.</em></p>
</details>

### Simulator Controls

| Key | Action | Key | Action |
| :---: | :--- | :---: | :--- |
| `W / S` or `↑ / ↓` | Drive / Reverse | `P` | Toggle Live ONNX Autopilot (`/decide`) |
| `A / D` or `← / →` | Steer Left / Right | `K` | Toggle 9-Camera + 6-DOF IMU Dataset Recorder |
| `Space` | Brake | `V` | Toggle Live 9-Camera PiP Wall |
| `C` | Cycle View (Chase / Hero / Hood / POV / Bird's-Eye) | `L` | Cycle Lighting (Golden Hour / Noon / Night) |
| `R` / `F` | Respawn / Upright Vehicle | `H` | Show / Hide Controls HUD |

---

## Quick Start

Both pre-trained **4.26 MB FP16 ONNX** models (`tesla8_distill_fp16.onnx` and `tesla8_hybrid_fp16.onnx`) are included in `artifacts/tesla8/`, so you can run the closed-loop Godot simulator immediately without downloading datasets or retraining.

### 1. Install Dependencies (Mac / Windows / Linux)

```bash
git clone https://github.com/pri-te-sh/tesla-fsd-distill.git
cd tesla-fsd-distill
uv sync --python 3.12
```

### 2. Run the Closed-Loop Godot 4.7 NYC Simulator

**Terminal 1 — Start the Local Autopilot & AI NPC Bridge:**
```bash
# Uses artifacts/tesla8/tesla8_distill_fp16.onnx by default (or pass --onnx-model artifacts/tesla8/tesla8_hybrid_fp16.onnx)
uv run python -m autopilot.sim_server
```

*(Optional)* For the **Local Dual-Model AI City Director** (dynamic NYC cab & pedestrian behaviors), pull the two lightweight local Ollama models (no API key required):
```bash
ollama pull d1-omni:600m
ollama pull gemma4:e2b
```
*(The bridge runs cleanly even without Ollama—Autopilot inference runs 100% locally via `onnxruntime` CPU.)*

**Launch the 3D World:**
Open [sim/godot_tesla_world/project.godot](sim/godot_tesla_world/project.godot) in **Godot 4.7**, hit **Play**, and press **`P`** to engage live 8-camera ONNX Autopilot!

### 3. Run the Interactive Streamlit 8-Camera Inspector

Inspect individual frames across all 4 unified real/sim domains, compare the pure-distilled vs. hybrid ONNX students side-by-side against ground-truth telemetry, or query the live cloud teacher:

```bash
uv run streamlit run src/autopilot/app.py --server.port 8502
```
*(Requires running the data preparation steps below so `data/unified_8cam/` is populated.)*

---

## Reproducing the Full Distillation Pipeline

```bash
# 1. Fetch & preprocess all 4 multi-camera datasets (zero-login, resized JPEGs, ~136 MB total)
uv run python -m autopilot.step1_prepare_data       # CARLA Autopilot (250 frames)
uv run python -m autopilot.step1_prepare_av2        # Argoverse 2 (250 frames)
uv run python -m autopilot.step1_prepare_yaak       # Yaak L2D European EV (250 frames)
uv run python -m autopilot.step1_prepare_openscene  # OpenScene / nuPlan Mini (250 frames)
uv run python -m autopilot.step1_unify_datasets     # Map onto canonical 8-cam Tesla ring

# 2. Generate probabilistic teacher soft labels (copy .env.example -> .env and set OPENROUTER_API_KEY,
#    or leave blank to label locally with Ollama d1-omni:600m)
uv run python -m autopilot.step2_label_8cam

# 3. Train Pure Distilled (alpha=0.0) & Hybrid (alpha=0.85) 8-camera students
uv run python -m autopilot.step3_train_8cam --gt-alpha 0.0  --out-checkpoint artifacts/tesla8/tesla8_distill.pt
uv run python -m autopilot.step3_train_8cam --gt-alpha 0.85 --out-checkpoint artifacts/tesla8/tesla8_hybrid.pt

# 4. Export FP16-weight ONNX graphs & run CPU latency + accuracy benchmarks
uv run python -m autopilot.step4_export_8cam --checkpoint artifacts/tesla8/tesla8_distill.pt --prefix tesla8_distill
uv run python -m autopilot.step4_export_8cam --checkpoint artifacts/tesla8/tesla8_hybrid.pt  --prefix tesla8_hybrid
```

---

## Repository Structure

```text
tesla-fsd-distill/
├── artifacts/tesla8/                  # Pre-trained 4.26 MB FP16 ONNX students & JSON benchmarks
│   ├── tesla8_distill_fp16.onnx       # Pure VLM-distilled student (alpha=0.0, 123 FPS CPU)
│   ├── tesla8_hybrid_fp16.onnx        # Hybrid VLM + telemetry student (alpha=0.85, 115 FPS CPU)
│   └── *.json                         # Training summaries & held-out CPU benchmark reports
├── src/autopilot/
│   ├── schema.py                      # Structured decision schema, discretization & response formatting
│   ├── step1_prepare_*.py             # Dataset downloaders (Argoverse 2, Yaak L2D, OpenScene, CARLA)
│   ├── step1_unify_datasets.py        # Canonical 8-camera Tesla surround-ring mapper
│   ├── step2_label_8cam.py            # OpenRouter Decisions API + local Ollama fallback teacher labeler
│   ├── tesla8_model.py                # Shared-backbone MobileNetV3-Small 8-camera student (2.11M)
│   ├── step3_train_8cam.py            # Multi-task hybrid KL + soft-BCE + Smooth-L1 trainer
│   ├── step4_export_8cam.py           # Opset 17 FP16-weight ONNX exporter & CPU benchmarker
│   ├── sim_server.py                  # Live HTTP bridge (:8785) + Dual-Model Ollama NYC NPC Director
│   └── app.py                         # Interactive Streamlit 8-camera dataset & inference explorer
├── sim/
│   ├── assets_src/                    # Procedural Blender Model Y Juniper & PBR texture generators
│   └── godot_tesla_world/             # Godot 4.7 infinite NYC Manhattan 9-cam + 6-DOF IMU simulator
├── docs/assets/                       # Hero banner logo, live Autopilot demo GIF & screenshots
├── .env.example                       # Optional OpenRouter / Ollama configuration template
└── pyproject.toml                     # uv / Python 3.12 project definition
```

---

## Current Limitations & Next Experiments

This is an active research sandbox with several exciting directions to push further:

- **Single-Frame vs. Temporal Context:** The current student makes decisions from a single instantaneous 8-camera snapshot without ego-motion history. Adding a lightweight temporal ring buffer (e.g., 3-frame GRU/1D-conv over the 256-d fused embedding) plus feeding live vehicle speed / 6-DOF IMU into the fusion neck should substantially improve velocity estimation and smooth braking.
- **Sim-to-Real / Real-to-Sim Domain Gap:** The student is trained primarily on real-world urban dashcams (75% real, 25% CARLA) and evaluated zero-shot in Godot's PBR Manhattan world. Using the simulator's built-in **`K` key 9-Camera + IMU Recorder** to run **DAgger** (Dataset Aggregation) rounds will close this gap directly.
- **Scaling Data & Spatial Fusion:** Expanding beyond 1,000 frames and replacing flat channel concatenation with lightweight cross-view attention or Bird's-Eye-View (BEV) tokens while staying under ~15 ms on CPU.
- **INT8 Post-Training Quantization:** Quantizing activations and weights to INT8 (`onnxruntime.quantization`) could push single-thread CPU latency below 10 ms for embedded ARM / edge boards.

---

## Model Card, Author & Citation

### Model Card

| Field | Details |
| :--- | :--- |
| **Author** | **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)) |
| **Released Models** | [`tesla8_distill_fp16.onnx`](artifacts/tesla8/tesla8_distill_fp16.onnx) ($\alpha = 0.0$, Pure KD) & [`tesla8_hybrid_fp16.onnx`](artifacts/tesla8/tesla8_hybrid_fp16.onnx) ($\alpha = 0.85$, Hybrid KD + Telemetry) |
| **Architecture** | `Tesla8CamAutopilotModel` — Shared `MobileNetV3-Small` 8-camera backbone + 4,608→256 fusion neck + 5 decision/control heads (`2,111,279` params, `4.26 MB` FP16 ONNX) |
| **Embedded ONNX Metadata** | Author, handle (`pri-te-sh`), repository URL, distillation $\alpha$, teacher model, datasets, and license are stamped directly inside `producer_name`, `domain`, `doc_string`, and `metadata_props` of every `.onnx` artifact |
| **Teacher Model** | `perplexity/pplx-decider-v1.3:free` via OpenRouter Decisions API (with local Ollama `d1-omni:600m` fallback) |
| **Training Data** | 1,000 unified 8-camera frames across **Argoverse 2** (CC BY-NC-SA 4.0), **OpenScene / nuPlan Mini** (CC BY-NC-SA 4.0), **Yaak L2D**, and **CARLA Autopilot** |
| **Intended Use** | Simulation research, edge-CPU multi-camera vision experiments, and knowledge-distillation benchmarking. **Not intended for real-world vehicle deployment or safety-critical control.** |
| **License** | **MIT** for source code and simulator scripts ([LICENSE](LICENSE)); **CC BY-NC-SA 4.0** (non-commercial research) for the pre-trained `.onnx` model weights |

You can inspect the embedded metadata directly from either `.onnx` file:

```bash
uv run python -c "import onnx; m = onnx.load('artifacts/tesla8/tesla8_hybrid_fp16.onnx'); print(m.producer_name, '|', {p.key: p.value for p in m.metadata_props})"
```

### Citation

If you build on this experiment, simulator, or distilled 8-camera models, please cite:

```bibtex
@misc{bhavsar2026teslafsddistill,
  author       = {Pritesh Bhavsar},
  title        = {tesla-fsd-distill: Multi-Camera Vision-Language Decision Distillation into a Lightweight CPU ONNX Student},
  year         = {2026},
  howpublished = {\url{https://github.com/pri-te-sh/tesla-fsd-distill}},
  note         = {Unofficial 8-camera surround-vision distillation experiment and Godot 4.7 NYC simulator}
}
```
