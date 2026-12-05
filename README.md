<p align="center">
  <img src="docs/assets/hero_logo.jpg" alt="tesla-fsd-distill — 8-Camera Surround Vision Distillation" width="100%" />
</p>

<h3 align="center">
  Building a 9.20 MB, 80 FPS CPU Navigation-Conditioned End-to-End Geometric BEV, Motion Forecasting &amp; 4-Signal Traffic-Light Lock-On Driving Engine (FSD v5.2) — 95.7% Midtown Autonomy, 0.0% Wrong-Way &amp; 0.34 m Lane Lock in Godot 4.7 NYC
</h3>

<p align="center">
  <a href="https://pri-te-sh.github.io/tesla-fsd-distill/"><img src="https://img.shields.io/badge/Project_Page-Live_Team_Blue_Showcase-22B8F5?logo=githubpages&logoColor=white" alt="Live Project Page" /></a>
  <a href="MODEL_CARD.md"><img src="https://img.shields.io/badge/Model_Card-FSD_v5.2_Download-0EA5E9" alt="FSD v5.2 Model Card & Download" /></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/Rust-GDExtension_(12.47ms_Zero--Copy)-DE3F24?logo=rust&logoColor=white" alt="Rust GDExtension 12.47ms Zero-Copy" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.5+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" /></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX_Runtime-CPU_80--283_FPS-005CED?logo=onnx&logoColor=white" alt="ONNX Runtime CPU" /></a>
  <a href="https://godotengine.org/"><img src="https://img.shields.io/badge/Godot-4.7_Simulator-478CBF?logo=godotengine&logoColor=white" alt="Godot 4.7" /></a>
  <a href="#fsd-v52-navigation-conditioned-high-reliability-geo-bev--causal-longitudinal"><img src="https://img.shields.io/badge/FSD_v5.2_Geo--BEV_+_Nav-9.20_MB_(95.7%25_Auto)-22B8F5" alt="9.20 MB FSD v5.2 FP16 ONNX" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT_(Code)_%2F_CC--BY--NC--SA--4.0_(Weights)-6366F1" alt="License" /></a>
</p>

> [!NOTE]
> **Unofficial Research Experiment:** This project is an independent open-source study inspired by Tesla's surround-vision FSD architecture. It is not affiliated with, endorsed by, or connected to Tesla, Inc.

---

<h2 align="center">Live Closed-Loop FSD v5.2 "Navigation-Conditioned Geo-BEV + Causal Pedals" Demo (9.20 MB · 0% Sim GT)</h2>

<p align="center">
  <img src="docs/assets/fsd_v5_autopilot_demo.gif" alt="Live closed-loop Tesla FSD v5.2 driving Model Y Juniper in Godot 4.7 NYC Midtown Manhattan with live 12-channel 48x48 Geometric BEV + Motion Neural World View, Navigation FiLM conditioning, live FRONT MAIN 4-signal traffic-light targeting reticle, and 9-camera HW4 wall" width="100%" />
</p>
<p align="center">
  <em>Closed-loop <strong>FSD v5.2 ("Navigation-Conditioned Geo-BEV + Causal Pedals")</strong> running <code>tesla_fsd_v5_8cam_fp16.onnx</code> via our zero-copy in-process <strong>Rust GDExtension</strong> (<strong>11.45 ms</strong> live CPU in demo, <strong>100.0% autonomy, 0.05 m mean lane error, 0.0% wrong-way, 0 collisions, ZERO rules or simulator ground truth</strong>; <strong>95.7% autonomous miles &amp; +1,655 score</strong> over the full 2.16-mile Midtown city test): watch the lower-left <strong>48×48 Team-Blue Geo-BEV + Motion panel</strong> reconstruct crisp white dashed lane lines, double-yellow dividers, crosswalks, vehicles, pedestrians, and street animals strictly from 8 cameras while the <code>FRONT MAIN</code> reticle locks onto the belonging overhead traffic signal!</em>
</p>

<p align="center">
  <img src="docs/assets/sim_fsd_v5_cruise.jpg" alt="FSD v5.0 cruising dead-center at 43 km/h in Midtown Manhattan with 0.25 m lane error, crisp white dashed lane lines in the 48x48 Geo-BEV Neural World View, and 11.7 ms Rust CPU latency" width="49%" />
  <img src="docs/assets/sim_fsd_v5_worldview.jpg" alt="FSD v5.0 entering a Midtown intersection at 31 km/h with a green corner-bracket traffic-light targeting reticle (TL GRN 91%) locked dead-center on FRONT MAIN, while the 48x48 Geo-BEV panel reconstructs the crosswalk, white lane lines, sidewalk pedestrian, and street animal purely from cameras" width="49%" />
</p>
<p align="center">
  <em>Left: Smooth <code>43 km/h</code> Midtown cruise (<code>11.7 ms</code> Rust CPU, <code>Lane 0.25 m</code>, <code>Jerk 0.2 m/s³ SMOOTH</code>) with razor-sharp white dashed lane lines and curbs in the <code>48×48</code> Geo-BEV World View. Right: Entering 6th Ave &amp; W 49th St at <code>31 km/h</code> (<code>12.6 ms</code>, <code>Lane 0.20 m</code>) — look at the green corner-bracket targeting reticle (<code>TL GRN 91%</code>) locked dead-center on the overhead traffic signal in <code>FRONT MAIN</code> while the <code>48×48</code> Neural World View simultaneously reconstructs the crosswalk, white lanes, pedestrian (<code>P:1</code>), and live street animal (<code>A:1</code> violet diamond) right on the corner with <strong>0% simulator ground truth</strong>!</em>
</p>

---

<h2 align="center">Inside the Neural Network: FSD v5.0 Geometric 3D→BEV, Motion &amp; TL Lock-On Flow</h2>

<p align="center">
  <img src="docs/assets/neural_flow_fsd_v5.gif" alt="Real forward-pass FSD v5.0 activations traveling from 8 synchronized HW4 cameras with live TL lock-on reticle through Multi-Res 3D-to-48x48 Geometric BEV Lifting, Ego-Warped Spatial Memory, 10x28 Traffic-Light Localization Heatmap, 2-Layer 360-degree Cross-Camera Self-Attention, and 384-d GRU into 12-Channel Predicted BEV + Motion side-by-side with Ground-Truth BEV" width="100%" />
</p>
<p align="center">
  <em><strong>100% real PyTorch forward-pass activations from FSD v5.0</strong> (<a href="src/autopilot/visualize_neural_flow_v5.py">visualize_neural_flow_v5.py</a>) across 48 Midtown Manhattan frames covering <strong>2-Way Lanes + Traffic</strong>, <strong>Peds &amp; Animals Motion</strong>, <strong>TL Lock-On + Stop</strong>, and <strong>90° Turn + Forecast</strong>: watch the <strong>10×28 Spatial TL Heatmap</strong> pinpoint the exact overhead red/green signal head, and compare the <strong>48×48 NEURAL GEO-BEV (0% Sim GT)</strong> directly against <strong>SIMULATOR GT</strong> with white dashed lanes, double-yellow dividers, crossing buses/vehicles, pedestrians, animals, and <code>+1.5s</code> motion vectors. Open <a href="docs/neural_visualizer.html">docs/neural_visualizer.html</a> in any browser to scrub frames interactively.</em>
</p>

---

## Our Research Journey: From VLM Distillation to Closed-Loop FSD

This repository documents the **complete iterative engineering and scientific journey** of building a tiny, CPU-runnable autonomous driving decision network—including what worked offline, what broke when put into real closed-loop 3D physics, and how each failure drove the next architectural breakthrough:

| Research Phase | Architecture & Data | Key Finding / Scientific Outcome |
| :--- | :--- | :--- |
| **Phase 1: Multi-Domain VLM Distillation** (`tesla8`) | Shared `MobileNetV3-Small` over **8 surround cameras** (`2.11M` params, `4.26 MB`), trained on **1,000 synced frames** across 4 domains (`Argoverse 2`, `Yaak L2D`, `OpenScene/nuPlan`, `CARLA`) with `perplexity/pplx-decider-v1.3:free` soft targets + CAN telemetry | **40.1× faster than cloud VLM** (`8.13 ms` CPU / `123 FPS`), **80.5%** teacher hazard agreement, **+15.5 pp** steering gain & **+23.5 pp** pedal gain from hybrid distillation ($\alpha=0.85$), plus positive cross-domain transfer (+6 pp unseen CARLA town). |
| **Phase 2: Closed-Loop Reality Check** *(Godot 4.7 NYC)* | Deployed `tesla8_distill_fp16.onnx` zero-shot into live 6-DOF physics in Godot 4.7 Manhattan | **Exposed 5 closed-loop failure modes invisible offline:** (1) staggered `96×72` cameras created ~150 ms cross-view desync & blurry lanes; (2) stateless single-frame model couldn't infer velocity or yaw; (3) no `speed`/`nav_cmd` input caused intersection ambiguity; (4) discrete 5-way steering buckets oscillated in physics; (5) sim-to-real visual gap. |
| **Phase 3: FSD v2 Temporal Waypoints + DAgger** (`fsd_v2`) | Synchronized `224×168` 4-cam vision + 6-d ego/route MLP + stateful **256-d `GRUCell`** → **8 ego-frame waypoints (30 m)** + Curvature-Aware Pure Pursuit (`2.015M` params, `4.07 MB`), trained on **2,400 DAgger Manhattan frames** (Golden Hour / Noon / Night) | **3.53 ms CPU (`283.1 FPS`)**, **`0.04–0.29 m` avenue lane-centering**, **`0` collisions**, **`366.8 m` multi-block autonomous driving**. Uncovered & solved two classic robotics failure modes live: **behavioral-cloning zero-speed inertia** (invisible 1-px traffic light bulb at 224×168 → fixed with TLSC + vision-verified counterfactual green-light launch) and **Pure Pursuit inside-corner curb cutting** (fixed with curvature-adaptive lookahead). |
| **Phase 3b: Zero-Copy Native Rust Runtime** (`rust/fsd_runtime/`) | Native Godot 4.7 **Rust GDExtension** (`godot 0.5.6` `api-4-7` + `ort 2.0` dynamic ORT + pre-allocated LUT normalizer + Rust Pure Pursuit) running in-process inside Godot with zero HTTP/JPEG/Base64/Python | **Peripheral preprocessing cut to `0.15 ms`** (`4.52 ms` standalone / `4.72 ms` live in Godot); **2.27× higher live control frequency (`904` vs `398` ticks in 60s)**; **8× tighter 60s mean lane centering (`0.40 m` vs `3.20 m`, `0.01 m` red-light stop)**; **0 collisions** with zero external server running. |
| **Phase 4.1: 4-Cam Sim + Real Co-Training** (`fsd_v2.1`) | Warm-started 240 `MobileNetV3-Small` weights from `tesla8_hybrid.pt`, added 600 Student-in-the-Loop DAgger R2 frames, co-trained jointly on 4 cameras (`3,000` Godot + `704` real frames) | Cut real Steer MAE −25.7% (`0.2184 → 0.1622`), doubled real pedal (`21% → 45%`), and completed full 90° urban right turn (`314.8 m`, `4.31 ms` Rust). |
| **Phase 4.2: Full 8-Camera 360° FSD v2.2** (`fsd_v2_2_8cam`) | Upgraded entire stack (PyTorch, ONNX, Godot, & zero-copy Rust GDExtension) to **all 8 exterior HW4 cameras** (`2.61M` params, `5.26 MB`), scaled real training data ~3× (`1,905` train frames + `2,400` 8-cam Godot frames), added **symmetric 8-cam left-right mirroring**, **class-balanced sampling**, and an **auxiliary 5-way CE steering head** | **Best overall model on BOTH worlds:** **47.5%** exact 5-way real steering (**60.0%** on real Yaak EV CAN, **54.0%** CARLA, **82.0%** within-1-bucket), **`0.1351`** real Steer MAE (**−38.1%** vs `v2.0`, beating every prior model), **`0.69 m`** Godot sim waypoint MAE (`90.3%` hazard acc), **`0` collisions** & **`0.46 m`** 60s lane centering live in Godot at **`5.45 ms` (`183.3 FPS`)** pure Rust across all 8 cameras! |
| **Phase 4.3: Real Midtown GIS World, FSD v2.3 & Self-Healing Loop** (`fsd_v2_3_8cam`) | Built **real NYC Open Data Midtown Manhattan GIS** (`2,832` photogrammetric buildings, `530` one-way/two-way streets, `321` intersections, `2,334` NYC signs, `17` rigged CC0 human pedestrians, interactive `[M]` A\* map); trained **FSD v2.3** on `3,800` Midtown + DAgger R2 frames (`1,029` latched Left/Right turns, zero sim mirroring, frozen visual stem) co-trained with `1,905` real frames (`real_weight=1.25`); upgraded Rust Pure Pursuit with **turn-arc lookahead & smooth continuous EV cruise**, plus **closest-lane turning, amber blinkers, autonomous `[R]` reverse, live mistake penalties, Teacher auto-rescue & dual odometer** | **Multi-turn autonomous Midtown driving (`475.9 m`, 2× 90° turns, `0.71 m` lane error, `0` collisions, `0` ped collisions, `5.6–6.6 ms` Rust)**; silky **`0.0–0.2 m/s³` SMOOTH cruise jerk** (down from `6.9 m/s³` bang-bang); **41.5%** untouched real 5-way (`74.5%` within-1, `61.5%` hazard agree); closed-loop self-healing feedback pipeline with **`6.0×` mistake-penalty loss, contrastive mistake repulsion & verified Before→After Improvement Score**. |
| **Phase 5: FSD v3.0 Pure End-to-End Neural Engine** (`fsd_v3_8cam`) | **Removed ALL rule-based driving overrides** (zero Pure Pursuit steering rules, zero speed caps, zero oracle `red_light` inputs, zero rule-based reverse during FSD!). Replaced `AvgPool(1,1)` with **`CoordConv` + learned `2×4` spatial strips + stride-8 (`21×28`) high-res front skip + 4-head 360° Cross-Camera Self-Attention + 384-d GRU + 14-d Tesla-style map conditioning + Vision-Only Traffic Light Head (`G/Y/R`) + Direct Controls Head (`steer/throttle/brake`)** (`3.62M` params, `6.95 MB`). Upgraded world with **23 CC0 Grab3D assets** (`24` rigged pedestrians, `2,195` NYC street props), real traffic-signal pole physics colliders, zero daytime headlight glare, and strict legal one-way SCC routing (`525` edges, viaduct trap removed). Trained on `3,600` clean Midtown frames + `2,400` pure neural Student DAgger recovery frames + `1,905` real multi-city frames. | **2.16-mile Midtown pure end-to-end neural benchmark at `5.95 ms` (`168 FPS` CPU):** cut mean lane error **4.2× (`3.70 m → 0.88 m`; `0.77 m` one-way, `1.72 m` two-way)**, slashed curb mounts **−95.5% (`22 → 1`)**, cut missed turns **−87.5% (`16 → 2`)**, achieved **`36` vision-only red-light stops & `47` pedestrian yields**, swung live AI Score **`-1,555 → +260`** (`+2,030` rewards), and hit **`47.5%` exact / `78.0%` within-1** on the untouched 200-frame real multi-city test. |
| **Phase 6: FSD v4.0 "Neural World View"** (`fsd_v4_8cam`) | Added a **live `6×32×32` BEV World-Reconstruction Decoder** (`drivable_road`, `curb_sidewalk`, `double_yellow`, `crosswalk`, `vehicle`, `pedestrian` over `40m × 40m` ego space) whose 128-d pooled world latent feeds directly back into policy & hazard heads, plus a **Native `80×224` Upper-Horizon Traffic-Light CNN** (`front_main[:, :, 8:88, :]`) and **2-Layer 4-Head 360° Cross-Camera Self-Attention** (`5.15M` params, `9.89 MB`). Trained with **`T=8` unrolled BPTT** across `140` unbroken Red→Green launch sequences (`4,200` Midtown BEV + `2,400` Student DAgger + `1,905` real frames, BatchNorm-isolated real co-training). Upgraded zero-copy Rust GDExtension to stream `6,144`-byte `bev_occ` grids into a live **Team-Blue Tesla-Style Neural World View panel** (`[N]` to expand, **0% simulator ground truth**). | **2.16-mile Midtown pure end-to-end benchmark at `6.02 ms` (`166 FPS` CPU):** boosted autonomous distance **`86.5% → 94.1%` (`2.02/2.16 mi`)**, **halved rescues (`18 → 9`)**, **cut green-light launch stalls −56% (`16 → 7`)**, held **`1` curb mount** & **`10` clean 90° turns**, achieved **`90%` Road & `54%` Double-Yellow BEV IoU**, `93.3%` TL accuracy (`95–97%` red confidence live), and reached **`52.0%` exact** on the untouched 200f real test (Round 2). |
| **Phase 7: FSD v5.0–v5.1 "Geometric BEV + 4-Signal TL Mastery"** (`fsd_v5_8cam`) | Replaced v4.0's 1D-vector BEV bottleneck with **Multi-Resolution Exact 3D→BEV Calibrated Geometric Camera Lifting** (`48×48`, `0.833 m/cell`, 3 heights) + **Ego-Motion-Warped 2D Spatial Memory (`24×48×48`)** decoding **12 channels** (white lanes, double-yellow, vehicles, peds, 10 animated animals, `+1.5s` future sweeps & `(vx, vz)` velocity) + **Native-Pixel Stride-1→4 (`20×56`) Dual-Camera 4-Signal TL Localizer** with 10× hard-negative distractor suppression on the 3 cross/opposite poles (`4.32M` params, `8.66 MB`). | **8.5× leap in vehicle BEV IoU (`4% → 34%`)**, crisp white dashed lanes (`34%`), **`93.8%` 4-Signal TL mastery** (`8.3 px` lock-on, `95.7%` distractor rejection), **`0` curb hits**, **`42` red stops**, `12.22 ms` Rust CPU — exposing two last closed-loop gaps: navigation GPS dropout (`25%`) caused off-route/wrong-way drifts, and raw `speed_kmh` inside the pedal head caused dead-stop green-light stalls & late car-following brakes. |
| **Phase 8: FSD v5.2 "Navigation-Conditioned High-Reliability + Causal Pedals"** (`fsd_v5_8cam`) | Eliminated GPS dropout (`25% → 0%`), fixed forward-heading A\* routing, added **Dedicated Navigation FiLM (`nav_film_bev`, `nav_film_h`) + Direct `nav_steer_head`**, added **`3×3` Forward Ego-Corridor BEV Pool** (`[Near/Mid/Far] × [Left/Ego/Right]` Avg+Max pooling directly over `d48 + bev_occ`), locked Stage-A's `93.8%` 4-Signal TL CNN, and decoupled **Causal Pure-Perception `pure_spd_head` & `long_ctrl_head`** (zero `speed_kmh` / stale-GRU inertia leak!) (`4.68M` params, `9.20 MB`). | **Best overall closed-loop & perception model (`12.47 ms` live Rust CPU):** **`95.7%` autonomous miles (`2.06/2.16 mi`)**, **`+1,655` AI Score (`+2,650 pt` swing!)**, **`0.0%` Wrong-Way (`0/21,925`)**, **`0.34 m` lane error (`2.5%` dep)**, **`0.22 m` two-way double-yellow error (`0.5%` dep — 90× lower!)**, **`0` curb hits**, **−87% vehicle collisions (`15 → 2`)**, **−82% total collisions (`28 → 5`)**, **−62% stalls (`21 → 8`)**, **`41` red stops**, **`43` ped yields**, **`0.353 m` WP MAE**, **`1.13 m/s` vel MAE**! |

---

## FSD v5.2 "Navigation-Conditioned High-Reliability Geo-BEV + Causal Longitudinal"

FSD v5.2 (`src/autopilot/fsd_v5_model.py`, `src/autopilot/bev_v5_rasterizer.py`, `src/autopilot/train_fsd_v5.py`, `sim/godot_tesla_world/scripts/neural_world_view.gd`, `sim/godot_tesla_world/scripts/tl_reticle_overlay.gd`) combines **calibrated 3D world perception & 4-signal traffic-light mastery** with **rock-solid navigation obedience and causal braking/launch reliability** — inside **`4.68M` parameters (`9.20 MB` FP16 ONNX, `12.47 ms` live Rust CPU)** with **ZERO rule-based overrides** and **ZERO simulator oracles**:

- **Navigation FiLM & Direct Route Steering (`nav_encoder`, `nav_film_bev`, `nav_film_h`, `nav_steer_head`):** Explicitly encodes `(nav_cmd, dist_to_turn, lane_change, is_two_way, gps_10m, gps_25m)` with zero GPS dropout to FiLM-modulate both BEV world features and temporal GRU memory plus feed a dedicated steering highway — cutting overall lane error **6.0× (`2.03 m → 0.34 m`)**, two-way double-yellow departure **90× (`44.8% → 0.5%`)**, and wrong-way driving to **`0.0%` (`0 / 21,925` samples)**!
- **`3×3` Forward Ego-Corridor BEV Pool + Causal Pure-Perception Speed & Pedal Heads (`pure_spd_head`, `long_ctrl_head`):** Static Avg+Max pooling directly over the `48×48` BEV driving corridor (`z ∈ [0..25 m], x ∈ [-5..+5 m]` → `[Near/Mid/Far] × [Left/Ego/Right]`) gives meter-accurate awareness of cars, pedestrians, animals, and double-yellow lines directly in the ego lane. Predicting `target_speed` purely from perception + navigation (with ZERO `speed_kmh` or stale-GRU inertia leak!) and driving `[throttle, brake]` from `(haz_prob, tgt_speed, speed_error, tl_probs, corridor)` cuts vehicle collisions **−87% (`15 → 2`)**, total collisions **−82% (`28 → 5`)**, and phantom-brake stalls **−62% (`21 → 8`)**!
- **Multi-Resolution 3D→`48×48` Geo-BEV + Ego-Warped Motion Memory + Locked 4-Signal TL Mastery:** Preserves 100% of v5.1's `93.8%` 4-Signal Dual-Camera `20×56` Traffic-Light Localizer (`8.3 px` lock-on, `95.7%` 3-pole distractor rejection), `92%` Road / `32–34%` Double-Yellow / `27%` White Lane / `28%` Vehicle / `18%` Pedestrian / `9%` Animal BEV reconstruction, and `1.13 m/s` actor velocity forecasting!

### Verified 2.16-Mile Midtown City & Perception Benchmark (`--eval-miles=2.15`, Zero Rules / Zero Sim GT)

| Metric | FSD v4.0 *(1D BEV, 22 cars)* | FSD v5.1 *(4-Sig TL, 32 cars)* | **FSD v5.2 *(Nav + Causal Geo-BEV, 32 cars)*** | Breakthrough (v5.1 → v5.2) |
| :--- | :---: | :---: | :---: | :--- |
| **Params / FP16 ONNX Size** | `5.15M` / `9.89 MB` | `4.32M` / `8.66 MB` | **`4.68M` / `9.20 MB`** | Still smaller than v4.0! |
| **2.16-Mi Autonomous Miles %** | `94.1%` *(22 cars)* | `88.1%` *(1.90 mi)* | **`95.7%` (`2.06 / 2.16 mi`)** | **`+7.6 pp` (beats v4.0 in denser traffic!)** |
| **Live AI Net Score** | — | `-995` | **`+1,655` (`+2,515` imp)** | **`+2,650 pt` swing!!** |
| **Wrong-Way Driving** | — | Frequent | **`0.0%` (`0 / 21,925`, `0` events)** | **Completely eliminated!** |
| **Overall Lane Error / Departure** | `1.92 m` | `2.03 m` / `47.6%` | **`0.34 m` / `2.5%`** | **`6.0×` tighter (`19×` less dep!)** |
| **Two-Way Double-Yellow Error / Dep** | `2.25 m` | `1.77 m` / `44.8%` | **`0.22 m` / `0.5%`** | **`8.0×` tighter (`90×` less dep!)** |
| **Vehicle / Total Collisions** | — | `15` / `28` | **`2` / `5`** | **`−87%` veh · `−82%` total!** |
| **Stuck / Rescues / Curb / Off-Route** | `7` / `9` / `1` / — | `21` / `25` / `0` / `4` | **`8` / `9` / `0` / `1`** | **`−62%` stalls · `−64%` rescues · `0` curbs** |
| **Clean Red Stops / Ped Yields / 100m Locks** | — | `42` / `26` / `4` | **`41` / `43` / `22`** | **`+65%` ped yields · `5.5×` lane locks** |
| **4-Signal TL Mastery & Geo-BEV Motion** | `93.3%` / `4%` Veh | `93.8%` / `1.36 m/s` | **`93.8%` TL · `32%` DY · `28%` Veh · `1.13 m/s`** | **Best vel MAE (`1.13 m/s`) & WP (`0.353 m`)** |
| **Zero-Copy Rust CPU Latency** | `6.02 ms` | `12.56 ms` | **`12.47 ms` (`80.2 FPS`)** | **Faster live CPU!** |

*Transparent research record:* Every model generation (FSD v5.2, v4.0, v3.0, v2.3–v2.0, and Phase 1 VLM-distilled `tesla8`) is shipped in [MODEL_CARD.md](MODEL_CARD.md) and our [live project page](https://pri-te-sh.github.io/tesla-fsd-distill/) for reproducible side-by-side benchmarking.

---

## Download & Drive the Simulator (macOS / Windows / Linux) + Live Model Switcher

Anyone can download the full Midtown Manhattan 3D simulator, drive the Model Y Juniper, and **hot-swap live between all 7 released FSD models (`v5.2`, `v4.0`, `v3.0`, `v2.3`, `v2.2`, `v2.1`, `v2.0`) or load any custom `.onnx` file** directly inside the simulator by pressing **`[K]`** (or clicking `◈ Model: FSD v5.2 ▾ [K]` in the HUD)!

### Option 1 — Standalone Pre-Built Release Bundles *(Easiest — Zero Python or Rust Required)*

Download the ready-to-run bundle for your OS from [**GitHub Releases**](https://github.com/pri-te-sh/tesla-fsd-distill/releases/latest) (includes Godot 4.7 NYC Midtown project + pre-compiled Zero-Copy Rust GDExtension + ONNX Runtime 1.32.0 + all 7 FSD `.onnx` models):

| Platform | Direct Release Bundle | Special Setup Notes |
| :--- | :--- | :--- |
| **macOS (Apple Silicon arm64)** | [**`TeslaFSD-Sim-macOS-arm64.zip`**](https://github.com/pri-te-sh/tesla-fsd-distill/releases/latest/download/TeslaFSD-Sim-macOS-arm64.zip) | Install free [Godot 4.7 Standard](https://godotengine.org/download/macos/) into `/Applications/`, unzip, and run `./run_sim.sh` in Terminal (`run_sim.sh` automatically clears Apple Gatekeeper quarantine `xattr -dr com.apple.quarantine` on the unsigned `.dylib`!). |
| **Windows 10 / 11 (x64)** | [**`TeslaFSD-Sim-Windows-x64.zip`**](https://github.com/pri-te-sh/tesla-fsd-distill/releases/latest/download/TeslaFSD-Sim-Windows-x64.zip) | Download free portable [Godot 4.7 Standard (.exe)](https://godotengine.org/download/windows/) into the unzipped folder (or `Downloads`), then double-click **`run_sim.bat`** *(click **More info → Run anyway** once if SmartScreen prompts on the unsigned launcher)*. |
| **Linux (x86_64)** | [**`TeslaFSD-Sim-Linux-x64.zip`**](https://github.com/pri-te-sh/tesla-fsd-distill/releases/latest/download/TeslaFSD-Sim-Linux-x64.zip) | Install [Godot 4.7 Standard](https://godotengine.org/download/linux/), unzip, and run `./run_sim.sh`. |

### Option 2 — Clone & Launch From Source (Any OS, Including Intel Mac)

```bash
git clone https://github.com/pri-te-sh/tesla-fsd-distill.git
cd tesla-fsd-distill

# macOS / Linux (auto-fetches ONNX Runtime 1.32.0, builds Rust ext if needed & launches Godot 4.7):
./run_sim.sh                         # Starts on FSD v5.2; press [K] anytime to switch models!
./run_sim.sh --model=v4              # Or launch directly into v4.0, v3, v2.3, v2.2, v2.1, v2.0
./run_sim.sh --model=/path/to/m.onnx # Or load any custom .onnx file

# Windows PowerShell (needs Rust only if cloning from source instead of downloading the Windows zip):
.\run_sim.ps1 -Model v5.2
```

**In-Simulator Controls:** `[P]` Engage/Disengage FSD · **`[K]` Switch FSD Model / Load Custom `.onnx`** · `[M]` Interactive Midtown Navigation Map · `[N]` Expand Team-Blue `48×48` Neural World View · `[C]` Cycle Cameras · `[L]` Day/Golden/Night · `[V]` Toggle 9-Cam Wall.

---

## Why This Experiment?

Modern Vision-Language and Decision Models (VLMs) can reason about complex multi-camera driving scenes zero-shot—identifying pedestrians, cut-ins, blocked lanes, and traffic risk—but cloud inference at **~325 ms per frame (~3 Hz)** is far too slow and network-dependent for real-time closed-loop vehicle control.

This repository explores two coupled research questions:

1. **Multi-Domain VLM Distillation (Phase 1):** *Can we distill structured, probabilistic driving judgments from a cloud Decision Model—combined with real-world multi-city vehicle telemetry—into a tiny 2.11M-parameter (4.26 MB) 8-camera network running at >115 FPS on a laptop CPU?*
2. **Closed-Loop Embodied Control (Phase 3):** *What architectural and data upgrades are required for a 4 MB CPU network to actually drive a 1,980 kg 6-DOF vehicle cleanly through dense 3D Manhattan traffic with zero collisions?*

### Headline Results (Phase 1 Multi-City Offline + Phase 3 Closed-Loop Godot)

| Metric | Cloud Decision Teacher | Pure Distilled 8-Cam ($\alpha = 0.0$) | Hybrid 8-Cam ($\alpha = 0.85$) | **FSD v2 Temporal Waypoints** |
| :--- | :---: | :---: | :---: | :---: |
| **Model / Runtime** | `perplexity/pplx-decider-v1.3:free` | `tesla8_distill_fp16.onnx` (CPU) | `tesla8_hybrid_fp16.onnx` (CPU) | **`tesla_fsd_v2_fp16.onnx` (CPU)** |
| **Parameters / Footprint** | Cloud API | 2,111,279 (4.26 MB) | 2,111,279 (4.26 MB) | **2,015,093 (4.07 MB)** |
| **Pure CPU Latency (Median)** | 325.8 ms | 8.13 ms *(123.0 FPS)* | 8.67 ms *(115.4 FPS)* | **3.53 ms *(283.1 FPS)*** |
| **Speedup vs. Teacher** | 1.0× | 40.1× faster | 37.6× faster | **92.3× faster** |
| **Temporal Memory & Control** | Stateless 1-frame | Stateless 1-frame | Stateless 1-frame | **256-d GRU + 8-WP Pure Pursuit** |
| **Key Verified Performance** | 26.0% GT Steer / 34.5% Pedal | **80.5%** Teacher Hazard Agree | **38.0%** GT Steer *(50% EV CAN)* / **58.5%** Pedal | **0.29 m lane err · 0 collisions · 366.8 m (60s)** |

---

## System Architecture

The project spans a **co-trained multi-domain offline pipeline** (Midtown GIS + Pure Neural Student DAgger + 1,905 real multi-city frames) and an **in-process zero-copy Rust GDExtension inside Godot 4.7** where FSD v3.0 drives a 6-DOF Tesla Model Y Juniper end-to-end with zero rule-based driving overrides or oracle signal flags.

```mermaid
flowchart LR
    subgraph OFFLINE["1. Offline Co-Training & Student DAgger Pipeline"]
        direction TB
        DS["Multi-Domain Data<br/>3,600 Clean Midtown + 2,400 Student DAgger<br/>+ 1,905 Real Multi-City 8-Cam Frames"]
        BACK["Spatial Vision Cortex<br/>MobileNetV3-Small (8 Cams)<br/>CoordConv + 2x4 Strips + Stride-8 Front Skip"]
        ATTN["360° Reasoning & Memory<br/>4-Head Cross-Cam Self-Attention [8x8]<br/>+ 14-d Noisy Map/IMU -> 384-d GRUCell"]
        HEADS["5 Pure End-to-End Neural Heads<br/>Direct Controls [steer, thr, brk] · Vision TL [G/Y/R]<br/>Physical Hazard · Target Speed · 8-WP BEV"]
        ONNX["FP16-Weight ONNX Export<br/>tesla_fsd_v3_8cam_fp16.onnx<br/>6.95 MB · 3.62M params · 5.95 ms CPU"]
        DS --> BACK --> ATTN --> HEADS --> ONNX
    end

    subgraph ONLINE["2. Online Zero-Copy Rust GDExtension in Godot 4.7 NYC"]
        direction TB
        GODOT["Godot 4.7 Midtown Manhattan GIS<br/>2,832 Bldgs · 525 Streets · 24 Grab3D Peds<br/>2,195 NYC Props · Real Signal Pole Colliders"]
        RUST["Zero-Copy Rust Runtime (libfsd_runtime)<br/>step_v3_end_to_end · LUT Normalizer<br/>ONNX Runtime C API (168 FPS CPU)"]
        CTRL["Direct Vehicle Actuation (ZERO Rules)<br/>Neural Steer · Throttle · Brake<br/>+ Live HUD Vision TL & 3D BEV Ribbon"]
        GODOT -->|"8 Raw RGB SubViewports<br/>+ 14-d Coarse Map/IMU (ZERO Oracles)"| RUST
        ONNX -.->|"In-Process ORT"| RUST
        RUST -->|"Direct Neural Controls<br/>+ Vision TL + Hazard + 8-WP"| CTRL
        CTRL --> GODOT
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
| `W / S` or `↑ / ↓` | Drive / Reverse | `P` | Toggle Live FSD v2 / ONNX Autopilot (`/decide`) |
| `A / D` or `← / →` | Steer Left / Right | `E` | Toggle Built-In Manhattan Expert Driver |
| `1 / 2 / 3 / 0` | Nav Intent: Left / Straight / Right / Auto-Route | `K` | Toggle 9-Camera + 6-DOF IMU Dataset Recorder |
| `Space` | Brake | `V` | Toggle Live 9-Camera PiP Wall |
| `C` | Cycle View (Chase / Hero / Hood / POV / Bird's-Eye) | `L` | Cycle Lighting (Golden Hour / Noon / Night) |
| `R` / `F` | Respawn / Upright Vehicle | `H` | Show / Hide Controls HUD |

---

## FSD v2 Upgrade: Temporal Waypoint Planning + Pure Pursuit + DAgger

To close the sim-to-real gap and eliminate single-frame classifier jitter inside Godot 4.7, **FSD v2** ([fsd_v2_model.py](src/autopilot/fsd_v2_model.py), [train_fsd_v2.py](src/autopilot/train_fsd_v2.py), [expert_driver.gd](sim/godot_tesla_world/scripts/expert_driver.gd)) replaces static 1-frame steering classification with a full Tesla-style closed-loop stack:

- **Synchronized 224×168 FSD Cameras:** All 4 primary driving cameras (`front_wide`, `front_main`, `left_pillar`, `right_pillar`) render at full `224×168` resolution on the exact same frame (`~15 Hz` bridge loop), eliminating the previous `96×72` blur and 150 ms cross-camera desync.
- **Temporal GRU + 8-Waypoint Trajectory Planner (`TeslaFSDv2Model`):** `2,015,093` params (`4.07 MB` FP16 ONNX) combining a shared `MobileNetV3-Small` visual encoder, a 6-dim ego/navigation-intent MLP (`speed`, one-hot `nav_cmd`, `prev_steer`, `yaw_rate`), and a stateful **256-dim `GRUCell`** predicting **8 ego-frame future waypoints** out to 30 m (`[(lat_right, fwd_z)]`), target speed, and hazard probability.
- **Curvature-Aware Pure Pursuit + Speed PID + TLSC (`sim_server.py`):** Converts the predicted 8-waypoint trajectory into smooth steering using the Model Y's exact `2.89 m` wheelbase (with tighter lookahead and `20 km/h` cornering caps in 90° turns), plus Traffic Light Signal Control (`red_light`) and vision-verified green-light launch probing.
- **Live 3D Trajectory Ribbon:** Renders the predicted blue/amber Tesla FSD driving path on Visual Layer 2 (visible to the chase viewer, invisible to exterior FSD cameras).
- **Automated DAgger Data Collection & Closed-Loop Eval:** Collected **2,400 synchronized 4-camera Manhattan frames** (exact 800/800/800 Golden Hour / Noon / Night split, 163 DAgger perturbation-recovery episodes, 448 red-light stops, 785 hazard frames) directly from Godot.

| FSD v2 Metric | Verified Result |
| :--- | :---: |
| **Model Footprint** (`artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx`) | **4.07 MB** (`2.015M` params, PyTorch↔ONNX max diff `7.63e-6`) |
| **Pure CPU Inference Latency** (`onnxruntime`, 4 × 224×168 + GRU) | **3.53 ms median** (`4.84 ms` p95 → **283.1 FPS**) |
| **Live Godot Bridge Latency** (HTTP + 4× JPEG decode + ONNX + Pure Pursuit) | **7.3–7.6 ms** (~130 Hz headroom, polled at 15 Hz) |
| **40s Closed-Loop Manhattan Eval** (`--eval-fsd=40`) | **0.29 m** mean lane error (**0.04 m** at 44.7 km/h cruise), **0 collisions** |
| **60s Multi-Block Eval (with Red-Light Stop & Green Launch)** | **366.8 m** driven (`22.0 km/h` avg incl. 17s red stop), **0 collisions**, **8.91 m** min clearance |

### Native Rust Zero-Copy GDExtension Runtime (`rust/fsd_runtime/`)

To eliminate every millisecond of peripheral overhead around the neural network (HTTP localhost IPC, JSON serialization, Base64 encoding, Pillow JPEG decode, and Python GIL jitter), the entire live inference + Pure Pursuit runtime is implemented in **Rust** ([core.rs](rust/fsd_runtime/src/core.rs), [lib.rs](rust/fsd_runtime/src/lib.rs)) and loaded directly inside Godot 4.7 via [fsd_runtime.gdextension](sim/godot_tesla_world/fsd_runtime.gdextension):

- **Zero-Allocation Hot Path:** Pre-computed 256-entry ImageNet RGB lookup tables + a single reusable `[1, 4, 3, 168, 224]` `f32` buffer convert all 4 raw Godot `SubViewport` pixel arrays directly into an ONNX `TensorRef` in **`0.15 ms` (150 µs)**.
- **Performance-Core ONNX Runtime (`ort 2.0`):** Configures `AutoDevicePolicy::PreferCPU` + CPU Memory Arena + memory pattern + intra-op spinning (`4.52 ms` median total / `221.2 FPS` in [rust_benchmark.json](artifacts/fsd_v2/rust_benchmark.json)).
- **100% Standalone Inside Godot:** Pressing `P` in Godot runs FSD v2 natively at **~15–20 Hz with zero Python server process running** (and gracefully falls back to `sim_server.py` if the native library isn't built on another platform, or when `--force-http` is passed).

| 60-Second Closed-Loop Manhattan Eval (`--eval-fsd=60`) | Python HTTP Bridge (`sim_server.py`) | **Native Rust GDExtension (`libfsd_runtime`)** | Performance Gain |
| :--- | :---: | :---: | :---: |
| **External Server Process** | Python + HTTP + JPEG + Base64 | **None (100% In-Process)** | Eliminated |
| **Peripheral Preprocess Overhead** | ~4.00 ms *(+ Godot JPEG encode)* | **`0.15 ms`** *(pre-computed LUT, zero-alloc)* | **~26.7× faster** |
| **Mean End-to-End Decision Latency** | 7.60 ms | **`4.72 ms`** *(4.52 ms standalone / 221.2 FPS)* | **1.61× faster (−37.9%)** |
| **Effective Live Control Rate (60s)** | 6.6 Hz *(398 updates)* | **`15.1 Hz` *(904 updates)*** | **2.27× denser** |
| **60s Mean Lane-Centering Error** | 3.20 m *(drifted after turn)* | **`0.40 m`** *(`0.01 m` stop #1, `0.26 m` stop #2)* | **8.0× tighter (−87.5%)** |
| **Collisions / Min Obstacle Clearance** | 0 / 8.91 m | **`0` / `9.12 m`** | Zero collisions |

#### Full-Stack Performance Progression (Cloud VLM → Native Rust FSD v2)

| Stage / Runtime | Model Size | End-to-End Latency | Throughput | Speedup vs. Cloud VLM | Closed-Loop Driving (Godot 4.7 NYC) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cloud Decision Teacher** (`pplx-decider-v1.3:free`) | Cloud API | 325.8 ms | 3.1 FPS | 1.0× | Too slow for closed-loop control |
| **Phase 1: 8-Cam Distilled** (`tesla8_hybrid_fp16.onnx`, Python) | 4.26 MB | ~16–25 ms *(8.67 ms pure ORT)* | 115.4 FPS *(pure)* | ~37.6× | Stateless 1-frame; drifted / oscillated |
| **Phase 3a: FSD v2.0 Temporal** (`tesla_fsd_v2_fp16.onnx`, Python HTTP) | 4.07 MB | 7.60 ms *(3.53 ms pure ORT)* | 131.6 Hz *(6.6 Hz live)* | ~42.9× | 0 collisions; 0.29 m (40s) / 3.20 m (60s) |
| **Phase 3b: FSD v2.0 Temporal** (`tesla_fsd_v2_fp16.onnx`, **Rust GDExt**) | 4.07 MB | 4.72 ms *(4.52 ms standalone)* | 221.2 FPS *(15.1 Hz live)* | ~69.0× | 0 collisions; 0.40 m lane err across 60s (missed 90° turn) |
| **Phase 4.1: FSD v2.1 4-Cam Sim+Real** (`tesla_fsd_v2_1_cotrain_fp16.onnx`, **Rust**) | 4.07 MB | 4.31 ms *(3.95 ms standalone)* | 253.0 FPS *(15.1 Hz live)* | ~75.6× | Full 90° urban turn + 314.8 m; 34.5% real steer (`0.1622` MAE) |
| **Phase 4.2: FSD v2.2 8-Cam 360°** (`tesla_fsd_v2_2_8cam_fp16.onnx`, **Rust**) | **5.26 MB** | **7.63 ms** *(5.45 ms standalone · 0.25 ms 8-cam LUT)* | **183.3 FPS *(15.1 Hz live)*** | **~42.7×** *(all 8 cams!)* | **0 collisions; 0.46 m 60s lane err (`0.01 m` stop) + 47.5% real steer (60% Yaak EV CAN · `0.1351` MAE)!** |

---

### Phase 4: Unified Sim + Real Co-Training (`FSD v2.1`) — Eliminating Sim Overfitting

A key scientific question after Phase 3 was whether training exclusively on Godot Manhattan trajectories caused `fsd_v2.0` to overfit to our simulator. Measuring `fsd_v2.0` zero-shot on the **200 strictly held-out real-world multi-city test frames** (`Argoverse 2`, `Yaak L2D`, `OpenScene/nuPlan Mini`, `CARLA`) confirmed it: real-world 3-way pedal accuracy fell to `21.0%` and steer MAE rose to `0.2184`.

In **Phase 4** ([train_fsd_v2_cotrain.py](src/autopilot/train_fsd_v2_cotrain.py)), we solved both sim overfitting and 90° intersection under-steering in one drop-in `4.07 MB` ONNX model (`tesla_fsd_v2_1_cotrain_fp16.onnx`):
1. **Backbone Warm-Start:** Initialized all **240** `MobileNetV3-Small` feature tensors from `artifacts/tesla8/tesla8_hybrid.pt` (multi-city VLM + CAN weights).
2. **Student-in-the-Loop DAgger Round 2 (`--dagger-r2=600`):** Let our live native Rust `FSD v2.0` drive across Golden Hour, Noon, and Night while `ExpertDriver` labeled 600 recovery trajectories on the exact off-center turn states visited by the student (`3,000` total Godot frames).
3. **Joint Sim + Real Co-Training:** Paired every 6-step temporal Godot BPTT batch with a real-world 4-domain batch using exact **bicycle-model kinematic waypoints** ($L = 2.89\text{ m}$), **OpenRouter VLM soft hazard distillation** (`teacher_hazard_prob`), zero `prev_steer`/`nav_cmd` leakage on real frames, strong **visual domain randomization** (`ColorJitter`, `RandomGrayscale`, `GaussianBlur`), and **35% ego-speed dropout**.

#### Dual-Domain Progression: Sim-Only `v2.0` → 4-Cam `v2.1` → Full 8-Cam 360° `v2.2`

| Evaluation Domain & Metric | `FSD v2.0` (4-Cam Sim-Only) | `FSD v2.1` (4-Cam Co-Train) | **`FSD v2.2` (8-Cam 360° Co-Train)** | Net Gain (`v2.0 → v2.2`) |
| :--- | :---: | :---: | :---: | :---: |
| **Real 200 Held-Out: Steer MAE** *(lower = better)* | 0.2184 | 0.1622 | **`0.1351`** *(best of all models!)* | **−38.1% error** |
| **Real 200 Held-Out: Exact 5-Way Steer Acc** | 26.0% | 34.5% | **`47.5%`** *(Yaak **60%**, CARLA **54%**, nuPlan **44%**, AV2 **32%**)* | **+21.5 pp** |
| **Real 200 Held-Out: Within-1-Bucket Steer Acc** | — | 80.0% | **`82.0%`** *(CARLA **92%**, Yaak **80%**)* | Strong directional alignment |
| **Real 200 Held-Out: 3-Way Pedal Acc** | 21.0% | 45.0% | **`52.0%`** *(Yaak 56%, CARLA/nuPlan 52%)* | **+31.0 pp (2.48×)** |
| **Godot Sim Val: Waypoint Lateral MAE / Hazard** | 0.91 m / 86.9% | 1.68 m / 79.3% | **`0.69 m` / `90.3%`** | **Best sim geometry too!** |
| **Pure-Rust Zero-Copy Latency** ([rust_benchmark_v2_2_8cam.json](artifacts/fsd_v2/rust_benchmark_v2_2_8cam.json)) | 4.52 ms (4-cam) | 3.95 ms (4-cam) | **`5.45 ms` (`183.3 FPS`, 8-cam · `0.25 ms` LUT)** | 2× cameras, <1.5 ms cost |
| **Live Godot 60s Rust Eval: Lane Err / Collisions** | 0.40 m / `0` | 1.14 m / `1` *(90° turn)* | **`0.46 m` / `0`** *(`0.01 m` stop #1, `247.6 m`, `903` ticks)* | **0 collisions, 360° vision** |

```bash
# 1. Collect 600 Student-in-the-Loop DAgger Round 2 frames with live Rust FSD v2.0
/Applications/Godot.app/Contents/MacOS/Godot --path sim/godot_tesla_world --windowed --resolution 640x480 -- --dagger-r2=600

# 2. Run Phase 4 Unified Sim + Real Co-Training & export drop-in FP16 ONNX (4.07 MB)
uv run python -m autopilot.train_fsd_v2_cotrain --epochs 16 --seq-len 6 --real-weight 1.25

# 3. Verify live inside Godot 4.7 via Zero-Copy Rust GDExtension (auto-loads v2.1, zero Python!)
/Applications/Godot.app/Contents/MacOS/Godot --path sim/godot_tesla_world --windowed --resolution 1280x720 -- --eval-fsd=60
```

> [!TIP]
> **Why Same Weights Drove 8× Straighter in Rust:** Changing the neural weights wasn't the only factor—cutting peripheral IPC/JPEG overhead doubled the closed-loop control frequency (`6.6 Hz → 15.1 Hz`) and eliminated variable frame-to-control lag. In closed-loop vehicle control, tighter phase margin lets Pure Pursuit damp lateral perturbations before they compound across intersections.

```bash
# Build & install the native Rust GDExtension for Godot 4.7 (macOS / Linux)
./rust/build_godot_ext.sh

# Run standalone pure-Rust 200-frame zero-copy latency benchmark
./rust/fsd_runtime/target/release/bench_fsd artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx artifacts/fsd_v2/rust_benchmark.json cpu 0

# Run 60s closed-loop FSD v2 eval directly in Godot (ZERO Python server needed!)
/Applications/Godot.app/Contents/MacOS/Godot --path sim/godot_tesla_world --windowed --resolution 1280x720 -- --eval-fsd=60
```

---

## Phase 4.3: Real Midtown Manhattan GIS, Turn-Mastery FSD v2.3 & Self-Healing Feedback Loop

To move beyond synthetic grids and close the live test-to-retrain loop, Phase 4.3 overhauled the simulator, controller, and training objective:

- **Real Official NYC Open Data Midtown Manhattan 3D World & Grab3D Photorealistic Streetscape** ([fetch_manhattan_osm.py](sim/assets_src/fetch_manhattan_osm.py), [fetch_grab3d_assets.py](sim/assets_src/fetch_grab3d_assets.py), [optimize_grab3d_blender.py](sim/assets_src/optimize_grab3d_blender.py), [manhattan_graph.gd](sim/godot_tesla_world/scripts/manhattan_graph.gd), [world_builder.gd](sim/godot_tesla_world/scripts/world_builder.gd)): **2,832 photogrammetric DoITT building footprints** extruded to exact roof heights (33rd–59th St), **530 real one-way/two-way streets**, **321 intersections**, **12 parks** with real 3D Grab3D **Oak / Maple / Birch trees & hedges**, **2,334 batched NYC road signs**, **2,230 batched Grab3D CC0 realistic NYC sidewalk props** (`396` fire hydrants, `112` bus stop shelters, `393` trash cans, `321` parking meters, `207` benches, `148` street planters, `126` avenue trees, mailboxes, newspaper stands, bollards, kiosks & `13` subway entrances), single-sided 4-corner traffic/WALK gantries, **24 photorealistic Blender-optimized rigged Grab3D CC0 human pedestrians** (8 realistic commuters with `walk` & `run` animations, 4-state sidewalk/curb/crosswalk behavior), and an interactive **`[M]` Midtown Navigation Map** ([manhattan_nav_map.gd](sim/godot_tesla_world/scripts/manhattan_nav_map.gd)) with clickable NYC landmarks and live A\* turn-by-turn routing.
- **Turn-Mastery FSD v2.3, Two-Way Mastery & Anti-Inertia-Trap Training** ([train_fsd_v2_3_manhattan.py](src/autopilot/train_fsd_v2_3_manhattan.py), [tesla_fsd_v2_3_8cam_fp16.onnx](artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp16.onnx)): co-trained `8,454` Midtown + DAgger R2 + Two-Way Double-Yellow (`W 42/34/57 St`, `Central Park S`, `Park Ave`) + Grab3D + sanitized feedback 8-camera frames jointly with `1,905` real multi-city frames (`real_weight = 1.25`, frozen MobileNetV3 early visual stem). Decouples the neural Hazard Head strictly to physical obstacles (`90.1%` unseen-route hazard accuracy) with `45%` speed dropout + `35%` counterfactual stopped-launch (`0–1.5 km/h`) augmentation to eliminate speed-conditioned green-light phantom-braking deadlocks (`-58.4%` phantom-brake cost, `6.22 ms` / `161 FPS` ONNX FP16). Directed A\* enforces **100% strict NYC one-way legality** across the strongly-connected legal Midtown graph (`90/90` POI routes strictly legal, zero wrong-way routing), and routes pre-position into and exit cleanly into the **closest legal turn lane**.
- **Silky Continuous EV Cruise, Turn Signals & Autonomous Reverse `[R]`** ([core.rs](rust/fsd_runtime/src/core.rs), [tesla_model_y.gd](sim/godot_tesla_world/scripts/tesla_model_y.gd), [tesla_hud.gd](sim/godot_tesla_world/scripts/tesla_hud.gd)): replaced the discontinuous bang-bang speed PID with a continuous feedforward EV cruise controller (cutting cruise jerk from `6.9 m/s³ HARSH` down to `0.0–0.2 m/s³ SMOOTH`), added flush 3D amber turn signals + HUD green arrows for both turns and pre-turn lane changes (`[` / `]` manual override), added a rear-sensor-verified **Autonomous Reverse `[R]`** 3-point unstuck maneuver with white backup lights, and eliminated parked IMU HUD flicker with stationary deadband + 10 Hz monospace readouts.
- **Self-Healing Feedback Loop, Mistake Penalties & Dual Odometer** ([retrain_from_feedback.sh](scripts/retrain_from_feedback.sh)):
  - Live **Auto-Stuck / Failure Watchdog** automatically reports stalls/off-route events, hands driving to the **Expert Teacher** to rescue the car while recording every 5 Hz recovery frame, and resumes Neural FSD with a fresh GRU state.
  - Real-time **AI Mistake Penalty & Improvement Scoreboard** penalizes pedestrian hits (`-100`), car collisions (`-75`), red-light runs (`-40`), curb mounts (`-35`), and stalls (`-25`) using soft-capped penalty weights (`<= 2.2×`), **contrastive mistake-repulsion loss**, strict **on-road feedback hygiene filtering** (`<= 2.2 m` lane error, excluding reverse-gear sign flips), and **group-budgeted epoch sampling** (`65%` clean Midtown+DAgger R2 / `22%` bug reports / `13%` live feedback) to prevent catastrophic forgetting—auditing every retrain with a verified **Before → After Mistake Improvement Score (`0–100%`)**.
  - Persistent **Dual Odometer** (`TRAIN` vs. `TEST` vs. `NEW` feedback miles + `⚡RETRAIN READY` indicator), one-click **`[B]` Report FSD** snapshots, **`[G]` Continuous Live Feedback**, automatic pre-retrain **known-good model backups** + instant rollback ([rollback_fsd_model.sh](scripts/rollback_fsd_model.sh)), and a **One-Click `⚡ Retrain NOW [T]`** button ([train_and_relaunch_sim.sh](scripts/train_and_relaunch_sim.sh)) that saves the odometer, closes the simulator to free Apple Silicon MPS memory, runs the sanitized feedback retrain in a live Terminal window, plays a completion chime, and **automatically reopens the simulator** with the newly trained ONNX model & verified Improvement Score.

---

## Quick Start & Direct Model Downloads

All pre-trained FP16-weight ONNX releases—led by **FSD v3.0 Pure End-to-End Neural** ([`tesla_fsd_v3_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx), `6.95 MB`, `168 FPS` CPU) alongside FSD v2.0–v2.3 and Phase 1 `tesla8`—are included in the repository and available for direct download below (see [MODEL_CARD.md](MODEL_CARD.md) or the [Live Project Page](https://pri-te-sh.github.io/tesla-fsd-distill/#models)).

### 1. Install Dependencies (Mac / Windows / Linux)

```bash
git clone https://github.com/pri-te-sh/tesla-fsd-distill.git
cd tesla-fsd-distill
uv sync --python 3.12
# Optional (macOS/Linux): build/refresh the native Rust GDExtension (already pre-built for Apple Silicon macOS)
./rust/build_godot_ext.sh
```

### 2. Run FSD v3.0 Live in the Closed-Loop Godot 4.7 NYC Simulator

**Fastest Path (Native Zero-Copy Rust — Zero Server Needed!):**
Open [sim/godot_tesla_world/project.godot](sim/godot_tesla_world/project.godot) in **Godot 4.7**, hit **Play**, and press **`P`**! `RustFsdEngine` automatically loads `artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx` natively in-process at **`~5.95 ms` (`168 FPS`)** with **zero rule-based overrides or oracle signal flags**, live camera-only `TL:GRN / YEL / RED` telemetry, glowing 3D trajectory ribbon, interactive **`[M]` Midtown Manhattan map**, **`[B]` FSD issue reporter**, **`[G]` live feedback loop**, **`[T]` one-click retrain**, and **`[E]` Expert Teacher**.

### 3. Or Download Just the `.onnx` Model & Run Standalone Python CPU Inference

```bash
curl -LO https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx
pip install onnxruntime numpy
python -c "
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession('tesla_fsd_v3_8cam_fp16.onnx', providers=['CPUExecutionProvider'])
imgs = np.zeros((1, 8, 3, 168, 224), dtype=np.float32)
ego  = np.array([[0.5, 0, 0, 0,1,0, 1.0, 0,0, 0, 0,0.67, 0,0.83]], dtype=np.float32)
h    = np.zeros((1, 384), dtype=np.float32)
wps, spd, haz, tl, ctrl, h_out = sess.run(None, {'images': imgs, 'ego_state': ego, 'hidden_in': h})
print('Direct Controls [steer, thr, brk]:', np.round(ctrl[0], 3), '| Vision TL [G,Y,R]:', np.round(tl[0], 3))
"
```

**Optional — Python HTTP Bridge & Local Ollama AI City Director:**
```bash
# Only needed if running without the Rust GDExtension, comparing Phase 1 8-cam models,
# or enabling the Local Dual-Model Ollama AI NPC City Director (d1-omni:600m + gemma4:e2b)
uv run python -m autopilot.sim_server
```

### 4. Explore the Interactive Neural Visualizer & Live Project Page

- **Live Project Showcase (GitHub Pages):** Visit **[pri-te-sh.github.io/tesla-fsd-distill](https://pri-te-sh.github.io/tesla-fsd-distill/)** or open [docs/index.html](docs/index.html) locally.
- **Interactive FSD v3.0 Layer Flow (zero-dependency):** Open [docs/neural_visualizer.html](docs/neural_visualizer.html) (or [live online](https://pri-te-sh.github.io/tesla-fsd-distill/neural_visualizer.html)) to scrub 48 real Midtown frames and inspect Stage 0, Stride-8 Front Skip, `2×4` CoordConv strips, live `8×8` Cross-Camera Attention, and the 384-dim GRU grid.
- **Interactive Streamlit 8-Camera Inspector:** Inspect individual frames across all 4 unified real/sim domains, compare the pure-distilled vs. hybrid ONNX students side-by-side against ground-truth telemetry, or query the live cloud teacher:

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
├── MODEL_CARD.md                      # Complete FSD v3.0 Model Card, ONNX I/O spec & Model Zoo downloads
├── artifacts/
│   ├── fsd_v3/                        # Phase 5 FSD v3.0 Pure End-to-End Neural ONNX & benchmarks (Latest!)
│   │   ├── tesla_fsd_v3_8cam_fp16.onnx       # FSD v3.0 Pure E2E 8-Cam Spatial-Attention (6.95 MB, 168 FPS CPU)
│   │   ├── tesla_fsd_v3_8cam_report.json     # Training val + untouched 200-frame real test (47.5% / 78.0% W1)
│   │   └── eval_2mile_report.json            # Verified 2.16-mile Midtown pure E2E benchmark (0.88 m lane err)
│   ├── fsd_v2/                        # Phase 3/4 FSD v2.0–v2.3 ONNX students & benchmarks
│   │   ├── tesla_fsd_v2_3_8cam_fp16.onnx     # Phase 4.3 Midtown Turn-Mastery 8-Cam FSD v2.3 (5.26 MB, ~6 ms Rust)
│   │   ├── tesla_fsd_v2_3_8cam_report.json   # Phase 4.3 Midtown val, 200-frame real test & mistake audit report
│   │   ├── tesla_fsd_v2_2_8cam_fp16.onnx     # Phase 4.2 Full 8-Cam 360° FSD v2.2 (5.26 MB, 183 FPS Rust)
│   │   ├── tesla_fsd_v2_1_cotrain_fp16.onnx  # Phase 4.1 4-Cam Sim+Real Co-Trained FSD v2.1 (253 FPS Rust)
│   │   ├── tesla_fsd_v2_fp16.onnx     # Phase 3 Sim-Only FSD v2.0 baseline (221 FPS Rust)
│   │   ├── fsd_v2_2_8cam_report.json  # 8-cam 200-frame real-world & sim validation report
│   │   ├── rust_benchmark_v2_2_8cam.json     # Pure-Rust 8-cam zero-copy benchmark (5.45 ms / 183 FPS)
│   │   ├── cotrain_report.json        # Dual-domain 200-frame real-world comparison (v2.0 vs v2.1)
│   │   ├── rust_benchmark_v2_1.json   # Pure-Rust 4-cam v2.1 benchmark (3.95 ms / 253 FPS)
│   │   ├── rust_benchmark.json        # Pure-Rust v2.0 benchmark (4.52 ms / 221 FPS)
│   │   ├── train_report.json          # Phase 3 MPS training metrics & ONNX parity report
│   │   └── closed_loop_eval.json      # 60s standalone native Rust 8-cam Godot 4.7 NYC eval report
│   └── tesla8/                        # Phase 1 8-cam VLM-distilled ONNX students (4.26 MB, >115 FPS)
│       ├── tesla8_distill_fp16.onnx   # Pure VLM-distilled student (alpha=0.0, 123 FPS CPU)
│       ├── tesla8_hybrid_fp16.onnx    # Hybrid VLM + telemetry student (alpha=0.85, 115 FPS CPU)
│       └── *.json                     # Training summaries & held-out CPU benchmark reports
├── rust/
│   ├── build_godot_ext.sh             # One-command release build & install into Godot bin/
│   └── fsd_runtime/                   # Native Rust Godot 4.7 GDExtension (godot 0.5 + ort 2.0)
│       ├── src/core.rs                # Zero-alloc LUT normalizer + ORT GRU + Pure Pursuit PID
│       ├── src/lib.rs                 # `RustFsdEngine` GDExtension class exposed to GDScript
│       └── src/bin/bench_fsd.rs       # Standalone pure-Rust 200-frame benchmark CLI
├── src/autopilot/
│   ├── fsd_v2_model.py                # TeslaFSDv2Model (4-cam CNN + Ego MLP + 256-d GRUCell -> 8 WP)
│   ├── train_fsd_v2.py                # Phase 3 unrolled 6-step BPTT trainer & FP16-weight ONNX exporter
│   ├── train_fsd_v2_cotrain.py        # Phase 4.1 4-cam Sim+Real co-trainer (tesla8 warm-start + VLM KD)
│   ├── train_fsd_v2_2_8cam.py         # Phase 4.2 Full 8-cam 360° co-trainer (mirror aug + balanced CE)
│   ├── visualize_neural_flow.py       # Real forward-pass activation extractor, GIF & HTML generator
│   ├── sim_server.py                  # Live HTTP bridge (:8785), Pure Pursuit/TLSC & Ollama NPC Director
│   ├── schema.py                      # Structured decision schema, discretization & response formatting
│   ├── step1_prepare_*.py             # Dataset downloaders (Argoverse 2, Yaak L2D, OpenScene, CARLA)
│   ├── step1_unify_datasets.py        # Canonical 8-camera Tesla surround-ring mapper
│   ├── step2_label_8cam.py            # OpenRouter Decisions API + local Ollama fallback teacher labeler
│   ├── tesla8_model.py                # Shared-backbone MobileNetV3-Small 8-camera student (2.11M)
│   ├── step3_train_8cam.py            # Multi-task hybrid KL + soft-BCE + Smooth-L1 trainer
│   ├── step4_export_8cam.py           # Opset 17 FP16-weight ONNX exporter & CPU benchmarker
│   └── app.py                         # Interactive Streamlit 8-camera dataset & inference explorer
├── sim/
│   ├── assets_src/                    # Procedural Blender Model Y Juniper & PBR texture generators
│   └── godot_tesla_world/             # Godot 4.7 infinite NYC Manhattan 9-cam + 6-DOF IMU simulator
│       └── scripts/expert_driver.gd   # Grid-aware Manhattan Expert Driver & DAgger trajectory generator
├── docs/
│   ├── neural_visualizer.html         # Standalone interactive neural-layer flow visualizer (real activations)
│   └── assets/                        # Hero logo, FSD v2 driving GIF, neural flow GIF & screenshots
├── .env.example                       # Optional OpenRouter / Ollama configuration template
└── pyproject.toml                     # uv / Python 3.12 project definition
```

---

## Scientific Takeaways, Honest Limitations & Phase 4 Roadmap

### Key Scientific Lessons Learned Across Phases 1–3
1. **Offline Accuracy ≠ Closed-Loop Control:** Moving from a stateless 8-camera steering classifier (`tesla8`) to a stateful temporal 8-waypoint planner (`fsd_v2`) + geometric Pure Pursuit cut lane-centering error to `0.04–0.29 m` and eliminated steering oscillation—even with half as many cameras (`4` vs `8`) and `2.4×` faster CPU inference (`3.53 ms`).
2. **Causal Confusion & The Zero-Speed Inertia Trap:** When `speed_kmh` is fed into a behavioral-cloning network trained on driving logs with red-light stops, the network learns `speed ≈ 0 ⇒ target_speed = 0`, permanently latching at its first green light (especially when distant traffic-light bulbs shrink to ~1 pixel at `224×168`). Separating Traffic Light Signal Control (`red_light`) and applying a vision-verified counterfactual speed probe on green lights resolved the inertia lock while preserving `0` collisions.
3. **Pure Pursuit Lookahead Geometry:** A single long lookahead (`9–13 m`) stabilizes high-speed straight avenues (`45 km/h`) but cuts diagonally across 90° urban intersection corners; shortening lookahead (`4.5–7.2 m`) and capping speed (`20 km/h`) whenever predicted waypoint curvature rises keeps turns smooth without sacrificing highway stability.
4. **Weight-Only FP16 vs. Static INT8 PTQ on MobileNetV3:** Post-training static INT8 quantization without QAT severely degrades MobileNetV3-Small's Hardswish + Squeeze-and-Excite depthwise layers, whereas FP16-weight / FP32-compute ONNX cuts model size in half (`4.07–4.26 MB`) with `< 8e-6` numerical drift and `3.5–8.7 ms` CPU latency.

### Current Limitations & Phase 4 Next Steps
- **Sim-Only Specialization (Overfitting to Godot) in `fsd_v2`:** Right now, `tesla_fsd_v2_fp16.onnx` was trained exclusively on Godot Manhattan trajectories (`data/godot_fsd_v2/`), while `tesla8_hybrid_fp16.onnx` was trained on the 4 real/sim datasets (`data/unified_8cam/`). Consequently, `fsd_v2` drives smoothly in Godot but is overfit to Godot's visual style.
- **Phase 4 — Unified Sim + Real Co-Training (`FSD v2.1`):** Warm-start `TeslaFSDv2Model` from `tesla8_hybrid`'s multi-city backbone and co-train jointly on real-world multi-city frames (with VLM soft hazard targets + kinematically synthesized waypoints) + Godot DAgger sequences + strong visual domain randomization, evaluated simultaneously on held-out real dashcams *and* closed-loop Godot driving.
- **Iterative Student-in-the-Loop DAgger (Round 2):** Let `fsd_v2` drive autonomously while `expert_driver.gd` labels its off-center recovery trajectories inside 90° intersections to sharpen tight urban cornering even further.

---

## Model Card, Downloads, Author & Citation

> Full standalone specification & quick-start guide: **[MODEL_CARD.md](MODEL_CARD.md)** · Interactive showcase: **[pri-te-sh.github.io/tesla-fsd-distill](https://pri-te-sh.github.io/tesla-fsd-distill/)**

### Released Model Zoo (Direct `.onnx` Downloads)

| Release | Direct Download | Cameras | Control Paradigm | Params / Size | CPU Latency | Key Verified Result |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **FSD v3.0** *(Latest)* | [**`tesla_fsd_v3_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx) | **8-Cam** | **100% Pure End-to-End Neural** *(Zero rules / oracles)* | `3.62M` / **`6.95 MB`** | **`5.95 ms`** *(168 FPS)* | **2.16 mi:** `0.88 m` err, `1` curb, `36` vision red stops · **Real 200f:** **`47.5%` / `78.0%` W1** |
| **FSD v2.3** | [`tesla_fsd_v2_3_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp16.onnx) | 8-Cam | 8-WP + Rust Pure Pursuit + Oracle TL | `2.61M` / `5.26 MB` | `5.62 ms` *(178 FPS)* | 2.16 mi: `3.70 m` err, `96.4%` autonomy, `76.5%` real W1 |
| **FSD v2.2** | [`tesla_fsd_v2_2_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_2_8cam_fp16.onnx) | 8-Cam | 8-WP + Rust Pure Pursuit | `2.61M` / `5.26 MB` | `5.45 ms` *(183 FPS)* | `0.1351` real Steer MAE, `82.0%` real W1 |
| **FSD v2.1** | [`tesla_fsd_v2_1_cotrain_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_1_cotrain_fp16.onnx) | 4-Cam | 8-WP + Rust Pure Pursuit | `2.02M` / `4.07 MB` | `3.95 ms` *(253 FPS)* | `0.1622` real Steer MAE, 90° turn (`314.8 m`) |
| **FSD v2.0** | [`tesla_fsd_v2_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx) | 4-Cam | 8-WP + Pure Pursuit | `2.02M` / `4.07 MB` | **`3.53 ms`** *(283 FPS)* | `0.29 m` 60s sim err, `0` collisions |
| **Phase 1 Hybrid** | [`tesla8_hybrid_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_hybrid_fp16.onnx) | 8-Cam | Stateless VLM KD ($\alpha=0.85$) | `2.11M` / `4.26 MB` | `8.67 ms` *(115 FPS)* | `38.0%` GT steer (`50%` EV CAN), `58.5%` pedal |
| **Phase 1 Distill** | [`tesla8_distill_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_distill_fp16.onnx) | 8-Cam | Stateless Pure VLM KD ($\alpha=0.0$) | `2.11M` / `4.26 MB` | `8.13 ms` *(123 FPS)* | `80.5%` teacher hazard agree |

### FSD v3.0 Model Card Summary

| Field | Details |
| :--- | :--- |
| **Author** | **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)) |
| **Primary Model** | `TeslaFSDv3Model` ([`tesla_fsd_v3_8cam_fp16.onnx`](artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx), `3,616,765` params, `6.95 MB` FP16-weight ONNX, `5.95 ms` / `168 FPS` Rust CPU) |
| **Architecture** | 8-Cam `MobileNetV3-Small` + 2D `CoordConv` + learned `2×4` spatial strips + stride-8 (`21×28`) front skip + 4-head 360° Cross-Camera Self-Attention + 14-d coarse map/IMU MLP + 384-d `GRUCell` → Direct Controls `[3]`, Vision Traffic Light `[G/Y/R]`, Physical Hazard `[1]`, Target Speed `[1]`, 8-WP BEV `[8, 2]` |
| **Embedded ONNX Metadata** | Author, handle (`pri-te-sh`), repository/homepage URLs, version (`3.0.0`), architecture, cameras, datasets, benchmarks, and license are stamped directly inside `producer_name`, `domain`, `doc_string`, and `metadata_props` of every `.onnx` artifact |
| **Training Data** | `3,600` clean Midtown GIS frames + `2,400` pure neural Student DAgger recovery frames + `1,905` real multi-city frames (**Argoverse 2**, **OpenScene / nuPlan Mini**, **Yaak L2D**, **CARLA Autopilot**); trained with `±1.2–1.8 m` Gaussian GPS noise + `25%` GPS dropout |
| **Intended Use** | Simulation research, edge-CPU multi-camera vision experiments, and end-to-end autonomy benchmarking. **Not intended for real-world vehicle deployment or safety-critical control.** |
| **License** | **MIT** for source code and simulator scripts ([LICENSE](LICENSE)); **CC BY-NC-SA 4.0** (non-commercial research) for the pre-trained `.onnx` model weights |

Inspect the embedded FSD v3.0 metadata directly from the `.onnx` file:

```bash
uv run python -c "import onnx; m = onnx.load('artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx'); print(m.producer_name, 'v' + m.producer_version, '|', {p.key: p.value for p in m.metadata_props})"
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
