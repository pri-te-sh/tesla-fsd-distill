# Model Card — Tesla FSD v5.2 ("Navigation-Conditioned High-Reliability Geo-BEV + Causal Longitudinal") & Model Zoo (`tesla-fsd-distill`)

> **Disclaimer:** Independent open-source research experiment by **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)). Not affiliated with, endorsed by, or connected to Tesla, Inc. **For simulation and edge-vision research only — never for real-world vehicle control.**

---

## Released Model Zoo (Direct Downloads)

Every pre-trained FP16-weight ONNX model is checked directly into GitHub so anyone can download a single `.onnx` file and run CPU inference immediately with `onnxruntime` or inside the Godot 4.7 NYC simulator:

| Release | File & Direct Download | Cameras | Control & Perception Paradigm | Params / Size | Rust / ORT CPU | Key Verified Benchmark |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **FSD v5.2** *(Latest — Nav-Conditioned Reliability + Causal Pedals + 4-Signal TL)* | [**`tesla_fsd_v5_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v5/tesla_fsd_v5_8cam_fp16.onnx) | **8-Cam 360°** | **Pure E2E + Calibrated 3D→`48×48` Geo-BEV + Ego-Warped Memory + `3×3` Ego-Corridor Pool + Navigation FiLM + Causal Pure-Perception Speed/Pedal Heads + Dual-Cam `20×56` 4-Signal TL Lock-On** *(Zero rules / Zero sim GT)* | `4.68M` / **`9.20 MB`** | **`12.42 ms`** *(80.5 FPS · `12.47 ms` live Rust)* | **2.16-mi Midtown (32 cars + 10 animals): `95.7%` autonomous miles (`2.06/2.16 mi`) · `+1,655` AI Score (`+2,650` vs v5.1) · `0.0%` Wrong-Way (`0/21,925`) · `0.34 m` lane err (`2.5%` dep) · `0.22 m` 2-way double-yellow (`0.5%` dep) · `0` curb hits · `2` veh collisions (−87%) · `8` stalls (−62%) · `41` red stops · `43` ped yields · `93.8%` 4-Signal TL (`94.3%` Red) · `1.13 m/s` vel MAE** |
| **FSD v4.0** *(Neural World View)* | [**`tesla_fsd_v4_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v4/tesla_fsd_v4_8cam_fp16.onnx) | **8-Cam 360°** | **Pure E2E + Live `6×32×32` BEV World Reconstruction** + Native `80×224` TL CNN *(Zero rules / Zero oracles)* | `5.15M` / **`9.89 MB`** | **`6.02 ms`** *(166 FPS)* | **2.16 mi Midtown (22 cars):** **`94.1%` autonomous miles** (`2.02/2.16 mi`), **`9` rescues** (−50% vs v3.0), **`7` stalls** (−56%), **`1` curb mount**, **`10` clean 90° turns**, `90%` Road / `54%` Double-Yellow / `4%` Veh BEV IoU |
| **FSD v3.0** *(Pure E2E Baseline)* | [**`tesla_fsd_v3_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx) | **8-Cam 360°** | **100% Pure End-to-End Neural** *(Zero rules / Zero oracles)* | `3.62M` / **`6.95 MB`** | **`5.95 ms`** *(168 FPS)* | **2.16 mi Midtown:** **`0.88 m` lane err** (`0.77 m` 1-way), `1` curb mount, `2` missed turns, `36` vision red stops, `47` ped yields, `+260` AI Score · **Real 200f test:** `47.5%` exact / `78.0%` W1 |
| **FSD v2.3** *(Midtown GIS Hybrid)* | [`tesla_fsd_v2_3_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp16.onnx) | 8-Cam 360° | 8-WP + Rust Pure Pursuit + Oracle TL | `2.61M` / `5.26 MB` | `5.62 ms` *(178 FPS)* | 2.16 mi Midtown: `3.70 m` lane err, `96.4%` autonomy, `76.5%` real W1 |
| **FSD v2.2** *(360° Co-Trained)* | [`tesla_fsd_v2_2_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_2_8cam_fp16.onnx) | 8-Cam 360° | 8-WP + Rust Pure Pursuit | `2.61M` / `5.26 MB` | `5.45 ms` *(183 FPS)* | `0.1351` real Steer MAE, `82.0%` real W1, `0.46 m` 60s sim err |
| **FSD v2.1** *(4-Cam Co-Trained)* | [`tesla_fsd_v2_1_cotrain_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_1_cotrain_fp16.onnx) | 4-Cam | 8-WP + Rust Pure Pursuit | `2.02M` / `4.07 MB` | `3.95 ms` *(253 FPS)* | `0.1622` real Steer MAE, 90° urban turn (`314.8 m`) |
| **FSD v2.0** *(Fastest 4-Cam Baseline)* | [`tesla_fsd_v2_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx) | 4-Cam | 8-WP + Pure Pursuit | `2.02M` / `4.07 MB` | **`3.53 ms`** *(283 FPS)* | `0.29 m` 60s sim err, `0` collisions (`366.8 m`) |
| **Phase 1 Hybrid** *(VLM Distilled)* | [`tesla8_hybrid_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_hybrid_fp16.onnx) | 8-Cam 360° | Stateless Discrete KD ($\alpha=0.85$) | `2.11M` / `4.26 MB` | `8.67 ms` *(115 FPS)* | `38.0%` GT steer (`50%` EV CAN), `58.5%` pedal |
| **Phase 1 Pure KD** *(VLM Only)* | [`tesla8_distill_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_distill_fp16.onnx) | 8-Cam 360° | Stateless Pure VLM KD ($\alpha=0.0$) | `2.11M` / `4.26 MB` | `8.13 ms` *(123 FPS)* | `80.5%` teacher hazard agreement, `40.1×` faster than cloud VLM |

---

## FSD v5.2 ("Navigation-Conditioned High-Reliability Geo-BEV + Causal Longitudinal") Model Card Specifications

| Field | Details |
| :--- | :--- |
| **Model Name** | `TeslaFSDv5Model` (`tesla_fsd_v5_8cam_fp16.onnx`) |
| **Author** | **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)) |
| **Project Page** | [pri-te-sh.github.io/tesla-fsd-distill](https://pri-te-sh.github.io/tesla-fsd-distill/) |
| **Parameters / Footprint** | `4,678,182` parameters *(smaller than v4.0's `5.15M`!)* · **`9.20 MB`** FP16-weight / FP32-compute ONNX (Opset 17) |
| **Architecture** | Weight-shared `MobileNetV3-Small` over 8 synced `224×168` HW4 cameras → **Multi-Resolution Exact 3D→BEV Geometric Camera Lifter (`GeometricBEVLifter`)** (`48×48`, `0.833 m/cell`, 3 heights: stride-2 `84×112` at `y=0.05 m` + stride-4/8 FPN `42×56` at `y=0.40 m` & `1.15 m`) → **Ego-Motion-Warped Recurrent 2D BEV Spatial Memory (`24×48×48`)** + 2D BEV UNet decoding **12 channels** (8 world + 2 `+1.5s` future + 2 `(vx, vz)` velocity) → **`3×3` Forward Ego-Corridor BEV Pool** (`[Near 0–8m, Mid 8–16m, Far 16–25m] × [Left, Ego, Right]` Avg+Max pooling directly over `d48 + bev_occ`) → **Dedicated Navigation Encoder & Route-Conditioned FiLM (`nav_film_bev`, `nav_film_h`)** conditioning BEV & temporal memory directly on `(nav_cmd, dist_to_turn, lane_change, is_two_way, gps_10m, gps_25m)` → **Locked Stage-A Native-Pixel Stride-1→4 (`20×56`) Dual-Camera 4-Signal Traffic-Light Localizer** (`front_main` + `front_wide`, 10× distractor suppression) → **Decoupled Lateral (`nav_steer_head`) & Causal Longitudinal (`pure_spd_head` + `long_ctrl_head`) Pure E2E Heads** (target speed depends ONLY on vision/BEV/hazard/signal/nav — zero dead-stop `speed_kmh` inertia leak!). |
| **ONNX Inputs** | `images`: `float32[1, 8, 3, 168, 224]` (ImageNet-normalized RGB, canonical 8-cam order)<br>`ego_state`: `float32[1, 14]` (speed, prev steer, yaw, nav turn, dist-to-turn, lane-change cue, two-way flag, 10m/25m route lookahead) — **zero obstacle or traffic-light oracles**<br>`hidden_in`: `float32[1, 384]` (recurrent GRU memory)<br>**`bev_mem_in`: `float32[1, 24, 48, 48]`** (ego-motion-warped previous 2D BEV spatial memory) |
| **ONNX Outputs** | `waypoints`: `float32[1, 8, 2]` (ego-frame 30 m BEV ribbon)<br>`target_speed`: `float32[1, 1]` (`m/s`, pure perception+nav)<br>`hazard_logit`: `float32[1, 1]` (physical obstacle probability via `sigmoid`)<br>`traffic_light_logits`: `float32[1, 3]` (attended dual-cam `[Green/Clear, Yellow, Red]`)<br>`controls`: `float32[1, 3]` (direct end-to-end `[steer, throttle, brake]`)<br>**`bev_occ`: `float32[1, 12, 48, 48]`** (ch `0..9` sigmoid `[road, curb, double_yellow, white_lane_lines, crosswalk, vehicle, pedestrian, animal, future_veh_1.5s, future_ped_animal_1.5s]`; ch `10..11` tanh `[vel_x_right, vel_z_fwd]` normalized by `15.0 m/s`)<br>**`tl_loc`: `float32[1, 3]`** (`[u_norm, v_norm, visible_prob]` exact predicted signal coordinates on `front_main`!)<br>`hidden_out`: `float32[1, 384]` · **`bev_mem_out`: `float32[1, 24, 48, 48]`** |
| **Training Data** | `15,657` hygiene-filtered BEV-labeled Midtown frames (`2,386` fresh navigation/two-way/traffic + `2,400` vivid 4-signal TL mastery + `4,773` base Midtown + `1,647` DAgger v5.0 + `1,951` live bug-report recoveries + `2,500` recent live feedback frames, zero GPS dropout!) + `1,905` real multi-city frames (**Argoverse 2**, **OpenScene/nuPlan**, **Yaak L2D**, **CARLA**). Trained across 3 progressive rounds with locked Stage-A 4-Signal TL CNN, asymmetric two-way double-yellow penalty, moving-approach braking (`4.5×`), and 48% counterfactual green-light launch supervision. |
| **Verified Performance** | **2.16-Mile Midtown City Test (denser `32` cars + `10` animals, shielded 4-signal intersections, Day/Golden/Night, ZERO rules / ZERO sim GT):**<br>• **`95.7%` Autonomous Miles** (`2.06 / 2.16 mi`, **+7.6 pp vs v5.1**, beating even v4.0's `94.1%` in lighter traffic!)<br>• **`+1,655` Net AI Score** (`+2,515` rewards vs `-860` penalties — **`+2,650 pt` leap over v5.1!**)<br>• **`0.0%` Wrong-Way Driving** (`0 / 21,925` samples, **`0` wrong-way events**)<br>• **`0.34 m` Overall Lane Error (`2.5%` dep)** & **`0.22 m` Two-Way Double-Yellow Error (`0.5%` dep — 90× lower than v5.1!)**<br>• **`0` Curb Mounts · `1` Off-Route · `2` Vehicle Collisions (−87% vs v5.1) · `5` Total Collisions (−82%) · `8` Stalls (−62%) · `9` Rescues (−64%) · `41` Clean Red Stops · `43` Pedestrian Yields · `22` Clean 100m Lane Locks**<br>• **`12.47 ms` live zero-copy Rust CPU** (`80.2 FPS`, `9.20 MB` FP16 ONNX)<br>**Perception & Validation Metrics:** **`0.353 m` Waypoint MAE** (`3.0×` tighter than v5.1), **`0.0627–0.0741` Steer MAE**, **`92.2%` Physical Hazard Acc**, **`93.8%` 4-Signal TL Mastery (`94.3–99.1%` Red recall, `8.3 px` lock-on, `95.7%` 3-pole distractor rejection)**, **`92%` Road / `32–34%` Double-Yellow / `27%` White Lanes / `28%` Vehicle / `18%` Pedestrian / `9%` Animal / `22%` Fut-Veh / `15%` Fut-Ped BEV IoU**, **`1.12–1.13 m/s` velocity MAE**, **`91.1%` real multi-city val W1**. |
| **Honest Comparison & Known Limitations** | FSD v5.2 achieves our best overall result across **both** perception (`12×48×48` calibrated 3D Geo-BEV + motion + 4-signal TL mastery) **and** closed-loop driving reliability (`95.7%` autonomous miles, `+1,655` score, `0.0%` wrong-way, `0.34 m` lane error, `0` curbs, `2` vehicle collisions in 32-car Midtown traffic) at `9.20 MB` / `12.47 ms` CPU. Remaining edge cases over 2.16 miles are occasional close crosswalk pedestrian yields (`2` hits across `45` encounters) and late-yellow signal timing (`7` runs vs `41` clean stops). All prior generations remain downloadable for side-by-side comparison. **For simulation research only.** |
| **License** | **MIT** for code & Godot simulator ([LICENSE](LICENSE)) · **CC BY-NC-SA 4.0** for pre-trained `.onnx` model weights |

---

## Try It Yourself (2 Minutes)

### Option A — Run Standalone CPU Inference & Inspect 12-Ch Geo-BEV + Motion + TL Lock-On (Python)

```bash
curl -LO https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v5/tesla_fsd_v5_8cam_fp16.onnx
pip install onnxruntime numpy

python -c "
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession('tesla_fsd_v5_8cam_fp16.onnx', providers=['CPUExecutionProvider'])
imgs = np.zeros((1, 8, 3, 168, 224), dtype=np.float32)
ego  = np.array([[0.5, 0.0, 0.0, 0,1,0, 1.0, 0,0, 0.0, 0.0, 0.67, 0.0, 0.83]], dtype=np.float32)
h    = np.zeros((1, 384), dtype=np.float32)
bmem = np.zeros((1, 24, 48, 48), dtype=np.float32)
wps, spd, haz, tl, ctrl, bev_occ, tl_loc, h_out, bmem_out = sess.run(
    None, {'images': imgs, 'ego_state': ego, 'hidden_in': h, 'bev_mem_in': bmem}
)
print('Direct Neural Controls [steer, thr, brk]:', np.round(ctrl[0], 3))
print('Traffic-Light Lock [u, v, vis_prob]:     ', np.round(tl_loc[0], 3), '| G/Y/R:', np.round(tl[0], 3))
print('12-Ch 48x48 Geo-BEV + Motion shape:      ', bev_occ.shape, '| mem:', bmem_out.shape)
"
```

### Option B — Download & Drive Any Model Live in the Godot 4.7 NYC Simulator (macOS / Windows / Linux)

- **Zero-setup bundles (all 7 FSD models + pre-built Rust GDExtension + ONNX Runtime 1.32.0):**
  - **macOS (Apple Silicon):** [`TeslaFSD-Sim-macOS-arm64.zip`](https://github.com/pri-te-sh/tesla-fsd-distill/releases/latest/download/TeslaFSD-Sim-macOS-arm64.zip) → install [Godot 4.7 Standard](https://godotengine.org/download/macos/) and run `./run_sim.sh` *(auto-clears Gatekeeper quarantine)*.
  - **Windows 10/11 (x64):** [`TeslaFSD-Sim-Windows-x64.zip`](https://github.com/pri-te-sh/tesla-fsd-distill/releases/latest/download/TeslaFSD-Sim-Windows-x64.zip) → drop portable [Godot 4.7 Standard](https://godotengine.org/download/windows/) in the folder and double-click `run_sim.bat`.
  - **Linux (x64):** [`TeslaFSD-Sim-Linux-x64.zip`](https://github.com/pri-te-sh/tesla-fsd-distill/releases/latest/download/TeslaFSD-Sim-Linux-x64.zip) → run `./run_sim.sh`.
- **Or from source:**

```bash
git clone https://github.com/pri-te-sh/tesla-fsd-distill.git
cd tesla-fsd-distill
./run_sim.sh                  # macOS / Linux (press [K] in-sim to switch models or load custom .onnx!)
./run_sim.sh --model=v4       # Or boot directly into FSD v4.0 / v3.0 / v2.3 / v2.0
```

### Option C — Inspect Embedded ONNX Model Card Metadata

```bash
uv run python -c "import onnx; m = onnx.load('artifacts/fsd_v5/tesla_fsd_v5_8cam_fp16.onnx'); print(m.producer_name, '|', {p.key: p.value for p in m.metadata_props})"
```
