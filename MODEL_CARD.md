# Model Card — Tesla FSD v5.0 ("Geometric BEV + Motion + TL Lock-On") & Model Zoo (`tesla-fsd-distill`)

> **Disclaimer:** Independent open-source research experiment by **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)). Not affiliated with, endorsed by, or connected to Tesla, Inc. **For simulation and edge-vision research only — never for real-world vehicle control.**

---

## Released Model Zoo (Direct Downloads)

Every pre-trained FP16-weight ONNX model is checked directly into GitHub so anyone can download a single `.onnx` file and run CPU inference immediately with `onnxruntime` or inside the Godot 4.7 NYC simulator:

| Release | File & Direct Download | Cameras | Control & Perception Paradigm | Params / Size | Rust / ORT CPU | Key Verified Benchmark |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **FSD v5.0** *(Latest — Geo-BEV + Motion + TL Lock-On)* | [**`tesla_fsd_v5_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v5/tesla_fsd_v5_8cam_fp16.onnx) | **8-Cam 360°** | **Pure E2E + Calibrated 3D→`48×48` Geo-BEV (3 heights) + Ego-Warped Spatial Memory + `+1.5s` Motion & Velocity + `10×28` TL Lock-On** *(Zero rules / Zero sim GT)* | `4.28M` / **`8.56 MB`** | **`11.02 ms`** *(91 FPS · `12.56 ms` live Rust)* | **`94%` Road · `34%` White Lanes · `34%` Vehicles (8.5× v4!) · `13%` Peds · Animals · `1.29 m/s` Vel MAE · `17.4 px` TL Lock-On · `0.801 m` WP MAE · `97.6%` Hazard · `87.0%` 2.16-mi autonomy (32 cars + 10 animals, `18` clean 90° turns, `32` red stops)** |
| **FSD v4.0** *(Neural World View)* | [**`tesla_fsd_v4_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v4/tesla_fsd_v4_8cam_fp16.onnx) | **8-Cam 360°** | **Pure E2E + Live `6×32×32` BEV World Reconstruction** + Native `80×224` TL CNN *(Zero rules / Zero oracles)* | `5.15M` / **`9.89 MB`** | **`6.02 ms`** *(166 FPS)* | **2.16 mi Midtown (22 cars):** **`94.1%` autonomous miles** (`2.02/2.16 mi`), **`9` rescues** (−50% vs v3.0), **`7` stalls** (−56%), **`1` curb mount**, **`10` clean 90° turns**, `90%` Road / `54%` Double-Yellow / `4%` Veh BEV IoU |
| **FSD v3.0** *(Pure E2E Baseline)* | [**`tesla_fsd_v3_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx) | **8-Cam 360°** | **100% Pure End-to-End Neural** *(Zero rules / Zero oracles)* | `3.62M` / **`6.95 MB`** | **`5.95 ms`** *(168 FPS)* | **2.16 mi Midtown:** **`0.88 m` lane err** (`0.77 m` 1-way), `1` curb mount, `2` missed turns, `36` vision red stops, `47` ped yields, `+260` AI Score · **Real 200f test:** `47.5%` exact / `78.0%` W1 |
| **FSD v2.3** *(Midtown GIS Hybrid)* | [`tesla_fsd_v2_3_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp16.onnx) | 8-Cam 360° | 8-WP + Rust Pure Pursuit + Oracle TL | `2.61M` / `5.26 MB` | `5.62 ms` *(178 FPS)* | 2.16 mi Midtown: `3.70 m` lane err, `96.4%` autonomy, `76.5%` real W1 |
| **FSD v2.2** *(360° Co-Trained)* | [`tesla_fsd_v2_2_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_2_8cam_fp16.onnx) | 8-Cam 360° | 8-WP + Rust Pure Pursuit | `2.61M` / `5.26 MB` | `5.45 ms` *(183 FPS)* | `0.1351` real Steer MAE, `82.0%` real W1, `0.46 m` 60s sim err |
| **FSD v2.1** *(4-Cam Co-Trained)* | [`tesla_fsd_v2_1_cotrain_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_1_cotrain_fp16.onnx) | 4-Cam | 8-WP + Rust Pure Pursuit | `2.02M` / `4.07 MB` | `3.95 ms` *(253 FPS)* | `0.1622` real Steer MAE, 90° urban turn (`314.8 m`) |
| **FSD v2.0** *(Fastest 4-Cam Baseline)* | [`tesla_fsd_v2_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx) | 4-Cam | 8-WP + Pure Pursuit | `2.02M` / `4.07 MB` | **`3.53 ms`** *(283 FPS)* | `0.29 m` 60s sim err, `0` collisions (`366.8 m`) |
| **Phase 1 Hybrid** *(VLM Distilled)* | [`tesla8_hybrid_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_hybrid_fp16.onnx) | 8-Cam 360° | Stateless Discrete KD ($\alpha=0.85$) | `2.11M` / `4.26 MB` | `8.67 ms` *(115 FPS)* | `38.0%` GT steer (`50%` EV CAN), `58.5%` pedal |
| **Phase 1 Pure KD** *(VLM Only)* | [`tesla8_distill_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_distill_fp16.onnx) | 8-Cam 360° | Stateless Pure VLM KD ($\alpha=0.0$) | `2.11M` / `4.26 MB` | `8.13 ms` *(123 FPS)* | `80.5%` teacher hazard agreement, `40.1×` faster than cloud VLM |

---

## FSD v5.0 ("Geometric BEV + Motion + TL Lock-On") Model Card Specifications

| Field | Details |
| :--- | :--- |
| **Model Name** | `TeslaFSDv5Model` (`tesla_fsd_v5_8cam_fp16.onnx`) |
| **Author** | **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)) |
| **Project Page** | [pri-te-sh.github.io/tesla-fsd-distill](https://pri-te-sh.github.io/tesla-fsd-distill/) |
| **Parameters / Footprint** | `4,277,956` parameters *(smaller than v4.0's `5.15M`!)* · **`8.56 MB`** FP16-weight / FP32-compute ONNX (Opset 17, `0.0049` max diff vs PyTorch) |
| **Architecture** | Weight-shared `MobileNetV3-Small` over 8 synced `224×168` HW4 cameras → **Multi-Resolution Exact 3D→BEV Geometric Camera Lifter (`GeometricBEVLifter`)** projecting calibrated camera rays onto a `48×48` (`0.833 m/cell`) BEV grid at 3 heights: stride-2 (`84×112`) at `y=0.05 m` for crisp white lane lines & double-yellow dividers, plus a stride-4+8 FPN (`42×56`) at `y=0.40 m` (street animals/bumpers) & `y=1.15 m` (vehicles/pedestrians) → **Ego-Motion-Warped Recurrent 2D BEV Spatial Memory (`24×48×48`)** + multi-scale 2D BEV UNet decoding **12 channels** (8 current world + 2 `+1.5s` future sweeps + 2 `(vx, vz)` velocity field) → **Native `80×224` Spatial Traffic-Light Localizer (`10×28` heatmap + 3× sharpened soft-argmax `(u, v)` + visibility lock-on)** feeding ONLY attended signal pixels to `[G/Y/R]` → **2-Layer 4-Head 360° Cross-Camera Self-Attention** + **384-d `GRUCell`** → World- & Motion-Conditioned Pure E2E Controls |
| **ONNX Inputs** | `images`: `float32[1, 8, 3, 168, 224]` (ImageNet-normalized RGB, canonical 8-cam order)<br>`ego_state`: `float32[1, 14]` (speed, prev steer, yaw, nav turn, dist-to-turn, lane-change cue, two-way flag, noisy 10m/25m GPS) — **zero obstacle or traffic-light oracles**<br>`hidden_in`: `float32[1, 384]` (recurrent GRU memory)<br>**`bev_mem_in`: `float32[1, 24, 48, 48]`** (ego-motion-warped previous 2D BEV spatial memory) |
| **ONNX Outputs** | `waypoints`: `float32[1, 8, 2]` (ego-frame 30 m BEV ribbon)<br>`target_speed`: `float32[1, 1]` (`m/s`)<br>`hazard_logit`: `float32[1, 1]` (physical obstacle probability via `sigmoid`)<br>`traffic_light_logits`: `float32[1, 3]` (attended camera-only `[Green/Clear, Yellow, Red]`)<br>`controls`: `float32[1, 3]` (direct end-to-end `[steer, throttle, brake]`)<br>**`bev_occ`: `float32[1, 12, 48, 48]`** (ch `0..9` sigmoid `[road, curb, double_yellow, white_lane_lines, crosswalk, vehicle, pedestrian, animal, future_veh_1.5s, future_ped_animal_1.5s]`; ch `10..11` tanh `[vel_x_right, vel_z_fwd]` normalized by `15.0 m/s`)<br>**`tl_loc`: `float32[1, 3]`** (`[u_norm, v_norm, visible_prob]` exact predicted signal coordinates on `front_main`!)<br>`hidden_out`: `float32[1, 384]` · **`bev_mem_out`: `float32[1, 24, 48, 48]`** |
| **Training Data** | `4,800` clean Midtown GIS + v5 motion/animal/3D-TL frames (`32` vehicles, `24` rigged pedestrians, `10` animated street animals, `1,593` exact 3D-projected traffic-light pixel targets) + `1,545` hygiene-filtered (`<= 2.0 m`) pure neural Student DAgger v5.0 frames + `1,905` real multi-city frames (**Argoverse 2**, **OpenScene/nuPlan**, **Yaak L2D**, **CARLA**). Trained across 3 rounds with ego-motion-warped `T=6` unrolled BPTT, pos-weighted BCE + Soft Dice (`10`-ch world/future), actor-masked velocity SmoothL1, spatial TL Gaussian heatmap + `(u, v)` L1, and BatchNorm-isolated real co-training. |
| **Verified Performance** | **World & Motion Perception Val (`12×48×48` Geo-BEV):** **`94%` Road IoU**, **`34%` White Lane Lines IoU** *(new — `0%` in v4.0)*, **`21%` Double-Yellow IoU**, **`34%` Vehicle IoU** *(**8.5×** v4.0's `4%`!)*, **`13%` Pedestrian IoU** *(**2.6×** v4.0's `5%`)*, **`4–7%` Street Animal IoU** *(new)*, **`11%` Future `+1.5s` Vehicle / `10%` Future Ped-Animal IoU**, **`1.29 m/s` actor velocity MAE**, **`17.4 px` spatial TL lock-on error** (`~5–6 px` on clear overhead signals!), **`93.1%` TL acc (`70.9%` red recall)**, **`97.6%` Physical Hazard Acc**, **`0.801 m` Waypoint MAE** (best in project history!).<br>**22s Closed-Loop Live Demo:** **`100.0%` autonomy**, **`0.24 m` mean lane error**, **`0` collisions**, **`12.13 ms`** Rust CPU, live `TL GRN 91%` lock-on reticle + animal/ped/white-lane BEV.<br>**2.16-Mile Midtown City Test (denser `32` cars + `10` animals):** **`87.0%` autonomous miles** (`1.88/2.16 mi`), **`18` clean 90° turns** (+80% vs v4.0), **`32` vision red stops**, **`28` ped yields**, **`12.56 ms`** live zero-copy Rust CPU.<br>**Real Multi-City:** **`82.2%` val W1** · `30.0%` exact / `55.5%` W1 on held-out 200f test. |
| **Honest Comparison & Known Limitations** | FSD v5.0 solves every perception and forecasting gap of v4.0: **8.5×** sharper vehicle recognition (`4% → 34%`), crisp white dashed lane lines (`34%`), street animals, live `+1.5s` motion vectors (`1.29 m/s` MAE), and pixel-level traffic-light targeting (`FRONT MAIN` reticle) at only `8.56 MB` / `11.0 ms` CPU. In the denser 32-car + 10-animal Midtown test, its `4.28M`-param shared backbone trades some closed-loop autonomy (`87.0%`) and lane-center tightness (`2.48 m`, often cruising smoothly in an adjacent multi-lane avenue lane) compared to v4.0 (`94.1%` autonomy in 22-car traffic) and v3.0 (`0.88 m` single-lane centering). All models remain downloadable in the zoo for direct side-by-side benchmarking. **For simulation research only.** |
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

### Option B — Drive FSD v5.0 Live with Team-Blue 48×48 Geo-BEV, Motion Arrows & TL Reticle in Godot 4.7 NYC

```bash
git clone https://github.com/pri-te-sh/tesla-fsd-distill.git
cd tesla-fsd-distill
uv sync --python 3.12
# Optional (macOS/Linux): rebuild native Rust GDExtension (pre-built for Apple Silicon macOS)
./rust/build_godot_ext.sh
# Launch Godot 4.7: press [P] for Pure E2E FSD v5.0, [N] to expand 48x48 Geo-BEV + Motion, [M] for Map
/Applications/Godot.app/Contents/MacOS/Godot --path sim/godot_tesla_world
```

### Option C — Inspect Embedded ONNX Model Card Metadata

```bash
uv run python -c "import onnx; m = onnx.load('artifacts/fsd_v5/tesla_fsd_v5_8cam_fp16.onnx'); print(m.producer_name, '|', {p.key: p.value for p in m.metadata_props})"
```
