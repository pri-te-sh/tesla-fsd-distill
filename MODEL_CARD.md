# Model Card — Tesla FSD v3.0 (`tesla-fsd-distill`)

> **Disclaimer:** Independent open-source research experiment by **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)). Not affiliated with, endorsed by, or connected to Tesla, Inc. **For simulation and edge-vision research only — never for real-world vehicle control.**

---

## Released Model Zoo (Direct Downloads)

Every pre-trained FP16-weight ONNX model is checked directly into GitHub so anyone can download a single `.onnx` file and run CPU inference immediately with `onnxruntime` or inside the Godot 4.7 NYC simulator:

| Release | File & Direct Download | Cameras | Control Paradigm | Params / Size | Rust / ORT CPU | Key Verified Benchmark |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **FSD v3.0** *(Latest — Recommended)* | [**`tesla_fsd_v3_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx) | **8-Cam 360°** | **100% Pure End-to-End Neural** *(Zero rules / Zero oracles)* | `3.62M` / **`6.95 MB`** | **`5.95 ms`** *(168 FPS)* | **2.16 mi Midtown:** `0.88 m` lane err (`0.77 m` 1-way), `1` curb mount, `36` vision red stops, `47` ped yields · **Real 200f test:** **`47.5%` exact / `78.0%` W1** |
| **FSD v2.3** *(Midtown GIS Hybrid)* | [`tesla_fsd_v2_3_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp16.onnx) | 8-Cam 360° | 8-WP + Rust Pure Pursuit + Oracle TL | `2.61M` / `5.26 MB` | `5.62 ms` *(178 FPS)* | 2.16 mi Midtown: `3.70 m` lane err, `96.4%` autonomy, `76.5%` real W1 |
| **FSD v2.2** *(360° Co-Trained)* | [`tesla_fsd_v2_2_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_2_8cam_fp16.onnx) | 8-Cam 360° | 8-WP + Rust Pure Pursuit | `2.61M` / `5.26 MB` | `5.45 ms` *(183 FPS)* | `0.1351` real Steer MAE, `82.0%` real W1, `0.46 m` 60s sim err |
| **FSD v2.1** *(4-Cam Co-Trained)* | [`tesla_fsd_v2_1_cotrain_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_1_cotrain_fp16.onnx) | 4-Cam | 8-WP + Rust Pure Pursuit | `2.02M` / `4.07 MB` | `3.95 ms` *(253 FPS)* | `0.1622` real Steer MAE, 90° urban turn (`314.8 m`) |
| **FSD v2.0** *(Fastest 4-Cam Baseline)* | [`tesla_fsd_v2_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx) | 4-Cam | 8-WP + Pure Pursuit | `2.02M` / `4.07 MB` | **`3.53 ms`** *(283 FPS)* | `0.29 m` 60s sim err, `0` collisions (`366.8 m`) |
| **Phase 1 Hybrid** *(VLM Distilled)* | [`tesla8_hybrid_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_hybrid_fp16.onnx) | 8-Cam 360° | Stateless Discrete KD ($\alpha=0.85$) | `2.11M` / `4.26 MB` | `8.67 ms` *(115 FPS)* | `38.0%` GT steer (`50%` EV CAN), `58.5%` pedal |
| **Phase 1 Pure KD** *(VLM Only)* | [`tesla8_distill_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_distill_fp16.onnx) | 8-Cam 360° | Stateless Pure VLM KD ($\alpha=0.0$) | `2.11M` / `4.26 MB` | `8.13 ms` *(123 FPS)* | `80.5%` teacher hazard agreement, `40.1×` faster than cloud VLM |

---

## FSD v3.0 Model Card Specifications

| Field | Details |
| :--- | :--- |
| **Model Name** | `TeslaFSDv3Model` (`tesla_fsd_v3_8cam_fp16.onnx`) |
| **Author** | **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)) |
| **Project Page** | [pri-te-sh.github.io/tesla-fsd-distill](https://pri-te-sh.github.io/tesla-fsd-distill/) |
| **Parameters / Footprint** | `3,616,765` parameters · `6.95 MB` FP16-weight / FP32-compute ONNX (Opset 17, `< 8.6e-6` PyTorch parity) |
| **Architecture** | Weight-shared `MobileNetV3-Small` over 8 synced `224×168` HW4 cameras → 2D `CoordConv` + learned `2×4` spatial strips (zero `AvgPool(1,1)` blindness) + **stride-8 (`21×28`) high-resolution front skip** (`front_wide` + `front_main`) → **4-head 360° Cross-Camera Self-Attention `[8×8]`** → fusion with 14-dim coarse map/IMU MLP → stateful **384-dim `GRUCell`** → 5 parallel heads |
| **ONNX Inputs** | `images`: `float32[1, 8, 3, 168, 224]` (ImageNet-normalized RGB, canonical order: `front_wide, front_main, front_bumper, left_pillar, right_pillar, left_repeater, right_repeater, rear`)<br>`ego_state`: `float32[1, 14]` (`speed/60, prev_steer, yaw/45, nav_L, nav_S, nav_R, dist_turn/60, lc_L, lc_R, is_two_way, gps10_x/10, gps10_z/15, gps25_x/20, gps25_z/30`) — **zero obstacle or traffic-light oracles**<br>`hidden_in`: `float32[1, 384]` (recurrent GRU memory; zeros at episode start) |
| **ONNX Outputs** | `waypoints`: `float32[1, 8, 2]` (ego-frame 30 m BEV ribbon)<br>`target_speed`: `float32[1, 1]` (`m/s`, clamped `0..14`)<br>`hazard_logit`: `float32[1, 1]` (physical obstacle probability via `sigmoid`)<br>`traffic_light_logits`: `float32[1, 3]` (vision-only `[Green/Clear, Yellow, Red]` via `softmax`)<br>`controls`: `float32[1, 3]` (direct end-to-end `[steer ∈ [-1,1], throttle ∈ [0,1], brake ∈ [0,1]]`)<br>`hidden_out`: `float32[1, 384]` |
| **Training Data** | `3,600` clean Midtown GIS frames (`0.070 m` mean error across Golden Hour, Noon, Night) + `2,400` pure neural Student DAgger recovery frames (`63.4%` with `|steer| >= 0.25`, `800/800/800` lighting balance) + `1,905` real multi-city frames (**Argoverse 2**, **OpenScene/nuPlan**, **Yaak L2D**, **CARLA**). Trained with `±1.2–1.8 m` Gaussian GPS noise + `25%` GPS dropout and counterfactual stopped-launch augmentation. |
| **Verified Performance** | **2.16-mile Midtown City Test (zero rules/oracles):** `0.88 m` mean lane error (`0.77 m` 1-way, `1.72 m` 2-way), `1` curb mount (`−95.5%` vs v2.3), `2` missed turns (`−87.5%`), `36` vision-only red-light stops, `47` pedestrian yields, `+260` live AI Score, `5.95 ms` (`168 FPS`) Rust CPU.<br>**32s Closed-Loop Rockefeller Demo:** `100.0%` autonomy, `0.22 m` lane error, `0.0%` lane departure, `0` collisions, `5.83 ms` CPU.<br>**200-Frame Untouched Real Multi-City Test:** `47.5%` exact 5-way steering / `78.0%` within-1. |
| **Known Limitations** | Brief green-light launch hesitations after clean red-light stops (`16` stalls over 2.16 mi) and occasional distant/angled red-light or crosswalk edge cases (`10` red-light runs, `2` pedestrian collisions over 2.16 mi). Designed for simulation research only. |
| **License** | **MIT** for code & Godot simulator ([LICENSE](LICENSE)) · **CC BY-NC-SA 4.0** for pre-trained `.onnx` model weights |

---

## Try It Yourself (2 Minutes)

### Option A — Run Standalone CPU Inference on the Downloaded `.onnx` File (Python)

```bash
curl -LO https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx
pip install onnxruntime numpy

python -c "
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession('tesla_fsd_v3_8cam_fp16.onnx', providers=['CPUExecutionProvider'])
imgs = np.zeros((1, 8, 3, 168, 224), dtype=np.float32)
ego  = np.array([[0.5, 0.0, 0.0, 0,1,0, 1.0, 0,0, 0.0, 0.0, 0.67, 0.0, 0.83]], dtype=np.float32)
h    = np.zeros((1, 384), dtype=np.float32)
wps, spd, haz, tl, ctrl, h_out = sess.run(None, {'images': imgs, 'ego_state': ego, 'hidden_in': h})
print('Direct Neural Controls [steer, thr, brk]:', np.round(ctrl[0], 3))
print('Vision Traffic Light [G, Y, R] logits:   ', np.round(tl[0], 3))
"
```

### Option B — Drive FSD v3.0 Live in the 3D Godot 4.7 NYC Manhattan Simulator

```bash
git clone https://github.com/pri-te-sh/tesla-fsd-distill.git
cd tesla-fsd-distill
uv sync --python 3.12
# Optional (macOS/Linux): rebuild native Rust GDExtension (pre-built for Apple Silicon macOS)
./rust/build_godot_ext.sh
# Launch Godot 4.7, press [P] for Pure End-to-End Neural FSD v3.0, [M] for Midtown Map
/Applications/Godot.app/Contents/MacOS/Godot --path sim/godot_tesla_world
```

### Option C — Inspect Embedded ONNX Model Card Metadata

```bash
uv run python -c "import onnx; m = onnx.load('artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx'); print(m.producer_name, '|', {p.key: p.value for p in m.metadata_props})"
```
