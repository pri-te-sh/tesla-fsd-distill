# Model Card — Tesla FSD v4.0 ("Neural World View") & Model Zoo (`tesla-fsd-distill`)

> **Disclaimer:** Independent open-source research experiment by **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)). Not affiliated with, endorsed by, or connected to Tesla, Inc. **For simulation and edge-vision research only — never for real-world vehicle control.**

---

## Released Model Zoo (Direct Downloads)

Every pre-trained FP16-weight ONNX model is checked directly into GitHub so anyone can download a single `.onnx` file and run CPU inference immediately with `onnxruntime` or inside the Godot 4.7 NYC simulator:

| Release | File & Direct Download | Cameras | Control & Perception Paradigm | Params / Size | Rust / ORT CPU | Key Verified Benchmark |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **FSD v4.0** *(Latest — Neural World View)* | [**`tesla_fsd_v4_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v4/tesla_fsd_v4_8cam_fp16.onnx) | **8-Cam 360°** | **Pure E2E + Live `6×32×32` BEV World Reconstruction** + Native `80×224` TL CNN *(Zero rules / Zero oracles)* | `5.15M` / **`9.89 MB`** | **`6.02 ms`** *(166 FPS)* | **2.16 mi Midtown:** **`94.1%` autonomous miles** (`2.02/2.16 mi`), **`9` rescues** (−50% vs v3.0), **`7` stalls** (−56%), **`1` curb mount**, **`10` clean 90° turns**, **`90%` Road / `54%` Double-Yellow BEV IoU**, `93.3%` TL acc |
| **FSD v3.0** *(Pure E2E Baseline)* | [**`tesla_fsd_v3_8cam_fp16.onnx`**](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v3/tesla_fsd_v3_8cam_fp16.onnx) | **8-Cam 360°** | **100% Pure End-to-End Neural** *(Zero rules / Zero oracles)* | `3.62M` / **`6.95 MB`** | **`5.95 ms`** *(168 FPS)* | **2.16 mi Midtown:** **`0.88 m` lane err** (`0.77 m` 1-way), `1` curb mount, `2` missed turns, `36` vision red stops, `47` ped yields, `+260` AI Score · **Real 200f test:** `47.5%` exact / `78.0%` W1 |
| **FSD v2.3** *(Midtown GIS Hybrid)* | [`tesla_fsd_v2_3_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_3_8cam_fp16.onnx) | 8-Cam 360° | 8-WP + Rust Pure Pursuit + Oracle TL | `2.61M` / `5.26 MB` | `5.62 ms` *(178 FPS)* | 2.16 mi Midtown: `3.70 m` lane err, `96.4%` autonomy, `76.5%` real W1 |
| **FSD v2.2** *(360° Co-Trained)* | [`tesla_fsd_v2_2_8cam_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_2_8cam_fp16.onnx) | 8-Cam 360° | 8-WP + Rust Pure Pursuit | `2.61M` / `5.26 MB` | `5.45 ms` *(183 FPS)* | `0.1351` real Steer MAE, `82.0%` real W1, `0.46 m` 60s sim err |
| **FSD v2.1** *(4-Cam Co-Trained)* | [`tesla_fsd_v2_1_cotrain_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_1_cotrain_fp16.onnx) | 4-Cam | 8-WP + Rust Pure Pursuit | `2.02M` / `4.07 MB` | `3.95 ms` *(253 FPS)* | `0.1622` real Steer MAE, 90° urban turn (`314.8 m`) |
| **FSD v2.0** *(Fastest 4-Cam Baseline)* | [`tesla_fsd_v2_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx) | 4-Cam | 8-WP + Pure Pursuit | `2.02M` / `4.07 MB` | **`3.53 ms`** *(283 FPS)* | `0.29 m` 60s sim err, `0` collisions (`366.8 m`) |
| **Phase 1 Hybrid** *(VLM Distilled)* | [`tesla8_hybrid_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_hybrid_fp16.onnx) | 8-Cam 360° | Stateless Discrete KD ($\alpha=0.85$) | `2.11M` / `4.26 MB` | `8.67 ms` *(115 FPS)* | `38.0%` GT steer (`50%` EV CAN), `58.5%` pedal |
| **Phase 1 Pure KD** *(VLM Only)* | [`tesla8_distill_fp16.onnx`](https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/tesla8/tesla8_distill_fp16.onnx) | 8-Cam 360° | Stateless Pure VLM KD ($\alpha=0.0$) | `2.11M` / `4.26 MB` | `8.13 ms` *(123 FPS)* | `80.5%` teacher hazard agreement, `40.1×` faster than cloud VLM |

---

## FSD v4.0 ("Neural World View") Model Card Specifications

| Field | Details |
| :--- | :--- |
| **Model Name** | `TeslaFSDv4Model` (`tesla_fsd_v4_8cam_fp16.onnx`) |
| **Author** | **Pritesh Bhavsar** ([@pri-te-sh](https://github.com/pri-te-sh)) |
| **Project Page** | [pri-te-sh.github.io/tesla-fsd-distill](https://pri-te-sh.github.io/tesla-fsd-distill/) |
| **Parameters / Footprint** | `5,149,619` parameters · `9.89 MB` FP16-weight / FP32-compute ONNX (Opset 17, `< 7.9e-6` PyTorch parity) |
| **Architecture** | Weight-shared `MobileNetV3-Small` over 8 synced `224×168` HW4 cameras → 2D `CoordConv` + learned `2×4` spatial strips + **stride-8 (`21×28`) high-res front skip** + **Native `80×224` Upper-Horizon Traffic-Light CNN** (`front_main[:, :, 8:88, :]`) → **2-Layer 4-Head 360° Cross-Camera Self-Attention `[8×8]`** → fusion with 14-dim coarse map/IMU MLP → **384-dim `GRUCell`** (trained with `T=8` BPTT across Red→Green transitions) → **`6×32×32` BEV World-Reconstruction Decoder** (whose 128-d pooled BEV world latent feeds back into policy & hazard heads!) → 6 parallel outputs |
| **ONNX Inputs** | `images`: `float32[1, 8, 3, 168, 224]` (ImageNet-normalized RGB, canonical order: `front_wide, front_main, front_bumper, left_pillar, right_pillar, left_repeater, right_repeater, rear`)<br>`ego_state`: `float32[1, 14]` (speed, prev steer, yaw, nav turn, dist-to-turn, lane-change cue, two-way flag, noisy 10m/25m GPS) — **zero obstacle or traffic-light oracles**<br>`hidden_in`: `float32[1, 384]` (recurrent GRU memory; zeros at episode start) |
| **ONNX Outputs** | `waypoints`: `float32[1, 8, 2]` (ego-frame 30 m BEV ribbon)<br>`target_speed`: `float32[1, 1]` (`m/s`)<br>`hazard_logit`: `float32[1, 1]` (physical obstacle probability via `sigmoid`)<br>`traffic_light_logits`: `float32[1, 3]` (camera-only `[Green/Clear, Yellow, Red]` via `softmax`)<br>`controls`: `float32[1, 3]` (direct end-to-end `[steer ∈ [-1,1], throttle ∈ [0,1], brake ∈ [0,1]]`)<br>**`bev_occ`: `float32[1, 6, 32, 32]`** (live neural-predicted `40m × 40m` BEV occupancy probabilities in `[0, 1]`: `[0: drivable_road, 1: curb_sidewalk, 2: double_yellow, 3: crosswalk, 4: vehicle, 5: pedestrian]`, `x ∈ [-20, 20]`, `z ∈ [-8, 32]`)<br>`hidden_out`: `float32[1, 384]` |
| **Training Data** | `4,200` clean Midtown GIS + BEV actor frames (`0.069 m` mean lane error across Golden Hour, Noon, Night, unbroken Red→Green launches) + `2,400` pure neural Student DAgger v4.0 frames + `1,905` real multi-city frames (**Argoverse 2**, **OpenScene/nuPlan**, **Yaak L2D**, **CARLA**). Supervised with `6×32×32` pos-weighted BCE + soft Dice BEV occupancy loss (`MidtownBEVRasterizer`, `0.05 ms/frame`), BatchNorm-isolated real co-training, `±1.2–1.8 m` Gaussian GPS noise + `25%` dropout, and `T=8` unrolled BPTT (`140` Red→Green/Launch sequences). |
| **Verified Performance** | **2.16-mile Midtown City Test (zero rules/oracles):** **`94.1%` autonomous miles** (`2.02/2.16 mi`, up from `86.5%` in v3.0), **`9` rescues** (−50% vs v3.0's `18`), **`7` launch stalls** (−56% vs `16`), **`1` curb mount**, **`10` clean 90° turns**, **`6.02 ms` (`166 FPS`)** Rust CPU including live `6×32×32` BEV streaming.<br>**BEV World Reconstruction Val:** **`90%` Road IoU**, **`54%` Double-Yellow IoU**, `41.2%` 6-channel mIoU, **`93.3%` Traffic-Light accuracy** (`95–97%` red confidence live in sim).<br>**22s Closed-Loop Demo (Live Neural World View):** `100.0%` autonomy, `0.76 m` mean lane error, `0` collisions, smooth vision-only red-light stop + autonomous green-light launch, `6.12 ms` CPU.<br>**Real 200f Held-Out Test:** `52.0%` exact / `79.0%` W1 (Round 2) · `46.5%` exact / `77.5%` W1 (polished checkpoint). |
| **Honest Comparison & Known Limitations** | FSD v4.0 dramatically improves autonomous distance (`86.5% → 94.1%`), cuts green-light launch stalls in half (`16 → 7`), adds live Tesla-style `6×32×32` Neural World View rendering (`0%` simulator GT), and reaches `90%` Road BEV IoU. Meanwhile, FSD v3.0 remains tighter on strict single-lane centering (`0.88 m` vs v4.0's `2.25 m` across a heavier 45% two-way route) and has fewer vehicle bumper contacts (`5` vs `9`) because small dynamic vehicles/pedestrians on a `32×32` BEV grid are still coarse (`1.25 m/cell`). Both models are released in the zoo so researchers can benchmark and compare them directly. **For simulation research only.** |
| **License** | **MIT** for code & Godot simulator ([LICENSE](LICENSE)) · **CC BY-NC-SA 4.0** for pre-trained `.onnx` model weights |

---

## Try It Yourself (2 Minutes)

### Option A — Run Standalone CPU Inference & Inspect Live Neural BEV World Output (Python)

```bash
curl -LO https://github.com/pri-te-sh/tesla-fsd-distill/raw/main/artifacts/fsd_v4/tesla_fsd_v4_8cam_fp16.onnx
pip install onnxruntime numpy

python -c "
import numpy as np, onnxruntime as ort
sess = ort.InferenceSession('tesla_fsd_v4_8cam_fp16.onnx', providers=['CPUExecutionProvider'])
imgs = np.zeros((1, 8, 3, 168, 224), dtype=np.float32)
ego  = np.array([[0.5, 0.0, 0.0, 0,1,0, 1.0, 0,0, 0.0, 0.0, 0.67, 0.0, 0.83]], dtype=np.float32)
h    = np.zeros((1, 384), dtype=np.float32)
wps, spd, haz, tl, ctrl, bev_occ, h_out = sess.run(None, {'images': imgs, 'ego_state': ego, 'hidden_in': h})
print('Direct Neural Controls [steer, thr, brk]:', np.round(ctrl[0], 3))
print('Vision Traffic Light [G, Y, R] logits:   ', np.round(tl[0], 3))
print('Predicted 6-Ch BEV World Grid shape:     ', bev_occ.shape, '| road mean:', round(float(bev_occ[0, 0].mean()), 3))
"
```

### Option B — Drive FSD v4.0 Live with Team-Blue Neural World View in Godot 4.7 NYC

```bash
git clone https://github.com/pri-te-sh/tesla-fsd-distill.git
cd tesla-fsd-distill
uv sync --python 3.12
# Optional (macOS/Linux): rebuild native Rust GDExtension (pre-built for Apple Silicon macOS)
./rust/build_godot_ext.sh
# Launch Godot 4.7: press [P] for Pure E2E FSD v4.0, [N] to expand Neural World View, [M] for Midtown Map
/Applications/Godot.app/Contents/MacOS/Godot --path sim/godot_tesla_world
```

### Option C — Inspect Embedded ONNX Model Card Metadata

```bash
uv run python -c "import onnx; m = onnx.load('artifacts/fsd_v4/tesla_fsd_v4_8cam_fp16.onnx'); print(m.producer_name, '|', {p.key: p.value for p in m.metadata_props})"
```
