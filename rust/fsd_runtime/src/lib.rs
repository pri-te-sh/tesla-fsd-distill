//! Native Godot 4.7 GDExtension exposing `RustFsdEngine` for zero-copy in-process FSD v2.

pub mod core;

use godot::classes::ProjectSettings;
use godot::prelude::*;

use crate::core::{EGO_DIM_V3, FsdCore};

struct FsdRuntimeExtension;

#[gdextension]
unsafe impl ExtensionLibrary for FsdRuntimeExtension {}

#[derive(GodotClass)]
#[class(base = RefCounted, init)]
pub struct RustFsdEngine {
    base: Base<RefCounted>,
    core: Option<FsdCore>,
    last_error: String,
}

#[godot_api]
impl RustFsdEngine {
    /// Load any FSD ONNX model (v2.0..v5.2 or custom) into the native Rust ORT engine (supports live hot-swap!).
    #[func]
    fn load_model(&mut self, model_path: GString, intra_threads: i32, backend_mode: GString) -> bool {
        // Ensure ORT_DYLIB_PATH can always resolve Godot's res://bin/<os>/ even when loading a custom .onnx from ~/Downloads!
        if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            let ps = ProjectSettings::singleton();
            let res_candidates = [
                "res://bin/macos/libonnxruntime.dylib",
                "res://bin/windows/onnxruntime.dll",
                "res://bin/linux/libonnxruntime.so",
            ];
            for rc in res_candidates {
                let abs = ps.globalize_path(rc).to_string();
                if std::path::Path::new(&abs).exists() {
                    // SAFETY: Called on Godot's main thread prior to ORT environment init.
                    unsafe {
                        std::env::set_var("ORT_DYLIB_PATH", &abs);
                    }
                    break;
                }
            }
        }
        let path_str = model_path.to_string();
        let threads = if intra_threads < 0 { 0 } else { intra_threads as usize };
        let mode_str = backend_mode.to_string();
        match FsdCore::load(&path_str, threads, &mode_str) {
            Ok(engine) => {
                godot_print!(
                    "[RustFsdEngine] Loaded {} via {} (zero-copy native GDExtension)",
                    engine.model_name(),
                    engine.provider_name()
                );
                self.core = Some(engine);
                self.last_error.clear();
                true
            }
            Err(err) => {
                godot_error!("[RustFsdEngine] Failed to load model: {}", err);
                self.last_error = err;
                self.core = None;
                false
            }
        }
    }

    #[func]
    fn is_loaded(&self) -> bool {
        self.core.is_some()
    }

    #[func]
    fn get_num_cameras(&self) -> i32 {
        match &self.core {
            Some(c) => c.num_cameras() as i32,
            None => 0,
        }
    }

    #[func]
    fn is_v3_model(&self) -> bool {
        match &self.core {
            Some(c) => c.is_v3(),
            None => false,
        }
    }

    #[func]
    fn is_v4_model(&self) -> bool {
        match &self.core {
            Some(c) => c.is_v4(),
            None => false,
        }
    }

    #[func]
    fn is_v5_model(&self) -> bool {
        match &self.core {
            Some(c) => c.is_v5(),
            None => false,
        }
    }

    #[func]
    fn get_model_name(&self) -> GString {
        match &self.core {
            Some(c) => GString::from(c.model_name()),
            None => GString::from("unloaded"),
        }
    }

    #[func]
    fn get_provider_name(&self) -> GString {
        match &self.core {
            Some(c) => GString::from(c.provider_name()),
            None => GString::from("none"),
        }
    }

    #[func]
    fn get_last_error(&self) -> GString {
        GString::from(self.last_error.as_str())
    }

    #[func]
    fn reset_hidden(&mut self) {
        if let Some(c) = self.core.as_mut() {
            c.reset_hidden();
        }
    }

    /// Zero-copy FSD v2/v2.2 step directly from N (4 or 8) Godot SubViewport raw RGB8/RGBA8 arrays!
    #[func]
    #[allow(clippy::too_many_arguments)]
    fn step_from_raw_rgb_multi(
        &mut self,
        cam_buffers: Array<PackedByteArray>,
        width: i32,
        height: i32,
        channels: i32,
        speed_kmh: f32,
        nav_cmd: i32,
        prev_steer: f32,
        yaw_rate_dps: f32,
        red_light: bool,
    ) -> VarDictionary {
        let mut dict = VarDictionary::new();
        let Some(core) = self.core.as_mut() else {
            dict.set("ok", false);
            dict.set("error", "model not loaded");
            return dict;
        };

        let owned: Vec<PackedByteArray> = cam_buffers.iter_shared().collect();
        let slices: Vec<&[u8]> = owned.iter().map(|b| b.as_slice()).collect();
        let res = core.step_raw(
            &slices,
            width.max(1) as usize,
            height.max(1) as usize,
            channels.max(1) as usize,
            speed_kmh,
            nav_cmd,
            prev_steer,
            yaw_rate_dps,
            red_light,
        );

        match res {
            Ok(out) => {
                dict.set("ok", true);
                dict.set("model", &GString::from(core.model_name()));
                dict.set("backend", &GString::from(core.provider_name()));
                dict.set("num_cameras", core.num_cameras() as i32);
                dict.set("steer", out.steer);
                dict.set("throttle", out.throttle);
                dict.set("brake", out.brake);
                dict.set("target_speed_kmh", out.target_speed_kmh);
                dict.set("hazard_prob", out.hazard_prob);
                dict.set("preprocess_ms", out.preprocess_ms);
                dict.set("inference_ms", out.inference_ms);
                dict.set("latency_ms", out.total_ms);

                let mut wps = Array::<Vector2>::new();
                for wp in &out.waypoints {
                    wps.push(Vector2::new(wp[0], wp[1]));
                }
                dict.set("waypoints", &wps);

                if let Some(ref bev_bytes) = out.bev_occ {
                    let pba = PackedByteArray::from(bev_bytes.as_slice());
                    dict.set("bev_occ", &pba);
                    dict.set("bev_size", out.bev_size as i32);
                    dict.set("bev_channels", out.bev_channels as i32);
                }
                if let Some(tl_uv) = out.tl_loc {
                    dict.set("tl_u", tl_uv[0]);
                    dict.set("tl_v", tl_uv[1]);
                    dict.set("tl_vis_prob", tl_uv[2]);
                }
            }
            Err(err) => {
                self.last_error = err.clone();
                dict.set("ok", false);
                dict.set("error", &GString::from(err.as_str()));
            }
        }
        dict
    }

    /// 100% Pure End-to-End Neural FSD v3.0 step (8 raw RGB cams + 14-dim map/IMU ego vector, ZERO oracle inputs or rules!).
    #[func]
    fn step_v3_end_to_end(
        &mut self,
        cam_buffers: Array<PackedByteArray>,
        width: i32,
        height: i32,
        channels: i32,
        ego_v3: PackedFloat32Array,
    ) -> VarDictionary {
        let mut dict = VarDictionary::new();
        let Some(core) = self.core.as_mut() else {
            dict.set("ok", false);
            dict.set("error", "model not loaded");
            return dict;
        };
        if ego_v3.len() != EGO_DIM_V3 {
            dict.set("ok", false);
            dict.set("error", "ego_v3 must have exactly 14 floats");
            return dict;
        }
        let mut ego_arr = [0.0f32; EGO_DIM_V3];
        ego_arr.copy_from_slice(ego_v3.as_slice());

        let owned: Vec<PackedByteArray> = cam_buffers.iter_shared().collect();
        let slices: Vec<&[u8]> = owned.iter().map(|b| b.as_slice()).collect();
        let res = core.step_v3_e2e(
            &slices,
            width.max(1) as usize,
            height.max(1) as usize,
            channels.max(1) as usize,
            &ego_arr,
        );

        match res {
            Ok(out) => {
                dict.set("ok", true);
                dict.set("is_v3_e2e", true);
                dict.set("is_v4_bev", out.is_v4_bev);
                dict.set("is_v5_motion", out.is_v5_motion);
                dict.set("model", &GString::from(core.model_name()));
                dict.set("backend", &GString::from(core.provider_name()));
                dict.set("num_cameras", core.num_cameras() as i32);
                dict.set("steer", out.steer);
                dict.set("throttle", out.throttle);
                dict.set("brake", out.brake);
                dict.set("target_speed_kmh", out.target_speed_kmh);
                dict.set("hazard_prob", out.hazard_prob);
                dict.set("tl_green_prob", out.tl_probs[0]);
                dict.set("tl_yellow_prob", out.tl_probs[1]);
                dict.set("tl_red_prob", out.tl_probs[2]);
                dict.set("tl_class", out.tl_class);
                dict.set("preprocess_ms", out.preprocess_ms);
                dict.set("inference_ms", out.inference_ms);
                dict.set("latency_ms", out.total_ms);

                let mut wps = Array::<Vector2>::new();
                for wp in &out.waypoints {
                    wps.push(Vector2::new(wp[0], wp[1]));
                }
                dict.set("waypoints", &wps);

                if let Some(ref bev_bytes) = out.bev_occ {
                    let pba = PackedByteArray::from(bev_bytes.as_slice());
                    dict.set("bev_occ", &pba);
                    dict.set("bev_size", out.bev_size as i32);
                    dict.set("bev_channels", out.bev_channels as i32);
                }
                if let Some(tl_uv) = out.tl_loc {
                    dict.set("tl_u", tl_uv[0]);
                    dict.set("tl_v", tl_uv[1]);
                    dict.set("tl_vis_prob", tl_uv[2]);
                }
            }
            Err(err) => {
                self.last_error = err.clone();
                dict.set("ok", false);
                dict.set("error", &GString::from(err.as_str()));
            }
        }
        dict
    }

    /// Backward-compatible 4-camera zero-copy wrapper.
    #[func]
    #[allow(clippy::too_many_arguments)]
    fn step_from_raw_rgb(
        &mut self,
        front_wide: PackedByteArray,
        front_main: PackedByteArray,
        left_pillar: PackedByteArray,
        right_pillar: PackedByteArray,
        width: i32,
        height: i32,
        channels: i32,
        speed_kmh: f32,
        nav_cmd: i32,
        prev_steer: f32,
        yaw_rate_dps: f32,
        red_light: bool,
    ) -> VarDictionary {
        let mut arr = Array::<PackedByteArray>::new();
        arr.push(&front_wide);
        arr.push(&front_main);
        arr.push(&left_pillar);
        arr.push(&right_pillar);
        self.step_from_raw_rgb_multi(
            arr,
            width,
            height,
            channels,
            speed_kmh,
            nav_cmd,
            prev_steer,
            yaw_rate_dps,
            red_light,
        )
    }
}
