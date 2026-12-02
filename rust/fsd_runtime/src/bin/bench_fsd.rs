//! Standalone pure-Rust latency & throughput benchmark for FsdCore (zero-copy RGB -> ORT -> Pure Pursuit).

use std::path::PathBuf;

use fsd_runtime::core::{FsdCore, IMG_H, IMG_W};
use serde::Serialize;

#[derive(Serialize)]
struct RustBenchReport {
    model: String,
    provider: String,
    runs: usize,
    preprocess_median_ms: f32,
    inference_median_ms: f32,
    total_median_ms: f32,
    total_p95_ms: f32,
    total_p99_ms: f32,
    fps: f32,
    sample_steer: f32,
    sample_throttle: f32,
    sample_brake: f32,
    sample_target_speed_kmh: f32,
    sample_hazard_prob: f32,
}

fn percentile(sorted: &[f32], p: f32) -> f32 {
    let idx = ((sorted.len() as f32 - 1.0) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    let model_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../../artifacts/fsd_v2/tesla_fsd_v2_fp16.onnx"));
    let out_json = std::env::args()
        .nth(2)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("../../artifacts/fsd_v2/rust_benchmark.json"));
    let backend_mode = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "cpu".to_string());
    let intra_threads: usize = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let mut core =
        FsdCore::load(&model_path, intra_threads, &backend_mode).expect("Failed to load ONNX model");

    // Synthetic realistic 4-camera RGB8 224x168 frames (matching Godot SubViewport RGB8 output)
    let mut cam0 = vec![0u8; IMG_W * IMG_H * 3];
    let mut cam1 = vec![0u8; IMG_W * IMG_H * 3];
    let mut cam2 = vec![0u8; IMG_W * IMG_H * 3];
    let mut cam3 = vec![0u8; IMG_W * IMG_H * 3];
    for (i, b) in cam0.iter_mut().enumerate() {
        *b = ((i * 37) % 251) as u8;
    }
    for (i, b) in cam1.iter_mut().enumerate() {
        *b = ((i * 53) % 251) as u8;
    }
    for (i, b) in cam2.iter_mut().enumerate() {
        *b = ((i * 71) % 251) as u8;
    }
    for (i, b) in cam3.iter_mut().enumerate() {
        *b = ((i * 89) % 251) as u8;
    }

    // Warmup
    for _ in 0..20 {
        let _ = core
            .step_raw([&cam0, &cam1, &cam2, &cam3], IMG_W, IMG_H, 3, 35.0, 0, 0.0, 0.0, false)
            .expect("warmup failed");
    }

    let runs = 200;
    let mut pre_ms = Vec::with_capacity(runs);
    let mut inf_ms = Vec::with_capacity(runs);
    let mut tot_ms = Vec::with_capacity(runs);
    let mut last_out = None;

    for _ in 0..runs {
        let out = core
            .step_raw([&cam0, &cam1, &cam2, &cam3], IMG_W, IMG_H, 3, 35.0, 0, 0.0, 0.0, false)
            .expect("step failed");
        pre_ms.push(out.preprocess_ms);
        inf_ms.push(out.inference_ms);
        tot_ms.push(out.total_ms);
        last_out = Some(out);
    }

    pre_ms.sort_by(|a, b| a.total_cmp(b));
    inf_ms.sort_by(|a, b| a.total_cmp(b));
    tot_ms.sort_by(|a, b| a.total_cmp(b));

    let med_pre = percentile(&pre_ms, 0.50);
    let med_inf = percentile(&inf_ms, 0.50);
    let med_tot = percentile(&tot_ms, 0.50);
    let p95_tot = percentile(&tot_ms, 0.95);
    let p99_tot = percentile(&tot_ms, 0.99);
    let last = last_out.unwrap();

    let report = RustBenchReport {
        model: core.model_name().to_string(),
        provider: core.provider_name().to_string(),
        runs,
        preprocess_median_ms: (med_pre * 100.0).round() / 100.0,
        inference_median_ms: (med_inf * 100.0).round() / 100.0,
        total_median_ms: (med_tot * 100.0).round() / 100.0,
        total_p95_ms: (p95_tot * 100.0).round() / 100.0,
        total_p99_ms: (p99_tot * 100.0).round() / 100.0,
        fps: (1000.0 / med_tot * 10.0).round() / 10.0,
        sample_steer: (last.steer * 1000.0).round() / 1000.0,
        sample_throttle: (last.throttle * 1000.0).round() / 1000.0,
        sample_brake: (last.brake * 1000.0).round() / 1000.0,
        sample_target_speed_kmh: last.target_speed_kmh,
        sample_hazard_prob: (last.hazard_prob * 1000.0).round() / 1000.0,
    };

    let json = serde_json::to_string_pretty(&report).unwrap();
    if let Some(parent) = out_json.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::write(&out_json, format!("{json}\n")).expect("failed to write report");
    println!("{json}");
}
