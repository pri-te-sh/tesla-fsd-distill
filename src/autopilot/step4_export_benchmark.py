"""Step 4: Export 4-camera autopilot student to FP32 + FP16-weight ONNX and benchmark CPU."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from autopilot.model import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CAMERAS,
    MultiCameraAutopilotModel,
    count_parameters,
)
from autopilot.schema import CAMERA_NAMES, PEDAL_CLASSES, STEERING_CLASSES


def preprocess_4cam(cam_paths: dict[str, str]) -> np.ndarray:
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    cams = []
    for cam in CAMERA_NAMES:
        with Image.open(cam_paths[cam]) as img:
            img = img.convert("RGB").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR
            )
            arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        cams.append(np.transpose(arr, (2, 0, 1)))
    return np.expand_dims(np.stack(cams, axis=0), axis=0)  # [1, 4, 3, 224, 224]


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def export_fp32_onnx(model: MultiCameraAutopilotModel, out_path: Path) -> float:
    model.eval()
    dummy = torch.randn(1, NUM_CAMERAS, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(out_path),
        input_names=["images"],
        output_names=[
            "steering_logits",
            "pedal_logits",
            "hazard_logit",
            "risk_logits",
            "controls",
        ],
        dynamic_axes={
            "images": {0: "batch"},
            "steering_logits": {0: "batch"},
            "pedal_logits": {0: "batch"},
            "hazard_logit": {0: "batch"},
            "risk_logits": {0: "batch"},
            "controls": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))

    with torch.no_grad():
        pt_outs = [t.numpy() for t in model(dummy)]
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, {"images": dummy.numpy()})
    return max(float(np.max(np.abs(a - b))) for a, b in zip(pt_outs, ort_outs))


def compress_weights_fp16_onnx(fp32_path: Path, fp16_path: Path) -> None:
    model = onnx.load(str(fp32_path))
    new_inits = []
    cast_nodes = []
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size > 128:
            fp16_name = f"{init.name}_fp16"
            new_inits.append(
                numpy_helper.from_array(arr.astype(np.float16), name=fp16_name)
            )
            cast_nodes.append(
                helper.make_node("Cast", [fp16_name], [init.name], to=TensorProto.FLOAT)
            )
        else:
            new_inits.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    for idx, node in enumerate(cast_nodes):
        model.graph.node.insert(idx, node)
    onnx.checker.check_model(model)
    onnx.save(model, str(fp16_path))


def eval_and_benchmark_onnx(
    onnx_path: Path,
    test_records: list[dict],
    num_threads: int = 0,
    warmup: int = 10,
    bench_runs: int = 100,
) -> dict:
    opts = ort.SessionOptions()
    if num_threads > 0:
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(
        str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    tensors = [preprocess_4cam(r["cameras"]) for r in test_records]

    agree_steer = agree_pedal = agree_hazard = 0
    gt_steer_ok = gt_pedal_ok = 0
    steer_mae_sum = risk_mae_sum = 0.0
    levels = np.arange(3, dtype=np.float32)

    for rec, x in zip(test_records, tensors):
        s_l, p_l, h_l, r_l, ctrl = sess.run(None, {"images": x})
        pred_s = STEERING_CLASSES[int(np.argmax(softmax_np(s_l)[0]))]
        pred_p = PEDAL_CLASSES[int(np.argmax(softmax_np(p_l)[0]))]
        pred_h = float(sigmoid_np(h_l)[0, 0]) >= 0.5
        pred_r = float(np.sum(softmax_np(r_l)[0] * levels))
        pred_steer_val = float(ctrl[0, 0])

        agree_steer += int(pred_s == rec["teacher_steering_choice"])
        agree_pedal += int(pred_p == rec["teacher_pedal_choice"])
        agree_hazard += int(pred_h == (rec["teacher_hazard_prob"] >= 0.5))
        gt_steer_ok += int(pred_s == rec["gt_steering"])
        gt_pedal_ok += int(pred_p == rec["gt_pedal"])
        risk_mae_sum += abs(pred_r - float(rec["teacher_risk_score"]))
        steer_mae_sum += abs(pred_steer_val - float(rec["gt_steer"]))

    n = max(1, len(test_records))
    sample = tensors[0]
    for _ in range(warmup):
        sess.run(None, {"images": sample})

    times_ms = []
    for i in range(bench_runs):
        x = tensors[i % len(tensors)]
        t0 = time.perf_counter()
        sess.run(None, {"images": x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    p95 = times_ms[int(0.95 * (len(times_ms) - 1))]

    return {
        "file": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "cpu_median_ms_4cam": round(statistics.median(times_ms), 2),
        "cpu_p95_ms_4cam": round(p95, 2),
        "cpu_fps_4cam": round(1000.0 / statistics.median(times_ms), 1),
        "teacher_steer_agreement": round(agree_steer / n, 4),
        "teacher_pedal_agreement": round(agree_pedal / n, 4),
        "teacher_hazard_agreement": round(agree_hazard / n, 4),
        "teacher_risk_mae": round(risk_mae_sum / n, 4),
        "gt_steer_acc": round(gt_steer_ok / n, 4),
        "gt_pedal_acc": round(gt_pedal_ok / n, 4),
        "gt_steer_angle_mae": round(steer_mae_sum / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark 4-camera ONNX")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("artifacts/autopilot/student_best.pt")
    )
    parser.add_argument(
        "--labels", type=Path, default=Path("data/autopilot/teacher_labels.jsonl")
    )
    parser.add_argument(
        "--teacher-summary",
        type=Path,
        default=Path("data/autopilot/teacher_summary.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/autopilot"))
    parser.add_argument("--prefix", type=str, default="autopilot_4cam")
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_recs = [r for r in records if r["split"] == "test"]

    model = MultiCameraAutopilotModel(pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    n_params = count_parameters(model)

    fp32_path = args.out_dir / f"{args.prefix}_fp32.onnx"
    fp16_path = args.out_dir / f"{args.prefix}_fp16.onnx"

    max_diff = export_fp32_onnx(model, fp32_path)
    print(f"Exported FP32 ONNX -> {fp32_path} (PyTorch parity max diff: {max_diff:.2e})")
    compress_weights_fp16_onnx(fp32_path, fp16_path)
    print(f"Compressed FP16-wt ONNX -> {fp16_path}")

    fp32_m = eval_and_benchmark_onnx(fp32_path, test_recs, num_threads=0)
    fp16_m = eval_and_benchmark_onnx(fp16_path, test_recs, num_threads=0)
    fp16_1t = eval_and_benchmark_onnx(fp16_path, test_recs, num_threads=1)

    teacher_summary = (
        json.loads(args.teacher_summary.read_text(encoding="utf-8"))
        if args.teacher_summary.exists()
        else {}
    )

    report = {
        "teacher": teacher_summary,
        "student_params": n_params,
        "pytorch_onnx_max_abs_diff": float(f"{max_diff:.3e}"),
        "onnx_fp32_cpu": fp32_m,
        "onnx_fp16_cpu": fp16_m,
        "onnx_fp16_cpu_1thread": {
            "cpu_median_ms_4cam": fp16_1t["cpu_median_ms_4cam"],
            "cpu_p95_ms_4cam": fp16_1t["cpu_p95_ms_4cam"],
        },
    }
    report_path = args.out_dir / f"{args.prefix}_benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== 4-CAMERA AUTOPILOT BENCHMARK ===")
    print(
        f"Student FP16-wt ONNX: {n_params/1e6:.2f}M params | {fp16_m['size_mb']:.2f} MB | "
        f"4-cam CPU={fp16_m['cpu_median_ms_4cam']} ms ({fp16_m['cpu_fps_4cam']} FPS, "
        f"1T: {fp16_1t['cpu_median_ms_4cam']} ms) | "
        f"GT steer={fp16_m['gt_steer_acc']*100:.1f}% | GT pedal={fp16_m['gt_pedal_acc']*100:.1f}%"
    )
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()
