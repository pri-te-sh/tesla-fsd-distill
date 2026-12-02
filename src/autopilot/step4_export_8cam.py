"""Step 4 (8-Camera): Export unified 8-cam Tesla student to FP32 + FP16-weight ONNX and benchmark CPU."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from PIL import Image

from autopilot.schema import PEDAL_CLASSES, STEERING_CLASSES
from autopilot.step1_unify_datasets import TESLA_8_CAMERAS
from autopilot.tesla8_model import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CAMERAS,
    Tesla8CamAutopilotModel,
    count_parameters,
)


def preprocess_8cam(cam_paths: dict[str, str]) -> np.ndarray:
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32)
    std = np.asarray(IMAGENET_STD, dtype=np.float32)
    cams = []
    for cam in TESLA_8_CAMERAS:
        with Image.open(cam_paths[cam]) as img:
            img = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            arr = (np.asarray(img, dtype=np.float32) / 255.0 - mean) / std
        cams.append(np.transpose(arr, (2, 0, 1)))
    return np.expand_dims(np.stack(cams, axis=0), axis=0)  # [1, 8, 3, 224, 224]


def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def export_fp32_onnx(model: Tesla8CamAutopilotModel, out_path: Path) -> float:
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


def stamp_onnx_metadata(
    model: onnx.ModelProto,
    *,
    model_name: str,
    gt_alpha: float | None = None,
    n_params: int | None = None,
) -> None:
    """Embed author, repository, architecture, and license attribution inside the ONNX graph."""
    model.producer_name = "Pritesh Bhavsar (pri-te-sh)"
    model.domain = "github.com/pri-te-sh/tesla-fsd-distill"
    alpha_str = f"alpha={gt_alpha}" if gt_alpha is not None else "distilled"
    model.doc_string = (
        f"{model_name} — 8-camera surround-vision driving decision student ({alpha_str}) "
        "by Pritesh Bhavsar (https://github.com/pri-te-sh/tesla-fsd-distill). "
        "Trained for non-commercial research (weights: CC-BY-NC-SA-4.0; code: MIT)."
    )
    meta = {
        "model_name": model_name,
        "author": "Pritesh Bhavsar",
        "github_handle": "pri-te-sh",
        "repository": "https://github.com/pri-te-sh/tesla-fsd-distill",
        "license": "CC-BY-NC-SA-4.0 (weights); MIT (code)",
        "architecture": (
            f"Tesla8CamAutopilotModel (MobileNetV3-Small shared 8-cam backbone, "
            f"{n_params:,} params)"
            if n_params is not None
            else "Tesla8CamAutopilotModel (MobileNetV3-Small shared 8-cam backbone)"
        ),
        "teacher_model": "perplexity/pplx-decider-v1.3:free",
        "datasets": "Argoverse 2, Yaak L2D, OpenScene/nuPlan Mini, CARLA Autopilot",
    }
    if gt_alpha is not None:
        meta["distillation_gt_alpha"] = str(gt_alpha)
    existing = {p.key: p for p in model.metadata_props}
    for k, v in meta.items():
        if k in existing:
            existing[k].value = v
        else:
            p = model.metadata_props.add()
            p.key = k
            p.value = v


def compress_weights_fp16_onnx(
    fp32_path: Path,
    fp16_path: Path,
    *,
    model_name: str | None = None,
    gt_alpha: float | None = None,
    n_params: int | None = None,
) -> None:
    model = onnx.load(str(fp32_path))
    new_inits = []
    cast_nodes = []
    for init in model.graph.initializer:
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size > 128:
            fp16_name = f"{init.name}_fp16"
            new_inits.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(helper.make_node("Cast", [fp16_name], [init.name], to=TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(new_inits)
    for idx, node in enumerate(cast_nodes):
        model.graph.node.insert(idx, node)
    stamp_onnx_metadata(
        model,
        model_name=model_name or fp16_path.stem,
        gt_alpha=gt_alpha,
        n_params=n_params,
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(fp16_path))


def eval_and_benchmark(
    onnx_path: Path,
    test_records: list[dict[str, Any]],
    num_threads: int = 0,
    warmup: int = 8,
    bench_runs: int = 60,
) -> dict[str, Any]:
    opts = ort.SessionOptions()
    if num_threads > 0:
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    tensors = [preprocess_8cam(r["cameras"]) for r in test_records]

    agree_s = agree_p = agree_h = gt_s_ok = gt_p_ok = 0
    risk_mae = steer_mae = 0.0
    per_ds = defaultdict(lambda: {"n": 0, "gt_s": 0, "gt_p": 0, "agree_h": 0})
    levels = np.arange(3, dtype=np.float32)

    for rec, x in zip(test_records, tensors):
        s_l, p_l, h_l, r_l, ctrl = sess.run(None, {"images": x})
        pred_s = STEERING_CLASSES[int(np.argmax(softmax_np(s_l)[0]))]
        pred_p = PEDAL_CLASSES[int(np.argmax(softmax_np(p_l)[0]))]
        pred_h = float(sigmoid_np(h_l)[0, 0]) >= 0.5
        pred_r = float(np.sum(softmax_np(r_l)[0] * levels))
        pred_sv = float(ctrl[0, 0])

        t_h = rec["teacher_hazard_prob"] >= 0.5
        agree_s += int(pred_s == rec["teacher_steering_choice"])
        agree_p += int(pred_p == rec["teacher_pedal_choice"])
        agree_h += int(pred_h == t_h)
        gt_s_ok += int(pred_s == rec["gt_steering"])
        gt_p_ok += int(pred_p == rec["gt_pedal"])
        risk_mae += abs(pred_r - float(rec["teacher_risk_score"]))
        steer_mae += abs(pred_sv - float(rec["gt_steer"]))

        d = per_ds[rec["dataset"]]
        d["n"] += 1
        d["gt_s"] += int(pred_s == rec["gt_steering"])
        d["gt_p"] += int(pred_p == rec["gt_pedal"])
        d["agree_h"] += int(pred_h == t_h)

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
    n = max(1, len(test_records))

    return {
        "file": str(onnx_path),
        "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "cpu_median_ms_8cam": round(statistics.median(times_ms), 2),
        "cpu_p95_ms_8cam": round(p95, 2),
        "cpu_fps_8cam": round(1000.0 / statistics.median(times_ms), 1),
        "teacher_steer_agreement": round(agree_s / n, 4),
        "teacher_pedal_agreement": round(agree_p / n, 4),
        "teacher_hazard_agreement": round(agree_h / n, 4),
        "teacher_risk_mae": round(risk_mae / n, 4),
        "gt_steer_acc": round(gt_s_ok / n, 4),
        "gt_pedal_acc": round(gt_p_ok / n, 4),
        "gt_steer_angle_mae": round(steer_mae / n, 4),
        "per_dataset": {
            ds: {
                "n": d["n"],
                "gt_steer_acc": round(d["gt_s"] / max(1, d["n"]), 4),
                "gt_pedal_acc": round(d["gt_p"] / max(1, d["n"]), 4),
                "teacher_hazard_agreement": round(d["agree_h"] / max(1, d["n"]), 4),
            }
            for ds, d in sorted(per_ds.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and benchmark 8-camera Tesla ONNX")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--labels", type=Path, default=Path("data/unified_8cam/teacher_labels.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/tesla8"))
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_recs = [r for r in records if r["split"] == "test"]

    model = Tesla8CamAutopilotModel(pretrained=False)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    n_params = count_parameters(model)

    fp32_path = args.out_dir / f"{args.prefix}_fp32.onnx"
    fp16_path = args.out_dir / f"{args.prefix}_fp16.onnx"

    max_diff = export_fp32_onnx(model, fp32_path)
    compress_weights_fp16_onnx(
        fp32_path,
        fp16_path,
        model_name=fp16_path.stem,
        gt_alpha=ckpt.get("gt_alpha"),
        n_params=n_params,
    )

    fp16_def = eval_and_benchmark(fp16_path, test_recs, num_threads=0)
    fp16_1t = eval_and_benchmark(fp16_path, test_recs, num_threads=1)

    report = {
        "student_params": n_params,
        "pytorch_onnx_max_abs_diff": float(f"{max_diff:.3e}"),
        "onnx_fp16_cpu": fp16_def,
        "onnx_fp16_cpu_1thread": {
            "cpu_median_ms_8cam": fp16_1t["cpu_median_ms_8cam"],
            "cpu_p95_ms_8cam": fp16_1t["cpu_p95_ms_8cam"],
        },
    }
    report_path = args.out_dir / f"{args.prefix}_benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[{args.prefix}] {n_params/1e6:.2f}M params | {fp16_def['size_mb']:.2f} MB | "
        f"8-cam CPU={fp16_def['cpu_median_ms_8cam']} ms ({fp16_def['cpu_fps_8cam']} FPS, 1T: {fp16_1t['cpu_median_ms_8cam']} ms) | "
        f"GT steer={fp16_def['gt_steer_acc']*100:.1f}% | GT pedal={fp16_def['gt_pedal_acc']*100:.1f}% | "
        f"Haz agree={fp16_def['teacher_hazard_agreement']*100:.1f}%"
    )


if __name__ == "__main__":
    main()
