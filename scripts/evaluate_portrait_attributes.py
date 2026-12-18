"""在已复核人像数据上评测场景分类与服装 Top-k 多标签基线。"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lensmind.evaluation import PredictionRecord, calculate_metrics  # noqa: E402
from lensmind.portrait_annotations import SCENE_LABELS, load_portrait_annotations  # noqa: E402
from lensmind.portrait_attribute_evaluation import (  # noqa: E402
    CLOTHING_COLOR_PROMPTS,
    CLOTHING_TYPE_LABELS,
    CLOTHING_TYPE_PROMPTS,
    SCENE_PROMPT_VERSIONS,
    calculate_multilabel_metrics,
    center_crop_box,
    portrait_clothing_box,
    top_k_labels,
)
from lensmind.styles import MODEL_NAME  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/annotations/portrait_labels_grouped.csv"))
    parser.add_argument("--image-dir", type=Path, default=Path("data/portrait_images"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/portrait_attributes_eval_dev_v2"))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--require-reviewed", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--scene-prompt-version", choices=list(SCENE_PROMPT_VERSIONS), default="scene-v2")
    parser.add_argument("--clothing-input", choices=["full", "center", "fusion", "clothing-region"], default="clothing-region")
    parser.add_argument("--center-crop-scale", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    center_crop_box(1, 1, args.center_crop_scale)
    scene_prompts = SCENE_PROMPT_VERSIONS[args.scene_prompt_version]
    annotations = [
        item for item in load_portrait_annotations(
            args.manifest, args.image_dir, require_reviewed=args.require_reviewed
        )
        if item.split == args.split
    ]
    if not annotations:
        print("[错误] 没有符合切片和复核条件的写真。")
        return 2
    unknown_types = {label for item in annotations for label in item.clothing_type} - set(CLOTHING_TYPE_PROMPTS)
    unknown_colors = {label for item in annotations for label in item.clothing_color} - set(CLOTHING_COLOR_PROMPTS)
    if unknown_types or unknown_colors:
        print(f"[错误] 未配置的服装标签：types={sorted(unknown_types)} colors={sorted(unknown_colors)}")
        return 2

    try:
        import clip
        import torch
    except ImportError as exc:
        print(f"[错误] 缺少 CLIP 依赖：{exc}")
        return 2

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device != "auto":
        device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[错误] 已指定 CUDA，但当前环境不可用。")
        return 2

    try:
        model, preprocess = clip.load(MODEL_NAME, device=device, jit=False)
        model.eval()
    except Exception as exc:
        print(f"[错误] 无法加载 CLIP：{exc}")
        return 2

    def text_features(prompts_by_label: dict[str, tuple[str, ...]]):
        features = []
        with torch.no_grad():
            for prompts in prompts_by_label.values():
                tokens = clip.tokenize(list(prompts)).to(device)
                encoded = model.encode_text(tokens).float()
                encoded /= encoded.norm(dim=-1, keepdim=True)
                encoded = encoded.mean(dim=0, keepdim=True)
                encoded /= encoded.norm(dim=-1, keepdim=True)
                features.append(encoded)
        return torch.cat(features, dim=0)

    text_by_task = {
        "scene": text_features(scene_prompts),
        "clothing_type": text_features(CLOTHING_TYPE_PROMPTS),
        "clothing_color": text_features(CLOTHING_COLOR_PROMPTS),
    }
    labels_by_task = {
        "scene": list(scene_prompts),
        "clothing_type": list(CLOTHING_TYPE_PROMPTS),
        "clothing_color": list(CLOTHING_COLOR_PROMPTS),
    }

    prediction_rows = []
    scene_records = []
    type_records = {1: [], 2: []}
    color_records = {1: [], 2: []}
    latencies = []
    for item in annotations:
        started = time.perf_counter()
        with Image.open(item.absolute_path) as image:
            rgb_image = image.convert("RGB")
            full_tensor = preprocess(rgb_image).unsqueeze(0).to(device)
            center_tensor = None
            if args.clothing_input != "full":
                crop_box = (
                    portrait_clothing_box(*rgb_image.size)
                    if args.clothing_input == "clothing-region"
                    else center_crop_box(*rgb_image.size, args.center_crop_scale)
                )
                center_tensor = preprocess(rgb_image.crop(crop_box)).unsqueeze(0).to(device)
        with torch.no_grad():
            full_features = model.encode_image(full_tensor).float()
            full_features /= full_features.norm(dim=-1, keepdim=True)
            clothing_features = full_features
            if center_tensor is not None:
                center_features = model.encode_image(center_tensor).float()
                center_features /= center_features.norm(dim=-1, keepdim=True)
                clothing_features = center_features
                if args.clothing_input == "fusion":
                    clothing_features = (full_features + center_features) / 2
                    clothing_features /= clothing_features.norm(dim=-1, keepdim=True)
            scale = model.logit_scale.exp()
            scores_by_task = {
                task: (
                    scale * (full_features if task == "scene" else clothing_features) @ text_by_task[task].T
                ).softmax(dim=-1)[0].cpu().tolist()
                for task in labels_by_task
            }
        latency_ms = (time.perf_counter() - started) * 1000
        latencies.append(latency_ms)

        ranked_by_task = {}
        for task, scores in scores_by_task.items():
            ranked_by_task[task] = sorted(
                zip(labels_by_task[task], scores, strict=True), key=lambda pair: pair[1], reverse=True
            )
        scene_ranked = ranked_by_task["scene"]
        scene_labels = tuple(label for label, _ in scene_ranked)
        scene_scores = tuple(float(score) for _, score in scene_ranked)
        scene_records.append(PredictionRecord(
            item.image_path, item.scene, item.split, item.reviewed, item.notes,
            "multi", scene_labels, scene_scores, latency_ms,
        ))

        type_ranked_labels = tuple(label for label, _ in ranked_by_task["clothing_type"])
        color_ranked_labels = tuple(label for label, _ in ranked_by_task["clothing_color"])
        type_predictions = {k: top_k_labels(type_ranked_labels, k) for k in (1, 2)}
        color_predictions = {k: top_k_labels(color_ranked_labels, k) for k in (1, 2)}
        for k in (1, 2):
            type_records[k].append((item.clothing_type, type_predictions[k]))
            color_records[k].append((item.clothing_color, color_predictions[k]))

        prediction_rows.append({
            "image_path": item.image_path,
            "shoot_group": item.shoot_group,
            "scene_true": item.scene,
            "scene_predicted": scene_labels[0],
            "scene_correct": "yes" if item.scene == scene_labels[0] else "no",
            "scene_top3": "|".join(scene_labels[:3]),
            "clothing_type_true": "|".join(item.clothing_type),
            "clothing_type_top1": "|".join(type_predictions[1]),
            "clothing_type_top2": "|".join(type_predictions[2]),
            "clothing_color_true": "|".join(item.clothing_color),
            "clothing_color_top1": "|".join(color_predictions[1]),
            "clothing_color_top2": "|".join(color_predictions[2]),
            "scene_scores_json": json.dumps(scene_scores),
            "clothing_type_scores_json": json.dumps([float(score) for _, score in ranked_by_task["clothing_type"]]),
            "clothing_color_scores_json": json.dumps([float(score) for _, score in ranked_by_task["clothing_color"]]),
            "latency_ms": f"{latency_ms:.4f}",
        })

    scene_metrics = calculate_metrics(scene_records, labels=list(SCENE_LABELS))
    clothing_metrics = {
        "clothing_type": {f"top{k}": calculate_multilabel_metrics(type_records[k], CLOTHING_TYPE_LABELS) for k in (1, 2)},
        "clothing_color": {f"top{k}": calculate_multilabel_metrics(color_records[k], list(CLOTHING_COLOR_PROMPTS)) for k in (1, 2)},
    }
    config = {
        "manifest": str(args.manifest.resolve()),
        "image_dir": str(args.image_dir.resolve()),
        "split": args.split,
        "require_reviewed": args.require_reviewed,
        "model_name": MODEL_NAME,
        "prompt_versions": {"scene": args.scene_prompt_version, "clothing": "clothing-v1"},
        "clothing_input": args.clothing_input,
        "center_crop_scale": args.center_crop_scale if args.clothing_input in {"center", "fusion"} else None,
        "multilabel_protocol": "CLIP 全类别排序后分别取 Top-1 和 Top-2；未做阈值校准",
        "device": device,
        "seed": args.seed,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "experiment_config.json", config)
    write_json(args.output_dir / "metrics.json", {
        "run": config,
        "scene": scene_metrics,
        "clothing": clothing_metrics,
        "shared_three_task_latency_ms_mean": mean(latencies),
    })
    fieldnames = list(prediction_rows[0])
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(prediction_rows)
    badcases = [
        row for row in prediction_rows
        if row["scene_correct"] == "no"
        or set(row["clothing_type_true"].split("|")) != set(row["clothing_type_top2"].split("|"))
        or set(row["clothing_color_true"].split("|")) != set(row["clothing_color_top2"].split("|"))
    ]
    with (args.output_dir / "badcases.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(badcases)

    print(f"[完成] {len(annotations)} 张，报告目录：{args.output_dir.resolve()}")
    print(f"场景：Accuracy={scene_metrics['top1_accuracy']:.4f}, Macro-F1={scene_metrics['macro_f1']:.4f}, Top-3={scene_metrics['top3_hit_rate']:.4f}")
    for task in ["clothing_type", "clothing_color"]:
        for k in (1, 2):
            metrics = clothing_metrics[task][f"top{k}"]
            print(f"{task} Top-{k}：Micro-F1={metrics['micro_f1']:.4f}, Macro-F1={metrics['macro_f1']:.4f}, 完全匹配={metrics['subset_accuracy']:.4f}")
    print(f"共享图像编码的三任务平均耗时：{mean(latencies):.2f} ms/张")
    return 0


if __name__ == "__main__":
    from PIL import Image
    raise SystemExit(main())
