"""在人工标注集上比较 CLIP 单提示词与多提示词均值策略。"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

# 允许直接执行 python scripts/evaluate.py，而不要求先安装项目包。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lensmind.evaluation import (  # noqa: E402
    PROMPT_STRATEGIES,
    PredictionRecord,
    calculate_metrics,
    compare_strategies,
    load_annotations,
    run_evaluation,
    select_annotations,
)
from lensmind.styles import MODEL_NAME, PROMPT_REGISTRY, PROMPT_VERSION, STYLE_PROMPTS  # noqa: E402


def _write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def _prediction_row(record: PredictionRecord) -> dict[str, object]:
    return {
        "image_path": record.image_path,
        "split": record.split,
        "true_label": record.true_label,
        "reviewed": "yes" if record.reviewed else "no",
        "strategy": record.strategy,
        "status": "error" if record.error else "ok",
        "top1_label": record.top1_label or "",
        "top1_score": record.ranked_scores[0] if record.ranked_scores else "",
        "top3_labels": "|".join(record.ranked_labels[:3]),
        "top3_scores": "|".join(f"{score:.4f}" for score in record.ranked_scores[:3]),
        "ranked_labels_json": json.dumps(record.ranked_labels, ensure_ascii=False),
        "ranked_scores_json": json.dumps(record.ranked_scores),
        "latency_ms": f"{record.latency_ms:.4f}",
        "error": record.error or "",
        "notes": record.notes,
    }


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    fieldnames = list(_prediction_row(_empty_record()).keys())
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _empty_record() -> PredictionRecord:
    return PredictionRecord("", "", "", False, "", "", (), (), 0.0)


def _plot_confusion_matrices(
    metrics_by_strategy: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    strategies = [name for name in PROMPT_STRATEGIES if name in metrics_by_strategy]
    fig, axes = plt.subplots(1, len(strategies), figsize=(9 * len(strategies), 7), squeeze=False)
    labels = list(STYLE_PROMPTS)
    for axis, strategy in zip(axes[0], strategies, strict=True):
        matrix = np.asarray(metrics_by_strategy[strategy]["confusion_matrix"], dtype=float)
        row_totals = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix),
            where=row_totals != 0,
        )
        image = axis.imshow(normalized, vmin=0.0, vmax=1.0, cmap="Blues")
        axis.set_title(f"{strategy}：逐行归一化混淆矩阵")
        axis.set_xlabel("预测标签")
        axis.set_ylabel("真实标签")
        axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        axis.set_yticks(range(len(labels)), labels)
        for row in range(len(labels)):
            for column in range(len(labels)):
                value = int(matrix[row, column])
                color = "white" if normalized[row, column] > 0.55 else "black"
                axis.text(column, row, str(value), ha="center", va="center", color=color)
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="行内比例")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _plot_metrics_comparison(
    metrics_by_strategy: dict[str, dict[str, object]],
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    strategies = [name for name in PROMPT_STRATEGIES if name in metrics_by_strategy]
    metric_names = ["top1_accuracy", "macro_f1", "top3_hit_rate"]
    titles = ["Top-1 Accuracy", "Macro-F1", "Top-3 命中率"]
    x = np.arange(len(metric_names))
    width = 0.8 / len(strategies)
    fig, axis = plt.subplots(figsize=(9, 5))
    for index, strategy in enumerate(strategies):
        values = [float(metrics_by_strategy[strategy].get(name) or 0.0) for name in metric_names]
        bars = axis.bar(x + index * width, values, width, label=strategy)
        axis.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=3)
    axis.set_xticks(x + width * (len(strategies) - 1) / 2, titles)
    axis.set_ylim(0, 1.12)
    axis.set_ylabel("指标值")
    axis.set_title("提示词策略对比（失败样本计为未命中）")
    axis.legend()
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_reports(
    records: Sequence[PredictionRecord],
    metrics_by_strategy: dict[str, dict[str, object]],
    output_dir: Path,
    experiment_config: dict[str, object],
) -> None:
    """保存机器可读指标、逐图预测、Badcase、混淆矩阵和对比图。"""

    output_dir.mkdir(parents=True, exist_ok=True)
    ordered_records = sorted(records, key=lambda item: (item.strategy, item.image_path.lower()))
    _write_json(output_dir / "experiment_config.json", experiment_config)
    _write_json(
        output_dir / "metrics.json",
        {
            "dataset": {
                "manifest": experiment_config["manifest"],
                "image_dir": experiment_config["image_dir"],
                "split": experiment_config["split"],
                "require_reviewed": experiment_config["require_reviewed"],
            },
            "run": {
                "model_name": experiment_config["model_name"],
                "prompt_version": experiment_config["prompt_version"],
                "device": experiment_config["device"],
                "seed": experiment_config["seed"],
                "created_at_utc": experiment_config["created_at_utc"],
            },
            "strategies": metrics_by_strategy,
            "comparison_multi_minus_single": compare_strategies(metrics_by_strategy),
        },
    )

    rows = [_prediction_row(record) for record in ordered_records]
    _write_csv(output_dir / "predictions.csv", rows)
    badcase_records = [
        record
        for record in ordered_records
        if record.error is not None or record.top1_label != record.true_label
    ]
    _write_csv(output_dir / "badcases.csv", [_prediction_row(record) for record in badcase_records])

    labels = list(STYLE_PROMPTS)
    for strategy, metrics in metrics_by_strategy.items():
        path = output_dir / f"confusion_matrix_{strategy}.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["true_label\\predicted_label", *labels])
            for label, row in zip(labels, metrics["confusion_matrix"], strict=True):
                writer.writerow([label, *row])

    _plot_confusion_matrices(metrics_by_strategy, output_dir / "confusion_matrices.png")
    _plot_metrics_comparison(metrics_by_strategy, output_dir / "metrics_comparison.png")


def _load_ranker(model_name: str, requested_device: str, seed: int, prompt_version: str):
    """延迟导入模型依赖；纯指标测试不需要安装 PyTorch 或 Streamlit。"""

    try:
        import clip  # type: ignore[import-not-found]
        import torch
        from lensmind.clip_service import OpenAIClipClassifier
    except ImportError as exc:
        raise RuntimeError(
            "缺少 CLIP 运行依赖。请按 README 安装 PyTorch、Streamlit 和 OpenAI CLIP。"
        ) from exc

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if requested_device != "auto":
        device = requested_device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("已指定 --device cuda，但当前 PyTorch 无法使用 CUDA。")

    try:
        model, preprocess = clip.load(model_name, device=device, jit=False)
        model.eval()
        classifier = OpenAIClipClassifier(
            torch, clip, model, preprocess, device, prompt_version=prompt_version
        )
    except Exception as exc:
        raise RuntimeError(f"无法加载 CLIP {model_name}（设备 {device}）：{exc}") from exc

    def rank_image(image_path: Path, strategy: str):
        if device == "cuda":
            torch.cuda.synchronize()
        ranking = classifier.rank(image_path, prompt_strategy=strategy)
        if device == "cuda":
            torch.cuda.synchronize()
        return ranking

    return rank_image, device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/annotations/labels.csv"))
    parser.add_argument("--image-dir", type=Path, default=Path("data/images"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/clip_eval_dev"))
    parser.add_argument("--split", default="dev", help="评测切片，开发用 dev，最终测试用 test。")
    parser.add_argument("--require-reviewed", action="store_true", help="仅评测 reviewed=yes 的样本。")
    parser.add_argument("--model-name", default=MODEL_NAME, choices=[MODEL_NAME])
    parser.add_argument(
        "--prompt-version",
        default=PROMPT_VERSION,
        choices=list(PROMPT_REGISTRY),
        help="提示词版本；默认 styles-v1，历史报告不会被覆盖。",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=PROMPT_STRATEGIES,
        default=list(PROMPT_STRATEGIES),
        help="默认依次运行 single 和 multi。",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        annotations = load_annotations(args.manifest, args.image_dir)
        selected = select_annotations(annotations, args.split, args.require_reviewed)
        rank_image, device = _load_ranker(
            args.model_name, args.device, args.seed, args.prompt_version
        )
        records = run_evaluation(selected, rank_image, args.strategies)
        metrics_by_strategy = {
            strategy: calculate_metrics(
                [record for record in records if record.strategy == strategy],
                labels=list(STYLE_PROMPTS),
            )
            for strategy in args.strategies
        }
        config: dict[str, object] = {
            "manifest": str(args.manifest.resolve()),
            "image_dir": str(args.image_dir.resolve()),
            "output_dir": str(args.output_dir.resolve()),
            "split": args.split,
            "require_reviewed": args.require_reviewed,
            "model_name": args.model_name,
            "prompt_version": args.prompt_version,
            "device": device,
            "seed": args.seed,
            "strategies": args.strategies,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        save_reports(records, metrics_by_strategy, args.output_dir, config)
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[错误] {exc}")
        return 2

    print(f"[完成] 已评测 {len(selected)} 张图片，报告目录：{args.output_dir.resolve()}")
    for strategy, metrics in metrics_by_strategy.items():
        macro_f1 = metrics["macro_f1"]
        macro_text = f"{macro_f1:.4f}" if macro_f1 is not None else "N/A"
        print(
            f"  {strategy}: Accuracy={metrics['top1_accuracy']:.4f}, "
            f"Macro-F1={macro_text}, Top-3={metrics['top3_hit_rate']:.4f}, "
            f"失败={metrics['failed_count']}"
        )
    failed = sum(int(metrics["failed_count"]) for metrics in metrics_by_strategy.values())
    if failed:
        print(f"[警告] 共记录 {failed} 次策略级推理失败；失败已计为未命中，详见 predictions.csv。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
