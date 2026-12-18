"""人工标注读取、提示词对比评测与分类指标计算。"""

from __future__ import annotations

import csv
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Callable, Sequence

from lensmind.models import StyleScore
from lensmind.styles import STYLE_PROMPTS

PROMPT_STRATEGIES = ("single", "multi")


@dataclass(frozen=True, slots=True)
class Annotation:
    """一条经过校验的人工标注。"""

    image_path: str
    absolute_path: Path
    label: str
    split: str
    reviewed: bool
    notes: str


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """一张图片在一种提示词策略下的完整评测记录。"""

    image_path: str
    true_label: str
    split: str
    reviewed: bool
    notes: str
    strategy: str
    ranked_labels: tuple[str, ...]
    ranked_scores: tuple[float, ...]
    latency_ms: float
    error: str | None = None

    @property
    def top1_label(self) -> str | None:
        return self.ranked_labels[0] if self.ranked_labels else None

    @property
    def succeeded(self) -> bool:
        return self.error is None and bool(self.ranked_labels)


RankFunction = Callable[[Path, str], Sequence[StyleScore]]


def _parse_reviewed(value: str, row_number: int) -> bool:
    normalized = value.strip().lower()
    if normalized in {"yes", "y", "true", "1"}:
        return True
    if normalized in {"no", "n", "false", "0", ""}:
        return False
    raise ValueError(f"标注表第 {row_number} 行 reviewed 无效：{value!r}，请填写 yes 或 no。")


def load_annotations(manifest_path: Path, image_root: Path) -> list[Annotation]:
    """读取 UTF-8/UTF-8-BOM 标注表，并校验标签、路径、文件与重复项。"""

    manifest_path = manifest_path.resolve()
    image_root = image_root.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"找不到标注表：{manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image_path", "label", "split", "reviewed", "notes"}
        fieldnames = set(reader.fieldnames or [])
        missing = required - fieldnames
        if missing:
            raise ValueError(f"标注表缺少字段：{', '.join(sorted(missing))}")

        annotations: list[Annotation] = []
        seen_paths: dict[str, int] = {}
        for row_number, row in enumerate(reader, start=2):
            raw_path = (row.get("image_path") or "").strip()
            relative_path = raw_path.replace("\\", "/")
            if not relative_path:
                raise ValueError(f"标注表第 {row_number} 行 image_path 为空。")
            if relative_path in seen_paths:
                raise ValueError(
                    f"标注表第 {row_number} 行重复引用 {relative_path}，"
                    f"首次出现于第 {seen_paths[relative_path]} 行。"
                )

            candidate = Path(relative_path)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ValueError(f"标注表第 {row_number} 行路径必须是图片目录内的相对路径。")
            absolute_path = (image_root / candidate).resolve()
            try:
                absolute_path.relative_to(image_root)
            except ValueError as exc:
                raise ValueError(f"标注表第 {row_number} 行路径超出图片目录。") from exc
            if not absolute_path.is_file():
                raise FileNotFoundError(f"标注表第 {row_number} 行图片不存在：{absolute_path}")

            label = (row.get("label") or "").strip()
            if not label:
                raise ValueError(f"标注表第 {row_number} 行尚未填写 label。")
            if label not in STYLE_PROMPTS:
                valid_labels = "、".join(STYLE_PROMPTS)
                raise ValueError(
                    f"标注表第 {row_number} 行标签 {label!r} 无效；可选值：{valid_labels}。"
                )
            split = (row.get("split") or "").strip().lower()
            if not split:
                raise ValueError(f"标注表第 {row_number} 行 split 为空，建议使用 dev 或 test。")

            seen_paths[relative_path] = row_number
            annotations.append(
                Annotation(
                    image_path=relative_path,
                    absolute_path=absolute_path,
                    label=label,
                    split=split,
                    reviewed=_parse_reviewed(row.get("reviewed") or "", row_number),
                    notes=(row.get("notes") or "").strip(),
                )
            )

    if not annotations:
        raise ValueError("标注表没有数据行。")
    return annotations


def select_annotations(
    annotations: Sequence[Annotation],
    split: str,
    require_reviewed: bool = False,
) -> list[Annotation]:
    """选择指定数据集切片，并可在最终测试时强制要求人工复核。"""

    selected = [
        item
        for item in annotations
        if item.split == split and (item.reviewed or not require_reviewed)
    ]
    if not selected:
        review_hint = "，且 reviewed=yes" if require_reviewed else ""
        raise ValueError(f"没有 split={split!r}{review_hint} 的可评测样本。")
    return sorted(selected, key=lambda item: item.image_path.lower())


def _validate_ranking(ranking: Sequence[StyleScore]) -> None:
    if len(ranking) < 3:
        raise ValueError("模型排序结果不足 3 类，无法计算 Top-3 命中率。")
    labels = [item.label for item in ranking]
    if len(labels) != len(set(labels)):
        raise ValueError("模型排序结果包含重复标签。")
    unknown = set(labels) - set(STYLE_PROMPTS)
    if unknown:
        raise ValueError(f"模型返回未知标签：{', '.join(sorted(unknown))}")
    if any(not math.isfinite(item.score) for item in ranking):
        raise ValueError("模型返回了非有限分数。")


def run_evaluation(
    annotations: Sequence[Annotation],
    rank_image: RankFunction,
    strategies: Sequence[str] = PROMPT_STRATEGIES,
) -> list[PredictionRecord]:
    """依次运行提示词策略；单图失败会保留错误记录并计为未命中。"""

    if not strategies:
        raise ValueError("至少需要选择一种提示词策略。")
    if len(strategies) != len(set(strategies)):
        raise ValueError("提示词策略不能重复。")
    invalid_strategies = set(strategies) - set(PROMPT_STRATEGIES)
    if invalid_strategies:
        raise ValueError(f"不支持的提示词策略：{', '.join(sorted(invalid_strategies))}")

    records: list[PredictionRecord] = []
    for strategy in strategies:
        for item in annotations:
            started = time.perf_counter()
            try:
                ranking = list(rank_image(item.absolute_path, strategy))
                _validate_ranking(ranking)
                error = None
            except Exception as exc:  # 保留单图失败，防止静默丢弃困难样本
                ranking = []
                error = f"{type(exc).__name__}: {exc}"
            latency_ms = (time.perf_counter() - started) * 1000.0
            records.append(
                PredictionRecord(
                    image_path=item.image_path,
                    true_label=item.label,
                    split=item.split,
                    reviewed=item.reviewed,
                    notes=item.notes,
                    strategy=strategy,
                    ranked_labels=tuple(score.label for score in ranking),
                    ranked_scores=tuple(float(score.score) for score in ranking),
                    latency_ms=latency_ms,
                    error=error,
                )
            )
    return records


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def calculate_metrics(
    records: Sequence[PredictionRecord],
    labels: Sequence[str] | None = None,
) -> dict[str, object]:
    """计算 Accuracy、Macro-F1、Top-3、逐类指标、混淆矩阵和耗时。"""

    if not records:
        raise ValueError("没有可用于计算指标的评测记录。")
    strategies = {record.strategy for record in records}
    if len(strategies) != 1:
        raise ValueError("一次指标计算只能包含一种提示词策略。")

    label_list = list(labels or STYLE_PROMPTS.keys())
    if len(label_list) != len(set(label_list)):
        raise ValueError("指标标签列表包含重复项。")
    label_set = set(label_list)
    unknown = {record.true_label for record in records} - label_set
    if unknown:
        raise ValueError(f"评测记录包含未知真实标签：{', '.join(sorted(unknown))}")

    label_index = {label: index for index, label in enumerate(label_list)}
    matrix = [[0 for _ in label_list] for _ in label_list]
    support = Counter(record.true_label for record in records)
    predicted = Counter(
        record.top1_label for record in records if record.top1_label in label_set
    )
    top1_correct = 0
    top3_hits = 0

    for record in records:
        if record.succeeded:
            top1 = record.top1_label
            if top1 == record.true_label:
                top1_correct += 1
            if top1 in label_index:
                matrix[label_index[record.true_label]][label_index[top1]] += 1
            if record.true_label in record.ranked_labels[:3]:
                top3_hits += 1

    per_class: dict[str, dict[str, int | float | None]] = {}
    f1_values: list[float] = []
    for label in label_list:
        true_positive = matrix[label_index[label]][label_index[label]]
        false_positive = predicted[label] - true_positive
        false_negative = support[label] - true_positive
        precision_denominator = true_positive + false_positive
        f1_denominator = 2 * true_positive + false_positive + false_negative
        precision = true_positive / precision_denominator if precision_denominator else None
        recall = true_positive / support[label] if support[label] else None
        f1 = 2 * true_positive / f1_denominator if f1_denominator else None
        if f1 is not None and support[label]:
            f1_values.append(f1)
        per_class[label] = {
            "support": support[label],
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "errors": support[label] - true_positive,
        }

    total = len(records)
    successful = sum(record.succeeded for record in records)
    latencies = [record.latency_ms for record in records if record.succeeded]
    return {
        "strategy": records[0].strategy,
        "selected_count": total,
        "evaluated_count": successful,
        "failed_count": total - successful,
        "coverage": successful / total,
        "top1_accuracy": top1_correct / total,
        "top1_correct": top1_correct,
        "top3_hit_rate": top3_hits / total,
        "top3_hits": top3_hits,
        "macro_f1": mean(f1_values) if f1_values else None,
        "latency_ms_mean": mean(latencies) if latencies else None,
        "latency_ms_p50": _percentile(latencies, 0.50),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "labels": label_list,
        "confusion_matrix": matrix,
        "per_class": per_class,
    }


def compare_strategies(metrics_by_strategy: dict[str, dict[str, object]]) -> dict[str, float | None]:
    """生成 multi 相对 single 的差值，正数表示指标提升或耗时增加。"""

    if "single" not in metrics_by_strategy or "multi" not in metrics_by_strategy:
        return {}
    single = metrics_by_strategy["single"]
    multi = metrics_by_strategy["multi"]
    comparison: dict[str, float | None] = {}
    for metric in ("top1_accuracy", "macro_f1", "top3_hit_rate", "latency_ms_mean"):
        left = multi.get(metric)
        right = single.get(metric)
        comparison[f"{metric}_delta_multi_minus_single"] = (
            float(left) - float(right) if left is not None and right is not None else None
        )
    return comparison
