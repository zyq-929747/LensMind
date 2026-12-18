"""人像场景与服装的 CLIP 提示词及 Top-k 多标签指标。"""

from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Sequence

from lensmind.portrait_annotations import CLOTHING_COLORS, SCENE_LABELS

CLOTHING_TYPE_LABELS = ("外套", "长裤", "连衣裙", "毛衣", "上衣", "半身裙", "制服")

SCENE_PROMPTS: dict[str, tuple[str, ...]] = {
    "室内棚拍": (
        "a studio portrait with controlled lighting and a plain studio backdrop",
        "a professional indoor studio photograph of a person",
    ),
    "室内场景": (
        "an indoor lifestyle portrait inside a room, cafe, or interior space",
        "a portrait photograph taken indoors with an interior background",
        "an indoor environmental portrait showing the room around the person",
    ),
    "室外街道": (
        "an outdoor street portrait on a road or sidewalk",
        "a portrait photographed in an outdoor urban street setting",
    ),
    "室外建筑": (
        "an outdoor portrait with buildings or architectural structures",
        "a portrait photographed outside next to built architecture",
    ),
    "自然环境": (
        "an outdoor portrait in nature with trees, plants, flowers, or a park",
        "a portrait in a natural outdoor setting surrounded by vegetation",
        "an outdoor environmental portrait in a garden or natural landscape",
    ),
    "海边": (
        "a portrait at the seaside with the ocean or beach",
        "a beach portrait photograph next to the sea",
    ),
    "其他": (
        "a portrait in another kind of location",
        "a portrait in an unusual or unclassified setting",
    ),
}

# 仅根据首轮系统性错误补充类别定义；保留 V1 以便完整复现对照。
SCENE_PROMPTS_V2: dict[str, tuple[str, ...]] = {
    **SCENE_PROMPTS,
    "室内场景": (
        *SCENE_PROMPTS["室内场景"],
        "an indoor portrait inside an underground parking garage or covered car park",
    ),
    "室外街道": (
        *SCENE_PROMPTS["室外街道"],
        "an outdoor urban portrait beside a public road with cars and pavement",
    ),
    "自然环境": (
        *SCENE_PROMPTS["自然环境"],
        "an outdoor portrait in a park or garden with visible trees, grass, and greenery",
    ),
}
SCENE_PROMPT_VERSIONS = {"scene-v1": SCENE_PROMPTS, "scene-v2": SCENE_PROMPTS_V2}

CLOTHING_TYPE_PROMPTS: dict[str, tuple[str, ...]] = {
    "外套": ("a person wearing an outer jacket or coat", "a portrait showing a jacket or outerwear"),
    "长裤": ("a person wearing long pants or trousers", "a portrait showing long trousers"),
    "连衣裙": ("a person wearing a one-piece dress", "a portrait showing a dress"),
    "毛衣": ("a person wearing a knitted sweater", "a portrait showing a warm knit sweater"),
    "上衣": ("a person wearing a top or shirt", "a portrait showing an upper-body shirt or top"),
    "半身裙": ("a person wearing a skirt", "a portrait showing a separate skirt"),
    "制服": ("a person wearing a uniform-style outfit or school uniform", "a portrait showing a coordinated uniform"),
}

_COLOR_ENGLISH = {
    "黑": "black", "白": "white", "灰": "gray", "红": "red", "蓝": "blue",
    "绿": "green", "黄": "yellow", "棕": "brown", "粉": "pink", "紫": "purple",
    "多色": "multicolored", "其他": "another less common color",
}
CLOTHING_COLOR_PROMPTS: dict[str, tuple[str, ...]] = {
    label: (
        f"a person wearing {english} clothing",
        f"a portrait where the dominant clothing color is {english}",
    )
    for label, english in _COLOR_ENGLISH.items()
}


def center_crop_box(width: int, height: int, scale: float = 0.8) -> tuple[int, int, int, int]:
    """返回保持原比例的中心裁剪框，用于降低服装识别中的背景干扰。"""

    if width < 1 or height < 1:
        raise ValueError("图像宽高必须为正数。")
    if not 0 < scale <= 1:
        raise ValueError("中心裁剪比例必须在 0 与 1 之间。")
    crop_width = max(1, round(width * scale))
    crop_height = max(1, round(height * scale))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    return left, top, left + crop_width, top + crop_height


def portrait_clothing_box(width: int, height: int) -> tuple[int, int, int, int]:
    """返回居中人像的服装候选区域；仅作为无需检测器的启发式对照。"""

    if width < 1 or height < 1:
        raise ValueError("图像宽高必须为正数。")
    left = min(width - 1, round(width * 0.15))
    right = max(left + 1, round(width * 0.85))
    top = min(height - 1, round(height * 0.2))
    bottom = max(top + 1, round(height * 0.95))
    return left, top, right, bottom


def top_k_labels(ranked_labels: Sequence[str], k: int) -> tuple[str, ...]:
    """返回不重复的 Top-k；k 必须为正数且不超过类别数。"""

    if k < 1 or k > len(ranked_labels):
        raise ValueError("k 必须在 1 与类别数之间。")
    if len(ranked_labels) != len(set(ranked_labels)):
        raise ValueError("排序标签不能重复。")
    return tuple(ranked_labels[:k])


def calculate_multilabel_metrics(
    records: Sequence[tuple[Sequence[str], Sequence[str]]],
    labels: Sequence[str],
) -> dict[str, object]:
    """计算 Top-k 多标签的 micro/macro Precision、Recall、F1 与子集准确率。

    Macro-F1 只在有真实样本的类别上取均值；无真实样本类别的 F1 记为空。
    """

    if not records:
        raise ValueError("多标签评测记录为空。")
    label_list = list(labels)
    if not label_list or len(label_list) != len(set(label_list)):
        raise ValueError("指标标签列表为空或包含重复项。")
    label_set = set(label_list)
    for true_labels, predicted_labels in records:
        if len(true_labels) != len(set(true_labels)) or len(predicted_labels) != len(set(predicted_labels)):
            raise ValueError("单条真实或预测标签包含重复项。")
        unknown = (set(true_labels) | set(predicted_labels)) - label_set
        if unknown:
            raise ValueError(f"多标签记录含未知标签：{sorted(unknown)}")

    per_label: dict[str, dict[str, int | float | None]] = {}
    macro_f1_values: list[float] = []
    total_tp = total_fp = total_fn = 0
    exact_matches = 0
    for label in label_list:
        tp = sum(label in true and label in predicted for true, predicted in records)
        fp = sum(label not in true and label in predicted for true, predicted in records)
        fn = sum(label in true and label not in predicted for true, predicted in records)
        support = sum(label in true for true, _ in records)
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / support if support else None
        f1 = 2 * tp / (2 * tp + fp + fn) if support and 2 * tp + fp + fn else None
        if support and f1 is not None:
            macro_f1_values.append(f1)
        per_label[label] = {
            "support": support, "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn
    exact_matches = sum(set(true) == set(predicted) for true, predicted in records)
    micro_precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0.0
    micro_recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0.0
    )
    return {
        "count": len(records),
        "labels": label_list,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "micro_f1": micro_f1,
        "macro_f1": mean(macro_f1_values) if macro_f1_values else None,
        "subset_accuracy": exact_matches / len(records),
        "exact_match_count": exact_matches,
        "per_label": per_label,
    }
