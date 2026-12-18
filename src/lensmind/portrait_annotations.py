"""人像写真多任务标注模板、校验与数据切片约束。"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from lensmind.styles import STYLE_PROMPTS

PORTRAIT_FIELDS = [
    "image_path",
    "shoot_group",
    "split",
    "style",
    "scene",
    "shot_size",
    "clothing_type",
    "clothing_color",
    "face_count",
    "quality_flags",
    "selected",
    "reviewed",
    "notes",
]
SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
SCENE_LABELS = ("室内棚拍", "室内场景", "室外街道", "室外建筑", "自然环境", "海边", "其他")
SHOT_SIZE_LABELS = ("特写", "半身", "全身", "其他")
QUALITY_FLAGS = ("模糊", "过曝", "欠曝", "疑似闭眼", "遮挡", "复杂背景", "其他")
CLOTHING_COLORS = ("黑", "白", "灰", "红", "蓝", "绿", "黄", "棕", "粉", "紫", "多色", "其他")


@dataclass(frozen=True, slots=True)
class PortraitAnnotation:
    image_path: str
    absolute_path: Path
    shoot_group: str
    split: str
    style: str
    scene: str
    shot_size: str
    clothing_type: tuple[str, ...]
    clothing_color: tuple[str, ...]
    face_count: int | None
    quality_flags: tuple[str, ...]
    selected: bool | None
    reviewed: bool
    notes: str


@dataclass(frozen=True, slots=True)
class TemplateSyncSummary:
    added: int
    kept: int
    removed: int
    total: int


def _parse_bool(value: str, field: str, row_number: int, allow_blank: bool = False) -> bool | None:
    normalized = value.strip().lower()
    if normalized in {"yes", "y", "true", "1"}:
        return True
    if normalized in {"no", "n", "false", "0"}:
        return False
    if allow_blank and not normalized:
        return None
    raise ValueError(f"第 {row_number} 行 {field} 应填写 yes 或 no。")


def _multi_value(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split("|") if item.strip())


def sync_portrait_annotation_template(
    image_root: Path,
    output_path: Path,
    prune: bool = False,
) -> TemplateSyncSummary:
    """同步图片与标注表；默认保留旧行和全部人工内容，prune 才删除失效行。"""

    image_root = image_root.resolve()
    output_path = output_path.resolve()
    image_root.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, str]] = {}
    if output_path.exists():
        with output_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames and set(reader.fieldnames) != set(PORTRAIT_FIELDS):
                raise ValueError("已有写真标注表字段与当前版本不一致，请先备份并迁移。")
            for row in reader:
                path = (row.get("image_path") or "").strip()
                if path:
                    if path in existing:
                        raise ValueError(f"已有写真标注表包含重复路径：{path}")
                    existing[path] = {field: (row.get(field) or "") for field in PORTRAIT_FIELDS}

    discovered = {
        path.relative_to(image_root).as_posix()
        for path in image_root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    }
    retained_paths = set(existing) if not prune else set()
    all_paths = sorted(discovered | retained_paths, key=str.lower)
    rows: list[dict[str, str]] = []
    added = 0
    for image_path in all_paths:
        if image_path in existing:
            rows.append(existing[image_path])
            continue
        added += 1
        rows.append(
            {
                "image_path": image_path,
                "shoot_group": "",
                "split": "dev",
                "style": "",
                "scene": "",
                "shot_size": "",
                "clothing_type": "",
                "clothing_color": "",
                "face_count": "",
                "quality_flags": "",
                "selected": "",
                "reviewed": "no",
                "notes": "",
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PORTRAIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    removed = len(set(existing) - set(all_paths))
    return TemplateSyncSummary(added=added, kept=len(rows) - added, removed=removed, total=len(rows))


def load_portrait_annotations(
    manifest_path: Path,
    image_root: Path,
    require_reviewed: bool = False,
) -> list[PortraitAnnotation]:
    """读取完整人像标注；用于评测时会校验取值、图片和拍摄组切片。"""

    manifest_path = manifest_path.resolve()
    image_root = image_root.resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"找不到写真标注表：{manifest_path}")
    annotations: list[PortraitAnnotation] = []
    seen: set[str] = set()
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = set(PORTRAIT_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"写真标注表缺少字段：{', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            image_path = (row.get("image_path") or "").strip().replace("\\", "/")
            if not image_path or image_path in seen:
                raise ValueError(f"第 {row_number} 行图片路径为空或重复：{image_path!r}")
            candidate = Path(image_path)
            if candidate.is_absolute() or ".." in candidate.parts:
                raise ValueError(f"第 {row_number} 行图片路径必须是相对路径且不能包含 ..。")
            absolute_path = (image_root / candidate).resolve()
            try:
                absolute_path.relative_to(image_root)
            except ValueError as exc:
                raise ValueError(f"第 {row_number} 行图片路径超出写真目录。") from exc
            if not absolute_path.is_file():
                raise FileNotFoundError(f"第 {row_number} 行图片不存在：{absolute_path}")

            reviewed = bool(_parse_bool(row.get("reviewed") or "", "reviewed", row_number))
            if require_reviewed and not reviewed:
                continue
            shoot_group = (row.get("shoot_group") or "").strip()
            if not shoot_group:
                raise ValueError(f"第 {row_number} 行 shoot_group 为空，无法防止连拍组跨数据集。")
            split = (row.get("split") or "").strip().lower()
            if split not in {"dev", "test"}:
                raise ValueError(f"第 {row_number} 行 split 必须为 dev 或 test。")
            style = (row.get("style") or "").strip()
            if style and style not in STYLE_PROMPTS:
                raise ValueError(f"第 {row_number} 行 style 无效：{style}")
            scene = (row.get("scene") or "").strip()
            if scene and scene not in SCENE_LABELS:
                raise ValueError(f"第 {row_number} 行 scene 无效：{scene}")
            shot_size = (row.get("shot_size") or "").strip()
            if shot_size and shot_size not in SHOT_SIZE_LABELS:
                raise ValueError(f"第 {row_number} 行 shot_size 无效：{shot_size}")
            clothing_color = _multi_value(row.get("clothing_color") or "")
            invalid_colors = set(clothing_color) - set(CLOTHING_COLORS)
            if invalid_colors:
                raise ValueError(f"第 {row_number} 行 clothing_color 含未知值：{invalid_colors}")
            quality_flags = _multi_value(row.get("quality_flags") or "")
            invalid_flags = set(quality_flags) - set(QUALITY_FLAGS)
            if invalid_flags:
                raise ValueError(f"第 {row_number} 行 quality_flags 含未知值：{invalid_flags}")
            raw_face_count = (row.get("face_count") or "").strip()
            try:
                face_count = int(raw_face_count) if raw_face_count else None
            except ValueError as exc:
                raise ValueError(f"第 {row_number} 行 face_count 必须是非负整数。") from exc
            if face_count is not None and face_count < 0:
                raise ValueError(f"第 {row_number} 行 face_count 必须是非负整数。")
            selected = _parse_bool(
                row.get("selected") or "", "selected", row_number, allow_blank=True
            )
            seen.add(image_path)
            annotations.append(
                PortraitAnnotation(
                    image_path=image_path,
                    absolute_path=absolute_path,
                    shoot_group=shoot_group,
                    split=split,
                    style=style,
                    scene=scene,
                    shot_size=shot_size,
                    clothing_type=_multi_value(row.get("clothing_type") or ""),
                    clothing_color=clothing_color,
                    face_count=face_count,
                    quality_flags=quality_flags,
                    selected=selected,
                    reviewed=reviewed,
                    notes=(row.get("notes") or "").strip(),
                )
            )
    if not annotations:
        raise ValueError("写真标注表没有符合要求的数据行。")
    validate_shoot_group_splits(annotations)
    return annotations


def validate_shoot_group_splits(annotations: Sequence[PortraitAnnotation]) -> None:
    """同一拍摄组只能属于一个切片，降低近重复图片造成的数据泄漏。"""

    group_splits: dict[str, set[str]] = {}
    for item in annotations:
        group_splits.setdefault(item.shoot_group, set()).add(item.split)
    leaked = {group: splits for group, splits in group_splits.items() if len(splits) > 1}
    if leaked:
        details = "；".join(f"{group}: {sorted(splits)}" for group, splits in leaked.items())
        raise ValueError(f"拍摄组同时出现在 dev/test，存在数据泄漏风险：{details}")
