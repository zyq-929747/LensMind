"""策展统计、PCA 投影和 CSV 导出。"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from lensmind.models import ImageRecord, StyleScore
from lensmind.styles import STYLE_PROMPTS


def parse_top3(top3_json: str | None) -> tuple[StyleScore, ...]:
    """安全解析 Top-3 JSON；格式错误时返回空元组。"""

    if not top3_json:
        return ()
    try:
        values = json.loads(top3_json)
        return tuple(
            StyleScore(label=str(item["label"]), score=float(item["score"]))
            for item in values
        )
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return ()


def format_top3(top3_json: str | None) -> str:
    """将 Top-3 JSON 转换为适合页面和 CSV 的中文文本。"""

    values = parse_top3(top3_json)
    if not values:
        return ""
    return "；".join(f"{item.label} {item.score:.2f}%" for item in values)


def records_to_frame(records: list[ImageRecord]) -> pd.DataFrame:
    """将数据库记录转换为不含 embedding 的中文结果表。"""

    return pd.DataFrame(
        [
            {
                "文件名": record.file_name,
                "相对路径": record.relative_path,
                "状态": "成功" if record.status == "success" else "失败",
                "尺寸": (
                    f"{record.width} × {record.height}"
                    if record.width is not None and record.height is not None
                    else ""
                ),
                "格式": record.image_format or "",
                "拍摄时间": record.captured_at or "",
                "CLIP 风格": record.top1_label or "",
                "CLIP 分数": record.top1_score,
                "Top-3": format_top3(record.top3_json),
                "亮度": record.brightness,
                "饱和度": record.saturation,
                "对比度": record.contrast,
                "暖色倾向值": record.warmth,
                "暖冷色倾向": record.color_tendency or "",
                "错误信息": record.error_message or record.clip_error_message or "",
            }
            for record in records
        ]
    )


def export_csv_bytes(records: list[ImageRecord]) -> bytes:
    """生成带 UTF-8 BOM 的 CSV，确保 Excel 正确显示中文。"""

    csv_text = records_to_frame(records).to_csv(index=False, lineterminator="\n")
    return csv_text.encode("utf-8-sig")


def style_distribution_frame(records: list[ImageRecord]) -> pd.DataFrame:
    """按固定八类顺序统计 Top-1 风格数量。"""

    counts = {label: 0 for label in STYLE_PROMPTS}
    for record in records:
        if record.top1_label in counts:
            counts[record.top1_label] += 1
    return pd.DataFrame(
        [{"摄影风格": label, "图片数量": count} for label, count in counts.items()]
    )


def traditional_scatter_frame(records: list[ImageRecord]) -> pd.DataFrame:
    """构造亮度、饱和度、对比度关系图使用的数据。"""

    rows = []
    for record in records:
        if (
            record.status == "success"
            and record.brightness is not None
            and record.saturation is not None
            and record.contrast is not None
        ):
            rows.append(
                {
                    "文件": record.relative_path,
                    "亮度": record.brightness,
                    "饱和度": record.saturation,
                    "对比度": record.contrast,
                    "摄影风格": record.top1_label or "未识别",
                }
            )
    return pd.DataFrame(rows)


def pca_projection_frame(records: list[ImageRecord]) -> pd.DataFrame:
    """将有效且同维的 CLIP embedding 投影到二维；样本不足时返回空表。"""

    valid_records: list[ImageRecord] = []
    embeddings: list[list[float]] = []
    expected_dimension: int | None = None

    for record in records:
        if not record.embedding_json or not record.top1_label:
            continue
        try:
            embedding = [float(value) for value in json.loads(record.embedding_json)]
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if not embedding or not np.isfinite(embedding).all():
            continue
        if expected_dimension is None:
            expected_dimension = len(embedding)
        if len(embedding) != expected_dimension:
            continue
        valid_records.append(record)
        embeddings.append(embedding)

    if len(embeddings) < 2:
        return pd.DataFrame(columns=["文件", "摄影风格", "CLIP 分数", "PCA 1", "PCA 2"])

    coordinates = PCA(n_components=2).fit_transform(np.asarray(embeddings, dtype=np.float32))
    return pd.DataFrame(
        [
            {
                "文件": record.relative_path,
                "摄影风格": record.top1_label,
                "CLIP 分数": record.top1_score,
                "PCA 1": float(point[0]),
                "PCA 2": float(point[1]),
            }
            for record, point in zip(valid_records, coordinates, strict=True)
        ]
    )

