"""图片扫描、校验与传统视觉特征提取。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from lensmind.models import TraditionalFeatures

SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})


class ImageProcessingError(RuntimeError):
    """表示单张图片无法读取或分析，不应中断整个批次。"""


def discover_images(image_dir: Path) -> list[Path]:
    """递归查找支持的图片文件，并返回稳定排序的绝对路径。"""

    if not image_dir.exists():
        return []
    return sorted(
        (
            path.resolve()
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ),
        key=lambda path: str(path).lower(),
    )


def calculate_sha256(image_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """分块计算图片 SHA-256，避免一次将大文件全部读入内存。"""

    digest = hashlib.sha256()
    try:
        with image_path.open("rb") as image_file:
            for chunk in iter(lambda: image_file.read(chunk_size), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ImageProcessingError(f"读取文件失败：{exc}") from exc
    return digest.hexdigest()


def _read_exif_datetime(image: Image.Image) -> str | None:
    """读取 EXIF 拍摄时间；字段缺失或 EXIF 损坏时返回空值。"""

    try:
        exif = image.getexif()
        value = exif.get(36867) or exif.get(306)
        return str(value).strip() if value else None
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def _color_tendency(warmth: float) -> str:
    """根据红蓝通道均值差给出便于展示的暖冷色倾向。"""

    if warmth > 10.0:
        return "偏暖"
    if warmth < -10.0:
        return "偏冷"
    return "中性"


def extract_traditional_features(image_path: Path) -> TraditionalFeatures:
    """读取图片并计算亮度、饱和度、对比度与暖冷色倾向。"""

    try:
        with Image.open(image_path) as source_image:
            image_format = (source_image.format or image_path.suffix.lstrip(".")).upper()
            captured_at = _read_exif_datetime(source_image)
            rgb_image = ImageOps.exif_transpose(source_image).convert("RGB")
            rgb_array = np.asarray(rgb_image, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageProcessingError(f"图片解码失败：{exc}") from exc

    if rgb_array.size == 0:
        raise ImageProcessingError("图片解码失败：像素数据为空")

    try:
        hsv_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2HSV)
        gray_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    except cv2.error as exc:
        raise ImageProcessingError(f"OpenCV 特征计算失败：{exc}") from exc
    brightness = float(hsv_array[:, :, 2].mean() / 255.0 * 100.0)
    saturation = float(hsv_array[:, :, 1].mean() / 255.0 * 100.0)
    contrast = float(gray_array.std() / 255.0 * 100.0)
    warmth = float(rgb_array[:, :, 0].mean() - rgb_array[:, :, 2].mean())

    return TraditionalFeatures(
        width=rgb_image.width,
        height=rgb_image.height,
        image_format=image_format,
        captured_at=captured_at,
        brightness=round(brightness, 2),
        saturation=round(saturation, 2),
        contrast=round(contrast, 2),
        warmth=round(warmth, 2),
        color_tendency=_color_tendency(warmth),
    )
