"""LensMind 阶段二使用的数据模型。"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TraditionalFeatures:
    """一张图片的元数据与传统视觉特征。"""

    width: int
    height: int
    image_format: str
    captured_at: str | None
    brightness: float
    saturation: float
    contrast: float
    warmth: float
    color_tendency: str


@dataclass(frozen=True, slots=True)
class ProcessingSummary:
    """一次目录扫描的汇总结果。"""

    discovered: int
    analyzed: int
    cached: int
    failed: int


@dataclass(frozen=True, slots=True)
class StyleScore:
    """一个摄影风格标签及其相对匹配分数。"""

    label: str
    score: float


@dataclass(frozen=True, slots=True)
class ClipAnalysis:
    """CLIP 对单张图片生成的 embedding 与 Top-3 结果。"""

    embedding: tuple[float, ...]
    top3: tuple[StyleScore, ...]


@dataclass(frozen=True, slots=True)
class ClipProcessingSummary:
    """一次 CLIP 批处理的汇总结果。"""

    discovered: int
    analyzed: int
    cached: int
    failed: int
    device: str


@dataclass(frozen=True, slots=True)
class ClipCandidate:
    """等待 CLIP 分析的图片标识。"""

    relative_path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """页面展示所需的图片及传统特征记录。"""

    relative_path: str
    file_name: str
    sha256: str | None
    width: int | None
    height: int | None
    image_format: str | None
    captured_at: str | None
    status: str
    error_message: str | None
    brightness: float | None
    saturation: float | None
    contrast: float | None
    warmth: float | None
    color_tendency: str | None
    model_name: str | None
    prompt_version: str | None
    top1_label: str | None
    top1_score: float | None
    top3_json: str | None
    embedding_json: str | None
    clip_error_message: str | None
    updated_at: str

