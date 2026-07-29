"""图片目录增量分析流程。"""

from __future__ import annotations

from pathlib import Path

from lensmind.config import AppConfig
from lensmind.clip_service import ClipClassifierProtocol
from lensmind.imaging import (
    ImageProcessingError,
    calculate_sha256,
    discover_images,
    extract_traditional_features,
)
from lensmind.models import ClipProcessingSummary, ProcessingSummary
from lensmind.repository import (
    initialize_database,
    is_cached,
    is_clip_cached,
    list_clip_candidates,
    save_clip_failure,
    save_clip_result,
    save_error,
    save_success,
)
from lensmind.styles import PROMPT_VERSION


def _relative_image_path(image_dir: Path, image_path: Path) -> str:
    """生成跨平台稳定的图片目录相对路径。"""

    return image_path.relative_to(image_dir.resolve()).as_posix()


def process_image_directory(config: AppConfig) -> ProcessingSummary:
    """增量分析图片目录；单张图片失败不会中断后续文件。"""

    initialize_database(config.database_path)
    image_paths = discover_images(config.image_dir)
    analyzed = 0
    cached = 0
    failed = 0

    for image_path in image_paths:
        relative_path = _relative_image_path(config.image_dir, image_path)
        file_size: int | None = None
        modified_ns: int | None = None
        sha256: str | None = None
        try:
            stat = image_path.stat()
            file_size = stat.st_size
            modified_ns = stat.st_mtime_ns
            sha256 = calculate_sha256(image_path)
            if is_cached(config.database_path, relative_path, sha256):
                cached += 1
                continue

            features = extract_traditional_features(image_path)
            save_success(
                config.database_path,
                relative_path,
                image_path.name,
                sha256,
                file_size,
                modified_ns,
                features,
            )
            analyzed += 1
        except (ImageProcessingError, OSError) as exc:
            failed += 1
            message = f"图片 {relative_path} 在传统特征分析阶段失败：{exc}"
            save_error(
                config.database_path,
                relative_path,
                image_path.name,
                sha256,
                file_size,
                modified_ns,
                message,
            )

    return ProcessingSummary(
        discovered=len(image_paths),
        analyzed=analyzed,
        cached=cached,
        failed=failed,
    )


def process_clip_directory(
    config: AppConfig,
    classifier: ClipClassifierProtocol,
) -> ClipProcessingSummary:
    """增量执行 CLIP 风格识别；单图推理错误不会中断整个批次。"""

    initialize_database(config.database_path)
    candidates = list_clip_candidates(config.database_path)
    analyzed = 0
    cached = 0
    failed = 0

    for candidate in candidates:
        if is_clip_cached(
            config.database_path,
            candidate.relative_path,
            candidate.sha256,
            classifier.model_name,
            PROMPT_VERSION,
        ):
            cached += 1
            continue

        image_path = config.image_dir / Path(candidate.relative_path)
        try:
            result = classifier.analyze(image_path)
        except Exception as exc:  # 模型后端可能抛出不同类型异常，必须隔离到单图
            failed += 1
            save_clip_failure(
                config.database_path,
                candidate.relative_path,
                candidate.sha256,
                classifier.model_name,
                PROMPT_VERSION,
                f"图片 {candidate.relative_path} 在 CLIP 推理阶段失败：{exc}",
            )
            continue

        save_clip_result(
            config.database_path,
            candidate.relative_path,
            candidate.sha256,
            classifier.model_name,
            PROMPT_VERSION,
            result,
        )
        analyzed += 1

    return ClipProcessingSummary(
        discovered=len(candidates),
        analyzed=analyzed,
        cached=cached,
        failed=failed,
        device=classifier.device,
    )
