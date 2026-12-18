"""LensMind SQLite 初始化与图片分析结果持久化。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from lensmind.models import ClipAnalysis, ClipCandidate, ImageRecord, TraditionalFeatures

FEATURE_VERSION = "traditional-v1"


def _utc_now() -> str:
    """返回可排序的 UTC ISO 时间字符串。"""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect(database_path: Path) -> sqlite3.Connection:
    """创建启用外键和字典式行访问的 SQLite 连接。"""

    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connected(database_path: Path) -> Iterator[sqlite3.Connection]:
    """提交或回滚后关闭连接，避免 Windows 下残留数据库文件锁。"""

    connection = _connect(database_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database_path: Path) -> None:
    """创建阶段二所需表与索引；重复调用不会清空已有数据。"""

    try:
        with _connected(database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS images (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    relative_path TEXT NOT NULL UNIQUE,
                    file_name TEXT NOT NULL,
                    sha256 TEXT,
                    file_size INTEGER,
                    modified_ns INTEGER,
                    width INTEGER,
                    height INTEGER,
                    image_format TEXT,
                    captured_at TEXT,
                    status TEXT NOT NULL CHECK(status IN ('success', 'error')),
                    error_message TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id INTEGER NOT NULL UNIQUE,
                    image_sha256 TEXT NOT NULL,
                    feature_version TEXT NOT NULL,
                    brightness REAL,
                    saturation REAL,
                    contrast REAL,
                    warmth REAL,
                    color_tendency TEXT,
                    model_name TEXT,
                    prompt_version TEXT,
                    top1_label TEXT,
                    top1_score REAL,
                    top3_json TEXT,
                    embedding_json TEXT,
                    clip_error_message TEXT,
                    analyzed_at TEXT NOT NULL,
                    FOREIGN KEY(image_id) REFERENCES images(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_images_status ON images(status);
                CREATE INDEX IF NOT EXISTS idx_analysis_cache
                    ON analysis_results(image_sha256, feature_version);
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(analysis_results)").fetchall()
            }
            if "clip_error_message" not in columns:
                connection.execute(
                    "ALTER TABLE analysis_results ADD COLUMN clip_error_message TEXT"
                )
    except sqlite3.Error as exc:
        raise RuntimeError(f"初始化 SQLite 数据库失败：{exc}") from exc


def is_cached(database_path: Path, relative_path: str, sha256: str) -> bool:
    """判断相同路径和内容是否已经得到当前版本的成功或失败结果。"""

    try:
        with _connected(database_path) as connection:
            row = connection.execute(
                """
                SELECT i.status, i.sha256, a.feature_version
                FROM images AS i
                LEFT JOIN analysis_results AS a ON a.image_id = i.id
                WHERE i.relative_path = ?
                """,
                (relative_path,),
            ).fetchone()
    except sqlite3.Error as exc:
        raise RuntimeError(f"查询图片缓存失败：{exc}") from exc

    if row is None or row["sha256"] != sha256:
        return False
    if row["status"] == "error":
        return True
    return row["feature_version"] == FEATURE_VERSION


def save_success(
    database_path: Path,
    relative_path: str,
    file_name: str,
    sha256: str,
    file_size: int,
    modified_ns: int,
    features: TraditionalFeatures,
) -> None:
    """原子写入成功图片记录和传统特征，并替换旧内容结果。"""

    now = _utc_now()
    try:
        with _connected(database_path) as connection:
            connection.execute(
                """
                INSERT INTO images (
                    relative_path, file_name, sha256, file_size, modified_ns,
                    width, height, image_format, captured_at, status,
                    error_message, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'success', NULL, ?)
                ON CONFLICT(relative_path) DO UPDATE SET
                    file_name=excluded.file_name,
                    sha256=excluded.sha256,
                    file_size=excluded.file_size,
                    modified_ns=excluded.modified_ns,
                    width=excluded.width,
                    height=excluded.height,
                    image_format=excluded.image_format,
                    captured_at=excluded.captured_at,
                    status='success',
                    error_message=NULL,
                    updated_at=excluded.updated_at
                """,
                (
                    relative_path,
                    file_name,
                    sha256,
                    file_size,
                    modified_ns,
                    features.width,
                    features.height,
                    features.image_format,
                    features.captured_at,
                    now,
                ),
            )
            image_id = connection.execute(
                "SELECT id FROM images WHERE relative_path = ?", (relative_path,)
            ).fetchone()["id"]
            connection.execute(
                """
                INSERT INTO analysis_results (
                    image_id, image_sha256, feature_version, brightness,
                    saturation, contrast, warmth, color_tendency, analyzed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(image_id) DO UPDATE SET
                    image_sha256=excluded.image_sha256,
                    feature_version=excluded.feature_version,
                    brightness=excluded.brightness,
                    saturation=excluded.saturation,
                    contrast=excluded.contrast,
                    warmth=excluded.warmth,
                    color_tendency=excluded.color_tendency,
                    model_name=NULL,
                    prompt_version=NULL,
                    top1_label=NULL,
                    top1_score=NULL,
                    top3_json=NULL,
                    embedding_json=NULL,
                    clip_error_message=NULL,
                    analyzed_at=excluded.analyzed_at
                """,
                (
                    image_id,
                    sha256,
                    FEATURE_VERSION,
                    features.brightness,
                    features.saturation,
                    features.contrast,
                    features.warmth,
                    features.color_tendency,
                    now,
                ),
            )
    except sqlite3.Error as exc:
        raise RuntimeError(f"保存图片 {relative_path} 的分析结果失败：{exc}") from exc


def save_error(
    database_path: Path,
    relative_path: str,
    file_name: str,
    sha256: str | None,
    file_size: int | None,
    modified_ns: int | None,
    error_message: str,
) -> None:
    """保存单张图片错误并清除其已经失效的旧分析结果。"""

    try:
        with _connected(database_path) as connection:
            connection.execute(
                """
                INSERT INTO images (
                    relative_path, file_name, sha256, file_size, modified_ns,
                    status, error_message, updated_at
                ) VALUES (?, ?, ?, ?, ?, 'error', ?, ?)
                ON CONFLICT(relative_path) DO UPDATE SET
                    file_name=excluded.file_name,
                    sha256=excluded.sha256,
                    file_size=excluded.file_size,
                    modified_ns=excluded.modified_ns,
                    width=NULL,
                    height=NULL,
                    image_format=NULL,
                    captured_at=NULL,
                    status='error',
                    error_message=excluded.error_message,
                    updated_at=excluded.updated_at
                """,
                (
                    relative_path,
                    file_name,
                    sha256,
                    file_size,
                    modified_ns,
                    error_message,
                    _utc_now(),
                ),
            )
            connection.execute(
                """
                DELETE FROM analysis_results
                WHERE image_id = (SELECT id FROM images WHERE relative_path = ?)
                """,
                (relative_path,),
            )
    except sqlite3.Error as exc:
        raise RuntimeError(f"保存图片 {relative_path} 的错误记录失败：{exc}") from exc


def list_image_records(database_path: Path) -> list[ImageRecord]:
    """读取页面展示需要的全部图片记录，成功结果排在错误结果之前。"""

    try:
        with _connected(database_path) as connection:
            rows = connection.execute(
                """
                SELECT
                    i.relative_path, i.file_name, i.sha256, i.width, i.height,
                    i.image_format, i.captured_at, i.status, i.error_message,
                    i.updated_at, a.brightness, a.saturation, a.contrast,
                    a.warmth, a.color_tendency, a.model_name, a.prompt_version,
                    a.top1_label, a.top1_score, a.top3_json, a.embedding_json,
                    a.clip_error_message
                FROM images AS i
                LEFT JOIN analysis_results AS a ON a.image_id = i.id
                ORDER BY CASE i.status WHEN 'success' THEN 0 ELSE 1 END,
                         i.relative_path COLLATE NOCASE
                """
            ).fetchall()
    except sqlite3.Error as exc:
        raise RuntimeError(f"读取图片分析结果失败：{exc}") from exc

    return [ImageRecord(**dict(row)) for row in rows]


def list_clip_candidates(database_path: Path) -> list[ClipCandidate]:
    """读取传统特征成功、可供 CLIP 分析的图片路径与哈希。"""

    try:
        with _connected(database_path) as connection:
            rows = connection.execute(
                """
                SELECT i.relative_path, i.sha256
                FROM images AS i
                INNER JOIN analysis_results AS a ON a.image_id = i.id
                WHERE i.status = 'success' AND i.sha256 IS NOT NULL
                ORDER BY i.relative_path COLLATE NOCASE
                """
            ).fetchall()
    except sqlite3.Error as exc:
        raise RuntimeError(f"读取 CLIP 待分析图片失败：{exc}") from exc
    return [ClipCandidate(**dict(row)) for row in rows]


def is_clip_cached(
    database_path: Path,
    relative_path: str,
    sha256: str,
    model_name: str,
    prompt_version: str,
) -> bool:
    """按图片内容、模型名称和提示词版本判断 CLIP 结果是否可复用。"""

    try:
        with _connected(database_path) as connection:
            row = connection.execute(
                """
                SELECT i.sha256, a.image_sha256, a.model_name,
                       a.prompt_version, a.top1_label, a.embedding_json
                FROM images AS i
                INNER JOIN analysis_results AS a ON a.image_id = i.id
                WHERE i.relative_path = ?
                """,
                (relative_path,),
            ).fetchone()
    except sqlite3.Error as exc:
        raise RuntimeError(f"查询图片 {relative_path} 的 CLIP 缓存失败：{exc}") from exc

    return bool(
        row
        and row["sha256"] == sha256
        and row["image_sha256"] == sha256
        and row["model_name"] == model_name
        and row["prompt_version"] == prompt_version
        and row["top1_label"]
        and row["embedding_json"]
    )


def save_clip_result(
    database_path: Path,
    relative_path: str,
    sha256: str,
    model_name: str,
    prompt_version: str,
    result: ClipAnalysis,
) -> None:
    """将单张图片的 CLIP embedding 和 Top-3 原子写入数据库。"""

    if not result.top3:
        raise ValueError(f"图片 {relative_path} 的 CLIP 结果缺少 Top-3 数据。")
    top3_json = json.dumps(
        [{"label": item.label, "score": item.score} for item in result.top3],
        ensure_ascii=False,
    )
    embedding_json = json.dumps(result.embedding)
    try:
        with _connected(database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE analysis_results
                SET model_name = ?, prompt_version = ?, top1_label = ?,
                    top1_score = ?, top3_json = ?, embedding_json = ?,
                    clip_error_message = NULL, analyzed_at = ?
                WHERE image_id = (
                    SELECT id FROM images WHERE relative_path = ? AND sha256 = ?
                )
                """,
                (
                    model_name,
                    prompt_version,
                    result.top3[0].label,
                    result.top3[0].score,
                    top3_json,
                    embedding_json,
                    _utc_now(),
                    relative_path,
                    sha256,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"图片记录不存在或内容已变化：{relative_path}")
    except sqlite3.Error as exc:
        raise RuntimeError(f"保存图片 {relative_path} 的 CLIP 结果失败：{exc}") from exc


def save_clip_failure(
    database_path: Path,
    relative_path: str,
    sha256: str,
    model_name: str,
    prompt_version: str,
    error_message: str,
) -> None:
    """保存单图 CLIP 错误，同时保留其传统图像特征。"""

    try:
        with _connected(database_path) as connection:
            cursor = connection.execute(
                """
                UPDATE analysis_results
                SET model_name = ?, prompt_version = ?, top1_label = NULL,
                    top1_score = NULL, top3_json = NULL, embedding_json = NULL,
                    clip_error_message = ?, analyzed_at = ?
                WHERE image_id = (
                    SELECT id FROM images WHERE relative_path = ? AND sha256 = ?
                )
                """,
                (
                    model_name,
                    prompt_version,
                    error_message,
                    _utc_now(),
                    relative_path,
                    sha256,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(f"图片记录不存在或内容已变化：{relative_path}")
    except sqlite3.Error as exc:
        raise RuntimeError(f"保存图片 {relative_path} 的 CLIP 错误失败：{exc}") from exc
