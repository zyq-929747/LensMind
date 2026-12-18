"""人像版数据版本、人工标注、模型预测和实验结果持久化。"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from lensmind.portrait_annotations import PortraitAnnotation

SCHEMA_VERSION = "portrait-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connected(database_path: Path) -> Iterator[sqlite3.Connection]:
    """提交或回滚事务后始终关闭连接，兼容 Windows 文件锁。"""

    connection = _connect(database_path)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_portrait_database(database_path: Path) -> None:
    """新增人像版表，不修改或清空原有 LensMind 数据。"""

    database_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with _connected(database_path) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS dataset_versions (
                    dataset_version TEXT PRIMARY KEY,
                    manifest_path TEXT NOT NULL,
                    manifest_sha256 TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS portrait_annotations (
                    dataset_version TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    shoot_group TEXT NOT NULL,
                    split TEXT NOT NULL CHECK(split IN ('dev', 'test')),
                    style TEXT,
                    scene TEXT,
                    shot_size TEXT,
                    clothing_type_json TEXT NOT NULL,
                    clothing_color_json TEXT NOT NULL,
                    face_count INTEGER,
                    quality_flags_json TEXT NOT NULL,
                    selected INTEGER,
                    reviewed INTEGER NOT NULL CHECK(reviewed IN (0, 1)),
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(dataset_version, image_path),
                    FOREIGN KEY(dataset_version) REFERENCES dataset_versions(dataset_version)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS portrait_predictions (
                    dataset_version TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    image_sha256 TEXT NOT NULL,
                    task TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    prompt_version TEXT NOT NULL DEFAULT '',
                    prediction_json TEXT NOT NULL,
                    latency_ms REAL,
                    status TEXT NOT NULL CHECK(status IN ('success', 'error')),
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(
                        dataset_version, image_path, task,
                        model_name, model_version, prompt_version
                    ),
                    FOREIGN KEY(dataset_version, image_path)
                        REFERENCES portrait_annotations(dataset_version, image_path)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    run_id TEXT PRIMARY KEY,
                    dataset_version TEXT NOT NULL,
                    split TEXT NOT NULL,
                    task TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    prompt_version TEXT NOT NULL DEFAULT '',
                    config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(dataset_version) REFERENCES dataset_versions(dataset_version)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS curation_memberships (
                    dataset_version TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    group_method TEXT NOT NULL,
                    group_version TEXT NOT NULL,
                    group_id TEXT NOT NULL,
                    similarity REAL,
                    is_recommended INTEGER NOT NULL DEFAULT 0
                        CHECK(is_recommended IN (0, 1)),
                    human_selected INTEGER CHECK(human_selected IN (0, 1)),
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(dataset_version, image_path, group_method, group_version),
                    FOREIGN KEY(dataset_version, image_path)
                        REFERENCES portrait_annotations(dataset_version, image_path)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_portrait_annotations_split
                    ON portrait_annotations(dataset_version, split, shoot_group);
                CREATE INDEX IF NOT EXISTS idx_portrait_predictions_task
                    ON portrait_predictions(dataset_version, task, status);
                CREATE INDEX IF NOT EXISTS idx_curation_group
                    ON curation_memberships(dataset_version, group_method, group_version, group_id);
                """
            )
    except sqlite3.Error as exc:
        raise RuntimeError(f"初始化人像版数据库失败：{exc}") from exc


def register_dataset_version(
    database_path: Path,
    dataset_version: str,
    manifest_path: Path,
    manifest_sha256: str,
    notes: str = "",
) -> None:
    initialize_portrait_database(database_path)
    with _connected(database_path) as connection:
        connection.execute(
            """
            INSERT INTO dataset_versions (
                dataset_version, manifest_path, manifest_sha256, notes, created_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(dataset_version) DO UPDATE SET
                manifest_path=excluded.manifest_path,
                manifest_sha256=excluded.manifest_sha256,
                notes=excluded.notes
            """,
            (dataset_version, str(manifest_path), manifest_sha256, notes, _utc_now()),
        )


def save_portrait_annotations(
    database_path: Path,
    dataset_version: str,
    annotations: Sequence[PortraitAnnotation],
) -> int:
    """以事务方式写入或更新人工标注，返回处理行数。"""

    initialize_portrait_database(database_path)
    with _connected(database_path) as connection:
        if not connection.execute(
            "SELECT 1 FROM dataset_versions WHERE dataset_version = ?", (dataset_version,)
        ).fetchone():
            raise ValueError(f"数据版本尚未注册：{dataset_version}")
        for item in annotations:
            connection.execute(
                """
                INSERT INTO portrait_annotations (
                    dataset_version, image_path, shoot_group, split, style, scene,
                    shot_size, clothing_type_json, clothing_color_json, face_count,
                    quality_flags_json, selected, reviewed, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_version, image_path) DO UPDATE SET
                    shoot_group=excluded.shoot_group,
                    split=excluded.split,
                    style=excluded.style,
                    scene=excluded.scene,
                    shot_size=excluded.shot_size,
                    clothing_type_json=excluded.clothing_type_json,
                    clothing_color_json=excluded.clothing_color_json,
                    face_count=excluded.face_count,
                    quality_flags_json=excluded.quality_flags_json,
                    selected=excluded.selected,
                    reviewed=excluded.reviewed,
                    notes=excluded.notes,
                    updated_at=excluded.updated_at
                """,
                (
                    dataset_version,
                    item.image_path,
                    item.shoot_group,
                    item.split,
                    item.style or None,
                    item.scene or None,
                    item.shot_size or None,
                    json.dumps(item.clothing_type, ensure_ascii=False),
                    json.dumps(item.clothing_color, ensure_ascii=False),
                    item.face_count,
                    json.dumps(item.quality_flags, ensure_ascii=False),
                    None if item.selected is None else int(item.selected),
                    int(item.reviewed),
                    item.notes,
                    _utc_now(),
                ),
            )
    return len(annotations)


def save_prediction(
    database_path: Path,
    dataset_version: str,
    image_path: str,
    image_sha256: str,
    task: str,
    model_name: str,
    model_version: str,
    prompt_version: str,
    prediction: dict[str, object],
    latency_ms: float | None,
    error_message: str | None = None,
) -> None:
    """保存模型原始结构化输出；错误也保留用于失败率和 Badcase 统计。"""

    initialize_portrait_database(database_path)
    status = "error" if error_message else "success"
    with _connected(database_path) as connection:
        connection.execute(
            """
            INSERT INTO portrait_predictions (
                dataset_version, image_path, image_sha256, task, model_name,
                model_version, prompt_version, prediction_json, latency_ms,
                status, error_message, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(
                dataset_version, image_path, task, model_name, model_version, prompt_version
            ) DO UPDATE SET
                image_sha256=excluded.image_sha256,
                prediction_json=excluded.prediction_json,
                latency_ms=excluded.latency_ms,
                status=excluded.status,
                error_message=excluded.error_message,
                created_at=excluded.created_at
            """,
            (
                dataset_version,
                image_path,
                image_sha256,
                task,
                model_name,
                model_version,
                prompt_version,
                json.dumps(prediction, ensure_ascii=False, allow_nan=False),
                latency_ms,
                status,
                error_message,
                _utc_now(),
            ),
        )


def save_evaluation_run(
    database_path: Path,
    run_id: str,
    dataset_version: str,
    split: str,
    task: str,
    model_name: str,
    model_version: str,
    prompt_version: str,
    config: dict[str, object],
    metrics: dict[str, object],
) -> None:
    """保存一次完整实验配置和指标，避免报告与模型版本失去对应关系。"""

    initialize_portrait_database(database_path)
    with _connected(database_path) as connection:
        connection.execute(
            """
            INSERT INTO evaluation_runs (
                run_id, dataset_version, split, task, model_name, model_version,
                prompt_version, config_json, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                dataset_version,
                split,
                task,
                model_name,
                model_version,
                prompt_version,
                json.dumps(config, ensure_ascii=False, allow_nan=False),
                json.dumps(metrics, ensure_ascii=False, allow_nan=False),
                _utc_now(),
            ),
        )
