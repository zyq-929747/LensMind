from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from dataclasses import replace
from pathlib import Path

from lensmind.portrait_annotations import PortraitAnnotation
from lensmind.portrait_repository import (
    initialize_portrait_database,
    register_dataset_version,
    save_evaluation_run,
    save_portrait_annotations,
    save_prediction,
)
from lensmind.repository import initialize_database


class PortraitRepositoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary_directory.name)
        self.database = self.root / "lensmind.db"
        self.image = self.root / "photo.jpg"
        self.image.write_bytes(b"image")
        self.annotation = PortraitAnnotation(
            image_path="photo.jpg",
            absolute_path=self.image,
            shoot_group="shoot-1",
            split="dev",
            style="黑白",
            scene="室内棚拍",
            shot_size="特写",
            clothing_type=("连衣裙",),
            clothing_color=("黑",),
            face_count=1,
            quality_flags=(),
            selected=True,
            reviewed=True,
            notes="",
        )
        register_dataset_version(self.database, "v1", self.root / "labels.csv", "abc123")

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def test_portrait_schema_preserves_existing_lensmind_tables(self) -> None:
        initialize_database(self.database)
        initialize_portrait_database(self.database)
        with closing(sqlite3.connect(self.database)) as connection:
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
        self.assertTrue({"images", "analysis_results", "portrait_annotations", "evaluation_runs"} <= tables)

    def test_save_annotations_is_upsert(self) -> None:
        self.assertEqual(save_portrait_annotations(self.database, "v1", [self.annotation]), 1)
        changed = replace(self.annotation, scene="室内场景")
        save_portrait_annotations(self.database, "v1", [changed])
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                "SELECT scene, clothing_type_json, reviewed FROM portrait_annotations"
            ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], "室内场景")
        self.assertEqual(json.loads(rows[0][1]), ["连衣裙"])
        self.assertEqual(rows[0][2], 1)

    def test_save_prediction_and_failure(self) -> None:
        save_portrait_annotations(self.database, "v1", [self.annotation])
        save_prediction(
            self.database, "v1", "photo.jpg", "abc123", "face_detection",
            "test-model", "v1", "", {"face_count": 1}, 12.5,
        )
        save_prediction(
            self.database, "v1", "photo.jpg", "abc123", "scene",
            "test-model", "v1", "prompts-v1", {}, None, "decode error",
        )
        with closing(sqlite3.connect(self.database)) as connection:
            rows = connection.execute(
                "SELECT task, status, prediction_json FROM portrait_predictions ORDER BY task"
            ).fetchall()
        self.assertEqual([(row[0], row[1]) for row in rows], [("face_detection", "success"), ("scene", "error")])
        self.assertEqual(json.loads(rows[0][2])["face_count"], 1)

    def test_save_evaluation_run_stores_config_and_metrics(self) -> None:
        save_evaluation_run(
            self.database, "run-1", "v1", "dev", "scene", "clip", "v1",
            "prompts-v1", {"seed": 42}, {"accuracy": 0.5},
        )
        with closing(sqlite3.connect(self.database)) as connection:
            row = connection.execute(
                "SELECT config_json, metrics_json FROM evaluation_runs WHERE run_id = 'run-1'"
            ).fetchone()
        self.assertEqual(json.loads(row[0])["seed"], 42)
        self.assertEqual(json.loads(row[1])["accuracy"], 0.5)

    def test_annotations_require_registered_dataset_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "尚未注册"):
            save_portrait_annotations(self.database, "missing", [self.annotation])


if __name__ == "__main__":
    unittest.main()
