from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from lensmind.portrait_annotations import (
    PORTRAIT_FIELDS,
    load_portrait_annotations,
    sync_portrait_annotation_template,
)


def _image(root: Path, name: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"image")


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=PORTRAIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _row(path: str, **overrides: str) -> dict[str, str]:
    row = {field: "" for field in PORTRAIT_FIELDS}
    row.update(
        {
            "image_path": path,
            "shoot_group": "shoot-1",
            "split": "dev",
            "style": "清新明亮",
            "scene": "室内场景",
            "shot_size": "半身",
            "clothing_type": "衬衫|长裤",
            "clothing_color": "白|蓝",
            "face_count": "1",
            "quality_flags": "复杂背景",
            "selected": "yes",
            "reviewed": "yes",
            "notes": "",
        }
    )
    row.update(overrides)
    return row


class PortraitAnnotationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary_directory.name)
        self.images = self.root / "images"
        self.manifest = self.root / "portrait.csv"

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def test_sync_creates_rows_for_nested_images(self) -> None:
        _image(self.images, "b.jpg")
        _image(self.images, "a/1.png")
        (self.images / "ignore.txt").write_text("x", encoding="utf-8")
        summary = sync_portrait_annotation_template(self.images, self.manifest)
        self.assertEqual((summary.added, summary.total), (2, 2))
        with self.manifest.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["image_path"] for row in rows], ["a/1.png", "b.jpg"])
        self.assertTrue(all(row["reviewed"] == "no" for row in rows))

    def test_sync_preserves_manual_fields_and_adds_new_images(self) -> None:
        _image(self.images, "old.jpg")
        sync_portrait_annotation_template(self.images, self.manifest)
        _write_rows(self.manifest, [_row("old.jpg", notes="人工保留")])
        _image(self.images, "new.jpg")
        summary = sync_portrait_annotation_template(self.images, self.manifest)
        self.assertEqual((summary.added, summary.kept, summary.total), (1, 1, 2))
        with self.manifest.open(encoding="utf-8-sig", newline="") as file:
            rows = {row["image_path"]: row for row in csv.DictReader(file)}
        self.assertEqual(rows["old.jpg"]["notes"], "人工保留")

    def test_sync_prune_removes_only_missing_rows(self) -> None:
        _image(self.images, "keep.jpg")
        _write_rows(
            self.manifest,
            [_row("keep.jpg"), _row("missing.jpg", shoot_group="shoot-2")],
        )
        summary = sync_portrait_annotation_template(self.images, self.manifest, prune=True)
        self.assertEqual(summary.removed, 1)
        with self.manifest.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([row["image_path"] for row in rows], ["keep.jpg"])

    def test_load_valid_multitask_annotation(self) -> None:
        _image(self.images, "photo.jpg")
        _write_rows(self.manifest, [_row("photo.jpg")])
        item = load_portrait_annotations(self.manifest, self.images)[0]
        self.assertEqual(item.clothing_type, ("衬衫", "长裤"))
        self.assertEqual(item.clothing_color, ("白", "蓝"))
        self.assertEqual(item.face_count, 1)
        self.assertTrue(item.selected)

    def test_load_rejects_shoot_group_split_leakage(self) -> None:
        _image(self.images, "1.jpg")
        _image(self.images, "2.jpg")
        _write_rows(
            self.manifest,
            [_row("1.jpg"), _row("2.jpg", split="test")],
        )
        with self.assertRaisesRegex(ValueError, "数据泄漏"):
            load_portrait_annotations(self.manifest, self.images)

    def test_load_rejects_invalid_scene(self) -> None:
        _image(self.images, "photo.jpg")
        _write_rows(self.manifest, [_row("photo.jpg", scene="外太空")])
        with self.assertRaisesRegex(ValueError, "scene 无效"):
            load_portrait_annotations(self.manifest, self.images)

    def test_load_rejects_invalid_quality_flag(self) -> None:
        _image(self.images, "photo.jpg")
        _write_rows(self.manifest, [_row("photo.jpg", quality_flags="很丑")])
        with self.assertRaisesRegex(ValueError, "quality_flags"):
            load_portrait_annotations(self.manifest, self.images)

    def test_load_rejects_negative_face_count(self) -> None:
        _image(self.images, "photo.jpg")
        _write_rows(self.manifest, [_row("photo.jpg", face_count="-1")])
        with self.assertRaisesRegex(ValueError, "非负整数"):
            load_portrait_annotations(self.manifest, self.images)

    def test_require_reviewed_skips_unreviewed_rows(self) -> None:
        _image(self.images, "1.jpg")
        _image(self.images, "2.jpg")
        _write_rows(
            self.manifest,
            [
                _row("1.jpg", reviewed="no"),
                _row("2.jpg", reviewed="yes", shoot_group="shoot-2"),
            ],
        )
        result = load_portrait_annotations(self.manifest, self.images, require_reviewed=True)
        self.assertEqual([item.image_path for item in result], ["2.jpg"])


if __name__ == "__main__":
    unittest.main()
