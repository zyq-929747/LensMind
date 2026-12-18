from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.create_annotation_template import create_annotation_template


class AnnotationTemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary_directory.name)

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def test_create_annotation_template_recurses_and_sorts(self) -> None:
        images = self.root / "images"
        for relative_path in ("b.jpg", "a/2.png", "a/1.webp", "ignore.txt"):
            path = images / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test")

        output = self.root / "annotations" / "labels.csv"
        count = create_annotation_template(images, output)
        self.assertEqual(count, 3)
        with output.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(
            [row["image_path"] for row in rows],
            ["a/1.webp", "a/2.png", "b.jpg"],
        )
        self.assertTrue(all(row["label"] == "" for row in rows))
        self.assertTrue(all(row["split"] == "dev" for row in rows))
        self.assertTrue(all(row["reviewed"] == "no" for row in rows))

    def test_create_annotation_template_does_not_overwrite_by_default(self) -> None:
        images = self.root / "images"
        images.mkdir()
        (images / "photo.jpg").write_bytes(b"test")
        output = self.root / "labels.csv"
        output.write_text("manual annotation", encoding="utf-8")

        with self.assertRaisesRegex(FileExistsError, "已存在"):
            create_annotation_template(images, output)
        self.assertEqual(output.read_text(encoding="utf-8"), "manual annotation")

    def test_create_annotation_template_rejects_empty_directory(self) -> None:
        images = self.root / "images"
        images.mkdir()
        with self.assertRaisesRegex(ValueError, "没有可标注图片"):
            create_annotation_template(images, self.root / "labels.csv")


if __name__ == "__main__":
    unittest.main()
