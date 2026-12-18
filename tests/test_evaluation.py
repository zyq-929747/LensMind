from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from lensmind.evaluation import (
    Annotation,
    calculate_metrics,
    compare_strategies,
    load_annotations,
    run_evaluation,
    select_annotations,
)
from lensmind.models import StyleScore
from lensmind.styles import STYLE_PROMPTS
from scripts.evaluate import save_reports


def _image(root: Path, relative_path: str = "photo.jpg") -> Path:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"test-image")
    return path


def _write_manifest(root: Path, rows: list[dict[str, str]]) -> Path:
    path = root / "labels.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["image_path", "label", "split", "reviewed", "notes"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "image_path": "photo.jpg",
        "label": "黑白",
        "split": "dev",
        "reviewed": "yes",
        "notes": "",
    }
    row.update(overrides)
    return row


def _annotation(root: Path, label: str = "黑白", name: str = "photo.jpg") -> Annotation:
    return Annotation(name, _image(root, name), label, "dev", True, "")


def _ranking(top1: str, second: str = "复古") -> tuple[StyleScore, ...]:
    labels = [top1]
    if second != top1:
        labels.append(second)
    labels.extend(label for label in STYLE_PROMPTS if label not in labels)
    return tuple(StyleScore(label, float(100 - index)) for index, label in enumerate(labels))


class EvaluationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self._temporary_directory.name)

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def test_load_annotations_accepts_utf8_bom_and_nested_path(self) -> None:
        _image(self.root, "nested/photo.jpg")
        manifest = _write_manifest(self.root, [_row(image_path="nested/photo.jpg")])
        result = load_annotations(manifest, self.root)
        self.assertEqual(result[0].image_path, "nested/photo.jpg")
        self.assertEqual(result[0].label, "黑白")
        self.assertTrue(result[0].reviewed)

    def test_load_annotations_rejects_missing_columns(self) -> None:
        manifest = self.root / "bad.csv"
        manifest.write_text("image_path,label\nphoto.jpg,黑白\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "缺少字段"):
            load_annotations(manifest, self.root)

    def test_load_annotations_rejects_blank_label(self) -> None:
        _image(self.root)
        manifest = _write_manifest(self.root, [_row(label="")])
        with self.assertRaisesRegex(ValueError, "尚未填写"):
            load_annotations(manifest, self.root)

    def test_load_annotations_rejects_unknown_label(self) -> None:
        _image(self.root)
        manifest = _write_manifest(self.root, [_row(label="未知风格")])
        with self.assertRaisesRegex(ValueError, "标签.*无效"):
            load_annotations(manifest, self.root)

    def test_load_annotations_rejects_duplicate_path(self) -> None:
        _image(self.root)
        manifest = _write_manifest(self.root, [_row(), _row(split="test")])
        with self.assertRaisesRegex(ValueError, "重复引用"):
            load_annotations(manifest, self.root)

    def test_load_annotations_rejects_parent_traversal(self) -> None:
        manifest = _write_manifest(self.root, [_row(image_path="../outside.jpg")])
        with self.assertRaisesRegex(ValueError, "相对路径"):
            load_annotations(manifest, self.root)

    def test_load_annotations_rejects_missing_image(self) -> None:
        manifest = _write_manifest(self.root, [_row(image_path="missing.jpg")])
        with self.assertRaisesRegex(FileNotFoundError, "图片不存在"):
            load_annotations(manifest, self.root)

    def test_reviewed_true_values(self) -> None:
        _image(self.root)
        for value in ("yes", "y", "true", "1", "YES"):
            with self.subTest(value=value):
                manifest = _write_manifest(self.root, [_row(reviewed=value)])
                self.assertTrue(load_annotations(manifest, self.root)[0].reviewed)

    def test_reviewed_false_values(self) -> None:
        _image(self.root)
        for value in ("no", "n", "false", "0", ""):
            with self.subTest(value=value):
                manifest = _write_manifest(self.root, [_row(reviewed=value)])
                self.assertFalse(load_annotations(manifest, self.root)[0].reviewed)

    def test_load_annotations_rejects_invalid_reviewed_value(self) -> None:
        _image(self.root)
        manifest = _write_manifest(self.root, [_row(reviewed="maybe")])
        with self.assertRaisesRegex(ValueError, "reviewed 无效"):
            load_annotations(manifest, self.root)

    def test_select_annotations_filters_split_and_review(self) -> None:
        dev = _annotation(self.root)
        test = Annotation(
            "test.jpg",
            _image(self.root, "test.jpg"),
            "复古",
            "test",
            False,
            "",
        )
        self.assertEqual(select_annotations([dev, test], "test"), [test])
        with self.assertRaisesRegex(ValueError, "没有"):
            select_annotations([dev, test], "test", require_reviewed=True)

    def test_run_evaluation_compares_both_strategies(self) -> None:
        item = _annotation(self.root)
        calls: list[str] = []

        def rank_image(_path: Path, strategy: str):
            calls.append(strategy)
            return _ranking("黑白")

        records = run_evaluation([item], rank_image)
        self.assertEqual(calls, ["single", "multi"])
        self.assertEqual([record.top1_label for record in records], ["黑白", "黑白"])

    def test_run_evaluation_retains_inference_failure(self) -> None:
        item = _annotation(self.root)

        def rank_image(_path: Path, _strategy: str):
            raise RuntimeError("broken image")

        records = run_evaluation([item], rank_image, strategies=["single"])
        self.assertEqual(records[0].error, "RuntimeError: broken image")
        self.assertFalse(records[0].succeeded)
        self.assertEqual(records[0].ranked_labels, ())

    def test_run_evaluation_rejects_unknown_strategy(self) -> None:
        item = _annotation(self.root)
        with self.assertRaisesRegex(ValueError, "不支持"):
            run_evaluation([item], lambda _path, _strategy: _ranking("黑白"), ["bad"])

    def test_run_evaluation_rejects_empty_or_duplicate_strategies(self) -> None:
        item = _annotation(self.root)
        for strategies in ([], ["single", "single"]):
            with self.subTest(strategies=strategies):
                with self.assertRaisesRegex(ValueError, "策略"):
                    run_evaluation(
                        [item],
                        lambda _path, _strategy: _ranking("黑白"),
                        strategies,
                    )

    def test_run_evaluation_converts_invalid_ranking_to_error(self) -> None:
        item = _annotation(self.root)
        records = run_evaluation(
            [item],
            lambda _path, _strategy: [StyleScore("黑白", 90.0)],
            strategies=["single"],
        )
        self.assertIn("不足 3 类", records[0].error or "")

    def test_calculate_metrics_perfect_eight_class_predictions(self) -> None:
        annotations = [
            _annotation(self.root, label, f"{index}.jpg")
            for index, label in enumerate(STYLE_PROMPTS)
        ]
        records = run_evaluation(
            annotations,
            lambda path, _strategy: _ranking(annotations[int(path.stem)].label),
            strategies=["single"],
        )
        metrics = calculate_metrics(records)
        self.assertAlmostEqual(metrics["top1_accuracy"], 1.0)
        self.assertAlmostEqual(metrics["top3_hit_rate"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertAlmostEqual(metrics["coverage"], 1.0)

    def test_failed_samples_count_as_misses_not_silently_dropped(self) -> None:
        records = run_evaluation(
            [_annotation(self.root)],
            lambda _path, _strategy: (_ for _ in ()).throw(RuntimeError("failure")),
            strategies=["single"],
        )
        metrics = calculate_metrics(records)
        self.assertEqual(metrics["selected_count"], 1)
        self.assertEqual(metrics["evaluated_count"], 0)
        self.assertEqual(metrics["failed_count"], 1)
        self.assertEqual(metrics["top1_accuracy"], 0.0)
        self.assertEqual(metrics["top3_hit_rate"], 0.0)
        self.assertEqual(metrics["coverage"], 0.0)
        self.assertIsNone(metrics["latency_ms_mean"])

    def test_top3_hit_does_not_count_as_top1_correct(self) -> None:
        records = run_evaluation(
            [_annotation(self.root, "黑白")],
            lambda _path, _strategy: _ranking("复古", "黑白"),
            strategies=["single"],
        )
        metrics = calculate_metrics(records)
        self.assertEqual(metrics["top1_accuracy"], 0.0)
        self.assertEqual(metrics["top3_hit_rate"], 1.0)
        self.assertEqual(metrics["confusion_matrix"][0][1], 1)

    def test_macro_f1_and_per_class_recall(self) -> None:
        annotations = [
            _annotation(self.root, "黑白", "1.jpg"),
            _annotation(self.root, "黑白", "2.jpg"),
            _annotation(self.root, "复古", "3.jpg"),
        ]
        answers = iter(["黑白", "复古", "复古"])
        records = run_evaluation(
            annotations,
            lambda _path, _strategy: _ranking(next(answers)),
            strategies=["single"],
        )
        metrics = calculate_metrics(records)
        self.assertAlmostEqual(metrics["macro_f1"], 2 / 3)
        self.assertAlmostEqual(metrics["per_class"]["黑白"]["recall"], 0.5)
        self.assertAlmostEqual(metrics["per_class"]["复古"]["recall"], 1.0)
        self.assertIsNone(metrics["per_class"]["极简"]["f1"])

    def test_calculate_metrics_rejects_mixed_strategies(self) -> None:
        records = run_evaluation(
            [_annotation(self.root)],
            lambda _path, _strategy: _ranking("黑白"),
        )
        with self.assertRaisesRegex(ValueError, "一种提示词策略"):
            calculate_metrics(records)

    def test_compare_strategies_returns_multi_minus_single(self) -> None:
        item = _annotation(self.root)
        single_order = ["复古", "电影感", "极简", "清新明亮", "暗调情绪", "高饱和", "纪实", "黑白"]
        single_ranking = tuple(
            StyleScore(label, float(100 - index))
            for index, label in enumerate(single_order)
        )
        single = calculate_metrics(
            run_evaluation([item], lambda _path, _strategy: single_ranking, ["single"])
        )
        multi = calculate_metrics(
            run_evaluation([item], lambda _path, _strategy: _ranking("黑白"), ["multi"])
        )
        comparison = compare_strategies({"single": single, "multi": multi})
        self.assertAlmostEqual(comparison["top1_accuracy_delta_multi_minus_single"], 1.0)
        self.assertAlmostEqual(comparison["top3_hit_rate_delta_multi_minus_single"], 1.0)

    def test_save_reports_writes_metrics_predictions_badcases_and_images(self) -> None:
        item = _annotation(self.root)
        single_records = run_evaluation(
            [item], lambda _path, _strategy: _ranking("复古"), ["single"]
        )
        multi_records = run_evaluation(
            [item], lambda _path, _strategy: _ranking("黑白"), ["multi"]
        )
        metrics = {
            "single": calculate_metrics(single_records),
            "multi": calculate_metrics(multi_records),
        }
        config = {
            "manifest": "labels.csv",
            "image_dir": "images",
            "split": "dev",
            "require_reviewed": False,
            "model_name": "ViT-B/32",
            "prompt_version": "styles-v1",
            "device": "cpu",
            "seed": 42,
            "created_at_utc": "2026-12-18T00:00:00+00:00",
        }
        output = self.root / "report"
        save_reports([*single_records, *multi_records], metrics, output, config)

        expected = {
            "metrics.json",
            "experiment_config.json",
            "predictions.csv",
            "badcases.csv",
            "confusion_matrix_single.csv",
            "confusion_matrix_multi.csv",
            "confusion_matrices.png",
            "metrics_comparison.png",
        }
        self.assertEqual(expected, {path.name for path in output.iterdir()})
        payload = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            payload["comparison_multi_minus_single"][
                "top1_accuracy_delta_multi_minus_single"
            ],
            1.0,
        )
        with (output / "badcases.csv").open(encoding="utf-8-sig", newline="") as file:
            badcases = list(csv.DictReader(file))
        self.assertEqual(len(badcases), 1)
        self.assertEqual(badcases[0]["strategy"], "single")
        self.assertGreater((output / "confusion_matrices.png").stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
