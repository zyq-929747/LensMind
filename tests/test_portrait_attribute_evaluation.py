from __future__ import annotations

import unittest

from lensmind.portrait_annotations import CLOTHING_COLORS, SCENE_LABELS
from lensmind.portrait_attribute_evaluation import (
    CLOTHING_COLOR_PROMPTS,
    CLOTHING_TYPE_LABELS,
    CLOTHING_TYPE_PROMPTS,
    SCENE_PROMPTS,
    SCENE_PROMPT_VERSIONS,
    calculate_multilabel_metrics,
    center_crop_box,
    portrait_clothing_box,
    top_k_labels,
)
from scripts.evaluate_portrait_attributes import build_parser


class PortraitAttributeEvaluationTests(unittest.TestCase):
    def test_default_config_uses_validated_improvements(self) -> None:
        args = build_parser().parse_args([])
        self.assertEqual(args.scene_prompt_version, "scene-v2")
        self.assertEqual(args.clothing_input, "clothing-region")
        self.assertEqual(args.output_dir.as_posix(), "reports/portrait_attributes_eval_dev_v2")

    def test_prompts_cover_supported_annotation_labels(self) -> None:
        self.assertEqual(tuple(SCENE_PROMPTS), SCENE_LABELS)
        self.assertEqual(tuple(CLOTHING_COLOR_PROMPTS), CLOTHING_COLORS)
        self.assertEqual(tuple(CLOTHING_TYPE_PROMPTS), CLOTHING_TYPE_LABELS)
        self.assertEqual(set(SCENE_PROMPT_VERSIONS), {"scene-v1", "scene-v2"})
        for prompts_by_label in SCENE_PROMPT_VERSIONS.values():
            self.assertEqual(tuple(prompts_by_label), SCENE_LABELS)
        for prompts in [
            *SCENE_PROMPT_VERSIONS["scene-v2"].values(),
            *CLOTHING_TYPE_PROMPTS.values(),
            *CLOTHING_COLOR_PROMPTS.values(),
        ]:
            self.assertTrue(prompts)
            self.assertTrue(all(prompt.strip() for prompt in prompts))

    def test_center_crop_box(self) -> None:
        self.assertEqual(center_crop_box(100, 80), (10, 8, 90, 72))
        self.assertEqual(center_crop_box(100, 80, 1), (0, 0, 100, 80))
        with self.assertRaisesRegex(ValueError, "裁剪比例"):
            center_crop_box(100, 80, 0)
        with self.assertRaisesRegex(ValueError, "宽高"):
            center_crop_box(0, 80)

    def test_portrait_clothing_box(self) -> None:
        self.assertEqual(portrait_clothing_box(100, 100), (15, 20, 85, 95))
        self.assertEqual(portrait_clothing_box(1, 1), (0, 0, 1, 1))
        with self.assertRaisesRegex(ValueError, "宽高"):
            portrait_clothing_box(100, 0)

    def test_top_k_labels(self) -> None:
        self.assertEqual(top_k_labels(("a", "b", "c"), 2), ("a", "b"))
        with self.assertRaisesRegex(ValueError, "不能重复"):
            top_k_labels(("a", "a"), 1)
        with self.assertRaisesRegex(ValueError, "k 必须"):
            top_k_labels(("a", "b"), 0)

    def test_multilabel_metrics_partial_match(self) -> None:
        metrics = calculate_multilabel_metrics(
            [(["外套", "长裤"], ["长裤", "毛衣"])],
            ["外套", "长裤", "毛衣"],
        )
        self.assertEqual(metrics["micro_precision"], 0.5)
        self.assertEqual(metrics["micro_recall"], 0.5)
        self.assertEqual(metrics["micro_f1"], 0.5)
        self.assertEqual(metrics["macro_f1"], 0.5)
        self.assertEqual(metrics["subset_accuracy"], 0.0)
        self.assertEqual(metrics["per_label"]["长裤"]["f1"], 1.0)
        self.assertEqual(metrics["per_label"]["毛衣"]["support"], 0)
        self.assertIsNone(metrics["per_label"]["毛衣"]["f1"])

    def test_multilabel_metrics_perfect_match(self) -> None:
        metrics = calculate_multilabel_metrics(
            [(["白", "红"], ["红", "白"]), (["黑"], ["黑"])],
            ["黑", "白", "红"],
        )
        self.assertEqual(metrics["micro_f1"], 1.0)
        self.assertEqual(metrics["macro_f1"], 1.0)
        self.assertEqual(metrics["subset_accuracy"], 1.0)
        self.assertEqual(metrics["exact_match_count"], 2)

    def test_multilabel_metrics_reject_unknown_and_empty(self) -> None:
        with self.assertRaisesRegex(ValueError, "记录为空"):
            calculate_multilabel_metrics([], ["黑"])
        with self.assertRaisesRegex(ValueError, "未知标签"):
            calculate_multilabel_metrics([(["不存在"], [])], ["黑"])


if __name__ == "__main__":
    unittest.main()
