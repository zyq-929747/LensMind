from __future__ import annotations

import unittest

from lensmind.styles import (
    PROMPT_REGISTRY,
    PROMPT_VERSION,
    STYLE_PROMPTS,
    STYLE_PROMPTS_V2,
    STYLE_PROMPTS_V2_1,
    TARGETED_STYLE_LABELS,
    get_style_prompts,
)
from scripts.evaluate import build_parser


class StylePromptTests(unittest.TestCase):
    def test_default_prompt_version_remains_v1(self) -> None:
        self.assertEqual(PROMPT_VERSION, "styles-v1")
        self.assertIs(get_style_prompts(), STYLE_PROMPTS)
        self.assertIs(PROMPT_REGISTRY["styles-v1"], STYLE_PROMPTS)

    def test_v2_preserves_labels_and_has_three_distinct_prompts(self) -> None:
        self.assertEqual(list(STYLE_PROMPTS_V2), list(STYLE_PROMPTS))
        for label, prompts in STYLE_PROMPTS_V2.items():
            with self.subTest(label=label):
                self.assertEqual(len(prompts), 3)
                self.assertEqual(len(set(prompts)), 3)
                self.assertTrue(all(prompt.strip() for prompt in prompts))

    def test_v2_1_only_changes_three_targeted_labels(self) -> None:
        self.assertEqual(list(STYLE_PROMPTS_V2_1), list(STYLE_PROMPTS))
        for label in STYLE_PROMPTS:
            with self.subTest(label=label):
                expected = STYLE_PROMPTS_V2[label] if label in TARGETED_STYLE_LABELS else STYLE_PROMPTS[label]
                self.assertEqual(STYLE_PROMPTS_V2_1[label], expected)
        self.assertEqual(
            sum(STYLE_PROMPTS_V2_1[label] != STYLE_PROMPTS[label] for label in STYLE_PROMPTS),
            3,
        )
        self.assertIs(get_style_prompts("styles-v2.1"), STYLE_PROMPTS_V2_1)

    def test_unknown_prompt_version_fails_clearly(self) -> None:
        with self.assertRaisesRegex(ValueError, "未知提示词版本"):
            get_style_prompts("styles-unknown")

    def test_evaluate_parser_accepts_v2_and_defaults_to_v1(self) -> None:
        parser = build_parser()
        self.assertEqual(parser.parse_args([]).prompt_version, "styles-v1")
        self.assertEqual(
            parser.parse_args(["--prompt-version", "styles-v2"]).prompt_version,
            "styles-v2",
        )


if __name__ == "__main__":
    unittest.main()
