from __future__ import annotations

import unittest

from maw.spoken_math import normalize_spoken_math


class SpokenMathTests(unittest.TestCase):
    def test_formats_documented_examples(self) -> None:
        self.assertEqual(normalize_spoken_math("x的平方加二x等于零")[0], "x² + 2x = 0")
        self.assertEqual(normalize_spoken_math("二分之一乘以根号x")[0], "1/2 × √x")

    def test_formats_explicit_power_subscript_parentheses_and_greek(self) -> None:
        text = "左括号阿尔法下标二加贝塔右括号的三次方大于等于零"

        formatted, _items = normalize_spoken_math(text)

        self.assertEqual(formatted, "(α₂ + β)^3 ≥ 0")

    def test_leaves_non_math_area_phrases_unchanged(self) -> None:
        for text in ("这里有平方公里的森林", "一平方公里", "立方米", "派人处理", "温度等于二十度"):
            with self.subTest(text=text):
                self.assertEqual(normalize_spoken_math(text)[0], text)

    def test_unmatched_items_are_unchanged(self) -> None:
        items = [
            {"text": "今天", "start": 0, "end": 400},
            {"text": "天气很好。", "start": 400, "end": 1000},
        ]

        text, normalized = normalize_spoken_math("", items)

        self.assertEqual(text, "今天天气很好。")
        self.assertEqual(normalized, items)

    def test_formula_items_merge_to_one_time_range_and_preserve_invariant(self) -> None:
        source = "先看，x的平方加二x等于零。结束"
        items = [
            {"text": char, "start": index * 100, "end": (index + 1) * 100}
            for index, char in enumerate(source)
        ]

        text, normalized = normalize_spoken_math("ignored", items)

        formula = next(item for item in normalized if item["text"] == "x² + 2x = 0")
        self.assertEqual((formula["start"], formula["end"]), (300, 1300))
        self.assertEqual(text, "先看，x² + 2x = 0。结束")
        self.assertEqual(text, "".join(item["text"] for item in normalized))
        self.assertTrue(all(left["end"] <= right["start"] for left, right in zip(normalized, normalized[1:])))

    def test_separate_formulas_in_one_item_do_not_duplicate_the_item(self) -> None:
        items = [{"text": "x的平方，接着y的平方", "start": 100, "end": 900}]

        text, normalized = normalize_spoken_math("ignored", items)

        self.assertEqual(text, "x²，接着y²")
        self.assertEqual(normalized, [{"text": text, "start": 100, "end": 900}])


if __name__ == "__main__":
    unittest.main()
