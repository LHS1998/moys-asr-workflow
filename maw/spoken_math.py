"""Conservative spoken-math formatting for subtitle text.

The public seam is :func:`normalize_spoken_math`: callers provide ASR text and
optional timestamp items, and receive text/items that still satisfy MAW's
``segment.text == ''.join(item['text'] ...)`` invariant.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final


MATH_CONTEXT: Final = (
    "这是中文数学课程转写。忠实记录口述内容，不求解、不补充；变量使用拉丁或希腊字母，"
    "明确口述的运算符使用 + − × ÷ = ≠ ≈ < > ≤ ≥，平方和立方使用 ²/³，根号使用 √，"
    "简单分数使用 a/b，括号使用 ()。"
)

_DIGITS: Final = {
    "零": "0", "一": "1", "二": "2", "三": "3", "四": "4",
    "五": "5", "六": "6", "七": "7", "八": "8", "九": "9",
}
_SUBSCRIPTS: Final = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
_GREEK: Final = {
    "阿尔法": "α", "贝塔": "β", "伽马": "γ", "德尔塔": "δ",
    "西塔": "θ", "拉姆达": "λ", "缪": "μ", "派": "π", "西格玛": "σ",
}
_BINARY_OPERATORS: Final = (
    ("大于等于", " ≥ "), ("小于等于", " ≤ "), ("不等于", " ≠ "),
    ("约等于", " ≈ "), ("等于", " = "), ("大于", " > "), ("小于", " < "),
    ("乘以", " × "), ("除以", " ÷ "), ("加上", " + "), ("减去", " − "),
)
_SHORT_BINARY_OPERATORS: Final = (("加", " + "), ("减", " − "), ("乘", " × "), ("除", " ÷ "))

_SPOKEN_ATOM = r"(?:[A-Za-zα-ωΑ-Ω0-9零一二三四五六七八九]|阿尔法|贝塔|伽马|德尔塔|西塔|拉姆达|缪|派|西格玛)"
_FORMULA_CHAR = r"A-Za-zα-ωΑ-Ω0-9零一二三四五六七八九²³⁰¹⁴⁵⁶⁷⁸⁹₀-₉√)"


@dataclass(frozen=True, slots=True)
class _Edit:
    start: int
    end: int
    replacement: str
    priority: int


def normalize_spoken_math(
    text: str,
    items: Sequence[Mapping[str, Any]] = (),
) -> tuple[str, list[dict[str, Any]]]:
    """Return math-readable text while preserving useful timestamp ranges.

    Rules intentionally cover explicit school-level formula phrases only.  If
    timestamp items are present, every affected contiguous item range becomes
    one item spanning the original range; unaffected items remain unchanged.
    """
    copied = [dict(item) for item in items]
    source = "".join(str(item.get("text", "")) for item in copied) if copied else text
    edits = _math_edits(source)
    if not edits:
        return source, copied
    formatted = _apply_edits(source, edits)
    if not copied:
        return formatted, []
    return formatted, _apply_item_edits(source, copied, edits)


def _math_edits(text: str) -> list[_Edit]:
    candidates: list[_Edit] = []

    def add(pattern: str, replacement: str | Any, priority: int, flags: int = 0) -> None:
        for match in re.finditer(pattern, text, flags):
            value = replacement(match) if callable(replacement) else replacement
            candidates.append(_Edit(match.start(), match.end(), value, priority))

    atom = _SPOKEN_ATOM
    add(
        rf"(?P<base>{atom})的平方根",
        lambda match: f"√{_atom(match.group('base'))}",
        100,
    )
    add(
        rf"(?P<den>{atom})分之(?P<num>{atom})",
        lambda match: f"{_atom(match.group('num'))}/{_atom(match.group('den'))}",
        100,
    )
    add(r"右括号(?:的)?平方", ")²", 95)
    add(r"右括号(?:的)?立方", ")³", 95)
    add(
        r"右括号(?:的)?(?P<exp>[零一二三四五六七八九0-9])次方",
        lambda match: f")^{_atom(match.group('exp'))}",
        95,
    )
    add(
        rf"(?P<base>{atom})(?:的)?平方(?!公里|千米|米|厘米|毫米)",
        lambda match: f"{_atom(match.group('base'))}²",
        90,
    )
    add(
        rf"(?P<base>{atom})(?:的)?立方(?!公里|千米|米|厘米|毫米)",
        lambda match: f"{_atom(match.group('base'))}³",
        90,
    )
    add(
        rf"(?P<base>{atom})(?:的)?(?P<exp>[零一二三四五六七八九0-9])次方",
        lambda match: f"{_atom(match.group('base'))}^{_atom(match.group('exp'))}",
        85,
    )
    add(
        rf"(?P<base>{atom})下标(?P<sub>[零一二三四五六七八九0-9])",
        lambda match: f"{_atom(match.group('base'))}{_atom(match.group('sub')).translate(_SUBSCRIPTS)}",
        85,
    )
    add(
        rf"根号(?P<value>{atom})",
        lambda match: f"√{_atom(match.group('value'))}",
        80,
    )

    for spoken, symbol in _BINARY_OPERATORS:
        for match in re.finditer(re.escape(spoken), text):
            if _has_formula_neighbors(text, match.start(), match.end()):
                candidates.append(_Edit(match.start(), match.end(), symbol, 60))
    add(r"左括号", "(", 60)
    add(r"右括号", ")", 60)

    for spoken, symbol in _SHORT_BINARY_OPERATORS:
        for match in re.finditer(spoken, text):
            if _has_formula_neighbors(text, match.start(), match.end()):
                candidates.append(_Edit(match.start(), match.end(), symbol, 55))

    for spoken, symbol in _GREEK.items():
        for match in re.finditer(re.escape(spoken), text):
            if spoken != "派" or _has_formula_neighbors(text, match.start(), match.end(), one_side=True):
                candidates.append(_Edit(match.start(), match.end(), symbol, 50))

    for match in re.finditer(r"[零一二三四五六七八九]", text):
        index = match.start()
        next_char = text[index + 1:index + 2]
        prefix = text[:index]
        follows_operator = any(
            prefix.endswith(spoken) and _has_formula_neighbors(text, index - len(spoken), index)
            for spoken, _symbol in (*_BINARY_OPERATORS, *_SHORT_BINARY_OPERATORS)
        )
        if (next_char and re.fullmatch(r"[A-Za-zα-ωΑ-Ω]", next_char)) or follows_operator:
            candidates.append(_Edit(index, index + 1, _DIGITS[match.group()], 40))

    accepted: list[_Edit] = []
    for candidate in sorted(candidates, key=lambda edit: (-edit.priority, edit.start, -(edit.end - edit.start))):
        if any(candidate.start < existing.end and existing.start < candidate.end for existing in accepted):
            continue
        accepted.append(candidate)
    return sorted(accepted, key=lambda edit: edit.start)


def _atom(value: str) -> str:
    if value in _DIGITS:
        return _DIGITS[value]
    return _GREEK.get(value, value)


def _has_formula_neighbors(text: str, start: int, end: int, *, one_side: bool = False) -> bool:
    left = text[:start].rstrip()
    right = text[end:].lstrip()
    left_math = bool(re.search(rf"(?:{_SPOKEN_ATOM}|平方|立方|次方|右括号)$", left))
    right_math = bool(re.match(rf"(?:{_SPOKEN_ATOM}|根号|左括号)", right))
    return (left_math or right_math) if one_side else (left_math and right_math)


def _apply_edits(text: str, edits: Sequence[_Edit]) -> str:
    parts: list[str] = []
    cursor = 0
    for edit in edits:
        parts.extend((text[cursor:edit.start], edit.replacement))
        cursor = edit.end
    parts.append(text[cursor:])
    return "".join(parts)


def _apply_item_edits(
    source: str,
    items: list[dict[str, Any]],
    edits: Sequence[_Edit],
) -> list[dict[str, Any]]:
    offsets: list[tuple[int, int]] = []
    cursor = 0
    for item in items:
        end = cursor + len(str(item.get("text", "")))
        offsets.append((cursor, end))
        cursor = end

    ranges: list[tuple[int, int, list[_Edit]]] = []
    for cluster_start, cluster_end, cluster_edits in _edit_clusters(source, edits):
        first = next(index for index, (_start, end) in enumerate(offsets) if cluster_start < end)
        last = max(index for index, (start, _end) in enumerate(offsets) if start < cluster_end)
        if ranges and first <= ranges[-1][1]:
            prior_first, prior_last, prior_edits = ranges[-1]
            ranges[-1] = (prior_first, max(prior_last, last), [*prior_edits, *cluster_edits])
        else:
            ranges.append((first, last, cluster_edits))

    output: list[dict[str, Any]] = []
    item_cursor = 0
    for first, last, range_edits in ranges:
        output.extend(dict(item) for item in items[item_cursor:first])
        start_offset, _ = offsets[first]
        _, end_offset = offsets[last]
        local_edits = [
            _Edit(edit.start - start_offset, edit.end - start_offset, edit.replacement, edit.priority)
            for edit in range_edits
        ]
        merged = dict(items[first])
        merged["text"] = _apply_edits(source[start_offset:end_offset], local_edits)
        merged["start"] = int(items[first].get("start", 0))
        merged["end"] = int(items[last].get("end", merged["start"]))
        speakers = {str(item.get("speaker")) for item in items[first:last + 1] if item.get("speaker") is not None}
        if len(speakers) == 1:
            merged["speaker"] = speakers.pop()
        else:
            merged.pop("speaker", None)
        output.append(merged)
        item_cursor = last + 1
    output.extend(dict(item) for item in items[item_cursor:])
    return output


def _edit_clusters(text: str, edits: Sequence[_Edit]) -> list[tuple[int, int, list[_Edit]]]:
    """Group edits belonging to one continuous spoken formula."""
    clusters: list[tuple[int, int, list[_Edit]]] = []
    for edit in edits:
        if clusters and _formula_gap(text[clusters[-1][1]:edit.start]):
            start, _end, prior = clusters[-1]
            clusters[-1] = (start, edit.end, [*prior, edit])
        else:
            clusters.append((edit.start, edit.end, [edit]))

    expanded: list[tuple[int, int, list[_Edit]]] = []
    atom_chars = re.compile(r"[A-Za-zα-ωΑ-Ω0-9零一二三四五六七八九]")
    for start, end, cluster_edits in clusters:
        while start > 0 and atom_chars.fullmatch(text[start - 1]):
            start -= 1
        while end < len(text) and atom_chars.fullmatch(text[end]):
            end += 1
        expanded.append((start, end, cluster_edits))
    return expanded


def _formula_gap(value: str) -> bool:
    return not value or re.fullmatch(r"[\sA-Za-zα-ωΑ-Ω0-9零一二三四五六七八九²³⁰¹⁴⁵⁶⁷⁸⁹₀-₉√()]+", value) is not None


__all__ = ["MATH_CONTEXT", "normalize_spoken_math"]
