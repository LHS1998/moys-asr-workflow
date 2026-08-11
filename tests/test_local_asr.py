from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from maw.local_asr import (
    LocalAsrError,
    LocalTranscription,
    QwenAsrEngine,
    build_local_segments,
    is_mps_unsupported_error,
    resolve_device,
    restore_alignment_text,
)
from maw.spoken_math import MATH_CONTEXT


class LocalAsrTests(unittest.TestCase):
    def test_resolve_device_prefers_mps_and_supports_explicit_cpu(self) -> None:
        torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)))
        with mock.patch.dict("sys.modules", {"torch": torch}):
            self.assertEqual(resolve_device("auto"), "mps")
            self.assertEqual(resolve_device("mps"), "mps")
            self.assertEqual(resolve_device("cpu"), "cpu")

    def test_explicit_mps_reports_unavailable(self) -> None:
        torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)))
        with mock.patch.dict("sys.modules", {"torch": torch}):
            with self.assertRaisesRegex(LocalAsrError, "MPS 不可用"):
                resolve_device("mps")

    def test_mps_unimplemented_operator_is_recognized(self) -> None:
        self.assertTrue(is_mps_unsupported_error(RuntimeError("aten::foo is not implemented for MPS")))
        self.assertFalse(is_mps_unsupported_error(RuntimeError("out of memory on cpu")))

    def test_mps_unimplemented_operator_stops_without_retrying(self) -> None:
        class Runtime:
            calls = 0

            def transcribe(self, **_kwargs: object) -> list[object]:
                self.calls += 1
                raise RuntimeError("aten::foo is not implemented for MPS")

        runtime = Runtime()
        engine = QwenAsrEngine("/model", "/aligner", device="mps")
        engine._runtime = runtime
        engine.device = "mps"

        with self.assertRaisesRegex(LocalAsrError, "改为 CPU"):
            engine.transcribe(Path("sample.wav"))

        self.assertEqual(runtime.calls, 1)

    def test_restores_punctuation_and_spaces_from_asr_text(self) -> None:
        items = [
            {"text": "Hello", "start": 0, "end": 100},
            {"text": "world", "start": 100, "end": 200},
        ]

        restored = restore_alignment_text("Hello, world!", items)

        self.assertEqual([item["text"] for item in restored], ["Hello,", " world!"])

    def test_transcribe_uses_math_context_and_converts_seconds_to_integer_ms(self) -> None:
        captured: dict[str, object] = {}

        class Runtime:
            def transcribe(self, **kwargs: object) -> list[object]:
                captured.update(kwargs)
                return [SimpleNamespace(
                    text="x的平方加二x等于零",
                    language="Chinese",
                    time_stamps=[
                        SimpleNamespace(text="x", start_time=0.0, end_time=0.1),
                        SimpleNamespace(text="的", start_time=0.1, end_time=0.2),
                        SimpleNamespace(text="平", start_time=0.2, end_time=0.3),
                        SimpleNamespace(text="方", start_time=0.3, end_time=0.4),
                        SimpleNamespace(text="加", start_time=0.4, end_time=0.5),
                        SimpleNamespace(text="二", start_time=0.5, end_time=0.6),
                        SimpleNamespace(text="x", start_time=0.6, end_time=0.7),
                        SimpleNamespace(text="等", start_time=0.7, end_time=0.8),
                        SimpleNamespace(text="于", start_time=0.8, end_time=0.9),
                        SimpleNamespace(text="零", start_time=0.9, end_time=1.0),
                    ],
                )]

        engine = QwenAsrEngine("/model", "/aligner", device="mps", math_mode=True)
        engine._runtime = Runtime()
        engine.device = "mps"

        result = engine.transcribe(Path("sample.wav"), language="zh")

        self.assertEqual(captured["context"], MATH_CONTEXT)
        self.assertTrue(captured["return_time_stamps"])
        self.assertEqual(result.text, "x² + 2x = 0")
        self.assertEqual(result.items, [{"text": "x² + 2x = 0", "start": 0, "end": 1000}])
        self.assertEqual(result.text, "".join(item["text"] for item in result.items))

    def test_math_mode_is_off_by_default(self) -> None:
        class Runtime:
            def transcribe(self, **kwargs: object) -> list[object]:
                self.kwargs = kwargs
                return [SimpleNamespace(
                    text="x的平方",
                    language="Chinese",
                    time_stamps=[SimpleNamespace(text="x的平方", start_time=0, end_time=1)],
                )]

        runtime = Runtime()
        engine = QwenAsrEngine("/model", "/aligner")
        engine._runtime = runtime
        result = engine.transcribe(Path("sample.wav"))

        self.assertEqual(runtime.kwargs["context"], "")
        self.assertEqual(result.text, "x的平方")

    def test_segment_text_always_joins_items(self) -> None:
        transcription = LocalTranscription(
            text="ignored",
            language="Chinese",
            items=[
                {"text": "一", "start": 0, "end": 200},
                {"text": "二", "start": 200, "end": 400},
            ],
        )

        segments = build_local_segments(transcription, duration_ms=400)

        self.assertTrue(segments)
        for segment in segments:
            self.assertEqual(segment["text"], "".join(item["text"] for item in segment["items"]))


if __name__ == "__main__":
    unittest.main()
