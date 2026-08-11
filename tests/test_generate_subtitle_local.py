from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import generate_subtitle_local


class GenerateSubtitleLocalTests(unittest.TestCase):
    def test_parser_exposes_only_local_qwen_devices_and_math_is_opt_in(self) -> None:
        parser = generate_subtitle_local.build_parser()

        defaults = parser.parse_args(["clip.wav"])
        enabled = parser.parse_args([
            "clip.wav",
            "--model-path", "/model",
            "--forced-aligner-path", "/aligner",
            "--device", "mps",
            "--math-mode",
        ])

        self.assertIsNone(defaults.device)
        self.assertFalse(defaults.math_mode)
        self.assertEqual(enabled.device, "mps")
        self.assertTrue(enabled.math_mode)
        with self.assertRaises(SystemExit):
            parser.parse_args(["clip.wav", "--device", "cuda"])

    def test_default_output_uses_local_qwen_suffix(self) -> None:
        self.assertEqual(
            generate_subtitle_local.default_output_path(Path("lesson.wav")),
            Path("lesson.qwen-asr-local.srt"),
        )

    def test_local_config_reader_selects_only_the_requested_local_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env"
            env_path.write_text(
                "DASHSCOPE_API_KEY=must-not-be-used\nMAW_LOCAL_QWEN_MODEL_PATH=/models/qwen\n",
                encoding="utf-8",
            )
            with mock.patch.object(generate_subtitle_local, "DEFAULT_ENV_PATH", env_path), mock.patch.dict(
                os.environ, {}, clear=True
            ):
                value = generate_subtitle_local._configured_value("MAW_LOCAL_QWEN_MODEL_PATH", "/fallback")

        self.assertEqual(value, "/models/qwen")

    def test_missing_input_fails_before_loading_runtime_or_reading_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = generate_subtitle_local.main([str(Path(temp_dir) / "missing.wav")])

        self.assertEqual(result, 2)


if __name__ == "__main__":
    unittest.main()
