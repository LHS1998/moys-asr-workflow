"""Offline Qwen3-ASR adapter and MAW subtitle output helpers."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from generate_subtitle_qwen_api import (
    extract_audio,
    generate_srt,
    get_duration_sec,
    parse_duration,
    repair_nonpositive_duration_segments,
    split_segments_auto,
)
from maw.local_runtime import QWEN_MODEL_ID
from maw.spoken_math import MATH_CONTEXT, normalize_spoken_math


ProgressCallback = Callable[[str], None]
VIDEO_EXTENSIONS = frozenset({
    ".mp4", ".mkv", ".avi", ".mov", ".wmv", ".flv", ".webm", ".ts", ".m4v",
})


class LocalAsrError(RuntimeError):
    """Raised for invalid local setup or failed inference."""


class MissingLocalDependency(LocalAsrError):
    """Raised when the optional local environment is not installed."""


@dataclass(frozen=True, slots=True)
class LocalTranscription:
    text: str
    language: str
    items: list[dict[str, Any]]
    model: str = QWEN_MODEL_ID


@dataclass(frozen=True, slots=True)
class LocalOutputPaths:
    srt: Path
    json: Path | None
    html: Path | None


_QWEN_LANGUAGE_NAMES = {
    "zh": "Chinese", "yue": "Cantonese", "en": "English", "ja": "Japanese",
    "de": "German", "ko": "Korean", "ru": "Russian", "fr": "French",
    "pt": "Portuguese", "ar": "Arabic", "it": "Italian", "es": "Spanish",
    "hi": "Hindi", "id": "Indonesian", "th": "Thai", "tr": "Turkish",
    "uk": "Ukrainian", "vi": "Vietnamese", "cs": "Czech", "da": "Danish",
    "fil": "Filipino", "fi": "Finnish", "is": "Icelandic", "ms": "Malay",
    "no": "Norwegian", "pl": "Polish", "sv": "Swedish",
}
_SPACE_SEPARATED_LANGUAGES = frozenset({
    "arabic", "czech", "danish", "dutch", "english", "finnish", "french",
    "german", "greek", "hindi", "hungarian", "indonesian", "italian", "malay",
    "macedonian", "persian", "polish", "portuguese", "romanian", "russian",
    "spanish", "swedish", "thai", "turkish", "ukrainian", "vietnamese",
})


def resolve_device(device: str) -> str:
    """Resolve ``auto`` to MPS first and otherwise CPU."""
    normalized = device.strip().lower()
    if normalized not in {"auto", "mps", "cpu"}:
        raise ValueError("device must be one of: auto, mps, cpu")
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as error:
        raise MissingLocalDependency("缺少 torch；请运行 `uv sync --extra local` 或在 Launcher 安装本地运行环境。") from error
    mps_ready = bool(torch.backends.mps.is_available())
    if normalized == "mps" and not mps_ready:
        raise LocalAsrError("当前系统的 PyTorch MPS 不可用；请选择 CPU。")
    return "mps" if normalized == "auto" and mps_ready else ("cpu" if normalized == "auto" else normalized)


def _read_field(value: object, name: str, default: object = None) -> object:
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _seconds_to_ms(value: object) -> int:
    try:
        return int(round(float(value) * 1000))
    except (TypeError, ValueError):
        return 0


def _alignment_key(value: str) -> str:
    return "".join(
        "'" if char in {"'", "’"} else char.casefold()
        for char in value
        if char.isalnum() or char in {"'", "’"}
    )


def restore_alignment_text(text: str, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Put ASR whitespace/punctuation back onto normalized aligner tokens."""
    restored = [dict(item) for item in items]
    cursor = 0
    for item in restored:
        token = _alignment_key(str(item.get("text") or ""))
        if not token:
            continue
        found: tuple[int, int] | None = None
        for start in range(cursor, len(text)):
            candidate = ""
            for end in range(start, len(text)):
                candidate += _alignment_key(text[end])
                if not token.startswith(candidate):
                    break
                if candidate == token:
                    found = (start, end + 1)
                    break
            if found:
                break
        if found is None:
            return restored
        _start, match_end = found
        while (
            match_end < len(text)
            and not text[match_end].isspace()
            and not text[match_end].isalnum()
            and text[match_end] not in {"'", "’"}
        ):
            match_end += 1
        item["text"] = text[cursor:match_end]
        cursor = match_end
    if restored and cursor < len(text):
        restored[-1]["text"] = f"{restored[-1].get('text', '')}{text[cursor:]}"
    return restored


def is_mps_unsupported_error(error: BaseException) -> bool:
    """Recognize upstream errors that explicitly report an unavailable MPS op."""
    detail = " ".join(str(item) for item in _exception_chain(error)).lower()
    return "mps" in detail and any(marker in detail for marker in (
        "not implemented", "not currently implemented", "unsupported", "does not support",
        "not supported", "could not run", "no operator found",
    ))


def _exception_chain(error: BaseException) -> Iterator[BaseException]:
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _raise_actionable_mps(error: BaseException, device: str) -> None:
    if device == "mps" and is_mps_unsupported_error(error):
        raise LocalAsrError(
            "QwenASR 遇到 PyTorch 尚未实现的 MPS 算子；本次未自动重跑。请将设备改为 CPU 后重试。"
        ) from error
    raise error


class QwenAsrEngine:
    """Lazy Qwen3-ASR transformers adapter using local model directories only."""

    def __init__(
        self,
        model_path: str | Path,
        forced_aligner_path: str | Path,
        *,
        device: str = "auto",
        math_mode: bool = False,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve(strict=False)
        self.forced_aligner_path = Path(forced_aligner_path).expanduser().resolve(strict=False)
        self.requested_device = device
        self.math_mode = math_mode
        self.device = ""
        self._runtime: Any = None

    def _load(self, on_event: ProgressCallback | None = None) -> Any:
        if self._runtime is not None:
            return self._runtime
        for label, path in (("QwenASR 主模型", self.model_path), ("Forced Aligner", self.forced_aligner_path)):
            if not path.is_dir() or not (path / "config.json").is_file():
                raise LocalAsrError(f"{label}目录无效：{path}")
        try:
            from qwen_asr import Qwen3ASRModel  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
        except ImportError as error:
            package = "qwen-asr" if getattr(error, "name", "") == "qwen_asr" else str(getattr(error, "name", "") or "本地依赖")
            raise MissingLocalDependency(f"缺少 {package}；请运行 `uv sync --extra local` 或在 Launcher 安装/修复本地运行环境。") from error
        self.device = resolve_device(self.requested_device)
        dtype = torch.float16 if self.device == "mps" else torch.float32
        if on_event:
            on_event(f"[local] 正在加载 QwenASR（{self.device.upper()}）……")
        try:
            self._runtime = Qwen3ASRModel.from_pretrained(
                str(self.model_path),
                dtype=dtype,
                device_map=self.device,
                max_inference_batch_size=1,
                max_new_tokens=512,
                forced_aligner=str(self.forced_aligner_path),
                forced_aligner_kwargs={"dtype": dtype, "device_map": self.device},
            )
        except Exception as error:
            _raise_actionable_mps(error, self.device)
        if on_event:
            on_event("[local] QwenASR 与 Forced Aligner 已加载。")
        return self._runtime

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        on_event: ProgressCallback | None = None,
    ) -> LocalTranscription:
        runtime = self._load(on_event)
        language_name = _QWEN_LANGUAGE_NAMES.get((language or "").lower(), language or None)
        if on_event:
            on_event(f"[local] 正在离线转写：{audio_path.name}")
        try:
            raw = runtime.transcribe(
                audio=str(audio_path),
                context=MATH_CONTEXT if self.math_mode else "",
                language=language_name,
                return_time_stamps=True,
            )
        except Exception as error:
            _raise_actionable_mps(error, self.device)
        first = raw[0] if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else raw
        text = str(_read_field(first, "text", "") or "")
        language_value = str(_read_field(first, "language", "") or language or "")
        timestamps = _read_field(first, "time_stamps", []) or []
        uses_spaces = language_value.lower() in _SPACE_SEPARATED_LANGUAGES
        items: list[dict[str, Any]] = []
        previous_end = 0
        if isinstance(timestamps, Iterable) and not isinstance(timestamps, (str, bytes, Mapping)):
            for timestamp in timestamps:
                token = str(_read_field(timestamp, "text", "") or "")
                if not token:
                    continue
                if uses_spaces and items and not token.startswith(" "):
                    token = f" {token}"
                start = max(_seconds_to_ms(_read_field(timestamp, "start_time")), previous_end)
                end = max(_seconds_to_ms(_read_field(timestamp, "end_time")), start + 1)
                items.append({"text": token, "start": start, "end": end})
                previous_end = end
        if items:
            items = restore_alignment_text(text, items)
            text = "".join(str(item["text"]) for item in items)
        if self.math_mode:
            text, items = normalize_spoken_math(text, items)
        if on_event:
            on_event(f"[local] 识别语言：{language_value or 'unknown'}")
        return LocalTranscription(text=text, language=language_value, items=items)


def build_local_segments(
    transcription: LocalTranscription,
    *,
    duration_ms: int,
    max_len: int = 21,
    min_len: int = 5,
    gap_split_ms: int = 1000,
) -> list[dict[str, Any]]:
    if transcription.items:
        segments = split_segments_auto(
            transcription.items,
            max_len=max_len,
            min_len=min_len,
            gap_split_ms=gap_split_ms,
        )
    elif transcription.text:
        end = max(duration_ms, 1)
        item = {"start": 0, "end": end, "text": transcription.text}
        segments = [{"start": 0, "end": end, "text": transcription.text, "items": [item]}]
    else:
        return []
    repaired = repair_nonpositive_duration_segments(segments)
    for segment in repaired:
        segment["text"] = "".join(str(item.get("text", "")) for item in segment.get("items", []))
    return repaired


@contextmanager
def prepared_audio(input_path: Path, length_limit_s: float | None = None) -> Iterator[tuple[Path, int]]:
    if not input_path.is_file():
        raise FileNotFoundError(f"媒体文件不存在：{input_path}")
    if length_limit_s is not None and length_limit_s <= 0:
        raise ValueError("length limit must be greater than 0")
    needs_temp = input_path.suffix.lower() in VIDEO_EXTENSIONS or length_limit_s is not None
    if not needs_temp:
        duration_ms = max(int(round(get_duration_sec(str(input_path)) * 1000)), 1)
        yield input_path, duration_ms
        return
    with tempfile.TemporaryDirectory(prefix="maw-local-") as temp_dir:
        audio_path = Path(temp_dir) / "audio.wav"
        extract_audio(str(input_path), str(audio_path), duration_limit=length_limit_s)
        duration_s = get_duration_sec(str(audio_path))
        if length_limit_s is not None:
            duration_s = min(duration_s, length_limit_s)
        yield audio_path, max(int(round(duration_s * 1000)), 1)


def write_local_outputs(
    *,
    input_path: Path,
    output_srt: Path,
    transcription: LocalTranscription,
    segments: list[dict[str, Any]],
    write_json: bool,
    generate_html: bool,
    with_waveform: bool,
) -> LocalOutputPaths:
    output_srt.parent.mkdir(parents=True, exist_ok=True)
    output_srt.write_text(generate_srt(segments), encoding="utf-8", newline="\n")
    if not write_json:
        return LocalOutputPaths(output_srt, None, None)
    json_path = output_srt.with_suffix(".mosp")
    project: dict[str, Any] = {
        "media": str(input_path),
        "language": transcription.language,
        "model": QWEN_MODEL_ID,
        "segments": segments,
    }
    if with_waveform:
        from waveform import embed_waveform

        waveform_result = embed_waveform(project, input_path)
        project = waveform_result.project
        if waveform_result.error:
            print(f"[waveform] 警告：{waveform_result.error}；已跳过内嵌波形")
    json_path.write_text(json.dumps(project, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    html_path: Path | None = None
    if generate_html:
        edit_script = Path(__file__).resolve().parents[1] / "edit.py"
        candidate = json_path.with_name(f"{json_path.stem}.edit.html")
        completed = subprocess.run(
            [sys.executable, str(edit_script), str(json_path), "-m", str(input_path)],
            cwd=str(edit_script.parent), capture_output=True, text=True, check=False,
        )
        if completed.returncode == 0 and candidate.exists():
            html_path = candidate
        else:
            detail = (completed.stderr or completed.stdout or "edit.py failed").strip()
            print(f"[html] 警告：未生成便携编辑器：{detail[:300]}")
    return LocalOutputPaths(output_srt, json_path, html_path)


__all__ = [
    "LocalAsrError", "LocalOutputPaths", "LocalTranscription", "MissingLocalDependency",
    "QwenAsrEngine", "build_local_segments", "is_mps_unsupported_error", "parse_duration",
    "prepared_audio", "resolve_device", "restore_alignment_text", "write_local_outputs",
]
