"""Offline local Qwen3-ASR -> SRT + MAW project CLI."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from maw.gui_config import DEFAULT_ENV_PATH
from maw.local_asr import QwenAsrEngine, build_local_segments, parse_duration, prepared_audio, write_local_outputs
from maw.local_runtime import default_aligner_path, default_model_path, model_environment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="使用已下载的本地 QwenASR 离线生成 MAW 字幕工程")
    parser.add_argument("input", help="输入视频或音频文件路径")
    parser.add_argument("--model-path", help="Qwen3-ASR 模型目录")
    parser.add_argument("--forced-aligner-path", help="Qwen3 Forced Aligner 模型目录")
    parser.add_argument(
        "--device", choices=("auto", "mps", "cpu"),
        help="推理设备（默认读取 MAW_LOCAL_QWEN_DEVICE，否则 auto 优先 MPS）",
    )
    parser.add_argument("--math-mode", action="store_true", help="保守格式化明确口述的数学公式（默认关闭）")
    parser.add_argument("--language", help="语言提示，例如 zh 或 en；不填自动识别")
    parser.add_argument("-ll", "--length-limit", type=parse_duration, help="只处理前 N 秒，例如 2m")
    parser.add_argument("-o", "--output", help="输出 SRT 路径（默认与输入同目录）")
    parser.add_argument("--max-len", type=int, default=21, help="中文单条字幕最大字符数")
    parser.add_argument("--min-len", type=int, default=5, help="中文短句合并阈值")
    parser.add_argument("--gap-split", type=int, default=1000, help="静音超过多少毫秒时切句")
    parser.add_argument("--json", action="store_true", help="同时生成 .mosp 工程")
    parser.add_argument("--with-waveform", action="store_true", help="把波形缓存嵌入 .mosp")
    parser.add_argument("--no-html", action="store_true", help="不生成便携 HTML 编辑器")
    return parser


def default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}.qwen-asr-local.srt")


def _configured_value(key: str, fallback: Path | str) -> str:
    environment_value = os.environ.get(key)
    if environment_value:
        return environment_value.strip()
    try:
        lines = DEFAULT_ENV_PATH.read_text(encoding="utf-8").splitlines()
    except (FileNotFoundError, OSError, UnicodeError):
        lines = []
    for raw_line in lines:
        name, separator, value = raw_line.partition("=")
        if separator and name.strip() == key:
            return value.strip() or str(fallback).strip()
    return str(fallback).strip()


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        print(f"错误：输入文件不存在：{input_path}")
        return 2
    if args.length_limit is not None and args.length_limit <= 0:
        print("错误：--length-limit 必须大于 0")
        return 2
    if args.max_len <= 0 or args.min_len <= 0 or args.gap_split < 0:
        print("错误：字幕长度参数必须为正数，--gap-split 不得小于 0")
        return 2
    if args.with_waveform and not args.json:
        print("错误：--with-waveform 需要同时指定 --json")
        return 2

    cache_dir = _configured_value("MAW_LOCAL_QWEN_CACHE_DIR", "")
    model_path = args.model_path or _configured_value("MAW_LOCAL_QWEN_MODEL_PATH", default_model_path(cache_dir))
    aligner_path = args.forced_aligner_path or _configured_value(
        "MAW_LOCAL_QWEN_ALIGNER_PATH", default_aligner_path(cache_dir)
    )
    device = args.device or _configured_value("MAW_LOCAL_QWEN_DEVICE", "auto").lower()
    if device not in {"auto", "mps", "cpu"}:
        print(f"错误：MAW_LOCAL_QWEN_DEVICE 必须是 auto、mps 或 cpu，当前为 {device!r}")
        return 2
    output_srt = Path(args.output).expanduser().resolve() if args.output else default_output_path(input_path)

    os.environ.update(model_environment(cache_dir, offline=True))
    os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
    engine = QwenAsrEngine(
        model_path=model_path,
        forced_aligner_path=aligner_path,
        device=device,
        math_mode=args.math_mode,
    )
    try:
        with prepared_audio(input_path, args.length_limit) as (audio_path, duration_ms):
            result = engine.transcribe(audio_path, language=args.language, on_event=print)
        segments = build_local_segments(
            result,
            duration_ms=duration_ms,
            max_len=args.max_len,
            min_len=args.min_len,
            gap_split_ms=args.gap_split,
        )
        if not segments:
            print("错误：本地模型没有返回可用的转写文本")
            return 1
        outputs = write_local_outputs(
            input_path=input_path,
            output_srt=output_srt,
            transcription=result,
            segments=segments,
            write_json=args.json,
            generate_html=args.json and not args.no_html,
            with_waveform=args.with_waveform,
        )
    except Exception as error:  # CLI boundary prints an actionable failure.
        print(f"错误：{error}")
        return 1

    print(f"SRT 已保存：{outputs.srt}")
    if outputs.json:
        print(f"工程已保存：{outputs.json}")
    if outputs.html:
        print(f"HTML 已保存：{outputs.html}")
    print(f"字幕段数：{len(segments)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
