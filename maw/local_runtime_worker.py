"""Hugging Face download helper run by MAW's isolated local Python."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MAW local QwenASR model helper")
    subparsers = parser.add_subparsers(dest="command", required=True)
    download = subparsers.add_parser("download")
    download.add_argument("--model-id", required=True)
    download.add_argument("--model-revision", required=True)
    download.add_argument("--aligner-id", required=True)
    download.add_argument("--aligner-revision", required=True)
    download.add_argument("--cache-dir", required=True)
    return parser


def _download(repo_id: str, revision: str, cache_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {repo_id}@{revision}", flush=True)
    target = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        force_download=False,
    )
    print(f"[ready] {target}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cache_dir = Path(args.cache_dir).expanduser()
    _download(args.model_id, args.model_revision, cache_dir)
    _download(args.aligner_id, args.aligner_revision, cache_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
