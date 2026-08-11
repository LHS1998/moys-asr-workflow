"""User-scoped runtime and Hugging Face model management for local QwenASR."""

from __future__ import annotations

import importlib.util
from importlib import metadata
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from typing import Final, TextIO

from maw.gui_platform import asset_path, creationflags, startupinfo


RUNTIME_VERSION: Final = "1"
PYTHON_VERSION: Final = "3.12"
QWEN_MODEL_ID: Final = "Qwen/Qwen3-ASR-0.6B"
QWEN_MODEL_REVISION: Final = "5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
QWEN_ALIGNER_ID: Final = "Qwen/Qwen3-ForcedAligner-0.6B"
QWEN_ALIGNER_REVISION: Final = "c7cbfc2048c462b0d63a45797104fc9db3ad62b7"
RUNTIME_REQUIREMENTS: Final[tuple[str, ...]] = (
    "qwen-asr==0.0.6",
    "torch==2.13.0",
    "huggingface-hub==0.36.0",
)

RuntimeEvent = Callable[[str, int, str], None]


class LocalRuntimeError(RuntimeError):
    """Raised when local runtime or model preparation fails."""


class LocalRuntimeCancelled(LocalRuntimeError):
    """Raised after cancellation of a managed local task."""


@dataclass(frozen=True, slots=True)
class LocalRuntimeStatus:
    status: str
    ready: bool
    path: str
    python_path: str
    model_root: str
    detail: str
    source: str = "managed"

    def to_payload(self) -> dict[str, object]:
        return {
            "status": self.status,
            "ready": self.ready,
            "path": self.path,
            "pythonPath": self.python_path,
            "modelRoot": self.model_root,
            "detail": self.detail,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class LocalModelStatus:
    status: str
    ready: bool
    model_path: str
    aligner_path: str
    detail: str

    def to_payload(self) -> dict[str, object]:
        return {
            "status": self.status,
            "ready": self.ready,
            "modelPath": self.model_path,
            "alignerPath": self.aligner_path,
            "detail": self.detail,
        }


def default_app_data_root() -> Path:
    override = os.environ.get("MAW_APP_DATA_ROOT", "").strip()
    if override:
        return Path(override).expanduser().resolve(strict=False)
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Moy" / "MAW"
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "MAW"
    return Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "MAW"


def default_runtime_root() -> Path:
    return default_app_data_root() / "local-runtime"


def default_model_root(cache_dir: str | Path = "") -> Path:
    configured = str(cache_dir or os.environ.get("MAW_LOCAL_QWEN_CACHE_DIR", "")).strip()
    if configured:
        return _expanded_path(configured)

    default_cache = Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache"))
    hf_home = os.environ.get("HF_HOME") or str(default_cache / "huggingface")
    legacy_hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE") or str(Path(hf_home) / "hub")
    return _expanded_path(os.environ.get("HF_HUB_CACHE") or legacy_hub_cache)


def default_model_path(cache_dir: str | Path = "") -> Path:
    return _snapshot_path(default_model_root(cache_dir), QWEN_MODEL_ID, QWEN_MODEL_REVISION)


def default_aligner_path(cache_dir: str | Path = "") -> Path:
    return _snapshot_path(default_model_root(cache_dir), QWEN_ALIGNER_ID, QWEN_ALIGNER_REVISION)


def runtime_python_path(root: Path | None = None) -> Path:
    target = root or default_runtime_root()
    relative = Path("Scripts") / "python.exe" if os.name == "nt" else Path("bin") / "python"
    return target / relative


def active_runtime_status(cache_dir: str | Path = "") -> LocalRuntimeStatus:
    if not getattr(sys, "frozen", False) and _current_runtime_ready():
        return LocalRuntimeStatus(
            "ready", True, str(Path(sys.executable).resolve().parent), str(Path(sys.executable).resolve()),
            str(default_model_root(cache_dir)), "当前源码环境已安装本地 QwenASR 依赖。", "current",
        )
    return managed_runtime_status(cache_dir)


def managed_runtime_status(cache_dir: str | Path = "") -> LocalRuntimeStatus:
    root = default_runtime_root()
    python = runtime_python_path(root)
    model_root = default_model_root(cache_dir)
    if not root.exists():
        return LocalRuntimeStatus("missing", False, str(root), "", str(model_root), "本地 QwenASR 运行环境尚未安装。")
    if not python.is_file():
        return LocalRuntimeStatus("broken", False, str(root), str(python), str(model_root), "本地运行环境不完整，请修复。")
    manifest = _read_manifest(root / "runtime.json")
    if (
        manifest.get("status") != "ready"
        or manifest.get("runtimeVersion") != RUNTIME_VERSION
        or manifest.get("requirements") != list(RUNTIME_REQUIREMENTS)
    ):
        return LocalRuntimeStatus("broken", False, str(root), str(python), str(model_root), "本地运行环境版本不匹配，请修复。")
    return LocalRuntimeStatus("ready", True, str(root), str(python), str(model_root), "本地 QwenASR 运行环境已就绪。")


def inspect_local_models(
    model_path: str | Path = "",
    aligner_path: str | Path = "",
    *,
    cache_dir: str | Path = "",
) -> LocalModelStatus:
    model = _configured_path(model_path, default_model_path(cache_dir))
    aligner = _configured_path(aligner_path, default_aligner_path(cache_dir))
    model_ok = _is_model_directory(model)
    aligner_ok = _is_model_directory(aligner)
    if model_ok and aligner_ok:
        return LocalModelStatus("ready", True, str(model), str(aligner), "QwenASR 主模型与 Forced Aligner 已就绪。")
    if model.exists() and not model_ok:
        return LocalModelStatus("invalid", False, str(model), str(aligner), "主模型目录不完整或不是 Hugging Face 模型目录。")
    if aligner.exists() and not aligner_ok:
        return LocalModelStatus("invalid", False, str(model), str(aligner), "Forced Aligner 目录不完整或不是 Hugging Face 模型目录。")
    if model_ok or aligner_ok:
        missing = "Forced Aligner" if model_ok else "QwenASR 主模型"
        return LocalModelStatus("partial", False, str(model), str(aligner), f"仅检测到部分模型；缺少 {missing}。")
    return LocalModelStatus("missing", False, str(model), str(aligner), "尚未检测到本地 QwenASR 模型。")


def install_local_runtime(
    *,
    on_event: RuntimeEvent | None = None,
    cancel_event: Event | None = None,
    repair: bool = False,
) -> LocalRuntimeStatus:
    emit = on_event or (lambda _message, _percent, _stage: None)
    cancel = cancel_event or Event()
    uv = _find_uv()
    if uv is None:
        raise LocalRuntimeError("未找到 uv；请使用包含 bootstrap/uv 的 macOS arm64 包，或在源码环境安装 uv。")
    current = managed_runtime_status()
    if current.ready and not repair:
        emit("本地运行环境已经就绪。", 100, "ready")
        return current

    root = default_runtime_root()
    root.parent.mkdir(parents=True, exist_ok=True)
    emit("正在创建隔离的 Python 3.12 运行环境……", 5, "bootstrap")
    command = [str(uv), "venv", "--python", PYTHON_VERSION]
    if repair or (root.exists() and not runtime_python_path(root).exists()):
        command.append("--clear")
    else:
        command.append("--allow-existing")
    command.extend(["--prompt", "MAW-local", str(root)])
    _run_process(command, env=_runtime_environment(), cancel=cancel, on_line=lambda line: emit(line, 15, "bootstrap"))
    python = runtime_python_path(root)
    if not python.is_file():
        raise LocalRuntimeError(f"运行环境创建失败：未找到 {python}")

    emit("正在安装 QwenASR、PyTorch 与 Hugging Face 依赖……", 25, "dependencies")
    _run_process(
        [str(uv), "pip", "install", "--python", str(python), "--upgrade", *RUNTIME_REQUIREMENTS],
        env=_runtime_environment(),
        cancel=cancel,
        on_line=lambda line: emit(line, 70, "dependencies"),
    )
    emit("正在验证本地 QwenASR 运行环境……", 90, "verify")
    _run_process(
        [str(python), "-c", "from qwen_asr import Qwen3ASRModel; import torch, huggingface_hub; print('MAW_LOCAL_QWEN_READY')"],
        env=_runtime_environment(),
        cancel=cancel,
        on_line=lambda line: emit(line, 95, "verify"),
    )
    _write_manifest(root / "runtime.json", {
        "status": "ready",
        "runtimeVersion": RUNTIME_VERSION,
        "pythonVersion": PYTHON_VERSION,
        "requirements": list(RUNTIME_REQUIREMENTS),
        "installedAt": int(time.time()),
    })
    emit("本地 QwenASR 运行环境安装完成。", 100, "ready")
    return managed_runtime_status()


def download_local_models(
    *,
    cache_dir: str | Path = "",
    on_event: Callable[[str], None] | None = None,
    cancel_event: Event | None = None,
) -> LocalModelStatus:
    runtime = active_runtime_status(cache_dir)
    if not runtime.ready or not runtime.python_path:
        raise LocalRuntimeError("本地 QwenASR 运行环境尚未安装。")
    worker = _runtime_bundle_path("maw/local_runtime_worker.py")
    if not worker.is_file():
        raise LocalRuntimeError(f"缺少本地模型下载助手：{worker}")
    model_root = default_model_root(cache_dir)
    model_root.mkdir(parents=True, exist_ok=True)
    _run_process(
        [
            runtime.python_path,
            str(worker),
            "download",
            "--model-id", QWEN_MODEL_ID,
            "--model-revision", QWEN_MODEL_REVISION,
            "--aligner-id", QWEN_ALIGNER_ID,
            "--aligner-revision", QWEN_ALIGNER_REVISION,
            "--cache-dir", str(model_root),
        ],
        env=_runtime_environment(cache_dir),
        cancel=cancel_event or Event(),
        on_line=on_event or (lambda _line: None),
    )
    status = inspect_local_models(cache_dir=cache_dir)
    if not status.ready:
        raise LocalRuntimeError(status.detail)
    return status


def model_environment(cache_dir: str | Path = "", *, offline: bool = False) -> dict[str, str]:
    values = {"HF_HUB_CACHE": str(default_model_root(cache_dir))}
    if offline:
        values.update({
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        })
    return values


def _runtime_environment(cache_dir: str | Path = "") -> dict[str, str]:
    env = dict(os.environ)
    env.update(model_environment(cache_dir))
    env.update({"PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    return env


def _configured_path(value: str | Path, default: Path) -> Path:
    text = str(value or "").strip()
    return Path(text).expanduser().resolve(strict=False) if text else default.resolve(strict=False)


def _expanded_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser().resolve(strict=False)


def _snapshot_path(cache_root: Path, repo_id: str, revision: str) -> Path:
    repo_folder = "models--" + "--".join(repo_id.split("/"))
    return cache_root / repo_folder / "snapshots" / revision


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _current_runtime_ready() -> bool:
    if not all(_module_available(name) for name in ("qwen_asr", "torch", "huggingface_hub")):
        return False
    expected = {"qwen-asr": "0.0.6", "torch": "2.13.0", "huggingface-hub": "0.36.0"}
    try:
        return all(metadata.version(name) == version for name, version in expected.items())
    except metadata.PackageNotFoundError:
        return False


def _is_model_directory(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    index_path = path / "model.safetensors.index.json"
    if not index_path.is_file():
        return any(candidate.is_file() for candidate in path.glob("*.safetensors"))
    index = _read_manifest(index_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, Mapping):
        return False
    if not weight_map or not all(isinstance(value, str) and value for value in weight_map.values()):
        return False
    shard_names = set(weight_map.values())
    return bool(shard_names) and all(_model_file_exists(path, name) for name in shard_names)


def _model_file_exists(root: Path, relative_name: str) -> bool:
    relative = Path(relative_name)
    if relative.is_absolute() or ".." in relative.parts:
        return False
    return (root / relative).is_file()


def _find_uv() -> Path | None:
    name = "uv.exe" if os.name == "nt" else "uv"
    candidates = [asset_path(f"bootstrap/{name}"), Path(sys.executable).resolve().parent / "bootstrap" / name]
    found = shutil.which("uv")
    if found:
        candidates.append(Path(found))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _runtime_bundle_path(relative: str) -> Path:
    return asset_path(f"local-runtime/{relative}") if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1] / relative


def _run_process(
    command: list[str],
    *,
    env: Mapping[str, str],
    cancel: Event,
    on_line: Callable[[str], None],
) -> int:
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(env),
        startupinfo=startupinfo(),
        creationflags=creationflags(),
    )
    lines: queue.Queue[str | None] = queue.Queue()
    reader = threading.Thread(target=_read_lines, args=(process.stdout, lines), daemon=True)
    reader.start()
    tail: list[str] = []
    while process.poll() is None or reader.is_alive() or not lines.empty():
        if cancel.is_set():
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
            raise LocalRuntimeCancelled("本地 QwenASR 任务已取消。")
        try:
            line = lines.get(timeout=0.1)
        except queue.Empty:
            continue
        if line is not None:
            text = line.rstrip()
            if text:
                tail.append(text)
                tail = tail[-8:]
                on_line(text)
    return_code = process.wait()
    if return_code != 0:
        detail = " | ".join(tail[-3:])
        raise LocalRuntimeError(f"本地任务失败（退出码 {return_code}）{f'：{detail}' if detail else ''}")
    return return_code


def _read_lines(stdout: TextIO | None, output: queue.Queue[str | None]) -> None:
    if stdout is not None:
        for line in stdout:
            output.put(line)
    output.put(None)


def _read_manifest(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_manifest(path: Path, values: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(values), ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


__all__ = [
    "LocalModelStatus", "LocalRuntimeCancelled", "LocalRuntimeError", "LocalRuntimeStatus",
    "QWEN_ALIGNER_ID", "QWEN_ALIGNER_REVISION", "QWEN_MODEL_ID", "QWEN_MODEL_REVISION",
    "active_runtime_status", "default_aligner_path", "default_app_data_root", "default_model_path",
    "default_model_root", "default_runtime_root", "download_local_models", "inspect_local_models",
    "install_local_runtime", "managed_runtime_status", "model_environment", "runtime_python_path",
]
