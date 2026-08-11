from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest import mock

from maw import local_runtime
from maw.local_runtime import (
    LocalRuntimeCancelled,
    LocalRuntimeStatus,
    QWEN_ALIGNER_ID,
    QWEN_ALIGNER_REVISION,
    QWEN_MODEL_ID,
    QWEN_MODEL_REVISION,
    RUNTIME_REQUIREMENTS,
    RUNTIME_VERSION,
)
from maw import local_runtime_worker


def make_model(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}\n", encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"weights")


class LocalRuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.cache_root = self.root / "hf-hub"
        self.env = mock.patch.dict(os.environ, {
            "MAW_APP_DATA_ROOT": str(self.root),
            "MAW_LOCAL_QWEN_CACHE_DIR": str(self.cache_root),
        }, clear=False)
        self.env.start()

    def tearDown(self) -> None:
        self.env.stop()
        self.temp_dir.cleanup()

    def test_runtime_status_distinguishes_missing_broken_and_ready(self) -> None:
        missing = local_runtime.managed_runtime_status()
        self.assertEqual(missing.status, "missing")

        runtime_root = local_runtime.default_runtime_root()
        runtime_root.mkdir(parents=True)
        broken = local_runtime.managed_runtime_status()
        self.assertEqual(broken.status, "broken")

        python = local_runtime.runtime_python_path(runtime_root)
        python.parent.mkdir(parents=True)
        python.write_bytes(b"python")
        (runtime_root / "runtime.json").write_text(json.dumps({
            "status": "ready",
            "runtimeVersion": RUNTIME_VERSION,
            "requirements": list(RUNTIME_REQUIREMENTS),
        }), encoding="utf-8")

        ready = local_runtime.managed_runtime_status()
        self.assertTrue(ready.ready)
        self.assertEqual(ready.python_path, str(python))

    def test_model_scan_accepts_manual_directories_and_reports_partial_cache(self) -> None:
        model = self.root / "manual-model"
        aligner = self.root / "manual-aligner"
        make_model(model)

        partial = local_runtime.inspect_local_models(model, aligner)
        self.assertEqual(partial.status, "partial")

        make_model(aligner)
        ready = local_runtime.inspect_local_models(model, aligner)
        self.assertTrue(ready.ready)
        self.assertEqual(ready.model_path, str(model.resolve()))
        self.assertEqual(ready.aligner_path, str(aligner.resolve()))

    def test_manual_sharded_model_is_invalid_until_every_indexed_shard_exists(self) -> None:
        model = self.root / "sharded-model"
        aligner = self.root / "manual-aligner"
        model.mkdir()
        (model / "config.json").write_text("{}\n", encoding="utf-8")
        (model / "model.safetensors.index.json").write_text(json.dumps({
            "weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors"},
        }), encoding="utf-8")
        (model / "model-00001.safetensors").write_bytes(b"first")
        make_model(aligner)

        self.assertEqual(local_runtime.inspect_local_models(model, aligner).status, "invalid")

        (model / "model-00002.safetensors").write_bytes(b"second")
        self.assertTrue(local_runtime.inspect_local_models(model, aligner).ready)

    def test_default_cache_uses_hugging_face_layout_and_pinned_snapshot_paths(self) -> None:
        with mock.patch.dict(os.environ, {
            "MAW_LOCAL_QWEN_CACHE_DIR": "",
            "HF_HUB_CACHE": "",
            "HUGGINGFACE_HUB_CACHE": "",
            "HF_HOME": "",
            "XDG_CACHE_HOME": str(self.root / "shared-cache"),
        }, clear=False):
            expected_root = (self.root / "shared-cache" / "huggingface" / "hub").resolve()
            self.assertEqual(local_runtime.default_model_root(), expected_root)
            self.assertEqual(
                local_runtime.default_model_path(),
                expected_root / "models--Qwen--Qwen3-ASR-0.6B" / "snapshots" / QWEN_MODEL_REVISION,
            )
            self.assertEqual(
                local_runtime.default_aligner_path(),
                expected_root / "models--Qwen--Qwen3-ForcedAligner-0.6B" / "snapshots" / QWEN_ALIGNER_REVISION,
            )

    def test_configured_private_cache_is_used_for_models_and_offline_environment(self) -> None:
        private_cache = self.root / "private-cache"
        make_model(local_runtime.default_model_path(private_cache))
        make_model(local_runtime.default_aligner_path(private_cache))

        status = local_runtime.inspect_local_models(cache_dir=private_cache)
        environment = local_runtime.model_environment(private_cache, offline=True)

        self.assertTrue(status.ready)
        self.assertEqual(environment["HF_HUB_CACHE"], str(private_cache.resolve()))
        self.assertEqual(environment["HF_HUB_OFFLINE"], "1")

    def test_worker_downloads_exact_revisions_into_one_shared_cache(self) -> None:
        calls: list[dict[str, object]] = []

        def snapshot_download(**kwargs: object) -> str:
            calls.append(kwargs)
            cache_dir = Path(str(kwargs["cache_dir"]))
            repo_folder = "models--" + "--".join(str(kwargs["repo_id"]).split("/"))
            target = cache_dir / repo_folder / "snapshots" / str(kwargs["revision"])
            make_model(target)
            return str(target)

        module = type("Hub", (), {"snapshot_download": staticmethod(snapshot_download)})
        cache_dir = self.root / "worker-cache"
        argv = [
            "download",
            "--model-id", QWEN_MODEL_ID,
            "--model-revision", QWEN_MODEL_REVISION,
            "--aligner-id", QWEN_ALIGNER_ID,
            "--aligner-revision", QWEN_ALIGNER_REVISION,
            "--cache-dir", str(cache_dir),
        ]
        with mock.patch.dict("sys.modules", {"huggingface_hub": module}):
            self.assertEqual(local_runtime_worker.main(argv), 0)

        self.assertEqual(
            [(call["repo_id"], call["revision"], call["cache_dir"], call["force_download"]) for call in calls],
            [
                (QWEN_MODEL_ID, QWEN_MODEL_REVISION, cache_dir, False),
                (QWEN_ALIGNER_ID, QWEN_ALIGNER_REVISION, cache_dir, False),
            ],
        )

    def test_download_command_passes_both_pinned_revisions(self) -> None:
        runtime = LocalRuntimeStatus("ready", True, str(self.root), "/runtime/python", str(self.root), "ready")
        worker = self.root / "worker.py"
        worker.write_text("# worker\n", encoding="utf-8")
        captured: list[str] = []

        def run_process(command: list[str], **_kwargs: object) -> int:
            captured.extend(command)
            make_model(local_runtime.default_model_path())
            make_model(local_runtime.default_aligner_path())
            return 0

        with mock.patch.object(local_runtime, "active_runtime_status", return_value=runtime), mock.patch.object(
            local_runtime, "_runtime_bundle_path", return_value=worker
        ), mock.patch.object(local_runtime, "_run_process", side_effect=run_process):
            status = local_runtime.download_local_models()

        self.assertTrue(status.ready)
        self.assertIn(QWEN_MODEL_REVISION, captured)
        self.assertIn(QWEN_ALIGNER_REVISION, captured)
        self.assertEqual(captured[captured.index("--cache-dir") + 1], str(self.cache_root.resolve()))

    def test_repair_uses_clear_without_corrupting_uv_prompt_arguments(self) -> None:
        uv = self.root / "uv"
        uv.write_bytes(b"uv")
        commands: list[list[str]] = []

        def run_process(command: list[str], **_kwargs: object) -> int:
            commands.append(command)
            if command[1] == "venv":
                python = local_runtime.runtime_python_path()
                python.parent.mkdir(parents=True, exist_ok=True)
                python.write_bytes(b"python")
            return 0

        with mock.patch.object(local_runtime, "_find_uv", return_value=uv), mock.patch.object(
            local_runtime, "_run_process", side_effect=run_process
        ):
            status = local_runtime.install_local_runtime(repair=True)

        self.assertTrue(status.ready)
        venv = commands[0]
        self.assertIn("--clear", venv)
        self.assertEqual(venv[venv.index("--prompt") + 1], "MAW-local")

    def test_cancelled_process_is_reported_without_cloud_fallback(self) -> None:
        cancel = Event()
        cancel.set()
        process = mock.Mock()
        process.poll.return_value = None
        process.stdout = []
        process.wait.return_value = 0

        with mock.patch.object(local_runtime.subprocess, "Popen", return_value=process):
            with self.assertRaises(LocalRuntimeCancelled):
                local_runtime._run_process(["worker"], env={}, cancel=cancel, on_line=lambda _line: None)
        process.terminate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
