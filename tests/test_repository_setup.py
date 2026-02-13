"""Tests for model repository setup utilities."""

import tempfile
from pathlib import Path

import pytest

from src.repository.setup import (
    create_model_directory,
    create_model_repository,
    write_config_pbtxt,
)


class TestCreateModelRepository:
    def test_creates_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = Path(tmpdir) / "test_repo"
            result = create_model_repository(str(repo_path))
            assert result.exists()
            assert result.is_dir()

    def test_idempotent(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_path = Path(tmpdir) / "test_repo"
            create_model_repository(str(repo_path))
            create_model_repository(str(repo_path))  # should not raise
            assert repo_path.exists()


class TestCreateModelDirectory:
    def test_creates_version_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            version_dir = create_model_directory(tmpdir, "my_model", version=1)
            assert version_dir.exists()
            assert version_dir.name == "1"
            assert version_dir.parent.name == "my_model"

    def test_custom_version(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            version_dir = create_model_directory(tmpdir, "my_model", version=3)
            assert version_dir.name == "3"


class TestWriteConfigPbtxt:
    def test_writes_config(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = write_config_pbtxt(
                model_dir=tmpdir,
                model_name="test_model",
                platform="onnxruntime_onnx",
                max_batch_size=8,
                inputs=[
                    {"name": "input0", "data_type": "TYPE_FP32", "dims": [3, 224, 224]}
                ],
                outputs=[
                    {"name": "output0", "data_type": "TYPE_FP32", "dims": [1000]}
                ],
            )
            assert config_path.exists()
            content = config_path.read_text()
            assert 'name: "test_model"' in content
            assert 'platform: "onnxruntime_onnx"' in content
            assert "max_batch_size: 8" in content
            assert 'name: "input0"' in content
            assert 'name: "output0"' in content

    def test_backend_instead_of_platform(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = write_config_pbtxt(
                model_dir=tmpdir,
                model_name="test_model",
                backend="python",
            )
            content = config_path.read_text()
            assert 'backend: "python"' in content
            assert "platform" not in content
