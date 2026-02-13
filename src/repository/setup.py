"""
Model repository setup and management for Triton Inference Server.

Creates and populates the model repository directory structure required by
Triton, following the layout convention:

    <model-repository>/
        <model-name>/
            config.pbtxt
            <version>/
                <model-file>
"""

import logging
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def create_model_repository(repo_path: str) -> Path:
    """Create the top-level model repository directory.

    Args:
        repo_path: Path where the model repository should be created.

    Returns:
        Path object for the created repository directory.
    """
    repo = Path(repo_path)
    repo.mkdir(parents=True, exist_ok=True)
    logger.info("Model repository directory ready at: %s", repo)
    return repo


def create_model_directory(
    repo_path: str,
    model_name: str,
    version: int = 1,
) -> Path:
    """Create a model subdirectory with the required version folder.

    The Triton model repository layout requires:
        <repo_path>/<model_name>/<version>/

    Args:
        repo_path: Root path of the model repository.
        model_name: Name of the model (becomes the directory name).
        version: Numeric version for the model (default: 1).

    Returns:
        Path to the version directory where model files should be placed.
    """
    version_dir = Path(repo_path) / model_name / str(version)
    version_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Created model directory: %s", version_dir)
    return version_dir


def download_model(url: str, dest_path: str, filename: str = "model.onnx") -> Path:
    """Download a model file from a URL into the model repository.

    Args:
        url: URL to download the model file from.
        dest_path: Directory where the model file should be saved.
        filename: Name to save the file as (default: model.onnx).

    Returns:
        Path to the downloaded model file.

    Raises:
        urllib.error.URLError: If the download fails.
    """
    dest = Path(dest_path) / filename
    if dest.exists():
        logger.info("Model file already exists at %s, skipping download", dest)
        return dest

    logger.info("Downloading model from %s ...", url)
    urllib.request.urlretrieve(url, str(dest))
    logger.info("Model saved to %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
    return dest


def write_config_pbtxt(
    model_dir: str,
    model_name: str,
    platform: Optional[str] = None,
    backend: Optional[str] = None,
    max_batch_size: int = 0,
    inputs: Optional[list[dict]] = None,
    outputs: Optional[list[dict]] = None,
) -> Path:
    """Generate a config.pbtxt file for a Triton model.

    Args:
        model_dir: Path to the model's root directory (e.g., models/densenet_onnx).
        model_name: Name of the model.
        platform: Platform string (e.g., "onnxruntime_onnx", "tensorrt_plan").
        backend: Backend string (e.g., "onnxruntime", "python").
            Provide either platform or backend, not both.
        max_batch_size: Maximum batch size (0 = batching disabled).
        inputs: List of input tensor specs, each a dict with keys:
            name (str), data_type (str), dims (list[int]).
        outputs: List of output tensor specs, same format as inputs.

    Returns:
        Path to the written config.pbtxt file.
    """
    lines = []
    lines.append(f'name: "{model_name}"')

    if platform:
        lines.append(f'platform: "{platform}"')
    elif backend:
        lines.append(f'backend: "{backend}"')

    lines.append(f"max_batch_size: {max_batch_size}")

    if inputs:
        for inp in inputs:
            dims_str = ", ".join(str(d) for d in inp["dims"])
            lines.append("input [")
            lines.append("  {")
            lines.append(f'    name: "{inp["name"]}"')
            lines.append(f'    data_type: {inp["data_type"]}')
            lines.append(f"    dims: [ {dims_str} ]")
            lines.append("  }")
            lines.append("]")

    if outputs:
        for out in outputs:
            dims_str = ", ".join(str(d) for d in out["dims"])
            lines.append("output [")
            lines.append("  {")
            lines.append(f'    name: "{out["name"]}"')
            lines.append(f'    data_type: {out["data_type"]}')
            lines.append(f"    dims: [ {dims_str} ]")
            if "label_filename" in out:
                lines.append(f'    label_filename: "{out["label_filename"]}"')
            lines.append("  }")
            lines.append("]")

    config_path = Path(model_dir) / "config.pbtxt"
    config_path.write_text("\n".join(lines) + "\n")
    logger.info("Wrote config.pbtxt to %s", config_path)
    return config_path


def setup_densenet_onnx(repo_path: str) -> Path:
    """Set up the DenseNet-121 ONNX model in the repository.

    Downloads the pre-trained DenseNet-121 model from the ONNX Model Zoo and
    creates the required directory structure and configuration. This model is
    used in the official Triton quickstart guide.

    Args:
        repo_path: Root path of the model repository.

    Returns:
        Path to the model directory.
    """
    model_name = "densenet_onnx"
    model_url = (
        "https://github.com/onnx/models/raw/main/validated/vision/"
        "classification/densenet-121/model/densenet-7.onnx"
    )

    version_dir = create_model_directory(repo_path, model_name, version=1)
    download_model(model_url, str(version_dir), filename="model.onnx")

    model_dir = Path(repo_path) / model_name
    write_config_pbtxt(
        model_dir=str(model_dir),
        model_name=model_name,
        platform="onnxruntime_onnx",
        max_batch_size=0,
        inputs=[
            {
                "name": "data_0",
                "data_type": "TYPE_FP32",
                "dims": [3, 224, 224],
            }
        ],
        outputs=[
            {
                "name": "fc6_1",
                "data_type": "TYPE_FP32",
                "dims": [1000],
                "label_filename": "densenet_labels.txt",
            }
        ],
    )

    logger.info("DenseNet ONNX model setup complete in %s", model_dir)
    return model_dir
