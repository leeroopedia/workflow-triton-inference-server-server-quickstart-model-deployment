"""
Triton Inference Server launcher.

Provides functions to launch the Triton server via Docker, including
GPU and CPU-only modes. Wraps the `docker run` command with the
appropriate flags for the NGC Triton container image.
"""

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT_IMAGE_TAG = "24.12"
DEFAULT_HTTP_PORT = 8000
DEFAULT_GRPC_PORT = 8001
DEFAULT_METRICS_PORT = 8002


def build_docker_command(
    model_repo_path: str,
    image_tag: str = DEFAULT_IMAGE_TAG,
    http_port: int = DEFAULT_HTTP_PORT,
    grpc_port: int = DEFAULT_GRPC_PORT,
    metrics_port: int = DEFAULT_METRICS_PORT,
    enable_gpu: bool = True,
    model_control_mode: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
    detach: bool = False,
    container_name: Optional[str] = None,
) -> list[str]:
    """Build the docker run command for launching Triton.

    Args:
        model_repo_path: Absolute path to the model repository on the host.
        image_tag: Triton container image tag (e.g., "24.12").
        http_port: Host port for the HTTP endpoint.
        grpc_port: Host port for the gRPC endpoint.
        metrics_port: Host port for the Prometheus metrics endpoint.
        enable_gpu: Whether to enable GPU access in the container.
        model_control_mode: Model control mode ("none", "poll", or "explicit").
        extra_args: Additional arguments to pass to tritonserver.
        detach: Run the container in detached mode.
        container_name: Optional name for the container.

    Returns:
        List of command-line tokens for subprocess.
    """
    repo_abs = str(Path(model_repo_path).resolve())
    image = f"nvcr.io/nvidia/tritonserver:{image_tag}-py3"

    cmd = ["docker", "run", "--rm"]

    if detach:
        cmd.append("-d")

    if container_name:
        cmd.extend(["--name", container_name])

    if enable_gpu:
        cmd.append("--gpus=1")

    cmd.extend([
        f"-p{http_port}:8000",
        f"-p{grpc_port}:8001",
        f"-p{metrics_port}:8002",
        f"-v{repo_abs}:/models",
        image,
        "tritonserver",
        "--model-repository=/models",
    ])

    if model_control_mode:
        cmd.append(f"--model-control-mode={model_control_mode}")

    if extra_args:
        cmd.extend(extra_args)

    return cmd


def launch_triton(
    model_repo_path: str,
    image_tag: str = DEFAULT_IMAGE_TAG,
    http_port: int = DEFAULT_HTTP_PORT,
    grpc_port: int = DEFAULT_GRPC_PORT,
    metrics_port: int = DEFAULT_METRICS_PORT,
    enable_gpu: bool = True,
    model_control_mode: Optional[str] = None,
    extra_args: Optional[list[str]] = None,
    detach: bool = True,
    container_name: str = "triton-quickstart",
) -> subprocess.CompletedProcess:
    """Launch the Triton Inference Server in a Docker container.

    Args:
        model_repo_path: Path to the model repository on the host.
        image_tag: NGC container image tag.
        http_port: Host port for HTTP.
        grpc_port: Host port for gRPC.
        metrics_port: Host port for metrics.
        enable_gpu: Enable GPU passthrough.
        model_control_mode: Model control mode.
        extra_args: Extra tritonserver arguments.
        detach: Run in background (default: True).
        container_name: Docker container name.

    Returns:
        CompletedProcess result from docker run.

    Raises:
        FileNotFoundError: If docker is not installed.
        subprocess.CalledProcessError: If the container fails to start.
    """
    if not shutil.which("docker"):
        raise FileNotFoundError(
            "Docker is not installed or not in PATH. "
            "Install Docker: https://docs.docker.com/get-docker/"
        )

    cmd = build_docker_command(
        model_repo_path=model_repo_path,
        image_tag=image_tag,
        http_port=http_port,
        grpc_port=grpc_port,
        metrics_port=metrics_port,
        enable_gpu=enable_gpu,
        model_control_mode=model_control_mode,
        extra_args=extra_args,
        detach=detach,
        container_name=container_name,
    )

    logger.info("Launching Triton server: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    logger.info("Triton server container started (name=%s)", container_name)
    return result


def stop_triton(container_name: str = "triton-quickstart") -> None:
    """Stop a running Triton server container.

    Args:
        container_name: Name of the Docker container to stop.
    """
    logger.info("Stopping Triton container: %s", container_name)
    subprocess.run(
        ["docker", "stop", container_name],
        capture_output=True,
        text=True,
        check=False,
    )
    logger.info("Triton container stopped")


def get_server_logs(container_name: str = "triton-quickstart") -> str:
    """Retrieve logs from the Triton server container.

    Args:
        container_name: Name of the Docker container.

    Returns:
        Container log output as a string.
    """
    result = subprocess.run(
        ["docker", "logs", container_name],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout + result.stderr
