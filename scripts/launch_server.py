#!/usr/bin/env python3
"""
Step 3: Launch Triton Inference Server.

Starts a Triton server Docker container with the model repository mounted.
Supports both GPU and CPU-only deployments.

Usage:
    python scripts/launch_server.py
    python scripts/launch_server.py --repo-path ./models --image-tag 24.12
    python scripts/launch_server.py --cpu-only
    python scripts/launch_server.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.server.launcher import build_docker_command, launch_triton, stop_triton

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--repo-path",
        type=str,
        default="./models",
        help="Path to the model repository (default: ./models)",
    )
    parser.add_argument(
        "--image-tag",
        type=str,
        default="24.12",
        help="Triton container image tag (default: 24.12)",
    )
    parser.add_argument(
        "--http-port",
        type=int,
        default=8000,
        help="HTTP endpoint port (default: 8000)",
    )
    parser.add_argument(
        "--grpc-port",
        type=int,
        default=8001,
        help="gRPC endpoint port (default: 8001)",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        default=8002,
        help="Metrics endpoint port (default: 8002)",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run without GPU support (CPU-only mode)",
    )
    parser.add_argument(
        "--container-name",
        type=str,
        default="triton-quickstart",
        help="Docker container name (default: triton-quickstart)",
    )
    parser.add_argument(
        "--model-control-mode",
        type=str,
        default=None,
        choices=["none", "poll", "explicit"],
        help="Model control mode (default: none — load all at startup)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the docker command without executing it",
    )
    parser.add_argument(
        "--stop",
        action="store_true",
        help="Stop a running Triton container instead of starting one",
    )
    args = parser.parse_args()

    if args.stop:
        stop_triton(container_name=args.container_name)
        return

    repo_path = str(Path(args.repo_path).resolve())

    if args.dry_run:
        cmd = build_docker_command(
            model_repo_path=repo_path,
            image_tag=args.image_tag,
            http_port=args.http_port,
            grpc_port=args.grpc_port,
            metrics_port=args.metrics_port,
            enable_gpu=not args.cpu_only,
            model_control_mode=args.model_control_mode,
            detach=True,
            container_name=args.container_name,
        )
        print(" \\\n  ".join(cmd))
        return

    logger.info("=== Launching Triton Inference Server ===")
    logger.info("Model repository: %s", repo_path)
    logger.info("Image tag: %s", args.image_tag)
    logger.info("GPU enabled: %s", not args.cpu_only)

    launch_triton(
        model_repo_path=repo_path,
        image_tag=args.image_tag,
        http_port=args.http_port,
        grpc_port=args.grpc_port,
        metrics_port=args.metrics_port,
        enable_gpu=not args.cpu_only,
        model_control_mode=args.model_control_mode,
        container_name=args.container_name,
    )

    logger.info("=== Triton server is starting ===")
    logger.info("HTTP endpoint: http://localhost:%d", args.http_port)
    logger.info("gRPC endpoint: localhost:%d", args.grpc_port)
    logger.info("Metrics endpoint: http://localhost:%d", args.metrics_port)
    logger.info("Container name: %s", args.container_name)
    logger.info(
        "Stop with: python scripts/launch_server.py --stop --container-name %s",
        args.container_name,
    )


if __name__ == "__main__":
    main()
