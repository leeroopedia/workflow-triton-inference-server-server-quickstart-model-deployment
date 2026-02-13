#!/usr/bin/env python3
"""
Run the complete Triton quickstart workflow end-to-end.

Executes all five steps in sequence:
  1. Set up model repository
  2. (Configuration is handled during setup)
  3. Launch Triton server
  4. Verify server health
  5. Send inference request

Usage:
    python scripts/run_workflow.py
    python scripts/run_workflow.py --cpu-only --image path/to/image.jpg
    python scripts/run_workflow.py --dry-run
    python scripts/run_workflow.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.repository.setup import create_model_repository, setup_densenet_onnx
from src.server.launcher import launch_triton, stop_triton, build_docker_command
from src.health.checker import wait_for_server_ready, check_model_ready
from src.client.inference import infer_http, preprocess_image, postprocess_classification

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

CONTAINER_NAME = "triton-quickstart"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--repo-path",
        type=str,
        default="./models",
        help="Model repository path (default: ./models)",
    )
    parser.add_argument(
        "--image-tag",
        type=str,
        default="24.12",
        help="Triton container image tag (default: 24.12)",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run without GPU support",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Image file for inference (uses random data if omitted)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the Docker command without running it",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip model download (use existing files)",
    )
    args = parser.parse_args()

    repo_path = str(Path(args.repo_path).resolve())

    # ── Step 1 & 2: Set up model repository ──
    logger.info("=" * 60)
    logger.info("STEP 1 & 2: Setting up model repository")
    logger.info("=" * 60)

    create_model_repository(repo_path)
    if not args.skip_download:
        setup_densenet_onnx(repo_path)
    else:
        logger.info("Skipping model download")

    # ── Step 3: Launch Triton server ──
    logger.info("=" * 60)
    logger.info("STEP 3: Launching Triton Inference Server")
    logger.info("=" * 60)

    if args.dry_run:
        cmd = build_docker_command(
            model_repo_path=repo_path,
            image_tag=args.image_tag,
            enable_gpu=not args.cpu_only,
            detach=True,
            container_name=CONTAINER_NAME,
        )
        logger.info("Docker command (dry run):")
        logger.info("  %s", " \\\n    ".join(cmd))
        logger.info("Exiting dry-run mode.")
        return

    try:
        launch_triton(
            model_repo_path=repo_path,
            image_tag=args.image_tag,
            enable_gpu=not args.cpu_only,
            container_name=CONTAINER_NAME,
        )
    except Exception as e:
        logger.error("Failed to launch Triton: %s", e)
        sys.exit(1)

    # ── Step 4: Verify server health ──
    logger.info("=" * 60)
    logger.info("STEP 4: Verifying server health")
    logger.info("=" * 60)

    server_url = "http://localhost:8000"
    if not wait_for_server_ready(server_url, max_retries=30, retry_interval=2.0):
        logger.error("Server did not become ready. Stopping container.")
        stop_triton(CONTAINER_NAME)
        sys.exit(1)

    model_name = "densenet_onnx"
    if not check_model_ready(model_name, server_url):
        logger.error("Model '%s' is not ready.", model_name)
        stop_triton(CONTAINER_NAME)
        sys.exit(1)

    logger.info("Server and model '%s' are ready.", model_name)

    # ── Step 5: Send inference request ──
    logger.info("=" * 60)
    logger.info("STEP 5: Sending inference request")
    logger.info("=" * 60)

    if args.image:
        input_data = preprocess_image(args.image)
    else:
        logger.info("No image provided, using random input data")
        input_data = np.random.rand(1, 3, 224, 224).astype(np.float32)

    results = infer_http(
        model_name=model_name,
        input_data=input_data,
        input_name="data_0",
        output_names=["fc6_1"],
        server_url="localhost:8000",
    )

    output = results["fc6_1"]
    predictions = postprocess_classification(output, top_k=5)

    logger.info("Top-5 predictions:")
    for i, pred in enumerate(predictions):
        logger.info(
            "  %d. class_%d (score=%.4f)", i + 1, pred["index"], pred["score"]
        )

    logger.info("=" * 60)
    logger.info("Workflow complete! Server is still running.")
    logger.info(
        "Stop with: python scripts/launch_server.py --stop --container-name %s",
        CONTAINER_NAME,
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
