#!/usr/bin/env python3
"""
Step 4: Verify Triton server health and model readiness.

Checks that the Triton server is live and ready, then verifies
that deployed models are loaded and available for inference.

Usage:
    python scripts/check_health.py
    python scripts/check_health.py --server-url http://localhost:8000
    python scripts/check_health.py --model-name densenet_onnx --wait
    python scripts/check_health.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.health.checker import (
    check_model_ready,
    check_server_live,
    check_server_ready,
    get_model_metadata,
    get_server_metadata,
    wait_for_server_ready,
)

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
        "--server-url",
        type=str,
        default="http://localhost:8000",
        help="Triton HTTP endpoint URL (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Specific model to check readiness for",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for the server to become ready (with retries)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=30,
        help="Max retry attempts when --wait is used (default: 30)",
    )
    parser.add_argument(
        "--retry-interval",
        type=float,
        default=2.0,
        help="Seconds between retries (default: 2.0)",
    )
    args = parser.parse_args()

    logger.info("=== Triton Server Health Check ===")
    logger.info("Server URL: %s", args.server_url)

    if args.wait:
        ready = wait_for_server_ready(
            server_url=args.server_url,
            max_retries=args.max_retries,
            retry_interval=args.retry_interval,
        )
        if not ready:
            logger.error("Server did not become ready. Exiting.")
            sys.exit(1)
    else:
        # Quick check
        live = check_server_live(args.server_url)
        logger.info("Server live:  %s", "YES" if live else "NO")

        ready = check_server_ready(args.server_url)
        logger.info("Server ready: %s", "YES" if ready else "NO")

        if not ready:
            logger.error("Server is not ready. Use --wait to retry.")
            sys.exit(1)

    # Server metadata
    metadata = get_server_metadata(args.server_url)
    if metadata:
        logger.info("Server name: %s", metadata.get("name", "unknown"))
        logger.info("Server version: %s", metadata.get("version", "unknown"))
        extensions = metadata.get("extensions", [])
        if extensions:
            logger.info("Extensions: %s", ", ".join(extensions))

    # Model check
    if args.model_name:
        model_ready = check_model_ready(args.model_name, args.server_url)
        logger.info(
            "Model '%s' ready: %s",
            args.model_name,
            "YES" if model_ready else "NO",
        )

        if model_ready:
            model_meta = get_model_metadata(args.model_name, args.server_url)
            if model_meta:
                logger.info("Model metadata:")
                logger.info("  %s", json.dumps(model_meta, indent=2))

        if not model_ready:
            sys.exit(1)

    logger.info("=== Health check passed ===")


if __name__ == "__main__":
    main()
