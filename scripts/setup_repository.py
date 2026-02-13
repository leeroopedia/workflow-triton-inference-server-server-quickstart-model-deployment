#!/usr/bin/env python3
"""
Step 1 & 2: Set up the Triton model repository.

Downloads model files and creates the directory structure and configuration
required by Triton Inference Server.

Usage:
    python scripts/setup_repository.py
    python scripts/setup_repository.py --repo-path ./my_models
    python scripts/setup_repository.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.repository.setup import (
    create_model_repository,
    setup_densenet_onnx,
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
        "--repo-path",
        type=str,
        default="./models",
        help="Path for the model repository (default: ./models)",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip downloading model files (use existing files)",
    )
    args = parser.parse_args()

    logger.info("=== Setting up Triton Model Repository ===")
    logger.info("Repository path: %s", args.repo_path)

    create_model_repository(args.repo_path)

    if not args.skip_download:
        logger.info("--- Setting up DenseNet ONNX model ---")
        setup_densenet_onnx(args.repo_path)
    else:
        logger.info("Skipping model download (--skip-download)")

    logger.info("=== Model repository setup complete ===")
    logger.info("Repository contents:")
    repo = Path(args.repo_path)
    for item in sorted(repo.rglob("*")):
        if item.is_file():
            rel = item.relative_to(repo)
            size_mb = item.stat().st_size / 1e6
            logger.info("  %s (%.1f MB)", rel, size_mb)


if __name__ == "__main__":
    main()
