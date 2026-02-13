#!/usr/bin/env python3
"""
Step 5: Send inference requests to a deployed Triton model.

Sends an inference request to a model deployed on Triton Inference Server.
Supports image classification with DenseNet and generic tensor inputs.

Usage:
    python scripts/send_inference.py --image path/to/image.jpg
    python scripts/send_inference.py --image mug.jpg --model-name densenet_onnx
    python scripts/send_inference.py --random --model-name densenet_onnx
    python scripts/send_inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.inference import (
    infer_http,
    infer_grpc,
    preprocess_image,
    postprocess_classification,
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
        "--model-name",
        type=str,
        default="densenet_onnx",
        help="Name of the deployed model (default: densenet_onnx)",
    )
    parser.add_argument(
        "--server-url",
        type=str,
        default="localhost:8000",
        help="Triton server endpoint (default: localhost:8000)",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        default="http",
        choices=["http", "grpc"],
        help="Communication protocol (default: http)",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=None,
        help="Path to an input image for classification",
    )
    parser.add_argument(
        "--random",
        action="store_true",
        help="Use random input data instead of a real image",
    )
    parser.add_argument(
        "--input-name",
        type=str,
        default="data_0",
        help="Model input tensor name (default: data_0)",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="fc6_1",
        help="Model output tensor name (default: fc6_1)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top classification results (default: 5)",
    )
    args = parser.parse_args()

    logger.info("=== Triton Inference Request ===")
    logger.info("Model: %s", args.model_name)
    logger.info("Server: %s (%s)", args.server_url, args.protocol)

    # Prepare input data
    if args.image:
        logger.info("Preprocessing image: %s", args.image)
        input_data = preprocess_image(args.image)
    elif args.random:
        logger.info("Generating random input data")
        input_data = np.random.rand(1, 3, 224, 224).astype(np.float32)
    else:
        parser.error("Provide --image <path> or --random for input data")

    logger.info("Input shape: %s", input_data.shape)

    # Send inference request
    infer_fn = infer_http if args.protocol == "http" else infer_grpc
    server_url = args.server_url

    # Adjust default port for gRPC
    if args.protocol == "grpc" and server_url == "localhost:8000":
        server_url = "localhost:8001"

    results = infer_fn(
        model_name=args.model_name,
        input_data=input_data,
        input_name=args.input_name,
        output_names=[args.output_name],
        server_url=server_url,
    )

    # Post-process results
    output = results[args.output_name]
    logger.info("Raw output shape: %s", output.shape)

    predictions = postprocess_classification(output, top_k=args.top_k)

    logger.info("=== Top-%d Predictions ===", args.top_k)
    for i, pred in enumerate(predictions):
        label = pred.get("label", f"class_{pred['index']}")
        logger.info(
            "  %d. %s (index=%d, score=%.4f)",
            i + 1,
            label,
            pred["index"],
            pred["score"],
        )

    logger.info("=== Inference complete ===")


if __name__ == "__main__":
    main()
