"""
Inference client for Triton Inference Server.

Provides functions to send inference requests to deployed models using
the Triton client libraries. Supports both HTTP and gRPC protocols,
with helpers for image classification tasks.
"""

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def create_http_client(server_url: str = "localhost:8000"):
    """Create a Triton HTTP inference client.

    Args:
        server_url: Triton HTTP endpoint (host:port, without scheme).

    Returns:
        tritonclient.http.InferenceServerClient instance.
    """
    import tritonclient.http as httpclient

    client = httpclient.InferenceServerClient(url=server_url)
    logger.info("Created HTTP client for %s", server_url)
    return client


def create_grpc_client(server_url: str = "localhost:8001"):
    """Create a Triton gRPC inference client.

    Args:
        server_url: Triton gRPC endpoint (host:port).

    Returns:
        tritonclient.grpc.InferenceServerClient instance.
    """
    import tritonclient.grpc as grpcclient

    client = grpcclient.InferenceServerClient(url=server_url)
    logger.info("Created gRPC client for %s", server_url)
    return client


def infer_http(
    model_name: str,
    input_data: np.ndarray,
    input_name: str,
    output_names: list[str],
    server_url: str = "localhost:8000",
    model_version: str = "",
    input_datatype: str = "FP32",
    class_count: int = 0,
) -> dict[str, np.ndarray]:
    """Send an inference request over HTTP.

    Args:
        model_name: Name of the deployed model.
        input_data: Input tensor as a numpy array.
        input_name: Name of the input tensor in the model.
        output_names: List of output tensor names to request.
        server_url: Triton HTTP endpoint (host:port).
        model_version: Model version string (empty = latest).
        input_datatype: Data type string (e.g., "FP32", "INT32").
        class_count: If > 0, request top-K classification results.

    Returns:
        Dictionary mapping output names to numpy arrays.
    """
    import tritonclient.http as httpclient

    client = httpclient.InferenceServerClient(url=server_url)

    # Prepare input
    infer_input = httpclient.InferInput(
        input_name, list(input_data.shape), input_datatype
    )
    infer_input.set_data_from_numpy(input_data)

    # Prepare outputs
    outputs = []
    for name in output_names:
        out = httpclient.InferRequestedOutput(name)
        if class_count > 0:
            out = httpclient.InferRequestedOutput(name, class_count=class_count)
        outputs.append(out)

    logger.info(
        "Sending HTTP inference request: model=%s, input_shape=%s",
        model_name,
        input_data.shape,
    )

    result = client.infer(
        model_name=model_name,
        model_version=model_version,
        inputs=[infer_input],
        outputs=outputs,
    )

    # Extract results
    results_dict = {}
    for name in output_names:
        results_dict[name] = result.as_numpy(name)

    logger.info("Inference complete: outputs=%s", list(results_dict.keys()))
    return results_dict


def infer_grpc(
    model_name: str,
    input_data: np.ndarray,
    input_name: str,
    output_names: list[str],
    server_url: str = "localhost:8001",
    model_version: str = "",
    input_datatype: str = "FP32",
    class_count: int = 0,
) -> dict[str, np.ndarray]:
    """Send an inference request over gRPC.

    Args:
        model_name: Name of the deployed model.
        input_data: Input tensor as a numpy array.
        input_name: Name of the input tensor in the model.
        output_names: List of output tensor names to request.
        server_url: Triton gRPC endpoint (host:port).
        model_version: Model version string (empty = latest).
        input_datatype: Data type string (e.g., "FP32", "INT32").
        class_count: If > 0, request top-K classification results.

    Returns:
        Dictionary mapping output names to numpy arrays.
    """
    import tritonclient.grpc as grpcclient

    client = grpcclient.InferenceServerClient(url=server_url)

    infer_input = grpcclient.InferInput(
        input_name, list(input_data.shape), input_datatype
    )
    infer_input.set_data_from_numpy(input_data)

    outputs = []
    for name in output_names:
        out = grpcclient.InferRequestedOutput(name)
        if class_count > 0:
            out = grpcclient.InferRequestedOutput(name, class_count=class_count)
        outputs.append(out)

    logger.info(
        "Sending gRPC inference request: model=%s, input_shape=%s",
        model_name,
        input_data.shape,
    )

    result = client.infer(
        model_name=model_name,
        model_version=model_version,
        inputs=[infer_input],
        outputs=outputs,
    )

    results_dict = {}
    for name in output_names:
        results_dict[name] = result.as_numpy(name)

    logger.info("Inference complete: outputs=%s", list(results_dict.keys()))
    return results_dict


def preprocess_image(
    image_path: str,
    target_size: tuple[int, int] = (224, 224),
    mean: Optional[list[float]] = None,
    std: Optional[list[float]] = None,
) -> np.ndarray:
    """Preprocess an image for DenseNet/Inception-style models.

    Loads an image, resizes it, converts to float32, normalizes, and
    transposes to CHW format for Triton inference.

    Args:
        image_path: Path to the input image file.
        target_size: (height, width) to resize the image to.
        mean: Per-channel mean for normalization (default: ImageNet mean).
        std: Per-channel standard deviation (default: ImageNet std).

    Returns:
        Preprocessed image as a float32 numpy array with shape (1, 3, H, W).
    """
    from PIL import Image

    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    img = Image.open(image_path).convert("RGB")
    img = img.resize(target_size, Image.BILINEAR)

    img_np = np.array(img, dtype=np.float32) / 255.0
    # Normalize
    img_np = (img_np - np.array(mean, dtype=np.float32)) / np.array(
        std, dtype=np.float32
    )
    # HWC -> CHW
    img_np = np.transpose(img_np, (2, 0, 1))
    # Add batch dimension: (1, 3, H, W)
    img_np = np.expand_dims(img_np, axis=0).astype(np.float32)

    logger.debug("Preprocessed image shape: %s", img_np.shape)
    return img_np


def postprocess_classification(
    output: np.ndarray,
    top_k: int = 5,
    labels: Optional[list[str]] = None,
) -> list[dict]:
    """Post-process classification model output into top-K predictions.

    Args:
        output: Raw model output scores array.
        top_k: Number of top predictions to return.
        labels: Optional list of class label strings.

    Returns:
        List of dicts with keys 'index', 'score', and optionally 'label'.
    """
    # Flatten if batched
    scores = output.flatten()

    # Apply softmax
    exp_scores = np.exp(scores - np.max(scores))
    probs = exp_scores / exp_scores.sum()

    top_indices = np.argsort(probs)[::-1][:top_k]

    results = []
    for idx in top_indices:
        entry = {
            "index": int(idx),
            "score": float(probs[idx]),
        }
        if labels and idx < len(labels):
            entry["label"] = labels[idx]
        results.append(entry)

    return results
