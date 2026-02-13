"""
Triton Inference Server health checking utilities.

Provides functions to verify server liveness, readiness, and individual
model status via the KFServing v2 health API endpoints.
"""

import logging
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_HTTP_URL = "http://localhost:8000"


def check_server_ready(
    server_url: str = DEFAULT_HTTP_URL,
    timeout: float = 5.0,
) -> bool:
    """Check if the Triton server is ready to accept inference requests.

    Sends a GET request to the /v2/health/ready endpoint.

    Args:
        server_url: Base URL of the Triton HTTP endpoint (e.g., "http://localhost:8000").
        timeout: Request timeout in seconds.

    Returns:
        True if the server responds with HTTP 200, False otherwise.
    """
    url = f"{server_url}/v2/health/ready"
    try:
        resp = requests.get(url, timeout=timeout)
        return resp.status_code == 200
    except requests.ConnectionError:
        return False
    except requests.Timeout:
        return False


def check_server_live(
    server_url: str = DEFAULT_HTTP_URL,
    timeout: float = 5.0,
) -> bool:
    """Check if the Triton server process is alive.

    Args:
        server_url: Base URL of the Triton HTTP endpoint.
        timeout: Request timeout in seconds.

    Returns:
        True if the server responds with HTTP 200, False otherwise.
    """
    url = f"{server_url}/v2/health/live"
    try:
        resp = requests.get(url, timeout=timeout)
        return resp.status_code == 200
    except (requests.ConnectionError, requests.Timeout):
        return False


def check_model_ready(
    model_name: str,
    server_url: str = DEFAULT_HTTP_URL,
    model_version: Optional[str] = None,
    timeout: float = 5.0,
) -> bool:
    """Check if a specific model is loaded and ready on the server.

    Args:
        model_name: Name of the model to check.
        server_url: Base URL of the Triton HTTP endpoint.
        model_version: Optional version string to check.
        timeout: Request timeout in seconds.

    Returns:
        True if the model is ready, False otherwise.
    """
    if model_version:
        url = f"{server_url}/v2/models/{model_name}/versions/{model_version}/ready"
    else:
        url = f"{server_url}/v2/models/{model_name}/ready"
    try:
        resp = requests.get(url, timeout=timeout)
        return resp.status_code == 200
    except (requests.ConnectionError, requests.Timeout):
        return False


def wait_for_server_ready(
    server_url: str = DEFAULT_HTTP_URL,
    max_retries: int = 30,
    retry_interval: float = 2.0,
    timeout: float = 5.0,
) -> bool:
    """Wait for the Triton server to become ready, with retries.

    Args:
        server_url: Base URL of the Triton HTTP endpoint.
        max_retries: Maximum number of attempts.
        retry_interval: Seconds to wait between retries.
        timeout: Per-request timeout in seconds.

    Returns:
        True if the server became ready within the retry window, False otherwise.
    """
    logger.info("Waiting for Triton server at %s to become ready...", server_url)

    for attempt in range(1, max_retries + 1):
        if check_server_ready(server_url, timeout=timeout):
            logger.info("Server is ready (attempt %d/%d)", attempt, max_retries)
            return True

        logger.debug(
            "Server not ready yet (attempt %d/%d), retrying in %.1fs...",
            attempt,
            max_retries,
            retry_interval,
        )
        time.sleep(retry_interval)

    logger.error(
        "Server did not become ready after %d attempts (%.0fs total)",
        max_retries,
        max_retries * retry_interval,
    )
    return False


def get_server_metadata(
    server_url: str = DEFAULT_HTTP_URL,
    timeout: float = 5.0,
) -> Optional[dict]:
    """Retrieve server metadata from the /v2 endpoint.

    Args:
        server_url: Base URL of the Triton HTTP endpoint.
        timeout: Request timeout in seconds.

    Returns:
        Server metadata dict with keys like 'name', 'version', 'extensions',
        or None if the request fails.
    """
    url = f"{server_url}/v2"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
        logger.warning("Failed to get server metadata: %s", e)
        return None


def get_model_metadata(
    model_name: str,
    server_url: str = DEFAULT_HTTP_URL,
    timeout: float = 5.0,
) -> Optional[dict]:
    """Retrieve metadata for a specific model.

    Args:
        model_name: Name of the model.
        server_url: Base URL of the Triton HTTP endpoint.
        timeout: Request timeout in seconds.

    Returns:
        Model metadata dict with keys like 'name', 'versions', 'platform',
        'inputs', 'outputs', or None if the request fails.
    """
    url = f"{server_url}/v2/models/{model_name}"
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
        logger.warning("Failed to get model metadata for '%s': %s", model_name, e)
        return None
