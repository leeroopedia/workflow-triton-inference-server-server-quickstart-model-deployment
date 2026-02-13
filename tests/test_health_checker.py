"""Tests for health checking utilities."""

from unittest.mock import MagicMock, patch

import pytest

from src.health.checker import (
    check_model_ready,
    check_server_live,
    check_server_ready,
)


class TestCheckServerReady:
    @patch("src.health.checker.requests.get")
    def test_returns_true_on_200(self, mock_get):
        mock_get.return_value = MagicMock(status_code=200)
        assert check_server_ready("http://localhost:8000") is True

    @patch("src.health.checker.requests.get")
    def test_returns_false_on_400(self, mock_get):
        mock_get.return_value = MagicMock(status_code=400)
        assert check_server_ready("http://localhost:8000") is False

    @patch("src.health.checker.requests.get")
    def test_returns_false_on_connection_error(self, mock_get):
        import requests

        mock_get.side_effect = requests.ConnectionError()
        assert check_server_ready("http://localhost:8000") is False


class TestCheckServerLive:
    @patch("src.health.checker.requests.get")
    def test_returns_true_on_200(self, mock_get):
        mock_get.return_value = MagicMock(status_code=200)
        assert check_server_live("http://localhost:8000") is True


class TestCheckModelReady:
    @patch("src.health.checker.requests.get")
    def test_model_ready(self, mock_get):
        mock_get.return_value = MagicMock(status_code=200)
        assert check_model_ready("densenet_onnx", "http://localhost:8000") is True
        mock_get.assert_called_once()
        call_url = mock_get.call_args[0][0]
        assert "/v2/models/densenet_onnx/ready" in call_url

    @patch("src.health.checker.requests.get")
    def test_model_with_version(self, mock_get):
        mock_get.return_value = MagicMock(status_code=200)
        check_model_ready(
            "densenet_onnx",
            "http://localhost:8000",
            model_version="1",
        )
        call_url = mock_get.call_args[0][0]
        assert "/v2/models/densenet_onnx/versions/1/ready" in call_url
