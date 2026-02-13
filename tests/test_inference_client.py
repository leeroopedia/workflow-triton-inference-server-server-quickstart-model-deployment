"""Tests for inference client utilities."""

import numpy as np
import pytest

from src.client.inference import postprocess_classification


class TestPostprocessClassification:
    def test_top_k_results(self):
        scores = np.array([0.1, 0.5, 0.2, 0.8, 0.3])
        results = postprocess_classification(scores, top_k=3)
        assert len(results) == 3
        # Highest score should be first
        assert results[0]["index"] == 3
        assert results[0]["score"] > results[1]["score"]

    def test_with_labels(self):
        scores = np.array([0.1, 0.9, 0.3])
        labels = ["cat", "dog", "bird"]
        results = postprocess_classification(scores, top_k=2, labels=labels)
        assert results[0]["label"] == "dog"

    def test_scores_sum_to_one(self):
        scores = np.array([1.0, 2.0, 3.0])
        results = postprocess_classification(scores, top_k=3)
        total = sum(r["score"] for r in results)
        assert abs(total - 1.0) < 1e-5
