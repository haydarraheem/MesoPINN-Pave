"""
Feature normalization utilities for LTPP and XFEM data
"""

import torch
import numpy as np
from typing import Tuple, Dict


class FeatureNormalizer:
    """
    Z-score normalization with save/load capability.
    """

    def __init__(self):
        self.means = {}
        self.stds = {}
        self.fitted = False

    def fit(self, data: np.ndarray, feature_names: list = None):
        """
        Compute normalization statistics.

        Args:
            data: Array of shape [n_samples, n_features]
            feature_names: Optional list of feature names
        """
        self.means = {}
        self.stds = {}

        for i in range(data.shape[1]):
            name = feature_names[i] if feature_names else f"feature_{i}"
            self.means[name] = float(np.mean(data[:, i]))
            self.stds[name] = float(np.std(data[:, i]))

        self.fitted = True
        return self

    def transform(self, data: np.ndarray, feature_names: list = None) -> np.ndarray:
        """Normalize data using fitted statistics."""
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before transform")

        normalized = np.zeros_like(data)
        for i in range(data.shape[1]):
            name = feature_names[i] if feature_names else f"feature_{i}"
            normalized[:, i] = (data[:, i] - self.means[name]) / (self.stds[name] + 1e-8)

        return normalized

    def inverse_transform(self, data: np.ndarray, feature_names: list = None) -> np.ndarray:
        """Denormalize data to original scale."""
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before inverse_transform")

        original = np.zeros_like(data)
        for i in range(data.shape[1]):
            name = feature_names[i] if feature_names else f"feature_{i}"
            original[:, i] = data[:, i] * (self.stds[name] + 1e-8) + self.means[name]

        return original

    def to_dict(self) -> Dict:
        """Save statistics to dictionary."""
        return {
            'means': self.means,
            'stds': self.stds,
            'fitted': self.fitted
        }

    @classmethod
    def from_dict(cls, data: Dict):
        """Load statistics from dictionary."""
        normalizer = cls()
        normalizer.means = data['means']
        normalizer.stds = data['stds']
        normalizer.fitted = data['fitted']
        return normalizer
