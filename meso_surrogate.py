"""
Meso-Surrogate Network (MSN)
Maps mesoscale parameters to fracture properties
"""

import torch
import torch.nn as nn


class MesoSurrogateNetwork(nn.Module):
    """
    Neural network surrogate for XFEM mesoscale simulations.

    Input: [temperature, loading_rate, binder_pg, air_voids, gradation]
    Output: [peak_stress, fracture_energy, crack_opening]
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Build layers dynamically from config
        layers = []
        in_dim = config.get('meso_input_dim', 5)

        hidden_dims = config.get('meso_hidden', [64, 128, 128, 64])
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.Tanh())  # Smooth derivatives for PINN
            if config.get('dropout', 0) > 0:
                layers.append(nn.Dropout(config['dropout']))
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, config.get('meso_output_dim', 3)))

        self.network = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Tensor of shape [batch_size, meso_input_dim]

        Returns:
            Tensor of shape [batch_size, meso_output_dim]
        """
        return self.network(x)

    def get_features(self, x):
        """Extract intermediate features for coupling network."""
        # Return features from penultimate layer
        features = x
        for i, layer in enumerate(self.network):
            features = layer(features)
            if i == len(self.network) - 2:  # Before last Linear
                return features
        return features
