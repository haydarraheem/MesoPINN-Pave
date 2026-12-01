"""
Macro-Response Network (MRN)
Predicts pavement structural response and PCI
"""

import torch
import torch.nn as nn


class MacroResponseNetwork(nn.Module):
    """
    Neural network for macroscale pavement response prediction.

    Input: [thickness, base_stiffness, subgrade_modulus, esals, 
            climate_zone, age, meso_damage_S]
    Output: [max_tensile_strain, deflection_basin, damage_rate, pci]
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Feature extraction layers
        layers = []
        in_dim = config.get('macro_input_dim', 7)

        hidden_dims = config.get('macro_hidden', [128, 256, 256, 128])
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.Tanh())
            if config.get('dropout', 0) > 0:
                layers.append(nn.Dropout(config['dropout']))
            in_dim = h_dim

        self.feature_extractor = nn.Sequential(*layers)

        # Output head
        self.output_head = nn.Linear(
            hidden_dims[-1], 
            config.get('macro_output_dim', 4)
        )

        # Intermediate feature dimension for coupling
        self.intermediate_dim = hidden_dims[-1] // 2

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
            x: Tensor of shape [batch_size, macro_input_dim]

        Returns:
            output: Tensor of shape [batch_size, macro_output_dim]
            intermediate: Tensor of shape [batch_size, intermediate_dim]
        """
        features = self.feature_extractor(x)
        output = self.output_head(features)

        # Extract intermediate features for coupling network
        intermediate = features[:, :self.intermediate_dim]

        return output, intermediate
