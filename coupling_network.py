"""
Coupling Network (CN)
Transfers damage state from meso to macro scale
"""

import torch
import torch.nn as nn


class CouplingNetwork(nn.Module):
    """
    Neural network for meso-macro damage transfer.

    Input: [meso_output(3) + macro_intermediate(~64) + temperature(1)]
    Output: [alpha_coupling] (damage transfer coefficient)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Calculate input dimension
        meso_out_dim = config.get('meso_output_dim', 3)
        macro_int_dim = config.get('macro_hidden', [128, 256, 256, 128])[-1] // 2
        coupling_in_dim = meso_out_dim + macro_int_dim + 1  # +1 for temperature

        layers = []
        in_dim = coupling_in_dim

        hidden_dims = config.get('coupling_hidden', [64, 32])
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.Tanh())
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, 1))
        layers.append(nn.Softplus())  # Ensure positive coupling coefficient

        self.network = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, meso_output, macro_intermediate, temperature):
        """
        Forward pass.

        Args:
            meso_output: Tensor [batch_size, meso_output_dim]
            macro_intermediate: Tensor [batch_size, intermediate_dim]
            temperature: Tensor [batch_size] or [batch_size, 1]

        Returns:
            Tensor [batch_size, 1]: Damage transfer coefficient
        """
        if temperature.dim() == 1:
            temperature = temperature.unsqueeze(-1)

        x = torch.cat([meso_output, macro_intermediate, temperature], dim=-1)
        return self.network(x)
