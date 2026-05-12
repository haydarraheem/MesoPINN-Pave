"""
Complete MesoPINN-Pave Framework
Combines MSN, MRN, and CN with physics-informed training
"""

import torch
import torch.nn as nn
from .meso_surrogate import MesoSurrogateNetwork
from .macro_response import MacroResponseNetwork
from .coupling_network import CouplingNetwork


class MesoPINN_Pave(nn.Module):
    """
    Physics-Informed Neural Network for multi-scale pavement deterioration.

    Architecture:
    - Meso-Surrogate Network (MSN): XFEM fracture properties
    - Macro-Response Network (MRN): Pavement structural response  
    - Coupling Network (CN): Damage transfer across scales

    Physics constraints:
    - Viscoelastic constitutive residuals
    - Cohesive zone energy consistency
    - Thermodynamic dissipation inequality (D >= 0)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        # Sub-networks
        self.meso_net = MesoSurrogateNetwork(config)
        self.macro_net = MacroResponseNetwork(config)
        self.coupling_net = CouplingNetwork(config)

        # GradNorm adaptive loss weights
        self.loss_weights = nn.Parameter(torch.ones(4))

        # Material properties (learnable or fixed)
        material_config = config.get('material', {})
        self.E_infinity = nn.Parameter(
            torch.tensor(material_config.get('E_infinity', 500.0))
        )
        self.damage_alpha = nn.Parameter(
            torch.tensor(material_config.get('damage_alpha', 2.5))
        )
        self.E_reference = material_config.get('E_reference', 1000.0)
        self.cohesive_strength = material_config.get('cohesive_strength', 2.5)

    def forward(self, x_meso, x_macro):
        """
        Forward pass through complete framework.

        Args:
            x_meso: [batch_size, meso_input_dim]
            x_macro: [batch_size, macro_input_dim]

        Returns:
            meso_output: [batch_size, meso_output_dim]
            macro_output: [batch_size, macro_output_dim]
            coupling_coeff: [batch_size, 1]
        """
        # Mesoscale prediction
        meso_output = self.meso_net(x_meso)

        # Extract temperature for coupling
        temperature = x_meso[:, 0]  # First feature is temperature

        # Macroscale prediction
        macro_output, macro_intermediate = self.macro_net(x_macro)

        # Coupling: transfer meso damage to macro
        if self.config.get('coupling_enabled', True):
            coupling_coeff = self.coupling_net(
                meso_output, macro_intermediate, temperature
            )

            # Update macro damage rate with coupling
            base_damage_rate = macro_output[:, 2]
            meso_fracture_energy = meso_output[:, 1]

            coupled_damage_rate = base_damage_rate * (
                1.0 + coupling_coeff.squeeze() * meso_fracture_energy
            )

            macro_output[:, 2] = coupled_damage_rate
        else:
            coupling_coeff = torch.ones(
                x_meso.size(0), 1, device=x_meso.device
            )

        return meso_output, macro_output, coupling_coeff

    def compute_physics_loss(self, x_meso, x_macro, meso_output, macro_output):
        """
        Compute physics-informed loss components.

        Returns:
            L_meso: Mesoscale PDE residual
            L_macro: Macroscale PDE residual
            L_thermo: Thermodynamic dissipation inequality
        """
        batch_size = x_meso.size(0)

        # === MESOSCALE PHYSICS ===
        temperature = x_meso[:, 0]
        loading_rate = x_meso[:, 1]

        # Simplified viscoelastic modulus (temperature-dependent)
        E_ve = self.E_infinity * (
            1.0 + 0.1 * torch.exp(-0.01 * temperature)
        )

        # Representative strain from loading rate
        epsilon_meso = loading_rate * 0.1

        # Constitutive residual
        sigma_meso_pred = meso_output[:, 0]  # Peak stress
        sigma_meso_theory = E_ve * epsilon_meso
        L_meso_const = torch.mean((sigma_meso_pred - sigma_meso_theory)**2)

        # Cohesive zone energy consistency
        G_c_pred = meso_output[:, 1]  # Fracture energy
        G_c_theory = self.cohesive_strength * meso_output[:, 2]
        L_meso_coh = torch.mean((G_c_pred - G_c_theory)**2)

        L_meso = L_meso_const + L_meso_coh

        # === MACROSCALE PHYSICS ===
        max_strain = macro_output[:, 0]

        # Stress from VECD
        E_R = self.E_reference
        S = x_macro[:, 6]  # Damage state from input

        sigma_macro = E_R * S * max_strain

        # Equilibrium residual (simplified 1D)
        L_macro_eq = torch.mean(sigma_macro**2)

        # Damage evolution residual
        W_R = 0.5 * E_R * (max_strain ** 2)
        dW_dS = -W_R / (S + 1e-6)

        damage_rate_theory = torch.abs(dW_dS) ** self.damage_alpha
        damage_rate_pred = macro_output[:, 2]

        L_macro_dmg = torch.mean((damage_rate_pred - damage_rate_theory)**2)

        L_macro = L_macro_eq + L_macro_dmg

        # === THERMODYNAMIC CONSTRAINT ===
        dissipation = (
            sigma_macro * loading_rate[:batch_size] 
            - dW_dS * damage_rate_pred
        )

        # Penalty for negative dissipation (violates 2nd law)
        L_thermo = torch.mean(torch.relu(-dissipation)**2)

        return L_meso, L_macro, L_thermo
