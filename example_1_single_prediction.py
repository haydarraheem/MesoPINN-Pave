#!/usr/bin/env python
"""
Example 1: Single Pavement Section Prediction
"""

import torch
from src.models.mesopinn_pave import MesoPINN_Pave

# Load model
checkpoint = torch.load('models/best_model.pth')
config = checkpoint['config']
model = MesoPINN_Pave(config)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Single pavement section
x_meso = torch.tensor([[20.0, 1.0, 64.0, 0.05, 1.0]])  # [Temp, rate, PG, AV, grad]
x_macro = torch.tensor([[150.0, 200.0, 100.0, 1000000.0, 1.0, 10.0, 0.3]])  # [thick, base, subg, ESALs, climate, age, S]

with torch.no_grad():
    meso_out, macro_out, coupling = model(x_meso, x_macro)

print(f"Peak Stress: {meso_out[0,0]:.2f} MPa")
print(f"Fracture Energy: {meso_out[0,1]:.2f} J/m²")
print(f"PCI: {macro_out[0,3]:.2f}")
print(f"Coupling Coeff: {coupling[0,0]:.4f}")
