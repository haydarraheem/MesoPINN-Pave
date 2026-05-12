"""
Main Training Script for MesoPINN-Pave
"""

import os
import sys
import argparse
import yaml
import json
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import pandas as pd
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models.mesopinn_pave import MesoPINN_Pave
from training.gradnorm import GradNorm


def load_config(config_path):
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_synthetic_data(config, device):
    """Generate synthetic data for quick testing."""
    n_samples = config['data'].get('n_samples', 1000)

    # Mesoscale inputs
    X_meso = torch.randn(n_samples, 5, device=device)
    Y_meso = torch.randn(n_samples, 3, device=device)

    # Macroscale inputs
    X_macro = torch.randn(n_samples, 7, device=device)
    Y_macro = torch.randn(n_samples, 4, device=device)

    return X_meso, Y_meso, X_macro, Y_macro


def load_real_data(config, device):
    """Load real XFEM and LTPP data."""
    xfem_path = config['data']['xfem_path']
    ltpp_path = config['data']['ltpp_path']

    # Load XFEM data
    xfem_df = pd.read_csv(xfem_path)
    X_meso = torch.tensor(
        xfem_df[['temperature', 'loading_rate', 'binder_pg', 
                 'air_voids', 'gradation']].values,
        dtype=torch.float32, device=device
    )
    Y_meso = torch.tensor(
        xfem_df[['peak_stress', 'fracture_energy', 
                 'crack_opening']].values,
        dtype=torch.float32, device=device
    )

    # Load LTPP data
    ltpp_df = pd.read_csv(ltpp_path)
    X_macro = torch.tensor(
        ltpp_df[['thickness', 'base_stiffness', 'subgrade_modulus',
                 'esals', 'climate_zone', 'age', 'meso_damage_S']].values,
        dtype=torch.float32, device=device
    )
    Y_macro = torch.tensor(
        ltpp_df[['max_tensile_strain', 'deflection_basin',
                 'damage_rate', 'pci']].values,
        dtype=torch.float32, device=device
    )

    return X_meso, Y_meso, X_macro, Y_macro


class CombinedDataset(torch.utils.data.Dataset):
    """Dataset combining meso and macro data."""

    def __init__(self, x_meso, y_meso, x_macro, y_macro):
        self.x_meso = x_meso
        self.y_meso = y_meso
        self.x_macro = x_macro
        self.y_macro = y_macro

    def __len__(self):
        return len(self.x_meso)

    def __getitem__(self, idx):
        return (self.x_meso[idx], self.y_meso[idx],
                self.x_macro[idx], self.y_macro[idx])


def train_epoch(model, train_loader, optimizer, gradnorm, config, epoch):
    """Train for one epoch."""
    model.train()
    epoch_losses = []

    for batch_idx, (x_meso, y_meso, x_macro, y_macro) in enumerate(train_loader):
        optimizer.zero_grad()

        # Forward pass
        meso_pred, macro_pred, coupling = model(x_meso, x_macro)

        # Data loss
        L_data_meso = torch.mean((meso_pred - y_meso)**2)
        L_data_macro = torch.mean((macro_pred - y_macro)**2)
        L_data = L_data_meso + L_data_macro

        # Physics loss
        L_meso, L_macro, L_thermo = model.compute_physics_loss(
            x_meso, x_macro, meso_pred, macro_pred
        )

        # Apply adaptive weights
        w = torch.softmax(model.loss_weights, dim=0)

        L_total = (w[0] * L_data + w[1] * L_meso + 
                   w[2] * L_macro + w[3] * L_thermo)

        # Backpropagation
        L_total.backward()
        optimizer.step()

        # Update GradNorm weights periodically
        if batch_idx % 100 == 0 and config['gradnorm'].get('enabled', True):
            gradnorm.update_weights(
                [L_data, L_meso, L_macro, L_thermo], epoch
            )

        epoch_losses.append({
            'total': L_total.item(),
            'data': L_data.item(),
            'meso': L_meso.item(),
            'macro': L_macro.item(),
            'thermo': L_thermo.item()
        })

    return epoch_losses


def validate(model, val_loader):
    """Validation loop."""
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for x_meso, y_meso, x_macro, y_macro in val_loader:
            meso_pred, macro_pred, _ = model(x_meso, x_macro)

            L_data = (torch.mean((meso_pred - y_meso)**2) + 
                      torch.mean((macro_pred - y_macro)**2))
            val_loss += L_data.item()

    return val_loss / len(val_loader)


def main():
    parser = argparse.ArgumentParser(description='Train MesoPINN-Pave')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config YAML file')
    parser.add_argument('--synthetic', action='store_true',
                        help='Use synthetic data for testing')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU ID to use')
    parser.add_argument('--multi-gpu', action='store_true',
                        help='Use multiple GPUs')
    parser.add_argument('--tensorboard', action='store_true',
                        help='Enable TensorBoard logging')
    parser.add_argument('--output-dir', type=str, default='runs',
                        help='Output directory for logs and checkpoints')

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Set device
    device = torch.device(
        f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    )
    print(f"Using device: {device}")

    # Set seed
    set_seed(config.get('seed', 42))

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'mesopinn_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    with open(os.path.join(output_dir, 'config.yaml'), 'w') as f:
        yaml.dump(config, f)

    # Load data
    if args.synthetic or config['data'].get('synthetic', False):
        print("Using synthetic data...")
        X_meso, Y_meso, X_macro, Y_macro = create_synthetic_data(config, device)
    else:
        print("Loading real data...")
        X_meso, Y_meso, X_macro, Y_macro = load_real_data(config, device)

    # Create dataset
    dataset = CombinedDataset(X_meso, Y_meso, X_macro, Y_macro)

    # Split data
    train_size = int(config['data']['train_split'] * len(dataset))
    val_size = int(config['data'].get('val_split', 0.1) * len(dataset))
    test_size = len(dataset) - train_size - val_size

    train_set, val_set, test_set = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )

    train_loader = DataLoader(
        train_set, batch_size=config['training']['batch_size'], shuffle=True
    )
    val_loader = DataLoader(
        val_set, batch_size=config['training']['batch_size']
    )

    # Initialize model
    print("Initializing MesoPINN-Pave...")
    model = MesoPINN_Pave(config).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Multi-GPU
    if args.multi_gpu and torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model)

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['training']['lr_adam'],
        weight_decay=config['training'].get('weight_decay', 0)
    )

    # GradNorm
    gradnorm = GradNorm(
        model,
        alpha=config['gradnorm']['alpha'],
        lr=config['gradnorm']['lr']
    )

    # TensorBoard
    writer = None
    if args.tensorboard:
        writer = SummaryWriter(output_dir)

    # Training loop
    print("\nStarting training...")
    best_val_loss = float('inf')

    for epoch in range(config['training']['epochs_adam']):
        epoch_losses = train_epoch(
            model, train_loader, optimizer, gradnorm, config, epoch
        )

        # Average losses
        avg_losses = {
            k: np.mean([l[k] for l in epoch_losses])
            for k in epoch_losses[0].keys()
        }

        # Log
        if writer:
            for k, v in avg_losses.items():
                writer.add_scalar(f'Loss/{k}', v, epoch)
            writer.add_scalar('Weights/data', 
                              torch.softmax(model.loss_weights, 0)[0].item(), 
                              epoch)

        # Validation
        if epoch % 100 == 0:
            val_loss = validate(model, val_loader)
            if writer:
                writer.add_scalar('Loss/val', val_loss, epoch)

            print(f"Epoch {epoch}: Total={avg_losses['total']:.4f}, "
                  f"Data={avg_losses['data']:.4f}, "
                  f"Meso={avg_losses['meso']:.4f}, "
                  f"Macro={avg_losses['macro']:.4f}, "
                  f"Thermo={avg_losses['thermo']:.4f}, "
                  f"Val={val_loss:.4f}")

            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = os.path.join(output_dir, 'best_model.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss_weights': model.loss_weights,
                    'val_loss': val_loss,
                    'config': config
                }, checkpoint_path)
                print(f"  -> Saved best model (val_loss={val_loss:.4f})")

    # Final save
    final_path = os.path.join(output_dir, 'final_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'loss_weights': model.loss_weights,
        'config': config
    }, final_path)

    print(f"\nTraining complete! Output: {output_dir}")
    if writer:
        writer.close()


if __name__ == '__main__':
    main()
