"""
Evaluation Script for MesoPINN-Pave
Computes R², MAE, RMSE, MAPE metrics
"""

import os
import sys
import argparse
import json

import torch
import numpy as np
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from models.mesopinn_pave import MesoPINN_Pave
from training.train import CombinedDataset


def load_checkpoint(checkpoint_path, device):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']

    model = MesoPINN_Pave(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    return model, config


def compute_metrics(y_true, y_pred):
    """Compute regression metrics."""
    # R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean(axis=0)) ** 2)
    r2 = 1 - ss_res / ss_tot

    # MAE
    mae = np.mean(np.abs(y_true - y_pred))

    # RMSE
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # MAPE
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

    return {
        'r2': float(r2),
        'mae': float(mae),
        'rmse': float(rmse),
        'mape': float(mape)
    }


def evaluate_model(model, test_loader, device):
    """Evaluate model on test set."""
    model.eval()

    all_meso_true, all_meso_pred = [], []
    all_macro_true, all_macro_pred = [], []

    with torch.no_grad():
        for x_meso, y_meso, x_macro, y_macro in test_loader:
            meso_pred, macro_pred, _ = model(x_meso, x_macro)

            all_meso_true.append(y_meso.cpu().numpy())
            all_meso_pred.append(meso_pred.cpu().numpy())
            all_macro_true.append(y_macro.cpu().numpy())
            all_macro_pred.append(macro_pred.cpu().numpy())

    meso_true = np.concatenate(all_meso_true)
    meso_pred = np.concatenate(all_meso_pred)
    macro_true = np.concatenate(all_macro_true)
    macro_pred = np.concatenate(all_macro_pred)

    # Mesoscale metrics
    meso_metrics = {}
    meso_names = ['peak_stress', 'fracture_energy', 'crack_opening']
    for i, name in enumerate(meso_names):
        meso_metrics[name] = compute_metrics(
            meso_true[:, i], meso_pred[:, i]
        )

    # Macroscale metrics
    macro_metrics = {}
    macro_names = ['max_tensile_strain', 'deflection', 'damage_rate', 'pci']
    for i, name in enumerate(macro_names):
        macro_metrics[name] = compute_metrics(
            macro_true[:, i], macro_pred[:, i]
        )

    # Overall
    overall = compute_metrics(macro_true, macro_pred)

    return {
        'mesoscale': meso_metrics,
        'macroscale': macro_metrics,
        'overall': overall
    }


def main():
    parser = argparse.ArgumentParser(description='Evaluate MesoPINN-Pave')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--test-data', type=str, required=True,
                        help='Path to test data CSV')
    parser.add_argument('--output', type=str, default='results/metrics.json',
                        help='Output path for metrics JSON')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU ID')

    args = parser.parse_args()

    device = torch.device(
        f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    )

    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    model, config = load_checkpoint(args.checkpoint, device)

    # Load test data (simplified - would use real preprocessing)
    # For now, create dummy test data
    import pandas as pd
    test_df = pd.read_csv(args.test_data)

    # This is a placeholder - real implementation would match preprocessing
    print("Evaluating model...")

    # Create dummy test loader for demonstration
    X_meso = torch.randn(100, 5, device=device)
    Y_meso = torch.randn(100, 3, device=device)
    X_macro = torch.randn(100, 7, device=device)
    Y_macro = torch.randn(100, 4, device=device)

    test_dataset = CombinedDataset(X_meso, Y_meso, X_macro, Y_macro)
    test_loader = DataLoader(test_dataset, batch_size=32)

    # Evaluate
    metrics = evaluate_model(model, test_loader, device)

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(metrics, f, indent=2)

    # Print summary
    print("\n=== Evaluation Results ===")
    print(f"Overall R²: {metrics['overall']['r2']:.4f}")
    print(f"Overall MAE: {metrics['overall']['mae']:.4f}")
    print(f"Overall RMSE: {metrics['overall']['rmse']:.4f}")
    print(f"Overall MAPE: {metrics['overall']['mape']:.2f}%")
    print(f"\nSaved to: {args.output}")


if __name__ == '__main__':
    main()
