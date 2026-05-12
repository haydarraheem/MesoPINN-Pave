"""
GradNorm: Gradient Normalization for Adaptive Loss Balancing
Chen et al., ICML 2018
"""

import torch
import torch.nn as nn


class GradNorm:
    """
    Adaptive loss balancing using gradient normalization.

    Automatically adjusts physics loss weights during training
    to balance multi-task learning.
    """

    def __init__(self, model, alpha=1.5, lr=1e-2):
        """
        Args:
            model: MesoPINN_Pave model
            alpha: Restoring force exponent (typically 1.5)
            lr: Learning rate for weight updates
        """
        self.model = model
        self.alpha = alpha
        self.lr = lr
        self.initial_losses = None
        self.weight_optimizer = torch.optim.Adam(
            [model.loss_weights], lr=lr
        )

    def compute_grad_norm(self, losses):
        """
        Compute gradient norms for each loss task.

        Args:
            losses: List of 4 loss tensors [L_data, L_meso, L_macro, L_thermo]

        Returns:
            Tensor of shape [4] with gradient norms
        """
        grad_norms = []

        # Get last shared layer parameters
        try:
            shared_params = list(
                self.model.macro_net.feature_extractor.parameters()
            )
            if len(shared_params) > 0:
                last_shared = shared_params[-2]  # Weight of last linear layer
            else:
                last_shared = list(self.model.parameters())[0]
        except:
            last_shared = list(self.model.parameters())[0]

        for loss in losses:
            grads = torch.autograd.grad(
                loss, last_shared,
                retain_graph=True, create_graph=True,
                allow_unused=True
            )[0]

            if grads is not None:
                grad_norms.append(torch.norm(grads))
            else:
                grad_norms.append(torch.tensor(1.0, device=loss.device))

        return torch.stack(grad_norms)

    def update_weights(self, losses, epoch):
        """
        Update loss weights using GradNorm algorithm.

        Args:
            losses: List of 4 loss tensors
            epoch: Current training epoch

        Returns:
            New weights tensor
        """
        if self.initial_losses is None:
            self.initial_losses = [l.item() for l in losses]

        grad_norms = self.compute_grad_norm(losses)

        # Average gradient norm
        avg_grad_norm = grad_norms.mean()

        # Target ratios based on relative training progress
        target_ratios = []
        for i, (loss, init_loss) in enumerate(zip(losses, self.initial_losses)):
            ratio = (loss.item() / (init_loss + 1e-8)) ** self.alpha
            target_ratios.append(ratio)

        target_ratios = torch.tensor(
            target_ratios, device=losses[0].device
        )

        # New weights
        new_weights = avg_grad_norm * target_ratios / (grad_norms + 1e-8)

        # Normalize to sum to number of tasks
        new_weights = new_weights / new_weights.sum() * len(new_weights)

        # Update model weights
        self.weight_optimizer.zero_grad()

        # Set new weights
        with torch.no_grad():
            for i, w in enumerate(new_weights):
                self.model.loss_weights[i] = w

        return new_weights
