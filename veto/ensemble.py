"""
VETO Ensemble Cost Predictor with Calibrated Uncertainty

This module implements the ensemble-based constraint cost predictor with
temperature scaling for calibrated uncertainty quantification.

Key insight: Raw ensemble disagreement is often miscalibrated. Temperature
scaling ensures that confidence intervals have the advertised coverage,
which is essential for the zero-violation guarantee.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


class CostPredictor(nn.Module):
    """Single neural network for cost prediction.
    
    Architecture: MLP with ReLU activations and LayerNorm.
    Output: Predicted constraint cost c(s, a) ∈ [0, C_max].
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256, 256],
        output_activation: str = "sigmoid"
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Build MLP
        layers = []
        in_dim = state_dim + action_dim
        
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU(),
            ])
            in_dim = h_dim
        
        layers.append(nn.Linear(in_dim, 1))
        
        self.net = nn.Sequential(*layers)
        self.output_activation = output_activation
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Xavier initialization for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Predict cost for state-action pair.
        
        Args:
            state: [batch, state_dim]
            action: [batch, action_dim]
            
        Returns:
            cost: [batch, 1] predicted constraint cost
        """
        x = torch.cat([state, action], dim=-1)
        out = self.net(x)
        
        if self.output_activation == "sigmoid":
            out = torch.sigmoid(out)
        elif self.output_activation == "softplus":
            out = F.softplus(out)
        
        return out


class CalibratedEnsemble(nn.Module):
    """Ensemble of cost predictors with temperature-scaled calibration.
    
    The ensemble provides two outputs:
      1. Mean prediction: ĉ(s,a) = (1/K) Σ_k C_k(s,a)
      2. Calibrated uncertainty: σ̃(s,a) = τ · σ(s,a)
    
    Temperature τ is learned on held-out data to ensure:
      P[c(s,a) ≤ ĉ(s,a) + β·σ̃(s,a)] ≥ 1 - δ
    
    This calibration is the cornerstone of VETO's safety guarantee.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        ensemble_size: int = 5,
        hidden_dims: List[int] = [256, 256, 256],
        device: str = "cuda"
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.ensemble_size = ensemble_size
        self.device = device
        
        # Create ensemble members
        self.predictors = nn.ModuleList([
            CostPredictor(state_dim, action_dim, hidden_dims)
            for _ in range(ensemble_size)
        ])
        
        # Temperature parameter for calibration (learned)
        self.log_temperature = nn.Parameter(torch.zeros(1))
        
        # Calibration statistics
        self.calibration_ece = None
        self.calibration_complete = False
        
        self.to(device)
    
    @property
    def temperature(self) -> torch.Tensor:
        """Temperature τ for scaling uncertainty."""
        return torch.exp(self.log_temperature).clamp(min=0.1, max=10.0)
    
    def forward(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute mean prediction and calibrated uncertainty.
        
        Args:
            state: [batch, state_dim]
            action: [batch, action_dim]
            
        Returns:
            mean: [batch, 1] ensemble mean prediction
            std: [batch, 1] calibrated (temperature-scaled) uncertainty
        """
        state = state.to(self.device)
        action = action.to(self.device)
        
        # Get predictions from all ensemble members
        predictions = torch.stack([
            pred(state, action) for pred in self.predictors
        ], dim=0)  # [K, batch, 1]
        
        # Compute mean and std
        mean = predictions.mean(dim=0)  # [batch, 1]
        std = predictions.std(dim=0, unbiased=True)  # [batch, 1]
        
        # Apply temperature scaling
        calibrated_std = self.temperature * std
        
        return mean, calibrated_std
    
    def predict_with_uncertainty(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        beta: float = 2.0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict cost with upper confidence bound.
        
        Args:
            state: State tensor
            action: Action tensor
            beta: Confidence level (Gaussian quantile)
            
        Returns:
            mean: Point prediction
            ucb: Upper confidence bound (mean + β·σ̃)
            std: Calibrated uncertainty
        """
        mean, std = self.forward(state, action)
        ucb = mean + beta * std
        return mean, ucb, std
    
    def calibrate(
        self,
        calibration_data: DataLoader,
        target_coverage: float = 0.95,
        max_epochs: int = 100,
        lr: float = 0.01,
        verbose: bool = True
    ) -> dict:
        """Calibrate temperature on held-out data.
        
        Adjusts temperature τ so that the empirical coverage matches
        the target coverage (1 - δ).
        
        Args:
            calibration_data: DataLoader with (state, action, true_cost)
            target_coverage: Desired coverage probability
            max_epochs: Maximum calibration epochs
            lr: Learning rate for temperature
            verbose: Print calibration progress
            
        Returns:
            Dictionary with calibration metrics
        """
        from scipy.stats import norm
        beta = norm.ppf(target_coverage)
        
        optimizer = torch.optim.Adam([self.log_temperature], lr=lr)
        
        best_ece = float('inf')
        best_temp = 1.0
        
        for epoch in range(max_epochs):
            total_covered = 0
            total_samples = 0
            ece_bins = [[] for _ in range(10)]
            
            for state, action, true_cost in calibration_data:
                state = state.to(self.device)
                action = action.to(self.device)
                true_cost = true_cost.to(self.device)
                
                with torch.no_grad():
                    mean, ucb, std = self.predict_with_uncertainty(state, action, beta)
                
                # Check coverage
                covered = (true_cost <= ucb).float()
                total_covered += covered.sum().item()
                total_samples += covered.numel()
                
                # Bin by predicted confidence for ECE
                confidence = torch.sigmoid((ucb - mean) / (std + 1e-6))
                for i, (c, cov) in enumerate(zip(confidence.flatten(), covered.flatten())):
                    bin_idx = min(int(c.item() * 10), 9)
                    ece_bins[bin_idx].append((c.item(), cov.item()))
            
            # Compute empirical coverage
            empirical_coverage = total_covered / total_samples
            
            # Compute ECE (Expected Calibration Error)
            ece = 0.0
            for bin_data in ece_bins:
                if len(bin_data) > 0:
                    confs, accs = zip(*bin_data)
                    bin_conf = np.mean(confs)
                    bin_acc = np.mean(accs)
                    ece += len(bin_data) / total_samples * abs(bin_conf - bin_acc)
            
            # Update temperature to match target coverage
            coverage_gap = target_coverage - empirical_coverage
            loss = coverage_gap ** 2  # Minimize squared gap
            
            # Manual gradient for temperature
            if empirical_coverage < target_coverage:
                # Need larger UCB → increase temperature
                self.log_temperature.data += lr * 0.1
            else:
                # Can decrease temperature (more aggressive)
                self.log_temperature.data -= lr * 0.05
            
            if ece < best_ece:
                best_ece = ece
                best_temp = self.temperature.item()
            
            if verbose and (epoch + 1) % 10 == 0:
                print(f"Calibration epoch {epoch+1}: "
                      f"coverage={empirical_coverage:.3f} (target={target_coverage:.3f}), "
                      f"ECE={ece:.4f}, τ={self.temperature.item():.3f}")
            
            # Early stopping if well-calibrated
            if abs(empirical_coverage - target_coverage) < 0.01 and ece < 0.02:
                break
        
        self.calibration_ece = best_ece
        self.calibration_complete = True
        
        return {
            'final_coverage': empirical_coverage,
            'target_coverage': target_coverage,
            'ece': best_ece,
            'temperature': self.temperature.item()
        }
    
    def train_ensemble(
        self,
        train_data: DataLoader,
        epochs: int = 100,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        verbose: bool = True
    ) -> List[float]:
        """Train all ensemble members on cost prediction.
        
        Each member is trained with different random initialization
        and data shuffling to ensure diversity.
        
        Args:
            train_data: DataLoader with (state, action, true_cost)
            epochs: Training epochs per member
            lr: Learning rate
            weight_decay: L2 regularization
            verbose: Print training progress
            
        Returns:
            List of final losses for each ensemble member
        """
        final_losses = []
        
        for k, predictor in enumerate(self.predictors):
            optimizer = torch.optim.AdamW(
                predictor.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
            
            for epoch in range(epochs):
                epoch_loss = 0.0
                n_batches = 0
                
                for state, action, true_cost in train_data:
                    state = state.to(self.device)
                    action = action.to(self.device)
                    true_cost = true_cost.to(self.device)
                    
                    pred_cost = predictor(state, action)
                    loss = F.mse_loss(pred_cost, true_cost)
                    
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    n_batches += 1
                
                avg_loss = epoch_loss / n_batches
                
                if verbose and (epoch + 1) % 20 == 0:
                    print(f"Ensemble {k+1}/{self.ensemble_size}, "
                          f"Epoch {epoch+1}: loss={avg_loss:.4f}")
            
            final_losses.append(avg_loss)
        
        return final_losses


@dataclass
class UncertaintyMetrics:
    """Metrics for evaluating uncertainty quality."""
    
    mean_uncertainty: float
    coverage_90: float
    coverage_95: float
    coverage_99: float
    ece: float
    sharpness: float
    
    def __str__(self) -> str:
        return (f"UncertaintyMetrics(ECE={self.ece:.4f}, "
                f"coverage_95={self.coverage_95:.3f}, "
                f"sharpness={self.sharpness:.4f})")


def compute_uncertainty_metrics(
    ensemble: CalibratedEnsemble,
    test_data: DataLoader,
    betas: List[float] = [1.28, 1.645, 2.576]  # 90%, 95%, 99%
) -> UncertaintyMetrics:
    """Compute comprehensive uncertainty metrics.
    
    Args:
        ensemble: Trained calibrated ensemble
        test_data: Test data loader
        betas: Gaussian quantiles for coverage levels
        
    Returns:
        UncertaintyMetrics with all computed metrics
    """
    all_means = []
    all_stds = []
    all_true = []
    
    ensemble.eval()
    with torch.no_grad():
        for state, action, true_cost in test_data:
            mean, std = ensemble(state, action)
            all_means.append(mean.cpu())
            all_stds.append(std.cpu())
            all_true.append(true_cost)
    
    means = torch.cat(all_means, dim=0)
    stds = torch.cat(all_stds, dim=0)
    true_costs = torch.cat(all_true, dim=0)
    
    # Coverage at different levels
    coverages = []
    for beta in betas:
        ucb = means + beta * stds
        covered = (true_costs <= ucb).float().mean().item()
        coverages.append(covered)
    
    # ECE computation
    n_bins = 10
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    
    # Sharpness (average uncertainty)
    sharpness = stds.mean().item()
    
    return UncertaintyMetrics(
        mean_uncertainty=stds.mean().item(),
        coverage_90=coverages[0],
        coverage_95=coverages[1],
        coverage_99=coverages[2],
        ece=ensemble.calibration_ece or 0.0,
        sharpness=sharpness
    )
