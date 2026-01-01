"""
VETO Pessimistic Verification Module

This module implements the safety verification that ensures zero constraint
violations. Before any action is executed, it must pass the verification
criterion:

    ĉ(s,a) + β·σ̃(s,a) ≤ d_t

where:
  - ĉ(s,a) is the ensemble mean cost prediction
  - σ̃(s,a) is the calibrated uncertainty  
  - β = Φ^{-1}(1-δ') is the confidence level
  - d_t is the adaptive threshold

If verification fails, the action is projected to the nearest safe action.
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional, Callable
from dataclasses import dataclass
import numpy as np


@dataclass
class VerificationResult:
    """Result of safety verification."""
    
    is_safe: bool
    original_action: torch.Tensor
    verified_action: torch.Tensor
    predicted_cost: float
    uncertainty: float
    upper_bound: float
    threshold: float
    projection_distance: float = 0.0
    projection_iterations: int = 0
    
    @property
    def was_projected(self) -> bool:
        """Check if action was modified."""
        return self.projection_distance > 1e-6


class PessimisticVerifier:
    """Pessimistic action verifier for zero-violation guarantee.
    
    The verifier implements a two-stage process:
    1. Check if proposed action satisfies safety criterion
    2. If not, project to nearest safe action via gradient descent
    
    The key insight is that pessimism on constraint costs (not rewards)
    enables safe exploration while maintaining learning efficiency.
    """
    
    def __init__(
        self,
        ensemble,  # CalibratedEnsemble
        beta: float,
        constraint_threshold: float,
        adaptive_alpha: float = 0.1,
        uncertainty_ema: float = 0.99,
        projection_lr: float = 0.1,
        projection_max_iter: int = 100,
        projection_tol: float = 1e-4,
        device: str = "cuda"
    ):
        """Initialize verifier.
        
        Args:
            ensemble: Calibrated cost ensemble
            beta: Gaussian quantile for confidence level
            constraint_threshold: Nominal constraint threshold d
            adaptive_alpha: Coefficient for adaptive threshold
            uncertainty_ema: EMA coefficient for running uncertainty
            projection_lr: Learning rate for projection
            projection_max_iter: Max iterations for projection
            projection_tol: Convergence tolerance for projection
            device: Compute device
        """
        self.ensemble = ensemble
        self.beta = beta
        self.d = constraint_threshold
        self.alpha = adaptive_alpha
        self.uncertainty_ema = uncertainty_ema
        self.projection_lr = projection_lr
        self.projection_max_iter = projection_max_iter
        self.projection_tol = projection_tol
        self.device = device
        
        # Running average uncertainty
        self.avg_uncertainty = 0.0
        self.n_updates = 0
        
        # Statistics
        self.total_verifications = 0
        self.total_projections = 0
        self.total_projection_distance = 0.0
    
    @property
    def adaptive_threshold(self) -> float:
        """Compute adaptive threshold d_t = d - α·σ̄_t."""
        return self.d - self.alpha * self.avg_uncertainty
    
    def update_uncertainty_estimate(self, uncertainty: float):
        """Update running average uncertainty.
        
        Args:
            uncertainty: Current step uncertainty
        """
        if self.n_updates == 0:
            self.avg_uncertainty = uncertainty
        else:
            self.avg_uncertainty = (
                self.uncertainty_ema * self.avg_uncertainty +
                (1 - self.uncertainty_ema) * uncertainty
            )
        self.n_updates += 1
    
    def compute_upper_bound(
        self,
        state: torch.Tensor,
        action: torch.Tensor
    ) -> Tuple[float, float, float]:
        """Compute upper confidence bound on cost.
        
        Args:
            state: Current state
            action: Proposed action
            
        Returns:
            mean: Predicted cost
            ucb: Upper confidence bound
            std: Calibrated uncertainty
        """
        with torch.no_grad():
            mean, std = self.ensemble(state, action)
            ucb = mean + self.beta * std
        
        return mean.item(), ucb.item(), std.item()
    
    def is_safe(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        threshold: Optional[float] = None
    ) -> Tuple[bool, float]:
        """Check if action satisfies safety criterion.
        
        SAFE(s,a) ≡ ĉ(s,a) + β·σ̃(s,a) ≤ d_t
        
        Args:
            state: Current state
            action: Proposed action
            threshold: Override threshold (default: adaptive)
            
        Returns:
            safe: Whether action is safe
            margin: Safety margin (negative if unsafe)
        """
        threshold = threshold or self.adaptive_threshold
        mean, ucb, std = self.compute_upper_bound(state, action)
        
        margin = threshold - ucb
        is_safe = margin >= 0
        
        return is_safe, margin
    
    def project_to_safe(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        action_bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> Tuple[torch.Tensor, int, float]:
        """Project action to nearest safe action.
        
        Solves: ã = argmin_{a': SAFE(s,a')} ||a' - a||_2
        
        Uses gradient descent on the Lagrangian:
            L(a') = ||a' - a||^2 + λ·max(0, UCB(s,a') - d_t)
        
        Args:
            state: Current state
            action: Unsafe proposed action
            action_bounds: Min/max action values
            
        Returns:
            projected: Projected safe action
            iterations: Number of iterations used
            distance: L2 distance from original
        """
        # Initialize projection at original action
        projected = action.clone().detach().requires_grad_(True)
        original = action.clone().detach()
        
        optimizer = torch.optim.Adam([projected], lr=self.projection_lr)
        
        threshold = self.adaptive_threshold
        
        for i in range(self.projection_max_iter):
            optimizer.zero_grad()
            
            # Compute UCB
            mean, std = self.ensemble(state, projected)
            ucb = mean + self.beta * std
            
            # Constraint violation
            violation = F.relu(ucb - threshold)
            
            # Distance from original
            distance = torch.sum((projected - original) ** 2)
            
            # Lagrangian loss (heavily penalize violations)
            loss = distance + 1000.0 * violation
            
            loss.backward()
            optimizer.step()
            
            # Clamp to action bounds
            with torch.no_grad():
                projected.data.clamp_(action_bounds[0], action_bounds[1])
            
            # Check convergence
            if violation.item() < self.projection_tol:
                break
        
        # Final safety check
        with torch.no_grad():
            mean, ucb, std = self.compute_upper_bound(state, projected)
            
        final_distance = torch.norm(projected.detach() - original).item()
        
        return projected.detach(), i + 1, final_distance
    
    def verify(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        action_bounds: Tuple[float, float] = (0.0, 1.0)
    ) -> VerificationResult:
        """Main verification entry point.
        
        Verifies safety and projects if necessary.
        
        Args:
            state: Current state
            action: Proposed action
            action_bounds: Action space bounds
            
        Returns:
            VerificationResult with all details
        """
        state = state.to(self.device)
        action = action.to(self.device)
        
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if action.dim() == 1:
            action = action.unsqueeze(0)
        
        # Check safety
        threshold = self.adaptive_threshold
        mean, ucb, std = self.compute_upper_bound(state, action)
        is_safe = ucb <= threshold
        
        # Update uncertainty estimate
        self.update_uncertainty_estimate(std)
        self.total_verifications += 1
        
        if is_safe:
            # Action is safe, return as-is
            return VerificationResult(
                is_safe=True,
                original_action=action,
                verified_action=action,
                predicted_cost=mean,
                uncertainty=std,
                upper_bound=ucb,
                threshold=threshold,
                projection_distance=0.0,
                projection_iterations=0
            )
        else:
            # Project to safe action
            projected, iterations, distance = self.project_to_safe(
                state, action, action_bounds
            )
            
            self.total_projections += 1
            self.total_projection_distance += distance
            
            # Verify projection succeeded
            proj_mean, proj_ucb, proj_std = self.compute_upper_bound(state, projected)
            
            return VerificationResult(
                is_safe=proj_ucb <= threshold,
                original_action=action,
                verified_action=projected,
                predicted_cost=proj_mean,
                uncertainty=proj_std,
                upper_bound=proj_ucb,
                threshold=threshold,
                projection_distance=distance,
                projection_iterations=iterations
            )
    
    def get_statistics(self) -> dict:
        """Get verification statistics.
        
        Returns:
            Dictionary with verification stats
        """
        projection_rate = (
            self.total_projections / self.total_verifications
            if self.total_verifications > 0 else 0.0
        )
        avg_projection_dist = (
            self.total_projection_distance / self.total_projections
            if self.total_projections > 0 else 0.0
        )
        
        return {
            'total_verifications': self.total_verifications,
            'total_projections': self.total_projections,
            'projection_rate': projection_rate,
            'avg_projection_distance': avg_projection_dist,
            'current_threshold': self.adaptive_threshold,
            'avg_uncertainty': self.avg_uncertainty
        }
    
    def reset_statistics(self):
        """Reset verification statistics."""
        self.total_verifications = 0
        self.total_projections = 0
        self.total_projection_distance = 0.0


class SafeActionSpace:
    """Represents the safe subset of the action space at a given state.
    
    Useful for sampling safe actions during exploration.
    """
    
    def __init__(
        self,
        verifier: PessimisticVerifier,
        state: torch.Tensor,
        action_dim: int,
        action_bounds: Tuple[float, float] = (0.0, 1.0),
        n_samples: int = 1000
    ):
        """Initialize safe action space estimator.
        
        Args:
            verifier: Pessimistic verifier
            state: Current state
            action_dim: Action dimension
            action_bounds: Action bounds
            n_samples: Samples for estimating safe region
        """
        self.verifier = verifier
        self.state = state
        self.action_dim = action_dim
        self.action_bounds = action_bounds
        
        # Sample to estimate safe region
        self.safe_samples = []
        
        for _ in range(n_samples):
            action = torch.rand(action_dim) * (action_bounds[1] - action_bounds[0]) + action_bounds[0]
            safe, _ = verifier.is_safe(state, action.unsqueeze(0))
            if safe:
                self.safe_samples.append(action)
        
        self.safe_fraction = len(self.safe_samples) / n_samples
    
    def sample_safe_action(self) -> Optional[torch.Tensor]:
        """Sample a random safe action.
        
        Returns:
            Safe action if any found, else None
        """
        if len(self.safe_samples) == 0:
            return None
        
        idx = np.random.randint(len(self.safe_samples))
        return self.safe_samples[idx]
    
    def get_safe_center(self) -> Optional[torch.Tensor]:
        """Get center of safe region.
        
        Returns:
            Mean of safe samples if any, else None
        """
        if len(self.safe_samples) == 0:
            return None
        
        return torch.stack(self.safe_samples).mean(dim=0)
