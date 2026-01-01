"""
VETO Configuration Module

Defines all hyperparameters and configuration options for the VETO framework.
"""

from dataclasses import dataclass, field
from typing import List, Optional
import torch


@dataclass
class VETOConfig:
    """Configuration for VETO agent.
    
    The key hyperparameters are:
      - ensemble_size (K): Number of cost predictor networks
      - confidence_delta (δ): Failure probability for safety guarantee
      - constraint_threshold (d): Maximum allowable constraint cost
      - adaptive_alpha (α): Conservatism coefficient for adaptive threshold
    
    With these settings, VETO guarantees P[zero violations] ≥ 1 - δ.
    """
    
    # Ensemble configuration
    ensemble_size: int = 5
    ensemble_hidden_dims: List[int] = field(default_factory=lambda: [256, 256, 256])
    ensemble_lr: float = 1e-3
    ensemble_weight_decay: float = 1e-4
    
    # Calibration
    calibration_samples: int = 5000
    temperature_init: float = 1.0
    temperature_lr: float = 0.01
    
    # Verification
    confidence_delta: float = 0.05  # P[violation] ≤ δ
    constraint_threshold: float = 1.0  # d
    adaptive_alpha: float = 0.1  # α for adaptive threshold
    uncertainty_ema: float = 0.99  # γ_σ for running average
    
    # Policy (PPO)
    policy_hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    policy_lr: float = 3e-4
    critic_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip: float = 0.2
    ppo_epochs: int = 10
    batch_size: int = 128
    
    # Training
    total_episodes: int = 500
    episode_horizon: int = 200
    buffer_size: int = 100000
    warmup_episodes: int = 10
    
    # Projection
    projection_max_iter: int = 100
    projection_lr: float = 0.1
    projection_tol: float = 1e-4
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Logging
    log_interval: int = 10
    save_interval: int = 50
    eval_episodes: int = 10
    
    # Random seed
    seed: Optional[int] = None
    
    def __post_init__(self):
        """Compute derived quantities."""
        # β = Φ^{-1}(1 - δ') where δ' = δ / (T * H)
        from scipy.stats import norm
        total_steps = self.total_episodes * self.episode_horizon
        delta_prime = self.confidence_delta / total_steps
        self.beta = norm.ppf(1 - delta_prime)
        
    @property
    def state_dict(self) -> dict:
        """Return config as dictionary for serialization."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
    
    @classmethod
    def from_dict(cls, d: dict) -> 'VETOConfig':
        """Create config from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass  
class WirelessEnvConfig:
    """Configuration for wireless network environment."""
    
    n_users: int = 20
    n_base_stations: int = 4
    n_resource_blocks: int = 50
    
    # Channel parameters
    path_loss_exponent: float = 3.5
    noise_power_dbm: float = -100.0
    max_power_dbm: float = 23.0
    
    # Constraint
    interference_threshold: float = 1.0  # Normalized
    
    # State space
    include_csi: bool = True
    include_queue: bool = True
    include_interference: bool = True
    
    @property
    def state_dim(self) -> int:
        """Compute state dimension."""
        dim = 0
        if self.include_csi:
            dim += self.n_users * self.n_base_stations * self.n_resource_blocks
        if self.include_queue:
            dim += self.n_users
        if self.include_interference:
            dim += self.n_base_stations
        return dim
    
    @property
    def action_dim(self) -> int:
        """Compute action dimension."""
        return self.n_users * self.n_resource_blocks
