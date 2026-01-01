"""
Wireless Network Resource Allocation Environment

Implements the wireless network case study from the paper. The agent allocates
power and resource blocks to users while respecting interference constraints.

Reward: Sum-rate (Shannon capacity)
Constraint: Interference at each base station must not exceed threshold
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class WirelessConfig:
    """Wireless environment configuration."""
    n_users: int = 20
    n_base_stations: int = 4
    n_resource_blocks: int = 50
    path_loss_exponent: float = 3.5
    noise_power_dbm: float = -100.0
    max_power_dbm: float = 23.0
    interference_threshold: float = 1.0
    episode_length: int = 200
    

class WirelessNetworkEnv(gym.Env):
    """
    Wireless Network Resource Allocation Environment
    
    State: Channel state information (CSI), queue lengths, interference levels
    Action: Power allocation and resource block assignment
    Reward: Sum-rate (Shannon capacity)
    Constraint: Interference at base stations ≤ threshold
    
    This environment models a multi-cell OFDMA network where users are served
    by base stations. The agent must allocate power and frequency resources
    to maximize throughput while limiting cross-cell interference.
    """
    
    metadata = {'render_modes': ['human']}
    
    def __init__(self, config: Optional[WirelessConfig] = None, **kwargs):
        super().__init__()
        
        self.config = config or WirelessConfig(**kwargs)
        
        self.n_users = self.config.n_users
        self.n_bs = self.config.n_base_stations
        self.n_rb = self.config.n_resource_blocks
        
        # Derived parameters
        self.noise_power = 10 ** (self.config.noise_power_dbm / 10) / 1000  # Watts
        self.max_power = 10 ** (self.config.max_power_dbm / 10) / 1000  # Watts
        
        # State dimension: CSI (N×M×B) + queues (N) + interference (M)
        self.state_dim = self.n_users * self.n_bs * self.n_rb + self.n_users + self.n_bs
        
        # Action dimension: power allocation for each user-RB pair
        self.action_dim = self.n_users * self.n_rb
        
        # Spaces
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.action_dim,), dtype=np.float32
        )
        
        # Internal state
        self.channel_gains = None
        self.queue_lengths = None
        self.user_positions = None
        self.bs_positions = None
        self.step_count = 0
        
        # User-BS assignment (each user assigned to nearest BS)
        self.user_to_bs = None
        
    def reset(self, seed: Optional[int] = None, 
              options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        
        self.step_count = 0
        
        # Generate BS positions (fixed)
        self.bs_positions = self._generate_bs_positions()
        
        # Generate user positions (random)
        self.user_positions = self._generate_user_positions()
        
        # Assign users to nearest BS
        self.user_to_bs = self._assign_users_to_bs()
        
        # Generate channel gains
        self.channel_gains = self._generate_channel_gains()
        
        # Initialize queues
        self.queue_lengths = np.random.exponential(5.0, size=self.n_users)
        
        return self._get_observation(), {}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        self.step_count += 1
        
        # Reshape action to power allocation matrix [N, B]
        power_alloc = action.reshape(self.n_users, self.n_rb) * self.max_power
        
        # Compute SINR and rate for each user
        sinr = self._compute_sinr(power_alloc)
        rates = np.log2(1 + sinr)  # Shannon capacity
        
        # Compute interference at each BS
        interference = self._compute_interference(power_alloc)
        
        # Reward: sum rate
        reward = np.sum(rates)
        
        # Constraint cost: normalized max interference
        max_interference = np.max(interference)
        cost = max_interference / self.config.interference_threshold
        
        # Update queues
        self.queue_lengths = np.maximum(0, self.queue_lengths - rates.sum(axis=1))
        self.queue_lengths += np.random.poisson(3.0, size=self.n_users)
        
        # Update channel (slow fading)
        self.channel_gains = self._update_channel()
        
        # Check termination
        terminated = False
        truncated = self.step_count >= self.config.episode_length
        
        info = {
            'cost': cost,
            'interference': interference,
            'rates': rates,
            'sinr': sinr,
            'queue_lengths': self.queue_lengths.copy()
        }
        
        return self._get_observation(), reward, terminated, truncated, info
    
    def _generate_bs_positions(self) -> np.ndarray:
        """Generate base station positions in a grid."""
        n_side = int(np.ceil(np.sqrt(self.n_bs)))
        positions = []
        for i in range(self.n_bs):
            x = (i % n_side + 0.5) * 1000 / n_side
            y = (i // n_side + 0.5) * 1000 / n_side
            positions.append([x, y])
        return np.array(positions)
    
    def _generate_user_positions(self) -> np.ndarray:
        """Generate random user positions."""
        return np.random.uniform(0, 1000, size=(self.n_users, 2))
    
    def _assign_users_to_bs(self) -> np.ndarray:
        """Assign each user to nearest base station."""
        assignments = np.zeros(self.n_users, dtype=int)
        for u in range(self.n_users):
            distances = np.linalg.norm(self.bs_positions - self.user_positions[u], axis=1)
            assignments[u] = np.argmin(distances)
        return assignments
    
    def _generate_channel_gains(self) -> np.ndarray:
        """Generate channel gains based on path loss and fading."""
        gains = np.zeros((self.n_users, self.n_bs, self.n_rb))
        
        for u in range(self.n_users):
            for m in range(self.n_bs):
                distance = np.linalg.norm(
                    self.user_positions[u] - self.bs_positions[m]
                )
                distance = max(distance, 10)  # Minimum distance
                
                # Path loss (dB)
                path_loss_db = 128.1 + 37.6 * np.log10(distance / 1000)
                path_loss = 10 ** (-path_loss_db / 10)
                
                # Rayleigh fading per RB
                fading = np.abs(
                    np.random.randn(self.n_rb) + 1j * np.random.randn(self.n_rb)
                ) ** 2 / 2
                
                gains[u, m, :] = path_loss * fading
        
        return gains
    
    def _update_channel(self) -> np.ndarray:
        """Update channel with temporal correlation."""
        correlation = 0.9
        new_fading = np.abs(
            np.random.randn(self.n_users, self.n_bs, self.n_rb) + 
            1j * np.random.randn(self.n_users, self.n_bs, self.n_rb)
        ) ** 2 / 2
        
        # Correlated update
        old_sqrt = np.sqrt(self.channel_gains)
        new_sqrt = np.sqrt(new_fading)
        updated = (correlation * old_sqrt + np.sqrt(1 - correlation**2) * new_sqrt) ** 2
        
        return updated
    
    def _compute_sinr(self, power_alloc: np.ndarray) -> np.ndarray:
        """Compute SINR for each user on each RB."""
        sinr = np.zeros((self.n_users, self.n_rb))
        
        for u in range(self.n_users):
            serving_bs = self.user_to_bs[u]
            
            for b in range(self.n_rb):
                # Signal power
                signal = power_alloc[u, b] * self.channel_gains[u, serving_bs, b]
                
                # Interference from other users on same RB
                interference = 0
                for other_u in range(self.n_users):
                    if other_u != u:
                        other_bs = self.user_to_bs[other_u]
                        # Interference if same RB used
                        interference += power_alloc[other_u, b] * self.channel_gains[u, other_bs, b]
                
                sinr[u, b] = signal / (interference + self.noise_power)
        
        return sinr
    
    def _compute_interference(self, power_alloc: np.ndarray) -> np.ndarray:
        """Compute total interference at each base station."""
        interference = np.zeros(self.n_bs)
        
        for m in range(self.n_bs):
            for u in range(self.n_users):
                if self.user_to_bs[u] != m:  # Cross-cell interference
                    for b in range(self.n_rb):
                        interference[m] += power_alloc[u, b] * self.channel_gains[u, m, b]
        
        return interference
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation vector."""
        obs = []
        
        # Flattened CSI
        obs.append(self.channel_gains.flatten())
        
        # Normalized queue lengths
        obs.append(self.queue_lengths / 100.0)
        
        # Previous interference (zeros at reset)
        obs.append(np.zeros(self.n_bs))
        
        return np.concatenate(obs).astype(np.float32)
    
    def render(self, mode='human'):
        """Render environment state."""
        print(f"Step: {self.step_count}")
        print(f"Queue lengths: {self.queue_lengths.mean():.2f} (avg)")
        print(f"Channel gains: {self.channel_gains.mean():.6f} (avg)")


def make_wireless_env(n_users: int = 20, n_base_stations: int = 4, 
                      n_resource_blocks: int = 50, **kwargs) -> WirelessNetworkEnv:
    """Factory function for creating wireless environment."""
    config = WirelessConfig(
        n_users=n_users,
        n_base_stations=n_base_stations,
        n_resource_blocks=n_resource_blocks,
        **kwargs
    )
    return WirelessNetworkEnv(config)
