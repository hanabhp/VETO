"""
VETO Policy Networks

This module implements the actor-critic policy networks used by VETO.
The policy is trained with PPO, but actions are verified before execution.

Key design choice: The policy network is unaware of constraints. It simply
maximizes reward. The verifier ensures that only safe actions are executed,
and the policy learns from verified actions (not proposed ones).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from typing import Tuple, List, Optional


class ActorNetwork(nn.Module):
    """Gaussian policy network.
    
    Outputs mean and log_std for a diagonal Gaussian over actions.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        log_std_min: float = -20.0,
        log_std_max: float = 2.0
    ):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        
        # Shared feature extractor
        layers = []
        in_dim = state_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU()
            ])
            in_dim = h_dim
        self.features = nn.Sequential(*layers)
        
        # Mean head
        self.mean_head = nn.Linear(in_dim, action_dim)
        
        # Log std head
        self.log_std_head = nn.Linear(in_dim, action_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize with small weights for stable initial behavior."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)
                nn.init.zeros_(m.bias)
        
        # Smaller initialization for output heads
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            state: [batch, state_dim]
            
        Returns:
            mean: [batch, action_dim]
            log_std: [batch, action_dim]
        """
        features = self.features(state)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std
    
    def get_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action from policy.
        
        Args:
            state: Current state
            deterministic: If True, return mean action
            
        Returns:
            action: Sampled action (clamped to [0, 1])
            log_prob: Log probability of action
        """
        mean, log_std = self.forward(state)
        std = torch.exp(log_std)
        
        if deterministic:
            action = mean
            log_prob = torch.zeros(state.shape[0], device=state.device)
        else:
            dist = Normal(mean, std)
            action = dist.rsample()  # Reparameterized sample
            log_prob = dist.log_prob(action).sum(dim=-1)
        
        # Squash to [0, 1] using sigmoid
        action = torch.sigmoid(action)
        
        return action, log_prob
    
    def evaluate_actions(
        self,
        states: torch.Tensor,
        actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log probability and entropy of actions.
        
        Args:
            states: Batch of states
            actions: Batch of actions
            
        Returns:
            log_probs: Log probabilities
            entropy: Policy entropy
        """
        mean, log_std = self.forward(states)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        
        # Inverse sigmoid to get pre-squash actions
        actions_presquash = torch.logit(actions.clamp(1e-6, 1 - 1e-6))
        
        log_probs = dist.log_prob(actions_presquash).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return log_probs, entropy


class CriticNetwork(nn.Module):
    """Value function network."""
    
    def __init__(
        self,
        state_dim: int,
        hidden_dims: List[int] = [256, 256]
    ):
        super().__init__()
        
        layers = []
        in_dim = state_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.ReLU()
            ])
            in_dim = h_dim
        
        layers.append(nn.Linear(in_dim, 1))
        
        self.net = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            state: [batch, state_dim]
            
        Returns:
            value: [batch, 1]
        """
        return self.net(state)


class PPOPolicy:
    """PPO policy with actor-critic architecture.
    
    Standard PPO implementation. The key difference in VETO is that
    actions are verified before environment execution, and the policy
    is updated using verified (not proposed) actions.
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_dims: List[int] = [256, 256],
        actor_lr: float = 3e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        ppo_epochs: int = 10,
        batch_size: int = 128,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str = "cuda"
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.ppo_epochs = ppo_epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.device = device
        
        # Networks
        self.actor = ActorNetwork(state_dim, action_dim, hidden_dims).to(device)
        self.critic = CriticNetwork(state_dim, hidden_dims).to(device)
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)
    
    def select_action(
        self,
        state: torch.Tensor,
        deterministic: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select action given state.
        
        Args:
            state: Current state
            deterministic: If True, return mean action
            
        Returns:
            action: Selected action
            log_prob: Log probability
            value: State value estimate
        """
        state = state.to(self.device)
        if state.dim() == 1:
            state = state.unsqueeze(0)
        
        with torch.no_grad():
            action, log_prob = self.actor.get_action(state, deterministic)
            value = self.critic(state)
        
        return action.squeeze(0), log_prob.squeeze(0), value.squeeze(0)
    
    def compute_gae(
        self,
        rewards: List[float],
        values: List[torch.Tensor],
        dones: List[bool],
        next_value: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation.
        
        Args:
            rewards: List of rewards
            values: List of value estimates
            dones: List of done flags
            next_value: Value of final next state
            
        Returns:
            advantages: GAE advantages
            returns: Discounted returns
        """
        advantages = []
        returns = []
        gae = 0.0
        
        values = [v.item() if isinstance(v, torch.Tensor) else v for v in values]
        values.append(next_value.item() if isinstance(next_value, torch.Tensor) else next_value)
        
        for t in reversed(range(len(rewards))):
            if dones[t]:
                delta = rewards[t] - values[t]
                gae = delta
            else:
                delta = rewards[t] + self.gamma * values[t + 1] - values[t]
                gae = delta + self.gamma * self.gae_lambda * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
        
        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        return advantages, returns
    
    def update(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        returns: torch.Tensor
    ) -> dict:
        """PPO update step.
        
        Args:
            states: Batch of states
            actions: Batch of actions (verified!)
            old_log_probs: Log probs from data collection
            advantages: GAE advantages
            returns: Discounted returns
            
        Returns:
            Dictionary with training metrics
        """
        states = states.to(self.device)
        actions = actions.to(self.device)
        old_log_probs = old_log_probs.to(self.device)
        advantages = advantages.to(self.device)
        returns = returns.to(self.device)
        
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_entropy = 0.0
        n_updates = 0
        
        dataset_size = states.shape[0]
        
        for _ in range(self.ppo_epochs):
            # Shuffle data
            indices = torch.randperm(dataset_size)
            
            for start in range(0, dataset_size, self.batch_size):
                end = min(start + self.batch_size, dataset_size)
                batch_indices = indices[start:end]
                
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Actor loss
                new_log_probs, entropy = self.actor.evaluate_actions(
                    batch_states, batch_actions
                )
                
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(
                    ratio, 1 - self.clip_ratio, 1 + self.clip_ratio
                ) * batch_advantages
                
                actor_loss = -torch.min(surr1, surr2).mean()
                entropy_loss = -entropy.mean()
                
                # Critic loss
                values = self.critic(batch_states).squeeze(-1)
                critic_loss = F.mse_loss(values, batch_returns)
                
                # Total loss
                loss = (
                    actor_loss +
                    self.value_coef * critic_loss +
                    self.entropy_coef * entropy_loss
                )
                
                # Update actor
                self.actor_optimizer.zero_grad()
                self.critic_optimizer.zero_grad()
                loss.backward()
                
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                
                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.mean().item()
                n_updates += 1
        
        return {
            'actor_loss': total_actor_loss / n_updates,
            'critic_loss': total_critic_loss / n_updates,
            'entropy': total_entropy / n_updates
        }
    
    def save(self, path: str):
        """Save policy checkpoint."""
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict()
        }, path)
    
    def load(self, path: str):
        """Load policy checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state_dict'])
        self.critic.load_state_dict(checkpoint['critic_state_dict'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
