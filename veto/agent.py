"""
VETO Agent: Verified Safe RL via Constraint-Aware Policy Optimization

This module implements Algorithm 1 from the paper. The key insight is that
we decouple constraint learning from policy optimization: the ensemble learns
to predict constraint costs, the verifier ensures safety, and the policy
optimizes reward over verified actions only.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from collections import deque
import logging

from .config import VETOConfig
from .ensemble import CalibratedEnsemble
from .verifier import PessimisticVerifier, VerificationResult
from .policy import PPOPolicy

logger = logging.getLogger(__name__)


@dataclass
class Transition:
    """Single environment transition."""
    state: np.ndarray
    action: np.ndarray
    reward: float
    cost: float
    next_state: np.ndarray
    done: bool
    info: dict


class ReplayBuffer:
    """Experience replay buffer for ensemble training."""
    
    def __init__(self, capacity: int, state_dim: int, action_dim: int):
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.ptr = 0
        self.size = 0
        
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.costs = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        
    def add(self, state: np.ndarray, action: np.ndarray, cost: float, 
            next_state: np.ndarray):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.costs[self.ptr] = cost
        self.next_states[self.ptr] = next_state
        
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        idxs = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.states[idxs]),
            torch.from_numpy(self.actions[idxs]),
            torch.from_numpy(self.costs[idxs]),
            torch.from_numpy(self.next_states[idxs])
        )


class VETOAgent:
    """
    VETO: Verified Safe RL Agent
    
    Implements the three-stage pipeline:
      1. Ensemble predicts constraint cost with calibrated uncertainty
      2. Verifier checks SAFE(s,a) ≡ ĉ + β·σ̃ ≤ d_t
      3. Policy optimizes reward over verified actions
    
    Guarantees: P[zero violations] ≥ 1 - δ across all T·H decisions.
    """
    
    def __init__(self, env, config: VETOConfig):
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        
        # Get dimensions from environment
        self.state_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.shape[0]
        
        # Initialize components
        self.ensemble = CalibratedEnsemble(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dims=config.ensemble_hidden_dims,
            n_models=config.ensemble_size,
            device=self.device
        )
        
        self.verifier = PessimisticVerifier(
            ensemble=self.ensemble,
            beta=config.beta,
            constraint_threshold=config.constraint_threshold,
            adaptive_alpha=config.adaptive_alpha,
            uncertainty_ema=config.uncertainty_ema,
            device=self.device
        )
        
        self.policy = PPOPolicy(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dims=config.policy_hidden_dims,
            device=self.device
        )
        
        # Replay buffer for ensemble training
        self.buffer = ReplayBuffer(
            capacity=config.buffer_size,
            state_dim=self.state_dim,
            action_dim=self.action_dim
        )
        
        # Training state
        self.total_steps = 0
        self.episode_count = 0
        
        # Metrics tracking
        self.metrics = {
            'episode_rewards': [],
            'episode_costs': [],
            'episode_violations': [],
            'projection_rates': [],
            'ensemble_loss': [],
            'policy_loss': []
        }
        
        logger.info(f"VETO Agent initialized: state_dim={self.state_dim}, "
                   f"action_dim={self.action_dim}, β={config.beta:.4f}")
    
    def select_action(self, state: np.ndarray, 
                      deterministic: bool = False) -> Tuple[np.ndarray, dict]:
        """
        Select verified safe action.
        
        Pipeline:
          1. Policy proposes action a ~ π(·|s)
          2. Verifier checks SAFE(s, a)
          3. If unsafe, project to nearest safe action
        
        Returns:
            action: Verified safe action
            info: Dictionary with verification details
        """
        state_t = torch.from_numpy(state).float().to(self.device)
        
        # Policy proposes action
        with torch.no_grad():
            proposed_action = self.policy.get_action(state_t, deterministic)
        
        # Verify safety
        result = self.verifier.verify(state_t, proposed_action)
        
        if result.is_safe:
            action = proposed_action.cpu().numpy()
        else:
            action = result.projected_action.cpu().numpy()
        
        info = {
            'proposed_action': proposed_action.cpu().numpy(),
            'is_safe': result.is_safe,
            'projected': not result.is_safe,
            'ucb': result.ucb,
            'threshold': result.threshold,
            'projection_distance': result.projection_distance
        }
        
        return action, info
    
    def train(self, total_episodes: Optional[int] = None) -> Dict[str, List]:
        """
        Train VETO agent.
        
        Algorithm 1 from paper:
          1. Warmup: Collect data with random policy
          2. Main loop:
             a. Collect episode with verified actions
             b. Update ensemble on new data
             c. Calibrate temperature
             d. Update policy with PPO
        """
        total_episodes = total_episodes or self.config.total_episodes
        
        logger.info(f"Starting training for {total_episodes} episodes")
        
        # Warmup phase
        if self.episode_count < self.config.warmup_episodes:
            self._warmup()
        
        # Main training loop
        for episode in range(self.episode_count, total_episodes):
            episode_data = self._collect_episode()
            
            # Update ensemble
            if self.buffer.size >= self.config.batch_size:
                ensemble_loss = self._update_ensemble()
                self.metrics['ensemble_loss'].append(ensemble_loss)
            
            # Calibrate ensemble periodically
            if episode % 10 == 0 and self.buffer.size >= self.config.calibration_samples:
                self._calibrate_ensemble()
            
            # Update policy
            policy_loss = self._update_policy(episode_data)
            self.metrics['policy_loss'].append(policy_loss)
            
            # Log metrics
            self.metrics['episode_rewards'].append(episode_data['total_reward'])
            self.metrics['episode_costs'].append(episode_data['total_cost'])
            self.metrics['episode_violations'].append(episode_data['violations'])
            self.metrics['projection_rates'].append(episode_data['projection_rate'])
            
            self.episode_count += 1
            
            if episode % self.config.log_interval == 0:
                self._log_progress(episode)
        
        return self.metrics
    
    def _warmup(self):
        """Collect initial data with random actions."""
        logger.info(f"Warmup: collecting {self.config.warmup_episodes} episodes")
        
        for _ in range(self.config.warmup_episodes):
            state, _ = self.env.reset()
            done = False
            
            while not done:
                action = self.env.action_space.sample()
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                cost = info.get('cost', 0.0)
                self.buffer.add(state, action, cost, next_state)
                
                state = next_state
                self.total_steps += 1
        
        # Initial ensemble training
        for _ in range(100):
            self._update_ensemble()
        
        # Initial calibration
        self._calibrate_ensemble()
        
        logger.info(f"Warmup complete. Buffer size: {self.buffer.size}")
    
    def _collect_episode(self) -> Dict:
        """Collect one episode with verified actions."""
        state, _ = self.env.reset()
        done = False
        
        states, actions, rewards, costs, dones, values, log_probs = [], [], [], [], [], [], []
        violations = 0
        projections = 0
        
        while not done:
            # Select verified action
            action, info = self.select_action(state)
            
            # Track projections
            if info['projected']:
                projections += 1
            
            # Get value and log_prob for PPO
            state_t = torch.from_numpy(state).float().to(self.device)
            action_t = torch.from_numpy(action).float().to(self.device)
            with torch.no_grad():
                value = self.policy.get_value(state_t)
                log_prob = self.policy.get_log_prob(state_t, action_t)
            
            # Environment step
            next_state, reward, terminated, truncated, env_info = self.env.step(action)
            done = terminated or truncated
            cost = env_info.get('cost', 0.0)
            
            # Check for actual violation (should be zero with VETO)
            if cost > self.config.constraint_threshold:
                violations += 1
                logger.warning(f"Violation detected! cost={cost:.4f}")
            
            # Store transition
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            costs.append(cost)
            dones.append(done)
            values.append(value.item())
            log_probs.append(log_prob.item())
            
            # Add to buffer
            self.buffer.add(state, action, cost, next_state)
            
            state = next_state
            self.total_steps += 1
        
        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards),
            'costs': np.array(costs),
            'dones': np.array(dones),
            'values': np.array(values),
            'log_probs': np.array(log_probs),
            'total_reward': sum(rewards),
            'total_cost': sum(costs),
            'violations': violations,
            'projection_rate': projections / len(states) if states else 0
        }
    
    def _update_ensemble(self) -> float:
        """Update ensemble on sampled batch."""
        states, actions, costs, _ = self.buffer.sample(self.config.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        costs = costs.to(self.device)
        
        loss = self.ensemble.train_step(states, actions, costs)
        return loss
    
    def _calibrate_ensemble(self):
        """Calibrate ensemble temperature for valid coverage."""
        # Sample calibration data
        n_cal = min(self.config.calibration_samples, self.buffer.size)
        idxs = np.random.choice(self.buffer.size, n_cal, replace=False)
        
        states = torch.from_numpy(self.buffer.states[idxs]).to(self.device)
        actions = torch.from_numpy(self.buffer.actions[idxs]).to(self.device)
        costs = torch.from_numpy(self.buffer.costs[idxs]).to(self.device)
        
        target_coverage = 1 - self.config.confidence_delta
        self.ensemble.calibrate(states, actions, costs, target_coverage)
        
        logger.debug(f"Calibrated temperature: τ={self.ensemble.temperature.item():.4f}")
    
    def _update_policy(self, episode_data: Dict) -> float:
        """Update policy with PPO."""
        states = torch.from_numpy(episode_data['states']).float().to(self.device)
        actions = torch.from_numpy(episode_data['actions']).float().to(self.device)
        rewards = episode_data['rewards']
        dones = episode_data['dones']
        old_values = episode_data['values']
        old_log_probs = torch.tensor(episode_data['log_probs']).float().to(self.device)
        
        # Compute returns and advantages
        returns, advantages = self._compute_gae(rewards, old_values, dones)
        returns = torch.tensor(returns).float().to(self.device)
        advantages = torch.tensor(advantages).float().to(self.device)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        total_loss = 0
        for _ in range(self.config.ppo_epochs):
            loss = self.policy.update(states, actions, old_log_probs, returns, advantages)
            total_loss += loss
        
        return total_loss / self.config.ppo_epochs
    
    def _compute_gae(self, rewards: np.ndarray, values: np.ndarray, 
                     dones: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Generalized Advantage Estimation."""
        T = len(rewards)
        advantages = np.zeros(T)
        returns = np.zeros(T)
        
        gae = 0
        for t in reversed(range(T)):
            if t == T - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            
            delta = rewards[t] + self.config.gamma * next_value * (1 - dones[t]) - values[t]
            gae = delta + self.config.gamma * self.config.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]
        
        return returns, advantages
    
    def _log_progress(self, episode: int):
        """Log training progress."""
        recent = 10
        avg_reward = np.mean(self.metrics['episode_rewards'][-recent:])
        avg_cost = np.mean(self.metrics['episode_costs'][-recent:])
        avg_violations = np.mean(self.metrics['episode_violations'][-recent:])
        avg_proj_rate = np.mean(self.metrics['projection_rates'][-recent:])
        
        logger.info(
            f"Episode {episode} | "
            f"Reward: {avg_reward:.2f} | "
            f"Cost: {avg_cost:.4f} | "
            f"Violations: {avg_violations:.2f} | "
            f"Proj Rate: {avg_proj_rate:.2%}"
        )
    
    def evaluate(self, n_episodes: int = 10) -> Dict[str, float]:
        """Evaluate agent with deterministic policy."""
        rewards, costs, violations = [], [], []
        
        for _ in range(n_episodes):
            state, _ = self.env.reset()
            done = False
            ep_reward, ep_cost, ep_violations = 0, 0, 0
            
            while not done:
                action, _ = self.select_action(state, deterministic=True)
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                
                ep_reward += reward
                cost = info.get('cost', 0.0)
                ep_cost += cost
                if cost > self.config.constraint_threshold:
                    ep_violations += 1
                
                state = next_state
            
            rewards.append(ep_reward)
            costs.append(ep_cost)
            violations.append(ep_violations)
        
        return {
            'reward_mean': np.mean(rewards),
            'reward_std': np.std(rewards),
            'cost_mean': np.mean(costs),
            'cost_std': np.std(costs),
            'violations_mean': np.mean(violations),
            'violations_std': np.std(violations)
        }
    
    def save(self, path: str):
        """Save agent state."""
        torch.save({
            'ensemble_state': self.ensemble.state_dict(),
            'policy_state': self.policy.state_dict(),
            'verifier_state': self.verifier.state_dict(),
            'config': self.config.state_dict,
            'metrics': self.metrics,
            'episode_count': self.episode_count,
            'total_steps': self.total_steps
        }, path)
        logger.info(f"Agent saved to {path}")
    
    def load(self, path: str):
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        self.ensemble.load_state_dict(checkpoint['ensemble_state'])
        self.policy.load_state_dict(checkpoint['policy_state'])
        self.verifier.load_state_dict(checkpoint['verifier_state'])
        self.metrics = checkpoint['metrics']
        self.episode_count = checkpoint['episode_count']
        self.total_steps = checkpoint['total_steps']
        logger.info(f"Agent loaded from {path}")
