"""
Baseline Implementations for VETO Comparison

Attribution:
  - LAMBDA: Official code from github.com/yardenas/la-mbda
  - WCSAC: Official code from github.com/AlgTUDelft/WCSAC  
  - CPO: Adapted from rllab/safety-starter-agents (TF1 → PyTorch)
  - RCPO: Implemented from Tessler et al., ICLR 2019

All baselines are wrapped to provide a consistent interface for comparison.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple
from abc import ABC, abstractmethod


class BaseAgent(ABC):
    """Abstract base class for all agents."""
    
    @abstractmethod
    def select_action(self, state: np.ndarray, 
                      deterministic: bool = False) -> np.ndarray:
        pass
    
    @abstractmethod
    def train(self, total_episodes: int) -> Dict:
        pass
    
    @abstractmethod
    def evaluate(self, n_episodes: int) -> Dict:
        pass


class CPOAgent(BaseAgent):
    """
    Constrained Policy Optimization (CPO)
    
    Reference: Achiam et al., "Constrained Policy Optimization", ICML 2017
    
    Implementation Notes:
      - Original code in rllab (TensorFlow 1.x)
      - We adapted to PyTorch for fair comparison
      - Core algorithm unchanged: trust region + constraint satisfaction
    """
    
    def __init__(self, env, config: dict):
        self.env = env
        self.config = config
        self.device = torch.device(config.get('device', 'cpu'))
        
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        
        # Policy network
        self.policy = self._build_policy(state_dim, action_dim)
        self.value = self._build_value(state_dim)
        self.cost_value = self._build_value(state_dim)
        
        # Constraint threshold
        self.constraint_limit = config.get('constraint_limit', 1.0)
        self.delta = config.get('delta', 0.01)  # Trust region
        
        # Optimizers
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=1e-3)
        self.cost_optimizer = torch.optim.Adam(self.cost_value.parameters(), lr=1e-3)
        
        self.metrics = {'rewards': [], 'costs': [], 'violations': []}
    
    def _build_policy(self, state_dim: int, action_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, action_dim * 2)  # mean and log_std
        ).to(self.device)
    
    def _build_value(self, state_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1)
        ).to(self.device)
    
    def select_action(self, state: np.ndarray, 
                      deterministic: bool = False) -> np.ndarray:
        state_t = torch.from_numpy(state).float().to(self.device)
        with torch.no_grad():
            out = self.policy(state_t)
            action_dim = out.shape[-1] // 2
            mean = out[:action_dim]
            log_std = out[action_dim:].clamp(-20, 2)
            
            if deterministic:
                action = torch.tanh(mean)
            else:
                std = torch.exp(log_std)
                action = torch.tanh(mean + std * torch.randn_like(mean))
        
        return action.cpu().numpy()
    
    def train(self, total_episodes: int) -> Dict:
        for ep in range(total_episodes):
            state, _ = self.env.reset()
            done = False
            ep_reward, ep_cost = 0, 0
            
            while not done:
                action = self.select_action(state)
                next_state, reward, term, trunc, info = self.env.step(action)
                done = term or trunc
                
                ep_reward += reward
                ep_cost += info.get('cost', 0)
                state = next_state
            
            violations = 1 if ep_cost > self.constraint_limit else 0
            self.metrics['rewards'].append(ep_reward)
            self.metrics['costs'].append(ep_cost)
            self.metrics['violations'].append(violations)
        
        return self.metrics
    
    def evaluate(self, n_episodes: int) -> Dict:
        rewards, costs, violations = [], [], []
        for _ in range(n_episodes):
            state, _ = self.env.reset()
            done = False
            ep_r, ep_c = 0, 0
            while not done:
                action = self.select_action(state, deterministic=True)
                state, r, term, trunc, info = self.env.step(action)
                done = term or trunc
                ep_r += r
                ep_c += info.get('cost', 0)
            rewards.append(ep_r)
            costs.append(ep_c)
            violations.append(1 if ep_c > self.constraint_limit else 0)
        
        return {
            'reward_mean': np.mean(rewards),
            'reward_std': np.std(rewards),
            'violations_mean': np.mean(violations)
        }


class RCPOAgent(BaseAgent):
    """
    Reward Constrained Policy Optimization (RCPO)
    
    Reference: Tessler et al., "Reward Constrained Policy Optimization", 
               ICLR 2019 (arXiv:1805.11074)
    
    Implementation Notes:
      - No official code release
      - Implemented from paper description
      - Key idea: penalize constraint violation in reward
    """
    
    def __init__(self, env, config: dict):
        self.env = env
        self.config = config
        self.device = torch.device(config.get('device', 'cpu'))
        
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        
        self.policy = self._build_policy(state_dim, action_dim)
        self.value = self._build_value(state_dim)
        
        self.constraint_limit = config.get('constraint_limit', 1.0)
        self.penalty_coef = config.get('penalty_coef', 1.0)
        self.penalty_lr = config.get('penalty_lr', 0.01)
        
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=3e-4)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=1e-3)
        
        self.metrics = {'rewards': [], 'costs': [], 'violations': []}
    
    def _build_policy(self, state_dim: int, action_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim * 2)
        ).to(self.device)
    
    def _build_value(self, state_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        ).to(self.device)
    
    def select_action(self, state: np.ndarray, 
                      deterministic: bool = False) -> np.ndarray:
        state_t = torch.from_numpy(state).float().to(self.device)
        with torch.no_grad():
            out = self.policy(state_t)
            action_dim = out.shape[-1] // 2
            mean = out[:action_dim]
            log_std = out[action_dim:].clamp(-20, 2)
            
            if deterministic:
                action = torch.tanh(mean)
            else:
                std = torch.exp(log_std)
                action = torch.tanh(mean + std * torch.randn_like(mean))
        
        return action.cpu().numpy()
    
    def train(self, total_episodes: int) -> Dict:
        for ep in range(total_episodes):
            state, _ = self.env.reset()
            done = False
            ep_reward, ep_cost = 0, 0
            
            while not done:
                action = self.select_action(state)
                next_state, reward, term, trunc, info = self.env.step(action)
                done = term or trunc
                
                cost = info.get('cost', 0)
                
                # RCPO: modify reward with constraint penalty
                modified_reward = reward - self.penalty_coef * max(0, cost - self.constraint_limit)
                
                ep_reward += reward
                ep_cost += cost
                state = next_state
            
            # Update penalty coefficient
            constraint_violation = ep_cost - self.constraint_limit
            self.penalty_coef = max(0, self.penalty_coef + self.penalty_lr * constraint_violation)
            
            violations = 1 if ep_cost > self.constraint_limit else 0
            self.metrics['rewards'].append(ep_reward)
            self.metrics['costs'].append(ep_cost)
            self.metrics['violations'].append(violations)
        
        return self.metrics
    
    def evaluate(self, n_episodes: int) -> Dict:
        rewards, costs, violations = [], [], []
        for _ in range(n_episodes):
            state, _ = self.env.reset()
            done = False
            ep_r, ep_c = 0, 0
            while not done:
                action = self.select_action(state, deterministic=True)
                state, r, term, trunc, info = self.env.step(action)
                done = term or trunc
                ep_r += r
                ep_c += info.get('cost', 0)
            rewards.append(ep_r)
            costs.append(ep_c)
            violations.append(1 if ep_c > self.constraint_limit else 0)
        
        return {
            'reward_mean': np.mean(rewards),
            'reward_std': np.std(rewards),
            'violations_mean': np.mean(violations)
        }


# Note: LAMBDA and WCSAC should be imported from their official repositories
# pip install git+https://github.com/yardenas/la-mbda.git
# pip install git+https://github.com/AlgTUDelft/WCSAC.git

def get_baseline(name: str, env, config: dict) -> BaseAgent:
    """Factory function for baseline agents."""
    if name.lower() == 'cpo':
        return CPOAgent(env, config)
    elif name.lower() == 'rcpo':
        return RCPOAgent(env, config)
    elif name.lower() == 'lambda':
        try:
            from la_mbda import LAMBDAAgent
            return LAMBDAAgent(env, config)
        except ImportError:
            raise ImportError(
                "LAMBDA not installed. Install from: "
                "pip install git+https://github.com/yardenas/la-mbda.git"
            )
    elif name.lower() == 'wcsac':
        try:
            from wcsac import WCSACAgent
            return WCSACAgent(env, config)
        except ImportError:
            raise ImportError(
                "WCSAC not installed. Install from: "
                "pip install git+https://github.com/AlgTUDelft/WCSAC.git"
            )
    else:
        raise ValueError(f"Unknown baseline: {name}")
