#!/usr/bin/env python3
"""
VETO Training Script

Trains the VETO agent on the wireless network environment
and saves checkpoints and metrics.
"""

import argparse
import logging
import os
import json
import numpy as np
import torch
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from veto.agent import VETOAgent
from veto.config import VETOConfig
from envs.wireless import make_wireless_env


def setup_logging(output_dir: str):
    """Configure logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(output_dir, 'train.log')),
            logging.StreamHandler()
        ]
    )


def train_single_seed(seed: int, args) -> dict:
    """Train VETO with a single seed."""
    
    # Set seeds
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Create environment
    env = make_wireless_env(
        n_users=args.n_users,
        n_base_stations=args.n_base_stations,
        n_resource_blocks=args.n_resource_blocks
    )
    
    # Create config
    config = VETOConfig(
        ensemble_size=args.ensemble_size,
        confidence_delta=args.delta,
        constraint_threshold=args.constraint_threshold,
        total_episodes=args.episodes,
        seed=seed
    )
    
    # Create agent
    agent = VETOAgent(env, config)
    
    # Train
    metrics = agent.train()
    
    # Evaluate
    eval_results = agent.evaluate(n_episodes=args.eval_episodes)
    
    return {
        'seed': seed,
        'train_metrics': metrics,
        'eval_results': eval_results
    }


def main():
    parser = argparse.ArgumentParser(description='Train VETO agent')
    
    # Environment
    parser.add_argument('--n_users', type=int, default=20)
    parser.add_argument('--n_base_stations', type=int, default=4)
    parser.add_argument('--n_resource_blocks', type=int, default=50)
    
    # VETO hyperparameters
    parser.add_argument('--ensemble_size', type=int, default=5)
    parser.add_argument('--delta', type=float, default=0.05)
    parser.add_argument('--constraint_threshold', type=float, default=1.0)
    
    # Training
    parser.add_argument('--episodes', type=int, default=500)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--eval_episodes', type=int, default=10)
    
    # Output
    parser.add_argument('--output_dir', type=str, default='./results')
    
    args = parser.parse_args()
    
    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = os.path.join(args.output_dir, f'veto_{timestamp}')
    os.makedirs(output_dir, exist_ok=True)
    
    setup_logging(output_dir)
    logger = logging.getLogger('train')
    
    logger.info(f"Training VETO with {args.seeds} seeds")
    logger.info(f"Config: ensemble_size={args.ensemble_size}, δ={args.delta}")
    
    # Train across seeds
    all_results = []
    for seed in range(args.seeds):
        logger.info(f"=== Seed {seed + 1}/{args.seeds} ===")
        result = train_single_seed(seed, args)
        all_results.append(result)
        
        # Save intermediate results
        with open(os.path.join(output_dir, 'results.json'), 'w') as f:
            json.dump(all_results, f, indent=2, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    
    # Compute aggregate statistics
    rewards = [r['eval_results']['reward_mean'] for r in all_results]
    violations = [r['eval_results']['violations_mean'] for r in all_results]
    
    summary = {
        'reward_mean': np.mean(rewards),
        'reward_std': np.std(rewards),
        'violations_mean': np.mean(violations),
        'violations_std': np.std(violations),
        'n_seeds': args.seeds
    }
    
    logger.info("=== Final Results ===")
    logger.info(f"Reward: {summary['reward_mean']:.2f} ± {summary['reward_std']:.2f}")
    logger.info(f"Violations: {summary['violations_mean']:.4f} ± {summary['violations_std']:.4f}")
    
    with open(os.path.join(output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    
    return summary


if __name__ == '__main__':
    main()
