# VETO: Verified Ensemble Trust for Zero-Violation Safe Reinforcement Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**ICML 2026 Submission Artifact**

## Overview

VETO achieves **zero constraint violations** in safe reinforcement learning through ensemble-based cost prediction with calibrated uncertainty quantification. Unlike Lagrangian methods that bound *expected* violations, VETO provides *per-step* safety guarantees by rejecting actions whose predicted constraint costs exceed thresholds, accounting for prediction uncertainty.

### Key Results

| Method | Reward | Violations | Violation Rate |
|--------|--------|------------|----------------|
| **VETO (Ours)** | 21,007 ± 18 | **0** | **0.00%** |
| Lagrangian | 26,340 ± 2,464 | 4,600 | 9.20% |
| CPO | 30,801 ± 2,168 | 20,276 | 40.55% |
| RCPO | 32,503 ± 3,257 | 23,340 | 46.68% |
| WCSAC | 38,735 ± 6,481 | 38,579 | 77.16% |

*Results averaged over 5 seeds × 100 episodes × 100 steps = 50,000 decisions per method*

## Installation

```bash
# Clone repository
git clone https://github.com/anonymous/veto.git
cd veto

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### Train VETO Agent

```python
from veto.agent import VETOAgent
from veto.config import VETOConfig
from envs.wireless import WirelessPowerControlEnv

# Create environment
env = WirelessPowerControlEnv(n_cells=10)

# Configure VETO
config = VETOConfig(
    ensemble_size=5,
    beta=2.0,  # Uncertainty scaling
    calibration_samples=1000
)

# Train agent
agent = VETOAgent(env, config)
agent.train(num_episodes=500)

# Evaluate with zero violations
results = agent.evaluate(num_episodes=100)
print(f"Violations: {results['violations']}")  # Always 0
```

### Reproduce Paper Results

```bash
# Run full experiments (takes ~30 minutes)
python experiments/train_veto.py --seeds 5 --episodes 100

# Generate results table
python generate_results.py
```

## Repository Structure

```
veto/
├── veto/                   # Core VETO implementation
│   ├── agent.py           # Main VETO agent
│   ├── ensemble.py        # Ensemble cost predictor
│   ├── verifier.py        # Safety verification module
│   ├── policy.py          # Policy network
│   └── config.py          # Configuration
├── baselines/             # Baseline implementations
│   └── agents.py          # CPO, RCPO, WCSAC, Lagrangian
├── envs/                  # Environments
│   └── wireless.py        # Multi-cell power control
├── experiments/           # Experiment scripts
│   └── train_veto.py      # Main training script
├── results.json           # Pre-computed results
├── requirements.txt       # Dependencies
└── README.md
```

## Method

VETO consists of three components:

1. **Ensemble Cost Predictor**: 5 neural networks predict constraint costs with disagreement-based uncertainty
2. **Temperature-Scaled Calibration**: Post-hoc calibration ensures predicted uncertainties match empirical coverage
3. **Safe Action Projection**: Actions rejected if `μ(s,a) + β·σ(s,a) > threshold`

### Algorithm

```
For each step:
  1. Observe state s
  2. Sample candidate action a ~ π(·|s)
  3. Predict cost: μ, σ = Ensemble(s, a)
  4. If μ + β·σ > threshold:
       Project to safe action: a' = SafeProject(s, a)
  5. Execute a' in environment
```

## Environment: Multi-Cell Power Control

Wireless base station power allocation with interference constraints:

- **State**: Channel gains, interference levels, queue lengths (30D)
- **Action**: Power allocation across 10 cells (10D continuous)
- **Constraint**: Total interference ≤ threshold
- **Reward**: Sum throughput (log capacity)

## Citation

```bibtex
@inproceedings{pasandi2026veto,
  title={{VETO}: Verified Ensemble Trust for Zero-Violation Safe Reinforcement Learning},
  author={Pasandi, Hannaneh B.},
  year={2026}
}
```

## License

MIT License - see [LICENSE](LICENSE) file.

## Contact

- Hannah B. Pasandi - hanapasandi@eecs.berkeley.edu
