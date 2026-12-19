# InterceptorSim
A lightweight 2D pursuit-evasion simulation exploring classical guidance algorithms and reinforcement learning.

## Objectives
- Build a 2D point-mass simulation environment.
- Implement bounded-speed and bounded-turn-rate dynamics.
- Implement Pure Pursuit and Proportional Navigation.
- Experiment with scripted evasive target behaviours.
- Train a pursuer using Proximal Policy Optimization (PPO).
- Compare learned policies against classical guidance methods.

## Tech Stack
- Python
- NumPy
- Matplotlib
- PyTorch
- Pytest


## Evaluation Metrics
- Capture rate
- Time-to-capture
- Minimum miss distance
- Trajectory comparison


## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/run.py
```

## Results

The PPO controller was evaluated against Pure Pursuit and Proportional Navigation over 100 identical initial-condition seeds.
| Metric | PPO | Pure Pursuit | Proportional Navigation |
|---|---:|---:|---:|
| Capture Rate | 100% | 100% | 100% |
| Mean Minimum Distance | 4.248 | 4.854 | 4.475 |
| Mean Capture Steps | 278.52 | 463.52 | 342.26 |

PPO achieved the lowest mean minimum distance and fastest average capture time across the evaluated scenarios.

Detailed methodology is available in [`docs/methodology.md`](docs/methodology.md), while the full interpretation and limitations are documented in [`docs/conclusion.md`](docs/conclusion.md).

Aggregate evaluation results are available in [`results/comparison_v2.csv`](results/comparison_v2.csv).