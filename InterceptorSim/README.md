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