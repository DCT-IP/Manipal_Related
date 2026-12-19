# InterceptorSim — Methodology
## 1. Project Overview
InterceptorSim is a 2D pursuit–evasion simulation designed to compare a reinforcement learning-based guidance controller against two classical guidance methods:
- **PPO:** Proximal Policy Optimization, implemented using PyTorch.
- **PP:** Pure Pursuit.
- **PN:** Proportional Navigation.

The pursuer attempts to intercept a target moving at a constant speed along a straight-line trajectory. All three controllers operate in the same environment and are evaluated using identical initial conditions.
The project is a simplified simulation for studying and comparing guidance strategies, not a high-fidelity physical interceptor model.

## 2. Simulation Environment
Both the pursuer and target are represented as 2D point-mass agents.
Each agent has:
- A 2D position.
- A heading angle.
- A speed and maximum speed.
- A maximum turn rate.
- A velocity vector derived from its speed and heading.

The simulation advances in discrete time steps with `dt = 0.1` seconds.
The pursuer changes its heading through a commanded turn rate. Its acceleration is set to zero, so its speed remains constant during the experiment. The target follows a straight-line trajectory with constant heading and speed.

### Initial Conditions
**Pursuer:**
- Initial position: `(100, 100)`
- Heading: `0` radians
- Speed: `15` units/s
- Maximum speed: `25` units/s
- Maximum turn rate: `1.5` radians/s

**Target:**
- Initial x-coordinate: Uniformly sampled from `[400, 600]`
- Initial y-coordinate: Uniformly sampled from `[400, 600]`
- Heading: `π` radians
- Speed: `12` units/s
- Maximum speed: `20` units/s
- Maximum turn rate: `1.0` radians/s

The maximum episode length is 1,000 steps. An episode terminates successfully when the distance between the pursuer and target is at most 5 simulation units.

## 3. Observation Space
The PPO policy receives an eight-dimensional observation vector.
| Index | Observation | Scaling |
|---|---|---|
| 0 | Relative position x | Divided by 1,000 |
| 1 | Relative position y | Divided by 1,000 |
| 2 | Relative velocity x | Divided by 30 |
| 3 | Relative velocity y | Divided by 30 |
| 4 | Sine of heading error | Unscaled |
| 5 | Cosine of heading error | Unscaled |
| 6 | Closing velocity | Divided by 30 |
| 7 | Line-of-sight angular rate | Unscaled |

Relative position and velocity are measured from the pursuer to the target.
Heading error is the wrapped angular difference between the pursuer's heading and the line-of-sight direction.
Representing heading error using sine and cosine avoids angular discontinuities around the `-π` and `π` boundary.

## 4. Action Space
The PPO policy outputs a continuous turn-rate command.
The policy uses a Gaussian actor with a tanh squashing function and scales the output to:

`[-1.5, 1.5]` radians/s.

The environment also clips commands to the pursuer's maximum turn rate.
The classical controllers produce turn-rate commands using their respective guidance laws.

## 5. Reward Function
The environment uses a shaped reward consisting of:
- **Progress reward:** `0.1 × (distance_before − distance_after)`
- **Alignment reward:** `0.05 × cos(heading_error)`
- **Closing reward:** `0.05 × clip(closing_velocity / 30, -1, 1)`
- **Step penalty:** `−0.01`
- **Capture bonus:** `+100` upon successful interception.

The progress term rewards reducing the distance to the target.
The alignment term encourages the pursuer to point toward the target, while the closing term rewards positive closing velocity.
The step penalty discourages unnecessarily long episodes.

## 6. Classical Guidance Baselines
### Pure Pursuit (PP)
Pure Pursuit steers the pursuer toward the target's current position.

The desired heading is calculated using the line-of-sight angle. The turn command is proportional to the wrapped heading error.

### Proportional Navigation (PN)
Proportional Navigation uses the line-of-sight angular rate and closing velocity to calculate a commanded lateral acceleration.

This acceleration is converted into a turn-rate command using the pursuer's speed.

These controllers provide classical reference points for evaluating the learned PPO policy.

## 7. PPO Training
PPO was implemented directly in PyTorch rather than using a high-level reinforcement learning library.
The implementation includes:
- Separate actor and critic networks.
- A continuous Gaussian policy with tanh-squashed actions.
- Generalized Advantage Estimation (GAE).
- PPO's clipped policy objective.
- Value-function loss.
- Entropy regularization.
- Gradient clipping.
The revised PPO policy was trained for **500,000 environment steps**.

### Training Configuration
| Parameter | Value |
|---|---:|
| Learning rate | 0.0003 |
| Discount factor (γ) | 0.99 |
| GAE lambda | 0.95 |
| PPO clipping coefficient | 0.2 |
| Update epochs | 10 |
| Minibatch size | 64 |
| Rollout length | 2,048 |
| Total training steps | 500,000 |

The best checkpoint was selected using evaluation capture rate, with mean minimum distance used as a tie-breaker.

## 8. Evaluation Protocol
The final comparison used 100 deterministic initial-condition seeds, ranging from `1000` to `1099`.
For each seed:
1. The environment was reset using that seed.
2. PPO selected actions deterministically using the actor mean.
3. PP and PN generated actions using their respective guidance laws.
4. Each controller ran until capture or the episode time limit.
5. Minimum separation and episode length were recorded.

All three controllers were evaluated on the same seed set.

This paired evaluation setup makes the comparison more meaningful than evaluating each controller on unrelated initial conditions.

## 9. Evaluation Metrics
The following metrics were used:
- **Capture Rate:** Percentage of episodes in which the pursuer entered the capture radius.
- **Mean Minimum Distance:** Average of the closest pursuer–target separation reached in each episode.
- **Mean Episode Length:** Average number of simulation steps before capture or truncation.
- **Mean Capture Steps:** Average capture step across successful episodes.

Since all episodes were successful for all three controllers, mean episode length and mean capture steps are equal.

## 10. Scope and Reproducibility
The results apply to the implemented 2D environment and the tested initial-condition distribution.

The target follows a straight-line trajectory, the pursuer maintains constant speed, and the model omits many real-world effects.

The experiment does not establish performance against manoeuvring targets, model uncertainty, sensor noise, actuator delay, or more realistic vehicle dynamics.

These are possible future extensions rather than capabilities demonstrated by the current experiment.