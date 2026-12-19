# InterceptorSim — Results and Conclusion
## 1. Final Comparison
The PPO controller was evaluated against Pure Pursuit (PP) and Proportional Navigation (PN) over 100 common initial-condition seeds (`1000`–`1099`).

| Metric | PPO | Pure Pursuit | Proportional Navigation |
|---|---:|---:|---:|
| Capture Rate | **100.00%** | 100.00% | 100.00% |
| Mean Minimum Distance | **4.248** | 4.854 | 4.475 |
| Mean Episode Length | **278.52** | 463.52 | 342.26 |
| Mean Capture Steps | **278.52** | 463.52 | 342.26 |

## 2. Results Interpretation
All three controllers achieved a 100% capture rate across the tested 100 episodes.

Therefore, capture rate alone does not distinguish their performance in this experiment.

PPO achieved the lowest mean minimum distance of 4.248 simulation units. It also achieved the lowest mean capture time, requiring an average of 278.52 steps.

Compared with Proportional Navigation, PPO required approximately **18.6% fewer steps** on average.

Compared with Pure Pursuit, PPO required approximately **39.9% fewer steps**.

These results indicate that the trained PPO policy learned an effective interception strategy for the tested environment and initial-condition distribution.

It outperformed both implemented classical guidance baselines on average capture time and mean minimum distance.

## 3. Conclusion
InterceptorSim demonstrates a complete comparison between classical guidance methods and a reinforcement learning-based continuous-control policy.

The PPO implementation was trained through interaction with a custom simulation environment and evaluated using the same initial conditions as the Pure Pursuit and Proportional Navigation baselines.

Across the 100 test episodes, PPO successfully captured the target in every episode and achieved the best average results in both minimum separation and capture time.

The main outcome is that PPO can learn an effective controller for this simplified pursuit–evasion problem and outperform the selected classical baselines under the tested conditions.

This does not establish that reinforcement learning is universally superior to classical guidance methods. The results are specific to the implemented environment, dynamics, reward function, and evaluation distribution.

## 4. Limitations
The findings should be interpreted within the scope of the simulation.
Current limitations include:
- The target follows a straight-line trajectory and does not actively evade.
- The pursuer maintains constant speed.
- Both agents are represented as 2D point masses.
- Sensor noise and disturbances are not modelled.
- Actuator delay and model uncertainty are not considered.
- Evaluation uses 100 seeds drawn from the current initial-position distribution.
- Generalisation to substantially different speeds, geometries, and target manoeuvres has not been established.
A 100% capture rate on this test set is encouraging, but it is not proof of universal reliability.

