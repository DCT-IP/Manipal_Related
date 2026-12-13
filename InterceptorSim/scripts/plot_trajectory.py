
import numpy as np
import matplotlib.pyplot as plt

ppo = np.load("results/ppo_trajectory.npy")
pn = np.load("results/pn_trajectory.npy")

plt.figure(figsize=(10, 8))

plt.plot(
    ppo[:, 0], ppo[:, 1],
    label="PPO Pursuer"
)

plt.plot(
    ppo[:, 2], ppo[:, 3],
    "--",
    label="PPO Target"
)

plt.plot(
    pn[:, 0], pn[:, 1],
    label="PN Pursuer"
)

plt.plot(
    pn[:, 2], pn[:, 3],
    "--",
    label="PN Target"
)

plt.scatter(100, 100, marker="o", label="Initial Pursuer")
plt.scatter(ppo[0, 2], ppo[0, 3], marker="x", label="Initial Target")

plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.title("PPO vs Proportional Navigation")
plt.legend()
plt.grid()
plt.axis("equal")

plt.savefig("results/trajectory_comparison.png", dpi=300)
plt.show()


plt.figure(figsize=(10, 5))

plt.plot(ppo[:, 4], label="Distance")
plt.xlabel("Step")
plt.ylabel("Distance")
plt.title("PPO Distance to Target")
plt.grid()
plt.legend()

plt.savefig("results/ppo_distance.png", dpi=300)
plt.show()


plt.figure(figsize=(10, 5))

plt.plot(ppo[:, 5], label="Turn Rate")
plt.xlabel("Step")
plt.ylabel("Turn Rate")
plt.title("PPO Control Actions")
plt.grid()
plt.legend()

plt.savefig("results/ppo_actions.png", dpi=300)
plt.show()