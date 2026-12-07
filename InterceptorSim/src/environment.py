"""
create both agents
|
reset() and step() functions to reset their fields and apply guidance instruction respectively
|
Capture detection
|
Timeout


PS:action will initially represent the pursuer's desired turn rate. 
This lets us test Pure Pursuit and PN through the same environment before introducing PPO
"""

import numpy as np
from src.agents import Agent

class InterceptorEnv:
    def __init__(
        self,
        dt=0.1,
        max_steps=1000,
        capture_radius=5.0
    ):
        self.dt = dt
        self.max_steps = max_steps
        self.capture_radius = capture_radius
        self.pursuer = None
        self.target = None
        self.current_step = 0

    def reset(self, seed=None):
        rng = np.random.default_rng(seed)
        self.pursuer = Agent(
            position=[100, 100],
            heading=0,
            speed=15,
            cap_speed=25,
            max_turn_rate=1.5
        )
        self.target = Agent(
            position=[
                rng.uniform(400, 600),
                rng.uniform(400, 600)
            ],
            heading=np.pi,
            speed=12,
            cap_speed=20,
            max_turn_rate=1.0
        )
        self.current_step = 0
        observation = self._get_observation()
        return observation

    def _get_observation(self):
        relative_position = (
            self.target.position - self.pursuer.position
        )
        relative_velocity = (
            self.target.velocity - self.pursuer.velocity
        )
        observation = np.array([
            relative_position[0],
            relative_position[1],
            relative_velocity[0],
            relative_velocity[1],
            np.cos(self.pursuer.heading),
            np.sin(self.pursuer.heading)
        ])
        return observation

    def step(self, action):
        # Apply pursuer's desired turn rate
        self.pursuer.update(
            turn_rate=action,
            acceleration=0,
            dt=self.dt
        )
        # Initially, target follows straight-line movement
        self.target.update(
            turn_rate=0,
            acceleration=0,
            dt=self.dt
        )
        self.current_step += 1
        distance = np.linalg.norm(
            self.target.position - self.pursuer.position
        )
        terminated = bool(distance <= self.capture_radius)
        truncated = bool(
            self.current_step >= self.max_steps
            and not terminated
        )
        # Simple initial reward
        reward = -distance * 0.001
        if terminated:
            reward += 100
        observation = self._get_observation()
        info = {
            "distance": distance,
            "step": self.current_step,
            "capture": terminated
        }
        return observation, reward, terminated, truncated, info
