import numpy as np
from src.agents import Agent

class InterceptorEnv:
    def __init__(self, dt=0.1, max_steps=1000, capture_radius=5.0):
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
        return self._get_observation()

    def _get_relative_state(self):
        relative_position = (
            self.target.position - self.pursuer.position
        )
        relative_velocity = (
            self.target.velocity - self.pursuer.velocity
        )
        distance = np.linalg.norm(relative_position)
        closing_velocity = -np.dot(
            relative_position,
            relative_velocity
        ) / max(distance, 1e-8)
        los_rate = (
            relative_position[0] * relative_velocity[1]
            - relative_position[1] * relative_velocity[0]
        ) / max(distance ** 2, 1e-8)
        los_angle = np.arctan2(
            relative_position[1],
            relative_position[0]
        )
        heading_error = (
            los_angle - self.pursuer.heading + np.pi
        ) % (2 * np.pi) - np.pi
        return (
            relative_position,
            relative_velocity,
            distance,
            closing_velocity,
            los_rate,
            heading_error
        )

    def _get_observation(self):
        (
            relative_position,
            relative_velocity,
            distance,
            closing_velocity,
            los_rate,
            heading_error
        ) = self._get_relative_state()
        observation = np.array([
            relative_position[0] / 1000.0,
            relative_position[1] / 1000.0,
            relative_velocity[0] / 30.0,
            relative_velocity[1] / 30.0,
            np.sin(heading_error),
            np.cos(heading_error),
            closing_velocity / 30.0,
            los_rate
        ], dtype=np.float32)
        return observation

    def step(self, action):
        (
            relative_position,
            relative_velocity,
            distance_before,
            closing_velocity_before,
            los_rate_before,
            heading_error_before
        ) = self._get_relative_state()
        self.pursuer.update(
            turn_rate=float(np.asarray(action).item()),
            acceleration=0,
            dt=self.dt
        )
        self.target.update(
            turn_rate=0,
            acceleration=0,
            dt=self.dt
        )
        self.current_step += 1
        (
            relative_position,
            relative_velocity,
            distance,
            closing_velocity,
            los_rate,
            heading_error
        ) = self._get_relative_state()

        terminated = bool(
            distance <= self.capture_radius
        )

        truncated = bool(
            self.current_step >= self.max_steps
            and not terminated
        )

        progress_reward = (
            distance_before - distance
        ) * 0.1

        alignment_reward = (
            np.cos(heading_error)
        ) * 0.05

        closing_reward = (
            np.clip(closing_velocity / 30.0, -1, 1)
        ) * 0.05

        reward = (
            progress_reward
            + alignment_reward
            + closing_reward
            - 0.01
        )

        if terminated:
            reward += 100.0
        observation = self._get_observation()

        info = {
            "distance": distance,
            "step": self.current_step,
            "capture": terminated,
            "closing_velocity": closing_velocity,
            "los_rate": los_rate,
            "heading_error": heading_error
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info
        )
