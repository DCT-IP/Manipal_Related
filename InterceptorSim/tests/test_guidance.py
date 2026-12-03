import numpy as np
from src.agents import Agent
from src.guidance import pure_pursuit, wrap_angle

def test_pure_pursuit_turns_towards_target():
    pursuer = Agent(
        position=[0, 0],
        heading=0,
        speed=10,
        cap_speed=20,
        max_turn_rate=1
    )
    target = Agent(
        position=[10, 10],
        heading=0,
        speed=5,
        cap_speed=10,
        max_turn_rate=1
    )
    turn_rate = pure_pursuit(pursuer, target)
    assert turn_rate > 0


def test_pure_pursuit_no_turn_when_aligned():
    pursuer = Agent(
        position=[0, 0],
        heading=0,
        speed=10,
        cap_speed=20,
        max_turn_rate=1
    )
    target = Agent(
        position=[10, 0],
        heading=0,
        speed=5,
        cap_speed=10,
        max_turn_rate=1
    )
    turn_rate = pure_pursuit(pursuer, target)
    assert np.isclose(turn_rate, 0)


def test_angle_wrapping():
    angle = wrap_angle(3 * np.pi)
    assert np.isclose(angle, -np.pi)
