import numpy as np
from src.agents import Agent

def test_straight_movement():
    agent = Agent(
        position=[0, 0],
        heading=0,
        speed=10,
        cap_speed=20,
        max_turn_rate=1
    )
    agent.update(
        turn_rate=0,
        acceleration=0,
        dt=1
    )
    assert np.allclose(agent.position, [10, 0])


def test_speed_limit():
    agent = Agent(
        position=[0, 0],
        heading=0,
        speed=10,
        cap_speed=15,
        max_turn_rate=1
    )
    agent.update(0, 100, 1)
    assert agent.speed == 15


def test_turn_rate_limit():
    agent = Agent(
        position=[0, 0],
        heading=0,
        speed=10,
        cap_speed=20,
        max_turn_rate=0.5
    )
    agent.update(10, 0, 1)
    assert np.isclose(agent.heading, 0.5)
