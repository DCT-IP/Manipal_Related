import numpy as np
from src.agents import Agent
from src.guidance import pure_pursuit, wrap_angle, proportional_navigation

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


def test_pn_zero_when_no_los_rotation():
    pursuer = Agent([0, 0], 0, 10, 20, 1)
    target = Agent([100, 0], 0, 10, 20, 1)
    turn_rate = proportional_navigation(pursuer, target)
    assert np.isclose(turn_rate, 0)


def test_pn_turns_for_transverse_target_motion():
    pursuer = Agent([0, 0], 0, 10, 20, 1)
    target = Agent([100, 0], np.pi / 2, 10, 20, 1)
    turn_rate = proportional_navigation(pursuer, target)
    assert turn_rate > 0


def test_pn_zero_when_not_closing():
    pursuer = Agent([0, 0], 0, 10, 20, 1)
    target = Agent([-100, 0], 0, 10, 20, 1)
    turn_rate = proportional_navigation(pursuer, target)
    assert np.isclose(turn_rate, 0)
