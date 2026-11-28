import numpy as np
from models.entities import Agent, Target


def test_entity_state():
    agent = Agent(1, [0, 0], [1, 2])
    expected = np.array([0, 0, 1, 2])
    assert np.allclose(agent.get_state(), expected)


def test_position_update():
    agent = Agent(1, [0, 0], [2, 3])
    agent.update_position(0.5)
    assert np.allclose(agent.position, [1, 1.5])


def test_inactive_entity():
    target = Target(1, [5, 5], [1, 1])
    target.active = False
    target.update_position(1)
    assert np.allclose(target.position, [5, 5])