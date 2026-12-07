import numpy as np
from src.environment import InterceptorEnv

def test_environment_reset():
    env = InterceptorEnv()
    observation = env.reset(seed=42)
    assert observation.shape == (6,)
    assert env.current_step == 0


def test_environment_step():
    env = InterceptorEnv()
    env.reset(seed=42)
    observation, reward, terminated, truncated, info = env.step(0)
    assert observation.shape == (6,)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert env.current_step == 1


def test_environment_timeout():
    env = InterceptorEnv(max_steps=2)
    env.reset(seed=42)
    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated
    assert not truncated
    _, _, terminated, truncated, _ = env.step(0)
    assert not terminated
    assert truncated


def test_environment_seed():
    env1 = InterceptorEnv()
    env2 = InterceptorEnv()
    obs1 = env1.reset(seed=42)
    obs2 = env2.reset(seed=42)
    assert np.allclose(obs1, obs2)
