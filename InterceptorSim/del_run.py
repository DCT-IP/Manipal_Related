from src.environment import InterceptorEnv

env = InterceptorEnv()
obs = env.reset(seed=42)

print("Observation:", obs)
print("Shape:", obs.shape)

for _ in range(10):
    obs, reward, terminated, truncated, info = env.step(0.0)

print("Step test:", info)