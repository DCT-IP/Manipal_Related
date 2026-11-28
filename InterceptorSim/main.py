from models.entities import Agent, Target
from simulation.environment import SimulationEnvironment
env = SimulationEnvironment(dt=0.1)

env.add_agent(
    Agent(1, [0, 0], [1, 0])
)
env.add_agent(
    Agent(2, [0, 5], [0, -1])
)

env.add_target(
    Target(1, [10, 10], [-1, 0])
)

env.add_target(
    Target(2, [10, 0], [0, 1])
)


for _ in range(10):
    env.step()
    state = env.get_state()
    print(f"Time: {state['time']:.2f}")
    print("Agents:", state["agents"])
    print("Targets:", state["targets"])
