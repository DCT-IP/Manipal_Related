from models.entities import Agent, Target
class SimulationEnvironment:

    def __init__(self, dt=0.1):
        self.dt = dt
        self.agents = []
        self.targets = []
        self.time = 0.0

    def add_agent(self, agent):
        self.agents.append(agent)

    def add_target(self, target):
        self.targets.append(target)

    def step(self):
        for agent in self.agents:
            agent.update_position(self.dt)
        for target in self.targets:
            target.update_position(self.dt)
        self.time += self.dt

    def get_state(self):
        return {
            "time": self.time,
            "agents": [
                agent.get_state()
                for agent in self.agents
            ],
            "targets": [
                target.get_state()
                for target in self.targets
            ]
        }