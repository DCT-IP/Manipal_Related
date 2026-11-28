import numpy as np

class Entity:
    def __init__(self, entity_id, position, velocity):
        self.entity_id = entity_id
        self.position = np.array(position, dtype=float)
        self.velocity = np.array(velocity, dtype=float)
        if self.position.shape != (2,) or self.velocity.shape != (2,):
            raise ValueError("Position and velocity must be 2D vectors.")
        self.active = True
    def update_position(self, dt):
        if self.active:
            self.position += self.velocity * dt
    def get_state(self):
        return np.concatenate((self.position, self.velocity))

class Agent(Entity):
    def __init__(self, entity_id, position, velocity, capacity=1.0):
        super().__init__(entity_id, position, velocity)
        self.capacity = float(capacity)
        self.available = True

class Target(Entity):
    def __init__(self, entity_id, position, velocity):
        super().__init__(entity_id, position, velocity)