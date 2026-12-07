#a reusable 2d agent model that both pursuer and target can use 
import numpy as np

class Agent:
    def __init__(self,
                 position,
                 heading,
                 speed,
                 cap_speed,
                 max_turn_rate
                 ):
        self.position = np.array(position, dtype=float)
        self.heading = float(heading)
        self.speed = float(speed)
        self.cap_speed = float(cap_speed)
        self.max_turn_rate = float(max_turn_rate)
        self.velocity = self.get_velocity()
# initializes, position as an array and returns velocity using the function below
    def get_velocity(self):
        return self.speed * np.array([
            np.cos(self.heading),
            np.sin(self.heading)
        ])
    #return as a vector size[xi + yj]

    def update(self, turn_rate, acceleration, dt):
        turn_rate = np.clip(
            turn_rate,
            -self.max_turn_rate,
            self.max_turn_rate
        )
        self.heading += turn_rate * dt
        self.heading = (self.heading + np.pi) % (2*np.pi) - np.pi
        #here we update heading then clip it into being -pi to pi as onlt 2d world 
        self.speed += acceleration * dt
        self.speed = np.clip(
            self.speed,
            0,
            self.cap_speed
        )
        self.velocity = self.get_velocity()
        self.position += self.velocity * dt