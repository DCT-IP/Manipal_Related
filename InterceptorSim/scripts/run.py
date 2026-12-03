import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents import Agent
from src.guidance import pure_pursuit

pursuer = Agent([0, 0], 0, 10, 20, 1)
target = Agent([10, 10], 0, 5, 10, 1)

turn_rate = pure_pursuit(pursuer, target)

print("Desired turn rate:", turn_rate)