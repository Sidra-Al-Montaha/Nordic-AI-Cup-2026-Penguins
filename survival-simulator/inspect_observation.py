# inspect_observation.py

from src.core import SimulationCore
from pprint import pprint


sim = SimulationCore(
    env_width=1600,
    env_height=1200,
    chunk_size=400,
    starting_agents=5,
    starting_predators=0,
    starting_fruits=32,
    starting_trees=50,
    seed=123
)

state = sim.step([])

print("\nNUMBER OF AGENTS:")
print(state["num_agents"])

print("\nFIRST AGENT OBSERVATION:")
pprint(state["observations"][0])